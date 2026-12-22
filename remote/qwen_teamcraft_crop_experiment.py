"""Scene-separated crop selection with the released Qwen AdaLoop vision span."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent/'adaloop/common'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'visro'))

import torch
from torch import nn
from PIL import Image
from transformers import AutoProcessor
from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration
from partner_visual_conditioner import PartnerVisualConditioner
from spatial_request_crop_head import SpatialRequestCropHead

p=argparse.ArgumentParser()
p.add_argument('base')
p.add_argument('manifest',type=Path)
p.add_argument('checkpoint',type=Path)
p.add_argument('--steps',type=int,default=120)
p.add_argument('--depths',type=int,choices=(1,3),default=3)
p.add_argument('--holdout-seed',type=int,default=88)
p.add_argument('--contrastive-weight',type=float,default=0.0)
p.add_argument('--pair-training',action='store_true')
p.add_argument('--spatial-head',action='store_true')
p.add_argument('--reward-manifest',type=Path)
p.add_argument('--reward-temperature',type=float,default=0.03)
a=p.parse_args()
torch.manual_seed(19)
manifest=json.loads(a.manifest.read_text())
manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
train_rows=[r for r in manifest['splits']['train'] if r['seed']!=a.holdout_seed]
eval_rows=[r for r in manifest['splits']['train'] if r['seed']==a.holdout_seed]
eval_rows+=manifest['splits']['validation']
data=train_rows+eval_rows
assert train_rows and eval_rows
assert {r['seed'] for r in train_rows}.isdisjoint({r['seed'] for r in eval_rows})
assert all(r['seed'] not in {96,111,138,145,146} for r in data)
assert all(Path(r[k]).is_file() for r in data for k in
                    ('request_rgb','sender_goal_rgb'))
reward_rows={}
reward_sha256=None
if a.reward_manifest:
    reward_bytes=a.reward_manifest.read_bytes()
    reward_sha256=hashlib.sha256(reward_bytes).hexdigest()
    reward_data=json.loads(reward_bytes)
    assert reward_data['holdout_seed']==a.holdout_seed
    assert reward_data['train_rows']==len(train_rows)
    reward_rows={(r['seed'],r['index']):r for r in reward_data['records']}
    assert set(reward_rows)=={(r['seed'],r['index']) for r in train_rows}
    assert a.reward_temperature>0
processor=AutoProcessor.from_pretrained(a.base,local_files_only=True)
spec={'variant':'a','adaptive_span':[2,14],'train_depth':a.depths,
      'vision_round_mode':'latent_carry',
      'conditioner':{'mode':'question','hidden_size':512,'attention_heads':8}}
model=AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
    a.base,adaloop_config=spec,torch_dtype=torch.bfloat16,
    attn_implementation='sdpa',local_files_only=True).cuda().eval()
for name,param in model.named_parameters():
    param.requires_grad_('.adaln.' in name)
adaln_params=[p for p in model.parameters() if p.requires_grad]
assert adaln_params
visual=model.adaptive_visual
conditioner=None
head=None

def encode(path):
    with Image.open(path) as source: image=source.convert('RGB')
    messages=[{'role':'user','content':[{'type':'image','image':image},
             {'type':'text','text':'Inspect this view.'}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,
                                         add_generation_prompt=True)
    batch=processor(text=[prompt],images=[image],return_tensors='pt')
    return batch['pixel_values'].cuda(),batch['image_grid_thw'].cuda()

examples=[]
cache={}
for row in data:
    if row['request_rgb'] not in cache:cache[row['request_rgb']]=encode(row['request_rgb'])
    if row['sender_goal_rgb'] not in cache:cache[row['sender_goal_rgb']]=encode(row['sender_goal_rgb'])
    req,req_grid=cache[row['request_rgb']]
    sender,sender_grid=cache[row['sender_goal_rgb']]
    examples.append((row,req,req_grid,sender,sender_grid))
train_examples=examples[:len(train_rows)]
eval_examples=examples[len(train_rows):]
with torch.no_grad():
    request_width=visual.patch_embed(examples[0][1].to(dtype=visual.dtype)).shape[-1]
conditioner=PartnerVisualConditioner(request_width,
                                     model.config.text_config.hidden_size).cuda()

def forward(item,request_override=None):
    row,req,req_grid,sender,sender_grid=item
    if request_override is not None:
        req,req_grid=request_override[1],request_override[2]
    with torch.no_grad():
        req_tokens=visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
    cond=conditioner(req_tokens,torch.ones(req_tokens.shape[:2],
                                           dtype=torch.bool,device='cuda'))
    states=model.collect_vision_features(sender,sender_grid,cond,
                                         depths=tuple(range(1,a.depths+1)))
    gh=int(sender_grid[0,1])//2
    gw=int(sender_grid[0,2])//2
    assert all(state.shape[0]==gh*gw for state in states)
    x0,y0,x1,y1=row['reply_box']
    col=min(gw-1,int(((x0+x1)/2)/640*gw))
    line=min(gh-1,int(((y0+y1)/2)/480*gh))
    target=torch.tensor([line*gw+col],device='cuda')
    if a.spatial_head:
        rh,rw=int(req_grid[0,1]),int(req_grid[0,2])
        logits=[head(state,req_tokens,(gh,gw),(rh,rw)) for state in states]
    else:
        logits=[head(state.float()).flatten()[None,:] for state in states]
    reward=reward_rows.get((row['seed'],row['index']))
    if reward is not None and reward['positive_count']>0:
        assert reward['grid']==[gh,gw] and len(reward['margins'])==gh*gw
        margins=torch.tensor(reward['margins'],device='cuda',dtype=torch.float32)
        masked=(margins/a.reward_temperature).masked_fill(margins<=0,-1e4)
        soft_target=nn.functional.softmax(masked,dim=-1)
        loss=sum(-(soft_target*nn.functional.log_softmax(logit.float(),dim=-1).flatten()).sum()
                 for logit in logits)/len(logits)
    else:
        loss=sum(nn.functional.cross_entropy(logit,target) for logit in logits)/len(logits)
    return loss,logits,int(target.item()),gw,gh

with torch.no_grad():
    # Infer the released model's merged feature width before constructing the head.
    row,req,req_grid,sender,sender_grid=examples[0]
    req_tokens=visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
    cond=conditioner(req_tokens,torch.ones(req_tokens.shape[:2],
                                           dtype=torch.bool,device='cuda'))
    width=model.collect_vision_features(sender,sender_grid,cond,depths=(1,))[0].shape[-1]
head=(SpatialRequestCropHead(width,request_width) if a.spatial_head else
      nn.Linear(width,1)).cuda()
optimizer=torch.optim.AdamW([*adaln_params,*conditioner.parameters(),*head.parameters()],lr=1e-4)
order=torch.randperm(len(train_examples)).tolist()
pairs=[]
by_seed=defaultdict(list)
for item in train_examples:by_seed[item[0]['seed']].append(item)
def target_token(item):
    row,_,_,_,grid=item
    gh,gw=int(grid[0,1])//2,int(grid[0,2])//2
    x0,y0,x1,y1=row['reply_box']
    return min(gh-1,int(((y0+y1)/2)/480*gh))*gw+min(gw-1,int(((x0+x1)/2)/640*gw))
for group in by_seed.values():
    for i in range(len(group)):
        for j in range(i+1,len(group)):
            if target_token(group[i])!=target_token(group[j]):
                if a.reward_manifest and (reward_rows[(group[i][0]['seed'],group[i][0]['index'])]['positive_count']==0
                                          or reward_rows[(group[j][0]['seed'],group[j][0]['index'])]['positive_count']==0):
                    continue
                pairs.append((group[i],group[j]))
if a.pair_training or a.contrastive_weight:
    assert pairs
    pair_order=torch.randperm(len(pairs)).tolist()
for step in range(a.steps):
    optimizer.zero_grad(set_to_none=True)
    if a.pair_training or a.contrastive_weight:
        if step and step%len(pair_order)==0:
            pair_order=torch.randperm(len(pairs)).tolist()
        item,other=pairs[pair_order[step%len(pair_order)]]
        own_loss,logits,target,gw,gh=forward(item)
        peer_loss,peer_logits,peer_target,peer_gw,peer_gh=forward(other)
        assert (gw,gh)==(peer_gw,peer_gh) and target!=peer_target
        if a.reward_manifest:
            assert item[0]['sender_goal_rgb']==other[0]['sender_goal_rgb']
            own_margin=torch.tensor(reward_rows[(item[0]['seed'],item[0]['index'])]['margins'],
                                    device='cuda',dtype=torch.float32)
            peer_margin=torch.tensor(reward_rows[(other[0]['seed'],other[0]['index'])]['margins'],
                                     device='cuda',dtype=torch.float32)
            own_prob=nn.functional.softmax(logits[-1].float().flatten(),dim=-1)
            peer_prob=nn.functional.softmax(peer_logits[-1].float().flatten(),dim=-1)
            contrastive=(nn.functional.softplus(0.02+(peer_prob*own_margin).sum()-(own_prob*own_margin).sum())+
                         nn.functional.softplus(0.02+(own_prob*peer_margin).sum()-(peer_prob*peer_margin).sum()))/2
        else:
            contrastive=(nn.functional.softplus(1+peer_logits[-1][0,target]-logits[-1][0,target])+
                         nn.functional.softplus(1+logits[-1][0,peer_target]-peer_logits[-1][0,peer_target]))/2
        loss=(own_loss+peer_loss)/2+a.contrastive_weight*contrastive
    else:
        if step and step%len(order)==0:
            order=torch.randperm(len(train_examples)).tolist()
        item=train_examples[order[step%len(order)]]
        loss,logits,target,gw,gh=forward(item)
    assert torch.isfinite(loss)
    loss.backward()
    gradient=sum(float(p.grad.float().norm()) for p in adaln_params if p.grad is not None)
    assert gradient>0
    optimizer.step()
    if step==0 or (step+1)%10==0 or step+1==a.steps:
        print(json.dumps({'step':step+1,'seed':item[0]['seed'],
                          'target_index':item[0]['index'],'loss':float(loss.detach()),
                          'contrastive_weight':a.contrastive_weight,
                          'predicted_tokens':[int(x.argmax(-1).item()) for x in logits],
                          'target_token':target,'adaln_grad_norm_sum':gradient,
                          'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30}),flush=True)

def evaluate(items):
    result=[]
    for item in items:
        same_seed=[other for other in items if other[0]['seed']==item[0]['seed']
                   and other[0]['index']!=item[0]['index']]
        swap=same_seed[0] if same_seed else None
        with torch.no_grad():
            loss,logits,target,gw,gh=forward(item)
            shuffled=forward(item,request_override=swap)[1] if swap else None
        x0,y0,x1,y1=item[0]['reply_box']
        target_x=(x0+x1)/2
        target_y=(y0+y1)/2
        record={'seed':item[0]['seed'],'index':item[0]['index'],
                'loss':float(loss),'target_token':target,
                'center_baseline_hit':abs(target_x-320)<=80 and abs(target_y-240)<=80}
        for depth,score in enumerate(logits,1):
            index=int(score.argmax(-1).item())
            px=((index%gw)+.5)/gw*640
            py=((index//gw)+.5)/gh*480
            record[f'depth{depth}_token']=index
            record[f'depth{depth}_hit']=abs(px-target_x)<=80 and abs(py-target_y)<=80
            record[f'depth{depth}_error_px']=math.hypot(px-target_x,py-target_y)
        if shuffled is not None:
            index=int(shuffled[-1].argmax(-1).item())
            px=((index%gw)+.5)/gw*640
            py=((index//gw)+.5)/gh*480
            record['shuffled_request_hit']=abs(px-target_x)<=80 and abs(py-target_y)<=80
            record['shuffled_request_changed']=index!=record[f'depth{a.depths}_token']
            record['request_target_logit_margin']=float((logits[-1][0,target]-
                                                          shuffled[-1][0,target]).detach())
        result.append(record)
    summary={'rows':len(result),'scenes':len({r['seed'] for r in result}),
             'center_baseline_hits':sum(r['center_baseline_hit'] for r in result)}
    for depth in range(1,a.depths+1):
        summary[f'depth{depth}_hits']=sum(r[f'depth{depth}_hit'] for r in result)
        summary[f'depth{depth}_mean_error_px']=sum(r[f'depth{depth}_error_px'] for r in result)/len(result)
    selected=[r for r in result if 'shuffled_request_hit' in r]
    summary['shuffled_request_hits']=sum(r['shuffled_request_hit'] for r in selected)
    summary['shuffled_request_rows']=len(selected)
    summary['shuffled_request_changed']=sum(r['shuffled_request_changed'] for r in selected)
    summary['positive_request_margins']=sum(r['request_target_logit_margin']>0 for r in selected)
    summary['mean_request_margin']=(sum(r['request_target_logit_margin'] for r in selected)/
                                    len(selected) if selected else None)
    return summary,result

train_summary,train_predictions=evaluate(train_examples)
eval_summary,eval_predictions=evaluate(eval_examples)
report={'train':train_summary,'heldout':eval_summary,
        'heldout_rows':eval_predictions,'spec':spec,'steps':a.steps,
        'head_type':'spatial_request' if a.spatial_head else 'linear',
        'contrastive_weight':a.contrastive_weight,'pair_training':a.pair_training,
        'reward_manifest_sha256':reward_sha256,
        'reward_temperature':a.reward_temperature if a.reward_manifest else None,
        'manifest_sha256':manifest_sha256,
        'train_seeds':sorted({r['seed'] for r in train_rows}),
        'heldout_seeds':sorted({r['seed'] for r in eval_rows})}
report_path=a.checkpoint.with_suffix('.json')
report_path.write_text(json.dumps(report,indent=2)+'\n')
print('CROP_EVALUATION',json.dumps({'train':train_summary,'heldout':eval_summary}),flush=True)
a.checkpoint.parent.mkdir(parents=True,exist_ok=True)
torch.save({'adaln':{n:p.detach().cpu() for n,p in model.named_parameters()
                     if p.requires_grad},'conditioner':conditioner.state_dict(),
            'head':head.state_dict(),'spec':spec,'train_rows':[(r['seed'],r['index']) for r in train_rows],
            'head_type':'spatial_request' if a.spatial_head else 'linear',
            'request_width':request_width,
            'holdout_seed':a.holdout_seed,'contrastive_weight':a.contrastive_weight,
            'pair_training':a.pair_training,
            'reward_manifest_sha256':reward_sha256,
            'reward_temperature':a.reward_temperature if a.reward_manifest else None},a.checkpoint)
print(json.dumps({'checkpoint':str(a.checkpoint),'bytes':a.checkpoint.stat().st_size,
                  'trained_steps':a.steps}),flush=True)
