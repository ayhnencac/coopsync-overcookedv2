"""Pilot: train official Qwen AdaLoop AdaLN and an RGB-request crop head."""
import argparse
import json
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

p=argparse.ArgumentParser()
p.add_argument('base')
p.add_argument('manifest',type=Path)
p.add_argument('checkpoint',type=Path)
p.add_argument('--max-rows',type=int,default=2)
p.add_argument('--steps',type=int,default=2)
p.add_argument('--depths',type=int,default=2)
a=p.parse_args()
torch.manual_seed(19)
data=json.loads(a.manifest.read_text())['eligible_rows'][:a.max_rows]
assert data and all(Path(r[k]).is_file() for r in data for k in
                    ('request_rgb','sender_goal_rgb'))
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
for row in data:
    req,req_grid=encode(row['request_rgb'])
    sender,sender_grid=encode(row['sender_goal_rgb'])
    examples.append((row,req,req_grid,sender,sender_grid))
with torch.no_grad():
    request_width=visual.patch_embed(examples[0][1].to(dtype=visual.dtype)).shape[-1]
conditioner=PartnerVisualConditioner(request_width,
                                     model.config.text_config.hidden_size).cuda()

def forward(item):
    row,req,req_grid,sender,sender_grid=item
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
    logits=[head(state.float()).flatten()[None,:] for state in states]
    loss=sum(nn.functional.cross_entropy(logit,target) for logit in logits)/len(logits)
    return loss,[int(logit.argmax(-1).item()) for logit in logits],int(target.item())

with torch.no_grad():
    # Infer the released model's merged feature width before constructing the head.
    row,req,req_grid,sender,sender_grid=examples[0]
    req_tokens=visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
    cond=conditioner(req_tokens,torch.ones(req_tokens.shape[:2],
                                           dtype=torch.bool,device='cuda'))
    width=model.collect_vision_features(sender,sender_grid,cond,depths=(1,))[0].shape[-1]
head=nn.Linear(width,1).cuda()
optimizer=torch.optim.AdamW([*adaln_params,*conditioner.parameters(),*head.parameters()],lr=1e-4)
for step in range(a.steps):
    item=examples[step%len(examples)]
    optimizer.zero_grad(set_to_none=True)
    loss,pred,target=forward(item)
    assert torch.isfinite(loss)
    loss.backward()
    gradient=sum(float(p.grad.float().norm()) for p in adaln_params if p.grad is not None)
    assert gradient>0
    optimizer.step()
    print(json.dumps({'step':step+1,'seed':item[0]['seed'],
                      'target_index':item[0]['index'],'loss':float(loss.detach()),
                      'predicted_tokens':pred,'target_token':target,
                      'adaln_grad_norm_sum':gradient,
                      'peak_cuda_gib':torch.cuda.max_memory_allocated()/2**30}),flush=True)
a.checkpoint.parent.mkdir(parents=True,exist_ok=True)
torch.save({'adaln':{n:p.detach().cpu() for n,p in model.named_parameters()
                     if p.requires_grad},'conditioner':conditioner.state_dict(),
            'head':head.state_dict(),'spec':spec,'rows':[r['index'] for r in data]},a.checkpoint)
print(json.dumps({'checkpoint':str(a.checkpoint),'bytes':a.checkpoint.stat().st_size,
                  'trained_steps':a.steps}),flush=True)
