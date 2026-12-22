"""Frozen test-set crop localization for a trained Qwen AdaLoop adapter."""
import argparse
import hashlib
import json
import math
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
p.add_argument('output',type=Path)
a=p.parse_args()
torch.manual_seed(19)
manifest=json.loads(a.manifest.read_text())
rows=manifest['splits']['test']
assert rows and all(r['seed'] in {96,111,138,145,146} for r in rows)
assert all(Path(r[k]).is_file() for r in rows for k in ('request_rgb','sender_goal_rgb'))
checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
spec=checkpoint['spec']
depths=int(spec['train_depth'])
assert depths in (1,3)
processor=AutoProcessor.from_pretrained(a.base,local_files_only=True)
model=AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
    a.base,adaloop_config=spec,torch_dtype=torch.bfloat16,
    attn_implementation='sdpa',local_files_only=True).cuda().eval()
missing,unexpected=model.load_state_dict(checkpoint['adaln'],strict=False)
assert not unexpected and all('.adaln.' not in name for name in missing)
visual=model.adaptive_visual

def encode(path):
    with Image.open(path) as source:image=source.convert('RGB')
    messages=[{'role':'user','content':[{'type':'image','image':image},
              {'type':'text','text':'Inspect this view.'}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,
                                         add_generation_prompt=True)
    batch=processor(text=[prompt],images=[image],return_tensors='pt')
    return batch['pixel_values'].cuda(),batch['image_grid_thw'].cuda()

cache={}
examples=[]
for row in rows:
    for key in ('request_rgb','sender_goal_rgb'):
        if row[key] not in cache:cache[row[key]]=encode(row[key])
    req,req_grid=cache[row['request_rgb']]
    sender,sender_grid=cache[row['sender_goal_rgb']]
    examples.append((row,req,req_grid,sender,sender_grid))
with torch.no_grad():
    width=visual.patch_embed(examples[0][1].to(dtype=visual.dtype)).shape[-1]
conditioner=PartnerVisualConditioner(width,model.config.text_config.hidden_size).cuda().eval()
conditioner.load_state_dict(checkpoint['conditioner'])
head_type=checkpoint.get('head_type','linear')
if head_type == 'spatial_request':
    head=SpatialRequestCropHead(checkpoint['head']['query.weight'].shape[1],
                                checkpoint['request_width']).cuda().eval()
else:
    assert head_type == 'linear'
    head=nn.Linear(checkpoint['head']['weight'].shape[1],1).cuda().eval()
head.load_state_dict(checkpoint['head'])

def predict(item,request_override=None):
    row,req,req_grid,sender,sender_grid=item
    if request_override is not None:
        req,req_grid=request_override[1],request_override[2]
    with torch.no_grad():
        tokens=visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
        condition=conditioner(tokens,torch.ones(tokens.shape[:2],dtype=torch.bool,device='cuda'))
        states=model.collect_vision_features(sender,sender_grid,condition,
                                             depths=tuple(range(1,depths+1)))
        gh,gw=int(sender_grid[0,1])//2,int(sender_grid[0,2])//2
        if head_type == 'spatial_request':
            rh,rw=int(req_grid[0,1]),int(req_grid[0,2])
            logits=[head(state,tokens,(gh,gw),(rh,rw)).flatten()
                    for state in states]
        else:
            logits=[head(state.float()).flatten() for state in states]
    gw=int(sender_grid[0,2])//2
    gh=int(sender_grid[0,1])//2
    assert all(len(state)==gw*gh for state in states)
    return [int(score.argmax().item()) for score in logits],gw,gh

records=[]
for item in examples:
    row=item[0]
    same_seed=[other for other in examples if other[0]['seed']==row['seed']
               and other[0]['index']!=row['index']]
    preds,gw,gh=predict(item)
    shuffled=predict(item,same_seed[0])[0][-1] if same_seed else None
    x0,y0,x1,y1=row['reply_box']
    tx,ty=(x0+x1)/2,(y0+y1)/2
    result={'seed':row['seed'],'index':row['index'],
            'center_baseline_hit':abs(tx-320)<=80 and abs(ty-240)<=80}
    for depth,idx in enumerate(preds,1):
        px=((idx%gw)+.5)/gw*640
        py=((idx//gw)+.5)/gh*480
        result[f'depth{depth}_center']=[px,py]
        result[f'depth{depth}_hit']=abs(px-tx)<=80 and abs(py-ty)<=80
        result[f'depth{depth}_error_px']=math.hypot(px-tx,py-ty)
    if shuffled is not None:
        px=((shuffled%gw)+.5)/gw*640
        py=((shuffled//gw)+.5)/gh*480
        result['shuffled_request_center']=[px,py]
        result['shuffled_request_hit']=abs(px-tx)<=80 and abs(py-ty)<=80
        result['shuffled_request_changed']=shuffled!=preds[-1]
    records.append(result)

summary={'rows':len(records),'scenes':len({r['seed'] for r in records}),
         'center_baseline_hits':sum(r['center_baseline_hit'] for r in records)}
for depth in range(1,depths+1):
    summary[f'depth{depth}_hits']=sum(r[f'depth{depth}_hit'] for r in records)
    summary[f'depth{depth}_mean_error_px']=sum(r[f'depth{depth}_error_px'] for r in records)/len(records)
shuffled=[r for r in records if 'shuffled_request_hit' in r]
summary['shuffled_request_hits']=sum(r['shuffled_request_hit'] for r in shuffled)
summary['shuffled_request_rows']=len(shuffled)
summary['shuffled_request_changed']=sum(r['shuffled_request_changed'] for r in shuffled)
report={'summary':summary,'rows':records,'depths':depths,'head_type':head_type,
        'checkpoint':str(a.checkpoint),'checkpoint_train_rows':checkpoint['train_rows'],
        'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest()}
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(report,indent=2)+'\n')
print('TEST_CROP_EVALUATION',json.dumps(summary),flush=True)
