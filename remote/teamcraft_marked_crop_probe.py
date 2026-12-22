"""Frozen Qwen receiver probe for an RGB crop with/without a visual pointer."""
import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image,ImageDraw
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

base=sys.argv[1]
manifest=Path(sys.argv[2])
output=Path(sys.argv[3])
crop_only='--crop-only' in sys.argv[4:]
rows=json.loads(manifest.read_text())['eligible_rows']
assert rows and all(r['seed']==31 for r in rows)
choices=sorted({r['material'] for r in rows})
processor=AutoProcessor.from_pretrained(base,local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()

def read(path):
    with Image.open(path) as source:return source.convert('RGB')

def marked(image):
    result=image.copy()
    draw=ImageDraw.Draw(result)
    x,y=result.width//2,result.height//2
    # Small unfilled crosshair: retain the block texture beneath its center.
    for radius in (13,14):
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=(255,25,25),width=2)
    draw.line((x-22,y,x-16,y),fill=(255,25,25),width=3)
    draw.line((x+16,y,x+22,y),fill=(255,25,25),width=3)
    draw.line((x,y-22,x,y-16),fill=(255,25,25),width=3)
    draw.line((x,y+16,x,y+22),fill=(255,25,25),width=3)
    return result

def under_budget(image,request_bytes):
    for quality in (70,60,50,40):
        encoded=io.BytesIO()
        image.save(encoded,format='JPEG',quality=quality)
        if request_bytes+len(encoded.getvalue())<=16000:
            return Image.open(io.BytesIO(encoded.getvalue())).convert('RGB'),len(encoded.getvalue())
    raise ValueError('Marked RGB message exceeds 16 KB even at quality 40')

def response(request,reply,mark):
    content=[{'type':'image','image':request}]
    if reply is not None:content.append({'type':'image','image':reply})
    question=('You are building a Minecraft target with a teammate. Image 1 shows the empty cell '
              'you point at. ')
    if reply is not None:
        question+=('Image 2 is a teammate-sent crop of the goal structure. '
                   +('The red crosshair marks the relevant block. ' if mark else
                     'The relevant block is at the center of the crop. '))
    question+=('Which material belongs in the pointed empty cell? Choose exactly one: '
               +', '.join(choices)+'. Reply with only the material name.')
    content.append({'type':'text','text':question})
    prompt=processor.apply_chat_template([{'role':'user','content':content}],
                                         tokenize=False,add_generation_prompt=True)
    images=[request]+([reply] if reply is not None else [])
    inp=processor(text=[prompt],images=images,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out=model.generate(**inp,max_new_tokens=15,do_sample=False)
    return processor.decode(out[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip()

def response_crop(crop,mark):
    question=('This is a cropped Minecraft target-goal image. '
              + ('A red crosshair marks the block to identify. ' if mark else
                 'Identify the block at the center. ')
              + 'Which material is it? Choose exactly one: '
              + ', '.join(choices)+'. Reply with only the material name.')
    content=[{'type':'image','image':crop},{'type':'text','text':question}]
    prompt=processor.apply_chat_template([{'role':'user','content':content}],
                                         tokenize=False,add_generation_prompt=True)
    inp=processor(text=[prompt],images=[crop],return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out=model.generate(**inp,max_new_tokens=15,do_sample=False)
    return processor.decode(out[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip()

results=[]
for i,row in enumerate(rows):
    request=read(row['request_rgb'])
    crop=read(row['oracle_reply_rgb'])
    wrong=read(rows[(i+1)%len(rows)]['oracle_reply_rgb'])
    pointer,pointer_bytes=under_budget(marked(crop),row['request_bytes'])
    wrong_pointer,_=under_budget(marked(wrong),row['request_bytes'])
    record={'seed':row['seed'],'index':row['index'],'reference':row['material'],
            'plain_crop_only':response_crop(crop,False),
            'marked_crop_only':response_crop(pointer,True),
            'wrong_marked_crop_only':response_crop(wrong_pointer,True),
            'marked_reply_bytes':pointer_bytes}
    if not crop_only:
        record.update(request_only=response(request,None,False),
                      plain_crop=response(request,crop,False),
                      marked_crop=response(request,pointer,True),
                      wrong_marked_crop=response(request,wrong_pointer,True))
    results.append(record)
    print(json.dumps(record),flush=True)
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(''.join(json.dumps(r)+'\n' for r in results))
def correct(value,reference):return value.lower().replace(' ','_').strip(' .,!')==reference
keys=('plain_crop_only','marked_crop_only','wrong_marked_crop_only') if crop_only else (
    'request_only','plain_crop','marked_crop','wrong_marked_crop',
    'plain_crop_only','marked_crop_only','wrong_marked_crop_only')
print(json.dumps({'rows':len(results),**{k:sum(correct(r[k],r['reference']) for r in results)
                                   for k in keys}}),flush=True)
