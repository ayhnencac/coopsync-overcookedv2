"""Frozen receiver check: isolate and enlarge the target-block RGB texture."""
import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

base=sys.argv[1]
manifest=Path(sys.argv[2])
output=Path(sys.argv[3])
rows=json.loads(manifest.read_text())['eligible_rows']
assert rows and all(r['seed']==31 for r in rows)
choices=sorted({r['material'] for r in rows})
processor=AutoProcessor.from_pretrained(base,local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()

def read(path):
    with Image.open(path) as source:return source.convert('RGB')

def swatch(crop):
    assert crop.size==(160,160)
    return crop.crop((48,48,112,112)).resize((256,256),Image.Resampling.NEAREST)

def budgeted_jpeg(image,request_bytes):
    for quality in (70,60,50,40,30):
        buffer=io.BytesIO()
        image.save(buffer,format='JPEG',quality=quality)
        if request_bytes+len(buffer.getvalue())<=16000:
            decoded=Image.open(io.BytesIO(buffer.getvalue())).convert('RGB')
            return decoded,len(buffer.getvalue())
    raise ValueError('RGB swatch exceeds the 16 KB request/reply budget')

def answer(image,kind):
    question=(('This image is an enlarged RGB texture patch from the center of one '
               'Minecraft target block. ') if kind=='swatch' else
              ('This image is a cropped Minecraft target structure. '
               'Identify the material of the block at the exact center. '))
    question+='Choose exactly one material: '+', '.join(choices)+'. Reply with only its name.'
    content=[{'type':'image','image':image},{'type':'text','text':question}]
    prompt=processor.apply_chat_template([{'role':'user','content':content}],
                                         tokenize=False,add_generation_prompt=True)
    inp=processor(text=[prompt],images=[image],return_tensors='pt').to('cuda')
    with torch.inference_mode():
        seq=model.generate(**inp,max_new_tokens=15,do_sample=False)
    return processor.decode(seq[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip()

out=[]
for i,row in enumerate(rows):
    plain=read(row['oracle_reply_rgb'])
    patch,size=budgeted_jpeg(swatch(plain),row['request_bytes'])
    wrong,_=budgeted_jpeg(swatch(read(rows[(i+1)%len(rows)]['oracle_reply_rgb'])),
                          row['request_bytes'])
    record={'seed':row['seed'],'index':row['index'],'reference':row['material'],
            'plain_center':answer(plain,'plain'),
            'texture_swatch':answer(patch,'swatch'),
            'wrong_texture_swatch':answer(wrong,'swatch'),
            'swatch_reply_bytes':size}
    out.append(record)
    print(json.dumps(record),flush=True)
output.write_text(''.join(json.dumps(r)+'\n' for r in out))
def correct(v,label):return v.lower().replace(' ','_').strip(' .,!')==label
print(json.dumps({'rows':len(out),**{k:sum(correct(r[k],r['reference']) for r in out)
                                  for k in ('plain_center','texture_swatch','wrong_texture_swatch')}}),flush=True)
