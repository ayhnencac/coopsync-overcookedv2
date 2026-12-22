"""Bounded frozen Qwen2.5-VL-3B reference on the 16-mark sender query."""
import argparse,json,re,time
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from train_adaptive import episodes


def make_image(source,query,highlight):
    panel=128;gap=20;top=28
    canvas=Image.new('RGB',(panel*2+gap*3,panel*2+gap*3+top*2),'white')
    draw=ImageDraw.Draw(canvas)
    row,col=divmod(int(query),4)
    for i in range(4):
        x=gap+(i%2)*(panel+gap);y=gap+top+(i//2)*(panel+gap+top)
        tile=(source[i].permute(1,2,0).clamp(0,1).mul(255).byte().cpu().numpy())
        tile=Image.fromarray(tile,'RGB').resize((panel,panel),Image.Resampling.NEAREST)
        canvas.paste(tile,(x,y))
        draw.text((x+3,y-18),'ABCD'[i],fill='black')
        for k in range(1,4):
            p=k*32;draw.line((x+p,y,x+p,y+panel),fill=(65,65,65),width=1)
            draw.line((x,y+p,x+panel,y+p),fill=(65,65,65),width=1)
        if highlight:
            draw.rectangle((x+col*32,y+row*32,x+(col+1)*32-1,y+(row+1)*32-1),outline=(255,0,180),width=3)
    return canvas


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    processor=AutoProcessor.from_pretrained(a.model_path,local_files_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model_path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    rows=[]
    for i in range(a.n):
        source,_,queries,locations,_=episodes(1,a.seed+i,'cuda',a.noise)
        q=int(queries[0,0]);target=int(locations[0,0]);row,col=divmod(q,4)
        for highlight in (False,True):
            image=make_image(source[0],q,highlight)
            if a.save_examples and i<2:image.save(out/f'example-{i}-{int(highlight)}.png')
            prompt=(f'There are four labeled panels A, B, C, D. Each panel has a 4 by 4 grid of squares. '
                    f'At row {row+1}, column {col+1}, exactly one panel has a light square; the other three have dark squares at that location. '
                    'Compare that square to the other squares of the SAME panel because panel colors differ. '
                    'Which panel has the light square? Reply with exactly one letter: A, B, C, or D.')
            messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
            formatted=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=processor(text=[formatted],images=[image],padding=True,return_tensors='pt').to('cuda')
            started=time.monotonic()
            with torch.inference_mode():generated=model.generate(**inputs,max_new_tokens=12,do_sample=False)
            response=processor.batch_decode(generated[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
            match=re.search(r'\b([ABCD])\b',response.upper())
            prediction='ABCD'.index(match.group(1)) if match else None
            rows.append(dict(i=i,seed=a.seed+i,query=q,target='ABCD'[target],highlight=highlight,response=response,prediction='ABCD'[prediction] if prediction is not None else None,correct=prediction==target,seconds=time.monotonic()-started))
            print(rows[-1],flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows,accuracy={str(h):sum(r['correct'] for r in rows if r['highlight']==h)/a.n for h in (False,True)}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-path',required=True);p.add_argument('--output',required=True);p.add_argument('--n',type=int,default=8);p.add_argument('--seed',type=int,default=237183);p.add_argument('--noise',type=float,default=.1);p.add_argument('--save-examples',action='store_true');run(p.parse_args())
