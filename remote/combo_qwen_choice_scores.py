"""Compare fixed action-token logits under local, duplicate and partner RGB."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('dataset', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--max-steps', type=int, default=5)
args = p.parse_args()
rows = [json.loads(x) for x in args.dataset.read_text().splitlines()]
rows = [x for x in rows if x['step'] <= args.max_steps]
assert rows and all(Path(x[k]).is_file() for x in rows for k in ('local_rgb','partner_rgb'))
processor = AutoProcessor.from_pretrained(args.model,local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
names = ('pick','place','wait')
ids = [processor.tokenizer.encode(n,add_special_tokens=False) for n in names]
assert all(len(i)==1 for i in ids), ids
ids = [i[0] for i in ids]

def score(images):
    content = [{'type':'image','image':im} for im in images]
    content.append({'type':'text','text':
        'You are one agent in a two-player puzzle-piece passing game. Image 1 is your current camera. '
        + ('Image 2 is your teammate\'s camera. ' if len(images)==2 else '')
        + 'Choose your next physical action type: pick, place, or wait. Reply with exactly one word.'})
    prompt = processor.apply_chat_template([{'role':'user','content':content}],
                                           tokenize=False,add_generation_prompt=True)
    inp = processor(text=[prompt],images=images,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        logits = model(**inp).logits[0,-1,ids].float()
    probabilities = logits.softmax(-1).tolist()
    return {'type':names[logits.argmax().item()],
            'probabilities':dict(zip(names,probabilities))}

out=[]
for row in rows:
    with Image.open(row['local_rgb']) as f: own=f.convert('RGB')
    with Image.open(row['partner_rgb']) as f: peer=f.convert('RGB')
    result={'seed':row['seed'],'step':row['step'],'receiver':row['receiver'],
            'reference':row['next_action'].split()[0],
            'local_only':score([own]),'partner_only':score([peer]),
            'duplicate_local':score([own,own]),
            'paired':score([own,peer])}
    out.append(result)
    print(json.dumps(result),flush=True)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(''.join(json.dumps(x)+'\n' for x in out))
print(json.dumps({'rows':len(out),**{k+'_matches':sum(x[k]['type']==x['reference'] for x in out)
                               for k in ('local_only','duplicate_local','paired')},
                  'partner_vs_duplicate_changed':sum(x['paired']['type']!=x['duplicate_local']['type'] for x in out)}),flush=True)
