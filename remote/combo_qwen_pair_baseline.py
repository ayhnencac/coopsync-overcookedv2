"""Frozen-VLM local/partner RGB action-type diagnostic on saved TDW frames."""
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
p.add_argument('--max-steps', type=int, default=6)
args = p.parse_args()
rows = [json.loads(s) for s in args.dataset.read_text().splitlines()]
rows = [r for r in rows if r['step'] <= args.max_steps]
assert rows and all(Path(r[k]).is_file() for r in rows for k in ('local_rgb','partner_rgb'))
processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True).cuda().eval()

def answer(images):
    content = [{'type':'image','image':im} for im in images]
    content.append({'type':'text','text':
        'You are one agent in a two-player puzzle-piece passing game. Image 1 is your current camera. '
        + ('Image 2 is your teammate\'s camera. ' if len(images) == 2 else '')
        + 'Choose your next physical action type: pick, place, or wait. Reply with exactly one word.'})
    prompt = processor.apply_chat_template([{'role':'user','content':content}],
                                           tokenize=False,add_generation_prompt=True)
    inputs = processor(text=[prompt],images=images,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        seq = model.generate(**inputs,max_new_tokens=5,do_sample=False)
    raw = processor.decode(seq[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
    token = raw.lower().strip(' .,!?\n').split()[0] if raw else ''
    return {'raw':raw,'type':token if token in ('pick','place','wait') else 'invalid'}

result = []
for row in rows:
    with Image.open(row['local_rgb']) as f:
        local = f.convert('RGB')
    with Image.open(row['partner_rgb']) as f:
        partner = f.convert('RGB')
    local_only = answer([local])
    duplicate_local = answer([local,local])
    paired = answer([local,partner])
    record = {'task':row['task'],'seed':row['seed'],'step':row['step'],
              'receiver':row['receiver'],'reference':row['next_action'].split()[0],
              'local_only':local_only,'duplicate_local':duplicate_local,'paired':paired}
    result.append(record)
    print(json.dumps(record),flush=True)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(''.join(json.dumps(r)+'\n' for r in result))
print(json.dumps({'rows':len(result),'local_matches':sum(r['local_only']['type']==r['reference'] for r in result),
                  'duplicate_matches':sum(r['duplicate_local']['type']==r['reference'] for r in result),
                  'paired_matches':sum(r['paired']['type']==r['reference'] for r in result),
                  'changed':sum(r['paired']['type']!=r['local_only']['type'] for r in result)}),flush=True)
