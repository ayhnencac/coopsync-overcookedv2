"""Frozen Qwen receiver diagnostic for cross-environment AdaLoop crops.

Reference action types are released global-state planner behavior, not an
RGB-only optimal policy or proof of closed-loop communication value.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('manifest', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
report = json.loads(a.manifest.read_text())
rows = report['records']
assert rows and all(r['task'] in ('game_2', 'cook') for r in rows)
methods = ['own_only', 'duplicate_own', 'full_peer']
methods += [k for k in rows[0] if k == 'center' or k.startswith(('linear-depth',
                                                                 'spatial_request-depth'))]
assert all(set(methods[3:]) <= set(r) for r in rows)
processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True).cuda().eval()


def answer(local, message, task):
    choices = 'pick, place, wait, or cut' if task == 'cook' else 'pick, place, or wait'
    content = [{'type': 'image', 'image': local}]
    if message is not None:
        content.append({'type': 'image', 'image': message})
    question = ('You are one player in a cooperative cooking simulation. '
                if task == 'cook' else
                'You are one player in a cooperative puzzle-passing simulation. ')
    question += ('Image 1 is your current camera. '
                 + ('Image 2 is a received RGB message. ' if message is not None else '')
                 + f'Choose your own next physical action type: {choices}. '
                   'Reply with exactly one word.')
    content.append({'type': 'text', 'text': question})
    prompt = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                           tokenize=False, add_generation_prompt=True)
    images = [local] if message is None else [local, message]
    inputs = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
    with torch.inference_mode():
        seq = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    raw = processor.decode(seq[0, inputs.input_ids.shape[1]:],
                           skip_special_tokens=True).strip()
    token = raw.lower().strip(' .,!?\n').split()[0] if raw else ''
    return {'type': token if token in ('pick', 'place', 'wait', 'cut') else 'invalid',
            'raw': raw}

records = []
for i, row in enumerate(rows):
    with Image.open(row['local_rgb']) as source:
        local = source.convert('RGB')
    with Image.open(row['partner_rgb']) as source:
        peer = source.convert('RGB')
    choices = {'own_only': None, 'duplicate_own': local, 'full_peer': peer}
    for method in methods[3:]:
        with Image.open(row[method]['path']) as source:
            choices[method] = source.convert('RGB')
    prediction = {method: answer(local, choices[method], row['task'])
                  for method in methods}
    result = {'task': row['task'], 'seed': row['seed'], 'step': row['step'],
              'receiver': row['receiver'], 'reference': row['reference'],
              'predictions': prediction,
              'sender_bytes': {method: (0 if method == 'own_only' else
                                       row[method]['bytes'] if method in row and
                                       isinstance(row[method], dict) else None)
                               for method in methods}}
    # Original PNG and duplicate-local bytes are not part of a bounded message.
    result['sender_bytes']['full_peer'] = None
    result['sender_bytes']['duplicate_own'] = None
    records.append(result)
    print('RECEIVER_ROW', json.dumps(result), flush=True)


def summarize(group):
    return {'rows': len(group), 'scenes': len({r['seed'] for r in group}),
            'correct': {m: sum(r['predictions'][m]['type'] == r['reference']
                               for r in group) for m in methods},
            'invalid': {m: sum(r['predictions'][m]['type'] == 'invalid'
                               for r in group) for m in methods},
            'mean_crop_bytes': {m: round(sum(r['sender_bytes'][m] for r in group) /
                                         len(group), 1)
                                for m in methods if all(r['sender_bytes'][m] is not None
                                                        for r in group)}}

summary = {'all': summarize(records)}
for task in ('game_2', 'cook'):
    summary[task] = summarize([r for r in records if r['task'] == task])
out = {'methods': methods, 'summary': summary, 'records': records,
       'source_manifest': str(a.manifest),
       'caveat': 'global-state planner imitation, not RGB-only oracle or closed-loop reward'}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, indent=2) + '\n')
print('TRANSFER_RECEIVER_COMPLETE', json.dumps(summary, sort_keys=True), flush=True)
