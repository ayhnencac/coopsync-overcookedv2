"""Cross-environment AdaLoop sender crop diagnostic on logged COMBO RGB.

The TeamCraft-trained sender is frozen. This does not train on COMBO and the
released planner's action traces are not an RGB-only oracle.
"""
import argparse
from collections import defaultdict
from io import BytesIO
import gc
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'adaloop/common'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'visro'))

import torch
from torch import nn
from PIL import Image
from transformers import AutoProcessor
from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration
from partner_visual_conditioner import PartnerVisualConditioner
from spatial_request_crop_head import SpatialRequestCropHead

p = argparse.ArgumentParser()
p.add_argument('base')
p.add_argument('output_dir', type=Path)
p.add_argument('--dataset', type=Path, action='append', required=True)
p.add_argument('--checkpoint', type=Path, action='append', required=True)
p.add_argument('--crop-size', type=int, default=64)
a = p.parse_args()
assert a.crop_size in (64, 96)
rows = []
for dataset in a.dataset:
    rows.extend(json.loads(line) for line in dataset.read_text().splitlines()
                if line.startswith('{'))
assert rows and all(r['task'] in ('game_2', 'cook') for r in rows)
assert all(Path(r[k]).is_file() for r in rows for k in ('local_rgb', 'partner_rgb'))
keys = [(r['task'], r['seed'], r['step'], r['receiver']) for r in rows]
assert len(keys) == len(set(keys))
for row in rows:
    row['reference'] = row['next_action'].split()[0]
    assert row['reference'] in ('pick', 'place', 'wait', 'cut')

request_override = {}
by_agent = defaultdict(list)
for i, row in enumerate(rows):
    by_agent[row['task'], row['seed'], row['receiver']].append(i)
for indices in by_agent.values():
    if len(indices) > 1:
        for j, i in enumerate(indices):
            request_override[i] = indices[(j + 1) % len(indices)]
assert len(request_override) == len(rows)

a.output_dir.mkdir(parents=True, exist_ok=True)
processor = AutoProcessor.from_pretrained(a.base, local_files_only=True)
encoded = {}
images = {}
for row in rows:
    for field in ('local_rgb', 'partner_rgb'):
        path = row[field]
        if path in encoded:
            continue
        with Image.open(path) as source:
            image = source.convert('RGB')
        assert image.size == (128, 128)
        images[path] = image
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': 'Inspect this view.'}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True)
        batch = processor(text=[prompt], images=[image], return_tensors='pt')
        encoded[path] = (batch['pixel_values'].cuda(), batch['image_grid_thw'].cuda())


def crop(source, center, path):
    width = a.crop_size
    x = max(0, min(128 - width, round(center[0] - width / 2)))
    y = max(0, min(128 - width, round(center[1] - width / 2)))
    rgb = source.crop((x, y, x + width, y + width))
    stream = BytesIO()
    rgb.save(stream, format='JPEG', quality=65)
    path.write_bytes(stream.getvalue())
    return {'path': str(path), 'bytes': len(stream.getvalue()),
            'box': [x, y, x + width, y + width], 'center': center}

records = []
for i, row in enumerate(rows):
    key = f"{row['task']}-{row['seed']}-{row['step']}-{row['receiver']}"
    source = images[row['partner_rgb']]
    record = {k: row[k] for k in ('task', 'seed', 'step', 'receiver', 'reference',
                                  'local_rgb', 'partner_rgb')}
    record['center'] = crop(source, (64, 64), a.output_dir / f'{key}-center.jpg')
    records.append(record)

for checkpoint_path in a.checkpoint:
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    spec = state['spec']
    depths = int(spec['train_depth'])
    assert depths in (1, 3)
    model = AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
        a.base, adaloop_config=spec, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True).cuda().eval()
    missing, unexpected = model.load_state_dict(state['adaln'], strict=False)
    assert not unexpected and all('.adaln.' not in n for n in missing)
    visual = model.adaptive_visual
    with torch.no_grad():
        sample = next(iter(encoded.values()))[0]
        patch_width = visual.patch_embed(sample.to(dtype=visual.dtype)).shape[-1]
    conditioner = PartnerVisualConditioner(patch_width,
                  model.config.text_config.hidden_size).cuda().eval()
    conditioner.load_state_dict(state['conditioner'])
    head_type = state.get('head_type', 'linear')
    if head_type == 'spatial_request':
        head = SpatialRequestCropHead(state['head']['query.weight'].shape[1],
                                     state['request_width']).cuda().eval()
    else:
        assert head_type == 'linear'
        head = nn.Linear(state['head']['weight'].shape[1], 1).cuda().eval()
    head.load_state_dict(state['head'])
    name = f'{head_type}-depth{depths}-{checkpoint_path.stem.rsplit("-", 1)[-1]}'

    def center_for(row, override=None):
        request_path = row['local_rgb'] if override is None else override['local_rgb']
        req, req_grid = encoded[request_path]
        sender, sender_grid = encoded[row['partner_rgb']]
        with torch.no_grad():
            tokens = visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
            cond = conditioner(tokens, torch.ones(tokens.shape[:2],
                                         dtype=torch.bool, device='cuda'))
            states = model.collect_vision_features(sender, sender_grid, cond,
                                                    depths=tuple(range(1, depths + 1)))
            gh, gw = int(sender_grid[0, 1]) // 2, int(sender_grid[0, 2]) // 2
            if head_type == 'spatial_request':
                rh, rw = int(req_grid[0, 1]), int(req_grid[0, 2])
                logits = head(states[-1], tokens, (gh, gw), (rh, rw)).flatten()
            else:
                logits = head(states[-1].float()).flatten()
            idx = int(logits.argmax().item())
        return ((idx % gw + .5) / gw * 128, (idx // gw + .5) / gh * 128)

    for i, row in enumerate(rows):
        key = f"{row['task']}-{row['seed']}-{row['step']}-{row['receiver']}"
        source = images[row['partner_rgb']]
        records[i][name] = crop(source, center_for(row),
                                a.output_dir / f'{key}-{name}.jpg')
        records[i][name + '_shuffle'] = crop(source, center_for(row, rows[request_override[i]]),
                                a.output_dir / f'{key}-{name}-shuffle.jpg')
        if (i + 1) % 4 == 0:
            print('CROP_PROGRESS', name, i + 1, len(rows), flush=True)
    del model, visual, conditioner, head, state
    gc.collect()
    torch.cuda.empty_cache()

report = {'records': records, 'crop_size': a.crop_size,
          'checkpoints': [str(c) for c in a.checkpoint],
          'datasets': [str(d) for d in a.dataset],
          'dataset_sha256': {str(d): hashlib.sha256(d.read_bytes()).hexdigest()
                             for d in a.dataset}}
(a.output_dir / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
print('TRANSFER_CROP_COMPLETE', json.dumps({'rows': len(rows),
      'models': len(a.checkpoint), 'output': str(a.output_dir / 'manifest.json')}), flush=True)
