"""Persistent TeamCraft-trained AdaLoop crop sender for live COMBO frames.

Input lines: {"request": path, "sender": path, "output": path,
              "mode": "model"|"center"|"duplicate"}.
Output lines: {"path": path, "bytes": int, "box": [x0,y0,x1,y1]}.
The model is frozen; this is a cross-environment closed-loop test, not COMBO training.
"""
import json
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'adaloop/common'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'visro'))

import torch
from PIL import Image
from transformers import AutoProcessor
from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration
from partner_visual_conditioner import PartnerVisualConditioner
from spatial_request_crop_head import SpatialRequestCropHead

base, checkpoint = sys.argv[1:3]
processor = AutoProcessor.from_pretrained(base, local_files_only=True)
state = torch.load(checkpoint, map_location='cpu', weights_only=False)
spec = state['spec']
depth = int(spec['train_depth'])
assert depth in (1, 3) and state.get('head_type') == 'spatial_request'
model = AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
    base, adaloop_config=spec, torch_dtype=torch.bfloat16,
    attn_implementation='sdpa', local_files_only=True).cuda().eval()
missing, unexpected = model.load_state_dict(state['adaln'], strict=False)
assert not unexpected and all('.adaln.' not in name for name in missing)
visual = model.adaptive_visual


def encode(image):
    prompt = processor.apply_chat_template([{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': 'Inspect this view.'}]}],
        tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[image], return_tensors='pt')
    return batch['pixel_values'].cuda(), batch['image_grid_thw'].cuda()


with torch.no_grad():
    sample = Image.new('RGB', (128, 128), (128, 128, 128))
    patch_width = visual.patch_embed(encode(sample)[0].to(dtype=visual.dtype)).shape[-1]
conditioner = PartnerVisualConditioner(patch_width,
    model.config.text_config.hidden_size).cuda().eval()
conditioner.load_state_dict(state['conditioner'])
head = SpatialRequestCropHead(state['head']['query.weight'].shape[1],
                              state['request_width']).cuda().eval()
head.load_state_dict(state['head'])


def run(row):
    mode = row['mode']
    assert mode in ('model', 'center', 'duplicate')
    with Image.open(row['sender'] if mode != 'duplicate' else row['request']) as source:
        image = source.convert('RGB')
    assert image.size == (128, 128)
    center = (64.0, 64.0)
    if mode == 'model':
        with Image.open(row['request']) as source:
            request = source.convert('RGB')
        assert request.size == (128, 128)
        with torch.no_grad():
            req, req_grid = encode(request)
            sender, sender_grid = encode(image)
            tokens = visual.patch_embed(req.to(dtype=visual.dtype)).unsqueeze(0)
            cond = conditioner(tokens, torch.ones(tokens.shape[:2],
                         dtype=torch.bool, device='cuda'))
            states = model.collect_vision_features(sender, sender_grid, cond,
                                                    depths=tuple(range(1, depth + 1)))
            gh, gw = int(sender_grid[0, 1]) // 2, int(sender_grid[0, 2]) // 2
            rh, rw = int(req_grid[0, 1]), int(req_grid[0, 2])
            logits = head(states[-1], tokens, (gh, gw), (rh, rw)).flatten()
            idx = int(logits.argmax().item())
            center = ((idx % gw + .5) / gw * 128, (idx // gw + .5) / gh * 128)
    width = 64
    x = max(0, min(128 - width, round(center[0] - width / 2)))
    y = max(0, min(128 - width, round(center[1] - width / 2)))
    box = [x, y, x + width, y + width]
    stream = BytesIO()
    image.crop(tuple(box)).save(stream, format='JPEG', quality=65)
    payload = stream.getvalue()
    if len(payload) > 8000:
        raise ValueError('Crop exceeds 8 KB reply cap')
    destination = Path(row['output'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {'path': str(destination), 'bytes': len(payload), 'box': box,
            'center': center, 'mode': mode}


for line in sys.stdin:
    try:
        print(json.dumps(run(json.loads(line))), flush=True)
    except Exception as exc:
        print(json.dumps({'error': repr(exc)}), flush=True)
