"""Check real TeamCraft image grids before training the spatial AdaLoop head."""
import json
import sys
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

base = sys.argv[1]
manifest = json.loads(Path(sys.argv[2]).read_text())
processor = AutoProcessor.from_pretrained(base, local_files_only=True)
results = {}
for split in ('train', 'validation', 'test'):
    row = manifest['splits'][split][0]
    results[split] = {}
    for key in ('request_rgb', 'sender_goal_rgb'):
        with Image.open(row[key]) as source:
            image = source.convert('RGB')
        content = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': 'Inspect this view.'}]}]
        prompt = processor.apply_chat_template(content, tokenize=False,
                                               add_generation_prompt=True)
        batch = processor(text=[prompt], images=[image], return_tensors='pt')
        t, h, w = map(int, batch['image_grid_thw'][0])
        patches = int(batch['pixel_values'].shape[0])
        assert t == 1 and patches == h * w and h % 2 == w % 2 == 0
        results[split][key] = {'image_size': image.size,
                               'patch_grid': [h, w], 'patches': patches,
                               'merged_grid': [h // 2, w // 2]}
print(json.dumps(results, sort_keys=True))
