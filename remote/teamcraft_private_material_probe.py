"""Frozen-Qwen readout check for a causally visible private block crop."""
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model_path = sys.argv[1]
root = Path(sys.argv[2])
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True).cuda().eval()
question = ('Identify the prominent colored Minecraft block near the middle of this image. '
            'Choose exactly one: purple wool, gold ore, coal ore, stone, none. '
            'Answer with only the choice.')
cases = [
    ('partner_oracle_crop', root / 'target_2_bot1.png', (239, 231, 399, 391)),
    ('partner_center_crop', root / 'target_2_bot1.png', (240, 160, 400, 320)),
    ('receiver_private_crop', root / 'target_1_bot2.png', (240, 160, 400, 320)),
]
for name, path, box in cases:
    with Image.open(path) as source:
        crop = source.convert('RGB').crop(box)
    encoded = BytesIO()
    crop.save(encoded, format='JPEG', quality=70)
    frame = Image.open(BytesIO(encoded.getvalue())).convert('RGB')
    message = [{'role': 'user', 'content': [{'type': 'image', 'image': frame},
                                           {'type': 'text', 'text': question}]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[frame], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=14, do_sample=False)
    answer = processor.decode(generated[0, inputs.input_ids.shape[1]:],
                              skip_special_tokens=True).strip()
    print(json.dumps(dict(case=name, bytes=len(encoded.getvalue()), answer=answer)), flush=True)
