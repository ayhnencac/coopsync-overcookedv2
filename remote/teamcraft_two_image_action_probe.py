"""Frozen-VLM counterfactual on saved TeamCraft RGB request/reply images."""
import json
import sys
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model_path = sys.argv[1]
runtime = Path(sys.argv[2])
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True).cuda().eval()


def channel_image(path, box, quality):
    with Image.open(path) as source:
        image = source.convert('RGB').crop(box)
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    return Image.open(BytesIO(buffer.getvalue())).convert('RGB'), len(buffer.getvalue())


request, request_bytes = channel_image(
    runtime / 'output-42855/request_live_bot2.png', (240, 160, 400, 320), 65)
relevant, relevant_bytes = channel_image(
    runtime / 'output-42844/target_2_bot1.png', (239, 231, 399, 391), 70)
other_view, other_bytes = channel_image(
    runtime / 'output-42844/target_0_bot1.png', (239, 231, 399, 391), 70)
question = ('Image 1 is bot2 looking at an empty Minecraft build cell with its center crosshair. '
            'Image 2, if supplied, is a teammate view of the completed target structure. '
            'What material should bot2 place at that cell? Choose exactly one of: purple wool, '
            'gold ore, coal ore, stone, oak planks, oak fence, bricks, pumpkin, unknown. '
            'Answer with only the material or unknown.')
for name, reply, reply_bytes in [
    ('request_only', None, 0),
    ('relevant_top_view', relevant, relevant_bytes),
    ('other_side_view', other_view, other_bytes),
]:
    frames = [request] + ([reply] if reply is not None else [])
    content = [{'type': 'image', 'image': frame} for frame in frames]
    content.append({'type': 'text', 'text': question})
    prompt = processor.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=frames, return_tensors='pt').to('cuda')
    with torch.inference_mode():
        sequence = model.generate(**inputs, max_new_tokens=18, do_sample=False)
    answer = processor.decode(sequence[0, inputs.input_ids.shape[1]:],
                              skip_special_tokens=True).strip()
    print(json.dumps(dict(condition=name, request_bytes=request_bytes,
                          reply_bytes=reply_bytes, answer=answer)), flush=True)
