"""Ask frozen VLM which candidate block materials survive a bounded RGB crop."""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

model_path = sys.argv[1]
image_dir = Path(sys.argv[2])
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
    local_files_only=True).cuda().eval()
question = ('Look only at the small central Minecraft block structure, not the surrounding world. '
            'Which of these materials can you actually see: coal ore, stone, purple wool, gold ore? '
            'Answer with only a comma-separated list of visible choices, or none. Do not guess hidden blocks.')
for path in sorted(image_dir.glob('target_*.png')):
    with Image.open(path) as source:
        image = source.convert('RGB')
    width, height = image.size
    crop = image if '--full' in sys.argv else image.crop(
        ((width - 160)//2, (height - 160)//2,
         (width + 160)//2, (height + 160)//2))
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': crop},
                                            {'type': 'text', 'text': question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[crop], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=35, do_sample=False)
    answer = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(json.dumps(dict(image=path.name, mode='full' if '--full' in sys.argv else 'crop',
                          answer=answer)), flush=True)
