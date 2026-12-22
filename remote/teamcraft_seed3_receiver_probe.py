"""Frozen Qwen next-material probe on an actual seed-3 visual exchange."""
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
    model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    local_files_only=True).cuda().eval()


def image(path, box, quality):
    with Image.open(path) as source:
        frame = source.convert("RGB").crop(box)
    buffer = BytesIO()
    frame.save(buffer, format="JPEG", quality=quality)
    return Image.open(BytesIO(buffer.getvalue())).convert("RGB"), len(buffer.getvalue())


request, request_bytes = image(runtime / "output-42894/request_live_bot2.png",
                               (240, 160, 400, 320), 65)
target, target_bytes = image(runtime / "output-42884/view2_baseline.png",
                             (246, 222, 406, 382), 70)
wrong_view, wrong_bytes = image(runtime / "output-42884/view1_baseline.png",
                                (131, 250, 291, 410), 70)
question = ("Image 1 is bot2's live view pointing at a missing build cell. Image 2, "
            "if present, is a teammate's view of the completed target. What block "
            "material should bot2 place in that cell? Choose one of: sandstone, "
            "bricks, end stone, pumpkin, emerald block, oak fence, clay, purple wool, "
            "unknown. Reply with only the material or unknown.")
for name, frames, reply_bytes in [
    ("request_only", [request], 0),
    ("relevant_private_crop", [request, target], target_bytes),
    ("wrong_view_crop", [request, wrong_view], wrong_bytes),
]:
    content = [{"type": "image", "image": frame} for frame in frames]
    content.append({"type": "text", "text": question})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True)
    inputs = processor(text=[prompt], images=frames, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        sequence = model.generate(**inputs, max_new_tokens=18, do_sample=False)
    answer = processor.decode(sequence[0, inputs.input_ids.shape[1]:],
                              skip_special_tokens=True).strip()
    print(json.dumps({"condition": name, "answer": answer,
                      "request_bytes": request_bytes, "reply_bytes": reply_bytes}), flush=True)
