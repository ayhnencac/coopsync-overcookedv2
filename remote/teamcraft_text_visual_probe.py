"""Frozen Qwen probe for text-conditioned reading of a private target crop."""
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


def crop(path, box, quality):
    with Image.open(path) as source:
        image = source.convert("RGB").crop(box)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return Image.open(BytesIO(buffer.getvalue())).convert("RGB"), len(buffer.getvalue())


request, request_bytes = crop(runtime / "output-42855/request_live_bot2.png",
                              (240, 160, 400, 320), 65)
relevant, relevant_bytes = crop(runtime / "output-42844/target_2_bot1.png",
                                (239, 231, 399, 391), 70)
irrelevant, irrelevant_bytes = crop(runtime / "output-42844/target_0_bot1.png",
                                    (239, 231, 399, 391), 70)

prefix = ("Image 1 is the builder's live view with an empty intended build cell near "
          "its center. Image 2 is a teammate's private view of the completed target. "
          "Which block material belongs in that intended cell? Choose only one: "
          "purple wool, gold ore, coal ore, stone, oak planks, oak fence, bricks, "
          "pumpkin, unknown. Reply with only the material or unknown. ")
conditions = [
    ("visual_only", relevant, relevant_bytes, prefix),
    ("text_cued_relevant", relevant, relevant_bytes,
     prefix + "The intended cell is directly below the central gold-colored ore "
     "in image 2; inspect the block at that cell, not the ore above it."),
    ("text_cued_wrong_view", irrelevant, irrelevant_bytes,
     prefix + "The intended cell is directly below the central gold-colored ore "
     "in image 2; inspect the block at that cell, not the ore above it."),
    ("conflicting_cue", relevant, relevant_bytes,
     prefix + "Inspect the gold-colored ore itself in image 2."),
]
for name, reply, reply_bytes, question in conditions:
    frames = [request, reply]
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
