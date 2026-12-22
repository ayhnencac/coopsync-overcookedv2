"""Run the released Qwen AdaLoop vision span with an external RGB request.

This is an integration check on base Qwen weights. AdaLN modules start at
identity; no task model is trained and no benchmark score is claimed.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "adaloop/common"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "visro"))

import torch
from PIL import Image
from transformers import AutoProcessor

from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration
from partner_visual_conditioner import PartnerVisualConditioner


base = sys.argv[1]
runtime = Path(sys.argv[2])
processor = AutoProcessor.from_pretrained(base, local_files_only=True)
spec = {"variant": "a", "adaptive_span": [2, 14], "train_depth": 3,
        "vision_round_mode": "latent_carry",
        "conditioner": {"mode": "question", "hidden_size": 512,
                        "attention_heads": 8}}
model = AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
    base, adaloop_config=spec, torch_dtype=torch.bfloat16,
    attn_implementation="sdpa", local_files_only=True).cuda().eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)


def pixels(path, box):
    with Image.open(path) as source:
        image = source.convert("RGB").crop(box)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Inspect this view."}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=True)
    batch = processor(text=[prompt], images=[image], return_tensors="pt")
    return batch["pixel_values"].cuda(), batch["image_grid_thw"].cuda()


request_a, grid_a = pixels(runtime / "output-42855/request_live_bot2.png",
                           (240, 160, 400, 320))
request_b, grid_b = pixels(runtime / "output-42894/request_live_bot2.png",
                           (240, 160, 400, 320))
sender, sender_grid = pixels(runtime / "output-42844/target_2_bot1.png",
                             (239, 231, 399, 391))
visual = model.adaptive_visual
with torch.inference_mode():
    tokens_a = visual.patch_embed(request_a.to(dtype=visual.dtype)).unsqueeze(0)
    tokens_b = visual.patch_embed(request_b.to(dtype=visual.dtype)).unsqueeze(0)
conditioner = PartnerVisualConditioner(
    visual_width=tokens_a.shape[-1],
    lm_width=model.config.text_config.hidden_size).cuda().eval()


def run(tokens):
    mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
    condition = conditioner(tokens, mask)
    with torch.no_grad():
        states = model.collect_vision_features(sender, sender_grid, condition,
                                                depths=(1, 2, 3))
    return condition.detach(), [state.detach() for state in states]


condition_a, states_a = run(tokens_a)
condition_b, states_b = run(tokens_b)
assert len(states_a) == 3 and all(s.shape == states_a[0].shape for s in states_a)
print(json.dumps({
    "condition_shape": list(condition_a.shape),
    "readout_shape": list(states_a[0].shape),
    "request_condition_l2": float(torch.linalg.vector_norm(condition_a - condition_b)),
    "depth1_to_3_readout_l2": float(torch.linalg.vector_norm(states_a[0] - states_a[2])),
    "request_change_depth3_l2": float(torch.linalg.vector_norm(states_a[2] - states_b[2])),
    "trained": False,
}), flush=True)
