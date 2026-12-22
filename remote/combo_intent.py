"""Predict the partner's coarse next action from private RGB on a planner trajectory."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

parser = argparse.ArgumentParser()
parser.add_argument("runtime", type=Path)
parser.add_argument("job")
parser.add_argument("model")
parser.add_argument("--task", choices=["game_2","cook"],default="game_2")
parser.add_argument("--steps", type=int, default=2)
args = parser.parse_args()
prefix = "full-game" if args.task == "game_2" else "full-cook"
log = args.runtime / f"{prefix}-{args.job}.log"
episode = args.runtime / f"episode-{args.job}-{args.task}"
events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
steps = [e for e in events if "actions" in e]
processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model,torch_dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).cuda().eval()

def ask(img, prompt, limit):
    content = [{"type":"image","image":img},{"type":"text","text":prompt}]
    template = processor.apply_chat_template([{"role":"user","content":content}], tokenize=False,add_generation_prompt=True)
    inputs = processor(text=[template],images=[img],return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs,max_new_tokens=limit,do_sample=False)
    return processor.decode(out[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()

# These sampled actions move at least one agent, producing seven new saved frames each.
frames = sorted((episode/"0").glob("img_*.png"))
assert args.steps >= 1 and len(frames) >= 1+7*(args.steps-1)
assert [s["step"] for s in steps[:args.steps]] == list(range(1,args.steps+1))
assert all(any(v != "wait" for v in e["actions"].values()) for e in steps[:args.steps-1])
for i, step in enumerate(steps[:args.steps]):
    frame = frames[7*i]
    for receiver in ("0","1"):
        sender = str(1-int(receiver))
        own = Image.open(episode/receiver/frame.name).convert("RGB")
        partner = Image.open(episode/sender/frame.name).convert("RGB")
        prompt = "Two players are assembling a tabletop puzzle. Predict the other player's next action: A pick up a piece, B place a held piece, C wait. Reply only A, B or C."
        evidence = "Describe whether you are holding a puzzle piece or reaching for one, using only visible evidence."
        if args.task == "cook":
            prompt = "Two players are preparing food together. Predict the other player's next action: A pick up an ingredient, B place a held ingredient, C wait. Reply only A, B or C."
            evidence = "Describe whether you are holding an ingredient or reaching for one, using only visible evidence."
        draft = ask(partner,evidence,24)
        revision = ask(partner,"Reinspect your hands and the visible objects. Correct this description briefly: "+draft,24)
        target = step["actions"][sender].split()[0]
        label = {"pick":"A","place":"B","wait":"C"}[target]
        for method,packet in [("silent",""),("one",draft),("two",revision)]:
            packet = packet.encode()[:80].decode(errors="ignore")
            answer = ask(own,prompt+("\nPartner's report: "+packet if packet else ""),4)
            print(json.dumps(dict(step=step["step"],receiver=receiver,frame=frame.name,method=method,label=label,
                answer=answer,correct=answer[:1]==label,bytes=len(packet.encode()))),flush=True)
