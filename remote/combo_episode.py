"""Exercise a two-agent COMBO task with an explicitly launched TDW renderer."""
import argparse
from io import BytesIO
from copy import deepcopy
import json
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["cook", "game_2"])
parser.add_argument("runtime", type=Path)
parser.add_argument("--episode-index", type=int, default=0)
parser.add_argument("--steps", type=int, default=1)
parser.add_argument("--planner", action="store_true")
parser.add_argument("--reroute", choices=["none", "local", "joint", "visual1", "visual2", "visual_adaptive", "peer_rgb", "peer_rgb_one_wait", "peer_rgb_one_wait_duplicate", "adaloop_one_wait", "adaloop_one_wait_center", "adaloop_one_wait_duplicate", "adaloop_one_wait_wrong_request"], default="none")
parser.add_argument("--help-policy", choices=["none","always","visual1","visual2","visual_adaptive","visual_on_demand","peer_rgb","peer_rgb_duplicate","adaloop","adaloop_center","adaloop_duplicate","adaloop_wrong_request"],default="none")
args = parser.parse_args()
if args.help_policy != "none" and (args.task != "cook" or not args.planner):
    parser.error("help policies require the cooking planner")
if args.reroute != "none" and (args.task != "game_2" or not args.planner):
    parser.error("rerouting requires the two-player puzzle planner")
if args.steps < 1:
    parser.error("--steps must be positive")
runtime = args.runtime.resolve()
sys.path.insert(0, str(Path.cwd()))
from envs.tdw_gym import TDW

output = runtime / ("episode-" + os.environ["SLURM_JOB_ID"] + "-" + args.task)
output.mkdir()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
process = subprocess.Popen([str(runtime/"unity/TDW/TDW.x86_64"), "-port "+str(port),
                            "-screen-fullscreen", "0", "-screen-width", "128", "-screen-height", "128",
                            "-force-glcore", "-logFile", str(output/"player.log")])
visual = None
crop_sender = None
try:
    env = TDW(task=args.task, port=port, number_of_agents=2, screen_size=128,
              launch_build=False, max_steps=args.steps, is_test=True)
    episodes = json.loads(Path("dataset/test.json").read_text())
    if not 0 <= args.episode_index < len(episodes):
        raise ValueError("Episode index outside the released test set")
    seed = episodes[args.episode_index]["seed"]
    obs, info = env.reset(seed=seed, options={"output_dir":str(output),"save_img":True})
    shapes = []
    for agent in ("0","1"):
        with Image.open(obs[agent]["rgb"]) as img:
            rgb = np.asarray(img.convert("RGB"))
        assert rgb.shape==(128,128,3) and rgb.std()>1
        shapes.append(list(rgb.shape))
    initial_count, initial_total, initial_success = env.controller.check_goal()
    print(json.dumps(dict(seed=seed, initial_goal=[initial_count, initial_total, initial_success], views=shapes), default=float), flush=True)
    policies = []
    if args.planner:
        sys.path.insert(0, str(Path.cwd() / "agents"))
        from cook_plan_agent import CookPlanAgent
        from game_plan_agent import GamePlanAgent
        logger = logging.getLogger("combo")
        for index in range(2):
            if args.task == "cook":
                policy = CookPlanAgent(index, logger, str(output))
            else:
                policy = GamePlanAgent(index, logger, str(output), fix_clockwise=True)
            policy.reset(obs[str(index)], info, output_dir=str(output))
            policies.append(policy)
    mode = args.help_policy if args.task == "cook" else args.reroute
    crop_mode = mode.startswith("adaloop")
    if crop_mode:
        crop_sender = subprocess.Popen([os.environ["COMBO_CROP_PYTHON"],
            str(runtime.parent.parent/"adaloop/combo_adaloop_stream.py"), os.environ["COMBO_CROP_BASE"],
            os.environ["COMBO_CROP_CHECKPOINT"]], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True)
        def send_crop(request, sender, destination):
            variant = "duplicate" if mode.endswith("duplicate") else ("center" if mode.endswith("center") else "model")
            crop_sender.stdin.write(json.dumps(dict(request=request, sender=sender,
                output=str(destination), mode=variant)) + "\n")
            crop_sender.stdin.flush()
            answer = json.loads(crop_sender.stdout.readline())
            if "error" in answer:
                raise RuntimeError(answer["error"])
            crop_metadata.append(answer)
            return answer
    if mode.startswith("visual") or mode.startswith("adaloop") or mode in ("peer_rgb", "peer_rgb_duplicate", "peer_rgb_one_wait", "peer_rgb_one_wait_duplicate"):
        visual = subprocess.Popen([os.environ["COMBO_VOTE_PYTHON"], str(runtime/"combo_visual_vote.py"),
                                   os.environ["COMBO_VOTE_MODEL"]], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,text=True)
        def inspect(filename):
            visual.stdin.write(json.dumps([filename, "adaptive" if mode=="visual_adaptive" else mode=="visual2", args.task])+"\n")
            visual.stdin.flush()
            return json.loads(visual.stdout.readline())
        def inspect_peer(own, peer, task_override=None):
            visual.stdin.write(json.dumps(["pair", own, peer, task_override or args.task])+"\n")
            visual.stdin.flush()
            return json.loads(visual.stdout.readline())
    bits = 0
    rgb_bytes = 0
    visual_reads = 0
    for step in range(args.steps):
        crop_metadata = []
        print(json.dumps(dict(step=step+1,
                              decision_rgb_paths={agent: str(Path(obs[agent]["rgb"]).resolve())
                                                  for agent in ("0", "1")})), flush=True)
        peer_frames = {}
        if mode in ("peer_rgb", "peer_rgb_duplicate", "adaloop", "adaloop_center", "adaloop_duplicate", "adaloop_wrong_request"):
            for i in range(2):
                if crop_mode:
                    sender = i if mode.endswith("duplicate") else 1-i
                    request = obs[str(sender)]["rgb"] if mode.endswith("wrong_request") else obs[str(i)]["rgb"]
                    answer = send_crop(request, obs[str(sender)]["rgb"],
                        output / f"peer-step-{step+1}-agent-{i}.jpg")
                    peer_frames[i] = answer['path']
                    rgb_bytes += answer['bytes']
                    continue
                with Image.open(obs[str(i)]["rgb"]) as source:
                    frame = source.convert("RGB")
                encoded = BytesIO()
                frame.save(encoded,format="JPEG",quality=65)
                payload = encoded.getvalue()
                if len(payload) > 12000:
                    raise ValueError("RGB frame exceeds 12 KB channel budget")
                filename = output / f"peer-step-{step+1}-agent-{i}.jpg"
                filename.write_bytes(payload)
                peer_frames[i] = str(filename)
                rgb_bytes += len(payload)
        votes = []
        flipped_help_actions = {}
        query_flags = []
        if args.help_policy != "none":
            requests = [True, True]
            if visual is not None:
                query_flags = [True, True]
                if mode == "visual_on_demand":
                    for i, policy in enumerate(policies):
                        prompts = []
                        for help_bit in (False, True):
                            branch = deepcopy(policy)
                            branch.is_altruism = help_bit
                            prompts.append(branch.act(deepcopy(obs[str(i)]))["prompt"])
                        query_flags[i] = prompts[0] != prompts[1]
                    bits += 2  # Each receiver explicitly sends a query/no-query flag.
                votes = [(inspect_peer(obs[str(i)]["rgb"],peer_frames[i if crop_mode or mode == "peer_rgb_duplicate" else 1-i]) if mode in ("peer_rgb", "peer_rgb_duplicate") or crop_mode else inspect(obs[str(i)]["rgb"])) if query_flags[1-i] else (None, 0)
                         for i in range(2)]
                requests = [bool(v) for v, _ in votes]
                visual_reads += sum(n for _, n in votes)
                if mode not in ("peer_rgb", "peer_rgb_duplicate") and not crop_mode:
                    bits += sum(query_flags)
            for i, policy in enumerate(policies):
                policy.is_altruism = requests[1-i]
                if visual is not None:
                    alternative = deepcopy(policy)
                    alternative.is_altruism = not policy.is_altruism
                    flipped_help_actions[str(i)] = alternative.act(deepcopy(obs[str(i)]))["prompt"]
        actions = {str(i): policy.act(obs[str(i)]) for i, policy in enumerate(policies)}
        pre_reroute_wait_flags = None
        reroute_agreement = None
        if args.reroute != "none":
            flags = [actions[str(i)]["type"] == "wait" for i in range(2)]
            pre_reroute_wait_flags = flags
            if args.reroute == "joint" or (visual is not None and mode not in ("peer_rgb", "adaloop_one_wait", "adaloop_one_wait_center", "adaloop_one_wait_duplicate", "adaloop_one_wait_wrong_request")):
                bits += 2  # One intention bit from each agent on every joint decision.
            agreement = all(flags)
            if mode in ("peer_rgb_one_wait", "peer_rgb_one_wait_duplicate", "adaloop_one_wait", "adaloop_one_wait_center", "adaloop_one_wait_duplicate", "adaloop_one_wait_wrong_request"):
                query_flags = flags.copy()
                votes = []
                for i, waiting in enumerate(flags):
                    if not waiting:
                        votes.append((False, 0))
                        continue
                    sender = i if mode.endswith("duplicate") else 1 - i
                    if crop_mode:
                        request = obs[str(sender)]["rgb"] if mode.endswith("wrong_request") else obs[str(i)]["rgb"]
                        answer = send_crop(request, obs[str(sender)]["rgb"],
                            output / f"peer-step-{step+1}-agent-{sender}-for-{i}.jpg")
                        rgb_bytes += answer['bytes']
                        votes.append(inspect_peer(obs[str(i)]["rgb"], answer['path'],
                                                  "game_2_wait"))
                        continue
                    with Image.open(obs[str(sender)]["rgb"]) as source:
                        frame = source.convert("RGB")
                    encoded = BytesIO()
                    frame.save(encoded, format="JPEG", quality=65)
                    payload = encoded.getvalue()
                    if len(payload) > 12000:
                        raise ValueError("RGB frame exceeds 12 KB channel budget")
                    filename = output / f"peer-step-{step+1}-agent-{sender}.jpg"
                    filename.write_bytes(payload)
                    rgb_bytes += len(payload)
                    votes.append(inspect_peer(obs[str(i)]["rgb"], str(filename),
                                              "game_2_wait"))
                visual_reads += sum(n for _, n in votes)
                agreement = any(v for v, _ in votes)
            elif visual is not None and agreement:
                votes = [(inspect_peer(obs[str(i)]["rgb"],peer_frames[1-i]) if mode == "peer_rgb" else inspect(obs[str(i)]["rgb"])) for i in range(2)]
                if mode != "peer_rgb":
                    bits += 2
                visual_reads += sum(n for _,n in votes)
                agreement = any(v for v,_ in votes)
            reroute_agreement = agreement
            for i, waiting in enumerate(flags):
                if waiting and (args.reroute == "local" or agreement):
                    candidate = deepcopy(policies[i])
                    candidate.is_clockwise = not candidate.is_clockwise
                    candidate.reachable_bins.reverse()
                    proposal = candidate.act(obs[str(i)])
                    if proposal["type"] != "wait":
                        policies[i] = candidate
                        actions[str(i)] = proposal
        if not policies:
            actions = {agent: {"type": "wait", "prompt": "wait"} for agent in obs}
        prompts = {agent: action["prompt"] for agent, action in actions.items()}
        print(json.dumps(dict(step=step+1, actions=prompts, channel_bits=bits, rgb_bytes=rgb_bytes, visual_reads=visual_reads,
                              pre_reroute_wait_flags=pre_reroute_wait_flags,
                              reroute_agreement=reroute_agreement,
                              flipped_help_actions=flipped_help_actions, query_flags=query_flags,
                              crop_metadata=crop_metadata,
                              visual_votes=[dict(agent=i, vote=vote, reads=reads)
                                            for i, (vote, reads) in enumerate(votes)])), flush=True)
        obs, reward, done, info = env.step(actions)
        count, total, success = env.controller.check_goal()
        print(json.dumps(dict(seed=seed, task=args.task, shapes=shapes, step=step+1,
                              reward=float(reward), done=bool(done), count=np.asarray(count).tolist(),
                              total=np.asarray(total).tolist(), gain=(np.asarray(count)-initial_count).tolist(),
                              success=bool(success))), flush=True)
        if done:
            break
finally:
    if visual is not None:
        visual.stdin.close()
        visual.wait(timeout=30)
    if crop_sender is not None:
        crop_sender.stdin.close()
        crop_sender.wait(timeout=30)
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=10)
