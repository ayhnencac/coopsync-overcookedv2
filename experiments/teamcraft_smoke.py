"""Verify the released TeamCraft build task and its RGB observations."""

import json
import os
import sys
from pathlib import Path

from PIL import Image

from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel


def describe(value):
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if hasattr(value, "shape"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Image.Image):
        return {"size": list(value.size), "mode": value.mode}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value[:4]]
    return str(value)[:100]


def main():
    root = Path(os.environ["TEAMCRAFT_OUTPUT"])
    seed = int(os.environ.get("TEAMCRAFT_SEED", "1"))
    root.mkdir(parents=True, exist_ok=True)
    env = BuildEnv(output_folder=str(root), mc_port=int(os.environ.get("MC_PORT", "2037")), mineflayer_port=int(os.environ.get("MINEFLAYER_PORT", "3000")))
    channel = PrivateBuildChannel(env, ("bot1", "bot2"), byte_budget=100_000)
    try:
        private = channel.reset(seed=seed)
        print("RESET_SUMMARY", json.dumps(describe(private), sort_keys=True), flush=True)
        for agent, observation in private.items():
            Image.fromarray(observation["rgb"]).save(root / f"live_{agent}.png")
            for view, rgb in observation["goal_views"].items():
                Image.fromarray(rgb).save(root / f"target_{view}_{agent}.png")
        target_view = 2 if seed == 31 else 0
        target = private["bot1"]["goal_views"][target_view]
        crop_box = (239, 231, 399, 391) if seed == 31 else None
        bytes_sent = channel.send_image("bot1", "bot2", target, box=crop_box)
        print("CHANNEL", json.dumps({"bytes_sent": bytes_sent, "stats": vars(channel.stats())}), flush=True)
        private = channel.step(None)
        print("STEP_SUMMARY", json.dumps(describe(private), sort_keys=True), flush=True)
        if seed == 3 and os.environ.get("TEAMCRAFT_ORACLE_PROBE") == "1":
            # Diagnostic of physical action execution. Coordinates and block
            # names come from the released seed-3 answer key, never a policy.
            actions = [
                "placeItem(bot1, 'oak_fence', new Vec3(4284,64,1127))",
                "placeItem(bot2, 'sandstone', new Vec3(4284,64,1125))",
            ]
            private = channel.step(actions)
            print("ACTION_PROBE", json.dumps({
                "reward": private["bot1"]["reward"],
                "done": private["bot1"]["done"],
                "hits": env.total_hit,
                "placed": env.total_placed,
                "actions": actions,
            }), flush=True)
        if seed == 31 and os.environ.get("TEAMCRAFT_ORACLE_PROBE") == "1":
            # The action comes from the answer key, not from a trained receiver.
            actions = ["placeItem(bot2, 'purple_wool', new Vec3(4284,64,1127))"]
            private = channel.step(actions)
            print("ACTION_PROBE", json.dumps({
                "reward": private["bot2"]["reward"],
                "done": private["bot2"]["done"],
                "hits": env.total_hit,
                "placed": env.total_placed,
                "actions": actions,
                "message_view": target_view,
                "message_crop": crop_box,
                "message_bytes": bytes_sent,
            }), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
