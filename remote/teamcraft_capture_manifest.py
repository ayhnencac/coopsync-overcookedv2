"""Validate a TeamCraft capture array and write a scene-level manifest.

Run this on the remote Ceph volume. Images remain there; the manifest records
their paths and the released scenario metadata, without inventing action labels.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def extract(pattern, content):
    match = re.search(pattern, content)
    return match.group(1) if match else None


def audit(log_path, root):
    content = log_path.read_text(errors="replace")
    seed = extract(r"using seed:\s*(\d+)", content)
    port = extract(r"server port debug:\s*(\d+)", content)
    if seed is None or port is None or "reset finished" not in content:
        return {"task": log_path.stem, "status": "incomplete"}
    output = root / f"output-{port}"
    paths = {name: output / name for name in
             ("target_0_bot1.png", "target_1_bot2.png", "target_2_bot1.png",
              "live_bot1.png", "live_bot2.png")}
    if not all(path.is_file() for path in paths.values()):
        return {"task": log_path.stem, "seed": int(seed), "status": "missing_images"}
    hashes = []
    for path in paths.values():
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape != (480, 640, 3) or rgb.std() <= 1:
            return {"task": log_path.stem, "seed": int(seed), "status": "bad_image"}
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    if len(set(hashes[:3])) != 3 or hashes[3] == hashes[4]:
        return {"task": log_path.stem, "seed": int(seed), "status": "duplicate_views"}
    return {
        "task": log_path.stem, "seed": int(seed), "status": "captured",
        "scene": extract(r"Scenes:\s*(\S+)", content),
        "target_count": int(extract(r"Target count\s+(\d+)", content)),
        "agents": 2, "output": str(output),
        "views": {name.removesuffix(".png"): str(path) for name, path in paths.items()},
        "channel_step": "STEP_SUMMARY" in content,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--array-id", type=int, default=42864)
    args = parser.parse_args()
    rows = [audit(path, args.runtime) for path in sorted(args.runtime.glob(
        f"capture-{args.array_id}_*.log"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))]
    manifest = args.runtime / f"capture-{args.array_id}-manifest.json"
    manifest.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest), "scenes": len(rows),
                      "captured": sum(r["status"] == "captured" for r in rows),
                      "rows": [{k: r.get(k) for k in ("task", "seed", "status", "target_count")}
                               for r in rows]}))


if __name__ == "__main__":
    main()
