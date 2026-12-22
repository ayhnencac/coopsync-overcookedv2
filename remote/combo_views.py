"""Audit the two RGB streams produced by a TDW rollout on its compute host."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

episode = Path(sys.argv[1])
streams = [{p.name: p for p in (episode / agent).glob("img_*.png")} for agent in ("0","1")]
assert streams[0] and streams[0].keys() == streams[1].keys()
order = sorted(streams[0])
for agent, files in enumerate(streams):
    last = None
    changes = []
    for name in order:
        with Image.open(files[name]) as img:
            frame = np.asarray(img.convert("RGB"), dtype=np.float32)
        assert frame.shape == (128, 128, 3)
        if last is not None:
            changes.append(float(np.abs(frame-last).mean()))
        last = frame
    print(agent, "frames", len(order), "mean consecutive pixel difference",
          float(np.mean(changes)) if changes else None, "last", order[-1])
