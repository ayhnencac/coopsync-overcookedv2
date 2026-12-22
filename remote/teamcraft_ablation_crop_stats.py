"""Measure a JPEG crop's causal-pixel coverage from one TeamCraft ablation."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("view", type=int)
parser.add_argument("material")
parser.add_argument("--size", type=int, default=160)
args = parser.parse_args()
stem = f"view{args.view}"
baseline = np.asarray(Image.open(args.output / f"{stem}_baseline.png").convert("RGB"))
removed = np.asarray(Image.open(args.output / f"{stem}_{args.material}_removed.png").convert("RGB"))
restored = np.asarray(Image.open(args.output / f"{stem}_{args.material}_restored.png").convert("RGB"))
mask = ((np.max(np.abs(baseline.astype(int) - removed.astype(int)), axis=2) >= 40)
        & (np.max(np.abs(removed.astype(int) - restored.astype(int)), axis=2) >= 40)
        & (np.max(np.abs(baseline.astype(int) - restored.astype(int)), axis=2) < 20))
ys, xs = np.where(mask)
assert len(xs) > 0
cx, cy = int(round((xs.min() + xs.max()) / 2)), int(round((ys.min() + ys.max()) / 2))
half = args.size // 2
x0 = max(0, min(baseline.shape[1] - args.size, cx - half))
y0 = max(0, min(baseline.shape[0] - args.size, cy - half))
box = (x0, y0, x0 + args.size, y0 + args.size)
buffer = io.BytesIO()
Image.fromarray(baseline).crop(box).save(buffer, format="JPEG", quality=70)
print(json.dumps({"view": args.view, "material": args.material,
                  "changed_pixels": int(mask.sum()),
                  "crop_changed_pixels": int(mask[y0:y0+args.size, x0:x0+args.size].sum()),
                  "crop_box": box, "jpeg_bytes": len(buffer.getvalue())}))
