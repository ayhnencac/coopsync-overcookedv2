"""Audit one completed private-view TeamCraft capture on remote storage."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('log', type=Path)
parser.add_argument('output_dir', type=Path)
args = parser.parse_args()
log = args.log.read_text(errors='replace')
match = re.search(r'using seed:\s*(\d+)', log)
assert match and 'reset finished' in log and 'STEP_SUMMARY' in log
seed = int(match.group(1))
paths = sorted(args.output_dir.glob('target_*.png'))
assert len(paths) == 3, [path.name for path in paths]
assert len(list(args.output_dir.glob('live_*.png'))) == 2
hashes = set()
for path in paths:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    assert rgb.shape == (480, 640, 3) and rgb.std() > 1
    hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
assert len(hashes) == 3
print(json.dumps(dict(seed=seed, output=str(args.output_dir),
                      target_views=len(paths), distinct_views=len(hashes),
                      private_live_views=2, status='completed')))
