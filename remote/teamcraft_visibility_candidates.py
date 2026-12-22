"""Rank Build configurations by approximate cross-view target-block occlusion."""
import glob
import json
import math
import re
import sys
from pathlib import Path


def camera(command):
    matches = re.findall(r'/tp @p\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)', command)
    if not matches:
        raise ValueError('target camera teleport missing')
    x, y, z = map(float, matches[-1])
    return x, y + 1.62, z


def ray_hits_box(start, end, voxel):
    low = [voxel[1] - 0.5, voxel[2] - 0.5, voxel[3] - 0.5]
    high = [value + 1 for value in low]
    entry, leave = 0.0, 1.0
    for axis in range(3):
        direction = end[axis] - start[axis]
        if abs(direction) < 1e-9:
            if not low[axis] <= start[axis] <= high[axis]:
                return False
            continue
        lo = (low[axis] - start[axis]) / direction
        hi = (high[axis] - start[axis]) / direction
        entry = max(entry, min(lo, hi))
        leave = min(leave, max(lo, hi))
        if entry > leave:
            return False
    return entry < 0.99 and leave > 0.01


def visible(camera_pos, target, blocks):
    center = (target[1] + 0.5, target[2] + 0.5, target[3] + 0.5)
    return not any(ray_hits_box(camera_pos, center, block)
                   for block in blocks if block is not target)


rows = []
for filename in glob.glob(str(Path(sys.argv[1]) / '*.json')):
    config = json.loads(Path(filename).read_text())
    blocks = config['done_input']
    if len(blocks) < 10:
        continue
    cameras = [camera(config['obs_command'][i][0]) for i in range(3)]
    matrix = [[visible(pos, block, blocks) for block in blocks] for pos in cameras]
    # Count target blocks that would be hidden from one assigned view but visible in another.
    pair_scores = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        a_only = sum(x and not y for x, y in zip(matrix[a], matrix[b]))
        b_only = sum(y and not x for x, y in zip(matrix[a], matrix[b]))
        pair_scores.append(dict(views=[a, b], a_only=a_only, b_only=b_only))
    rows.append(dict(config=int(Path(filename).stem), blocks=len(blocks),
                     agents=sum(f'bot{i}' in config for i in range(1, 5)),
                     scene=config['variants_config']['playground_location']['name'],
                     visible_per_view=[sum(row) for row in matrix],
                     pairs=pair_scores))
rows.sort(key=lambda row: max(min(pair['a_only'], pair['b_only']) for pair in row['pairs']), reverse=True)
print(json.dumps(dict(total=len(rows), bilateral_candidates=sum(
    max(min(pair['a_only'], pair['b_only']) for pair in row['pairs']) > 0 for row in rows),
    top=rows[:12],
    swamp_two_agent=[row for row in rows if row['scene'] == 'swamp' and row['agents'] == 2][:8])))
