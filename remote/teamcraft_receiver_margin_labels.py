"""Train-only crop scores from a leave-one-scene-out visual receiver.

No frozen test scene or validation image enters labels or reference banks.
Candidate crop reward is the correct-material similarity minus the strongest
wrong-material similarity under the same receiver inventory.
"""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('manifest', type=Path)
p.add_argument('config_dir', type=Path)
p.add_argument('texture_dir', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--holdout-seed', type=int, default=88)
a = p.parse_args()
data = json.loads(a.manifest.read_text())['splits']
train = [r for r in data['train'] if r['seed'] != a.holdout_seed]
assert len(train) == 32 and len({r['seed'] for r in train}) == 8
assert {r['seed'] for r in train}.isdisjoint({r['seed'] for r in data['test']})
GRID_H, GRID_W = 17, 23


def feature_patch(crop):
    crop = crop.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)
    hsv = np.asarray(crop.convert('HSV'), dtype=np.uint8)
    bins = np.stack((hsv[..., 0] // 22, hsv[..., 1] // 64,
                     hsv[..., 2] // 64), axis=-1)
    bins[..., 0] = np.minimum(bins[..., 0], 11)
    key = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
    color = np.bincount(key.reshape(-1), minlength=192).astype(np.float32)
    color /= color.sum()
    gray = np.asarray(crop.convert('L'), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    angle = ((np.arctan2(gy, gx) + math.pi) * 8 / (2 * math.pi)).astype(int) % 8
    edge = np.bincount(angle.reshape(-1), weights=np.hypot(gx, gy).reshape(-1),
                       minlength=8).astype(np.float32)
    edge /= max(float(edge.sum()), 1e-8)
    vector = np.concatenate((.8 * color, .2 * edge))
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def reply_feature(path):
    with Image.open(path) as source:
        return feature_patch(source.convert('RGB').crop((48, 48, 112, 112)))

aliases = {'acacia_fence': ['acacia_planks'], 'oak_fence': ['oak_planks'],
           'grass_block': ['grass_block_side', 'grass_block_top'],
           'pumpkin': ['pumpkin_side', 'pumpkin_top']}
native = defaultdict(list)


def native_refs(name):
    if name not in native:
        stems = aliases.get(name, [name]).copy()
        if name in ('oak_log', 'birch_log'):
            stems.append(name + '_top')
        for stem in stems:
            path = a.texture_dir / (stem + '.png')
            if path.is_file():
                with Image.open(path) as source:
                    native[name].append(feature_patch(source))
    assert native[name], name
    return native[name]

by_scene = defaultdict(list)
for row in train:
    by_scene[row['seed']].append(row)
references = {}
for scene in by_scene:
    bank = defaultdict(list)
    for row in train:
        if row['seed'] != scene:
            bank[row['material']].append(reply_feature(row['oracle_reply_rgb']))
    references[scene] = bank


def crop_feature(source, center):
    x = max(0, min(480, round(center[0] - 80)))
    y = max(0, min(320, round(center[1] - 80)))
    crop = source.crop((x, y, x + 160, y + 160))
    stream = BytesIO()
    crop.save(stream, format='JPEG', quality=70)
    stream.seek(0)
    with Image.open(stream) as im:
        return feature_patch(im.convert('RGB').crop((48, 48, 112, 112)))

records = []
for i, row in enumerate(train):
    config = json.loads((a.config_dir / f'{row["seed"]}.json').read_text())
    candidates = sorted(n for n, count in config['bot2']['inventory'].items() if count > 0)
    assert row['material'] in candidates and len(candidates) > 1
    bank = references[row['seed']]
    refs = {name: bank[name] if name in bank else native_refs(name) for name in candidates}
    with Image.open(row['sender_goal_rgb']) as source_file:
        source = source_file.convert('RGB')
    assert source.size == (640, 480)
    margins = []
    predictions = []
    for line in range(GRID_H):
        for col in range(GRID_W):
            center = ((col + .5) / GRID_W * 640, (line + .5) / GRID_H * 480)
            query = crop_feature(source, center)
            scores = {name: max(float(query @ vector) for vector in refs[name])
                      for name in candidates}
            target_score = scores[row['material']]
            wrong_score = max(score for name, score in scores.items()
                              if name != row['material'])
            margins.append(target_score - wrong_score)
            predictions.append(max(scores, key=scores.get))
    x0, y0, x1, y1 = row['reply_box']
    target_col = min(GRID_W - 1, int(((x0 + x1) / 2) / 640 * GRID_W))
    target_line = min(GRID_H - 1, int(((y0 + y1) / 2) / 480 * GRID_H))
    target_token = target_line * GRID_W + target_col
    best_token = int(np.argmax(margins))
    records.append({'seed': row['seed'], 'index': row['index'],
                    'material': row['material'], 'grid': [GRID_H, GRID_W],
                    'margins': margins, 'positive_count': sum(v > 0 for v in margins),
                    'best_token': best_token, 'best_margin': margins[best_token],
                    'best_prediction': predictions[best_token],
                    'oracle_token': target_token,
                    'oracle_token_margin': margins[target_token],
                    'oracle_token_prediction': predictions[target_token],
                    'candidate_count': len(candidates)})
    print('MARGIN_ROW', i + 1, len(train), row['seed'], row['index'],
          'positive', records[-1]['positive_count'],
          'best_margin', round(margins[best_token], 4), flush=True)

report = {'records': records, 'train_rows': len(train),
          'train_scenes': len(by_scene), 'holdout_seed': a.holdout_seed,
          'test_scenes_excluded': sorted({r['seed'] for r in data['test']}),
          'method': 'leave_one_train_scene_out_reference_margin_per_160x160_jpeg_crop',
          'summary': {'rows_with_positive_crop': sum(r['positive_count'] > 0 for r in records),
                      'oracle_token_correct': sum(r['oracle_token_prediction'] == r['material']
                                                  for r in records),
                      'distinct_best_tokens_by_scene': {str(seed): len({r['best_token']
                          for r in records if r['seed'] == seed}) for seed in by_scene}}}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report) + '\n')
print('MARGIN_LABEL_COMPLETE', json.dumps(report['summary']), flush=True)
