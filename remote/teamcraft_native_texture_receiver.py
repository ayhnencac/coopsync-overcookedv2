"""Open-class block-texture reference pilot; no held-out scene images in bank."""
import argparse
from collections import Counter, defaultdict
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
a = p.parse_args()
data = json.loads(a.manifest.read_text())['splits']
train, test = data['train'], data['test']
assert {r['seed'] for r in train}.isdisjoint({r['seed'] for r in test})
assert a.texture_dir.is_dir()


def feature(image):
    image = image.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)
    hsv = np.asarray(image.convert('HSV'), dtype=np.uint8)
    bins = np.stack((hsv[..., 0] // 22, hsv[..., 1] // 64,
                     hsv[..., 2] // 64), axis=-1)
    bins[..., 0] = np.minimum(bins[..., 0], 11)
    key = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
    color = np.bincount(key.reshape(-1), minlength=192).astype(np.float32)
    color /= color.sum()
    gray = np.asarray(image.convert('L'), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    angle = ((np.arctan2(gy, gx) + math.pi) * 8 / (2 * math.pi)).astype(int) % 8
    edge = np.bincount(angle.reshape(-1), weights=np.hypot(gx, gy).reshape(-1),
                       minlength=8).astype(np.float32)
    edge /= max(float(edge.sum()), 1e-8)
    vector = np.concatenate((.8 * color, .2 * edge))
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def reply_feature(path):
    with Image.open(path) as im:
        return feature(im.convert('RGB').crop((48, 48, 112, 112)))

native = defaultdict(list)
all_names = set()
for row in train + test:
    config = json.loads((a.config_dir / f'{row["seed"]}.json').read_text())
    all_names.update(n for n, count in config['bot2']['inventory'].items() if count > 0)
alias = {'acacia_fence': ['acacia_planks'], 'oak_fence': ['oak_planks'],
         'grass_block': ['grass_block_side', 'grass_block_top'],
         'pumpkin': ['pumpkin_side', 'pumpkin_top']}
for name in sorted(all_names):
    stems = alias.get(name, [name])
    if name in ('oak_log', 'birch_log'):
        stems.append(name + '_top')
    for stem in stems:
        path = a.texture_dir / (stem + '.png')
        if path.is_file():
            with Image.open(path) as im:
                native[name].append(feature(im))
assert all(native[name] for name in all_names), sorted(all_names - native.keys())

seen_refs = defaultdict(list)
prior = Counter()
for row in train:
    seen_refs[row['material']].append(reply_feature(row['oracle_reply_rgb']))
    prior[row['material']] += 1


def predict(query, candidates, mode):
    if mode == 'native':
        refs = native
    elif mode == 'seen_plus_native':
        refs = {name: seen_refs[name] if name in seen_refs else native[name]
                for name in candidates}
    else:
        raise ValueError(mode)
    scores = {name: max(float(query @ ref) for ref in refs[name])
              for name in candidates}
    return max(scores, key=scores.get), scores

records = []
by_scene = defaultdict(list)
for row in test:
    by_scene[row['seed']].append(row)
for row in test:
    config = json.loads((a.config_dir / f'{row["seed"]}.json').read_text())
    candidates = sorted(n for n, count in config['bot2']['inventory'].items() if count > 0)
    assert row['material'] in candidates
    query = reply_feature(row['oracle_reply_rgb'])
    native_pred, native_scores = predict(query, candidates, 'native')
    mixed_pred, mixed_scores = predict(query, candidates, 'seen_plus_native')
    distractors = sorted((other for other in by_scene[row['seed']]
                          if other['material'] != row['material']),
                         key=lambda other: other['index'])
    wrong = distractors[0] if distractors else None
    wrong_query = reply_feature(wrong['oracle_reply_rgb']) if wrong else None
    native_wrong = (predict(wrong_query, candidates, 'native')[0]
                    if wrong_query is not None else None)
    mixed_wrong = (predict(wrong_query, candidates, 'seen_plus_native')[0]
                   if wrong_query is not None else None)
    silence = max(candidates, key=lambda name: (prior[name], -candidates.index(name)))
    records.append({'seed': row['seed'], 'index': row['index'],
                    'material': row['material'], 'seen_in_train': row['material'] in seen_refs,
                    'native_prediction': native_pred, 'mixed_prediction': mixed_pred,
                    'native_wrong_prediction': native_wrong,
                    'mixed_wrong_prediction': mixed_wrong,
                    'wrong_reply_material': wrong['material'] if wrong else None,
                    'silence_prediction': silence,
                    'native_target_score': native_scores[row['material']],
                    'mixed_target_score': mixed_scores[row['material']],
                    'native_max_score': max(native_scores.values()),
                    'mixed_max_score': max(mixed_scores.values())})


def summarize(rows):
    return {'rows': len(rows), 'scenes': len({r['seed'] for r in rows}),
            'native_correct': sum(r['native_prediction'] == r['material'] for r in rows),
            'mixed_correct': sum(r['mixed_prediction'] == r['material'] for r in rows),
            'native_wrong_correct': sum(r['native_wrong_prediction'] == r['material'] for r in rows),
            'mixed_wrong_correct': sum(r['mixed_wrong_prediction'] == r['material'] for r in rows),
            'silence_correct': sum(r['silence_prediction'] == r['material'] for r in rows)}
report = {'all': summarize(records),
          'seen': summarize([r for r in records if r['seen_in_train']]),
          'unseen': summarize([r for r in records if not r['seen_in_train']]),
          'records': records, 'texture_dir': str(a.texture_dir),
          'aliases': alias,
          'method': 'HSV_edge_cosine_native_texture_reference_no_test_image_bank'}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('all', 'seen', 'unseen')},
                 sort_keys=True), flush=True)
