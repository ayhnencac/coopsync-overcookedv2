"""Frozen RGB crop sender -> train-only visual-reference receiver audit.

This is an offline action-choice diagnostic: test labels score predictions only;
the receiver sees a 160x160 JPEG crop and its inventory candidates.
"""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('manifest', type=Path)
p.add_argument('config_dir', type=Path)
p.add_argument('predictions', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--texture-dir', type=Path)
p.add_argument('--bank', choices=('train', 'native', 'mixed'), default='train')
a = p.parse_args()
if a.bank != 'train':
    assert a.texture_dir and a.texture_dir.is_dir()
data = json.loads(a.manifest.read_text())['splits']
pred = json.loads(a.predictions.read_text())
assert len(data['test']) == len(pred['rows']) == 17
assert {r['seed'] for r in data['train']}.isdisjoint({r['seed'] for r in data['test']})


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


def feature(image):
    return feature_patch(image.convert('RGB').crop((48, 48, 112, 112)))

refs = defaultdict(list)
prior = Counter()
for row in data['train']:
    with Image.open(row['oracle_reply_rgb']) as im:
        refs[row['material']].append(feature(im))
    prior[row['material']] += 1

native = defaultdict(list)
aliases = {'acacia_fence': ['acacia_planks'], 'oak_fence': ['oak_planks'],
           'grass_block': ['grass_block_side', 'grass_block_top'],
           'pumpkin': ['pumpkin_side', 'pumpkin_top']}


def native_references(name):
    if name not in native:
        stems = aliases.get(name, [name]).copy()
        if name in ('oak_log', 'birch_log'):
            stems.append(name + '_top')
        for stem in stems:
            path = a.texture_dir / (stem + '.png')
            if path.is_file():
                with Image.open(path) as source:
                    native[name].append(feature_patch(source))
    return native[name]


def predict(im, candidates):
    if im is None:
        return max(candidates, key=lambda n: (prior[n], -candidates.index(n)))
    q = feature(im)
    scores = {}
    for name in candidates:
        if a.bank == 'train':
            bank_refs = refs[name]
        elif a.bank == 'native':
            bank_refs = native_references(name)
        else:
            bank_refs = refs[name] if name in refs else native_references(name)
        if bank_refs:
            scores[name] = max(float(q @ vector) for vector in bank_refs)
    return max(scores, key=scores.get) if scores else None


def jpeg_crop(source, center):
    x = max(0, min(480, round(center[0] - 80)))
    y = max(0, min(320, round(center[1] - 80)))
    crop = source.crop((x, y, x + 160, y + 160))
    stream = BytesIO()
    crop.save(stream, format='JPEG', quality=70)
    stream.seek(0)
    with Image.open(stream) as im:
        return im.convert('RGB'), len(stream.getbuffer())

by_key = {(r['seed'], r['index']): r for r in pred['rows']}
assert len(by_key) == 17
records = []
for row in data['test']:
    key = row['seed'], row['index']
    result = by_key[key]
    config = json.loads((a.config_dir / f'{row["seed"]}.json').read_text())
    candidates = sorted(n for n, count in config['bot2']['inventory'].items() if count > 0)
    assert row['material'] in candidates
    with Image.open(row['sender_goal_rgb']) as source_file:
        source = source_file.convert('RGB')
    assert source.size == (640, 480)
    centers = {'center': [320, 240]}
    for depth in range(1, pred['depths'] + 1):
        centers[f'depth{depth}'] = result[f'depth{depth}_center']
    if 'shuffled_request_center' in result:
        centers['shuffled'] = result['shuffled_request_center']
    out = {'seed': key[0], 'index': key[1], 'material': row['material'],
           'seen_in_train': row['material'] in refs,
           'candidate_count': len(candidates),
           'silence_prediction': predict(None, candidates)}
    with Image.open(row['oracle_reply_rgb']) as oracle:
        out['oracle_prediction'] = predict(oracle, candidates)
    for name, center in centers.items():
        im, size = jpeg_crop(source, center)
        out[name + '_prediction'] = predict(im, candidates)
        out[name + '_bytes'] = size
        out[name + '_center'] = center
    records.append(out)

methods = ['silence', 'oracle', 'center'] + [f'depth{d}' for d in range(1, pred['depths'] + 1)]
if all('shuffled_prediction' in r for r in records):
    methods.append('shuffled')

def summarize(rows):
    return {'rows': len(rows), 'scenes': len({r['seed'] for r in rows}),
            'correct': {m: sum(r[m + '_prediction'] == r['material'] for r in rows)
                        for m in methods},
            'mean_sender_bytes': {m: round(sum(r[m + '_bytes'] for r in rows) / len(rows), 1)
                                  for m in methods if m not in ('silence', 'oracle')}}

report = {'checkpoint': pred['checkpoint'], 'head_type': pred['head_type'],
          'bank': a.bank,
          'manifest_sha256': pred['manifest_sha256'],
          'all': summarize(records),
          'seen': summarize([r for r in records if r['seen_in_train']]),
          'unseen': summarize([r for r in records if not r['seen_in_train']]),
          'records': records}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print('CROP_TO_RECEIVER', json.dumps({k: report[k] for k in ('all', 'seen', 'unseen')},
                                     sort_keys=True), flush=True)
