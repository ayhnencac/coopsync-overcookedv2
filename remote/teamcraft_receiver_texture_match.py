"""Small receiver gate: can a fixed visual reference bank decode RGB replies?

References come only from training scenes. Test material labels are used only
for scoring and for constructing a deliberately wrong same-scene reply.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('manifest', type=Path)
parser.add_argument('config_dir', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
data = json.loads(args.manifest.read_text())['splits']
train, test = data['train'], data['test']
assert {r['seed'] for r in train}.isdisjoint({r['seed'] for r in test})
assert len(train) == 36 and len(test) == 17


def feature(path):
    with Image.open(path) as source:
        crop = source.convert('RGB').crop((48, 48, 112, 112))
    hsv = np.asarray(crop.convert('HSV'), dtype=np.uint8)
    bins = np.stack((hsv[..., 0] // 22, hsv[..., 1] // 64,
                     hsv[..., 2] // 64), axis=-1)
    bins[..., 0] = np.minimum(bins[..., 0], 11)
    index = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
    color = np.bincount(index.reshape(-1), minlength=192).astype(np.float32)
    color /= color.sum()
    gray = np.asarray(crop.convert('L'), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    angle = ((np.arctan2(gy, gx) + math.pi) * 8 / (2 * math.pi)).astype(int) % 8
    edge = np.bincount(angle.reshape(-1), weights=np.hypot(gx, gy).reshape(-1),
                       minlength=8).astype(np.float32)
    edge /= max(float(edge.sum()), 1e-8)
    vector = np.concatenate((.8 * color, .2 * edge))
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


references = defaultdict(list)
for row in train:
    references[row['material']].append(feature(row['oracle_reply_rgb']))
prior = Counter(row['material'] for row in train)
by_scene = defaultdict(list)
for row in test:
    by_scene[row['seed']].append(row)


def predict(path, candidates):
    query = feature(path)
    scores = {name: max(float(query @ ref) for ref in references[name])
              for name in candidates if name in references}
    return max(scores, key=scores.get) if scores else None


records = []
for row in test:
    config = json.loads((args.config_dir / f"{row['seed']}.json").read_text())
    candidates = sorted(name for name, count in config['bot2']['inventory'].items()
                        if count > 0)
    assert row['material'] in candidates
    distractors = sorted((other for other in by_scene[row['seed']]
                          if other['material'] != row['material']),
                         key=lambda other: other['index'])
    wrong = distractors[0] if distractors else None
    silence = max(candidates, key=lambda name: (prior[name], -candidates.index(name)))
    record = {'seed': row['seed'], 'index': row['index'],
              'material': row['material'],
              'seen_in_train': row['material'] in references,
              'candidate_count': len(candidates),
              'silence_prediction': silence,
              'oracle_prediction': predict(row['oracle_reply_rgb'], candidates),
              'wrong_prediction': (predict(wrong['oracle_reply_rgb'], candidates)
                                   if wrong else None),
              'wrong_reply_material': wrong['material'] if wrong else None}
    records.append(record)


def summarize(rows):
    return {'rows': len(rows),
            'scenes': len({r['seed'] for r in rows}),
            'silence_correct': sum(r['silence_prediction'] == r['material'] for r in rows),
            'oracle_correct': sum(r['oracle_prediction'] == r['material'] for r in rows),
            'wrong_correct': sum(r['wrong_prediction'] == r['material'] for r in rows),
            'wrong_available': sum(r['wrong_reply_material'] is not None for r in rows)}


report = {'method': 'fixed_train_reference_hsv_edge',
          'all': summarize(records),
          'seen': summarize([r for r in records if r['seen_in_train']]),
          'unseen': summarize([r for r in records if not r['seen_in_train']]),
          'records': records}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('all', 'seen', 'unseen')},
                 sort_keys=True), flush=True)
