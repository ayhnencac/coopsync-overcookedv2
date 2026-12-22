"""Compare stopping at round four with selecting two or six rounds on logged scenes."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def snapshot(rounds, cap):
    prefix = rounds[:cap]
    scores = [r['score'][0] for r in prefix if r.get('score')]
    size = sum(len((r.get(key) or '').encode()) for r in prefix for key in ('msg_t', 'msg_d'))
    return [scores[-1], size]


def examples(path):
    source = Path(path).read_bytes().decode(errors='ignore')
    decoder = json.JSONDecoder()
    index = source.index('"data":{') + 8
    rows = []
    while index < len(source):
        try:
            _, end = decoder.raw_decode(source, index)
            game, end = decoder.raw_decode(source, end + 1)
        except ValueError:
            break
        index = end + 1
        rounds = game['dialog']
        if len(rounds) < 2 or not any(r.get('score') for r in rounds[:2]):
            continue
        canvas = (rounds[1].get('abs_d') or '').strip(',').split(',')[1:]
        visible = sum(float(canvas[i+4]) >= 0 for i in range(0, len(canvas)-7, 8))
        words = ' '.join((r.get('msg_t') or '') for r in rounds[:2]).lower().split()
        features = [visible, len(words), len(set(words)), snapshot(rounds, 2)[1]]
        split = int(hashlib.sha256(str(game['image_id']).encode()).hexdigest()[:8], 16) % 10
        rows.append((features, [snapshot(rounds, n) for n in (2, 4, 6)], split, game["image_id"]))
    return rows


rows = examples(sys.argv[1])
x, y, split, image_ids = map(np.asarray, zip(*rows))
train, valid, test = split < 6, (split >= 6) & (split < 8), split >= 8
x = (x - x[train].mean(0)) / x[train].std(0).clip(1e-8)
x = np.column_stack([np.ones(len(x)), x])
gain = (y[:,2,0] - y[:,0,0]) / (y[:,2,1] - y[:,0,1]).clip(1)
weight = np.linalg.solve(x[train].T @ x[train] + np.eye(x.shape[1]), x[train].T @ gain[train])
pred = x @ weight
def selected(threshold):
    return np.where((pred > threshold)[:,None], y[:,2], y[:,0])
threshold = min(np.r_[-np.inf, pred[valid]], key=lambda t: abs(selected(t)[valid,1].mean()-y[valid,1,1].mean()))
print('train/validation/test', *(int(m.sum()) for m in (train,valid,test)))
for name, result in [('fixed4',y[:,1]), ('learned2or6',selected(threshold))]:
    print(name, 'mean similarity, bytes', result[test].mean(0))
# A scene-independent randomized policy with the same expected test-set byte count.
short, long = y[test,0].mean(0), y[test,2].mean(0)
mix = (selected(threshold)[test,1].mean() - short[1]) / (long[1] - short[1])
print('matched random mixture (expected similarity, bytes)', short + mix*(long-short))

# Resample entire images, and re-match the expected byte budget within each draw.
_, groups = np.unique(image_ids[test], return_inverse=True)
short, long = y[test, 0], y[test, 2]
policy = selected(threshold)[test]
increments = np.column_stack([policy - short, long - short])
totals = np.stack([np.bincount(groups, weights=col) for col in increments.T], axis=1)
sizes = np.bincount(groups)
draws = np.random.default_rng(42).integers(len(sizes), size=(5000, len(sizes)))
policy_score, policy_cost, long_score, long_cost = totals[draws].sum(axis=1).T
gains = (policy_score - (policy_cost / long_cost) * long_score) / sizes[draws].sum(axis=1)
print("test images", len(sizes), "paired score gain interval", np.quantile(gains, [.025, .975]))
