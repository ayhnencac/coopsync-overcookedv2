"""Paired frozen-scene comparison for the pooled and spatial AdaLoop heads."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

paths = [Path(x) for x in sys.argv[1:]]
assert len(paths) == 3
reports = [json.loads(path.read_text()) for path in paths]
hashes = {r['manifest_sha256'] for r in reports}
assert len(hashes) == 1, 'test reports use different manifests'
labels = ('pooled_depth3', 'spatial_depth3', 'spatial_depth1')
keys = [{(r['seed'], r['index']): r for r in report['rows']} for report in reports]
assert all(set(keys[0]) == set(k) for k in keys[1:])


def exact_mcnemar(a, b):
    a_only = sum(bool(a[k]) and not bool(b[k]) for k in a)
    b_only = sum(bool(b[k]) and not bool(a[k]) for k in a)
    n = a_only + b_only
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)
    return {'a_only': a_only, 'b_only': b_only, 'discordant': n, 'p_two_sided': p}


hits = {}
for label, rows, depth in zip(labels, keys, (3, 3, 1)):
    hits[label] = {k: r[f'depth{depth}_hit'] for k, r in rows.items()}
    shuffled = {k: r['shuffled_request_hit'] for k, r in rows.items()}
    scenes = defaultdict(lambda: {'correct': 0, 'shuffled_correct': 0, 'rows': 0})
    for k, row in rows.items():
        item = scenes[k[0]]
        item['rows'] += 1
        item['correct'] += int(hits[label][k])
        item['shuffled_correct'] += int(shuffled[k])
    print(json.dumps({'method': label, 'hits': sum(hits[label].values()),
                      'shuffled_hits': sum(shuffled.values()),
                      'request_position_changes': sum(r['shuffled_request_changed']
                                                      for r in rows.values()),
                      'vs_shuffled': exact_mcnemar(hits[label], shuffled),
                      'scenes': scenes}, sort_keys=True))
print(json.dumps({'comparison': 'pooled_depth3_vs_spatial_depth3',
                  **exact_mcnemar(hits['pooled_depth3'], hits['spatial_depth3'])}))
print(json.dumps({'comparison': 'pooled_depth3_vs_spatial_depth1',
                  **exact_mcnemar(hits['pooled_depth3'], hits['spatial_depth1'])}))
