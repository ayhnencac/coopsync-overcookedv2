"""Check paired coverage and summarize MaRiO results on the compute host."""
import json
import sys
from collections import Counter
from pathlib import Path

cases = {json.loads(p.read_text())['id'] for p in Path(sys.argv[1]).glob('*/case.json')}
paired = {i:{} for i in cases}
methods = ('silent','one','two')
for line in Path(sys.argv[2]).read_text().splitlines():
    row = json.loads(line)
    group = paired[row['id']]
    method = row['method']
    assert method in methods and method not in group
    assert 0 <= row['bytes'] <= (0 if method == 'silent' else 96)
    group[method] = row
assert cases and all(set(group)==set(methods) for group in paired.values())
for method in methods:
    rows = [group[method] for group in paired.values()]
    print(method, 'correct', sum(r['correct'] for r in rows), '/',len(rows),
          'mean bytes',sum(r['bytes'] for r in rows)/len(rows))
print('one to two', Counter((g['one']['correct'],g['two']['correct']) for g in paired.values()))
