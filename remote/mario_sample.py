"""Prepare the first four two-agent items per skill from a HF viewer response."""
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

source, target = map(Path, sys.argv[1:])
counts = Counter()
selected = []
for entry in json.loads(source.read_text())['rows']:
    r = entry['row']
    if r['num_agents'] == 2 and counts[r['skill']] < 4:
        selected.append(r)
        counts[r['skill']] += 1

def fetch(r):
    folder = target / str(r['id'])
    folder.mkdir(parents=True, exist_ok=True)
    for i in (1, 2):
        with urllib.request.urlopen(r[f'image_{i}']['src'], timeout=30) as resp:
            (folder / f'image_{i}.img').write_bytes(resp.read())
    (folder / 'case.json').write_text(json.dumps({k:r[k] for k in
        ('id','skill','question','choices','ground_truth')}))
with ThreadPoolExecutor(6) as workers:
    list(workers.map(fetch, selected))
print(dict(counts))
