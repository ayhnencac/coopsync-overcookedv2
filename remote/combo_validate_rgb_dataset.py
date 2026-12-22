"""Validate remote paired-RGB manifests and report episode-level split groups."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('manifests', nargs='+', type=Path)
args = parser.parse_args()
groups = defaultdict(list)
duplicates = Counter()
for manifest in args.manifests:
    for number, line in enumerate(manifest.read_text().splitlines(), 1):
        row = json.loads(line)
        for key in ('task', 'seed', 'step', 'receiver', 'local_rgb', 'partner_rgb', 'next_action'):
            assert key in row, (manifest, number, key)
        assert row['receiver'] in (0, 1)
        assert row['next_action'].strip()
        for key in ('local_rgb', 'partner_rgb'):
            path = Path(row[key])
            assert path.is_file(), (manifest, number, key, path)
        group = (row['task'], row['seed'])
        groups[group].append((str(manifest), row['step'], row['receiver']))
        pair = (hashlib.sha256(Path(row['local_rgb']).read_bytes()).hexdigest(),
                hashlib.sha256(Path(row['partner_rgb']).read_bytes()).hexdigest(),
                row['receiver'])
        duplicates[pair] += 1
print(json.dumps(dict(rows=sum(map(len, groups.values())),
                      groups={f'{task}:{seed}': len(rows) for (task, seed), rows in groups.items()},
                      repeated_rgb_pairs=sum(count - 1 for count in duplicates.values() if count > 1),
                      distinct_rgb_pairs=len(duplicates)), sort_keys=True))
