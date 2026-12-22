"""Audit whether saved COMBO RGB rows support a communication claim."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('dataset_dir', type=Path)
args = parser.parse_args()
rows = []
for path in sorted(args.dataset_dir.glob('*.jsonl')):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        row['_dataset'] = path.name
        rows.append(row)

by_task = defaultdict(list)
for row in rows:
    by_task[row['task']].append(row)
result = {}
for task, group in by_task.items():
    hashes = {}
    missing = []
    for row in group:
        for field in ('local_rgb', 'partner_rgb'):
            path = Path(row[field])
            if not path.is_file():
                missing.append(str(path))
                continue
            if str(path) not in hashes:
                hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    state_actions = defaultdict(set)
    state_datasets = defaultdict(set)
    for row in group:
        local = hashes.get(row['local_rgb'])
        partner = hashes.get(row['partner_rgb'])
        if local is None or partner is None:
            continue
        key = (row['seed'], row['receiver'], local, partner)
        state_actions[key].add(row['next_action'])
        state_datasets[key].add(row['_dataset'])
    result[task] = dict(
        rows=len(group), seeds=sorted({r['seed'] for r in group}),
        datasets=dict(Counter(r['_dataset'] for r in group)),
        unique_image_files=len(hashes), unique_image_content=len(set(hashes.values())),
        missing_images=len(set(missing)),
        exact_states_with_multiple_actions=sum(len(v) > 1 for v in state_actions.values()),
        exact_states_across_datasets=sum(len(v) > 1 for v in state_datasets.values()),
        action_prefixes=dict(Counter(r['next_action'].split()[0] for r in group)),
    )
print(json.dumps(result, indent=2))
