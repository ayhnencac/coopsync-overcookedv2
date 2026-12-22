"""Audit a same-seed Game RGB intervention without claiming visual necessity."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('silent', type=Path)
parser.add_argument('peer_rgb', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()


def read(path):
    events = []
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('{'):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    header = next(e for e in events if 'initial_goal' in e)
    actions = {e['step']: e for e in events if 'actions' in e and 'step' in e}
    outcomes = {e['step']: e for e in events
                if e.get('task') == 'game_2' and 'reward' in e}
    paths = {e['step']: e['decision_rgb_paths'] for e in events
             if 'decision_rgb_paths' in e and 'step' in e}
    assert outcomes and set(outcomes) == set(range(1, len(outcomes) + 1))
    assert set(outcomes) <= set(actions) and set(outcomes) <= set(paths)
    hashes = {}
    for agent in ('0', '1'):
        with Image.open(paths[1][agent]) as source:
            rgb = source.convert('RGB')
        assert rgb.size == (128, 128)
        hashes[agent] = hashlib.sha256(rgb.tobytes()).hexdigest()
    return {'seed': header['seed'], 'initial_goal': header['initial_goal'],
            'initial_rgb_sha256': hashes, 'completed_steps': len(outcomes),
            'actions': {str(s): actions[s]['actions'] for s in outcomes},
            'communication': {str(s): {key: actions[s].get(key)
                                      for key in ('pre_reroute_wait_flags',
                                                  'query_flags', 'visual_votes',
                                                  'rgb_bytes', 'visual_reads',
                                                  'reroute_agreement')}
                              for s in outcomes},
            'outcomes': {str(s): {key: outcomes[s][key]
                                  for key in ('count', 'total', 'success', 'reward')}
                         for s in outcomes}}


data = {'silent': read(args.silent), 'peer_rgb_one_wait': read(args.peer_rgb)}
assert data['silent']['seed'] == data['peer_rgb_one_wait']['seed']
assert data['silent']['initial_goal'] == data['peer_rgb_one_wait']['initial_goal']
same_rgb = data['silent']['initial_rgb_sha256'] == data['peer_rgb_one_wait']['initial_rgb_sha256']
shared = sorted(set(data['silent']['actions']) & set(data['peer_rgb_one_wait']['actions']), key=int)
divergence = next((int(s) for s in shared
                   if data['silent']['actions'][s] != data['peer_rgb_one_wait']['actions'][s]), None)
queries = sum(sum(bool(x) for x in row['query_flags'])
              for row in data['peer_rgb_one_wait']['communication'].values()
              if row['query_flags'] is not None)
report = {'initial_rgb_identical': same_rgb,
          'first_action_divergence': divergence,
          'visual_queries': queries,
          'interpretation': 'matched_start' if same_rgb else 'same_seed_but_initial_rgb_differs',
          'runs': data}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: report[key] for key in
                  ('initial_rgb_identical', 'first_action_divergence',
                   'visual_queries', 'interpretation')}), flush=True)
