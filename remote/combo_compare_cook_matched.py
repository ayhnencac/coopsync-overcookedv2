"""Audit same-seed Cook trajectories without inferring communication benefit."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('silent', type=Path)
p.add_argument('always', type=Path)
p.add_argument('peer_rgb', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()

def read(log):
    events = []
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('{'):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    header = next(e for e in events if 'initial_goal' in e)
    actions = {e['step']: e for e in events if 'actions' in e and 'step' in e}
    outcomes = {e['step']: e for e in events if e.get('task') == 'cook' and 'reward' in e}
    paths = {e['step']: e['decision_rgb_paths'] for e in events
             if 'decision_rgb_paths' in e and 'step' in e}
    assert actions and outcomes and paths
    assert set(outcomes) == set(range(1, len(outcomes) + 1))
    assert set(outcomes) <= set(actions) and set(outcomes) <= set(paths)
    first = paths[1]
    digests = {}
    for agent in ('0', '1'):
        with Image.open(first[agent]) as source:
            rgb = source.convert('RGB')
            assert rgb.size == (128, 128)
            digests[agent] = hashlib.sha256(rgb.tobytes()).hexdigest()
    last_step = max(outcomes)
    return dict(seed=header['seed'], initial_goal=header['initial_goal'],
                first_rgb_sha256=digests, completed_steps=last_step,
                actions={str(s): actions[s]['actions'] for s in outcomes},
                communication={str(s): {k: actions[s].get(k)
                                        for k in ('rgb_bytes', 'visual_reads',
                                                  'query_flags', 'visual_votes',
                                                  'pre_reroute_wait_flags',
                                                  'reroute_agreement',
                                                  'flipped_help_actions')}
                               for s in outcomes},
                outcomes={str(s): {k: outcomes[s][k]
                                    for k in ('count', 'total', 'success', 'reward')}
                          for s in outcomes},
                rgb_bytes=actions[last_step].get('rgb_bytes', 0),
                visual_reads=actions[last_step].get('visual_reads', 0))

data = {'silent': read(a.silent), 'always': read(a.always), 'peer_rgb': read(a.peer_rgb)}
same_seed = len({v['seed'] for v in data.values()}) == 1
same_goal = len({json.dumps(v['initial_goal']) for v in data.values()}) == 1
same_rgb = all(data['silent']['first_rgb_sha256'] == v['first_rgb_sha256']
               for v in data.values())
assert same_seed and same_goal, 'Runs are not even seed/goal matched'
first_divergence = {}
for condition in ('always', 'peer_rgb'):
    shared = sorted(set(data['silent']['actions']) & set(data[condition]['actions']), key=int)
    first_divergence[condition] = next((int(s) for s in shared
                                        if data['silent']['actions'][s] != data[condition]['actions'][s]), None)
report = dict(initial_rgb_identical=same_rgb, first_action_divergence=first_divergence,
              runs=data, interpretation=('matched_start' if same_rgb else
                                         'same_seed_but_initial_rgb_differs'))
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('initial_rgb_identical', 'first_action_divergence',
                                        'interpretation')}), flush=True)
