"""Audit matched-start Cook visual-message content controls."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image

p = argparse.ArgumentParser()
for name in ('silent', 'always', 'peer', 'duplicate', 'output'):
    p.add_argument(name, type=Path)
a = p.parse_args()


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
    outcomes = {e['step']: e for e in events if e.get('task') == 'cook' and 'reward' in e}
    paths = {e['step']: e['decision_rgb_paths'] for e in events if 'decision_rgb_paths' in e}
    assert set(outcomes) == set(range(1, len(outcomes) + 1))
    assert set(outcomes) <= set(actions) and set(outcomes) <= set(paths)
    digests = {}
    for agent in ('0', '1'):
        with Image.open(paths[1][agent]) as source:
            rgb = source.convert('RGB')
        digests[agent] = hashlib.sha256(rgb.tobytes()).hexdigest()
    final = outcomes[max(outcomes)]
    return {'seed': header['seed'], 'initial_goal': header['initial_goal'],
            'initial_rgb_sha256': digests, 'steps': len(outcomes),
            'actions': {str(s): actions[s]['actions'] for s in outcomes},
            'votes': {str(s): actions[s].get('visual_votes', []) for s in outcomes},
            'query_flags': {str(s): actions[s].get('query_flags', []) for s in outcomes},
            'final_rgb_bytes': actions[max(outcomes)].get('rgb_bytes', 0),
            'final_visual_reads': actions[max(outcomes)].get('visual_reads', 0),
            'final_count': final['count'], 'final_total': final['total'],
            'final_reward': final['reward']}

runs = {name: read(getattr(a, name)) for name in ('silent', 'always', 'peer', 'duplicate')}
assert len({r['seed'] for r in runs.values()}) == 1
assert len({json.dumps(r['initial_goal']) for r in runs.values()}) == 1
initial_rgb_identical = len({json.dumps(r['initial_rgb_sha256'], sort_keys=True)
                             for r in runs.values()}) == 1
shared = set.intersection(*(set(r['actions']) for r in runs.values()))
pairs = {}
for first, second in (('silent', 'always'), ('silent', 'peer'),
                      ('silent', 'duplicate'), ('peer', 'duplicate'),
                      ('always', 'peer'), ('always', 'duplicate')):
    pairs[f'{first}_vs_{second}'] = next(
        (int(s) for s in sorted(shared, key=int)
         if runs[first]['actions'][s] != runs[second]['actions'][s]), None)
report = {'initial_rgb_identical': initial_rgb_identical,
          'first_action_divergence': pairs, 'runs': runs,
          'interpretation': 'channel_control_only; released_planner_has_global_state'}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'initial_rgb_identical': initial_rgb_identical,
                  'first_action_divergence': pairs,
                  'summary': {k: {z: runs[k][z] for z in ('final_rgb_bytes',
                                    'final_visual_reads', 'final_count', 'final_reward')}
                              for k in runs}}, sort_keys=True), flush=True)
