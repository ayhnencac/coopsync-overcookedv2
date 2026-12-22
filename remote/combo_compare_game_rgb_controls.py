"""Compare matched-start official COMBO Game RGB routing controls."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('silent', type=Path)
p.add_argument('peer', type=Path)
p.add_argument('duplicate', type=Path)
p.add_argument('output', type=Path)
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
    results = {e['step']: e for e in events if e.get('task') == 'game_2' and 'reward' in e}
    paths = {e['step']: e['decision_rgb_paths'] for e in events if 'decision_rgb_paths' in e}
    assert set(results) == set(range(1, len(results) + 1))
    assert set(results) <= set(actions) and set(results) <= set(paths)
    images = {}
    for agent in ('0', '1'):
        with Image.open(paths[1][agent]) as source:
            rgb = source.convert('RGB')
        images[agent] = hashlib.sha256(rgb.tobytes()).hexdigest()
    final = results[max(results)]
    return {'seed': header['seed'], 'initial_goal': header['initial_goal'],
            'initial_rgb_sha256': images, 'steps': len(results),
            'actions': {str(s): actions[s]['actions'] for s in results},
            'queries': sum(sum(bool(x) for x in actions[s].get('query_flags', []))
                           for s in results),
            'final_bytes': actions[max(results)]['rgb_bytes'],
            'final_reads': actions[max(results)]['visual_reads'],
            'final_count': final['count'], 'final_total': final['total'],
            'final_reward': final['reward'],
            'votes': {str(s): actions[s].get('visual_votes', []) for s in results},
            'wait_flags': {str(s): actions[s].get('pre_reroute_wait_flags')
                           for s in results}}

runs = {name: read(getattr(a, name)) for name in ('silent', 'peer', 'duplicate')}
seeds = {r['seed'] for r in runs.values()}
assert len(seeds) == 1
initial_goals = {json.dumps(r['initial_goal']) for r in runs.values()}
assert len(initial_goals) == 1
same_rgb = len({json.dumps(r['initial_rgb_sha256'], sort_keys=True)
                for r in runs.values()}) == 1
shared = set.intersection(*(set(r['actions']) for r in runs.values()))
first_divergence = {}
for x, y in (('silent', 'peer'), ('silent', 'duplicate'), ('peer', 'duplicate')):
    first_divergence[f'{x}_vs_{y}'] = next(
        (int(s) for s in sorted(shared, key=int)
         if runs[x]['actions'][s] != runs[y]['actions'][s]), None)
report = {'initial_rgb_identical': same_rgb, 'first_action_divergence': first_divergence,
          'runs': runs,
          'interpretation': 'channel_and_action_control_only; planner_has_global_state'}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'initial_rgb_identical': same_rgb,
                  'first_action_divergence': first_divergence,
                  'summary': {k: {z: runs[k][z] for z in ('queries', 'final_bytes',
                                    'final_reads', 'final_count', 'final_reward')}
                              for k in runs}}, sort_keys=True), flush=True)
