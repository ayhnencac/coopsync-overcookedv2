"""Audit live AdaLoop versus fixed-crop COMBO runs on the same seed."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('task', choices=('cook', 'game_2'))
p.add_argument('model', type=Path)
p.add_argument('center', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()


def read(path):
    events = []
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('{'):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    header = next(e for e in events if 'initial_goal' in e)
    actions = {e['step']: e for e in events if 'actions' in e and 'step' in e}
    outcomes = {e['step']: e for e in events if e.get('task') == a.task and 'reward' in e}
    paths = {e['step']: e['decision_rgb_paths'] for e in events if 'decision_rgb_paths' in e}
    assert set(outcomes) == set(range(1, len(outcomes) + 1))
    assert set(outcomes) <= set(actions) <= set(paths)
    frames = {}
    for step in outcomes:
        frames[step] = {}
        for agent in ('0', '1'):
            with Image.open(paths[step][agent]) as source:
                frames[step][agent] = np.asarray(source.convert('RGB'))
            assert frames[step][agent].shape == (128, 128, 3)
    last = max(outcomes)
    return {'seed': header['seed'], 'initial_goal': header['initial_goal'],
            'steps': last, 'actions': {str(s): actions[s]['actions'] for s in outcomes},
            'crop_metadata': {str(s): actions[s].get('crop_metadata') for s in outcomes},
            'votes': {str(s): actions[s]['visual_votes'] for s in outcomes},
            'bytes': actions[last]['rgb_bytes'],
            'reads': actions[last]['visual_reads'],
            'final_count': outcomes[last]['count'],
            'final_total': outcomes[last]['total'],
            'final_reward': outcomes[last]['reward']}, frames


model, model_frames = read(a.model)
center, center_frames = read(a.center)
assert model['seed'] == center['seed']
assert model['initial_goal'] == center['initial_goal']
assert model['steps'] == center['steps']
frame_diffs = {}
for step in model_frames:
    frame_diffs[str(step)] = {}
    for agent in ('0', '1'):
        x, y = model_frames[step][agent], center_frames[step][agent]
        frame_diffs[str(step)][agent] = {
            'equal_pixels': int(np.all(x == y, axis=2).sum()),
            'mean_abs_channel_difference': float(np.abs(x.astype('int16') - y.astype('int16')).mean()),
            'model_rgb_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'center_rgb_sha256': hashlib.sha256(y.tobytes()).hexdigest()}
shared = sorted(set(model['actions']) & set(center['actions']), key=int)
report = {'task': a.task, 'model': model, 'center': center,
          'first_action_divergence': next((int(s) for s in shared if model['actions'][s] != center['actions'][s]), None),
          'frame_differences': frame_diffs,
          'interpretation': 'live_message_control; privileged_planner_not_private_RGB_causal_test'}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'task': a.task, 'first_action_divergence': report['first_action_divergence'],
                  'model_bytes': model['bytes'], 'center_bytes': center['bytes'],
                  'model_count': model['final_count'], 'center_count': center['final_count'],
                  'model_reward': model['final_reward'], 'center_reward': center['final_reward']}), flush=True)
