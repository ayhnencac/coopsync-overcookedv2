"""Audit three reset TeamCraft receiver conditions and image variability."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('runtime', type=Path)
parser.add_argument('manifest', type=Path)
parser.add_argument('oracle_job', type=int)
parser.add_argument('wrong_job', type=int)
parser.add_argument('silence_job', type=int)
parser.add_argument('output', type=Path)
args = parser.parse_args()
jobs = {'oracle': args.oracle_job, 'wrong': args.wrong_job,
        'silence': args.silence_job}
results = {mode: json.loads((args.runtime / f'output-{job}' /
                             'receiver-gate-result.json').read_text())
           for mode, job in jobs.items()}
seed = results['oracle']['seed']
index = results['oracle']['index']
material = results['oracle']['target_material']
coordinate = results['oracle']['coordinate']
for mode, row in results.items():
    assert row['mode'] == mode and row['seed'] == seed and row['index'] == index
    assert row['target_material'] == material
    assert row['coordinate'] == coordinate
    assert row['receiver_goal_views'] == 0 and row['total_bytes'] <= 16000
    assert row['placed'] == 1
manifest = json.loads(args.manifest.read_text())['splits']['test']
target = next(r for r in manifest if r['seed'] == seed and r['index'] == index)
assert target['coordinate'] == results['oracle']['coordinate']
target_box = tuple(target['reply_box'])


def image(mode, filename):
    with Image.open(args.runtime / f'output-{jobs[mode]}' / filename) as source:
        return np.asarray(source.convert('RGB'))


def changed(a, b, box=None):
    if box is not None:
        x0, y0, x1, y1 = box
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    assert a.shape == b.shape
    return int(np.any(a != b, axis=2).sum())


pairs = {}
for mode in ('wrong', 'silence'):
    own = image('oracle', 'receiver-live.png')
    control = image(mode, 'receiver-live.png')
    goal = image('oracle', 'sender-goal.png')
    control_goal = image(mode, 'sender-goal.png')
    pairs[mode] = {'receiver_full_changed_pixels': changed(own, control),
                   'request_crop_changed_pixels': changed(own, control,
                                                          (240, 160, 400, 320)),
                   'sender_full_changed_pixels': changed(goal, control_goal),
                   'target_reply_crop_changed_pixels': changed(goal, control_goal,
                                                               target_box)}
report = {'jobs': jobs, 'results': results,
          'image_variability_against_oracle': pairs,
          'pixel_identical_reset': all(all(value == 0 for value in d.values())
                                       for d in pairs.values()),
          'interpretation': 'same_seed_nearly_identical_rgb_not_pixel_identical'}
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: report[key] for key in
                  ('image_variability_against_oracle', 'pixel_identical_reset',
                   'interpretation')}), flush=True)
