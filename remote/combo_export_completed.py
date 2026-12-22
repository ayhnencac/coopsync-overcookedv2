"""Export only completed COMBO steps from finished collection logs.

Each output retains paths to the original RGB frames on the Ceph mount.
Incomplete actions have no outcome and are deliberately excluded.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('runtime', type=Path)
p.add_argument('--task', choices=('game_2', 'cook'), required=True)
p.add_argument('--source', required=True)
p.add_argument('--log-glob')
a = p.parse_args()
runtime = a.runtime.resolve()
stem = 'game' if a.task == 'game_2' else 'cook'
logs = sorted(runtime.glob(a.log_glob or f'collect-{stem}-*.log'))
assert logs, f'No {stem} collection logs'
summary = []
for log in logs:
    job_id = log.stem.rsplit('-', 1)[-1]
    if not job_id.isdecimal():
        continue
    episode = runtime / f'episode-{job_id}-{a.task}'
    if not episode.is_dir():
        continue
    events = []
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('{'):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    outcomes = [e for e in events if e.get('task') == a.task and 'reward' in e]
    if not outcomes:
        continue
    if not any('decision_rgb_paths' in e for e in events):
        print(json.dumps(dict(job_id=job_id, completed_steps=len(outcomes), exported=False,
                              detail='No logged observation paths; frame alignment is not verifiable')),
              flush=True)
        continue
    output = runtime / 'logged_rgb' / f'{a.task}-{job_id}.jsonl'
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name('combo_export_logged_frames.py')),
         str(log), str(episode), str(output), '--source', a.source],
        capture_output=True, text=True)
    summary.append(dict(job_id=job_id, completed_steps=len(outcomes),
                        exported=proc.returncode == 0, detail=(proc.stdout or proc.stderr).strip()))
    print(json.dumps(summary[-1]), flush=True)
assert summary, f'No completed {a.task} steps found'
assert all(row['exported'] for row in summary), 'At least one frame alignment failed'
