"""Export completed paired-RGB COMBO decisions; keep image payloads on the PVC."""
import argparse
import json
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('log', type=Path)
parser.add_argument('episode_dir', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()

assert args.log.is_file() and args.episode_dir.is_dir()
events = []
for line in args.log.read_text(errors='replace').splitlines():
    if line.startswith('{'):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
seed = next(e['seed'] for e in events if 'initial_goal' in e)
actions = {e['step']: e for e in events if 'actions' in e and 'step' in e}
outcomes = {e['step']: e for e in events if 'reward' in e and 'step' in e}
rows = []
for step in sorted(actions.keys() & outcomes.keys()):
    event = actions[step]
    for receiver in (0, 1):
        local = args.episode_dir / f'peer-step-{step}-agent-{receiver}.jpg'
        partner = args.episode_dir / f'peer-step-{step}-agent-{1-receiver}.jpg'
        if not local.is_file() or not partner.is_file():
            raise FileNotFoundError(f'missing RGB pair at step {step}')
        for path in (local, partner):
            with Image.open(path) as image:
                assert image.size == (128, 128) and image.mode == 'RGB'
        rows.append(dict(task='game_2', seed=seed, step=step, receiver=receiver,
                         local_rgb=str(local.resolve()), partner_rgb=str(partner.resolve()),
                         partner_bytes=partner.stat().st_size,
                         next_action=event['actions'][str(receiver)],
                         partner_next_action=event['actions'][str(1-receiver)],
                         goal_count=outcomes[step]['count'], goal_total=outcomes[step]['total'],
                         team_success=outcomes[step]['success']))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
print(json.dumps(dict(rows=len(rows), completed_steps=len(outcomes), output=str(args.output))))
