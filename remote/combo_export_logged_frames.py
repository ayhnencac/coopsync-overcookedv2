"""Recover pre-action RGB pairs from completed COMBO rollouts on Ceph.

The TDW runner saves initial frame plus seven frames per completed action.
Abort if this invariant fails; guessed alignment would corrupt action labels.
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('log', type=Path)
parser.add_argument('episode_dir', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--source', default='logged_joint_intent_behavior')
args = parser.parse_args()

events = []
for line in args.log.read_text(errors='replace').splitlines():
    if line.startswith('{'):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
header = next(event for event in events if 'initial_goal' in event)
actions = {event['step']: event for event in events if 'actions' in event and 'step' in event}
outcomes = {event['step']: event for event in events if 'reward' in event and 'step' in event}
decisions = {event['step']: event['decision_rgb_paths'] for event in events
             if 'decision_rgb_paths' in event and 'step' in event}
completed = len(outcomes)
assert set(outcomes) == set(range(1, completed + 1))
assert set(outcomes) <= set(actions)
assert set(outcomes) <= set(decisions), 'Actual pre-action observation paths were not logged'
rows = []
for step in range(1, completed + 1):
    for receiver in (0, 1):
        local = Path(decisions[step][str(receiver)]).resolve()
        partner = Path(decisions[step][str(1 - receiver)]).resolve()
        assert local.is_file() and partner.is_file()
        assert args.episode_dir.resolve() in local.parents
        assert args.episode_dir.resolve() in partner.parents
        assert str(receiver) in local.parts and str(1-receiver) in partner.parts
        rows.append(dict(task=outcomes[step]['task'], seed=header['seed'], step=step,
                         receiver=receiver, local_rgb=str(local.resolve()),
                         partner_rgb=str(partner.resolve()),
                         next_action=actions[step]['actions'][str(receiver)],
                         partner_next_action=actions[step]['actions'][str(1 - receiver)],
                         goal_count=outcomes[step]['count'], goal_total=outcomes[step]['total'],
                         team_success=outcomes[step]['success'],
                         source=args.source))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
print(json.dumps(dict(rows=len(rows), completed_steps=completed, seed=header['seed'])))
