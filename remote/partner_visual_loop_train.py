"""Tiny, seed-separated TDW-Game action-type pilot for the visual loop."""
import json
import sys
from pathlib import Path

import torch
from torch import nn

from partner_visual_loop_pilot import PartnerLoop, patches


def action_type(prompt):
    if prompt.startswith('pick up'):
        return 0
    if prompt.startswith('place'):
        return 1
    return 2


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    own = torch.stack([patches(row['local_rgb']) for row in rows])
    partner = torch.stack([patches(row['partner_rgb']) for row in rows])
    labels = torch.tensor([action_type(row['next_action']) for row in rows])
    return rows, own, partner, labels


def score(model, own, partner, labels):
    model.eval()
    with torch.no_grad():
        outputs = model(own, partner)
        shuffled = model(own, partner.roll(1, 0))
    return {'depth1': float((outputs[0].argmax(-1) == labels).float().mean()),
            'depth3': float((outputs[-1].argmax(-1) == labels).float().mean()),
            'depth3_shuffled_partner': float((shuffled[-1].argmax(-1) == labels).float().mean())}


def main(train_path, test_path):
    train_rows, train_own, train_partner, train_y = load(train_path)
    test_rows, test_own, test_partner, test_y = load(test_path)
    assert {r['seed'] for r in train_rows}.isdisjoint({r['seed'] for r in test_rows})
    torch.manual_seed(13)
    model = PartnerLoop()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-3)
    for epoch in range(20):
        model.train()
        optimizer.zero_grad()
        outputs = model(train_own, train_partner)
        loss = sum(nn.functional.cross_entropy(out, train_y) for out in outputs) / 3
        loss.backward()
        optimizer.step()
    print(json.dumps(dict(train_rows=len(train_rows), test_rows=len(test_rows),
                          train_seed=train_rows[0]['seed'], test_seed=test_rows[0]['seed'],
                          train=score(model, train_own, train_partner, train_y),
                          test=score(model, test_own, test_partner, test_y),
                          test_majority=float((test_y == torch.mode(train_y).values).float().mean()))))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
