"""CPU integration check: paired real RGB, frozen visual recurrence, depth losses."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from partner_visual_conditioner import PartnerVisualConditioner, module


def patches(path):
    with Image.open(path) as source:
        image = np.asarray(source.convert('RGB').resize((64, 64)), dtype=np.float32) / 255
    return torch.from_numpy(image).reshape(8, 8, 8, 8, 3).permute(0, 2, 1, 3, 4).reshape(64, 192)


class PartnerLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(192, 96)
        self.conditioner = PartnerVisualConditioner(96, 256)
        self.frozen_block = nn.TransformerEncoderLayer(96, 4, dim_feedforward=192,
                                                        batch_first=True, dropout=0)
        self.frozen_block.requires_grad_(False)
        self.adaln = module.AdaLNZero(512, 96)
        self.head = nn.Linear(96, 3)

    def forward(self, own_rgb, partner_rgb, depth=3):
        own = self.patch(own_rgb)
        partner = self.patch(partner_rgb)
        request = self.conditioner(partner, torch.ones(partner.shape[:2], dtype=torch.bool))
        state = own
        logits = []
        for _ in range(depth):
            shift_a, scale_a, gate_a, shift_b, scale_b, gate_b = self.adaln(request)
            modulated = state * (1 + scale_a[:, None]) + shift_a[:, None]
            proposal = self.frozen_block(modulated)
            state = state + torch.tanh(gate_a)[:, None] * (proposal - state)
            state = state * (1 + 0.1 * torch.tanh(scale_b[:, None])) + 0.1 * shift_b[:, None]
            state = state + 0.01 * torch.tanh(gate_b)[:, None]
            logits.append(self.head(state.mean(dim=1)))
        return logits


def main(manifest):
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
    rows = rows[:2]
    own = torch.stack([patches(row['local_rgb']) for row in rows])
    partner = torch.stack([patches(row['partner_rgb']) for row in rows])
    label = torch.tensor([0 if row['next_action'].startswith('pick up') else
                          1 if row['next_action'].startswith('place') else 2 for row in rows])
    torch.manual_seed(13)
    model = PartnerLoop()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-2)
    logits = model(own, partner)
    loss = sum(nn.functional.cross_entropy(output, label) for output in logits) / len(logits)
    loss.backward()
    assert len(logits) == 3 and all(output.shape == (2, 3) for output in logits)
    assert model.adaln.to_adaln.weight.grad is not None
    assert model.frozen_block.self_attn.in_proj_weight.grad is None
    optimizer.step()
    optimizer.zero_grad()
    logits = model(own, partner)
    loss = sum(nn.functional.cross_entropy(output, label) for output in logits) / len(logits)
    loss.backward()
    assert model.conditioner.visual_to_lm.weight.grad is not None
    assert model.conditioner.visual_to_lm.weight.grad.abs().sum() > 0
    with torch.no_grad():
        swapped = model(own, partner.flip(0))[-1]
    print(json.dumps(dict(rows=len(rows), depth=len(logits), loss=float(loss.detach()),
                          partner_swap_delta=float((logits[-1].detach() - swapped).abs().max()))))


if __name__ == '__main__':
    main(sys.argv[1])
