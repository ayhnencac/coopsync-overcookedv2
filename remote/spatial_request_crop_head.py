"""Request-aware spatial readout for AdaLoop sender features.

The receiver's image remains a grid of patches. Each sender patch attends to
that grid before the crop score is produced; a pooled request vector alone
cannot implement this patch-level comparison.
"""
import math

import torch
from torch import nn


class SpatialRequestCropHead(nn.Module):
    def __init__(self, sender_width: int, request_width: int, hidden: int = 128):
        super().__init__()
        self.sender_norm = nn.LayerNorm(sender_width)
        self.request_norm = nn.LayerNorm(request_width)
        self.query = nn.Linear(sender_width, hidden)
        self.key = nn.Linear(request_width, hidden)
        self.value = nn.Linear(request_width, hidden)
        self.sender_xy = nn.Linear(2, hidden, bias=False)
        self.request_xy = nn.Linear(2, hidden, bias=False)
        self.score = nn.Sequential(nn.LayerNorm(sender_width + hidden),
                                   nn.Linear(sender_width + hidden, hidden),
                                   nn.GELU(), nn.Linear(hidden, 1))

    @staticmethod
    def coordinates(height: int, width: int, device: torch.device) -> torch.Tensor:
        y, x = torch.meshgrid(torch.arange(height, device=device),
                              torch.arange(width, device=device), indexing='ij')
        return torch.stack(((x + .5) / width, (y + .5) / height), dim=-1).reshape(-1, 2)

    def forward(self, sender: torch.Tensor, request: torch.Tensor,
                sender_hw: tuple[int, int], request_hw: tuple[int, int]) -> torch.Tensor:
        if sender.ndim != 2 or request.ndim != 3 or request.shape[0] != 1:
            raise ValueError('expected sender [patches,width] and request [1,patches,width]')
        sh, sw = sender_hw
        rh, rw = request_hw
        if sender.shape[0] != sh * sw or request.shape[1] != rh * rw:
            raise ValueError('feature lengths do not match their image grids')
        sender = self.sender_norm(sender.float())
        request = self.request_norm(request[0].float())
        sq = self.query(sender) + self.sender_xy(self.coordinates(sh, sw, sender.device))
        rk = self.key(request) + self.request_xy(self.coordinates(rh, rw, request.device))
        weights = (sq @ rk.T / math.sqrt(sq.shape[-1])).softmax(dim=-1)
        context = weights @ self.value(request)
        return self.score(torch.cat((sender, context), dim=-1)).T


if __name__ == '__main__':
    torch.manual_seed(7)
    head = SpatialRequestCropHead(64, 32)
    sender = torch.randn(12, 64)
    request = torch.randn(1, 9, 32)
    out = head(sender, request, (3, 4), (3, 3))
    assert out.shape == (1, 12) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert head.query.weight.grad is not None
    assert head.key.weight.grad is not None
    assert head.value.weight.grad is not None
    print('spatial request crop head shape and gradient checks passed')
