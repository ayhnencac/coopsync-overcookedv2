"""Visual-request conditioner for the released Qwen AdaLoop pooler.

Agent observations remain separate. This module converts the receiver's RGB
token sequence into the same 512-D condition consumed by AdaLoop AdaLN blocks.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import importlib.util
import math

source = Path(__file__).parent / 'adaloop/qwen/adaloop_qwen/model/conditioning.py'
spec = importlib.util.spec_from_file_location('adaloop_conditioning_standalone', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
QuestionAttentionPooler = module.QuestionAttentionPooler


class VisualAttentionPooler(QuestionAttentionPooler):
    """Author pooler topology, with gradients through our new RGB projection."""
    def forward(self, token_embeddings, token_mask):
        if token_embeddings.ndim != 3 or token_mask.shape != token_embeddings.shape[:2]:
            raise ValueError('invalid visual request token shape')
        token_mask = token_mask.bool()
        if torch.any(~token_mask.any(dim=1)):
            raise ValueError('each visual request needs at least one token')
        x = self.input_proj(self.input_norm(token_embeddings.float()))
        batch, tokens, _ = x.shape
        query = self.query.unsqueeze(0).expand(batch, -1, -1)
        q = self.q_proj(query).view(batch, 1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, tokens, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch, tokens, self.num_heads, self.head_dim)
        logits = torch.einsum('bqhd,bthd->bhqt', q, k) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~token_mask[:, None, None, :], torch.finfo(logits.dtype).min)
        weights = F.softmax(logits, dim=-1)
        pooled = torch.einsum('bhqt,bthd->bqhd', weights, v).reshape(batch, 1, self.condition_dim)
        output = query + self.out_proj(pooled)
        return (output + self.mlp(self.mlp_norm(output)))[:, 0, :]


class PartnerVisualConditioner(nn.Module):
    def __init__(self, visual_width: int, lm_width: int, condition_width: int = 512):
        super().__init__()
        self.visual_to_lm = nn.Linear(visual_width, lm_width, bias=False)
        self.pooler = VisualAttentionPooler(lm_width, condition_width)

    def forward(self, request_visual_tokens: torch.Tensor,
                request_mask: torch.Tensor) -> torch.Tensor:
        if request_visual_tokens.ndim != 3:
            raise ValueError('request tokens must be [batch, patches, width]')
        if request_mask.shape != request_visual_tokens.shape[:2]:
            raise ValueError('request mask must match batch and patches')
        # The visual token source can be frozen while the projection and pooler train.
        tokens = self.visual_to_lm(request_visual_tokens.detach().float())
        return self.pooler(tokens, request_mask)


if __name__ == '__main__':
    torch.manual_seed(7)
    model = PartnerVisualConditioner(96, 256)
    request = torch.randn(2, 16, 96)
    mask = torch.ones(2, 16, dtype=torch.bool)
    condition = model(request, mask)
    assert condition.shape == (2, 512)
    assert not torch.allclose(condition[0], condition[1])
    condition.square().mean().backward()
    assert model.visual_to_lm.weight.grad is not None
    assert model.pooler.query.grad is not None
    print('visual request conditioner shape and gradient checks passed')
