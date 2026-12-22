"""Multimodal communication channel, VisualIntentCNNGRU, LanguageIntentEncoder, and CoopSync fusion."""
from __future__ import annotations

import re
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

RECIPE_0_PHRASES: List[str] = [
    "Cooking Recipe 0 now, grab yellow onions!",
    "Let's make the yellow soup (Recipe 0).",
    "Order up: Recipe 0, three yellow ingredients.",
    "Switching to Recipe 0 — yellow ones please.",
    "Need yellow ingredient 0 for this order.",
    "Recipe 0 is active! Bring yellow.",
    "Go for Recipe 0 (yellow), pot is ready.",
    "This customer wants Recipe 0, all yellow.",
    "Focus on yellow (ing 0) for Recipe 0.",
    "New order: Recipe 0! Yellow ingredients only.",
    "Make it Recipe 0 — yellow soup.",
    "Put yellow in the pot, it's Recipe 0.",
    "Recipe zero this round, yellow!",
    "Yellow soup next: Recipe 0.",
    "Do Recipe 0, grab from bin 0 (yellow).",
    "Active recipe is 0 (yellow).",
]

RECIPE_1_PHRASES: List[str] = [
    "Cooking Recipe 1 now, grab green herbs!",
    "Let's make the green soup (Recipe 1).",
    "Order up: Recipe 1, three green ingredients.",
    "Switching to Recipe 1 — green ones please.",
    "Need green ingredient 1 for this order.",
    "Recipe 1 is active! Bring green.",
    "Go for Recipe 1 (green), pot is ready.",
    "This customer wants Recipe 1, all green.",
    "Focus on green (ing 1) for Recipe 1.",
    "New order: Recipe 1! Green ingredients only.",
    "Make it Recipe 1 — green soup.",
    "Put green in the pot, it's Recipe 1.",
    "Recipe one this round, green!",
    "Green soup next: Recipe 1.",
    "Do Recipe 1, grab from bin 1 (green).",
    "Active recipe is 1 (green).",
]

AMBIGUOUS_PHRASES: List[str] = [
    "Same as before, hurry!",
    "Check the pot and help out.",
    "Hold on, cooking now.",
    "Grab what we need next!",
    "Almost ready, keep going.",
    "Either works? Wait, let me check.",
]

REGIMES = (
    "Heldout-Honest",
    "Heldout-Silent",
    "Heldout-Stale",
    "Heldout-Noisy",
    "Heldout-LowSkill",
)


class PartnerCommChannel:
    """Simulates natural-language partner utterances under 5 unseen partner regimes."""

    def __init__(self, regime: str, seed: int = 0, stale_delay: int = 15):
        if regime not in REGIMES:
            raise ValueError(f"Unknown regime '{regime}'. Expected one of {REGIMES}")
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        self.stale_delay = stale_delay
        self.last_recipe: Optional[int] = None
        self.pending_recipe: Optional[int] = None
        self.delay_counter: int = 0
        self.last_utterance: Optional[str] = None

    def _sample_phrase(self, recipe_idx: int, noisy: bool = False) -> str:
        if noisy:
            u = self.rng.random()
            if u < 0.15:
                return str(self.rng.choice(AMBIGUOUS_PHRASES))
            if u < 0.30:
                recipe_idx = 1 - recipe_idx
        pool = RECIPE_0_PHRASES if recipe_idx == 0 else RECIPE_1_PHRASES
        return str(self.rng.choice(pool))

    def step(self, true_recipe: int, step_idx: int) -> Tuple[Optional[str], bool]:
        """Advance channel by 1 env step. Returns (current_utterance, is_new_message)."""
        if self.regime == "Heldout-Silent":
            return None, False

        flipped = self.last_recipe is not None and true_recipe != self.last_recipe
        if self.last_recipe is None:
            self.last_recipe = true_recipe
            self.last_utterance = self._sample_phrase(
                true_recipe, noisy=(self.regime == "Heldout-Noisy")
            )
            return self.last_utterance, True

        if flipped:
            self.last_recipe = true_recipe
            if self.regime == "Heldout-Stale":
                self.pending_recipe = true_recipe
                self.delay_counter = self.stale_delay
                return self.last_utterance, False
            self.last_utterance = self._sample_phrase(
                true_recipe, noisy=(self.regime == "Heldout-Noisy")
            )
            return self.last_utterance, True

        if self.regime == "Heldout-Stale" and self.pending_recipe is not None:
            self.delay_counter -= 1
            if self.delay_counter <= 0:
                self.last_utterance = self._sample_phrase(self.pending_recipe, noisy=False)
                self.pending_recipe = None
                return self.last_utterance, True

        return self.last_utterance, False

    def respond_to_query(self, true_recipe: int) -> Optional[str]:
        """Respond to a sparse conformal clarification query from the ego agent."""
        if self.regime == "Heldout-Silent":
            return None
        if self.regime == "Heldout-Noisy":
            noisy = self.rng.random() < 0.15
            self.last_utterance = self._sample_phrase(1 - true_recipe if noisy else true_recipe, noisy=False)
            return self.last_utterance
        self.pending_recipe = None
        self.delay_counter = 0
        self.last_utterance = self._sample_phrase(true_recipe, noisy=False)
        return self.last_utterance


def extract_local_rgb_patch(
    full_rgb: np.ndarray,
    agent_x: int,
    agent_y: int,
    agent_view_size: int = 2,
    tile_pixels: int = 32,
    out_size: int = 64,
) -> np.ndarray:
    """Crop strictly to agent's local `(2*avs+1)x(2*avs+1)` FOV (zero-padded out of bounds) and resize."""
    h_px, w_px, c = full_rgb.shape
    r = agent_view_size * tile_pixels
    cx = int(agent_x) * tile_pixels + tile_pixels // 2
    cy = int(agent_y) * tile_pixels + tile_pixels // 2
    patch_side = (2 * agent_view_size + 1) * tile_pixels

    y0, y1 = cy - patch_side // 2, cy + patch_side // 2
    x0, x1 = cx - patch_side // 2, cx + patch_side // 2

    pad_t = max(0, -y0)
    pad_l = max(0, -x0)
    pad_b = max(0, y1 - h_px)
    pad_r = max(0, x1 - w_px)

    sy0, sy1 = max(0, y0), min(h_px, y1)
    sx0, sx1 = max(0, x0), min(w_px, x1)
    crop = full_rgb[sy0:sy1, sx0:sx1]
    if pad_t or pad_b or pad_l or pad_r:
        crop = np.pad(crop, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0)

    t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    resized = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return resized.squeeze(0).permute(1, 2, 0).numpy()


_NNModule = nn.Module if nn is not None else object


class VisualIntentCNNGRU(_NNModule):
    """Fast decoupled PyTorch visual intent encoder: local 64x64 RGB patch + GRU -> b^V in Delta^2."""

    def __init__(self, hidden_dim: int = 128, num_recipes: int = 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proj = nn.Sequential(nn.Linear(64 * 4, hidden_dim), nn.ReLU(inplace=True))
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_recipes)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(
        self, x: torch.Tensor, h: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, 3, 64, 64) in [0,1]. Returns (probs (B, T, 2), next_h (1, B, H))."""
        b, t, c, hh, ww = x.shape
        feat = self.conv(x.reshape(b * t, c, hh, ww)).reshape(b * t, -1)
        emb = self.proj(feat).reshape(b, t, -1)
        out, next_h = self.gru(emb, h)
        logits = self.head(out) / self.temperature.clamp(min=0.1)
        probs = F.softmax(logits, dim=-1)
        return probs, next_h


class LanguageIntentEncoder(_NNModule):
    """Calibrated lightweight text intent classifier over hashed word/char n-grams."""

    def __init__(self, num_buckets: int = 1024, num_recipes: int = 2):
        super().__init__()
        self.num_buckets = num_buckets
        self.net = nn.Sequential(
            nn.Linear(num_buckets, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_recipes),
        )
        self.register_buffer("temperature", torch.tensor(1.0))

    def featurize(self, text: str) -> torch.Tensor:
        vec = torch.zeros(self.num_buckets, dtype=torch.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            vec[zlib.crc32(tok.encode("utf-8")) % self.num_buckets] += 1.0
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}".encode("utf-8")
            vec[zlib.crc32(bg) % self.num_buckets] += 1.0
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec

    def forward_texts(self, texts: List[str], device: torch.device) -> torch.Tensor:
        feats = torch.stack([self.featurize(t) for t in texts], dim=0).to(device)
        logits = self.net(feats) / self.temperature.clamp(min=0.1)
        return F.softmax(logits, dim=-1)

    def predict_probs(self, text: Optional[str], device: torch.device) -> np.ndarray:
        if not text:
            return np.array([0.5, 0.5], dtype=np.float32)
        self.eval()
        with torch.no_grad():
            probs = self.forward_texts([text], device=device).squeeze(0).cpu().numpy()
        return probs.astype(np.float32)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    """Jensen-Shannon divergence (natural log, in [0, ln 2])."""
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def binary_certainty(p: np.ndarray, eps: float = 1e-6) -> float:
    """Normalized certainty 1 - H(p) / ln(2) in [0, 1]; 0 when uniform, 1 when sharp."""
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    h = -float(np.sum(p * np.log(p)))
    return float(np.clip(1.0 - h / np.log(2.0), 0.0, 1.0))


class CoopSyncBeliefModule:
    """Log-linear multimodal fusion + Split Conformal Gate (KnowNo) + Online MW Trust."""

    def __init__(
        self,
        conformal_q: float = 0.85,
        conflict_tau: float = 0.15,
        eta: float = 0.5,
        query_cooldown: int = 20,
        epistemic_conflict: bool = True,
    ):
        self.conformal_q = conformal_q
        self.conflict_tau = conflict_tau
        self.eta = eta
        self.query_cooldown = query_cooldown
        self.epistemic_conflict = epistemic_conflict
        self.w_v = 0.5
        self.w_l = 0.5
        self.cooldown = 0
        self.num_queries = 0

    def reset(self) -> None:
        self.w_v = 0.5
        self.w_l = 0.5
        self.cooldown = 0
        self.num_queries = 0

    def fuse(self, b_v: np.ndarray, b_l: np.ndarray, has_lang: bool) -> Tuple[np.ndarray, float, bool]:
        """Return (belief_vec [b0, b1, unc_flag], conflict_score, should_query)."""
        eps = 1e-4
        bv = np.clip(b_v, eps, 1.0)
        bv = bv / bv.sum()

        if has_lang:
            bl = np.clip(b_l, eps, 1.0)
            bl = bl / bl.sum()
            log_fused = self.w_v * np.log(bv) + self.w_l * np.log(bl)
            log_fused -= np.max(log_fused)
            fused = np.exp(log_fused)
            fused = fused / fused.sum()
            d_js = js_divergence(bv, bl)
            if self.epistemic_conflict:
                c_v = binary_certainty(bv)
                c_l = binary_certainty(bl)
                conflict = min(c_v, c_l) * float(np.sqrt(max(0.0, 4.0 * self.w_v * self.w_l))) * d_js
            else:
                conflict = d_js
        else:
            fused = bv
            conflict = 0.0

        # Split Conformal prediction set C_alpha = {r : 1 - fused[r] <= q}
        c_set = [r for r in (0, 1) if (1.0 - float(fused[r])) <= self.conformal_q]
        if self.cooldown > 0:
            self.cooldown -= 1

        should_query = (len(c_set) != 1 or conflict > self.conflict_tau) and (self.cooldown == 0)
        if should_query:
            self.cooldown = self.query_cooldown
            self.num_queries += 1

        unc_flag = 1.0 if (len(c_set) != 1 or conflict > self.conflict_tau) else 0.0
        belief_vec = np.array([float(fused[0]), float(fused[1]), unc_flag], dtype=np.float32)
        return belief_vec, conflict, should_query

    def update_trust(self, b_v: np.ndarray, b_l: np.ndarray, evidence_recipe: int, has_lang: bool) -> None:
        """Multiplicative-weights online trust update when physical evidence appears in FOV."""
        if not has_lang:
            return
        loss_v = -np.log(float(np.clip(b_v[evidence_recipe], 1e-3, 1.0)))
        loss_l = -np.log(float(np.clip(b_l[evidence_recipe], 1e-3, 1.0)))
        wv_new = self.w_v * np.exp(-self.eta * loss_v)
        wl_new = self.w_l * np.exp(-self.eta * loss_l)
        total = wv_new + wl_new
        if total > 0:
            self.w_v = float(np.clip(wv_new / total, 0.1, 0.9))
            self.w_l = float(1.0 - self.w_v)
