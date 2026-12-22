"""Deep-ViT Cross-View Request Conditioning for Embodied Visual Communication.

Fixes the raw patch_embed bottleneck by encoding the partner's RGB request
through the full frozen Qwen2.5-VL ViT (zero AdaLN condition), then applies
cross-view semantic attention + AdaLN modulation to select a reply crop.
Evaluates both crop localization and downstream open-class receiver accuracy
(including tight-crop / top-2 candidate bandwidth-accuracy tradeoffs).
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'adaloop/common'))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'adaloop/qwen'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'visro'))

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor

from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration


class DeepRequestConditioner(nn.Module):
    """Pools deep ViT request tokens (N_r, D) into AdaLN condition (1, C)."""

    def __init__(self, hidden_dim: int, cond_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.query = nn.Parameter(torch.randn(1, 1, cond_dim) * 0.02)
        self.attn = nn.MultiheadAttention(cond_dim, num_heads, batch_first=True)
        self.out = nn.LayerNorm(cond_dim)

    def forward(self, req_tokens: torch.Tensor) -> torch.Tensor:
        # req_tokens: (1, N_r, D)
        x = self.proj(req_tokens.float())
        q = self.query.expand(x.size(0), -1, -1)
        pooled, _ = self.attn(q, x, x, need_weights=False)
        return self.out(pooled.squeeze(1))


class DeepCrossViewHead(nn.Module):
    """Cross-view semantic attention head over deep ViT sender & request tokens."""

    def __init__(self, hidden_dim: int, attn_dim: int = 256):
        super().__init__()
        self.sender_norm = nn.LayerNorm(hidden_dim)
        self.req_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, attn_dim)
        self.k_proj = nn.Linear(hidden_dim, attn_dim)
        self.v_proj = nn.Linear(hidden_dim, attn_dim)
        self.temp = nn.Parameter(torch.tensor(math.log(10.0)))
        # Combine attended request context, max cosine sim, and sender proj
        self.scorer = nn.Sequential(
            nn.Linear(attn_dim * 2 + 1, attn_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, sender_state: torch.Tensor, req_tokens: torch.Tensor) -> torch.Tensor:
        # sender_state: (N_s, D), req_tokens: (N_r, D)
        s = self.sender_norm(sender_state.float())
        r = self.req_norm(req_tokens.float())
        q = nn.functional.normalize(self.q_proj(s), dim=-1)
        k = nn.functional.normalize(self.k_proj(r), dim=-1)
        v = self.v_proj(r)
        scale = self.temp.exp().clamp(max=50.0)
        sim = q @ k.t()  # (N_s, N_r)
        attn = nn.functional.softmax(sim * scale, dim=-1)
        ctx = attn @ v  # (N_s, attn_dim)
        max_sim = sim.max(dim=-1, keepdim=True).values  # (N_s, 1)
        feat = torch.cat([q, ctx, max_sim], dim=-1)
        return self.scorer(feat).squeeze(-1)  # (N_s,)


# --- Receiver evaluation helpers (exact match to teamcraft_crop_to_receiver_eval.py) ---
def feature_patch(crop: Image.Image) -> np.ndarray:
    crop = crop.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)
    hsv = np.asarray(crop.convert('HSV'), dtype=np.uint8)
    bins = np.stack((hsv[..., 0] // 22, hsv[..., 1] // 64, hsv[..., 2] // 64), axis=-1)
    bins[..., 0] = np.minimum(bins[..., 0], 11)
    key = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
    color = np.bincount(key.reshape(-1), minlength=192).astype(np.float32)
    color /= color.sum()
    gray = np.asarray(crop.convert('L'), dtype=np.float32) / 255.0
    gy, gx = np.gradient(gray)
    angle = ((np.arctan2(gy, gx) + math.pi) * 8 / (2 * math.pi)).astype(int) % 8
    edge = np.bincount(angle.reshape(-1), weights=np.hypot(gx, gy).reshape(-1), minlength=8).astype(np.float32)
    edge /= max(float(edge.sum()), 1e-8)
    vector = np.concatenate((0.8 * color, 0.2 * edge))
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def feature_crop(image: Image.Image, crop_size: int = 160) -> np.ndarray:
    if crop_size == 160:
        return feature_patch(image.convert('RGB').crop((48, 48, 112, 112)))
    return feature_patch(image.convert('RGB'))


def jpeg_crop(source: Image.Image, center: tuple[float, float], size: int = 160, quality: int = 70):
    half = size // 2
    x = max(0, min(640 - size, round(center[0] - half)))
    y = max(0, min(480 - size, round(center[1] - half)))
    crop = source.crop((x, y, x + size, y + size))
    stream = BytesIO()
    crop.save(stream, format='JPEG', quality=quality)
    stream.seek(0)
    with Image.open(stream) as im:
        return im.convert('RGB'), len(stream.getbuffer())


def build_mixed_receiver(train_rows, texture_dir: Path):
    refs = defaultdict(list)
    for row in train_rows:
        with Image.open(row['oracle_reply_rgb']) as im:
            refs[row['material']].append(feature_crop(im, 160))
    native = defaultdict(list)
    aliases = {
        'acacia_fence': ['acacia_planks'],
        'oak_fence': ['oak_planks'],
        'grass_block': ['grass_block_side', 'grass_block_top'],
        'pumpkin': ['pumpkin_side', 'pumpkin_top'],
    }

    def get_native(name: str):
        if name not in native:
            stems = aliases.get(name, [name]).copy()
            if name in ('oak_log', 'birch_log'):
                stems.append(name + '_top')
            for stem in stems:
                path = texture_dir / (stem + '.png')
                if path.is_file():
                    with Image.open(path) as src:
                        native[name].append(feature_patch(src))
        return native[name]

    def predict(im: Image.Image, candidates: list[str], crop_size: int = 160):
        q = feature_crop(im, crop_size)
        scores = {}
        for name in candidates:
            bank_refs = refs[name] if name in refs else get_native(name)
            if bank_refs:
                scores[name] = max(float(q @ v) for v in bank_refs)
        if not scores:
            return None, 0.0
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        margin = ordered[0][1] - (ordered[1][1] if len(ordered) > 1 else 0.0)
        return ordered[0][0], margin

    return predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('manifest', type=Path)
    p.add_argument('config_dir', type=Path)
    p.add_argument('texture_dir', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--reward-manifest', type=Path)
    p.add_argument('--steps', type=int, default=120)
    p.add_argument('--depths', type=int, choices=(1, 3), default=1)
    p.add_argument('--holdout-seed', type=int, default=88)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--contrastive-weight', type=float, default=0.5)
    p.add_argument('--reward-temperature', type=float, default=0.03)
    args = p.parse_args()

    torch.manual_seed(19)
    manifest = json.loads(args.manifest.read_text())
    all_train = manifest['splits']['train']
    train_rows = [r for r in all_train if r['seed'] != args.holdout_seed]
    eval_rows = [r for r in all_train if r['seed'] == args.holdout_seed] + manifest['splits']['validation']
    test_rows = manifest['splits']['test']
    assert len(test_rows) == 17

    reward_rows = {}
    if args.reward_manifest:
        rdata = json.loads(args.reward_manifest.read_text())
        reward_rows = {(r['seed'], r['index']): r for r in rdata['records']}

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    spec = {
        'variant': 'a',
        'adaptive_span': [2, 14],
        'train_depth': args.depths,
        'vision_round_mode': 'latent_carry',
        'conditioner': {'mode': 'question', 'hidden_size': 512, 'attention_heads': 8},
    }
    model = AdaptiveQwen2_5_VLForConditionalGeneration.from_base_pretrained(
        args.base,
        adaloop_config=spec,
        torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',
        local_files_only=True,
    ).cuda().eval()

    for name, param in model.named_parameters():
        param.requires_grad_('.adaln.' in name)
    adaln_params = [p for p in model.parameters() if p.requires_grad]

    def encode_img(path: str):
        with Image.open(path) as src:
            img = src.convert('RGB')
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': 'Inspect this view.'}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[prompt], images=[img], return_tensors='pt')
        return batch['pixel_values'].cuda(), batch['image_grid_thw'].cuda()

    # Pre-encode all images and extract deep ViT features for requests (frozen ViT, cond=0)
    cond_dim = model.config.text_config.hidden_size
    zero_cond = torch.zeros(1, 512, device='cuda', dtype=torch.bfloat16)
    img_cache = {}
    req_deep_cache = {}

    def get_encoded(rows):
        items = []
        for row in rows:
            for k in ('request_rgb', 'sender_goal_rgb'):
                if row[k] not in img_cache:
                    img_cache[row[k]] = encode_img(row[k])
            req_pv, req_grid = img_cache[row['request_rgb']]
            if row['request_rgb'] not in req_deep_cache:
                with torch.no_grad():
                    # Full ViT semantic features for the partner's RGB request
                    req_deep_cache[row['request_rgb']] = model.collect_vision_features(
                        req_pv, req_grid, zero_cond, depths=(1,)
                    )[0].detach()
            snd_pv, snd_grid = img_cache[row['sender_goal_rgb']]
            items.append((row, req_deep_cache[row['request_rgb']], snd_pv, snd_grid))
        return items

    train_items = get_encoded(train_rows)
    eval_items = get_encoded(eval_rows)
    test_items = get_encoded(test_rows)

    hidden_dim = train_items[0][1].shape[-1]
    conditioner = DeepRequestConditioner(hidden_dim, cond_dim=512, num_heads=8).cuda()
    head = DeepCrossViewHead(hidden_dim, attn_dim=256).cuda()

    # Check zero-shot cosine similarity baseline before training!
    def forward_item(item, req_override=None):
        row, req_deep, snd_pv, snd_grid = item
        if req_override is not None:
            req_deep = req_override[1]
        cond = conditioner(req_deep.unsqueeze(0))
        states = model.collect_vision_features(snd_pv, snd_grid, cond, depths=tuple(range(1, args.depths + 1)))
        gh, gw = int(snd_grid[0, 1]) // 2, int(snd_grid[0, 2]) // 2
        logits = [head(st, req_deep) for st in states]
        x0, y0, x1, y1 = row['reply_box']
        col = min(gw - 1, int(((x0 + x1) / 2) / 640 * gw))
        line = min(gh - 1, int(((y0 + y1) / 2) / 480 * gh))
        target = line * gw + col
        reward = reward_rows.get((row['seed'], row['index']))
        if reward is not None and reward['positive_count'] > 0:
            margins = torch.tensor(reward['margins'], device='cuda', dtype=torch.float32)
            masked = (margins / args.reward_temperature).masked_fill(margins <= 0, -1e4)
            soft_target = nn.functional.softmax(masked, dim=-1)
            loss = sum(-(soft_target * nn.functional.log_softmax(lg.float(), dim=-1)).sum() for lg in logits) / len(logits)
        else:
            t_tensor = torch.tensor([target], device='cuda')
            loss = sum(nn.functional.cross_entropy(lg.unsqueeze(0), t_tensor) for lg in logits) / len(logits)
        return loss, logits, target, gw, gh

    # Build within-scene pairs for contrastive training
    by_seed = defaultdict(list)
    for it in train_items:
        by_seed[it[0]['seed']].append(it)
    pairs = []
    for group in by_seed.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i][0], group[j][0]
                if r1['reply_box'] != r2['reply_box']:
                    if reward_rows and (
                        reward_rows[(r1['seed'], r1['index'])]['positive_count'] == 0
                        or reward_rows[(r2['seed'], r2['index'])]['positive_count'] == 0
                    ):
                        continue
                    pairs.append((group[i], group[j]))

    optimizer = torch.optim.AdamW([*adaln_params, *conditioner.parameters(), *head.parameters()], lr=args.lr, weight_decay=1e-2)
    pair_order = torch.randperm(len(pairs)).tolist()

    for step in range(args.steps):
        head.train()
        conditioner.train()
        optimizer.zero_grad(set_to_none=True)
        if step and step % len(pair_order) == 0:
            pair_order = torch.randperm(len(pairs)).tolist()
        it1, it2 = pairs[pair_order[step % len(pair_order)]]
        l1, lg1, t1, gw, gh = forward_item(it1)
        l2, lg2, t2, _, _ = forward_item(it2)
        if reward_rows and args.contrastive_weight > 0:
            m1 = torch.tensor(reward_rows[(it1[0]['seed'], it1[0]['index'])]['margins'], device='cuda', dtype=torch.float32)
            m2 = torch.tensor(reward_rows[(it2[0]['seed'], it2[0]['index'])]['margins'], device='cuda', dtype=torch.float32)
            p1 = nn.functional.softmax(lg1[-1].float(), dim=-1)
            p2 = nn.functional.softmax(lg2[-1].float(), dim=-1)
            c_loss = (
                nn.functional.softplus(0.02 + (p2 * m1).sum() - (p1 * m1).sum())
                + nn.functional.softplus(0.02 + (p1 * m2).sum() - (p2 * m2).sum())
            ) / 2.0
        elif args.contrastive_weight > 0:
            c_loss = (
                nn.functional.softplus(1.0 + lg2[-1][t1] - lg1[-1][t1])
                + nn.functional.softplus(1.0 + lg1[-1][t2] - lg2[-1][t2])
            ) / 2.0
        else:
            c_loss = 0.0
        loss = (l1 + l2) / 2.0 + args.contrastive_weight * c_loss
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 20 == 0 or step + 1 == args.steps:
            print(json.dumps({'step': step + 1, 'loss': float(loss.detach())}), flush=True)

    # Evaluate on frozen test set
    head.eval()
    conditioner.eval()
    predict_receiver = build_mixed_receiver(all_train, args.texture_dir)

    def eval_split(items, run_receiver=False):
        loc_hits = 0
        shuf_loc_hits = 0
        shuf_changed = 0
        rec_160 = 0
        rec_shuf_160 = 0
        rec_80 = 0
        rec_64 = 0
        rec_top2_64_oracle = 0
        bytes_160, bytes_80, bytes_64, bytes_top2 = [], [], [], []
        rows_out = []

        for it in items:
            row = it[0]
            same_seed = [o for o in items if o[0]['seed'] == row['seed'] and o[0]['index'] != row['index']]
            swap = same_seed[0] if same_seed else None
            with torch.no_grad():
                _, lg, _, gw, gh = forward_item(it)
                final_lg = lg[-1]
                top2_idx = torch.topk(final_lg, k=2).indices.tolist()
                idx = top2_idx[0]
                shuf_idx = int(forward_item(it, req_override=swap)[1][-1].argmax().item()) if swap else idx

            px = ((idx % gw) + 0.5) / gw * 640
            py = ((idx // gw) + 0.5) / gh * 480
            px2 = ((top2_idx[1] % gw) + 0.5) / gw * 640
            py2 = ((top2_idx[1] // gw) + 0.5) / gh * 480
            spx = ((shuf_idx % gw) + 0.5) / gw * 640
            spy = ((shuf_idx // gw) + 0.5) / gh * 480

            x0, y0, x1, y1 = row['reply_box']
            tx, ty = (x0 + x1) / 2, (y0 + y1) / 2
            hit = abs(px - tx) <= 80 and abs(py - ty) <= 80
            shit = abs(spx - tx) <= 80 and abs(spy - ty) <= 80
            loc_hits += int(hit)
            shuf_loc_hits += int(shit)
            shuf_changed += int(idx != shuf_idx)

            rec_info = {'seed': row['seed'], 'index': row['index'], 'loc_hit': hit, 'shuf_changed': idx != shuf_idx}
            if run_receiver:
                cfg = json.loads((args.config_dir / f"{row['seed']}.json").read_text())
                cands = sorted(n for n, cnt in cfg['bot2']['inventory'].items() if cnt > 0)
                with Image.open(row['sender_goal_rgb']) as src_im:
                    src = src_im.convert('RGB')
                im160, b160 = jpeg_crop(src, (px, py), 160)
                sim160, _ = jpeg_crop(src, (spx, spy), 160)
                im80, b80 = jpeg_crop(src, (px, py), 80)
                im64, b64 = jpeg_crop(src, (px, py), 64)
                im64_2, b64_2 = jpeg_crop(src, (px2, py2), 64)

                p160, m160 = predict_receiver(im160, cands, 160)
                ps160, _ = predict_receiver(sim160, cands, 160)
                p80, _ = predict_receiver(im80, cands, 80)
                p64, m64 = predict_receiver(im64, cands, 64)
                p64_2, m64_2 = predict_receiver(im64_2, cands, 64)

                rec_160 += int(p160 == row['material'])
                rec_shuf_160 += int(ps160 == row['material'])
                rec_80 += int(p80 == row['material'])
                rec_64 += int(p64 == row['material'])
                # Confidence-selected or oracle-of-2
                best_of_2 = p64 if m64 >= m64_2 else p64_2
                rec_top2_64_oracle += int(p64 == row['material'] or p64_2 == row['material'])
                bytes_160.append(b160)
                bytes_80.append(b80)
                bytes_64.append(b64)
                bytes_top2.append(b64 + b64_2)
                rec_info.update({
                    'material': row['material'],
                    'px': round(px, 2),
                    'py': round(py, 2),
                    'pred_160': p160,
                    'pred_shuf_160': ps160,
                    'pred_80': p80,
                    'pred_64': p64,
                })
            rows_out.append(rec_info)

        summary = {
            'n': len(items),
            'loc_hits': loc_hits,
            'shuf_loc_hits': shuf_loc_hits,
            'shuf_changed': shuf_changed,
        }
        if run_receiver:
            summary.update({
                'rec_160': rec_160,
                'rec_shuf_160': rec_shuf_160,
                'rec_80': rec_80,
                'rec_64': rec_64,
                'rec_top2_64_any': rec_top2_64_oracle,
                'mean_bytes_160': round(sum(bytes_160) / len(bytes_160)),
                'mean_bytes_80': round(sum(bytes_80) / len(bytes_80)),
                'mean_bytes_64': round(sum(bytes_64) / len(bytes_64)),
                'mean_bytes_top2_64': round(sum(bytes_top2) / len(bytes_top2)),
            })
        return summary, rows_out

    train_sum, _ = eval_split(train_items, run_receiver=False)
    eval_sum, _ = eval_split(eval_items, run_receiver=False)
    test_sum, test_rows_out = eval_split(test_items, run_receiver=True)

    result = {
        'model': args.base,
        'depths': args.depths,
        'steps': args.steps,
        'lr': args.lr,
        'contrastive_weight': args.contrastive_weight,
        'reward_manifest': str(args.reward_manifest) if args.reward_manifest else None,
        'train': train_sum,
        'heldout_val': eval_sum,
        'frozen_test': test_sum,
        'test_rows': test_rows_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('FINAL_RESULT', json.dumps({'train': train_sum, 'heldout_val': eval_sum, 'frozen_test': test_sum}), flush=True)


if __name__ == '__main__':
    main()
