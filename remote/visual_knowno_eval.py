"""Visual-KnowNo: Conformal Uncertainty-Triggered & Trustworthy Visual Communication.

Evaluates split conformal prediction (KnowNo, Lecture 11) and threat-model
robustness (Lecture 12) on the TeamCraft visual communication benchmark
(36 train/cal decisions across 9 scenes, 17 frozen test decisions across 5 scenes).

Two receivers:
  - Receiver A: Open-class visual-reference matcher (mixed: train + native textures),
    calibrated with leave-one-scene-out scoring on the 36 train rows (zero leakage).
  - Receiver B: Qwen2.5-VL-7B-Instruct zero-shot multiple-choice logit receiver,
    calibrated on the 36 train rows.
"""
import argparse
import json
import math
import string
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# --- Receiver A: Open-Class Visual-Reference Matcher ---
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


def add_linf_noise(im: Image.Image, eps_255: int, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(im, dtype=np.int16)
    noise = rng.integers(-eps_255, eps_255 + 1, size=arr.shape, dtype=np.int16)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, mode='RGB')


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

    def score_candidates(im: Image.Image, candidates: list[str], crop_size: int = 160, tau: float = 0.05) -> dict[str, float]:
        q = feature_crop(im, crop_size)
        raw = {}
        for name in candidates:
            bank_refs = refs[name] if name in refs else get_native(name)
            raw[name] = max(float(q @ v) for v in bank_refs) if bank_refs else 0.0
        vals = np.array([raw[c] for c in candidates], dtype=np.float64) / tau
        vals -= vals.max()
        exps = np.exp(vals)
        probs = exps / exps.sum()
        return {c: float(p) for c, p in zip(candidates, probs)}

    return score_candidates


# --- Receiver B: Qwen2.5-VL-7B-Instruct Zero-Shot Logit Receiver ---
class QwenLogitReceiver:
    def __init__(self, model_path: str):
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',
            local_files_only=True,
        ).cuda().eval()
        self.letters = list(string.ascii_uppercase)
        self.letter_tids = {}
        for ch in self.letters:
            ids = self.processor.tokenizer.encode(ch, add_special_tokens=False)
            self.letter_tids[ch] = ids[0]

    def score_candidates(self, im: Image.Image, candidates: list[str]) -> dict[str, float]:
        opts = self.letters[:len(candidates)]
        lines = [f"{ch}. {name.replace('_', ' ')}" for ch, name in zip(opts, candidates)]
        text = (
            "Look at the Minecraft block/material at the center of this image.\n"
            "Which candidate material from the inventory is it?\n"
            + "\n".join(lines)
            + "\nReply with only the single capital letter."
        )
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': im}, {'type': 'text', 'text': text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[prompt], images=[im], return_tensors='pt').to('cuda')
        with torch.no_grad():
            logits = self.model(**batch).logits[0, -1, :]
        tids = [self.letter_tids[ch] for ch in opts]
        opt_logits = logits[tids].float()
        probs = torch.softmax(opt_logits, dim=-1).cpu().numpy()
        return {c: float(p) for c, p in zip(candidates, probs)}


# --- Conformal Prediction Helpers ---
def conformal_quantile(cal_scores: list[float], alpha: float) -> float:
    n = len(cal_scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return 1.0
    if k < 1:
        return 0.0
    return float(sorted(cal_scores)[k - 1])


def prediction_set(probs: dict[str, float], q_hat: float) -> list[str]:
    return [c for c, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True) if (1.0 - p) <= q_hat + 1e-12]


def eval_conformal_single(records: list[dict], q_hat: float) -> dict:
    n = len(records)
    cov = 0
    set_sizes = []
    triggers = 0
    singletons = 0
    singleton_correct = 0
    greedy_correct = 0
    for r in records:
        probs = r['probs']
        y = r['material']
        cset = prediction_set(probs, q_hat)
        pred_top1 = max(probs.items(), key=lambda kv: kv[1])[0]
        greedy_correct += int(pred_top1 == y)
        cov += int(y in cset)
        set_sizes.append(len(cset))
        if len(cset) == 1:
            singletons += 1
            singleton_correct += int(cset[0] == y)
        else:
            triggers += 1
    return {
        'n': n,
        'q_hat': round(q_hat, 6),
        'greedy_acc': round(greedy_correct / n, 4),
        'coverage': round(cov / n, 4),
        'avg_set_size': round(sum(set_sizes) / n, 4),
        'trigger_rate': round(triggers / n, 4),
        'singleton_rate': round(singletons / n, 4),
        'confident_acc': round(singleton_correct / singletons, 4) if singletons > 0 else None,
        'confident_count': singletons,
    }


def eval_two_stage(stage1_recs: list[dict], stage2_ora160: list[dict], stage2_ora64: list[dict], q_hat: float) -> dict:
    base = eval_conformal_single(stage1_recs, q_hat)
    n = len(stage1_recs)
    post_160 = 0
    post_64 = 0
    bytes_s1 = []
    bytes_tot_160 = []
    bytes_tot_64 = []
    for r1, r2_160, r2_64 in zip(stage1_recs, stage2_ora160, stage2_ora64):
        cset = prediction_set(r1['probs'], q_hat)
        bytes_s1.append(r1['bytes'])
        if len(cset) == 1:
            hit1 = int(cset[0] == r1['material'])
            post_160 += hit1
            post_64 += hit1
            bytes_tot_160.append(r1['bytes'])
            bytes_tot_64.append(r1['bytes'])
        else:
            p2_160 = max(r2_160['probs'].items(), key=lambda kv: kv[1])[0]
            p2_64 = max(r2_64['probs'].items(), key=lambda kv: kv[1])[0]
            post_160 += int(p2_160 == r1['material'])
            post_64 += int(p2_64 == r1['material'])
            bytes_tot_160.append(r1['bytes'] + r2_160['bytes'])
            bytes_tot_64.append(r1['bytes'] + r2_64['bytes'])
    base.update({
        'post_clarif_acc_ora160': round(post_160 / n, 4),
        'post_clarif_acc_ora64': round(post_64 / n, 4),
        'mean_bytes_stage1': round(sum(bytes_s1) / n),
        'mean_bytes_total_ora160': round(sum(bytes_tot_160) / n),
        'mean_bytes_total_ora64': round(sum(bytes_tot_64) / n),
    })
    return base


def auroc(neg_scores: list[float], pos_scores: list[float]) -> float:
    pairs = 0
    wins = 0.0
    for n_s in neg_scores:
        for p_s in pos_scores:
            pairs += 1
            if p_s > n_s:
                wins += 1.0
            elif p_s == n_s:
                wins += 0.5
    return round(wins / pairs, 4) if pairs else 0.5


def ood_scores(records: list[dict]) -> tuple[list[float], list[float]]:
    one_minus_max = [1.0 - max(r['probs'].values()) for r in records]
    entropy = [-sum(p * math.log(max(p, 1e-12)) for p in r['probs'].values()) for r in records]
    return one_minus_max, entropy


def eval_threat(records: list[dict], q_hat: float) -> dict:
    n = len(records)
    greedy_ok = 0
    triggers = 0
    unsafe_wrong = 0
    safe_ok = 0
    cov = 0
    for r in records:
        probs = r['probs']
        y = r['material']
        top1 = max(probs.items(), key=lambda kv: kv[1])[0]
        greedy_ok += int(top1 == y)
        cset = prediction_set(probs, q_hat)
        cov += int(y in cset)
        if len(cset) == 1:
            if cset[0] == y:
                safe_ok += 1
            else:
                unsafe_wrong += 1
        else:
            triggers += 1
    return {
        'n': n,
        'greedy_acc': round(greedy_ok / n, 4),
        'greedy_wrong_rate': round(1.0 - greedy_ok / n, 4),
        'knowno_trigger_rate': round(triggers / n, 4),
        'knowno_unsafe_wrong_rate': round(unsafe_wrong / n, 4),
        'knowno_safe_correct_rate': round(safe_ok / n, 4),
        'knowno_coverage': round(cov / n, 4),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('manifest', type=Path)
    p.add_argument('config_dir', type=Path)
    p.add_argument('texture_dir', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text())
    train_rows = manifest['splits']['train']
    test_rows = manifest['splits']['test']
    assert len(train_rows) == 36 and len(test_rows) == 17

    cands_cache = {}
    def get_cands(seed: int) -> list[str]:
        if seed not in cands_cache:
            cfg = json.loads((args.config_dir / f'{seed}.json').read_text())
            cands_cache[seed] = sorted(n for n, cnt in cfg['bot2']['inventory'].items() if cnt > 0)
        return cands_cache[seed]

    def target_center(row):
        x0, y0, x1, y1 = row['reply_box']
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    # --- Receiver A: Temperature selection on 36 LOSO train rows ---
    loso_receivers = {}
    for seed in sorted({r['seed'] for r in train_rows}):
        loso_receivers[seed] = build_mixed_receiver([r for r in train_rows if r['seed'] != seed], args.texture_dir)
    full_mixed_receiver = build_mixed_receiver(train_rows, args.texture_dir)

    tau_nll = {}
    for tau in (0.05, 0.10):
        nlls = []
        for row in train_rows:
            with Image.open(row['sender_goal_rgb']) as src:
                im160, _ = jpeg_crop(src.convert('RGB'), target_center(row), 160)
            probs = loso_receivers[row['seed']](im160, get_cands(row['seed']), 160, tau=tau)
            nlls.append(-math.log(max(probs[row['material']], 1e-12)))
        tau_nll[str(tau)] = round(sum(nlls) / len(nlls), 4)
    best_tau = min((0.05, 0.10), key=lambda t: tau_nll[str(t)])
    print(f'Receiver A LOSO NLL: {tau_nll}, selected tau={best_tau}', flush=True)

    # Calibrate Receiver A on 36 LOSO train rows (160x160 and 64x64)
    cal_A_160, cal_A_64, cal_A_160_probs = [], [], []
    for row in train_rows:
        cands = get_cands(row['seed'])
        with Image.open(row['sender_goal_rgb']) as src:
            rgb = src.convert('RGB')
            im160, _ = jpeg_crop(rgb, target_center(row), 160)
            im64, _ = jpeg_crop(rgb, target_center(row), 64)
        p160 = loso_receivers[row['seed']](im160, cands, 160, tau=best_tau)
        p64 = loso_receivers[row['seed']](im64, cands, 64, tau=best_tau)
        cal_A_160.append(1.0 - p160[row['material']])
        cal_A_64.append(1.0 - p64[row['material']])
        cal_A_160_probs.append(p160)

    # --- Receiver B: Qwen2.5-VL-7B-Instruct ---
    print(f'Loading Qwen2.5-VL-7B from {args.base}...', flush=True)
    qwen_rec = QwenLogitReceiver(args.base)
    cal_B_160, cal_B_64, cal_hyb_160 = [], [], []
    for idx, row in enumerate(train_rows):
        cands = get_cands(row['seed'])
        with Image.open(row['sender_goal_rgb']) as src:
            rgb = src.convert('RGB')
            im160, _ = jpeg_crop(rgb, target_center(row), 160)
            im64, _ = jpeg_crop(rgb, target_center(row), 64)
        p160 = qwen_rec.score_candidates(im160, cands)
        p64 = qwen_rec.score_candidates(im64, cands)
        cal_B_160.append(1.0 - p160[row['material']])
        cal_B_64.append(1.0 - p64[row['material']])
        pa160 = cal_A_160_probs[idx]
        cal_hyb_160.append(1.0 - (0.5 * pa160[row['material']] + 0.5 * p160[row['material']]))
    print('Calibration scoring complete.', flush=True)

    # --- Score Frozen Test Crops (Clean + Stage1 Center + Threats) ---
    rng = np.random.default_rng(2026)
    test_A = defaultdict(list)
    test_B = defaultdict(list)
    test_hyb = defaultdict(list)

    for idx, row in enumerate(test_rows):
        cands = get_cands(row['seed'])
        tx, ty = target_center(row)
        same_seed = [o for o in test_rows if o['seed'] == row['seed'] and o['index'] != row['index']]
        spoof_row = same_seed[0] if same_seed else test_rows[(idx + 1) % len(test_rows)]
        stx, sty = target_center(spoof_row)

        with Image.open(row['sender_goal_rgb']) as src:
            rgb = src.convert('RGB')
            crops = {
                'oracle_160': jpeg_crop(rgb, (tx, ty), 160, 70),
                'oracle_64': jpeg_crop(rgb, (tx, ty), 64, 70),
                'center_160': jpeg_crop(rgb, (320.0, 240.0), 160, 70),
                'T1_shift_40': jpeg_crop(rgb, (tx + 40.0, ty), 160, 70),
                'T1_shift_80': jpeg_crop(rgb, (tx + 80.0, ty), 160, 70),
                'T2_spoof_same_scene': jpeg_crop(rgb, (stx, sty), 160, 70),
                'T3_jpeg_q10': jpeg_crop(rgb, (tx, ty), 160, 10),
            }
        ora_im = crops['oracle_160'][0]
        crops['T4_linf_16'] = (add_linf_noise(ora_im, 16, rng), crops['oracle_160'][1])
        crops['T4_linf_32'] = (add_linf_noise(ora_im, 32, rng), crops['oracle_160'][1])

        for mode, (im, nbytes) in crops.items():
            csize = 64 if mode == 'oracle_64' else 160
            pa = full_mixed_receiver(im, cands, csize, tau=best_tau)
            pb = qwen_rec.score_candidates(im, cands)
            phyb = {c: 0.5 * pa[c] + 0.5 * pb[c] for c in cands}
            test_A[mode].append({'seed': row['seed'], 'index': row['index'], 'material': row['material'], 'probs': pa, 'bytes': nbytes})
            test_B[mode].append({'seed': row['seed'], 'index': row['index'], 'material': row['material'], 'probs': pb, 'bytes': nbytes})
            test_hyb[mode].append({'seed': row['seed'], 'index': row['index'], 'material': row['material'], 'probs': phyb, 'bytes': nbytes})

    # --- Assemble Conformal & Threat Results ---
    alphas = [0.10, 0.20, 0.30]
    conformal_results = {'receiver_A_mixed': {}, 'receiver_B_qwen7b': {}, 'hybrid_0.5A_0.5B': {}}
    for alpha in alphas:
        qa_160 = conformal_quantile(cal_A_160, alpha)
        qa_64 = conformal_quantile(cal_A_64, alpha)
        qb_160 = conformal_quantile(cal_B_160, alpha)
        qb_64 = conformal_quantile(cal_B_64, alpha)
        qhyb_160 = conformal_quantile(cal_hyb_160, alpha)

        conformal_results['receiver_A_mixed'][str(alpha)] = {
            'oracle_160': eval_conformal_single(test_A['oracle_160'], qa_160),
            'oracle_64': eval_conformal_single(test_A['oracle_64'], qa_64),
            'center_160_two_stage': eval_two_stage(test_A['center_160'], test_A['oracle_160'], test_A['oracle_64'], qa_160),
        }
        conformal_results['receiver_B_qwen7b'][str(alpha)] = {
            'oracle_160': eval_conformal_single(test_B['oracle_160'], qb_160),
            'oracle_64': eval_conformal_single(test_B['oracle_64'], qb_64),
            'center_160_two_stage': eval_two_stage(test_B['center_160'], test_B['oracle_160'], test_B['oracle_64'], qb_160),
        }
        conformal_results['hybrid_0.5A_0.5B'][str(alpha)] = {
            'oracle_160': eval_conformal_single(test_hyb['oracle_160'], qhyb_160),
        }

    threat_modes = ['oracle_160', 'T1_shift_40', 'T1_shift_80', 'T2_spoof_same_scene', 'T3_jpeg_q10', 'T4_linf_16', 'T4_linf_32']
    qa_20 = conformal_quantile(cal_A_160, 0.20)
    qb_20 = conformal_quantile(cal_B_160, 0.20)
    qhyb_20 = conformal_quantile(cal_hyb_160, 0.20)
    threat_results = {
        'alpha': 0.20,
        'receiver_A_mixed': {m: eval_threat(test_A[m], qa_20) for m in threat_modes},
        'receiver_B_qwen7b': {m: eval_threat(test_B[m], qb_20) for m in threat_modes},
        'hybrid_0.5A_0.5B': {m: eval_threat(test_hyb[m], qhyb_20) for m in threat_modes},
    }

    ood_targets = ['T1_shift_80', 'T2_spoof_same_scene', 'T4_linf_32']
    ood_auroc = {}
    for name, store in [('receiver_A_mixed', test_A), ('receiver_B_qwen7b', test_B), ('hybrid_0.5A_0.5B', test_hyb)]:
        clean_max, clean_ent = ood_scores(store['oracle_160'])
        ood_auroc[name] = {}
        for tm in ood_targets:
            pos_max, pos_ent = ood_scores(store[tm])
            ood_auroc[name][tm] = {
                'auroc_1_minus_max_prob': auroc(clean_max, pos_max),
                'auroc_entropy': auroc(clean_ent, pos_ent),
            }

    output_data = {
        'model': args.base,
        'train_cal_n': len(train_rows),
        'frozen_test_n': len(test_rows),
        'receiver_A_tau_selection_loso_nll': tau_nll,
        'receiver_A_selected_tau': best_tau,
        'ood_auroc': ood_auroc,
        'conformal': conformal_results,
        'threats_alpha_0.20': threat_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_data, indent=2) + '\n')
    print('VISUAL_KNOWNO_DONE', json.dumps(output_data), flush=True)


if __name__ == '__main__':
    main()
