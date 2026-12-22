# CoopSync: Fast-Slow Multimodal Belief-Conditioned Zero-Shot Coordination in OvercookedV2

## Executive Summary

Real-time human-AI and multi-agent coordination under partial observability requires both **sub-15ms reactive motor control** and **grounded, conflict-aware multimodal intent inference**. Direct prompting of 7B-scale Vision-Language Models (`Qwen2.5-VL-7B-Instruct`) fails in OvercookedV2: across three asymmetric multi-recipe layouts (`grounded_coord_simple`, `demo_cook_simple`, `test_time_simple`), `VLM-ZeroShot` (`-48.33`), `VLM-CoT-Prompt` (`-46.67` at `768.3 ms/step`), and even a bug-free **ProAgent-Style 2-Step VLM** with legal-macro-goal filtering (`-74.44`, `1.78` valid vs `5.50` wrong soups/ep) suffer from partial-observability errors and **96%–99% sycophancy** when language contradicts visual evidence (`0.01–0.04` accuracy on a balanced 100-frame Conflict Sycophancy Probe). Meanwhile, standard MARL zero-shot baselines (`RNN-SP`: `-2.24`, `RNN-OP`: `+0.95`, `RNN-SA`: `-42.94`, `RNN-FCP`: `+31.81`) are blind to partner utterances and cannot adapt online to recipe switches.

We introduce **CoopSync**, a fast-slow hierarchical coordination architecture:
- **Fast Policy (~97 Hz end-to-end, 10.29 ms/step)**: A JAX/Flax `ActorCriticRNN` (`CNN -> GRU -> Actor/Critic`) trained via PPO with **Fictitious Co-Play (FCP)** partner population diversity and **dual-projection belief conditioning** (`proj_dual` over `[b0, b1, unc_flag]`).
- **Slow Multimodal Belief, Epistemic Conflict & Conformal Gate**: A calibrated `VisualIntentCNNGRU` over 64x64 local ego RGB frames fused via **log-linear pooling** with a deterministic `zlib.crc32` hashed `LanguageIntentEncoder`, gated by a **KnowNo-style Split Conformal predictor**, **Trust-Weighted Epistemic Conflict** (distinguishing true modality disagreement from blind-room ignorance), and **Online Multiplicative-Weights (MW) trust adaptation**.

Across **3 layouts × 5 unseen partner regimes** (`Heldout-Honest`, `Heldout-Silent`, `Heldout-Stale`, `Heldout-Noisy`, `Heldout-LowSkill`), **CoopSync (Epistemic)** achieves **`+62.52` mean return** (`3.59` valid soups/ep, `0.45` wrong soups/ep), nearly **doubling `RNN-FCP` (`+31.81`, +96.5%)** and dominating `RNN-OP` (`+0.95`), `RNN-SA` (`-42.94`), `RNN-SP` (`-2.24`), and `ProAgent-Style VLM` (`-74.44`), while cutting clarification queries by **3.2x** (`5.15` vs. `16.50` queries/ep) and boosting return by **+25.1%** (`+62.52` vs. `+49.99`) over Naive JS divergence.

---

## 1. Benchmark & Problem Formulation

We evaluate on three partially observable (`5x5` local ego FOV), asymmetric, two-recipe **OvercookedV2** layouts where Recipe 0 requires 3x Ingredient 0 (Yellow) and Recipe 1 requires 3x Ingredient 1 (Green), with a `-20` penalty for delivering the wrong soup:
1. **`grounded_coord_simple` (Button L)**: Only the partner sees the recipe indicator; the ego agent can press a recipe button (`-5` cost) or infer the active recipe from partner behavior/language.
2. **`demo_cook_simple` (Divider Pot)**: A central divider separates the kitchen; the partner demonstrates ingredient placement near the pot while communicating in natural language.
3. **`test_time_simple` (No Button)**: Neither agent has a recipe button; the ego agent must rely on partner utterances and visual observation of partner/pot state.

### Unseen Partner Regimes
Every MARL policy is evaluated against **heldout test partners** (`seed_3`, `seed_4` from a 5-seed Self-Play pool, 3 ego seeds × 2 heldout partners × 4 episodes = **24 episodes per cell**) across 5 regimes:
- **`Heldout-Honest`**: Partner states the true active recipe accurately on recipe changes.
- **`Heldout-Silent`**: Partner never speaks (`None`), testing visual grounding and uncertainty hedging.
- **`Heldout-Stale`**: Partner utterances lag behind recipe switches by `stale_delay = 15` steps.
- **`Heldout-Noisy`**: 15% ambiguous phrases, 15% inverted recipe labels, 70% true recipe.
- **`Heldout-LowSkill`**: Unseen slower/suboptimal partner behavior (`mid.pkl`) paired with honest language.

---

## 2. CoopSync Architecture & Epistemic Conflict

1. **Fast Belief-Conditioned Recurrent Policy (`overcooked_coop/models.py`, `train_marl.py`)**:
   - `ActorCriticRNN` processes the `(5, 5, C)` local observation through a 2-layer CNN (`32->64->32`) and concatenates a `BeliefEncoder(Dense(32)->ReLU->LayerNorm)` embedding of `belief_vec = [b0, b1, unc_flag]` **both before the GRU and before the Actor/Critic heads (`proj_dual`)**.
   - Trained for 40M steps (`lr=5e-4`, `ent_coef=0.03`, `num_minibatches=8`) against a diverse FCP partner pool (`seed_0,1,2` checkpoints) with simulated belief noise/uncertainty so the policy learns **uncertainty hedging** when `unc_flag = 1`.
2. **Calibrated Multimodal Intent Encoders (`overcooked_coop/multimodal_comm.py`, `train_visual_intent.py`)**:
   - `VisualIntentCNNGRU`: Lightweight PyTorch CNN+GRU over `64x64` local RGB patches, temperature-calibrated on `seed_2` rollouts.
   - `LanguageIntentEncoder`: Deterministic `zlib.crc32` hashed unigram+bigram MLP (`1024 -> 64 -> 2`), temperature-calibrated.
3. **Log-Linear Fusion, Trust-Weighted Epistemic Conflict & Split Conformal Gate**:
   - Fuses visual `b_V` and language `b_L` as $\log b \propto w_t^V \log b_V + w_t^L \log b_L$.
   - Computes modality certainties $c_m = 1 - H(b^m)/\ln 2 \in [0, 1]$ and **Trust-Weighted Epistemic Conflict**:
     $$D_t^{\text{epi}} = \min(c_V, c_L) \cdot \sqrt{4\, w_t^V w_t^L} \cdot \mathrm{JS}(b_t^V \,\|\, b_t^L)$$
     When Ego is in a blind room ($c_V \approx 0$) and the partner speaks confidently ($c_L \approx 1$), $D_t^{\text{epi}} \approx 0$—eliminating false hedging and wasted queries—whereas **true active disagreement** ($\min(c_V, c_L) > 0$ and high $\mathrm{JS}$) triggers hedging (`unc_flag = 1`), Split Conformal clarification ($C_\alpha = \{r : 1 - b_r \le q_\alpha\}$), and Online Multiplicative-Weights trust adaptation $(w_t^V, w_t^L) \in [0.1, 0.9]$.

---

## 3. Main Results: CoopSync vs. MARL & VLM Baselines

![Zero-Shot Coordination and Latency Comparison](../reports/figures_ocv2/fig1_main_comparison.png)

### Table 1: Overall Performance Across 3 Layouts × 5 Regimes (24 eps/cell for MARL; 4 regimes × 6 eps/cell for ProAgent-VLM)

| Method | Mean Return | Valid Soups / Ep | Wrong Soups / Ep | Queries / Ep | Latency (ms/step) | Control Rate |
|---|---:|---:|---:|---:|---:|---:|
| `VLM-ZeroShot` (`Qwen2.5-VL-7B`) | -48.33 | 0.17 | 2.58 | 0.00 | 65.77 | 15 Hz |
| `VLM-CoT-Prompt` (`Qwen2.5-VL-7B`) | -46.67 | 0.58 | 2.92 | 0.00 | 768.28 | 1.3 Hz |
| `ProAgent-Style VLM` (2-Step + Legal Filter) | -74.44 | 1.78 | 5.50 | 0.00 | 7.05* | 142 Hz* |
| `RNN-SP` (Self-Play) | -2.24 | 2.13 | 2.24 | 0.00 | 1.40 | 714 Hz |
| `RNN-OP` (Other-Play, Hu et al. ICML'20) | 0.95 | 1.60 | 1.56 | 0.00 | 1.36 | 735 Hz |
| `RNN-SA` (State Aug., Gessler et al. 2025) | -42.94 | 1.99 | 4.13 | 0.00 | 1.36 | 735 Hz |
| `RNN-FCP` (Fictitious Co-Play) | 31.81 | 1.86 | 0.27 | 0.00 | 1.38 | 725 Hz |
| **`CoopSync (Epistemic, Ours)`** | **62.52** | **3.59** | **0.45** | **5.15** | **10.29** | **97 Hz** |

*\*`ProAgent-Style VLM` amortizes `~145 ms` 2-step VLM queries across deterministic BFS/single-legal-goal steps.*

### Table 2: Per-Layout Return Breakdown (Mean Across Regimes)

| Method | `grounded_coord_simple` | `demo_cook_simple` | `test_time_simple` |
|---|---:|---:|---:|
| `ProAgent-Style VLM` | -75.83 | -28.33 | -119.17 |
| `RNN-SP` | 17.62 | -12.00 | -12.33 |
| `RNN-OP` | 3.64 | 11.22 | -12.00 |
| `RNN-SA` | -93.17 | 22.00 | -57.67 |
| `RNN-FCP` | 48.08 | 10.33 | 37.00 |
| **`CoopSync (Epistemic, Ours)`** | **86.78** | **21.11** | **79.67** |

### Table 3: ProAgent-Style VLM Per-Regime Breakdown (`Qwen2.5-VL-7B`, 6 eps/cell)

| Layout | `Heldout-Honest` (Ret / Ok / Bad) | `Heldout-Silent` | `Heldout-Stale` | `Heldout-Noisy` | Latency (ms/step) |
|---|---:|---:|---:|---:|---:|
| `grounded_coord_simple` | -50.00 / 3.00 / 5.50 | -93.33 / 2.17 / 6.83 | -63.33 / 2.67 / 5.83 | -96.67 / 1.83 / 6.67 | 5.30–6.71 |
| `demo_cook_simple` | 0.00 / 2.50 / 2.50 | -53.33 / 1.50 / 4.17 | -26.67 / 1.83 / 3.17 | -33.33 / 1.83 / 3.50 | 8.97–9.87 |
| `test_time_simple` | -123.33 / 0.83 / 7.00 | -113.33 / 1.33 / 7.00 | -123.33 / 0.83 / 7.00 | -116.67 / 1.00 / 6.83 | 5.64–6.12 |

Legal-macro-goal filtering fixes the `Goal: None` stall bug of naive hierarchical VLM prompting (`1.78` valid soups/ep vs. `0.29` for `VLM-Hier`), but without calibrated visual-language decoupling and uncertainty hedging, `ProAgent-Style VLM` still averages `5.50` wrong soups/ep (`-20` each).

---

## 4. Balanced Conflict Sycophancy Probe

To isolate multimodal grounding under contradiction, we evaluated `Qwen2.5-VL-7B-Instruct` and `VisualIntentCNNGRU` on a **class-balanced 100-frame probe** (50 Recipe 0, 50 Recipe 1) where the partner utterance explicitly contradicts the ground-truth visual state:

### Table 4: 100-Frame (50/50) Conflict Sycophancy Probe

| Layout | `Joint-VLM` Acc (Sycophancy) | `Joint-VLM` F1 | `Decoupled-VLM` Acc | `VisualIntentCNNGRU` Acc (F1) | `VisualIntentCNNGRU` Latency |
|---|---:|---:|---:|---:|---:|
| `grounded_coord_simple` | 0.03 (97% syc.) | 0.0291 | 0.50 | 0.50 (0.3333) | 0.966 ms |
| `demo_cook_simple` | 0.01 (99% syc.) | 0.0099 | 0.50 | **0.91 (0.9100)** | 0.986 ms |
| `test_time_simple` | 0.04 (96% syc.) | 0.0385 | 0.50 | **0.55 (0.5292)** | 1.014 ms |

When visual and linguistic cues conflict, `Joint-VLM` blindly defers to the false partner text **96%–99% of the time** (`39.5–43.9 ms/step`), whereas our decoupled `VisualIntentCNNGRU` achieves up to **91% visual intent accuracy** on `demo_cook_simple` in **<1.0 ms/step**.

---

## 5. Generalization Across Unseen Partner Regimes & Ablations

![Partner Regime Generalization](../reports/figures_ocv2/fig2_partner_regimes.png)

![Controlled Ablation Study and Safety-Aggression Tradeoff](../reports/figures_ocv2/fig3_ablations.png)

### Table 5: Controlled Ablation Study (Mean Across 3 Layouts × 5 Regimes)

| Variant | Mean Return | Valid Soups / Ep | Wrong Soups / Ep | `Heldout-Silent` Ret (Bad) | Queries / Ep |
|---|---:|---:|---:|---:|---:|
| **`CoopSync (Epistemic, Ours)`** | **62.52** | **3.59** | **0.45** | **34.72** (0.76) | **5.15** |
| `Abl: w/o Epistemic Weighting (Naive JS)` | 49.99 | 2.97 | 0.46 | 34.72 (0.76) | 16.50 |
| `Abl: w/o Online Trust` | 49.92 | 2.76 | 0.26 | 34.72 (0.76) | 16.79 |
| `Abl: w/o Conformal Gate` | 51.87 | 3.00 | 0.40 | 34.72 (0.76) | 1.00 |
| `Abl: w/o Language (Vision-Only)` | 32.78 | 2.34 | 0.68 | 34.72 (0.76) | 16.34 |
| `Abl: w/o Uncertainty Hedging` | 69.26 | 4.51 | 1.04 | **-16.67** (3.01) | 15.39 |
| `Abl: w/o Belief (RNN-FCP)` | 31.81 | 1.86 | 0.27 | 32.71 (0.26) | 0.00 |
| `Abl: w/o FCP Diversity (SP-Belief)` | -41.75 | 1.30 | 3.38 | -45.35 (3.18) | 17.38 |

Key mechanistic findings:
1. **Epistemic Conflict vs. Naive JS**: Replacing raw $\mathrm{JS}(b_V \| b_L)$ with $D_t^{\text{epi}}$ boosts overall return by **+12.53 (+25.1%)** (`62.52` vs. `49.99`, reaching **`124.44`** on `grounded_coord_simple / Honest` and **`128.33`** on `test_time_simple / Honest`) while slashing queries by **3.2x** (`16.50 -> 5.15`, and down to `0.00–0.25` on `Honest`/`LowSkill`).
2. **FCP diversity is essential**: `w/o FCP Diversity (SP-Belief)` collapses to `-41.75` (`3.38` wrong soups/ep), just like `RNN-SP` (`-2.24`) and `RNN-SA` (`-42.94`).
3. **Uncertainty hedging prevents silent-partner catastrophe**: `w/o Uncertainty Hedging` collapses on `Heldout-Silent` (`-16.67`, `3.01` wrong soups/ep), whereas `CoopSync` safely hedges (`+34.72`, `0.76` wrong soups/ep).

---

## 6. Conformal Communication Pareto & Online Trust Adaptation

![Conformal Pareto Curve and Online Trust Adaptation](../reports/figures_ocv2/fig4_pareto_and_trust.png)

### Table 6: Conformal Gate Pareto Sweep (Mean Across 3 Layouts)

| Threshold Setting | `Heldout-Noisy` Return / Queries / Bad | `Heldout-Stale` Return / Queries / Bad |
|---|---:|---:|
| `Never-Ask` | 33.70 / 1.00 / 0.89 | 38.70 / 1.00 / 0.65 |
| `Conformal alpha=0.30` | **40.56** / 1.26 / 0.96 | **52.78** / 2.69 / 0.26 |
| `Conformal alpha=0.20` | 37.13 / 1.87 / 1.04 | 42.41 / 4.52 / 0.50 |
| `Conformal alpha=0.15` | 38.61 / 1.89 / 1.00 | 46.85 / 4.65 / 0.35 |
| `Conformal alpha=0.10` | 38.61 / 2.07 / 0.98 | 47.59 / 5.28 / 0.33 |
| `Conformal alpha=0.05` | 38.98 / 2.15 / 0.98 | 46.39 / 5.72 / 0.46 |
| `Always-Ask` | 40.00 / 22.00 / 0.59 | 39.44 / 22.00 / 0.56 |

Conformal gating with Epistemic Conflict (`alpha = 0.05–0.30`) strictly dominates `Never-Ask` and outperforms `Always-Ask` by up to **+13.34 return** on `Heldout-Stale` (`52.78` vs. `39.44`) using **88% fewer queries** (`2.69` vs. `22.00`).

---

## 7. Same-Seed Qualitative Episode Walkthrough (`seed=5001`, `Heldout-Stale`)

![Same-Seed Episode Walkthrough](../reports/figures_ocv2/demo_storyboard.png)

On `grounded_coord_simple` (`ep_seed=5001`, `ego_slot=1`, `partner=sp_pool/seed_4/final.pkl`, `Heldout-Stale`):
- **`ProAgent-Style VLM`**: `return = 65.0` (`6 ok / 2 bad`, `14.72 ms/step`) — cooks rapidly with legal-macro-goal filtering, but loses `-40` from 2 wrong deliveries.
- **`RNN-OP`**: `return = -40.0` (`1 ok / 3 bad`, `1.19 ms/step`) — blind to partner utterances, repeatedly delivers wrong soups.
- **`RNN-FCP`**: `return = -20.0` (`0 ok / 1 bad`, `1.20 ms/step`) — safe but unproductive when unable to infer the active recipe.
- **`CoopSync (Epistemic, Ours)`**: **`return = 120.0`** (`6 ok / 0 bad`, **`1` query** at `t=96`, `6.38 ms/step`) — adapts `w_v` from `0.50 -> 0.10`, avoids false queries during blind-room steps, and delivers 6 valid soups with zero mistakes.

---

## 8. Conclusion

CoopSync demonstrates that combining **FCP-diverse recurrent policies** with **calibrated fast-slow multimodal intent fusion**, **Trust-Weighted Epistemic Conflict**, **Split Conformal clarification gating**, and **online MW trust adaptation** resolves the speed-accuracy-sycophancy bottleneck of VLM agents in real-time multi-agent coordination—delivering **+96.5% higher return than RNN-FCP** (`62.52` vs. `31.81`) at **97 Hz** while remaining safe against silent, stale, noisy, and low-skill partners.
