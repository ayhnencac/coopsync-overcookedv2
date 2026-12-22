# (1) Project Title
**Robust Visual-KnowNo: Uncertainty-Aligned and Trustworthy Visual Communication for Embodied Multi-Agent Collaboration**

---

# (2) Team Information

**Team Members:** Junhao Huang, Heyang Li, Yifan Zhu

---

# (3) Problem Motivation

Imagine two embodied agents collaborating to build a 3D structure in Minecraft. **Receiver B** stands at the build site with its live egocentric camera and block inventory, pointing to an empty cell where it needs to know which material to place. **Sender A** observes the target blueprint from a different camera viewpoint and must send a compact visual crop back to B over a bandwidth-limited channel. In practice, this simple collaboration breaks down in three ways:
1. **Bandwidth vs. Crop Ambiguity:** Large `160×160` crops (~6.7–7.2 KB) waste bandwidth and include distracting background blocks, whereas tight `64×64` crops (~1.5 KB) can miss the target or omit disambiguating context.
2. **Blind Overconfidence:** Standard receivers output a greedy top-1 action even when a crop is ambiguous or off-target, never knowing *when* to ask for clarification.
3. **Channel Fragility & Spoofing:** Real-world visual channels suffer from localization jitter, severe JPEG compression, pixel noise, or Byzantine/spoofed partner crops that look valid in isolation yet depict the wrong target.

Grounded in *Interactive AI* (Lectures 10–12), we address these failures jointly: parameter-shared cross-view agent modeling (Lecture 10), conformal uncertainty-triggered communication (Lecture 11), and adversarially trustworthy defense (Lecture 12).

---

# (4) Background & Related Work

- **Embodied Multi-Agent Benchmarks:** **TeamCraft** (Long et al., 2024) evaluates visual collaboration in Minecraft, and **COMBO** (Zhang et al., 2024) studies decentralized cooking/puzzle tasks with RGB exchange. Our controlled sender-only-goal TeamCraft Build variant isolates visual communication necessity by hiding the blueprint from the receiver.
- **Cross-Agent Modeling & Adaptive Vision:** Parameter sharing and joint-action/agent modeling (Lecture 10) enable agents to infer partner intent from observations. **AdaLoop** (2026) adds adaptive recurrent vision passes, but prior layer-0 `patch_embed` request conditioning failed to achieve cross-view semantic invariance.
- **Uncertainty-Aligned Communication & Robustness:** **KnowNo** (Ren et al., 2023; Lecture 11) uses Split Conformal Prediction to trigger human help when an LLM planner's prediction set exceeds size 1. Meanwhile, adversarial robustness (Madry et al., 2018; Lecture 12) shows that uncalibrated models fail silently under $L_\infty$ and adaptive perturbations. **Gap:** No prior work unifies foveated cross-view visual communication with conformal uncertainty gating and multi-agent channel threat robustness.

---

# (5) Problem Formulation and Goals

We model the interaction as a bandwidth-constrained **Dec-POMDP / POSG**. At each decision step, Receiver B observes its live RGB view $o_B$ and candidate inventory $\mathcal{Y}$ and sends a visual query $q$. Sender A observes its private target view $o_A$ and selects a compact JPEG crop message $m$ ($\le 16\text{ KB}$ budget). Receiver B outputs a calibrated conformal prediction set $C_\alpha(m) \subseteq \mathcal{Y}$:
- **Autonomous Action:** If $|C_\alpha(m)| = 1$, B places the block immediately ($0$ extra bytes).
- **Stage-2 Clarification:** If $|C_\alpha(m)| \ne 1$, B requests a targeted follow-up crop conditioned on $C_\alpha(m)$.

**Research Questions:**
- **RQ1 (What to send):** Can deep ViT cross-view conditioning select compact `64×64` or Top-2 `64×64` crops that preserve task accuracy at $<50\%$ of `160×160` byte cost?
- **RQ2 (When to communicate):** Can split conformal prediction calibrate receiver uncertainty to trigger Stage-2 clarification only when needed while maintaining $\ge 1-\alpha$ coverage?
- **RQ3 (How to stay trustworthy):** Can a hybrid semantic-VLM + cross-view consistency gate detect localization shifts, compression, $L_\infty$ noise, and same-scene spoofing?

**Explicit Assumptions:** In our preliminary two-stage pilot, Stage-2 clarification uses an oracle target `64×64` crop as a KnowNo-style *Human/Teammate Clarification Upper Bound*; in the full project, we will replace this with an **Autonomous $C_\alpha$-Conditioned Re-Zoom** module.

---

# (6) Planned Methods & Preliminary Feasibility Pilot

1. **Parameter-Shared Deep-ViT Cross-View Sender:** We encode the partner's RGB request through the full frozen `Qwen2.5-VL` ViT (`collect_vision_features` with zero AdaLN condition), pool semantic tokens via `DeepRequestConditioner` to modulate AdaLN layers, and score sender patches via normalized cross-view attention (`DeepCrossViewHead`) trained with within-scene contrastive pairs to emit foveated `64×64` or Top-2 `64×64` crops.
2. **Two-Stage Visual-KnowNo Conformal Gate:** Using nonconformity score $S(m, y) = 1 - p(y \mid m)$, we calibrate $\hat{q}_\alpha$ on scene-separated data (leave-one-scene-out for the open-class texture matcher; zero-shot option logits for `Qwen2.5-VL-7B`) and trigger clarification whenever $|C_\alpha(m)| \ne 1$.
3. **Hybrid Semantic-VLM + Cross-View Consistency Defense:** We combine high-precision texture matching with VLM semantic conformal gating (`0.5 * p_A + 0.5 * p_B`), augmented with cross-view request-reply consistency verification and adversarial calibration against adaptive attacks.

### Preliminary Feasibility Pilot ($n=17$ Unseen-Scene Test Decisions)
- **Foveated Bandwidth Savings (2-run average, Deep-ViT 3B):** Cross-view conditioning achieves **15.0/17** (`88.2%`) target localization, **5.5/17** (`32.4%`) tight `64×64` receiver accuracy at **1.54 KB**, and **9.0/17** (`52.9%`) Top-2 `64×64` accuracy at **3.07 KB**—a **54–77% byte reduction** vs. `160×160` (`6.69 KB`). In two-stage mode starting from model-selected `64×64` crops, Visual-KnowNo raises accuracy from `5/17` (`29.4%`) to `9/17` (`52.9%`) at **2.69 KB** mean total (`60%` byte savings).
- **Conformal Calibration & Threat-Model Stress Tests ($\alpha = 0.20$):**

| Condition ($n=17$ Frozen Test) | Texture (Rec A) Acc / Unsafe / Cov | VLM (Qwen-7B, Rec B) Acc / Unsafe / Cov | Hybrid (`0.5A+0.5B`) Acc / Unsafe / Cov |
|---|---|---|---|
| **Clean Oracle `160×160`** | **70.6%** / **0.0%** / 88.2% | 47.1% / **0.0%** / **94.1%** | **70.6%** / **0.0%** / **94.1%** |
| **T1: Localization Shift (+80 px)** | 11.8% / 23.5% / 35.3% | 5.9% / **0.0%** / 70.6% | 5.9% / **5.9%** / 41.2% |
| **T2: Spoofed Same-Scene RGB** | 0.0% / 47.1% / 5.9% | 5.9% / **5.9%** / 41.2% | 0.0% / **17.6%** / 17.6% |
| **T3: Severe JPEG ($q=10$)** | 58.8% / **0.0%** / 88.2% | 41.2% / 5.9% / 88.2% | 52.9% / **0.0%** / **94.1%** |
| **T4: $L_\infty$ Noise ($\epsilon=32/255$)** | 41.2% / **0.0%** / 94.1% | 47.1% / **0.0%** / 94.1% | 47.1% / **0.0%** / **94.1%** |

- **Key AUROC Diagnostic:** Single-crop entropy AUROC cleanly separates pixel noise (`0.80` Rec A) and shift-80 (`0.69` Hybrid) from clean crops, but drops to **`<0.50`** (`0.37–0.47`) on same-scene spoofed crops—proving that a valid wrong-location block looks in-distribution to any single-crop classifier. This directly motivates our planned **cross-view request-reply consistency verifier** and VLM calibration to lower the clean trigger rate (`94.1%`).

**Datasets, Compute & Safety:** We will scale TeamCraft from 9 swamp scenes to 30–50+ multi-biome scenes plus a private-state COMBO control, using `Qwen2.5-VL-3B/7B` on our single-H100 Slurm cluster. The data contains zero human PII; safety focuses on preventing wrong physical placements under spoofed channels.

---

# (7) Evaluation Plan, Baselines & Project Schedule

- **Metrics:** Placement/task accuracy, empirical conformal coverage vs. $1-\alpha$, selective accuracy & clarification trigger rate, bytes per decision, OOD/spoof AUROC, and unsafe wrong-action rate under adaptive PGD, shift, and spoof threats.
- **Baselines & Ablations:** Silence, fixed-center crop, prior raw-patch AdaLoop, uncalibrated greedy receivers, Rec A / Rec B / Hybrid conformal gates, and autonomous $C_\alpha$-conditioned re-zoom vs. oracle Stage-2 upper bound.
- **4-Week Execution Schedule:**
  - **Week 1:** Multi-biome TeamCraft scaling to 30–50+ scenes & multi-seed Deep-ViT training (eliminating small-sample variance).
  - **Week 2:** Cross-view request–reply consistency verifier & calibrated Hybrid Visual-KnowNo gate (reducing clean trigger rate).
  - **Week 3:** White-box PGD / adaptive attack stress testing & fast adversarial conformal calibration (Lecture 12).
  - **Week 4:** Closed-loop multi-step physical Minecraft + private-state COMBO rollouts & final report with honest failure analysis.
- **References:** (1) Ren et al., *KnowNo*, CoRL 2023; (2) Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018; (3) Long et al., *TeamCraft*, 2024; (4) Zhang et al., *COMBO*, 2024; (5) *AdaLoop*, 2026; (6) Bai et al., *Qwen2.5-VL*, 2025.
