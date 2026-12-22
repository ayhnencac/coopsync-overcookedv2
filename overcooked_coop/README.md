# CoopSync: Fast-Slow Multimodal Belief-Conditioned Coordination in OvercookedV2

`overcooked_coop/` implements **CoopSync**, a fast-slow multimodal coordination architecture evaluated on partially observable, asymmetric, multi-recipe **OvercookedV2** layouts (`grounded_coord_simple`, `demo_cook_simple`, `test_time_simple`).

## Architecture Overview

1. **Fast Policy (`overcooked_coop/models.py`, `train_marl.py`)**:
   - JAX/Flax `ActorCriticRNN` (`CNN -> GRU -> Actor/Critic`) trained via PPO with **Fictitious Co-Play (FCP)** partner population diversity and **belief-conditioned uncertainty hedging** (`belief_arch="proj_dual"`, `belief_dim=3` `[b0, b1, unc_flag]`).
   - Runs at **~98 Hz** (`10.2 ms/step` end-to-end with multimodal encoders; `1.4 ms/step` policy-only).

2. **Slow Multimodal Intent & Conformal Belief Module (`overcooked_coop/multimodal_comm.py`, `train_visual_intent.py`)**:
   - **Visual Intent Encoder (`VisualIntentCNNGRU`)**: Compact CNN+GRU over 64x64 local RGB ego FOVs, temperature-calibrated on a heldout calibration seed.
   - **Language Intent Encoder (`LanguageIntentEncoder`)**: Deterministic `zlib.crc32` hashed n-gram MLP, temperature-calibrated.
   - **Split Conformal Gate (KnowNo-style)**: Triggers partner clarification queries only when the conformal prediction set is non-singleton (`|C_alpha| != 1`) or modality conflict `D_JS(b_V || b_L) > tau`, subject to a cooldown (`query_cooldown=20`).
   - **Online Multiplicative-Weights (MW) Trust Adaptation**: Dynamically reweights vision vs. language trust `(w_V, w_L)` online using observed recipe outcomes.

3. **VLM Prompting Baselines & Sycophancy Probe (`overcooked_coop/vlm_prompt_baselines.py`, `eval_vlm.py`, `eval_sycophancy_balanced.py`)**:
   - Evaluates `Qwen2.5-VL-7B-Instruct` under `VLM-ZeroShot`, `VLM-CoT-Prompt`, `VLM-Hierarchical-Prompt`, and a class-balanced 100-frame Conflict Sycophancy Probe (`Joint-VLM` vs. `Decoupled-VLM` vs. `VisualIntentCNNGRU`).

## Environments (Remote Cluster `llm-head`)

- **JAX/OvercookedV2 env**: `/home/hjh/interactive-ai-comm/envs/ocv2` (Python 3.10.12, `jax==0.4.38`, `flax==0.10.1`, `jaxmarl==0.0.7`).
- **PyTorch/VLM env**: `/home/hjh/interactive-ai-comm/venv` (Python 3.12, `torch 2.8.0+cu128`, `transformers 4.57.1`).

## Reproduction Commands

```bash
# 1. Train SP Partner Pool (5 seeds) & FCP/CoopSync/Ablation Policies
sbatch overcooked_coop/run_marl.sbatch

# 2. Collect RGB Rollouts & Train/Calibrate Multimodal Intent Encoders
sbatch overcooked_coop/run_visual_intent.sbatch

# 3. Run Full 5-Regime + Ablation + Pareto Evaluation
sbatch overcooked_coop/run_eval.sbatch

# 4. Run Qwen2.5-VL-7B Baselines & Balanced Sycophancy Probe
sbatch overcooked_coop/run_vlm_eval.sbatch

# 5. Generate Publication Figures
python3 -m overcooked_coop.plot_figures --results-dir overcooked_coop/results --out-dir reports/figures_ocv2

# 6. Run Unit Tests
python3 -m unittest -v overcooked_coop/tests/test_coopsync.py
```

## Directory Structure

- `env_config.py`: Layout configurations and recipe/pot helpers.
- `models.py`: Flax `ActorCriticRNN` with `proj_dual` belief conditioning.
- `train_marl.py`: PPO/FCP/CoopSync training loop.
- `multimodal_comm.py`: `PartnerCommChannel`, `VisualIntentCNNGRU`, `LanguageIntentEncoder`, `CoopSyncBeliefModule`.
- `collect_rollouts.py` & `train_visual_intent.py`: Rollout collection and conformal calibration.
- `eval_suite.py`: Main 5-regime + ablation + Pareto sweep evaluation.
- `ocv2_env_server.py`, `vlm_prompt_baselines.py`, `eval_vlm.py`, `eval_sycophancy_balanced.py`: VLM baselines and sycophancy probe.
- `plot_figures.py`: Generates `fig1`–`fig4` in `reports/figures_ocv2/`.
- `results/`: Saved JSON evaluation outputs (`*_eval.json`, `*_vlm_eval.json`).
- `tests/test_coopsync.py`: Unit tests for communication, conformal gating, MW trust, determinism, and BFS.
