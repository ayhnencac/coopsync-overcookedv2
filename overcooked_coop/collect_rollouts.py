"""Collect local 5x5 RGB patch rollouts from Training-Pool SP seeds (0,1,2 ONLY) for VisualIntentCNNGRU."""
import argparse
import os
import time

import jax
import jax.numpy as jnp
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
import numpy as np

from overcooked_coop.env_config import get_active_recipe_idx, get_recipe_encodings, make_env
from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint


def _extract_local_patch_np(full_rgb: np.ndarray, ax: int, ay: int, avs: int = 2, tile_px: int = 32, out_size: int = 64) -> np.ndarray:
    """Crop strictly to agent's (2*avs+1)x(2*avs+1) FOV and downsample 2x/resize to 64x64 uint8."""
    h_px, w_px, _ = full_rgb.shape
    cx = int(ax) * tile_px + tile_px // 2
    cy = int(ay) * tile_px + tile_px // 2
    side = (2 * avs + 1) * tile_px  # 160
    y0, y1 = cy - side // 2, cy + side // 2
    x0, x1 = cx - side // 2, cx + side // 2
    pt, pl = max(0, -y0), max(0, -x0)
    pb, pr = max(0, y1 - h_px), max(0, x1 - w_px)
    crop = full_rgb[max(0, y0):min(h_px, y1), max(0, x0):min(w_px, x1)]
    if pt or pb or pl or pr:
        crop = np.pad(crop, ((pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=0)
    # Fast area/stride downsample from 160x160 to 64x64 using PIL or simple indexing
    from PIL import Image
    return np.asarray(Image.fromarray(crop).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


def rollout_seed_episodes(layout_name: str, ckpt_dir: str, seed_idx: int, n_episodes: int, rng_seed: int):
    env = make_env(layout_name)
    recipe_encodings = get_recipe_encodings(env)
    viz = OvercookedV2Visualizer()

    net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
    dummy_h = ScannedRNN.initialize_carry(1, 128)
    dummy_obs = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
    dummy_d = jnp.zeros((1, 1), dtype=jnp.bool_)
    template = net.init(jax.random.PRNGKey(0), dummy_h, (dummy_obs, dummy_d))

    p_final, _ = load_checkpoint(os.path.join(ckpt_dir, layout_name, "sp_pool", f"seed_{seed_idx}", "final.pkl"), template)
    p_mid, _ = load_checkpoint(os.path.join(ckpt_dir, layout_name, "sp_pool", f"seed_{seed_idx}", "mid.pkl"), template)

    @jax.jit
    def _rollout(p0, p1, key):
        k_rst, k_loop = jax.random.split(key)
        obsv, state = jax.vmap(env.reset)(jax.random.split(k_rst, n_episodes))
        h0 = ScannedRNN.initialize_carry(n_episodes, 128)
        h1 = ScannedRNN.initialize_carry(n_episodes, 128)
        d0 = jnp.zeros((n_episodes,), dtype=jnp.bool_)

        def _step(carry, _):
            state, obsv, h0, h1, d0, k = carry
            k, k0, k1, ks = jax.random.split(k, 4)
            h0, pi0, _ = net.apply(p0, h0, (obsv["agent_0"][None, ...], d0[None, ...]))
            h1, pi1, _ = net.apply(p1, h1, (obsv["agent_1"][None, ...], d0[None, ...]))
            a0 = pi0.sample(seed=k0).squeeze(0)
            a1 = pi1.sample(seed=k1).squeeze(0)
            frames = jax.vmap(lambda s: viz._render_state(s, None))(state)
            true_rec = jax.vmap(lambda s: get_active_recipe_idx(s, recipe_encodings))(state)
            pos0 = state.agents.pos.to_array()[:, 0, :]  # (N, 2) (x, y)
            pos1 = state.agents.pos.to_array()[:, 1, :]
            obsv, state, reward, done, _ = jax.vmap(env.step)(
                jax.random.split(ks, n_episodes), state, {"agent_0": a0, "agent_1": a1}
            )
            return (state, obsv, h0, h1, done["__all__"], k), (frames, true_rec, pos0, pos1)

        _, (frames_seq, rec_seq, pos0_seq, pos1_seq) = jax.lax.scan(
            _step, (state, obsv, h0, h1, d0, k_loop), None, 400
        )
        # frames_seq: (T, N, H, W, 3) -> transpose to (N, T, H, W, 3)
        return (
            jnp.swapaxes(frames_seq, 0, 1),
            jnp.swapaxes(rec_seq, 0, 1),
            jnp.swapaxes(pos0_seq, 0, 1),
            jnp.swapaxes(pos1_seq, 0, 1),
        )

    all_patches, all_labels = [], []
    # Mix final+final and final+mid for visual diversity
    for tag, (pa, pb) in [("ff", (p_final, p_final)), ("fm", (p_final, p_mid))]:
        frames_np, rec_np, pos0_np, pos1_np = _rollout(pa, pb, jax.random.PRNGKey(rng_seed + (0 if tag == "ff" else 50)))
        frames_np = np.asarray(frames_np)
        rec_np = np.asarray(rec_np, dtype=np.int64)
        pos0_np = np.asarray(pos0_np)
        pos1_np = np.asarray(pos1_np)
        for ep in range(n_episodes):
            for agent_pos_seq in (pos0_np[ep], pos1_np[ep]):
                ep_patches = np.stack(
                    [_extract_local_patch_np(frames_np[ep, t], agent_pos_seq[t, 0], agent_pos_seq[t, 1]) for t in range(400)],
                    axis=0,
                )
                all_patches.append(ep_patches)
                all_labels.append(rec_np[ep])
    return np.stack(all_patches, axis=0), np.stack(all_labels, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/datasets")
    parser.add_argument("--n-episodes-per-pair", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.perf_counter()

    # Train split: ONLY seeds 0 and 1
    tr_x, tr_y = [], []
    for s in [0, 1]:
        x, y = rollout_seed_episodes(args.layout, args.ckpt_dir, s, args.n_episodes_per_pair, rng_seed=1000 + s * 100)
        tr_x.append(x)
        tr_y.append(y)
    train_patches = np.concatenate(tr_x, axis=0)
    train_labels = np.concatenate(tr_y, axis=0)

    # Independent conformal calibration split: ONLY seed 2 (never touches 3, 4!)
    cal_patches, cal_labels = rollout_seed_episodes(
        args.layout, args.ckpt_dir, 2, args.n_episodes_per_pair, rng_seed=2000
    )

    out_path = os.path.join(args.out_dir, f"{args.layout}_rollouts.npz")
    np.savez_compressed(
        out_path,
        train_patches=train_patches,
        train_labels=train_labels,
        cal_patches=cal_patches,
        cal_labels=cal_labels,
    )
    dt = time.perf_counter() - t0
    print(
        f"[{args.layout}] Saved {out_path} in {dt:.1f}s: "
        f"train={train_patches.shape}, cal={cal_patches.shape}",
        flush=True,
    )


if __name__ == "__main__":
    main()
