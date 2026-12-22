"""JAX PPO / FCP / CoopSync training and cross-play evaluation on OvercookedV2."""
import argparse
from dataclasses import dataclass
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import chex
import flax.linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
from jaxmarl.wrappers.baselines import LogWrapper
import numpy as np
import optax

from overcooked_coop.env_config import (
    get_active_recipe_idx,
    get_pot_has_ingredient,
    get_recipe_encodings,
    make_env,
)
from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint, save_checkpoint


@chex.dataclass
class Transition:
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    belief: jnp.ndarray


@chex.dataclass
class BeliefSimState:
    mode: jnp.ndarray           # (N,) 0=sharp, 1=ambiguous_until_pot, 2=noisy_lagged
    last_recipe: jnp.ndarray    # (N,) previous true recipe idx
    shown_recipe: jnp.ndarray   # (N,) recipe currently reflected by lagged belief
    steps_since_flip: jnp.ndarray  # (N,)
    flip_wrong: jnp.ndarray     # (N,) bool for 25% flipped belief in mode 2


def _sample_belief_mode(key: jax.Array, n: int, nohedge: bool) -> jnp.ndarray:
    if nohedge:
        return jnp.zeros((n,), dtype=jnp.int32)
    u = jax.random.uniform(key, (n,))
    return jnp.where(u < 0.40, 0, jnp.where(u < 0.70, 1, 2)).astype(jnp.int32)


def _compute_belief(
    bstate: BeliefSimState,
    true_recipe: jnp.ndarray,
    pot_has_ing: jnp.ndarray,
    done_all: jnp.ndarray,
    key: jax.Array,
    nohedge: bool,
) -> Tuple[BeliefSimState, jnp.ndarray]:
    """Update belief simulator state and emit (N, 3) belief [b0, b1, unc]."""
    k_mode, k_flip, k_noise = jax.random.split(key, 3)
    n = true_recipe.shape[0]

    new_mode = _sample_belief_mode(k_mode, n, nohedge)
    new_flip = jax.random.uniform(k_flip, (n,)) < 0.25

    mode = jnp.where(done_all, new_mode, bstate.mode)
    flip_wrong = jnp.where(done_all, new_flip, bstate.flip_wrong)
    last_rec = jnp.where(done_all, true_recipe, bstate.last_recipe)
    shown_rec = jnp.where(done_all, true_recipe, bstate.shown_recipe)
    steps_flip = jnp.where(done_all, jnp.zeros((n,), dtype=jnp.int32), bstate.steps_since_flip)

    flipped_now = (~done_all) & (true_recipe != last_rec)
    steps_flip = jnp.where(flipped_now, 0, steps_flip + 1)

    # Mode 0: sharp after 1-step lag; Mode 2: stale for 15 steps after flip
    lag_done = jnp.where(mode == 2, steps_flip >= 15, steps_flip >= 1)
    shown_rec = jnp.where(lag_done | nohedge, true_recipe, shown_rec)
    eff_rec = jnp.where((mode == 2) & flip_wrong & (~nohedge), 1 - shown_rec, shown_rec)

    # Sharp belief vector with small jitter
    noise = jax.random.uniform(k_noise, (n,), minval=-0.04, maxval=0.04)
    p_hi = jnp.clip(0.95 + noise, 0.85, 0.99)
    p_lo = 1.0 - p_hi
    b0_sharp = jnp.where(eff_rec == 0, p_hi, p_lo)
    b1_sharp = 1.0 - b0_sharp
    sharp_vec = jnp.stack([b0_sharp, b1_sharp, jnp.zeros((n,), dtype=jnp.float32)], axis=-1)

    # Mode 1: ambiguous [0.5, 0.5, 1.0] until first ingredient enters pot
    ambig_vec = jnp.broadcast_to(jnp.array([0.5, 0.5, 1.0], dtype=jnp.float32), (n, 3))
    use_ambig = (mode == 1) & (~pot_has_ing) & (~nohedge)

    belief = jnp.where(use_ambig[:, None], ambig_vec, sharp_vec)
    next_bstate = BeliefSimState(
        mode=mode,
        last_recipe=true_recipe,
        shown_recipe=shown_rec,
        steps_since_flip=steps_flip,
        flip_wrong=flip_wrong,
    )
    return next_bstate, belief


def _make_lr_schedule(lr: float, num_updates: int, update_epochs: int, num_minibatches: int):
    total_grad_steps = num_updates * update_epochs * num_minibatches
    warmup_steps = max(1, int(0.05 * total_grad_steps))
    return optax.warmup_cosine_decay_schedule(
        init_value=1e-7,
        peak_value=lr,
        warmup_steps=warmup_steps,
        decay_steps=max(warmup_steps + 1, total_grad_steps),
        end_value=lr * 0.05,
    )


def build_sp_train_fn(
    layout_name: str,
    total_timesteps: int,
    num_envs: int,
    num_steps: int,
    num_minibatches: int,
    update_epochs: int,
    lr: float,
    ent_coef: float,
    belief_dim: int,
    belief_arch: str = "proj_dual",
    nohedge: bool = False,
    op_ingredient_permutations: Optional[List[int]] = None,
    initial_state_buffer: Optional[Any] = None,
    total_num_updates: Optional[int] = None,
    update_offset: int = 0,
):
    """Build JIT-able Self-Play PPO trainer (belief_dim=0 or belief_dim=3)."""
    env_kwargs: Dict[str, Any] = {}
    if op_ingredient_permutations is not None:
        env_kwargs["op_ingredient_permutations"] = op_ingredient_permutations
    if initial_state_buffer is not None:
        env_kwargs["initial_state_buffer"] = initial_state_buffer
    env = make_env(layout_name, **env_kwargs)
    recipe_encodings = get_recipe_encodings(env)
    wrapped_env = LogWrapper(env, replace_info=False)

    num_actors = 2 * num_envs
    num_updates = total_timesteps // (num_steps * num_envs)
    sched_updates = total_num_updates if total_num_updates is not None else num_updates
    rew_shaping_horizon = max(1, (sched_updates * num_steps * num_envs) // 2)
    rew_shaping_anneal = optax.linear_schedule(1.0, 0.0, rew_shaping_horizon)

    network = ActorCriticRNN(
        action_dim=env.action_space(env.agents[0]).n,
        gru_hidden_dim=128,
        fc_dim_size=128,
        belief_dim=belief_dim,
        belief_arch=belief_arch,
    )

    def train(rng: jax.Array, init_params: Optional[Any] = None, init_opt_state: Optional[Any] = None):
        rng, init_rng, reset_rng = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros((1, num_actors, *env.observation_space().shape), dtype=jnp.float32)
        dummy_dones = jnp.zeros((1, num_actors), dtype=jnp.bool_)
        dummy_h = ScannedRNN.initialize_carry(num_actors, 128)
        if init_params is not None:
            params = init_params
        elif belief_dim > 0:
            dummy_b = jnp.zeros((1, num_actors, belief_dim), dtype=jnp.float32)
            params = network.init(init_rng, dummy_h, (dummy_obs, dummy_dones, dummy_b))
        else:
            params = network.init(init_rng, dummy_h, (dummy_obs, dummy_dones))

        tx = optax.chain(
            optax.clip_by_global_norm(0.25),
            optax.adam(
                learning_rate=_make_lr_schedule(lr, sched_updates, update_epochs, num_minibatches),
                eps=1e-5,
            ),
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)
        if init_opt_state is not None:
            train_state = train_state.replace(opt_state=init_opt_state)

        reset_keys = jax.random.split(reset_rng, num_envs)
        obsv, env_state = jax.vmap(wrapped_env.reset)(reset_keys)
        init_h = ScannedRNN.initialize_carry(num_actors, 128)
        init_done = jnp.zeros((num_actors,), dtype=jnp.bool_)

        true_rec0 = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
        init_bstate = BeliefSimState(
            mode=_sample_belief_mode(rng, num_envs, nohedge),
            last_recipe=true_rec0,
            shown_recipe=true_rec0,
            steps_since_flip=jnp.zeros((num_envs,), dtype=jnp.int32),
            flip_wrong=jnp.zeros((num_envs,), dtype=jnp.bool_),
        )

        mid_update = max(1, num_updates // 2)

        def _update_step(carry, update_idx):
            train_state, env_state, last_obs, last_done, hstate, bstate, rng, mid_params = carry

            def _env_step(step_carry, _):
                train_state, env_state, last_obs, last_done, hstate, bstate, rng = step_carry
                rng, act_rng, step_rng, bel_rng = jax.random.split(rng, 4)

                obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
                    (num_actors, *env.observation_space().shape)
                )
                true_rec = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
                pot_ing = jax.vmap(lambda s: get_pot_has_ingredient(s.env_state))(env_state)
                done_env = last_done[:num_envs]
                bstate, bel_env = _compute_belief(bstate, true_rec, pot_ing, done_env, bel_rng, nohedge)
                bel_actors = jnp.concatenate([bel_env, bel_env], axis=0)

                if belief_dim > 0:
                    ac_in = (obs_batch[None, ...], last_done[None, ...], bel_actors[None, ...])
                else:
                    ac_in = (obs_batch[None, ...], last_done[None, ...])
                hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
                action = pi.sample(seed=act_rng)
                log_prob = pi.log_prob(action)

                action_sq = action.squeeze(0)
                env_act = {
                    env.agents[0]: action_sq[:num_envs],
                    env.agents[1]: action_sq[num_envs:],
                }
                step_keys = jax.random.split(step_rng, num_envs)
                obsv, env_state, reward, done, info = jax.vmap(wrapped_env.step)(
                    step_keys, env_state, env_act
                )

                cur_steps = (update_offset + update_idx) * num_steps * num_envs
                anneal = rew_shaping_anneal(cur_steps)
                shaped = {a: reward[a] + anneal * info["shaped_reward"][a] for a in env.agents}
                rew_batch = jnp.concatenate([shaped[env.agents[0]], shaped[env.agents[1]]], axis=0)
                done_batch = jnp.tile(done["__all__"], 2)

                tr = Transition(
                    done=done_batch,
                    action=action_sq,
                    value=value.squeeze(0),
                    reward=rew_batch,
                    log_prob=log_prob.squeeze(0),
                    obs=obs_batch,
                    belief=bel_actors if belief_dim > 0 else jnp.zeros((num_actors, 1), dtype=jnp.float32),
                )
                return (train_state, env_state, obsv, done_batch, hstate, bstate, rng), (tr, info)

            init_h_chunk = hstate
            step_init = (train_state, env_state, last_obs, last_done, hstate, bstate, rng)
            step_final, (traj_batch, infos) = jax.lax.scan(_env_step, step_init, None, num_steps)
            train_state, env_state, last_obs, last_done, hstate, bstate, rng = step_final

            # Bootstrap value
            last_obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
                (num_actors, *env.observation_space().shape)
            )
            true_rec = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
            pot_ing = jax.vmap(lambda s: get_pot_has_ingredient(s.env_state))(env_state)
            rng, bel_rng = jax.random.split(rng)
            _, bel_env = _compute_belief(bstate, true_rec, pot_ing, last_done[:num_envs], bel_rng, nohedge)
            bel_actors = jnp.concatenate([bel_env, bel_env], axis=0)
            if belief_dim > 0:
                ac_last = (last_obs_batch[None, ...], last_done[None, ...], bel_actors[None, ...])
            else:
                ac_last = (last_obs_batch[None, ...], last_done[None, ...])
            _, _, last_val = network.apply(train_state.params, hstate, ac_last)
            last_val = last_val.squeeze(0)

            def _gae_step(carry, tr):
                gae, next_v = carry
                delta = tr.reward + 0.99 * next_v * (1.0 - tr.done) - tr.value
                gae = delta + 0.99 * 0.95 * (1.0 - tr.done) * gae
                return (gae, tr.value), gae

            _, advantages = jax.lax.scan(
                _gae_step,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=16,
            )
            targets = advantages + traj_batch.value

            def _ppo_epoch(epoch_carry, _):
                train_state, rng = epoch_carry
                rng, perm_rng = jax.random.split(rng)
                perm = jax.random.permutation(perm_rng, num_actors)
                batch = (init_h, traj_batch, advantages, targets)
                # Note: reset hstate to zero at chunk start is standard in JaxMARL IPPO
                shuffled_traj = jax.tree_util.tree_map(lambda x: jnp.take(x, perm, axis=1), traj_batch)
                shuffled_adv = jnp.take(advantages, perm, axis=1)
                shuffled_tgt = jnp.take(targets, perm, axis=1)
                shuffled_h0 = jnp.take(init_h_chunk, perm, axis=0)
                mb_size = num_actors // num_minibatches

                def _mb_step(ts, mb_idx):
                    start = mb_idx * mb_size
                    mb_traj = jax.tree_util.tree_map(
                        lambda x: jax.lax.dynamic_slice_in_dim(x, start, mb_size, axis=1),
                        shuffled_traj,
                    )
                    mb_adv = jax.lax.dynamic_slice_in_dim(shuffled_adv, start, mb_size, axis=1)
                    mb_tgt = jax.lax.dynamic_slice_in_dim(shuffled_tgt, start, mb_size, axis=1)
                    mb_h0 = jax.lax.dynamic_slice_in_dim(shuffled_h0, start, mb_size, axis=0)

                    def _loss(p):
                        if belief_dim > 0:
                            ac_mb = (mb_traj.obs, mb_traj.done, mb_traj.belief)
                        else:
                            ac_mb = (mb_traj.obs, mb_traj.done)
                        _, pi, val = network.apply(p, mb_h0, ac_mb)
                        log_prob = pi.log_prob(mb_traj.action)
                        ratio = jnp.exp(log_prob - mb_traj.log_prob)
                        adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        l1 = ratio * adv_norm
                        l2 = jnp.clip(ratio, 0.8, 1.2) * adv_norm
                        actor_loss = -jnp.minimum(l1, l2).mean()
                        v_clipped = mb_traj.value + jnp.clip(val - mb_traj.value, -0.2, 0.2)
                        v_loss = 0.5 * jnp.maximum((val - mb_tgt) ** 2, (v_clipped - mb_tgt) ** 2).mean()
                        ent = pi.entropy().mean()
                        total = actor_loss + 0.5 * v_loss - ent_coef * ent
                        return total, (actor_loss, v_loss, ent)

                    (loss_val, aux), grads = jax.value_and_grad(_loss, has_aux=True)(ts.params)
                    ts = ts.apply_gradients(grads=grads)
                    return ts, (loss_val, aux)

                train_state, (losses, _) = jax.lax.scan(_mb_step, train_state, jnp.arange(num_minibatches))
                return (train_state, rng), losses.mean()

            (train_state, rng), epoch_losses = jax.lax.scan(
                _ppo_epoch, (train_state, rng), None, update_epochs
            )

            mid_params = jax.lax.cond(
                update_idx == mid_update,
                lambda _: train_state.params,
                lambda _: mid_params,
                operand=None,
            )

            ep_ret = infos["returned_episode_returns"]
            ep_done = infos["returned_episode"]
            mean_ret = jnp.where(ep_done.sum() > 0, (ep_ret * ep_done).sum() / jnp.maximum(ep_done.sum(), 1.0), 0.0)
            metrics = {"mean_return": mean_ret, "total_loss": epoch_losses.mean()}

            def _log_cb(u, r, l):
                if int(u) % 100 == 0 or int(u) == num_updates - 1:
                    print(f"  [sp] update {int(u)+1}/{num_updates} mean_ret={float(r):.3f} loss={float(l):.4f}", flush=True)

            jax.debug.callback(_log_cb, update_idx, mean_ret, epoch_losses.mean())
            return (train_state, env_state, last_obs, last_done, hstate, bstate, rng, mid_params), metrics

        init_carry = (train_state, env_state, obsv, init_done, init_h, init_bstate, rng, train_state.params)
        final_carry, metrics = jax.lax.scan(_update_step, init_carry, jnp.arange(num_updates))
        final_ts, _, _, _, _, _, _, mid_params = final_carry
        return {
            "init_params": params,
            "final_params": final_ts.params,
            "final_opt_state": final_ts.opt_state,
            "mid_params": mid_params,
            "metrics": metrics,
        }

    return train


def build_fcp_train_fn(
    layout_name: str,
    pool_params_stacked: Any,
    pool_size: int,
    total_timesteps: int,
    num_envs: int,
    num_steps: int,
    num_minibatches: int,
    update_epochs: int,
    lr: float,
    ent_coef: float,
    belief_dim: int,
    belief_arch: str = "proj_dual",
    nohedge: bool = False,
):
    """Build JIT-able FCP / CoopSync / NoHedge-Belief trainer against stacked SP pool."""
    env = make_env(layout_name)
    recipe_encodings = get_recipe_encodings(env)
    wrapped_env = LogWrapper(env, replace_info=False)

    num_updates = total_timesteps // (num_steps * num_envs)
    rew_shaping_horizon = max(1, total_timesteps // 2)
    rew_shaping_anneal = optax.linear_schedule(1.0, 0.0, rew_shaping_horizon)

    ego_net = ActorCriticRNN(
        action_dim=env.action_space(env.agents[0]).n,
        gru_hidden_dim=128,
        fc_dim_size=128,
        belief_dim=belief_dim,
        belief_arch=belief_arch,
    )
    partner_net = ActorCriticRNN(
        action_dim=env.action_space(env.agents[0]).n,
        gru_hidden_dim=128,
        fc_dim_size=128,
        belief_dim=0,
    )

    def train(rng: jax.Array):
        rng, init_rng, reset_rng, slot_rng, p_rng, b_rng = jax.random.split(rng, 6)
        dummy_obs = jnp.zeros((1, num_envs, *env.observation_space().shape), dtype=jnp.float32)
        dummy_dones = jnp.zeros((1, num_envs), dtype=jnp.bool_)
        dummy_h = ScannedRNN.initialize_carry(num_envs, 128)
        if belief_dim > 0:
            dummy_b = jnp.zeros((1, num_envs, belief_dim), dtype=jnp.float32)
            params = ego_net.init(init_rng, dummy_h, (dummy_obs, dummy_dones, dummy_b))
        else:
            params = ego_net.init(init_rng, dummy_h, (dummy_obs, dummy_dones))

        tx = optax.chain(
            optax.clip_by_global_norm(0.25),
            optax.adam(
                learning_rate=_make_lr_schedule(lr, num_updates, update_epochs, num_minibatches),
                eps=1e-5,
            ),
        )
        train_state = TrainState.create(apply_fn=ego_net.apply, params=params, tx=tx)

        reset_keys = jax.random.split(reset_rng, num_envs)
        obsv, env_state = jax.vmap(wrapped_env.reset)(reset_keys)
        ego_h = ScannedRNN.initialize_carry(num_envs, 128)
        partner_h = ScannedRNN.initialize_carry(num_envs, 128)
        last_done = jnp.zeros((num_envs,), dtype=jnp.bool_)
        ego_slot = jax.random.randint(slot_rng, (num_envs,), 0, 2)
        partner_idx = jax.random.randint(p_rng, (num_envs,), 0, pool_size)

        true_rec0 = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
        bstate = BeliefSimState(
            mode=_sample_belief_mode(b_rng, num_envs, nohedge),
            last_recipe=true_rec0,
            shown_recipe=true_rec0,
            steps_since_flip=jnp.zeros((num_envs,), dtype=jnp.int32),
            flip_wrong=jnp.zeros((num_envs,), dtype=jnp.bool_),
        )

        def _update_step(carry, update_idx):
            train_state, env_state, last_obs, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng = carry

            def _env_step(step_carry, _):
                train_state, env_state, last_obs, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng = step_carry
                rng, act_ego_rng, act_part_rng, step_rng, bel_rng, slot_rng2, p_rng2 = jax.random.split(rng, 7)

                obs_0 = last_obs[env.agents[0]]
                obs_1 = last_obs[env.agents[1]]
                ego_obs = jnp.where(ego_slot[:, None, None, None] == 0, obs_0, obs_1)
                part_obs = jnp.where(ego_slot[:, None, None, None] == 0, obs_1, obs_0)

                true_rec = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
                pot_ing = jax.vmap(lambda s: get_pot_has_ingredient(s.env_state))(env_state)
                bstate, bel_env = _compute_belief(bstate, true_rec, pot_ing, last_done, bel_rng, nohedge)

                if belief_dim > 0:
                    ego_in = (ego_obs[None, ...], last_done[None, ...], bel_env[None, ...])
                else:
                    ego_in = (ego_obs[None, ...], last_done[None, ...])
                ego_h, ego_pi, ego_val = ego_net.apply(train_state.params, ego_h, ego_in)
                ego_act = ego_pi.sample(seed=act_ego_rng).squeeze(0)
                ego_lp = ego_pi.log_prob(ego_act[None, ...]).squeeze(0)

                # Evaluate all P=6 pool partners and gather per-env selected partner
                def _apply_partner(p):
                    nh, pi, _ = partner_net.apply(p, partner_h, (part_obs[None, ...], last_done[None, ...]))
                    return nh, pi.logits.squeeze(0)

                all_nh, all_logits = jax.vmap(_apply_partner)(pool_params_stacked)
                env_arange = jnp.arange(num_envs)
                partner_h = all_nh[partner_idx, env_arange]
                part_logits = all_logits[partner_idx, env_arange]
                part_act = jax.random.categorical(act_part_rng, part_logits)

                act_0 = jnp.where(ego_slot == 0, ego_act, part_act)
                act_1 = jnp.where(ego_slot == 0, part_act, ego_act)
                env_act = {env.agents[0]: act_0, env.agents[1]: act_1}

                step_keys = jax.random.split(step_rng, num_envs)
                obsv, env_state, reward, done, info = jax.vmap(wrapped_env.step)(
                    step_keys, env_state, env_act
                )

                cur_steps = (update_offset + update_idx) * num_steps * num_envs
                anneal = rew_shaping_anneal(cur_steps)
                r0 = reward[env.agents[0]] + anneal * info["shaped_reward"][env.agents[0]]
                r1 = reward[env.agents[1]] + anneal * info["shaped_reward"][env.agents[1]]
                ego_rew = jnp.where(ego_slot == 0, r0, r1)
                done_all = done["__all__"]

                new_slot = jnp.where(done_all, jax.random.randint(slot_rng2, (num_envs,), 0, 2), ego_slot)
                new_pidx = jnp.where(done_all, jax.random.randint(p_rng2, (num_envs,), 0, pool_size), partner_idx)

                tr = Transition(
                    done=done_all,
                    action=ego_act,
                    value=ego_val.squeeze(0),
                    reward=ego_rew,
                    log_prob=ego_lp,
                    obs=ego_obs,
                    belief=bel_env if belief_dim > 0 else jnp.zeros((num_envs, 1), dtype=jnp.float32),
                )
                return (train_state, env_state, obsv, done_all, ego_h, partner_h, new_slot, new_pidx, bstate, rng), (tr, info)

            init_ego_h_chunk = ego_h
            step_init = (train_state, env_state, last_obs, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng)
            step_final, (traj_batch, infos) = jax.lax.scan(_env_step, step_init, None, num_steps)
            train_state, env_state, last_obs, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng = step_final

            # Bootstrap ego value
            obs_0 = last_obs[env.agents[0]]
            obs_1 = last_obs[env.agents[1]]
            ego_obs = jnp.where(ego_slot[:, None, None, None] == 0, obs_0, obs_1)
            true_rec = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
            pot_ing = jax.vmap(lambda s: get_pot_has_ingredient(s.env_state))(env_state)
            rng, bel_rng = jax.random.split(rng)
            _, bel_env = _compute_belief(bstate, true_rec, pot_ing, last_done, bel_rng, nohedge)
            if belief_dim > 0:
                ego_in_last = (ego_obs[None, ...], last_done[None, ...], bel_env[None, ...])
            else:
                ego_in_last = (ego_obs[None, ...], last_done[None, ...])
            _, _, last_val = ego_net.apply(train_state.params, ego_h, ego_in_last)
            last_val = last_val.squeeze(0)

            def _gae_step(carry, tr):
                gae, next_v = carry
                delta = tr.reward + 0.99 * next_v * (1.0 - tr.done) - tr.value
                gae = delta + 0.99 * 0.95 * (1.0 - tr.done) * gae
                return (gae, tr.value), gae

            _, advantages = jax.lax.scan(
                _gae_step,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=16,
            )
            targets = advantages + traj_batch.value

            def _ppo_epoch(epoch_carry, _):
                train_state, rng = epoch_carry
                rng, perm_rng = jax.random.split(rng)
                perm = jax.random.permutation(perm_rng, num_envs)
                shuffled_traj = jax.tree_util.tree_map(lambda x: jnp.take(x, perm, axis=1), traj_batch)
                shuffled_adv = jnp.take(advantages, perm, axis=1)
                shuffled_tgt = jnp.take(targets, perm, axis=1)
                shuffled_h0 = jnp.take(init_ego_h_chunk, perm, axis=0)
                mb_size = num_envs // num_minibatches

                def _mb_step(ts, mb_idx):
                    start = mb_idx * mb_size
                    mb_traj = jax.tree_util.tree_map(
                        lambda x: jax.lax.dynamic_slice_in_dim(x, start, mb_size, axis=1),
                        shuffled_traj,
                    )
                    mb_adv = jax.lax.dynamic_slice_in_dim(shuffled_adv, start, mb_size, axis=1)
                    mb_tgt = jax.lax.dynamic_slice_in_dim(shuffled_tgt, start, mb_size, axis=1)
                    mb_h0 = jax.lax.dynamic_slice_in_dim(shuffled_h0, start, mb_size, axis=0)

                    def _loss(p):
                        if belief_dim > 0:
                            ac_mb = (mb_traj.obs, mb_traj.done, mb_traj.belief)
                        else:
                            ac_mb = (mb_traj.obs, mb_traj.done)
                        _, pi, val = ego_net.apply(p, mb_h0, ac_mb)
                        log_prob = pi.log_prob(mb_traj.action)
                        ratio = jnp.exp(log_prob - mb_traj.log_prob)
                        adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        l1 = ratio * adv_norm
                        l2 = jnp.clip(ratio, 0.8, 1.2) * adv_norm
                        actor_loss = -jnp.minimum(l1, l2).mean()
                        v_clipped = mb_traj.value + jnp.clip(val - mb_traj.value, -0.2, 0.2)
                        v_loss = 0.5 * jnp.maximum((val - mb_tgt) ** 2, (v_clipped - mb_tgt) ** 2).mean()
                        ent = pi.entropy().mean()
                        total = actor_loss + 0.5 * v_loss - ent_coef * ent
                        return total, (actor_loss, v_loss, ent)

                    (loss_val, _), grads = jax.value_and_grad(_loss, has_aux=True)(ts.params)
                    ts = ts.apply_gradients(grads=grads)
                    return ts, loss_val

                train_state, losses = jax.lax.scan(_mb_step, train_state, jnp.arange(num_minibatches))
                return (train_state, rng), losses.mean()

            (train_state, rng), epoch_losses = jax.lax.scan(
                _ppo_epoch, (train_state, rng), None, update_epochs
            )

            ep_ret = infos["returned_episode_returns"]
            ep_done = infos["returned_episode"]
            mean_ret = jnp.where(ep_done.sum() > 0, (ep_ret * ep_done).sum() / jnp.maximum(ep_done.sum(), 1.0), 0.0)
            metrics = {"mean_return": mean_ret, "total_loss": epoch_losses.mean()}

            def _log_cb(u, r, l):
                if int(u) % 100 == 0 or int(u) == num_updates - 1:
                    print(f"  [fcp] update {int(u)+1}/{num_updates} mean_ret={float(r):.3f} loss={float(l):.4f}", flush=True)

            jax.debug.callback(_log_cb, update_idx, mean_ret, epoch_losses.mean())
            return (train_state, env_state, last_obs, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng), metrics

        init_carry = (train_state, env_state, obsv, last_done, ego_h, partner_h, ego_slot, partner_idx, bstate, rng)
        final_carry, metrics = jax.lax.scan(_update_step, init_carry, jnp.arange(num_updates))
        return {"final_params": final_carry[0].params, "metrics": metrics}

    return train


_EVAL_CACHE: Dict[Tuple[str, int, int, int], Any] = {}


def eval_pair(layout_name: str, p0: Any, p1: Any, bdim0: int = 0, bdim1: int = 0, n_episodes: int = 32, seed: int = 0, barch0: str = "raw", barch1: str = "raw") -> float:
    """Fast vectorized evaluation of (p0, p1) over `n_episodes`."""
    cache_key = (layout_name, bdim0, bdim1, n_episodes, barch0, barch1)
    if cache_key not in _EVAL_CACHE:
        env = make_env(layout_name)
        recipe_encodings = get_recipe_encodings(env)
        wrapped_env = LogWrapper(env, replace_info=False)
        net0 = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=bdim0, belief_arch=barch0)
        net1 = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=bdim1, belief_arch=barch1)

        @jax.jit
        def _run(p0, p1, key):
            k_rst, k_loop = jax.random.split(key)
            obsv, env_state = jax.vmap(wrapped_env.reset)(jax.random.split(k_rst, n_episodes))
            h0 = ScannedRNN.initialize_carry(n_episodes, 128)
            h1 = ScannedRNN.initialize_carry(n_episodes, 128)
            done0 = jnp.zeros((n_episodes,), dtype=jnp.bool_)

            def _step(carry, _):
                env_state, obsv, h0, h1, done0, k = carry
                k, k0, k1, ks = jax.random.split(k, 4)
                true_rec = jax.vmap(lambda s: get_active_recipe_idx(s.env_state, recipe_encodings))(env_state)
                sharp_b = jnp.stack([1.0 - true_rec, true_rec.astype(jnp.float32), jnp.zeros_like(true_rec, dtype=jnp.float32)], axis=-1)

                in0 = (obsv["agent_0"][None, ...], done0[None, ...], sharp_b[None, ...]) if bdim0 > 0 else (obsv["agent_0"][None, ...], done0[None, ...])
                in1 = (obsv["agent_1"][None, ...], done0[None, ...], sharp_b[None, ...]) if bdim1 > 0 else (obsv["agent_1"][None, ...], done0[None, ...])
                h0, pi0, _ = net0.apply(p0, h0, in0)
                h1, pi1, _ = net1.apply(p1, h1, in1)
                a0 = pi0.sample(seed=k0).squeeze(0)
                a1 = pi1.sample(seed=k1).squeeze(0)
                obsv, env_state, reward, done, info = jax.vmap(wrapped_env.step)(
                    jax.random.split(ks, n_episodes), env_state, {"agent_0": a0, "agent_1": a1}
                )
                return (env_state, obsv, h0, h1, done["__all__"], k), (reward["agent_0"], done["__all__"])

            _, (rews, _) = jax.lax.scan(_step, (env_state, obsv, h0, h1, done0, k_loop), None, 400)
            return jnp.mean(jnp.sum(rews, axis=0))

        _EVAL_CACHE[cache_key] = _run

    return float(_EVAL_CACHE[cache_key](p0, p1, jax.random.PRNGKey(seed)))


def collect_state_buffer(
    layout_name: str,
    params: Any,
    n_rollouts: int = 16,
    state_step_size: int = 10,
    seed: int = 0,
):
    """Collect diverse intermediate OvercookedV2 states for State Augmentation (RNN-SA)."""
    env = make_env(layout_name)
    net = ActorCriticRNN(action_dim=env.action_space(env.agents[0]).n, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)

    @jax.jit
    def _rollout(p, key):
        k_rst, k_loop = jax.random.split(key)
        obsv, env_state = jax.vmap(env.reset)(jax.random.split(k_rst, n_rollouts))
        h0 = ScannedRNN.initialize_carry(n_rollouts, 128)
        h1 = ScannedRNN.initialize_carry(n_rollouts, 128)
        done0 = jnp.zeros((n_rollouts,), dtype=jnp.bool_)

        def _step(carry, _):
            env_state, obsv, h0, h1, done0, k = carry
            k, k0, k1, ks = jax.random.split(k, 4)
            h0, pi0, _ = net.apply(p, h0, (obsv["agent_0"][None, ...], done0[None, ...]))
            h1, pi1, _ = net.apply(p, h1, (obsv["agent_1"][None, ...], done0[None, ...]))
            a0 = pi0.sample(seed=k0).squeeze(0)
            a1 = pi1.sample(seed=k1).squeeze(0)
            next_obsv, next_state, _, done, _ = jax.vmap(env.step)(
                jax.random.split(ks, n_rollouts), env_state, {"agent_0": a0, "agent_1": a1}
            )
            return (next_state, next_obsv, h0, h1, done["__all__"], k), env_state

        _, state_seq = jax.lax.scan(_step, (env_state, obsv, h0, h1, done0, k_loop), None, env.max_steps)
        take_idxs = jnp.arange(0, env.max_steps, state_step_size)
        sampled = jax.tree_util.tree_map(lambda x: x[take_idxs], state_seq)
        return jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[2:])), sampled)

    return _rollout(params, jax.random.PRNGKey(seed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True, choices=["grounded_coord_simple", "demo_cook_simple", "test_time_simple"])
    parser.add_argument("--mode", required=True, choices=["sp_pool", "fcp", "coopsync", "sp_belief", "nohedge_belief", "rnn_op", "rnn_sa"])
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--pool-dir", default=None)
    parser.add_argument("--belief-arch", default="proj_dual", choices=["raw", "proj_dual"])
    parser.add_argument("--total-timesteps", type=int, default=30_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--num-minibatches", type=int, default=16)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=10)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--rng-offset", type=int, default=0)
    args = parser.parse_args()

    is_fcp_mode = args.mode in ("fcp", "coopsync", "nohedge_belief")
    lr = args.lr if args.lr is not None else (5e-4 if is_fcp_mode else 3e-4)
    ent_coef = args.ent_coef if args.ent_coef is not None else (0.02 if is_fcp_mode else 0.01)
    seeds = args.seeds if args.seeds is not None else ([0, 1, 2, 3, 4] if args.mode == "sp_pool" else [0, 1, 2])
    belief_dim = 3 if args.mode in ("coopsync", "sp_belief", "nohedge_belief") else 0
    nohedge = args.mode == "nohedge_belief"
    op_perms = [0, 1] if args.mode == "rnn_op" else None

    layout_dir = os.path.join(args.out_dir, args.layout)
    pool_layout_dir = os.path.join(args.pool_dir, args.layout) if args.pool_dir else layout_dir
    os.makedirs(layout_dir, exist_ok=True)
    summary_path = os.path.join(layout_dir, args.mode, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary: Dict[str, Any] = json.load(f)
    else:
        summary: Dict[str, Any] = {"layout": args.layout, "mode": args.mode, "seeds": {}}

    if args.mode == "rnn_sa":
        n_iters = max(1, args.num_iterations)
        steps_per_iter = args.total_timesteps // n_iters
        updates_per_iter = steps_per_iter // (args.num_steps * args.num_envs)
        total_num_updates = updates_per_iter * n_iters
        for s in seeds:
            t0 = time.perf_counter()
            state_buffer = None
            cur_params = None
            cur_opt_state = None
            init_params = None
            mid_params = None
            ret_curves = []
            loss_curves = []
            for it in range(n_iters):
                train_fn = jax.jit(
                    build_sp_train_fn(
                        layout_name=args.layout,
                        total_timesteps=steps_per_iter,
                        num_envs=args.num_envs,
                        num_steps=args.num_steps,
                        num_minibatches=args.num_minibatches,
                        update_epochs=args.update_epochs,
                        lr=lr,
                        ent_coef=ent_coef,
                        belief_dim=0,
                        belief_arch=args.belief_arch,
                        nohedge=False,
                        initial_state_buffer=state_buffer,
                        total_num_updates=total_num_updates,
                        update_offset=it * updates_per_iter,
                    )
                )
                out = train_fn(jax.random.PRNGKey(args.rng_offset + s * 100 + it), cur_params, cur_opt_state)
                jax.block_until_ready(out["final_params"])
                if it == 0:
                    init_params = out["init_params"]
                if it == max(0, n_iters // 2 - 1):
                    mid_params = out["final_params"]
                cur_params = out["final_params"]
                cur_opt_state = out["final_opt_state"]
                ret_curves.append(np.asarray(out["metrics"]["mean_return"]))
                loss_curves.append(np.asarray(out["metrics"]["total_loss"]))
                if it < n_iters - 1:
                    state_buffer = collect_state_buffer(args.layout, cur_params, n_rollouts=16, state_step_size=10, seed=1000 + s * 100 + it)
                    print(f"[{args.layout}/rnn_sa] seed={s} iter={it+1}/{n_iters} mean_ret={float(np.mean(ret_curves[-1][-5:])):.3f}", flush=True)

            dt = time.perf_counter() - t0
            sp_eval = eval_pair(args.layout, cur_params, cur_params, 0, 0, n_episodes=32, seed=100 + s)
            seed_dir = os.path.join(layout_dir, args.mode, f"seed_{s}")
            save_checkpoint(os.path.join(seed_dir, "init.pkl"), init_params, {"seed": s, "stage": "init", "mode": "rnn_sa"})
            save_checkpoint(os.path.join(seed_dir, "mid.pkl"), mid_params if mid_params is not None else cur_params, {"seed": s, "stage": "mid", "mode": "rnn_sa"})
            save_checkpoint(os.path.join(seed_dir, "final.pkl"), cur_params, {"seed": s, "stage": "final", "sp_eval": sp_eval, "mode": "rnn_sa"})
            info = {
                "elapsed_s": round(dt, 2),
                "train_final_return": round(float(np.mean(ret_curves[-1][-5:])), 3),
                "sp_eval_32ep": round(sp_eval, 3),
                "final_loss": round(float(np.mean(loss_curves[-1][-5:])), 4),
            }
            summary["seeds"][str(s)] = info
            print(f"[{args.layout}/{args.mode}] seed={s} {info}", flush=True)
    elif not is_fcp_mode:
        train_fn = jax.jit(
            build_sp_train_fn(
                layout_name=args.layout,
                total_timesteps=args.total_timesteps,
                num_envs=args.num_envs,
                num_steps=args.num_steps,
                num_minibatches=args.num_minibatches,
                update_epochs=args.update_epochs,
                lr=lr,
                ent_coef=ent_coef,
                belief_dim=belief_dim,
                belief_arch=args.belief_arch,
                nohedge=nohedge,
                op_ingredient_permutations=op_perms,
            )
        )
        for s in seeds:
            t0 = time.perf_counter()
            out = train_fn(jax.random.PRNGKey(args.rng_offset + s))
            jax.block_until_ready(out["final_params"])
            dt = time.perf_counter() - t0
            ret_curve = np.asarray(out["metrics"]["mean_return"])
            loss_curve = np.asarray(out["metrics"]["total_loss"])
            sp_eval = eval_pair(args.layout, out["final_params"], out["final_params"], belief_dim, belief_dim, n_episodes=32, seed=100 + s, barch0=args.belief_arch, barch1=args.belief_arch)

            seed_dir = os.path.join(layout_dir, args.mode, f"seed_{s}")
            save_checkpoint(os.path.join(seed_dir, "init.pkl"), out["init_params"], {"seed": s, "stage": "init", "belief_arch": args.belief_arch})
            save_checkpoint(os.path.join(seed_dir, "mid.pkl"), out["mid_params"], {"seed": s, "stage": "mid", "belief_arch": args.belief_arch})
            save_checkpoint(os.path.join(seed_dir, "final.pkl"), out["final_params"], {"seed": s, "stage": "final", "sp_eval": sp_eval, "belief_arch": args.belief_arch})

            info = {
                "elapsed_s": round(dt, 2),
                "train_final_return": round(float(np.mean(ret_curve[-5:])), 3),
                "sp_eval_32ep": round(sp_eval, 3),
                "final_loss": round(float(np.mean(loss_curve[-5:])), 4),
            }
            summary["seeds"][str(s)] = info
            print(f"[{args.layout}/{args.mode}] seed={s} {info}", flush=True)

        # Recompute full 5x5 cross-play matrix from all available seed_0..4 checkpoints
        env_tmp = make_env(args.layout)
        net_tmp = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=belief_dim)
        dh_tmp = ScannedRNN.initialize_carry(1, 128)
        do_tmp = jnp.zeros((1, 1, *env_tmp.observation_space().shape), dtype=jnp.float32)
        dd_tmp = jnp.zeros((1, 1), dtype=jnp.bool_)
        if belief_dim > 0:
            tmpl_tmp = net_tmp.init(jax.random.PRNGKey(0), dh_tmp, (do_tmp, dd_tmp, jnp.zeros((1, 1, belief_dim), dtype=jnp.float32)))
        else:
            tmpl_tmp = net_tmp.init(jax.random.PRNGKey(0), dh_tmp, (do_tmp, dd_tmp))
        all_final = []
        for idx_s in range(5):
            p_path = os.path.join(layout_dir, args.mode, f"seed_{idx_s}", "final.pkl")
            if os.path.exists(p_path):
                all_final.append(load_checkpoint(p_path, tmpl_tmp)[0])
        if len(all_final) > 1:
            n = len(all_final)
            xp = np.zeros((n, n), dtype=np.float32)
            for i in range(n):
                for j in range(n):
                    xp[i, j] = eval_pair(args.layout, all_final[i], all_final[j], belief_dim, belief_dim, n_episodes=16, seed=200 + i * n + j)
            summary["cross_play_matrix"] = np.round(xp, 2).tolist()
            print(f"[{args.layout}/{args.mode}] cross_play_matrix:\n{np.round(xp, 2)}", flush=True)
    else:
        # Load Train FCP Pool: sp_pool seeds 0,1,2 x {mid, final}
        env = make_env(args.layout)
        template_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
        dummy_h = ScannedRNN.initialize_carry(1, 128)
        dummy_obs = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
        dummy_dones = jnp.zeros((1, 1), dtype=jnp.bool_)
        template_params = template_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_obs, dummy_dones))

        pool_list = []
        for ps in [0, 1, 2]:
            for stage in ["mid", "final"]:
                ckpt_path = os.path.join(pool_layout_dir, "sp_pool", f"seed_{ps}", f"{stage}.pkl")
                p, _ = load_checkpoint(ckpt_path, template_params)
                pool_list.append(p)
        pool_stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *pool_list)

        train_fn = jax.jit(
            build_fcp_train_fn(
                layout_name=args.layout,
                pool_params_stacked=pool_stacked,
                pool_size=len(pool_list),
                total_timesteps=args.total_timesteps,
                num_envs=args.num_envs,
                num_steps=args.num_steps,
                num_minibatches=args.num_minibatches,
                update_epochs=args.update_epochs,
                lr=lr,
                ent_coef=ent_coef,
                belief_dim=belief_dim,
                belief_arch=args.belief_arch,
                nohedge=nohedge,
            )
        )
        # Load held-out seeds 3, 4 for quick post-train check
        heldout_params = [
            load_checkpoint(os.path.join(pool_layout_dir, "sp_pool", f"seed_{hs}", "final.pkl"), template_params)[0]
            for hs in [3, 4]
        ]

        for s in seeds:
            t0 = time.perf_counter()
            out = train_fn(jax.random.PRNGKey(args.rng_offset + 100 + s))
            jax.block_until_ready(out["final_params"])
            dt = time.perf_counter() - t0
            ret_curve = np.asarray(out["metrics"]["mean_return"])
            loss_curve = np.asarray(out["metrics"]["total_loss"])

            heldout_scores = []
            for hp in heldout_params:
                heldout_scores.append(eval_pair(args.layout, out["final_params"], hp, belief_dim, 0, n_episodes=16, seed=300 + s, barch0=args.belief_arch, barch1="raw"))
                heldout_scores.append(eval_pair(args.layout, hp, out["final_params"], 0, belief_dim, n_episodes=16, seed=400 + s, barch0="raw", barch1=args.belief_arch))
            heldout_mean = float(np.mean(heldout_scores))

            seed_dir = os.path.join(layout_dir, args.mode, f"seed_{s}")
            save_checkpoint(os.path.join(seed_dir, "final.pkl"), out["final_params"], {"seed": s, "mode": args.mode, "heldout_mean": heldout_mean, "belief_arch": args.belief_arch})

            info = {
                "elapsed_s": round(dt, 2),
                "train_final_return": round(float(np.mean(ret_curve[-5:])), 3),
                "heldout_eval_mean": round(heldout_mean, 3),
                "final_loss": round(float(np.mean(loss_curve[-5:])), 4),
            }
            summary["seeds"][str(s)] = info
            print(f"[{args.layout}/{args.mode}] seed={s} {info}", flush=True)

    summary_path = os.path.join(layout_dir, args.mode, "summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"SAVED_SUMMARY {summary_path}", flush=True)


if __name__ == "__main__":
    main()
