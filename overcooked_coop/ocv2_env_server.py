"""Lightweight stdin/stdout JSON-lines OvercookedV2 env server for PyTorch VLM evaluation."""
import base64
import io
import json
import os
import sys
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
import numpy as np
from PIL import Image

from overcooked_coop.env_config import get_active_recipe_idx, get_recipe_encodings, make_env
from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint
from overcooked_coop.multimodal_comm import PartnerCommChannel


def _extract_patch_b64(full_rgb: np.ndarray, ax: int, ay: int, avs: int = 2, tile_px: int = 32) -> str:
    h_px, w_px, _ = full_rgb.shape
    cx, cy = int(ax) * tile_px + tile_px // 2, int(ay) * tile_px + tile_px // 2
    side = (2 * avs + 1) * tile_px
    y0, y1 = cy - side // 2, cy + side // 2
    x0, x1 = cx - side // 2, cx + side // 2
    pt, pl = max(0, -y0), max(0, -x0)
    pb, pr = max(0, y1 - h_px), max(0, x1 - w_px)
    crop = full_rgb[max(0, y0):min(h_px, y1), max(0, x0):min(w_px, x1)]
    if pt or pb or pl or pr:
        crop = np.pad(crop, ((pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=0)
    buf = io.BytesIO()
    Image.fromarray(crop).resize((64, 64), Image.BILINEAR).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_dyn_obj(obj: int) -> str:
    if obj == 0:
        return "Empty"
    is_plate = (obj & DynamicObject.PLATE) != 0
    is_cooked = (obj & DynamicObject.COOKED) != 0
    ings = DynamicObject.get_ingredient_idx_list(jnp.array(obj))
    ing_str = ",".join(f"Ing{i}({'Yellow' if i==0 else 'Green' if i==1 else str(i)})" for i in ings)
    if is_cooked and is_plate:
        return f"Cooked Soup({ing_str})"
    if is_plate:
        return f"Plate({ing_str})" if ing_str else "Empty Plate"
    return ing_str or "Empty"


def _fov_summary(state, ego_slot: int, recipe_encodings: np.ndarray, avs: int = 2) -> Tuple[str, Optional[int]]:
    grid = np.asarray(state.grid)
    pos_arr = np.asarray(state.agents.pos.to_array())
    ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])
    adir = int(np.asarray(state.agents.dir)[ego_slot])
    dir_names = {0: "UP", 1: "DOWN", 2: "RIGHT", 3: "LEFT"}
    inv = int(np.asarray(state.agents.inventory)[ego_slot])
    inv_str = _decode_dyn_obj(inv)
    h, w, _ = grid.shape
    items = []
    fov_ev: Optional[int] = None
    for y in range(max(0, ay - avs), min(h, ay + avs + 1)):
        for x in range(max(0, ax - avs), min(w, ax + avs + 1)):
            s, ing, ex = int(grid[y, x, 0]), int(grid[y, x, 1]), int(grid[y, x, 2])
            if s == StaticObject.POT:
                pot_str = _decode_dyn_obj(ing)
                ready = (ing & DynamicObject.COOKED) != 0
                items.append(f"Pot@({x},{y}): {pot_str}, ready={ready}, cook_left={ex}")
                if ing != 0:
                    c0, c1 = (ing >> 2) & 0x3, (ing >> 4) & 0x3
                    if c0 > 0 and c1 == 0:
                        fov_ev = 0
                    elif c1 > 0 and c0 == 0:
                        fov_ev = 1
            elif s == StaticObject.GOAL:
                items.append(f"Goal@({x},{y})")
            elif s == StaticObject.PLATE_PILE:
                items.append(f"PlatePile@({x},{y})")
            elif s == StaticObject.RECIPE_INDICATOR or (s == StaticObject.BUTTON_RECIPE_INDICATOR and ex > 0):
                rec = int(np.argmax(int(state.recipe) == recipe_encodings))
                items.append(f"Indicator@({x},{y}) shows Recipe {rec} ({'Yellow' if rec==0 else 'Green'})")
                fov_ev = rec
            elif s >= StaticObject.INGREDIENT_PILE_BASE:
                idx = s - StaticObject.INGREDIENT_PILE_BASE
                items.append(f"Ing{idx}({'Yellow' if idx==0 else 'Green' if idx==1 else str(idx)})@({x},{y})")
    return f"Pos=({ax},{ay}) Facing={dir_names.get(adir, str(adir))} Holding={inv_str} | Visible: " + ("; ".join(items) if items else "empty"), fov_ev


def main():
    ckpt_dir = sys.argv[1]
    env_cache: Dict[str, Any] = {}
    viz = OvercookedV2Visualizer()
    state = obsv = part_h = part_params = part_net = comm = None
    layout_name = ""
    ego_slot = 0
    step_idx = 0
    done_flag = False
    key = jax.random.PRNGKey(0)
    recipe_encodings = None

    @jax.jit
    def _render(s):
        return viz._render_state(s, None)

    for line in sys.stdin:
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "reset":
            layout_name = req["layout"]
            if layout_name not in env_cache:
                env = make_env(layout_name)
                net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
                dh = ScannedRNN.initialize_carry(1, 128)
                do = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
                dd = jnp.zeros((1, 1), dtype=jnp.bool_)
                tmpl = net.init(jax.random.PRNGKey(0), dh, (do, dd))
                env_cache[layout_name] = (env, net, tmpl, np.asarray(get_recipe_encodings(env)))
            env, part_net, tmpl, recipe_encodings = env_cache[layout_name]
            p_path = os.path.join(ckpt_dir, layout_name, "sp_pool", f"seed_{req['partner_seed']}", f"{req['partner_stage']}.pkl")
            part_params, _ = load_checkpoint(p_path, tmpl)
            ego_slot = int(req["ego_slot"])
            comm = PartnerCommChannel(req["regime"], seed=int(req["seed"]))
            key = jax.random.PRNGKey(int(req["seed"]))
            key, rk = jax.random.split(key)
            obsv, state = env.reset(rk)
            part_h = ScannedRNN.initialize_carry(1, 128)
            done_flag = False
            step_idx = 0
        elif cmd == "step":
            env, part_net, _, recipe_encodings = env_cache[layout_name]
            a_ego = jnp.array(int(req["action"]), dtype=jnp.int32)
            key, kp, ks = jax.random.split(key, 3)
            part_obs = obsv[f"agent_{1 - ego_slot}"]
            part_h, pi, _ = part_net.apply(part_params, part_h, (part_obs[None, None, ...], jnp.array([[done_flag]])))
            a_part = pi.sample(seed=kp).squeeze()
            a0, a1 = (a_ego, a_part) if ego_slot == 0 else (a_part, a_ego)
            obsv, state, reward, done, _ = env.step(ks, state, {"agent_0": a0, "agent_1": a1})
            done_flag = bool(done["__all__"])
            step_idx += 1
            r_step = float(reward["agent_0"])
        else:
            continue

        true_rec = int(get_active_recipe_idx(state, jnp.asarray(recipe_encodings)))
        msg, is_new = comm.step(true_rec, step_idx)
        pos_arr = np.asarray(state.agents.pos.to_array())
        ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])
        adir = int(np.asarray(state.agents.dir)[ego_slot])
        full_rgb = np.asarray(_render(state))
        static_grid = np.asarray(state.grid)[:, :, 0]
        ing_grid = np.asarray(state.grid)[:, :, 1]
        extra_grid = np.asarray(state.grid)[:, :, 2]
        walkable = (static_grid == StaticObject.EMPTY)
        fov_str, fov_ev = _fov_summary(state, ego_slot, recipe_encodings)
        inv = int(np.asarray(state.agents.inventory)[ego_slot])
        if inv == 0:
            inv_type = "none"
        elif (inv & DynamicObject.PLATE) != 0:
            inv_type = "soup" if (inv & DynamicObject.COOKED) != 0 else "plate"
        else:
            inv_type = "ing"
        pot_mask = static_grid == StaticObject.POT
        pot_ready = bool(np.any(pot_mask & ((ing_grid & DynamicObject.COOKED) != 0)))
        pot_cooking = bool(np.any(pot_mask & (extra_grid > 0) & ((ing_grid & DynamicObject.COOKED) == 0)))
        pot_accepting = bool(np.any(pot_mask & (extra_grid == 0) & ((ing_grid & DynamicObject.COOKED) == 0)))
        resp = {
            "patch_b64": _extract_patch_b64(full_rgb, ax, ay),
            "fov_summary": fov_str,
            "fov_ev": fov_ev,
            "partner_msg": msg,
            "is_new_msg": bool(is_new),
            "true_rec": true_rec,
            "ax": ax,
            "ay": ay,
            "adir": adir,
            "inv_type": inv_type,
            "pot_ready": pot_ready,
            "pot_cooking": pot_cooking,
            "pot_accepting": pot_accepting,
            "walkable": walkable.astype(int).tolist(),
            "static_grid": static_grid.astype(int).tolist(),
            "reward": r_step if cmd == "step" else 0.0,
            "done": done_flag,
        }
        if req.get("return_full_rgb", False):
            buf_full = io.BytesIO()
            Image.fromarray(full_rgb).save(buf_full, format="PNG")
            resp["full_rgb_b64"] = base64.b64encode(buf_full.getvalue()).decode("ascii")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
