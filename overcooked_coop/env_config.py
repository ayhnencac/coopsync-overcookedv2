"""Environment configs and ground-truth state helpers for OvercookedV2."""
from typing import Any, Dict

import jax
import jax.numpy as jnp
from jaxmarl import make
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject

LAYOUT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "grounded_coord_simple": {
        "layout": "grounded_coord_simple",
        "agent_view_size": 2,
        "max_steps": 400,
        "negative_rewards": True,
        "random_agent_positions": True,
        "sample_recipe_on_delivery": True,
        "indicate_successful_delivery": False,
    },
    "demo_cook_simple": {
        "layout": "demo_cook_simple",
        "agent_view_size": 2,
        "max_steps": 400,
        "negative_rewards": True,
        "random_agent_positions": True,
        "sample_recipe_on_delivery": True,
        "indicate_successful_delivery": False,
    },
    "test_time_simple": {
        "layout": "test_time_simple",
        "agent_view_size": 2,
        "max_steps": 400,
        "negative_rewards": True,
        "random_agent_positions": True,
        "sample_recipe_on_delivery": True,
        "indicate_successful_delivery": True,
    },
}


def make_env(layout_name: str, **overrides: Any):
    """Instantiate an OvercookedV2 environment with official layout kwargs."""
    if layout_name not in LAYOUT_CONFIGS:
        raise ValueError(
            f"Unknown layout '{layout_name}'. Expected one of {list(LAYOUT_CONFIGS)}"
        )
    kwargs = dict(LAYOUT_CONFIGS[layout_name])
    kwargs.update(overrides)
    return make("overcooked_v2", **kwargs)


def get_recipe_encodings(env) -> jnp.ndarray:
    """Return integer encodings for each possible recipe in `env`."""
    return jax.vmap(DynamicObject.get_recipe_encoding)(env.possible_recipes)


def get_active_recipe_idx(state, recipe_encodings: jnp.ndarray) -> jnp.ndarray:
    """Return active recipe index `g in {0, 1}` from `state.recipe` (training/eval only)."""
    matches = state.recipe == recipe_encodings
    return jnp.argmax(matches.astype(jnp.int32))


def get_pot_has_ingredient(state) -> jnp.ndarray:
    """Return scalar bool indicating whether any pot currently holds >=1 ingredient."""
    is_pot = state.grid[:, :, 0] == StaticObject.POT
    has_ing = state.grid[:, :, 1] != 0
    return jnp.any(is_pot & has_ing)
