"""Flax ActorCriticRNN supporting belief_dim=0 and belief_dim=3, plus checkpoint I/O."""
import functools
import os
import pickle
from typing import Any, Callable, Dict, Optional, Tuple

import distrax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.serialization import from_state_dict, to_state_dict
import jax
import jax.numpy as jnp
import numpy as np


class CNN(nn.Module):
    """OvercookedV2 CNN encoder matching official JaxMARL experiments."""

    output_size: int = 128
    activation: Callable[..., Any] = nn.relu

    @nn.compact
    def __call__(self, x):
        for feats, k in [(128, (1, 1)), (128, (1, 1)), (8, (1, 1)),
                         (16, (3, 3)), (32, (3, 3)), (32, (3, 3))]:
            x = nn.Conv(
                features=feats,
                kernel_size=k,
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = self.activation(x)

        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(
            features=self.output_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = self.activation(x)
        return x


class ScannedRNN(nn.Module):
    """Time-scanned GRU cell with episode-done carry reset."""

    hidden_dim: int = 128

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        new_carry = self.initialize_carry(ins.shape[0], self.hidden_dim)
        rnn_state = jnp.where(resets[:, jnp.newaxis], new_carry, rnn_state)
        new_rnn_state, y = nn.GRUCell(features=self.hidden_dim)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size: int, hidden_size: int):
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorCriticRNN(nn.Module):
    """Recurrent actor-critic with optional multimodal belief conditioning."""

    action_dim: int = 6
    gru_hidden_dim: int = 128
    fc_dim_size: int = 128
    belief_dim: int = 0
    belief_arch: str = "raw"
    activation_name: str = "relu"

    @nn.compact
    def __call__(
        self,
        hidden: jnp.ndarray,
        x: Tuple[Any, ...],
    ):
        if self.belief_dim > 0:
            obs, dones, belief = x
        else:
            obs, dones = x
            belief = None

        act = nn.relu if self.activation_name == "relu" else nn.tanh
        embed_model = CNN(output_size=self.gru_hidden_dim, activation=act)
        embedding = jax.vmap(embed_model)(obs)
        embedding = nn.LayerNorm()(embedding)

        belief_emb = None
        if belief is not None:
            if self.belief_arch == "proj_dual":
                belief_emb = nn.Dense(
                    32,
                    kernel_init=orthogonal(jnp.sqrt(2)),
                    bias_init=constant(0.0),
                )(belief)
                belief_emb = nn.LayerNorm()(act(belief_emb))
                embedding = jnp.concatenate([embedding, belief_emb], axis=-1)
            else:
                embedding = jnp.concatenate([embedding, belief], axis=-1)

        hidden, embedding = ScannedRNN(hidden_dim=self.gru_hidden_dim)(
            hidden, (embedding, dones)
        )

        if belief_emb is not None:
            embedding = jnp.concatenate([embedding, belief_emb], axis=-1)

        actor = nn.Dense(
            self.fc_dim_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(embedding)
        actor = act(actor)
        actor = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        pi = distrax.Categorical(logits=actor)

        critic = nn.Dense(
            self.fc_dim_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(embedding)
        critic = act(critic)
        critic = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(critic)

        return hidden, pi, jnp.squeeze(critic, axis=-1)


def save_checkpoint(path: str, params: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
    """Serialize Flax parameters and metadata to a portable pickle file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state_dict = to_state_dict(jax.device_get(params))
    state_dict_np = jax.tree_util.tree_map(lambda x: np.asarray(x), state_dict)
    payload = {"params_state_dict": state_dict_np, "metadata": metadata or {}}
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint(path: str, template_params: Any) -> Tuple[Any, Dict[str, Any]]:
    """Load Flax parameters into `template_params` structure."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    params = from_state_dict(template_params, payload["params_state_dict"])
    return params, payload.get("metadata", {})
