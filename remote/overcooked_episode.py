"""Run a reproducible two-agent rollout in the official OvercookedV2 environment."""
import json
import random

import jax
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2


def main():
    env = OvercookedV2(layout="grounded_coord_simple", max_steps=100)
    rng = random.Random(42)
    key = jax.random.PRNGKey(42)
    key, init = jax.random.split(key)
    obs, state = env.reset(init)
    returns = dict.fromkeys(env.agents, 0.0)
    for step in range(1, 101):
        key, subkey = jax.random.split(key)
        actions = {agent: rng.randrange(env.action_space(agent).n) for agent in env.agents}
        obs, state, rewards, done, _ = env.step(subkey, state, actions)
        for agent in env.agents:
            returns[agent] += float(rewards[agent])
        if bool(done["__all__"]):
            break
    assert len(returns) == 2 and bool(done["__all__"])
    print(json.dumps(dict(steps=step, rewards=returns, communication_bits=0,
                          observation_shapes={k: list(v.shape) for k, v in obs.items()})))


if __name__ == "__main__":
    main()
