"""Three delivery attempts with state-dependent recipe resampling in OvercookedV2."""
import jax
import numpy as np
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2
from jaxmarl.environments.overcooked_v2.common import Actions as A


def cook(bit):
    vertical,back = (A.up,A.down) if bit==0 else (A.down,A.up)
    fetch = [vertical,A.right,A.right,A.interact,A.left,back,A.left,A.interact]
    plate = [A.up,A.left,A.interact,A.down,A.left]
    return fetch*3 + plate + [A.stay]*20 + [A.interact,A.right,A.right,A.interact,A.left]


if __name__ == '__main__':
    env = OvercookedV2(layout='grounded_coord_simple',max_steps=3*len(cook(0)),sample_recipe_on_delivery=True)
    for seed in range(12):
        for policy in ('silent','first','each'):
            key = jax.random.PRNGKey(seed)
            obs,state = env.reset(key)
            deliveries = bits = remembered = 0
            for attempt in range(3):
                if policy=='each' or (policy=='first' and attempt==0):
                    indicator = np.asarray(obs[env.agents[0]])[2,0,-4:-1]
                    assert sorted(indicator.tolist()) == [0,0,3]
                    remembered = int(indicator.argmax())
                    bits += 1
                for action in cook(remembered):
                    key,sub = jax.random.split(key)
                    obs,state,reward,done,_ = env.step(sub,state,{env.agents[0]:int(A.stay),env.agents[1]:int(action)})
                    deliveries += int(float(reward[env.agents[1]])==20)
            assert bool(done['__all__'])
            print(seed,policy,bits,deliveries,flush=True)
