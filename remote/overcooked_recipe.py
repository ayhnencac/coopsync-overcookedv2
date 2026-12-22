"""Scripted one-bit recipe relay in grounded_coord_simple (official transition rules)."""
import jax
import numpy as np
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2
from jaxmarl.environments.overcooked_v2.common import Actions as A

env = OvercookedV2(layout='grounded_coord_simple', max_steps=75)
for seed in range(12):
    for mode in ('silent','relay'):
        key = jax.random.PRNGKey(seed)
        obs,state = env.reset(key)
        # The observer sees only its room; the cook follows the received recipe bit.
        indicator = np.asarray(obs[env.agents[0]])[2,0,-4:-1]
        assert sorted(indicator.tolist()) == [0,0,3], indicator
        bit = int(indicator.argmax()) if mode=='relay' else 0
        vertical,back = (A.up,A.down) if bit==0 else (A.down,A.up)
        fetch = [vertical,A.right,A.right,A.interact,A.left,back,A.left,A.interact]
        plate = [A.up,A.left,A.interact,A.down,A.left]
        moves = fetch*3 + plate + [A.stay]*20 + [A.interact,A.right,A.right,A.interact]
        total = 0
        for step in range(75):
            key,sub = jax.random.split(key)
            action = moves[step] if step<len(moves) else A.stay
            obs,state,reward,done,_ = env.step(sub,state,{env.agents[0]:int(A.stay),env.agents[1]:int(action)})
            total += float(reward[env.agents[1]])
        print(seed,mode,int(indicator.argmax()),total,flush=True)
