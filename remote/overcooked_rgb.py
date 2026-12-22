"""Learn a recipe bit from a private room crop of the official RGB renderer."""
import jax
import numpy as np
from overcooked_orders import OvercookedV2, A, cook
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer

env = OvercookedV2(layout='grounded_coord_simple',max_steps=3*len(cook(0)),sample_recipe_on_delivery=True)
renderer = OvercookedV2Visualizer(tile_size=16,subdivs=1)
def view(state):
    rgb = np.asarray(renderer._render_state(state))
    return rgb[:, :4*16].astype(float).reshape(-1)/255

x,y = [],[]
for seed in range(100,132):
    obs,state = env.reset(jax.random.PRNGKey(seed))
    x.append(view(state))
    y.append(int(np.asarray(obs[env.agents[0]])[2,0,-4:-1].argmax()))
centers = [np.mean(np.asarray(x)[np.array(y)==label],axis=0) for label in (0,1)]
packets = []
for seed in range(12):
    key = jax.random.PRNGKey(seed)
    _,state = env.reset(key)
    correct = 0
    receiver_recipe = None
    updates = 0
    for attempt in range(3):
        rgb = view(state)
        bit = int(np.argmin([np.square(rgb-center).sum() for center in centers]))
        # Both agents share order boundaries. An empty slot retains the last recipe.
        packet = bit if bit != receiver_recipe else None
        if packet is not None:
            receiver_recipe = packet
            updates += 1
        for action in cook(receiver_recipe):
            key,sub = jax.random.split(key)
            _,state,rewards,done,_ = env.step(sub,state,{env.agents[0]:int(A.stay),env.agents[1]:int(action)})
            correct += int(float(rewards[env.agents[1]])==20)
    assert bool(done['__all__'])
    packets.append(updates)
    print(seed, correct, updates, flush=True)
print("total one-bit packets", sum(packets), "scheduled slots", 3*len(packets))
