"""Compare visual detail policies on complete native delivery attempts."""
import argparse
from itertools import combinations, product
import jax
import numpy as np
from overcooked_orders import OvercookedV2, A, cook
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer

parser = argparse.ArgumentParser()
parser.add_argument("--tint", type=float, default=0)
parser.add_argument("--test-start", type=int, default=0)
args = parser.parse_args()
tint = args.tint
seeds = range(args.test_start, args.test_start + 12)
if seeds.start < 0 or set(seeds).intersection(range(100, 164)):
    parser.error("Test seeds must be nonnegative and disjoint from template and calibration seeds")
env = OvercookedV2(layout='grounded_coord_simple', max_steps=3*len(cook(0)), sample_recipe_on_delivery=True)
renderer = OvercookedV2Visualizer(tile_size=16, subdivs=1)

def view(state, seed, order):
    image = np.asarray(renderer._render_state(state))[:, :64].astype(float)/255
    rng = np.random.default_rng(np.random.SeedSequence([seed,order,2026]))
    offset = rng.uniform(-tint,tint,size=(1,1,3))
    return np.clip(image+offset,0,1)

def coarse(image):
    return image.mean(axis=(0,1))

def scores(image, templates):
    return np.array([np.square(image-center).mean() for center in templates])

features = [[], []]
for seed in range(100,132):
    obs,state = env.reset(jax.random.PRNGKey(seed))
    label = int(np.asarray(obs[env.agents[0]])[2,0,-4:-1].argmax())
    features[label].append(view(state,seed,0))
fine_templates = [np.mean(images,axis=0) for images in features]
coarse_templates = list(map(coarse,fine_templates))
margins = []
for seed in range(132,164):
    _,state = env.reset(jax.random.PRNGKey(seed))
    dist = scores(coarse(view(state,seed,0)),coarse_templates)
    margins.append(abs(dist[0]-dist[1]))
cut = np.median(margins)
randomizer = np.random.default_rng(2026)
for mode in ('coarse','fine','adaptive', *(['random']*20 + ['within_seed']*20 if tint else [])):
    if mode == 'random':
        random_slots = set(randomizer.choice(36, budget, replace=False))
    if mode == 'within_seed':
        random_slots = {3*seed+slot for seed, n in enumerate(seed_budgets)
                        for slot in randomizer.choice(3, n, replace=False)}
    delivered = reads = 0
    seed_reads = []
    by_seed = []
    for index, seed in enumerate(seeds):
        before = delivered
        reads_before = reads
        key = jax.random.PRNGKey(seed)
        _,state = env.reset(key)
        for order in range(3):
            rgb = view(state,seed,order)
            d = scores(coarse(rgb),coarse_templates)
            if mode == 'fine' or (mode in ('random', 'within_seed') and 3*index+order in random_slots) or (mode == 'adaptive' and abs(d[0]-d[1]) <= cut):
                d = scores(rgb,fine_templates)
                reads += 1
            message = int(d.argmin())
            for action in cook(message):
                key,sub = jax.random.split(key)
                _,state,reward,done,_ = env.step(sub,state,{env.agents[0]:int(A.stay),env.agents[1]:int(action)})
                delivered += int(float(reward[env.agents[1]])==20)
        assert bool(done['__all__'])
        by_seed.append(delivered-before)
        seed_reads.append(reads-reads_before)
    if mode == 'adaptive':
        budget = reads
        seed_budgets = seed_reads
        adaptive_total = delivered
    if mode == "within_seed":
        assert seed_reads == seed_budgets
    print(mode,'deliveries',delivered,'fine_reads',reads,'bits',36,'by_seed',by_seed,flush=True)

if tint:
    options = [list(combinations(range(3), n)) for n in seed_budgets]
    outcomes = []
    for seed, schedules in zip(seeds, options):
        counts = []
        for schedule in schedules:
            key = jax.random.PRNGKey(seed)
            _, state = env.reset(key)
            total = 0
            for order in range(3):
                rgb = view(state, seed, order)
                distances = scores(rgb, fine_templates) if order in schedule else scores(coarse(rgb), coarse_templates)
                for action in cook(int(distances.argmin())):
                    key, sub = jax.random.split(key)
                    _, state, reward, done, _ = env.step(sub, state, {env.agents[0]: int(A.stay), env.agents[1]: int(action)})
                    total += int(float(reward[env.agents[1]]) == 20)
            counts.append(total)
        outcomes.append(counts)
    totals = np.fromiter((sum(row) for row in product(*outcomes)), dtype=int)
    print("exact within-seed random", len(totals), totals.mean(), totals.min(), totals.max(),
          "at least adaptive", int((totals >= adaptive_total).sum()))
