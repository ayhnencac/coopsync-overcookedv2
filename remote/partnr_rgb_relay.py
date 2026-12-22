"""Measure a learned three-bit visual relay on paired held-out routes."""
from pathlib import Path
import numpy as np
import os

def load(seeds):
    views, labels = [], []
    for seed in seeds:
        with np.load(Path("routes") / f"route-{seed}.npz") as data:
            rgb = data["rgb"].astype(np.float32) / 255
            agents, frames, height, width, channels = rgb.shape
            cells = rgb.reshape(agents, frames, 8, height//8, 8, width//8, channels)
            features = cells.mean(axis=(3,5)).reshape(agents,frames,-1)
            views.append(features)
            labels.append(data["pixels"] >= 16)
    return np.concatenate(views,axis=1), np.concatenate(labels,axis=1)

def balanced(truth,pred):
    return np.mean([(pred[:,i][truth[:,i]].mean() + (~pred[:,i][~truth[:,i]]).mean())/2
                    for i in range(truth.shape[1])])

x,y = load(range(100,116))
v,vy = load(range(116,120))
test_seeds = range(200,216) if os.environ.get("NEW_ROUTES") == "1" else range(120,124)
t,ty = load(test_seeds)
mean, sd = x.mean(axis=(0,1)), x.std(axis=(0,1)).clip(.02)
def design(data):
    z = (data-mean)/sd
    return np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1)
x,v,t = map(design,(x,v,t))
flat = x.reshape(-1,x.shape[-1])
w = np.linalg.solve(flat.T@flat + 100*np.eye(flat.shape[1]),flat.T@y.reshape(-1,3))
vs = v@w
threshold = [max(np.linspace(0,1,51),key=lambda cut: balanced(vy[:,:,i].reshape(-1,1),
              (vs[:,:,i] >= cut).reshape(-1,1))) for i in range(3)]
pred = t@w >= threshold
truth = ty.any(axis=0)
for name, estimate in [('silent',pred[0]),('three_bit_relay',pred.any(axis=0))]:
    print(name, 'macro_balanced_accuracy', balanced(truth,estimate), 'frames', len(truth), flush=True)
rng = np.random.default_rng(42)
shuffled = [balanced(truth,pred[0] | pred[1,rng.permutation(len(truth))]) for _ in range(200)]
print('time_shuffled_relay_mean', np.mean(shuffled), 'shuffles',len(shuffled))

# Fit the query rule on validation routes using the first-view scores alone.
# Each frame transmits one request flag. An affirmative flag adds a three-bit reply.
def per_frame_utility(target, estimate):
    prevalence = vy.any(axis=0).mean(axis=0).clip(.01, .99)
    weights = np.where(target, .5/prevalence, .5/(1-prevalence))
    return ((target == estimate)*weights).mean(axis=1)

def gate_features(scores):
    return np.column_stack([np.ones(len(scores)), scores, np.abs(scores-threshold)])

vpred = vs >= threshold
vt = vy.any(axis=0)
gain = per_frame_utility(vt, vpred.any(axis=0)) - per_frame_utility(vt,vpred[0])
g = gate_features(vs[0])
gate = np.linalg.solve(g.T@g + np.eye(g.shape[1]), g.T@gain)
cut = np.median(g@gate)
asks = gate_features((t@w)[0])@gate > cut
estimate = pred[0] | (asks[:,None] & pred[1])
matched = []
for _ in range(1000):
    flags = rng.permutation(asks)
    matched.append(balanced(truth,pred[0] | (flags[:,None] & pred[1])))
print('learned_request', balanced(truth,estimate), 'queries', int(asks.sum()),
      'bits_per_frame', 1 + 3*asks.mean(), 'random_request_mean', np.mean(matched), flush=True)

# First read: 4x4 pooled cells. Second read: original 8x8 cells.
def coarse(designed):
    raw = designed[...,:-1]*sd + mean
    cells = raw.reshape(*raw.shape[:-1],4,2,4,2,3)
    return cells.mean(axis=(-4,-2)).reshape(*raw.shape[:-1],48)

cx,cv,ct = map(coarse,(x,v,t))
cm,cs = cx.mean(axis=(0,1)),cx.std(axis=(0,1)).clip(.02)
def coarse_design(raw):
    z = (raw-cm)/cs
    return np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1)
cx,cv,ct = map(coarse_design,(cx,cv,ct))
flat = cx.reshape(-1,49)
cw = np.linalg.solve(flat.T@flat+100*np.eye(49),flat.T@y.reshape(-1,3))
cv_scores, ct_scores = cv@cw, ct@cw
coarse_threshold = np.asarray([max(np.linspace(0,1,51), key=lambda cut: balanced(
    vy[:,:,i].reshape(-1,1), (cv_scores[:,:,i]>=cut).reshape(-1,1))) for i in range(3)])
cheap = ct_scores >= coarse_threshold
def uncertainty(scores):
    return np.abs(scores-coarse_threshold).min(axis=-1)
refine = uncertainty(ct_scores[1]) <= np.median(uncertainty(cv_scores[1]))
def relay_accuracy(refine):
    message = np.where(refine[:,None], pred[1], cheap[1])
    return balanced(truth,pred[0] | message)
print('sender_coarse', relay_accuracy(np.zeros_like(refine)), 'sender_fine', balanced(truth,pred.any(axis=0)),
      'sender_adaptive',relay_accuracy(refine), 'second_reads',int(refine.sum()),
      'random_same_reads',np.mean([relay_accuracy(rng.permutation(refine)) for _ in range(1000)]),
      'payload_bits',3,flush=True)

for name, packets in [("change_fine", pred[1]), ("change_adaptive", np.where(refine[:,None], pred[1], cheap[1])), ("change_coarse", cheap[1])]:
    offset = 0
    replies = []
    change_count = 0
    for seed in test_seeds:
        with np.load(Path("routes") / f"route-{seed}.npz") as route:
            length = route["pixels"].shape[1]
        memory = None
        for packet in packets[offset:offset+length]:
            if memory is None or np.any(packet != memory):
                memory = packet.copy()
                change_count += 1
            replies.append(memory)
        offset += length
    assert offset == len(truth) and np.array_equal(replies, packets)
    print(name, balanced(truth, pred[0] | np.asarray(replies)),
          'updates', change_count, 'frames', offset,
          'bits_with_explicit_flags', offset + 3*change_count, flush=True)

# Bootstrap whole trajectories. Keep both policies' predictions paired in each draw.
adaptive_pred = pred[0] | np.where(refine[:,None], pred[1], cheap[1])
fine_pred = pred.any(axis=0)
segments = []
start = 0
for seed in test_seeds:
    with np.load(Path("routes") / f"route-{seed}.npz") as route:
        stop = start + route["pixels"].shape[1]
    segments.append(np.arange(start,stop))
    start = stop
diffs = []
for draw in np.random.default_rng(2026).integers(len(segments),size=(2000,len(segments))):
    idx = np.concatenate([segments[i] for i in draw])
    if np.any(truth[idx].all(axis=0) | ~truth[idx].any(axis=0)):
        continue
    diffs.append(balanced(truth[idx],adaptive_pred[idx])-balanced(truth[idx],fine_pred[idx]))
print('adaptive_minus_fine_route_interval',np.quantile(diffs,[.025,.975]),'draws',len(diffs))

# Terminate each object search at its first positive prediction on its recorded path.
# The path before stopping is policy-independent. No observations after stopping count.
for name, scores in [('silent', pred[0]), ('coarse', pred[0] | cheap[1]),
                     ('fine', fine_pred), ('adaptive',adaptive_pred)]:
    success = premature = missing = never_visible = bits = frames_seen = 0
    for idx in segments:
        for target in range(truth.shape[1]):
            if not truth[idx,target].any():
                never_visible += 1
            stops = np.flatnonzero(scores[idx,target])
            used = len(idx) if not len(stops) else int(stops[0])+1
            frames_seen += used
            # Transmit one target-specific bit for each visited frame.
            bits += used * (name != 'silent')
            if not len(stops):
                missing += 1
            elif truth[idx[used-1],target]:
                success += 1
            else:
                premature += 1
    print('first_report',name,'correct',success,'premature',premature,'no_report',missing,
          'never_visible',never_visible,'frames',frames_seen,'bits',bits)
