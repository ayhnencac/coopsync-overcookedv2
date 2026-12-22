"""One real TeamCraft placement from a train-only RGB texture receiver.

The task coordinate is held fixed across conditions. The receiver chooses the
material from its inventory and RGB inbox; the held-out target material is
used only to score the physical action.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel

root = Path(os.environ['TEAMCRAFT_OUTPUT'])
root.mkdir(parents=True, exist_ok=True)
manifest = json.loads(Path(os.environ['TEAMCRAFT_MANIFEST']).read_text())['splits']
mode = os.environ['RECEIVER_MODE']
assert mode in ('oracle', 'wrong', 'silence', 'model', 'model_shuffle')
bank = os.environ.get('RECEIVER_BANK', 'train')
assert bank in ('train', 'native', 'mixed')
seed = int(os.environ.get('RECEIVER_SEED', '96'))
index = int(os.environ.get('RECEIVER_INDEX', '6'))
row = next(r for r in manifest['test'] if r['seed'] == seed and r['index'] == index)
wrong = next(r for r in manifest['test'] if r['seed'] == seed and
             r['material'] != row['material'] and r['view'] == row['view'])
assert row['view'] == wrong['view'] == 2


def feature_patch(crop):
    crop = crop.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)
    hsv = np.asarray(crop.convert('HSV'), dtype=np.uint8)
    bins = np.stack((hsv[..., 0] // 22, hsv[..., 1] // 64,
                     hsv[..., 2] // 64), axis=-1)
    bins[..., 0] = np.minimum(bins[..., 0], 11)
    key = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
    color = np.bincount(key.reshape(-1), minlength=192).astype(np.float32)
    color /= color.sum()
    gray = np.asarray(crop.convert('L'), dtype=np.float32) / 255
    gy, gx = np.gradient(gray)
    angle = ((np.arctan2(gy, gx) + math.pi) * 8 / (2 * math.pi)).astype(int) % 8
    edge = np.bincount(angle.reshape(-1), weights=np.hypot(gx, gy).reshape(-1),
                       minlength=8).astype(np.float32)
    edge /= max(float(edge.sum()), 1e-8)
    vector = np.concatenate((.8 * color, .2 * edge))
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def feature(image):
    return feature_patch(image.convert('RGB').crop((48, 48, 112, 112)))


references = defaultdict(list)
prior = Counter()
for example in manifest['train']:
    with Image.open(example['oracle_reply_rgb']) as source:
        references[example['material']].append(feature(source))
    prior[example['material']] += 1

native = defaultdict(list)
texture_dir = Path(os.environ.get('TEAMCRAFT_TEXTURE_DIR', '/dev/null'))
aliases = {'acacia_fence': ['acacia_planks'], 'oak_fence': ['oak_planks'],
           'grass_block': ['grass_block_side', 'grass_block_top'],
           'pumpkin': ['pumpkin_side', 'pumpkin_top']}


def native_references(name):
    if name not in native:
        stems = aliases.get(name, [name]).copy()
        if name in ('oak_log', 'birch_log'):
            stems.append(name + '_top')
        for stem in stems:
            path = texture_dir / (stem + '.png')
            if path.is_file():
                with Image.open(path) as source:
                    native[name].append(feature_patch(source))
    return native[name]


def predict(reply, candidates):
    if reply is None:
        return max(candidates, key=lambda name: (prior[name], -candidates.index(name)))
    query = feature(Image.fromarray(reply))
    scores = {}
    for name in candidates:
        if bank == 'train':
            bank_refs = references[name]
        elif bank == 'native':
            bank_refs = native_references(name)
        else:
            bank_refs = references[name] if name in references else native_references(name)
        if bank_refs:
            scores[name] = max(float(query @ ref) for ref in bank_refs)
    return max(scores, key=scores.get) if scores else None


env = BuildEnv(output_folder=str(root), mc_port=int(os.environ['MC_PORT']),
               mineflayer_port=int(os.environ['MINEFLAYER_PORT']))
channel = PrivateBuildChannel(env, ('bot1', 'bot2'), byte_budget=16000,
                              withheld_goal_agents=('bot2',))
try:
    private = channel.reset(seed=seed)
    assert not private['bot2']['goal_views']
    assert set(private['bot1']['goal_views']) == {0, 2}
    x, y, z = row['coordinate']
    env.env.step_manuual(code=f'await bot2.lookAt(new Vec3({x+.5},{y+.5},{z+.5}));')
    private = channel.step(None)
    request = private['bot2']['rgb']
    sender_goal = private['bot1']['goal_views'][2]
    Image.fromarray(request).save(root / 'receiver-live.png')
    Image.fromarray(sender_goal).save(root / 'sender-goal.png')
    req_bytes = channel.send_image('bot2', 'bot1', request,
                                   box=(240, 160, 400, 320), quality=65)
    rep_bytes = 0
    box = None
    if mode != 'silence':
        if mode in ('model', 'model_shuffle'):
            predictions = json.loads(Path(os.environ['TEAMCRAFT_CROP_PREDICTIONS']).read_text())
            record = next(r for r in predictions['rows']
                          if r['seed'] == seed and r['index'] == index)
            center = (record['depth3_center'] if mode == 'model'
                      else record['shuffled_request_center'])
            left = max(0, min(480, round(center[0] - 80)))
            top = max(0, min(320, round(center[1] - 80)))
            box = (left, top, left + 160, top + 160)
        else:
            box = tuple(row['reply_box'] if mode == 'oracle' else wrong['reply_box'])
        rep_bytes = channel.send_image('bot1', 'bot2', sender_goal,
                                       box=box, quality=70)
    assert req_bytes + rep_bytes <= 16000
    inbox = channel.inbox['bot2']
    assert len(inbox) == (0 if mode == 'silence' else 1)
    if inbox:
        Image.fromarray(inbox[0]).save(root / 'received-reply.png')
    inventory = private['bot2']['inventory']
    assert isinstance(inventory, dict)
    candidates = sorted(name for name, count in inventory.items() if count > 0)
    assert row['material'] in candidates
    chosen = predict(inbox[0] if inbox else None, candidates)
    assert chosen in candidates
    before_hits = env.total_hit
    private = channel.step([f"placeItem(bot2, '{chosen}', new Vec3({x},{y},{z}))"])
    result = {'mode': mode, 'bank': bank, 'seed': seed, 'index': index,
              'target_material': row['material'], 'chosen_material': chosen,
              'coordinate': row['coordinate'], 'request_bytes': req_bytes,
              'reply_bytes': rep_bytes, 'reply_box': box,
              'total_bytes': channel.bytes_sent,
              'receiver_goal_views': len(private['bot2']['goal_views']),
              'sender_goal_sha256': hashlib.sha256(sender_goal.tobytes()).hexdigest(),
              'receiver_request_sha256': hashlib.sha256(request.tobytes()).hexdigest(),
              'hit_gain': env.total_hit - before_hits,
              'hits': env.total_hit, 'placed': env.total_placed,
              'reward': private['bot2']['reward'], 'done': private['bot2']['done']}
    (root / 'receiver-gate-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('RECEIVER_GATE', json.dumps(result), flush=True)
finally:
    env.close()
