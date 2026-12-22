"""Measure whether a target block has a causal RGB footprint in each private view."""
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from teamcraft import teamCraft
from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel

root = Path(os.environ['TEAMCRAFT_OUTPUT'])
root.mkdir(parents=True, exist_ok=True)
seed = int(os.environ.get('TEAMCRAFT_SEED', '31'))
selected_material = os.environ.get('TEAMCRAFT_ABLATE_MATERIAL')
settle_seconds = float(os.environ.get('TEAMCRAFT_ABLATE_SETTLE_MS', '0')) / 1000
flush_render = os.environ.get('TEAMCRAFT_ABLATE_RENDER_FLUSH', '0') == '1'
if seed == 31 and not selected_material:
    # Preserve the original seed-31 multi-material diagnostic.
    targets = [
        ('coal_ore', 4283, 64, 1126),
        ('gold_ore', 4283, 64, 1127),
        ('purple_wool', 4284, 64, 1127),
    ]
else:
    config_path = Path(__file__).resolve().parents[1] / 'teamcraft/tasks/task_build/configure' / f'{seed}.json'
    config = json.loads(config_path.read_text())
    variants = config['variants_config']
    center_x, center_y, center_z = config['center_position']
    targets = [(material, center_x - 1 + shape[0], center_y + shape[1],
                center_z - 1 + shape[2])
               for material, shape in zip(variants['block_type'], variants['placement_shape'])
               if material == selected_material]
    if not targets:
        raise ValueError(f'material {selected_material!r} is absent in seed {seed}')
original_render = teamCraft.render
counter = {'view': 0}
selected_views = {int(item) for item in os.environ.get('TEAMCRAFT_ABLATE_VIEWS', '0:1').split(':')}
records = []


def measured_render(self):
    view = counter['view']
    counter['view'] += 1
    baseline = original_render(self)
    if view not in selected_views:
        return baseline
    base_rgb = baseline['bot4'].astype(np.int16)
    Image.fromarray(base_rgb.astype(np.uint8)).save(root / f'view{view}_baseline.png')
    for material, x, y, z in targets:
        if selected_material and material != selected_material:
            continue
        if view == 2 and not selected_material and material != 'gold_ore':
            continue
        self.step_manuual(f"await bot4.chat('/setblock {x} {y} {z} minecraft:air');")
        if settle_seconds:
            time.sleep(settle_seconds)
        try:
            if flush_render:
                original_render(self)
            ablated = original_render(self)['bot4'].astype(np.int16)
        finally:
            self.step_manuual(f"await bot4.chat('/setblock {x} {y} {z} minecraft:{material}');")
            if settle_seconds:
                time.sleep(settle_seconds)
        if flush_render:
            original_render(self)
        restored = original_render(self)['bot4'].astype(np.int16)
        raw_mask = np.max(np.abs(base_rgb - ablated), axis=2) >= 40
        control_mask = np.max(np.abs(base_rgb - restored), axis=2) >= 40
        mask = (raw_mask & (np.max(np.abs(ablated - restored), axis=2) >= 40)
                & (np.max(np.abs(base_rgb - restored), axis=2) < 20))
        ys, xs = np.where(mask)
        record = dict(view=view, material=material, coordinate=[x, y, z],
                      raw_changed_pixels=int(raw_mask.sum()),
                      control_changed_pixels=int(control_mask.sum()),
                      consistent_changed_pixels=int(mask.sum()),
                      bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                      if len(xs) else None)
        records.append(record)
        Image.fromarray(ablated.astype(np.uint8)).save(root / f'view{view}_{material}_removed.png')
        Image.fromarray(restored.astype(np.uint8)).save(root / f'view{view}_{material}_restored.png')
        base_rgb = restored
    return baseline


teamCraft.render = measured_render
env = BuildEnv(output_folder=str(root), mc_port=int(os.environ['MC_PORT']),
               mineflayer_port=int(os.environ['MINEFLAYER_PORT']))
channel = PrivateBuildChannel(env, ('bot1', 'bot2'), byte_budget=100000)
try:
    channel.reset(seed=seed)
    print('PIXEL_ABLATION', json.dumps(records), flush=True)
finally:
    env.close()
    teamCraft.render = original_render
