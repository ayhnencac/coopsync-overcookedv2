"""Generate request/target-RGB pairs from an official TeamCraft Build scene.

Bot2 gets no goal snapshots. Bot1 has target views 0 and 2. The annotated
footprints are extracted only for training/scoring; agents never see ablations
or target materials through the observation channel.
"""
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from teamcraft import teamCraft
from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel

root = Path(os.environ['TEAMCRAFT_OUTPUT'])
root.mkdir(parents=True, exist_ok=True)
seed = int(os.environ['TEAMCRAFT_SEED'])
config = json.loads((Path(__file__).resolve().parents[1] / 'teamcraft/tasks/task_build/configure' /
                     f'{seed}.json').read_text())
v = config['variants_config']
cx, cy, cz = config['center_position']
targets=[]
for index,(material,xyz) in enumerate(zip(v['block_type'],v['placement_shape'])):
    if config['bot2']['inventory'].get(material,0) <= 0:
        continue
    targets.append(dict(index=index,material=material,
                        coordinate=[cx-1+xyz[0],cy+xyz[1],cz-1+xyz[2]]))
assert targets
original_render=teamCraft.render
render_index=0
footprints=[]

def crop_box(mask,size=160):
    ys,xs=np.where(mask)
    if not len(xs): return None
    center_x=int(round((xs.min()+xs.max())/2))
    center_y=int(round((ys.min()+ys.max())/2))
    left=max(0,min(640-size,center_x-size//2))
    top=max(0,min(480-size,center_y-size//2))
    return [left,top,left+size,top+size]

def audited_render(self):
    global render_index
    view=render_index
    render_index+=1
    baseline=original_render(self)
    if view != 2:
        return baseline
    base=np.asarray(baseline['bot4']).astype(np.int16)
    Image.fromarray(base.astype(np.uint8)).save(root/'sender_goal_view2.png')
    for target in targets:
        x,y,z=target['coordinate']
        material=target['material']
        self.step_manuual(f"await bot4.chat('/setblock {x} {y} {z} minecraft:air');")
        try:
            removed=np.asarray(original_render(self)['bot4']).astype(np.int16)
        finally:
            self.step_manuual(f"await bot4.chat('/setblock {x} {y} {z} minecraft:{material}');")
        restored=np.asarray(original_render(self)['bot4']).astype(np.int16)
        raw=np.max(np.abs(base-removed),axis=2)>=40
        residual=np.max(np.abs(base-restored),axis=2)>=40
        mask=raw & (np.max(np.abs(removed-restored),axis=2)>=40) & (
            np.max(np.abs(base-restored),axis=2)<20)
        box=crop_box(mask)
        record={**target,'view':2,'raw_changed_pixels':int(raw.sum()),
                'restore_changed_pixels':int(residual.sum()),
                'consistent_pixels':int(mask.sum()),'reply_box':box}
        footprints.append(record)
        if box and mask.sum()>=100 and residual.sum()<=100:
            image=Image.fromarray(base.astype(np.uint8)).crop(tuple(box))
            image.save(root/f"reply-{target['index']}.jpg",format='JPEG',quality=70)
        base=restored
    return baseline

teamCraft.render=audited_render
env=BuildEnv(output_folder=str(root),mc_port=int(os.environ['MC_PORT']),
             mineflayer_port=int(os.environ['MINEFLAYER_PORT']))
channel=PrivateBuildChannel(env,('bot1','bot2'),byte_budget=1000000,
                            withheld_goal_agents=('bot2',))
try:
    private=channel.reset(seed=seed)
    assert not private['bot2']['goal_views']
    assert set(private['bot1']['goal_views'])=={0,2}
    target_view=private['bot1']['goal_views'][2]
    assert np.array_equal(target_view,np.asarray(Image.open(root/'sender_goal_view2.png')))
    rows=[]
    for target in footprints:
        if target['consistent_pixels']<100 or target['restore_changed_pixels']>100:
            continue
        x,y,z=target['coordinate']
        env.env.step_manuual(code=f'await bot2.lookAt(new Vec3({x+.5},{y+.5},{z+.5}));')
        private=channel.step(None)
        req=Image.fromarray(private['bot2']['rgb']).crop((240,160,400,320))
        request=root/f"request-{target['index']}.jpg"
        req.save(request,format='JPEG',quality=65)
        reply=root/f"reply-{target['index']}.jpg"
        assert reply.is_file()
        rows.append({**target,'seed':seed,'request_rgb':str(request),
                     'sender_goal_rgb':str(root/'sender_goal_view2.png'),
                     'oracle_reply_rgb':str(reply),'request_bytes':request.stat().st_size,
                     'reply_bytes':reply.stat().st_size,
                     'receiver_goal_views':len(private['bot2']['goal_views'])})
    (root/'visual_pairs.json').write_text(json.dumps({'seed':seed,'footprints':footprints,
                                                       'eligible_rows':rows},indent=2)+'\n')
    print('VISUAL_PAIRS',json.dumps({'seed':seed,'targets':len(targets),
                                     'eligible':len(rows),'indices':[r['index'] for r in rows]}),flush=True)
finally:
    env.close()
    teamCraft.render=original_render
