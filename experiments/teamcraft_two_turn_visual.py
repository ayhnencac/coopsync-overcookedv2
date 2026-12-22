"""Two physical build decisions with sender-only goal RGB and visual requests."""
import json
import os
from pathlib import Path

from PIL import Image
from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel

root = Path(os.environ['TEAMCRAFT_OUTPUT'])
root.mkdir(parents=True, exist_ok=True)
seed = int(os.environ.get('TEAMCRAFT_SEED', '31'))
if seed != 31:
    raise ValueError('Only seed 31 has two audited view-2 reply boxes')
cases = [
    ('gold_ore', (4283,64,1127), (170,232,330,392)),
    ('purple_wool', (4284,64,1127), (239,231,399,391)),
]
env = BuildEnv(output_folder=str(root), mc_port=int(os.environ['MC_PORT']),
               mineflayer_port=int(os.environ['MINEFLAYER_PORT']))
channel = PrivateBuildChannel(env, ('bot1','bot2'), byte_budget=32000,
                              withheld_goal_agents=('bot2',))
try:
    private = channel.reset(seed=seed)
    assert not private['bot2']['goal_views']
    assert set(private['bot1']['goal_views']) == {0,2}
    previous_hits = env.total_hit
    for turn, (material, (x,y,z), reply_box) in enumerate(cases,1):
        env.env.step_manuual(code=f'await bot2.lookAt(new Vec3({x+.5},{y+.5},{z+.5}));')
        private = channel.step(None)
        request = private['bot2']['rgb']
        reply = private['bot1']['goal_views'][2]
        Image.fromarray(request).save(root / f'turn-{turn}-receiver-live.png')
        Image.fromarray(reply).save(root / f'turn-{turn}-sender-goal.png')
        before = channel.bytes_sent
        req_bytes = channel.send_image('bot2','bot1',request,
                                       box=(240,160,400,320),quality=65)
        rep_bytes = channel.send_image('bot1','bot2',reply,
                                       box=reply_box,quality=70)
        assert req_bytes + rep_bytes <= 16000
        assert channel.bytes_sent - before == req_bytes + rep_bytes
        assert len(channel.inbox['bot1']) == turn
        assert len(channel.inbox['bot2']) == turn
        print('TURN_EXCHANGE', json.dumps(dict(turn=turn,seed=seed,
             receiver_goal_views=len(private['bot2']['goal_views']),
             sender_goal_views=len(private['bot1']['goal_views']),
             request_bytes=req_bytes,reply_bytes=rep_bytes,
             cumulative_bytes=channel.bytes_sent)),flush=True)
        private = channel.step([f"placeItem(bot2, '{material}', new Vec3({x},{y},{z}))"])
        print('TURN_ACTION', json.dumps(dict(turn=turn,material=material,
             coordinate=[x,y,z],hits=env.total_hit,hit_gain=env.total_hit-previous_hits,
             placed=env.total_placed,reward=private['bot2']['reward'],
             done=private['bot2']['done'])),flush=True)
        previous_hits = env.total_hit
finally:
    env.close()
