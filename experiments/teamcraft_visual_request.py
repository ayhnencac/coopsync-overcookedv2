"""Two-way RGB request/reply smoke test on an actionable TeamCraft build gap."""
import json
import os
from pathlib import Path

from PIL import Image

from teamcraft.tasks.task_build.build_env import BuildEnv
from teamcraft_private_channel import PrivateBuildChannel

root = Path(os.environ['TEAMCRAFT_OUTPUT'])
root.mkdir(parents=True, exist_ok=True)
seed = int(os.environ.get('TEAMCRAFT_SEED', '31'))
cases = {
    31: dict(material='purple_wool', coordinate=(4284, 64, 1127),
             reply_box=(239, 231, 399, 391)),
    3: dict(material='sandstone', coordinate=(4284, 64, 1125),
            reply_box=(246, 222, 406, 382)),
}
case = cases[seed]
env = BuildEnv(output_folder=str(root), mc_port=int(os.environ['MC_PORT']),
               mineflayer_port=int(os.environ['MINEFLAYER_PORT']))
withheld = ('bot2',) if os.environ.get('TEAMCRAFT_WITHHOLD_RECEIVER_GOALS') == '1' else ()
channel = PrivateBuildChannel(env, ('bot1', 'bot2'), byte_budget=16000,
                              withheld_goal_agents=withheld)
try:
    private = channel.reset(seed=seed)
    if withheld:
        assert not private['bot2']['goal_views']
        assert set(private['bot1']['goal_views']) == {0, 2}
    # A visual pointing action: bot2 aims its camera at the empty cell it asks about.
    x, y, z = case['coordinate']
    env.env.step_manuual(code=f'await bot2.lookAt(new Vec3({x + .5},{y + .5},{z + .5}));')
    private = channel.step(None)
    request_box = (240, 160, 400, 320)
    reply_box = case['reply_box']
    Image.fromarray(private['bot2']['rgb']).save(root / 'request_live_bot2.png')
    request_bytes = channel.send_image('bot2', 'bot1', private['bot2']['rgb'],
                                       box=request_box, quality=65)
    reply = private['bot1']['goal_views'][2]
    reply_bytes = channel.send_image('bot1', 'bot2', reply, box=reply_box, quality=70)
    print('VISUAL_EXCHANGE', json.dumps(dict(request_bytes=request_bytes,
                                             reply_bytes=reply_bytes,
                                             total_bytes=request_bytes + reply_bytes,
                                             request_box=request_box, reply_box=reply_box,
                                             bot1_inbox=len(channel.inbox['bot1']),
                                             bot2_inbox=len(channel.inbox['bot2']),
                                             receiver_goal_views=len(private['bot2']['goal_views']),
                                             sender_goal_views=len(private['bot1']['goal_views']))), flush=True)
    # Answer-key action is a channel/physics probe, not a model decision.
    private = channel.step([f"placeItem(bot2, '{case['material']}', new Vec3({x},{y},{z}))"])
    print('ACTION_PROBE', json.dumps(dict(reward=private['bot2']['reward'],
                                          hits=env.total_hit, placed=env.total_placed,
                                          done=private['bot2']['done'], seed=seed,
                                          material=case['material'], coordinate=case['coordinate'])), flush=True)
finally:
    env.close()
