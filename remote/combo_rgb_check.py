"""Render two views of a primitive room without external scene assets."""
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
from PIL import Image
from tdw.controller import Controller
from tdw.output_data import Images, OutputData

root = Path.cwd()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
job = os.environ["SLURM_JOB_ID"]
with subprocess.Popen([str(root / "unity/TDW/TDW.x86_64"), "-port " + str(port),
                       "-screen-fullscreen", "0", "-screen-width", "128", "-screen-height", "128", "-force-glcore", "-logFile", str(root / f"rgb-player-{job}.log")]) as build:
    try:
        controller = Controller(port=port, check_version=False, launch_build=False)
        print("TDW connected", flush=True)
        commands = [{"$type": "set_render_quality", "render_quality": 0}]
        from tdw.tdw_utils import TDWUtils
        commands.append(TDWUtils.create_empty_room(8, 8))
        commands.append({"$type": "set_screen_size", "width": 128, "height": 128})
        for idx, x in enumerate((-2, 1)):
            agent = str(idx)
            commands.extend([
                {"$type": "create_avatar", "type": "A_Img_Caps_Kinematic", "id": agent},
                {"$type": "teleport_avatar_to", "avatar_id": agent, "position": {"x": x, "y": 1.5, "z": -2}},
                {"$type": "look_at_position", "avatar_id": agent, "position": {"x": 1, "y": 0, "z": 2}},
                {"$type": "set_pass_masks", "avatar_id": agent, "pass_masks": ["_img"]}])
        commands.append({"$type": "send_images", "frequency": "once", "ids": ["0", "1"]})
        for command in commands[:-1]:
            print(command["$type"], flush=True)
            controller.communicate(command)
        frames = {}
        print("Requesting two camera frames", flush=True)
        for item in controller.communicate(commands[-1])[:-1]:
            if OutputData.get_data_type_id(item) == "imag":
                msg = Images(item)
                frames[msg.get_avatar_id()] = np.array(Image.open(BytesIO(msg.get_image(0))).convert("RGB"))
        assert set(frames) == {"0", "1"}
        assert all(f.shape == (128,128,3) and f.std() > 1 for f in frames.values())
        difference = np.abs(frames["0"].astype(float) - frames["1"]).mean()
        assert difference > 1
        print(json.dumps({"pixel_difference": difference, "sd": [f.std() for f in frames.values()]}), flush=True)
        controller.communicate({"$type": "terminate"})
    finally:
        if build.poll() is None:
            build.terminate()
