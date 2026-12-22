"""Check the pinned TDW Unity process and local controller on an allocated node."""
import json
import os
from pathlib import Path
import socket
import subprocess

from tdw.controller import Controller

root = Path.cwd()
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
log = root / ('unity-' + os.environ['SLURM_JOB_ID'] + '.log')
build = subprocess.Popen([str(root/'unity/TDW/TDW.x86_64'), '-port '+str(port),
                          '-batchmode','-nographics','-logFile',str(log)])
try:
    controller = Controller(port=port,check_version=False,launch_build=False)
    assert controller._is_standalone
    controller.communicate({'$type':'send_version'})
    print(json.dumps(dict(tdw=controller._tdw_version,unity=controller._unity_version)),flush=True)
    controller.communicate({'$type':'terminate'})
finally:
    if build.poll() is None:
        build.terminate()
        build.wait(timeout=10)
