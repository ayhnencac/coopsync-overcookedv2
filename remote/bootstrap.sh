#!/bin/bash
set -euo pipefail
ROOT=/home/hjh/interactive-ai-comm
[[ $(findmnt -T "$ROOT" -n -o FSTYPE) == ceph ]]
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" PIP_CACHE_DIR="$ROOT/cache/pip" HF_HOME="$ROOT/hf" HF_HUB_DISABLE_XET=1
export PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$ROOT/logs"
python3 - "$ROOT" <<'PY'
import os,sys
p=sys.argv[1];v=os.statvfs(p)
assert v.f_bavail*v.f_frsize>30*1024**3,'Need 30 GiB free'
t=p+'/.writecheck';open(t,'w').write('ok');os.unlink(t)
print('Persistent Ceph storage and write check passed',flush=True)
PY
BASE=/home/hjh/embodied-ai-envs/track1-campaign/.venv312
if [[ ! -e "$ROOT/venv/bin/python" ]]; then "$BASE/bin/python" -m venv "$ROOT/venv"; fi
printf '%s\n' "$BASE/lib/python3.12/site-packages" > "$ROOT/venv/lib/python3.12/site-packages/reuse_torch.pth"
"$ROOT/venv/bin/python" -m pip install --no-compile --index-url https://mirrors.aliyun.com/pypi/simple 'transformers==4.57.1' 'huggingface_hub<1.0' 'accelerate>=0.26,<2' > "$ROOT/logs/install.log" 2>&1
"$ROOT/venv/bin/python" -c 'from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor; import torch; print(torch.__version__)'
touch "$ROOT/environment_ready"
curl -L --fail --max-time 30 --silent --show-error 'https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-VL-3B-Instruct/repo/files?Revision=master&Recursive=true' -o "$ROOT/tmp/modelscope-files.json"
python3 "$ROOT/src/fetch_model.py"
