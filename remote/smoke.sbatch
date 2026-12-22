#!/bin/bash
#SBATCH --job-name=iai-comm-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/slurm-%j.log
set -euo pipefail
ROOT=/home/hjh/interactive-ai-comm
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" HF_HOME="$ROOT/hf"
export PIP_CACHE_DIR="$ROOT/cache/pip" TORCH_HOME="$ROOT/cache/torch" TRITON_CACHE_DIR="$ROOT/cache/triton"
export CUDA_CACHE_PATH="$ROOT/cache/cuda" PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
[[ $(findmnt -T "$ROOT" -n -o FSTYPE) == ceph ]]
findmnt -T "$ROOT" -o TARGET,SOURCE,FSTYPE
hostname; df -h "$ROOT" / /tmp
printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
GPU_PIDS=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$GPU_PIDS" ]]; then
  printf 'Allocated GPU has existing compute processes; stopping without modifying them: %s\n' "$GPU_PIDS"
  exit 2
fi
# Bounded monitor (~90 samples maximum under the Slurm wall limit).
(for ((i=0;i<90;i++)); do date -Is; df -k "$ROOT" / /tmp; sleep 30; done) > "$ROOT/logs/storage-$SLURM_JOB_ID.log" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
PY="$ROOT/venv/bin/python"
"$PY" - <<'PY'
import torch,os,json
assert torch.cuda.device_count()==1
p='/home/hjh/interactive-ai-comm';s=os.statvfs(p)
assert s.f_bavail*s.f_frsize>20*1024**3
f=p+'/.node-writecheck';open(f,'w').write('ok');os.unlink(f)
free,total=torch.cuda.mem_get_info()
assert total-free<2*1024**3, 'Assigned GPU appears in use; do not disturb other processes'
print(json.dumps({'gpu':torch.cuda.get_device_name(),'free':free,'total':total,'storage':'verified ceph','job':os.environ['SLURM_JOB_ID']}),flush=True)
PY
cd "$ROOT/src"
"$PY" pilot.py generate --root "$ROOT/outputs/pilot"
OUT="$ROOT/outputs/smoke-$SLURM_JOB_ID"
# Job's 45-minute wall limit includes loading, preflight and inference.
timeout 2400 "$PY" local_inference.py --model-path "$(cat "$ROOT/model_path.txt")" --root "$ROOT/outputs/pilot" --output "$OUT" --max-seconds 2200
"$PY" analyze.py --root "$ROOT/outputs/pilot" --run "$OUT" > "$OUT/summary.log"
df -h "$ROOT" / /tmp
printf 'RUN_COMPLETE=%s\n' "$OUT"
