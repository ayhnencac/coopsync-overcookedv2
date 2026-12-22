#!/bin/bash
#SBATCH --job-name=iai-pointer-chain-labelnoise-loop
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/pointer-chain-labelnoise-%j.log
set -euo pipefail
ROOT=/home/hjh/interactive-ai-comm
# Require the actual persistent mount before creating or loading large payloads.
[[ $(findmnt -T "$ROOT" -n -o FSTYPE) == ceph ]]
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" HF_HOME="$ROOT/hf"
export PIP_CACHE_DIR="$ROOT/cache/pip" TORCH_HOME="$ROOT/cache/torch" TRITON_CACHE_DIR="$ROOT/cache/triton"
export CUDA_CACHE_PATH="$ROOT/cache/cuda" PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
PY="$ROOT/venv/bin/python"
findmnt -T "$ROOT" -o TARGET,SOURCE,FSTYPE
hostname; df -h "$ROOT" / /tmp
GPU_PIDS=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$GPU_PIDS" ]] || { echo 'Assigned GPU has existing compute processes; stopping without modifying them'; exit 2; }
"$PY" - <<'PY'
import os,torch,json
from pathlib import Path
root=Path('/home/hjh/interactive-ai-comm');v=os.statvfs(root)
assert v.f_bavail*v.f_frsize>20*1024**3,'Persistent storage capacity insufficient'
f=root/('.writecheck-'+os.environ['SLURM_JOB_ID']);f.write_text('ok');f.unlink()
assert torch.cuda.device_count()==1
free,total=torch.cuda.mem_get_info();assert total-free<2*1024**3,'GPU already occupied'
print(json.dumps({'job':os.environ['SLURM_JOB_ID'],'gpu':torch.cuda.get_device_name(),'gpu_free_bytes':free,'persistent_free_bytes':v.f_bavail*v.f_frsize}),flush=True)
PY
(for ((i=0;i<90;i++)); do date -Is; df -k "$ROOT" / /tmp; sleep 30; done) > "$ROOT/logs/pointer-chain-labelnoise-storage-$SLURM_JOB_ID.log" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
cd "$SLURM_SUBMIT_DIR"
for LEVEL in 0.90 0.99; do
  OUT="$ROOT/outputs/pointer-chain-labelnoise-${SLURM_JOB_ID}-${LEVEL}"
  "$PY" train_visual_pointer_chain_loop.py --output "$OUT" --seeds 281 282 283 --steps 4000 --batch 64 --noise 0.05 --aux 0.2 --deep-supervision 0 --attention-label-noise "$LEVEL"
done
