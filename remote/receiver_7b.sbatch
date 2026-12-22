#!/bin/bash
#SBATCH --job-name=iai-receiver-7b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/receiver-7b-%j.log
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
model=root/'models/Qwen2.5-VL-7B-Instruct'
assert (model/'verified.json').exists()
assert model.is_relative_to(root)
assert (model/'config.json').is_file() and len(list(model.glob('*.safetensors')))>0
print(json.dumps({'job':os.environ['SLURM_JOB_ID'],'gpu':torch.cuda.get_device_name(),'gpu_free_bytes':free,'persistent_free_bytes':v.f_bavail*v.f_frsize}),flush=True)
PY
(for ((i=0;i<30;i++)); do date -Is; df -k "$ROOT" / /tmp; sleep 30; done) > "$ROOT/logs/selector-storage-$SLURM_JOB_ID.log" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
cd "$SLURM_SUBMIT_DIR"
sha256sum -c source.sha256
OUT="$ROOT/outputs/receiver-7b-$SLURM_JOB_ID"
timeout 850 "$PY" -m selector.followup --output "$OUT" --model-path "$ROOT/models/Qwen2.5-VL-7B-Instruct" --model-name Qwen/Qwen2.5-VL-7B-Instruct --data "$ROOT/outputs/selector-40800/data" --training "$ROOT/outputs/selector-40800/training"
df -h "$ROOT" / /tmp
printf 'PIPELINE_COMPLETE=%s\n' "$OUT"
