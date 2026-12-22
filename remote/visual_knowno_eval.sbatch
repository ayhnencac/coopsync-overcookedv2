#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/visual-knowno-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
out="$root/benchmark_sources/adaloop"
data="$root/benchmark_sources/teamcraft/runtime/visual_pair_manifest.json"
cfg="$root/benchmark_sources/teamcraft/teamcraft/tasks/task_build/configure"
tex="$root/benchmark_sources/teamcraft/teamcraft/env/mineflayer/node_modules/prismarine-viewer/public/textures/1.20.1/blocks"
model="$root/models/Qwen2.5-VL-7B-Instruct"

test "$(findmnt -T "$out" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$out" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240

export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$out"

"$root/venv/bin/python" -u visual_knowno_eval.py \
  "$model" "$data" "$cfg" "$tex" "$out/visual-knowno-$SLURM_JOB_ID.json"
