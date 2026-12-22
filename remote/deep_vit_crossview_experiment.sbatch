#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/deep-vit-exp-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
out="$root/benchmark_sources/adaloop"
data="$root/benchmark_sources/teamcraft/runtime/visual_pair_manifest.json"
cfg="$root/benchmark_sources/teamcraft/teamcraft/tasks/task_build/configure"
tex="$root/benchmark_sources/teamcraft/teamcraft/env/mineflayer/node_modules/prismarine-viewer/public/textures/1.20.1/blocks"
reward="$root/benchmark_sources/teamcraft/runtime/receiver_margin_labels.json"

test "$(findmnt -T "$out" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$out" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240

export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$out/adaloop/qwen:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$out"

model_path="${1:-$(cat "$root/model_path.txt")}"
depths="${2:-1}"
steps="${3:-120}"
use_reward="${4:-0}"

extra=()
if [ "$use_reward" = "1" ]; then
  extra+=(--reward-manifest "$reward")
fi

"$root/venv/bin/python" -u deep_vit_crossview_experiment.py \
  "$model_path" "$data" "$cfg" "$tex" "$out/deep-vit-exp-$SLURM_JOB_ID.json" \
  --depths "$depths" --steps "$steps" "${extra[@]}"
