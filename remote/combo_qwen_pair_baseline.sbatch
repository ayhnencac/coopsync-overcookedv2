#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/combo/runtime/qwen-pair-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
runtime="$root/benchmark_sources/combo/runtime"
test "$(findmnt -T "$runtime" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$runtime" | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$runtime/.write-probe-$SLURM_JOB_ID"
rm "$runtime/.write-probe-$SLURM_JOB_ID"
df -h "$runtime" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
"$root/venv/bin/python" "$runtime/combo_qwen_pair_baseline.py" \
  "$(cat "$root/model_path.txt")" \
  "$runtime/datasets/joint_game_seed${1:-2602065}.jsonl" \
  "$runtime/qwen-pair-$SLURM_JOB_ID.jsonl" --max-steps 5
df -h "$runtime" /
