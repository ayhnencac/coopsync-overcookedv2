#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/qwen-partner-loop-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
cd "$root/benchmark_sources/adaloop"
test "$(findmnt -T . -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 . | awk 'NR==2 {print $4}')" -gt 10737418240
touch .probe-$SLURM_JOB_ID
rm .probe-$SLURM_JOB_ID
df -h . /
export TMPDIR="$root/tmp" HF_HOME="$root/hf" XDG_CACHE_HOME="$root/cache" CUDA_CACHE_PATH="$root/cache/cuda" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/benchmark_sources/adaloop/adaloop/qwen:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
timeout 540 "$root/venv/bin/python" qwen_partner_request_loop_smoke.py "$(cat "$root/model_path.txt")" \
  "$root/benchmark_sources/teamcraft/runtime"
df -h . /
