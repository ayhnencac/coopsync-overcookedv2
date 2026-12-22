#!/bin/bash
#SBATCH --time=00:08:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/partner-pilot-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
cd "$root/benchmark_sources/adaloop"
test "$(findmnt -T . -n -o FSTYPE)" = ceph
test "$(df -PB1 . | awk 'NR==2 {print $4}')" -gt 10737418240
touch .write-probe-$SLURM_JOB_ID
rm .write-probe-$SLURM_JOB_ID
df -h . /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME"
"$root/venv/bin/python" partner_visual_loop_train.py \
  "$root/benchmark_sources/combo/runtime/datasets/joint_game_seed3299355.jsonl" \
  "$root/benchmark_sources/combo/runtime/datasets/joint_game_seed2602065.jsonl"
"$root/venv/bin/python" partner_visual_loop_train.py \
  "$root/benchmark_sources/combo/runtime/datasets/joint_game_seed2602065.jsonl" \
  "$root/benchmark_sources/combo/runtime/datasets/joint_game_seed3299355.jsonl"
df -h . /
