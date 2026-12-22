#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/combo-transfer-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
out="$root/benchmark_sources/adaloop"
combo="$root/benchmark_sources/combo/runtime/logged_rgb"
for path in "$out" "$combo" "$root/tmp"; do
    test "$(findmnt -T "$path" -n -o FSTYPE)" = ceph
done
test "$(df -PB1 "$out" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$out/.transfer-write-$SLURM_JOB_ID"
test -w "$out/.transfer-write-$SLURM_JOB_ID"
rm "$out/.transfer-write-$SLURM_JOB_ID"
df -h "$out" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$out/adaloop/qwen:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$out"
"$root/venv/bin/python" -u combo_adaloop_transfer_crop.py \
    "$(cat "$root/model_path.txt")" "$out/combo-transfer-$SLURM_JOB_ID" \
    --dataset "$combo/game_2-43419.jsonl" \
    --dataset "$combo/game_2-43427.jsonl" \
    --dataset "$combo/cook-43379.jsonl" \
    --checkpoint "$out/teamcraft-crop-exp-43230.pt" \
    --checkpoint "$out/teamcraft-crop-exp-43401.pt" \
    --checkpoint "$out/teamcraft-crop-exp-43403.pt" \
    --crop-size 64
df -h "$out" /
