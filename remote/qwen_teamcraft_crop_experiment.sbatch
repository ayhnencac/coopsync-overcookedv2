#!/bin/bash
#SBATCH --time=00:25:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/teamcraft-crop-exp-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
out="$root/benchmark_sources/adaloop"
data="$root/benchmark_sources/teamcraft/runtime/visual_pair_manifest.json"
reward="$root/benchmark_sources/teamcraft/runtime/receiver_margin_labels.json"
test "$(findmnt -T "$out" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$data" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$out" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$out/.write-probe-$SLURM_JOB_ID" && rm "$out/.write-probe-$SLURM_JOB_ID"
df -h "$out" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$out/adaloop/qwen:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$out"
extra=()
if [ "${2:-standard}" = pairbase ]; then
  extra+=(--pair-training)
elif [ "${2:-standard}" = contrastive ]; then
  extra+=(--pair-training --contrastive-weight 0.5)
elif [ "${2:-standard}" = spatial_pair ]; then
  extra+=(--pair-training --spatial-head)
elif [ "${2:-standard}" = reward_pair ]; then
  test "$(findmnt -T "$reward" -n -o FSTYPE)" = ceph
  extra+=(--pair-training --reward-manifest "$reward")
elif [ "${2:-standard}" = reward_spatial ]; then
  test "$(findmnt -T "$reward" -n -o FSTYPE)" = ceph
  extra+=(--pair-training --spatial-head --reward-manifest "$reward")
elif [ "${2:-standard}" = reward_spatial_contrastive ]; then
  test "$(findmnt -T "$reward" -n -o FSTYPE)" = ceph
  extra+=(--pair-training --spatial-head --reward-manifest "$reward" --contrastive-weight 0.5)
fi
"$root/venv/bin/python" -u qwen_teamcraft_crop_experiment.py \
  "$(cat "$root/model_path.txt")" "$data" "$out/teamcraft-crop-exp-$SLURM_JOB_ID.pt" \
  --steps "${3:-60}" --depths "$1" --holdout-seed 88 "${extra[@]}"
df -h "$out" /
