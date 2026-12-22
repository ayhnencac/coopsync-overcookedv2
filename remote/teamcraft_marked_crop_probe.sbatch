#!/bin/bash
#SBATCH --time=00:15:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/teamcraft/runtime/marked-crop-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
runtime="$root/benchmark_sources/teamcraft/runtime"
test "$(findmnt -T "$runtime" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$runtime" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$runtime/.write-probe-$SLURM_JOB_ID" && rm "$runtime/.write-probe-$SLURM_JOB_ID"
df -h "$runtime" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
model="$(cat "$root/model_path.txt")"
extra=()
if [ "${TEAMCRAFT_RECEIVER_MODEL:-3b}" = 7b ]; then
  model="$root/models/Qwen2.5-VL-7B-Instruct"
  extra+=(--crop-only)
fi
"$root/venv/bin/python" -u "$runtime/teamcraft_marked_crop_probe.py" \
  "$model" "$runtime/output-43149/visual_pairs.json" \
  "$runtime/marked-crop-$SLURM_JOB_ID.jsonl" "${extra[@]}"
df -h "$runtime" /
