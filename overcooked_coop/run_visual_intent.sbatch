#!/bin/bash
#SBATCH --job-name=ocv2-vis
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/ocv2-vis-%j.log

set -euo pipefail
export TMPDIR=/home/hjh/interactive-ai-comm/tmp
export XDG_CACHE_HOME=/home/hjh/interactive-ai-comm/cache
export CUDA_HOME=/usr/local/cuda-12.8
NV_LIBS=$(ls -d /home/hjh/embodied-ai-envs/track1-campaign/.venv312/lib/python3.12/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH=${NV_LIBS}/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/home/hjh/interactive-ai-comm:${PYTHONPATH:-}

LAYOUT=$1
/home/hjh/interactive-ai-comm/envs/ocv2/bin/python -m overcooked_coop.collect_rollouts --layout "$LAYOUT"
/home/hjh/interactive-ai-comm/venv/bin/python -m overcooked_coop.train_visual_intent --layout "$LAYOUT"
