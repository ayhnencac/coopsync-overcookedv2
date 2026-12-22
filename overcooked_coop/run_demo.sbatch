#!/bin/bash
#SBATCH --job-name=ocv2_demo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/ocv2-demo-%j.log
#SBATCH --error=/home/hjh/interactive-ai-comm/logs/ocv2-demo-%j.err

set -euo pipefail
export TMPDIR=/home/hjh/interactive-ai-comm/tmp
export XDG_CACHE_HOME=/home/hjh/interactive-ai-comm/cache
export CUDA_HOME=/usr/local/cuda-12.8
NV_LIBS=$(ls -d /home/hjh/embodied-ai-envs/track1-campaign/.venv312/lib/python3.12/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH=${NV_LIBS}/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/home/hjh/interactive-ai-comm:${PYTHONPATH:-}
cd /home/hjh/interactive-ai-comm

export JAX_PLATFORM_NAME=cuda
/home/hjh/interactive-ai-comm/envs/ocv2/bin/python -m overcooked_coop.generate_demo --phase marl

/home/hjh/interactive-ai-comm/venv/bin/python -m overcooked_coop.generate_demo --phase vlm

/home/hjh/interactive-ai-comm/venv/bin/python -m overcooked_coop.generate_demo --phase render
