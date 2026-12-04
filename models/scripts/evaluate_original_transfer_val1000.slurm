#!/bin/bash
#SBATCH --job-name=hiwtr-original-val1000
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/lkh/workspace/CHTR
#SBATCH --output=/home/lkh/workspace/logs/%x-%j.out
#SBATCH --error=/home/lkh/workspace/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with gpu-sbatch --user_name lkh}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python
exec 9>/home/lkh/workspace/CHTR/data/.chtr_mmah_lmdb.lock
flock -s 9
srun --unbuffered "$PY" models/scripts/evaluate_original_transfer_val1000.py \
    --config models/configs/stroke_bridge_none.json \
    --device cuda:0 \
    --output models/runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1
