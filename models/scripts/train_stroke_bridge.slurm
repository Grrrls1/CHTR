#!/bin/bash
#SBATCH --job-name=hiwtr-stroke-bridge
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/home/lkh/workspace/CHTR
#SBATCH --output=/home/lkh/workspace/logs/%x-%j.out
#SBATCH --error=/home/lkh/workspace/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with gpu-sbatch --user_name lkh}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
VARIANT=${1:-token_spatial}
ACTION=${2:-audit}
case "$VARIANT" in none|token|token_spatial) ;; *) echo 'Unknown bridge variant' >&2; exit 2 ;; esac
case "$ACTION" in audit|train) ;; *) echo 'Action must be audit or train' >&2; exit 2 ;; esac
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python
CONFIG="models/configs/stroke_bridge_${VARIANT}.json"
AUDIT="/home/lkh/workspace/logs/hiwtr-bridge-${VARIANT}-${SLURM_JOB_ID}-audit.json"
exec 9>/home/lkh/workspace/CHTR/data/.chtr_mmah_lmdb.lock
flock -s 9
srun --unbuffered "$PY" models/scripts/stroke_bridge_experiment.py --config "$CONFIG" --mode audit --device cuda:0 --output "$AUDIT"
if [[ "$ACTION" == train ]]; then
    srun --unbuffered "$PY" models/scripts/stroke_bridge_experiment.py --config "$CONFIG" --mode train --device cuda:0
fi
