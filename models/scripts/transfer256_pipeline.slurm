#!/bin/bash
#SBATCH --job-name=hiwtr-transfer256
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --chdir=/home/lkh/workspace/CHTR
#SBATCH --output=/home/lkh/workspace/logs/%x-%j.out
#SBATCH --error=/home/lkh/workspace/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with gpu-sbatch --user_name lkh}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
MODE=${1:?audit or train}
case "$MODE" in audit|train) ;; *) exit 2 ;; esac
PY=/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python
exec 9>/home/lkh/workspace/CHTR/data/.chtr_mmah_lmdb.lock
flock -s 9
# A stage resumes from its committed checkpoint after the Slurm time limit.
# The old checkpoints and all completed stages remain untouched.
trap 'scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
srun --unbuffered "$PY" models/scripts/transfer256_pipeline.py --mode "$MODE" &
PIPELINE_PID=$!
wait "$PIPELINE_PID"
