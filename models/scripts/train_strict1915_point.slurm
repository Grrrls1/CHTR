#!/bin/bash
#SBATCH --job-name=hiwtr-strict1915-point
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/home/lkh/workspace/CHTR
#SBATCH --output=/home/lkh/workspace/logs/%x-%j.out
#SBATCH --error=/home/lkh/workspace/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through gpu-sbatch --user_name lkh}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
RUN=/home/lkh/workspace/CHTR/models/runs/strict1915_quality/run_20261201_point_v1
PY=/home/lkh/workspace/CHTR/third_party/StrokeExtraction/.venv/bin/python
[[ ! -e "$RUN/train" ]] || { echo 'Training output already exists; use an explicit resume job.' >&2; exit 2; }
exec 9>/home/lkh/workspace/CHTR/data/.chtr_mmah_lmdb_1915.lock
flock -s 9
srun "$PY" models/scripts/check_environment.py --require-cuda --require-torchvision --device cuda:0 --output-json "$RUN/gpu_environment.json"
srun --unbuffered "$PY" models/scripts/strict1915_point_experiment.py --mode audit --config "$RUN/config.json" --device cuda:0 --output "$RUN/gpu_smoke.json"
srun --unbuffered "$PY" models/scripts/strict1915_point_experiment.py --mode train --config "$RUN/config.json" --device cuda:0
srun --unbuffered "$PY" models/scripts/strict1915_point_experiment.py --mode evaluate --config "$RUN/config.json" --device cuda:0
