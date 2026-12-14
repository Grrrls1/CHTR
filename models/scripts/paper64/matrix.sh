#!/bin/bash
set -euo pipefail
seeds=(17 29 43)
exec models/scripts/paper64/cpu.sh train.py "${seeds[$SLURM_ARRAY_TASK_ID]}"
