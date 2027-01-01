#!/bin/bash
#SBATCH --job-name=eval_implicit
#SBATCH --output=eval_implicit.%A_%a.out
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
# One array task = one molecule; OBC2 and GBn2 hydration free energies.
#   sbatch --array=0-641 slurm/eval_implicit.slurm                  # FreeSolv
#   sbatch --array=0-108 --export=ALL,DATASET=new slurm/eval_implicit.slurm
# then: python gbsa_edition/evaluate/evaluate_implicit_uncertainty.py --aggregate
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
DATASET=${DATASET:-freesolv}
EXTRA=""; [ "$DATASET" = freesolv ] && EXTRA=--gbn2
python -u gbsa_edition/evaluate/evaluate_implicit_uncertainty.py \
    --dataset "$DATASET" --index "${SLURM_ARRAY_TASK_ID:-0}" $EXTRA
