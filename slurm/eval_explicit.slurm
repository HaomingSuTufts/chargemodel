#!/bin/bash
#SBATCH --job-name=eval_explicit
#SBATCH --output=eval_explicit.%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
# Independent two-state BAR in explicit water for one molecule of a split:
#   sbatch --array=0-128 --export=ALL,VALIDATE_SPLIT=test slurm/eval_explicit.slurm
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
export VALIDATE_MOL_INDEX=${SLURM_ARRAY_TASK_ID:-0}
python -u gbsa_edition/explicit_solvent/validate_full_md_single_molecule.py
