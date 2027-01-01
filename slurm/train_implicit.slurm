#!/bin/bash
#SBATCH --job-name=train_implicit
#SBATCH --output=%x.%j.out
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=400G
#SBATCH --gres=gpu:1
# Delta-learning against FreeSolv in implicit solvent (GAFF 2.11 + OBC2).
# MD runs on CPUs through Ray actors; the model trains on the GPU.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
ACTORS=$((SLURM_CPUS_PER_TASK - 8)); [ "$ACTORS" -ge 1 ] || ACTORS=1
export IMPLICIT_NUM_ACTORS=${IMPLICIT_NUM_ACTORS:-$ACTORS}
export RAY_TMPDIR="/tmp/ray_${USER}_${SLURM_JOB_ID}"; mkdir -p "$RAY_TMPDIR"
export RAY_ADDRESS="$(hostname --ip-address | awk '{print $1}'):6379"
ray start --head --port=6379 --temp-dir="$RAY_TMPDIR" --include-dashboard=false \
    --num-cpus "$SLURM_CPUS_PER_TASK" --num-gpus 0 \
    --resources="{\"sampler\": $SLURM_CPUS_PER_TASK}"
trap 'ray stop' EXIT
python -u gbsa_edition/delta_train.py
