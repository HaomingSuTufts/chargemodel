#!/bin/bash
#SBATCH --job-name=train_explicit
#SBATCH --output=%x.%j.out
#SBATCH --open-mode=append
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --gres=gpu:4
#SBATCH --requeue
# Delta-learning in explicit water (TIP3P, PME). One-node version of the
# original two-group job. Resumes from the newest checkpoint, so resubmit
# until it reports completion. NPT sampling on CPUs, training on the GPUs.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
export EXPLICIT_DISABLE_SIR=1
export EXPLICIT_NUM_TRAIN_DEVICES=${EXPLICIT_NUM_TRAIN_DEVICES:-4}
export EXPLICIT_ACTOR_CPUS=${EXPLICIT_ACTOR_CPUS:-4}
export EXPLICIT_NUM_ACTORS=${EXPLICIT_NUM_ACTORS:-$((SLURM_CPUS_PER_TASK / EXPLICIT_ACTOR_CPUS))}
export RAY_TMPDIR="/tmp/ray_${USER}_${SLURM_JOB_ID}"; mkdir -p "$RAY_TMPDIR"
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
export JAX_COMPILATION_CACHE_DIR="$SLURM_SUBMIT_DIR/.jax_cache"
python -u gbsa_edition/explicit_solvent/train_test_real.py
