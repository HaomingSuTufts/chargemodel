# Sourced by every job script. Submit the scripts from the reproduce/ folder.
source ~/.bashrc
set +u; conda activate "${CONDA_ENV:-gbsa}"; set -u
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/gbsa_edition${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
