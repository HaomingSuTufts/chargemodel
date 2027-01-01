# GNN charge model for hydration free energies

A graph network predicts a correction δq to AM1-BCC partial charges and is
trained against experimental hydration free energies (FreeSolv) by
differentiating through BAR. This repository has the code, split, data and final
weights for the implicit-solvent and explicit-solvent models.

## Setup

    conda env create -f environment.yml    # creates the env "gbsa"

The environment file is an export of the env as of 2026-12-31 (Linux, CUDA 12),
which the evaluation was run with. Older runs may have used earlier package versions. Run everything from the repository root. Job scripts name no
partition or account: add them to the `sbatch` call.

## Contents

| Path | What |
|---|---|
| `gbsa_edition/delta_train.py` | implicit training |
| `gbsa_edition/explicit_solvent/train_test_real.py` | explicit training |
| `gbsa_edition/jaxmd_backend/` | JAX energies and MD samplers (implicit) |
| `gbsa_edition/explicit_solvent/mm.py` | OpenMM NPT sampler (explicit) |
| `gbsa_edition/models/` | the graph network |
| `gbsa_edition/evaluate/evaluate_implicit_uncertainty.py` | implicit evaluation, OBC2 and GBn2 |
| `gbsa_edition/explicit_solvent/validate_full_md_single_molecule.py` | explicit evaluation |
| `gbsa_edition/data/split.csv` | shared train/validation/test split |
| `data/md_results_with_expt.csv` | AM1-BCC explicit-solvent MD results used as the explicit baseline |
| `gbsa_edition/data/cleaned_new_data.csv` | external set: 109 molecules whose 2D structure, ignoring stereochemistry, does not occur in FreeSolv (`expt` in kJ/mol) |

## Results table

`data/hydration_results.csv`: one row per molecule, 642 FreeSolv plus the 109
external molecules. All free energies are hydration free energies in kcal/mol;
each `_std` column is the sampling uncertainty of the column before it.

| Column | Meaning |
|---|---|
| `smiles` | molecule |
| `set` | `train`, `val`, `test` (FreeSolv split) or `external` |
| `expt` | experimental value |
| `implicit_am1bcc`, `implicit_model` | GBSA-OBC2, AM1-BCC charges / model charges |
| `gbn2_am1bcc`, `gbn2_model` | GBSA-Neck2 with the same weights; empty for the external set (not run) |
| `gbn2_supported` | `False` if the molecule has elements other than H, C, N, O, S, for which GBn2 values are unreliable |
| `explicit_am1bcc`, `explicit_model` | explicit water, AM1-BCC charges / model charges |

## Weights

| Model | File | Network |
|---|---|---|
| implicit | `checkpoints/production/implicit_production.eqx` (training epoch 270) | 5 layers, hidden 256 |
| explicit | `checkpoints/production/explicit_production.eqx` (training epoch 133) | 3 layers, hidden 128 |

## Run

    sbatch slurm/train_implicit.slurm
    sbatch slurm/train_explicit.slurm
    sbatch --array=0-641 slurm/eval_implicit.slurm
    sbatch --array=0-128 --export=ALL,VALIDATE_SPLIT=test slurm/eval_explicit.slurm

Quick check of the sampler: `pytest gbsa_edition/test/test_vacuum_sampler.py`.

## What reproduces, and what does not

- Evaluation with the shipped weights reproduces results up to MD sampling noise.
- The shipped implicit weights were trained before a bug fix in the vacuum
  sampler (it sampled the solvated potential). The code here has the fix, so
  retraining follows the same workflow but does not give identical weights.
- The current defaults in `gbsa_edition/config.py` (5000 frames, 1 ps apart) may
  differ from the settings of the run that produced the implicit production weights.
- Differences from the code used for the original runs: implicit training reads
  `split.csv` (the original drew a random split) and has size overrides
  (`IMPLICIT_*`); the explicit evaluation can build the data for a single
  molecule; the implicit trainer initialises the optimizer on array leaves only,
  as current JAX requires. Retraining writes to `checkpoints/*retrain*`, not over the shipped weights.
