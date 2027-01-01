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

## Tutorial

Two notebooks in `tutorial/` take one molecule from SMILES to model charges,
simulation and hydration free energy:

| Notebook | What it does |
|---|---|
| [`implicit_solvent.ipynb`](tutorial/implicit_solvent.ipynb) | GBSA-OBC2: vacuum and GBSA sampling in JAX, then BAR |
| [`explicit_solvent.ipynb`](tutorial/explicit_solvent.ipynb) | TIP3P water: λ-window decoupling with MBAR for AM1-BCC, then BAR for the change to model charges |

They need an NVIDIA GPU and the `gbsa` environment as the Jupyter kernel. To
register it with an existing Jupyter installation:

    conda activate gbsa
    python -m ipykernel install --user --name gbsa

The simulations are shorter than in the evaluation (500 frames, 500 steps apart,
instead of 1000 and 1000; 200 ps per λ-window), so the numbers differ somewhat
from `data/hydration_results.csv`. The AM1-BCC values there are from FreeSolv,
which used an older GAFF than the notebook.

## Contents

| Path | What |
|---|---|
| `tutorial/` | the two notebooks above |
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

| Model | File |
|---|---|
| implicit | `checkpoints/production/implicit_production.eqx`|
| explicit | `checkpoints/production/explicit_production.eqx` |

## Run

    sbatch slurm/train_implicit.slurm
    sbatch slurm/train_explicit.slurm
    sbatch --array=0-641 slurm/eval_implicit.slurm
    sbatch --array=0-128 --export=ALL,VALIDATE_SPLIT=test slurm/eval_explicit.slurm

Quick check of the sampler: `pytest gbsa_edition/test/test_vacuum_sampler.py`.

## Licence and data sources

| What | Terms |
|---|---|
| Code | MIT, see `LICENSE` |
| Production weights and our computed free energies and uncertainties | CC BY 4.0 |
| FreeSolv data: `SAMPL.csv`, and the FreeSolv molecules and experimental values in `split.csv`, `md_results_with_expt.csv` and `hydration_results.csv` | CC BY 4.0, from FreeSolv; reformatted here, with our train/validation/test split and results added |
| External set: `cleaned_new_data.csv`, and the `expt` values of the `external` rows in `hydration_results.csv` | From the ATB3.0 validation data (below). **Not covered by the licences above**; please cite the source |

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

The external set comes from the ATB3.0 validation data,
https://github.com/ATB-UQ/ATB3.0_validation_data, the supplementary data of
Stroet et al. (2018) below.

`gbsa_edition/jaxmd_backend/barostat.py` is adapted from OpenMM's Monte Carlo
barostat.

Please cite the data sources:

- D. L. Mobley and J. P. Guthrie, FreeSolv: a database of experimental and
  calculated hydration free energies, with input files. *J. Comput.-Aided Mol.
  Des.* **28**, 711-720 (2014). https://doi.org/10.1007/s10822-014-9747-x
- G. Duarte Ramos Matos et al., Approaches for calculating solvation free
  energies and enthalpies demonstrated with an update of the FreeSolv database.
  *J. Chem. Eng. Data* **62**, 1559-1569 (2017).
  https://doi.org/10.1021/acs.jced.7b00104
- M. Stroet et al., Automated Topology Builder version 3.0: prediction of
  solvation free enthalpies in water and hexane. *J. Chem. Theory Comput.*
  **14**, 5834-5845 (2018). https://doi.org/10.1021/acs.jctc.8b00768
- A. K. Malde et al., An Automated force field Topology Builder (ATB) and
  repository: version 1.0. *J. Chem. Theory Comput.* **7**, 4026-4037 (2011).
  https://doi.org/10.1021/ct200196m
