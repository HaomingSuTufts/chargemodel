# evaluate/evaluate_implicit_uncertainty.py
# Implicit-solvent (GBSA) hydration free energies with the trained charge model,
# ONE molecule per call (one SLURM array task each), with the same sampling-
# uncertainty analysis as the explicit-solvent validation
# (explicit_solvent/validate_full_md_single_molecule.py, via bar_uncertainty.py).
#
# The free-energy calculation itself is evaluate_stat.py's:
#   state A = vacuum, AM1-BCC charges   -- a VacuumNVTSampler run (JAX MD),
#             fresh for every task, never a cache
#   state B = GBSA, charges q           -- a GBSANVTSampler run (JAX MD)
# but with sampling length matched to the explicit-solvent evaluation
# (validate_full_md_single_molecule.py / train_test_real.py): per state,
# 5000 warmup steps then 1000 frames 1000 steps apart at 2 fs = 2 ns. (The
# MolDataset build's own vacuum sampler hard-codes thin=50/warmup=2000, so it
# is only used here for the system parameters and one starting frame.)
#   ΔG_hyd(q) = BAR(A -> B), computed once for q = AM1-BCC + δq (predicted) and
#   once for q = AM1-BCC.
# For each of the two BARs this adds: statistical inefficiency of both work
# series, BayesBAR posterior std on decorrelated frames (primary error bar),
# BayesBAR asymptotic std, and a circular block bootstrap. Per-frame reduced
# work values go to bar_work.npz so all of it can be recomputed without MD.
#
# Datasets (--dataset):
#   freesolv  gbsa_edition/data/SAMPL.csv (642), split column from the shared
#             implicit/explicit split gbsa_edition/data/split.csv
#   new       gbsa_edition/data/cleaned_new_data.csv (109), split "new": the
#             external set, molecules not in FreeSolv. Its `expt` column is in
#             kJ/mol, NOT kcal/mol -- converted on read.
#
# Usage (one molecule):
#   python gbsa_edition/evaluate/evaluate_implicit_uncertainty.py --dataset freesolv --index 0
# Aggregate every finished molecule of both datasets:
#   python gbsa_edition/evaluate/evaluate_implicit_uncertainty.py --aggregate
# SLURM array: slurm/eval_implicit.slurm
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))  # .../evaluate
_gbsa = os.path.dirname(_here)  # .../gbsa_edition
REPO = os.path.dirname(_gbsa)
sys.path.insert(0, _gbsa)
sys.path.insert(0, REPO)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from bar_uncertainty import bar_uncertainty
from config import ExperimentConfig
from dataset import MolDataset
from fun_bayes_bar import bar_from_z_jax
from jaxmd_backend.energy import (
    build_U_components_from_params,
    build_U_vacuum_components_from_params,
)
from jaxmd_backend.sampler import GBSANVTSampler, VacuumNVTSampler
from models.models import ChargeGNNV2

BOLTZMANN = 0.0083144621  # kJ/(mol*K)
kJ_to_kcal = 0.23900573614
T = 298.15

DATASETS = {
    "freesolv": os.path.join(REPO, "gbsa_edition/data/SAMPL.csv"),
    "new": os.path.join(REPO, "gbsa_edition/data/cleaned_new_data.csv"),
}
# Factor taking each dataset's `expt` column to kcal/mol.
EXPT_TO_KCAL = {"freesolv": 1.0, "new": 0.23900573614}
SPLIT_CSV = os.path.join(REPO, "gbsa_edition/data/split.csv")
# The implicit model every other evaluation script uses; trained (Nov 30 -
# Dec 2 2025) on the train/val caches split.csv was recovered from.
CHECKPOINT = os.path.join(REPO, "checkpoints/production/implicit_production.eqx")
OUT_DIR = os.path.join(REPO, "gbsa_edition/results/implicit_uncertainty_epoch270")
# Matched to the explicit-solvent evaluation (EXPLICIT_NUM_WATER_SAMPLES /
# EXPLICIT_THIN / EXPLICIT_WARMUP_STEPS defaults, TIMESTEP_FS = 2.0).
N_SAMPLES = 1000
THIN = 1000
WARMUP_STEPS = 5000
TIMESTEP_FS = 2.0


def load_model(path: str) -> ChargeGNNV2:
    model = ChargeGNNV2(
        num_layers=5, node_dim=100, edge_dim=32, hidden_dim=256, out_dim=1,
        key=jax.random.PRNGKey(0),
    )
    ap, sp = eqx.partition(model, eqx.is_array)
    model = eqx.combine(jax.tree.map(lambda x: x.astype(jnp.float32), ap), sp)
    return eqx.tree_deserialise_leaves(path, model)


def sampler_cfg(seed: int):
    cfg = ExperimentConfig().sampler
    cfg.n_samples, cfg.thin, cfg.warmup_steps = N_SAMPLES, THIN, WARMUP_STEPS
    cfg.timestep_fs, cfg.temperature_K, cfg.seed = TIMESTEP_FS, T, seed
    return cfg


def sample_vacuum(params, init_pos, seed: int) -> jnp.ndarray:
    return VacuumNVTSampler(params, init_pos, cfg=sampler_cfg(seed)).sample()


def sample_gbsa(params, charges, init_pos, seed: int) -> jnp.ndarray:
    sampler = GBSANVTSampler(params=params, init_positions_nm=init_pos, cfg=sampler_cfg(seed))
    sampler.set_charges(charges)
    return sampler.sample()


def reduced_work(params, vacuum_coords, gbsa_coords, charges):
    """zA = u_B(x^A) - u_A(x^A), zB = u_A(x^B) - u_B(x^B), as evaluate_stat.py's
    compute_hydration_free_energy (A = vacuum with the params' own charges,
    B = GBSA with `charges`)."""
    gb = copy.deepcopy(params)
    gb = gb._replace(nonbonded=gb.nonbonded._replace(q=charges),
                     gbsa=gb.gbsa._replace(q=charges))
    U_A = build_U_vacuum_components_from_params(params)
    U_B = build_U_components_from_params(gb)
    beta = 1.0 / (BOLTZMANN * T)
    ev = lambda U, X: jax.vmap(lambda x: U(x).total)(X)  # noqa: E731
    zA = beta * (ev(U_B, vacuum_coords) - ev(U_A, vacuum_coords))
    zB = beta * (ev(U_A, gbsa_coords) - ev(U_B, gbsa_coords))
    return zA, zB, beta


def sample_and_bar(tag, params, vacuum_coords, init_pos, charges, mol_dir, seed):
    """GBSA sampling + classic BAR (float32, as training/evaluate_stat.py)."""
    coords = sample_gbsa(params, charges, init_pos, seed)
    zA, zB, beta = reduced_work(params, vacuum_coords, coords, charges)
    dG_kcal = float(bar_from_z_jax(zA, zB)) / beta * kJ_to_kcal
    zA_np, zB_np = np.asarray(zA, np.float64), np.asarray(zB, np.float64)
    np.savez(os.path.join(mol_dir, f"bar_work_{tag}.npz"), zA=zA_np, zB=zB_np, beta=beta)
    return dG_kcal, zA_np, zB_np, beta


def uncertainty(tag, dG_kcal, zA_np, zB_np, beta) -> dict:
    """Needs jax_enable_x64 (bayesmbar solves in float64) -- call only after
    all sampling is done."""
    unc = bar_uncertainty(zA_np, zB_np)
    kT = kJ_to_kcal / beta  # 1 kT in kcal/mol
    return {
        f"dG_{tag}_kcal_mol": dG_kcal,
        f"dG_{tag}_std_kcal_mol": unc["df_std_posterior_decorrelated"] * kT,
        f"dG_{tag}_std_asymptotic_kcal_mol": unc["df_std_asymptotic_decorrelated"] * kT,
        f"dG_{tag}_std_block_bootstrap_kcal_mol": unc["df_std_block_bootstrap"] * kT,
        f"dG_{tag}_bayesbar_mean_decorrelated_kcal_mol": unc["df_bayesbar_mean_decorrelated"] * kT,
        f"{tag}_stat_inefficiency_vacuum": unc["g_A"],
        f"{tag}_stat_inefficiency_gbsa": unc["g_B"],
        f"{tag}_n_eff_vacuum": unc["n_eff_A"],
        f"{tag}_n_eff_gbsa": unc["n_eff_B"],
        f"{tag}_bootstrap_block_size": unc["bootstrap_block_size"],
    }


def run_one(dataset: str, index: int, checkpoint: str, out_dir: str, gbn2: bool = False) -> int:
    df = pd.read_csv(DATASETS[dataset])
    row = df.iloc[index]
    smi, expt = str(row["smiles"]).strip(), float(row["expt"]) * EXPT_TO_KCAL[dataset]
    if dataset == "freesolv":
        split = pd.read_csv(SPLIT_CSV).set_index("smiles")["split"].get(smi)
        if split is None:
            raise SystemExit(f"{smi} not in {SPLIT_CSV}")
    else:
        split = "new"
    mol_dir = os.path.join(out_dir, f"{dataset}_{index}")
    os.makedirs(mol_dir, exist_ok=True)
    print(f"[{dataset}[{index}]] {smi}  split={split}  expt={expt:+.3f} kcal/mol")

    # num_vacuum_samples=1: only the parameters, graph and a starting frame
    # come from the dataset build; the vacuum ensemble is sampled below.
    ds = MolDataset([smi], [expt], use_fp=False, build_static=True,
                    unit_targets="kcal/mol", num_vacuum_samples=1)
    if len(ds) == 0:
        raise SystemExit(f"static build skipped {smi}")
    rec = ds[0]
    params = rec.meta["system_params"]
    am1bcc = jnp.asarray(rec.meta["vacuum_charges"], dtype=jnp.float32)
    init_pos = np.asarray(rec.meta["vacuum_samples"][0])
    # Independent, reproducible seeds per molecule and per state.
    base = 1_000_003 * (0 if dataset == "freesolv" else 1) + 1009 * index
    vacuum_coords = sample_vacuum(params, init_pos, seed=base + 1)
    np.save(os.path.join(mol_dir, "vacuum_coords.npy"), np.asarray(vacuum_coords, np.float32))

    model = load_model(checkpoint)
    dq = jnp.asarray(model(rec.graph).nodes.ravel(), dtype=jnp.float32)
    pred = dq + am1bcc

    work = {
        "am1bcc": sample_and_bar("am1bcc", params, vacuum_coords, init_pos, am1bcc, mol_dir, base + 2),
        "pred": sample_and_bar("pred", params, vacuum_coords, init_pos, pred, mol_dir, base + 3),
    }
    # A GBn2 failure must not lose the OBC2 result; it is recorded instead.
    gbn2_error = ""
    if gbn2:
        try:
            work.update(gbn2_legs(smi, vacuum_coords,
                                  {"am1bcc": am1bcc, "pred": pred}, mol_dir))
        except Exception as exc:  # noqa: BLE001
            gbn2_error = repr(exc)
            print(f"GBn2 failed: {gbn2_error}")
    # float64 only now, after every float32 sampling/energy evaluation.
    jax.config.update("jax_enable_x64", True)
    res_am1 = uncertainty("am1bcc", *work["am1bcc"])
    res_pred = uncertainty("pred", *work["pred"])

    summary = {
        "smiles": smi, "dataset": dataset, "index": index, "split": split,
        "checkpoint": checkpoint, "expt_dG_hyd_kcal_mol": expt,
        "expt_units_fixed": True,
        "n_samples": N_SAMPLES, "thin": THIN, "warmup_steps": WARMUP_STEPS,
        "timestep_fs": TIMESTEP_FS,
        "delta_q_max_abs": float(jnp.max(jnp.abs(dq))),
        "predicted_charges": [float(x) for x in pred],
        "am1bcc_charges": [float(x) for x in am1bcc],
        **res_am1, **res_pred,
    }
    if gbn2:
        summary["gbn2_error"] = gbn2_error
        for tag in ("gbn2_am1bcc", "gbn2_pred"):
            if tag in work:
                summary.update(uncertainty(tag, *work[tag]))
    summary["am1bcc_error_vs_expt_kcal_mol"] = summary["dG_am1bcc_kcal_mol"] - expt
    summary["predicted_error_vs_expt_kcal_mol"] = summary["dG_pred_kcal_mol"] - expt
    with open(os.path.join(mol_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"AM1-BCC ΔG_hyd:   {summary['dG_am1bcc_kcal_mol']:+.3f} ± "
          f"{summary['dG_am1bcc_std_kcal_mol']:.3f}  (error {summary['am1bcc_error_vs_expt_kcal_mol']:+.3f})")
    print(f"predicted ΔG_hyd: {summary['dG_pred_kcal_mol']:+.3f} ± "
          f"{summary['dG_pred_std_kcal_mol']:.3f}  (error {summary['predicted_error_vs_expt_kcal_mol']:+.3f})")
    print(f"wrote {mol_dir}/summary.json")
    return 0


# --------------------------------------------------------------------- GBn2 --
# --gbn2: the same charges under GB-neck2 (transfer test; the model was trained
# under OBC2). State A is the SAME vacuum ensemble and the same AM1-BCC charges
# as the OBC2 legs; state B is sampled with OpenMM (implicit/gbn2.xml) at the
# same length. All GBn2 BAR energies come from OpenMM.
def gbn2_legs(smi: str, vacuum_coords, charge_sets: dict, mol_dir: str) -> dict:
    sys.path.insert(0, _here)
    import openmm as mm
    from change_GB_model import (
        GBN2_XML,
        _bake_charges_into_xml,
        _compute_energies_openmm,
        build_gb_system,
        sample_gb_coords,
    )

    xml, pdb, init_nm, _ = build_gb_system(smi, GBN2_XML)
    am1bcc = np.asarray(charge_sets["am1bcc"], np.float64)
    vac = mm.XmlSerializer.deserialize(_bake_charges_into_xml(xml, am1bcc))
    for i in reversed(range(vac.getNumForces())):
        if isinstance(vac.getForce(i), (mm.CustomGBForce, mm.GBSAOBCForce)):
            vac.removeForce(i)
    vac_xml = mm.XmlSerializer.serialize(vac)
    U_A = lambda X: _compute_energies_openmm(vac_xml, pdb, am1bcc, X)  # noqa: E731

    cfg = sampler_cfg(0)
    cfg.platform, cfg.cuda_precision = "CUDA", "mixed"
    beta = 1.0 / (BOLTZMANN * T)
    vac_np = np.asarray(vacuum_coords, np.float64)
    UA_on_A = U_A(vac_np)
    work = {}
    for name, q in charge_sets.items():
        q = np.asarray(q, np.float64)
        coords = np.asarray(sample_gb_coords(xml, pdb, init_nm, q, cfg), np.float64)
        zA = beta * (_compute_energies_openmm(xml, pdb, q, vac_np) - UA_on_A)
        zB = beta * (U_A(coords) - _compute_energies_openmm(xml, pdb, q, coords))
        dG = float(bar_from_z_jax(jnp.asarray(zA, jnp.float32), jnp.asarray(zB, jnp.float32)))
        np.savez(os.path.join(mol_dir, f"bar_work_gbn2_{name}.npz"), zA=zA, zB=zB, beta=beta)
        work[f"gbn2_{name}"] = (dG / beta * kJ_to_kcal, zA, zB, beta)
    return work


# ---------------------------------------------------------------- aggregate --
def aggregate(out_dir: str, n_rep: int = 2000) -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*", "summary.json"))):
        try:
            r = json.load(open(p))
        except json.JSONDecodeError:
            print(f"  [skip] unreadable {p}")
            continue
        if all(math.isfinite(float(r.get(k, float("nan"))))
               for k in ("dG_pred_kcal_mol", "dG_am1bcc_kcal_mol")):
            rows.append(r)
    if not rows:
        print(f"no finished molecules under {out_dir}")
        return 1
    df = pd.DataFrame(rows).drop(columns=["predicted_charges", "am1bcc_charges"])
    # Summaries written before the kJ/mol fix hold the raw `expt`: convert and
    # recompute the errors (the simulated ΔGs are unaffected).
    old = df.get("expt_units_fixed", pd.Series(False, index=df.index)).fillna(False) == False  # noqa: E712
    for ds, f in EXPT_TO_KCAL.items():
        m = old & (df.dataset == ds)
        df.loc[m, "expt_dG_hyd_kcal_mol"] *= f
    df["am1bcc_error_vs_expt_kcal_mol"] = df.dG_am1bcc_kcal_mol - df.expt_dG_hyd_kcal_mol
    df["predicted_error_vs_expt_kcal_mol"] = df.dG_pred_kcal_mol - df.expt_dG_hyd_kcal_mol
    # Which "new" molecules are really FreeSolv molecules (same InChIKey), and
    # in which split of the shared implicit/explicit split.
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    ikey = lambda smi: (lambda m: Chem.MolToInchiKey(m) if m else None)(Chem.MolFromSmiles(smi))  # noqa: E731
    split_of = pd.read_csv(SPLIT_CSV).set_index("smiles")["split"]
    fs_split = {ikey(s): split_of.get(s) for s in pd.read_csv(DATASETS["freesolv"]).smiles}
    df["freesolv_overlap"] = [
        fs_split.get(ikey(s), "none") if d == "new" else "" for s, d in zip(df.smiles, df.dataset)
    ]
    csv_out = os.path.join(out_dir, "results.csv")
    df.sort_values(["dataset", "index"]).to_csv(csv_out, index=False)
    for name, path in DATASETS.items():
        n_all = len(pd.read_csv(path))
        n_done = int((df["dataset"] == name).sum())
        print(f"{name}: {n_done}/{n_all} molecules finished")

    rng = np.random.default_rng(0)
    print(f"\n{'set':<16} {'n':>4} {'RMSE_am':>8} {'RMSE_pr':>8} {'MAE_am':>7} {'MAE_pr':>7} "
          f"{'paired Δ':>9} {'95% CI':>17} {'σ_am':>6} {'σ_pr':>6} {'±MC':>6}")
    print("-" * 102)
    groups = [(f"freesolv/{s}", (df.dataset == "freesolv") & (df.split == s))
              for s in ("train", "val", "test")]
    groups += [("freesolv/ALL", df.dataset == "freesolv"), ("new/ALL", df.dataset == "new")]
    groups += [(f"new/in fs {s}", (df.dataset == "new") & (df.freesolv_overlap == s))
               for s in ("train", "val", "test")]
    groups += [("new/not in fs", (df.dataset == "new") & (df.freesolv_overlap == "none"))]
    for label, m in groups:
        d = df[m]
        if d.empty:
            continue
        ea = d["am1bcc_error_vs_expt_kcal_mol"].to_numpy()
        ep = d["predicted_error_vs_expt_kcal_mol"].to_numpy()
        sp = d["dG_pred_std_kcal_mol"].fillna(0.0).to_numpy()
        gain = np.abs(ea) - np.abs(ep)
        boots = np.sort([rng.choice(gain, gain.size).mean() for _ in range(n_rep)])
        mc = [np.sqrt(np.mean((ep + rng.normal(0, sp)) ** 2)) for _ in range(n_rep)]
        print(f"{label:<16} {len(d):4d} {np.sqrt(np.mean(ea**2)):8.3f} {np.sqrt(np.mean(ep**2)):8.3f} "
              f"{np.mean(np.abs(ea)):7.3f} {np.mean(np.abs(ep)):7.3f} {gain.mean():+9.3f} "
              f"[{boots[int(.025*n_rep)]:+.3f},{boots[int(.975*n_rep)-1]:+.3f}] "
              f"{d['dG_am1bcc_std_kcal_mol'].median():6.3f} {np.median(sp):6.3f} {np.std(mc):6.3f}")
    print("\n(paired Δ = mean reduction in |error vs expt|, positive = model helps, with a "
          "molecule-bootstrap 95% CI;\n σ = median BayesBAR posterior std on decorrelated "
          "frames; ±MC = RMSE_pr spread from sampling noise alone)")
    print(f"\nwrote {csv_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--index", type=int)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--gbn2", action="store_true", help="also evaluate the charges under GBn2")
    a = ap.parse_args()
    if a.aggregate:
        return aggregate(a.out_dir)
    if a.dataset is None or a.index is None:
        ap.error("--dataset and --index are required unless --aggregate")
    return run_one(a.dataset, a.index, a.checkpoint, a.out_dir, a.gbn2)


if __name__ == "__main__":
    raise SystemExit(main())
