# explicit_solvent/validate_full_md_single_molecule.py
# Sanity-check the trained delta-charge model against a REAL, independent
# two-state BAR calculation for one molecule -- as opposed to the training
# loop's cheap proxies:
#   - cache_train's state B is refreshed via SIR reweighting (no new MD; see
#     trainer.py's _sir_reweight_water_cache) whenever cfg.disable_sir is
#     False, and by real MD otherwise.
#   - cache_val's state B was NEVER refreshed until cfg.refresh_val was added:
#     before that, trainer.fit() only called _refresh_water_cache on train_ds,
#     so val_loss reused state-B == state-A frames for the whole run and
#     validate() never saw an independent predicted-charge ensemble. Runs from
#     job 3788318 (epoch 88) onward do refresh it; anything earlier does not.
#
# Either way BOTH are warm-started from the previous round's frames. This
# script starts from the cached initial structure and samples each state from
# scratch, so it is the independent check neither loss provides.
#
# This script does the real thing for a single molecule:
#   1. Build two independent OpenMM systems from the cached dataset record
#      (same topology/positions, no ligand-charge factory rebuild needed) --
#      one with AM1-BCC charges, one with the trained model's predicted
#      charges (am1bcc + delta_q) -- and write each out as its own System
#      XML + PDB pair so they can be inspected/reproduced independently.
#   2. Run a full independent NPT simulation for each (same warmup/production
#      length as training: n_samples * thin * timestep_fs -- 2 ns by default).
#   3. Run BAR (explicit_delta_loss_with_components, the same estimator used
#      for the training/validation diagnostics) between the two freshly-
#      sampled ensembles.
#   4. Compare the resulting ΔΔG_water (and the resulting AM1BCC+ΔΔG vs
#      experiment) against the molecule's training target, to see whether a
#      real two-simulation BAR agrees with what the training loop's
#      approximations implied.
#   5. Uncertainty: σ(ΔΔG_water) = BayesBAR's (bayesmbar package) posterior
#      std on frames subsampled by each state's statistical inefficiency (the
#      2 ps frames are correlated, and BAR's error assumes independent
#      samples). The asymptotic std and a circular block bootstrap are also
#      recorded. Note that for nearly-overlapping states (small δq) the
#      posterior std floors at about sqrt(1/n0 + 1/n1) kT, well above the
#      other two (0.027 vs 0.0006 kcal/mol on CC(C)C, job 4547950). Combined
#      with the AM1-BCC ΔG's own BAR uncertainty (md_std in CSV_PATH):
#        σ(ΔG_pred) = sqrt(md_std² + σ(ΔΔG_water)²).
#      The per-frame reduced work values are saved to bar_work.npz so all of
#      this can be recomputed without re-running MD.
#
# Meant to run as a single one-GPU sbatch job (no Ray/heterogeneous cluster
# needed) for exactly one molecule -- see
# sbatch_script/validate_full_md_single_molecule.sh.
import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))  # .../explicit_solvent
_gbsa = os.path.dirname(_here)  # .../gbsa_edition
sys.path.insert(0, _gbsa)
sys.path.insert(0, _here)

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import openmm as mm
from openmm.app import PDBFile

from explicit_solvent.config import ExplicitSamplerConfig, ExplicitTrainerConfig
from explicit_solvent.dataset import ExplicitMolDataset
from explicit_solvent.loss import kB_kJmolK, kJ_to_kcal
from explicit_solvent.mm import ExplicitSolventSampler
from explicit_solvent.pme_energy import (
    build_batched_pme_energy_fn,
    build_water_params,
    precompute_grid_shape,
)
from bar_uncertainty import bar_uncertainty
from fun_bayes_bar import bar_from_z_jax
from explicit_solvent.trainer import ExplicitDeltaTrainer
from models.models import ChargeGNNV2

# Must mirror train_test_real.py: same source CSV, shared implicit/explicit
# split (SPLIT_CSV), and the "_sharedsplit" caches/checkpoints it trains on.
CSV_PATH = "data/md_results_with_expt.csv"
SPLIT_CSV = "gbsa_edition/data/split.csv"
# Mirrors train_test_real.py's _SUBSET_TAG. Getting this wrong does not error
# -- it silently evaluates a different molecule set than the checkpoint was
# trained on.
HYDROCARBONS_ONLY = os.environ.get("EXPLICIT_HYDROCARBONS_ONLY", "0") == "1"
_SUBSET_TAG = ("_hydrocarbons" if HYDROCARBONS_ONLY else "") + "_sharedsplit"
CACHE_DIR = f"gbsa_edition/data/explicit_test_cache{_SUBSET_TAG}"
NUM_WATER_SAMPLES = int(os.environ.get("EXPLICIT_NUM_WATER_SAMPLES", 1000))
THIN = int(os.environ.get("EXPLICIT_THIN", 1000))
TIMESTEP_FS = 2.0
WARMUP_STEPS = int(os.environ.get("EXPLICIT_WARMUP_STEPS", 5000))

CHECKPOINT_PATH = os.environ.get(
    "VALIDATE_CHECKPOINT",
    "checkpoints/production/explicit_production.eqx",
)
MOL_SPLIT = os.environ.get("VALIDATE_SPLIT", "val")  # "val" or "test"
MOL_INDEX = int(os.environ.get("VALIDATE_MOL_INDEX", "0"))
OUT_DIR = os.environ.get(
    "VALIDATE_OUT_DIR", "gbsa_edition/results/full_md_validation"
)


def zero_init_readout(model):
    cr = model.charge_reserve
    cr = eqx.tree_at(lambda m: m.q_proj.weight, cr, jnp.zeros_like(cr.q_proj.weight))
    cr = eqx.tree_at(lambda m: m.q_proj.bias, cr, jnp.zeros_like(cr.q_proj.bias))
    return eqx.tree_at(lambda m: m.charge_reserve, model, cr)


def main():
    import pandas as pd

    # train_test_real.py wrote this split's CSV next to the cache it built, and
    # MOL_INDEX indexes into that exact list. Check it against SPLIT_CSV so a
    # stale or mismatched cache can't silently attribute results to the wrong
    # molecules.
    csv_path = os.path.join(CACHE_DIR, f"{MOL_SPLIT}.csv")
    if not os.path.exists(csv_path):  # same rows and order as train_test_real.py
        full = pd.read_csv(CSV_PATH)
        s = full["smiles"].map(pd.read_csv(SPLIT_CSV).set_index("smiles")["split"])
        os.makedirs(CACHE_DIR, exist_ok=True)
        full[s == MOL_SPLIT].to_csv(csv_path, index=False)
    split_df = pd.read_csv(csv_path)
    split_of = pd.read_csv(SPLIT_CSV).set_index("smiles")["split"]
    wrong = [s for s in split_df["smiles"] if split_of.get(s) != MOL_SPLIT]
    if wrong:
        raise SystemExit(
            f"ERROR: {len(wrong)} molecules in {csv_path} are not '{MOL_SPLIT}' in "
            f"{SPLIT_CSV} (e.g. {wrong[:3]}) -- not trusting this cache."
        )
    print(f"{MOL_SPLIT} split in {csv_path} matches {SPLIT_CSV} ({len(split_df)} molecules)")
    md_std_of = pd.read_csv(CSV_PATH).set_index("smiles")["md_std"]

    cache_tag = f"nws{NUM_WATER_SAMPLES}"
    # Without the training run's cache, build only the requested molecule.
    cache_path = os.path.join(CACHE_DIR, f"{MOL_SPLIT}_cache_{cache_tag}.pkl")
    rec_index = MOL_INDEX
    if not os.path.exists(cache_path):
        csv_path = os.path.join(CACHE_DIR, f"{MOL_SPLIT}_{MOL_INDEX}.csv")
        split_df.iloc[[MOL_INDEX]].to_csv(csv_path, index=False)
        cache_path = os.path.join(CACHE_DIR, f"{MOL_SPLIT}_{MOL_INDEX}_cache_{cache_tag}.pkl")
        rec_index = 0
    ds = ExplicitMolDataset(
        csv_path,
        num_water_samples=NUM_WATER_SAMPLES,
        am1bcc_dg_col="md_mean",
        target_col="expt",
        unit_targets="kcal/mol",
        use_fp=False,
        build_static=True,
        save_path=cache_path,
        num_actors=1,  # cache already built -- this just loads the pickle
    )
    print(f"Loaded {MOL_SPLIT} split ({len(ds)} molecules) from cache")

    rec = ds[rec_index]
    print(f"Molecule [{MOL_INDEX}]: {rec.smiles}")

    key = jax.random.PRNGKey(0)
    model = ChargeGNNV2(
        num_layers=3, node_dim=100, edge_dim=32, hidden_dim=128, out_dim=1, key=key
    )
    array_param, not_array_param = eqx.partition(model, eqx.is_array)
    array_param = jax.tree.map(lambda x: x.astype(jnp.float32), array_param)
    model = eqx.combine(array_param, not_array_param)
    model = zero_init_readout(model)

    cfg = ExplicitTrainerConfig(frame_batch_size=100)
    trainer = ExplicitDeltaTrainer(model, ds, cfg=cfg, debug=False)
    epoch = trainer.load_checkpoint(CHECKPOINT_PATH)
    print(f"Loaded model from {CHECKPOINT_PATH} (epoch {epoch})")

    am1bcc_q = np.asarray(rec.meta["am1bcc_charges"], dtype=np.float32)
    out = trainer.model(rec.graph, mask=None)
    delta_q = np.asarray(jnp.ravel(out.nodes), dtype=np.float32)
    q_pred = am1bcc_q + delta_q
    print(f"δq: max|.|={np.max(np.abs(delta_q)):.4f} e, mean={np.mean(delta_q):+.4f} e")

    mol_dir = os.path.join(OUT_DIR, f"{MOL_SPLIT}_{MOL_INDEX}")
    os.makedirs(mol_dir, exist_ok=True)

    system_xml = rec.meta["system_xml"]
    pdb_text = rec.meta["pdb_text"]
    init_positions_nm = rec.meta["init_positions_nm"]
    n_lig = int(rec.meta["n_ligand_atoms"])

    # Real, independent MD -- not the training loop's SIR-reweighted/warm-
    # started shortcuts -- for both charge sets. Platform is NOT forced to
    # CPU here (unlike train_test_real.py, which shares CPU-only worker
    # nodes across many actors): a single ad hoc molecule on a dedicated GPU
    # can just use CUDA (ExplicitSamplerConfig's default auto-detects it),
    # which is what makes a single-molecule/single-job run fast.
    sampler_cfg = ExplicitSamplerConfig(
        warmup_steps=WARMUP_STEPS,
        n_samples=NUM_WATER_SAMPLES,
        thin=THIN,
        timestep_fs=TIMESTEP_FS,
    )
    print(f"Sampler platform: {sampler_cfg.platform}")

    results = {}
    shared_pdb_written = False
    for tag, charges in (("state_A_am1bcc", am1bcc_q), ("state_B_predicted", q_pred)):
        sampler = ExplicitSolventSampler(
            system_xml,
            pdb_topology=pdb_text,
            init_positions_nm=init_positions_nm,
            n_ligand_atoms=n_lig,
            config=sampler_cfg,
        )
        sampler.set_charges(charges)

        # Only the charges differ between the two states -- topology and
        # starting positions are identical (both built from the same cached
        # rec.meta), so write one shared starting structure and one System
        # XML per charge set, not a PDB per state.
        with open(os.path.join(mol_dir, f"system_{tag}.xml"), "w") as f:
            f.write(mm.XmlSerializer.serialize(sampler.system))
        if not shared_pdb_written:
            with open(os.path.join(mol_dir, "topology.pdb"), "w") as f:
                PDBFile.writeFile(sampler.topology, sampler.init_positions, f)
            shared_pdb_written = True

        print(f"[{tag}] running {NUM_WATER_SAMPLES}x{THIN} steps ({WARMUP_STEPS} warmup)...")
        _lig_coords, all_coords, box_vectors = sampler.sample_pbc(n_samples=NUM_WATER_SAMPLES)
        box_nm = np.diagonal(box_vectors, axis1=1, axis2=2).astype(np.float32)
        results[tag] = (all_coords.astype(np.float32), box_nm)
        del sampler

    coords_A, box_A = results["state_A_am1bcc"]
    coords_B, box_B = results["state_B_predicted"]

    water_params = build_water_params(system_xml)
    grid_shape = precompute_grid_shape(water_params, ds.cutoff_nm, ds.ewald_error_tolerance)
    target = jnp.asarray(rec.target.y, dtype=jnp.float32)  # ΔG_exp - ΔG_AM1BCC, kJ/mol

    # Same frame energies and BAR as explicit_delta_loss_with_components, but
    # computed here so the per-frame work values are available for the
    # uncertainty analysis.
    beta = 1.0 / (kB_kJmolK * cfg.temperature_K)
    q_pred_j = jnp.asarray(q_pred, dtype=jnp.float32)
    am1bcc_j = jnp.asarray(am1bcc_q, dtype=jnp.float32)
    U_batch = build_batched_pme_energy_fn(
        water_params, n_lig, ds.cutoff_nm, grid_shape, ds.ewald_error_tolerance,
        frame_batch_size=cfg.frame_batch_size,
    )
    cA, bA = jnp.asarray(coords_A), jnp.asarray(box_A)
    cB, bB = jnp.asarray(coords_B), jnp.asarray(box_B)
    zA = beta * (U_batch(cA, bA, q_pred_j) - U_batch(cA, bA, am1bcc_j))
    zB = beta * (U_batch(cB, bB, am1bcc_j) - U_batch(cB, bB, q_pred_j))
    ddG_wat = bar_from_z_jax(zA, zB) / beta  # kJ/mol
    err = ddG_wat - target

    zA_np = np.asarray(zA, dtype=np.float64)
    zB_np = np.asarray(zB, dtype=np.float64)
    np.savez(os.path.join(mol_dir, "bar_work.npz"), zA=zA_np, zB=zB_np, beta=beta)
    # bayesmbar solves in float64; enable it only now, after all float32
    # model/PME work is done.
    jax.config.update("jax_enable_x64", True)
    unc = bar_uncertainty(zA_np, zB_np)
    kT_kcal = kJ_to_kcal / beta  # 1 kT in kcal/mol
    ddG_std_kcal = unc["df_std_posterior_decorrelated"] * kT_kcal
    md_std = float(md_std_of.get(rec.smiles, np.nan))

    ddG_wat_kcal = float(ddG_wat) * kJ_to_kcal
    target_kcal = float(target) * kJ_to_kcal
    err_kcal = float(err) * kJ_to_kcal
    # rec.meta["am1bcc_dg"] is stored in kJ/mol (dataset.py converts the CSV's
    # kcal/mol column on load) -- convert to kcal/mol to match everything else.
    am1bcc_dg = float(rec.meta.get("am1bcc_dg", np.nan)) * kJ_to_kcal
    expt_dg = am1bcc_dg + target_kcal
    pred_dg = am1bcc_dg + ddG_wat_kcal

    summary = {
        "smiles": rec.smiles,
        "split": MOL_SPLIT,
        "mol_index": MOL_INDEX,
        "checkpoint": CHECKPOINT_PATH,
        "checkpoint_epoch": epoch,
        "delta_q_max_abs": float(np.max(np.abs(delta_q))),
        "ddG_water_full_MD_BAR_kcal_mol": ddG_wat_kcal,
        "target_kcal_mol": target_kcal,
        "err_kcal_mol": err_kcal,
        "am1bcc_dG_hyd_kcal_mol": am1bcc_dg,
        "expt_dG_hyd_kcal_mol": expt_dg,
        "predicted_dG_hyd_kcal_mol": pred_dg,
        "am1bcc_error_vs_expt_kcal_mol": am1bcc_dg - expt_dg,
        "predicted_error_vs_expt_kcal_mol": pred_dg - expt_dg,
        # Uncertainty (kcal/mol). ddG_water_std is the primary error bar
        # (BayesBAR posterior std, decorrelated frames); the asymptotic std
        # and block bootstrap are recorded alongside it.
        "ddG_water_std_kcal_mol": ddG_std_kcal,
        "ddG_water_std_asymptotic_kcal_mol": unc["df_std_asymptotic_decorrelated"] * kT_kcal,
        "ddG_water_std_asymptotic_all_frames_kcal_mol": unc["df_std_asymptotic_all_frames"] * kT_kcal,
        "ddG_water_std_block_bootstrap_kcal_mol": unc["df_std_block_bootstrap"] * kT_kcal,
        "ddG_water_bayesbar_mean_kcal_mol": unc["df_bayesbar_mean"] * kT_kcal,
        "ddG_water_bayesbar_mean_decorrelated_kcal_mol": unc["df_bayesbar_mean_decorrelated"] * kT_kcal,
        "stat_inefficiency_A": unc["g_A"],
        "stat_inefficiency_B": unc["g_B"],
        "n_eff_A": unc["n_eff_A"],
        "n_eff_B": unc["n_eff_B"],
        "bootstrap_block_size": unc["bootstrap_block_size"],
        "am1bcc_dG_hyd_std_kcal_mol": md_std,
        "predicted_dG_hyd_std_kcal_mol": float(np.sqrt(md_std**2 + ddG_std_kcal**2)),
    }
    with open(os.path.join(mol_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Full independent two-simulation BAR result ===")
    print(f"Molecule: {rec.smiles}  ({MOL_SPLIT}[{MOL_INDEX}])")
    print(f"AM1BCC ΔG_hyd:     {am1bcc_dg:+.3f} kcal/mol")
    print(f"Experimental ΔG:   {expt_dg:+.3f} kcal/mol  (AM1BCC error: {am1bcc_dg - expt_dg:+.3f})")
    print(f"ΔΔG_water (BAR, real 2ns/2ns): {ddG_wat_kcal:+.3f} ± {ddG_std_kcal:.3f} kcal/mol "
          f"(asymptotic ± {summary['ddG_water_std_asymptotic_kcal_mol']:.4f}, "
          f"block bootstrap ± {summary['ddG_water_std_block_bootstrap_kcal_mol']:.3f}; "
          f"g_A={unc['g_A']:.1f}, g_B={unc['g_B']:.1f})")
    print(f"Target (expt - AM1BCC):        {target_kcal:+.3f} kcal/mol")
    print(f"Predicted ΔG_hyd = AM1BCC + ΔΔG_water: {pred_dg:+.3f} "
          f"± {summary['predicted_dG_hyd_std_kcal_mol']:.3f} kcal/mol "
          f"(error vs expt: {pred_dg - expt_dg:+.3f})")
    print(
        "-> predicted charges "
        + ("REDUCE" if abs(pred_dg - expt_dg) < abs(am1bcc_dg - expt_dg) else "DO NOT reduce")
        + " the gap to experiment vs. AM1BCC alone, under a real independent MD/BAR calculation."
    )
    print(f"\nWrote system files + summary.json to {mol_dir}/")


if __name__ == "__main__":
    main()
