# Use the partial charge trained on the GBSA-OBC model to evaluate the performance of the GBSA-Neck2 model
# and compare trained/predicted charges against the original GBN2 charges.
#
# Strategy:
#   - State A = vacuum (same GB functional form removed; samples reused from existing dataset)
#   - State B = solvated with GBN2
#   - Build a GBN2 system separately per molecule
#   - Evaluate predicted charges and original GBN2 charges molecule-by-molecule
#
# This script processes exactly ONE molecule per invocation (--index, or
# $SLURM_ARRAY_TASK_ID under a Slurm job array): it builds that molecule's
# graph and vacuum assets, predicts its charges, and runs the GBN2
# sampling + BAR estimate for it. Each task writes its own
# results/charges_<index>.csv under --out-dir so concurrent array tasks never
# contend on a shared file; run with --aggregate afterwards to merge them.

from __future__ import annotations

import argparse
import copy
import os
import sys
from io import StringIO
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import openmm as mm
import pandas as pd
from openff.toolkit.topology import Molecule as OFFMolecule
from openmm import XmlSerializer, unit as u
from openmm.app import PDBFile, Simulation

from config import ExperimentConfig, FactoryConfig
from dataset import MolDataset
from fun_bayes_bar import bar_from_z_jax
from mm import GBSASampler, GBSASystemFactory
from models.models import ChargeGNNV2

BOLTZMANN = 0.0083144621  # kJ/(mol*K)
kJ_to_kcal = 0.23900573614

CHECKPOINT = str(Path(__file__).resolve().parents[2] / "checkpoints/production/implicit_production.eqx")
GBN2_XML = "implicit/gbn2.xml"
N_VACUUM_SAMPLES = 5000  # reused from dataset
N_GBSA_SAMPLES = 5000

DEFAULT_RESULT_PATH = "gbsa_edition/results/results_gbn2_charge_comparison.csv"
DEFAULT_CHARGE_PATH = "gbsa_edition/results/charge_comparison_gbn2_long.csv"
DEFAULT_OUT_DIR = "gbsa_edition/results/per_molecule"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_charge_model(checkpoint_path: str = CHECKPOINT) -> ChargeGNNV2:
    key = jax.random.PRNGKey(0)
    model = ChargeGNNV2(
        num_layers=5, node_dim=100, edge_dim=32, hidden_dim=256, out_dim=1, key=key
    )
    array_param, not_array_param = eqx.partition(model, eqx.is_array)
    array_param = jax.tree.map(lambda x: x.astype(jax.numpy.float32), array_param)
    model = eqx.combine(array_param, not_array_param)
    return eqx.tree_deserialise_leaves(checkpoint_path, model)


# ---------------------------------------------------------------------------
# OpenMM energy helpers
# ---------------------------------------------------------------------------


def _compute_energies_openmm(
    xml_text: str,
    pdb_text: str,
    charges: np.ndarray,
    coords_nm: np.ndarray,
    platform: str = "CPU",
    set_nb_charges: bool = True,
) -> np.ndarray:
    """
    Compute potential energies (kJ/mol) for a batch of coordinates using OpenMM.
    Charges are applied to both the GB force and, by default, the NonbondedForce.

    Charges are baked into the system XML before the Context is created
    (rather than via updateParametersInContext afterwards) -- see
    _bake_charges_into_xml for why.
    """
    xml_text = _bake_charges_into_xml(
        xml_text, charges, set_nb_charges=set_nb_charges
    )
    system = XmlSerializer.deserialize(xml_text)
    pdb = PDBFile(StringIO(pdb_text))
    topology = pdb.topology

    integ = mm.VerletIntegrator(1.0 * u.femtosecond)
    if platform.upper() == "CUDA":
        plat = mm.Platform.getPlatformByName("CUDA")
        sim = Simulation(topology, system, integ, plat, {"CudaPrecision": "single"})
    else:
        plat = mm.Platform.getPlatformByName("CPU")
        sim = Simulation(topology, system, integ, plat)

    energies = np.empty(coords_nm.shape[0], dtype=np.float64)
    for i, xyz in enumerate(coords_nm):
        sim.context.setPositions(xyz * u.nanometer)
        state = sim.context.getState(getEnergy=True)
        energies[i] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    del sim
    return energies


def _compute_vacuum_energies_openmm(
    xml_text: str,
    pdb_text: str,
    charges: np.ndarray,
    coords_nm: np.ndarray,
    platform: str = "CPU",
) -> np.ndarray:
    """
    Compute vacuum potential energies using OpenMM after removing GB/GBSA forces.
    """
    system = XmlSerializer.deserialize(xml_text)

    forces_to_keep = []
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if not isinstance(force, (mm.CustomGBForce, mm.GBSAOBCForce)):
            forces_to_keep.append(copy.deepcopy(force))

    vac_system = mm.System()
    for i in range(system.getNumParticles()):
        vac_system.addParticle(system.getParticleMass(i))
    for i in range(system.getNumConstraints()):
        p1, p2, d = system.getConstraintParameters(i)
        vac_system.addConstraint(p1, p2, d)
    for force in forces_to_keep:
        vac_system.addForce(force)

    # Set charges on the NonbondedForce before the Context exists (rather
    # than via updateParametersInContext afterwards) -- see
    # _bake_charges_into_xml for why.
    for i in range(vac_system.getNumForces()):
        force = vac_system.getForce(i)
        if isinstance(force, mm.NonbondedForce):
            for j in range(force.getNumParticles()):
                _, sigma, epsilon = force.getParticleParameters(j)
                force.setParticleParameters(
                    j, charges[j] * u.elementary_charge, sigma, epsilon
                )
            break

    pdb = PDBFile(StringIO(pdb_text))
    topology = pdb.topology

    integ = mm.VerletIntegrator(1.0 * u.femtosecond)
    if platform.upper() == "CUDA":
        plat = mm.Platform.getPlatformByName("CUDA")
        sim = Simulation(topology, vac_system, integ, plat, {"CudaPrecision": "single"})
    else:
        plat = mm.Platform.getPlatformByName("CPU")
        sim = Simulation(topology, vac_system, integ, plat)

    energies = np.empty(coords_nm.shape[0], dtype=np.float64)
    for i, xyz in enumerate(coords_nm):
        sim.context.setPositions(xyz * u.nanometer)
        state = sim.context.getState(getEnergy=True)
        energies[i] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    del sim
    return energies


# ---------------------------------------------------------------------------
# BAR and system helpers
# ---------------------------------------------------------------------------


def compute_hfe_bar(
    U_A_on_A: np.ndarray,
    U_B_on_A: np.ndarray,
    U_A_on_B: np.ndarray,
    U_B_on_B: np.ndarray,
    temperature: float = 298.15,
) -> float:
    """BAR free energy estimate in kcal/mol."""
    beta = 1.0 / (BOLTZMANN * temperature)
    zA = jnp.array(beta * (U_B_on_A - U_A_on_A))
    zB = jnp.array(beta * (U_A_on_B - U_B_on_B))
    delta_f = bar_from_z_jax(zA, zB)
    return float(delta_f / beta * kJ_to_kcal)


def build_gb_system(smi: str, gb_xml: str) -> tuple[str, str, np.ndarray, np.ndarray]:
    """
    Build a GB system for one molecule.

    Returns:
        xml_text, pdb_text, init_nm, original_charges
    """
    off_mol = OFFMolecule.from_smiles(smi, allow_undefined_stereo=True)
    if not off_mol.conformers:
        off_mol.generate_conformers(n_conformers=1)

    cfg = FactoryConfig(obc_xml=gb_xml)
    factory = GBSASystemFactory(off_mol, config=cfg)
    xml_text = factory.to_xml()
    pdb_text = factory.to_pdb_text()
    init_nm = factory.positions_nm()

    from jaxmd_backend.adaptor import xml_to_params

    params = xml_to_params(xml_text)
    original_charges = np.array(params.nonbonded.q, dtype=np.float32)
    return xml_text, pdb_text, init_nm, original_charges


def _bake_charges_into_xml(
    xml_text: str, charges: np.ndarray, set_nb_charges: bool = True
) -> str:
    """
    Return system XML with GB charges (and, by default, NonbondedForce
    charges) set to `charges`, by mutating a fresh, context-less System
    object before it is ever attached to a Context.

    This sidesteps Force.updateParametersInContext(), which on the CUDA
    platform can fail with "Error uploading array: the specified vector does
    not match the size of the array" for very small systems (e.g. a 5-atom
    molecule with no 1-4 pairs) -- GBSASampler.set_charges() and the
    set-charges-then-updateParametersInContext pattern generally hit this
    because they mutate an existing live Context. Baking charges in up front
    means the Context is built with the right charges from the start and
    never needs to call updateParametersInContext at all, so this works
    uniformly (and at full GPU speed) regardless of molecule size.
    """
    from mm import _find_forces, _find_nonbonded

    system = XmlSerializer.deserialize(xml_text)
    q_e = np.asarray(charges, dtype=float).reshape(-1)

    gb_custom, gb_obc, _ = _find_forces(system)
    if gb_custom is not None:
        n = gb_custom.getNumParticles()
        if n != q_e.size:
            raise ValueError(f"CustomGBForce particle count {n} != len(q) {q_e.size}")
        for i in range(n):
            params = list(gb_custom.getParticleParameters(i))
            params[0] = q_e[i] * u.elementary_charge
            gb_custom.setParticleParameters(i, params)
    if gb_obc is not None:
        n = gb_obc.getNumParticles()
        if n != q_e.size:
            raise ValueError(f"GBSAOBCForce particle count {n} != len(q) {q_e.size}")
        for i in range(n):
            _, radius, scale = gb_obc.getParticleParameters(i)
            gb_obc.setParticleParameters(i, float(q_e[i]), radius, scale)

    if set_nb_charges:
        _, nb = _find_nonbonded(system)
        n = nb.getNumParticles()
        if n != q_e.size:
            raise ValueError(f"NonbondedForce particle count {n} != len(q) {q_e.size}")

        old_q = np.empty(n, dtype=float)
        for i in range(n):
            qi, _, _ = nb.getParticleParameters(i)
            old_q[i] = float(qi.value_in_unit(u.elementary_charge))

        for k in range(nb.getNumExceptions()):
            p1, p2, chargeprod, sig_e, eps_e = nb.getExceptionParameters(k)
            old_cp = float(chargeprod.value_in_unit(u.elementary_charge**2))
            baseline = old_q[p1] * old_q[p2]
            new_cp = (
                (old_cp / baseline) * (q_e[p1] * q_e[p2]) if abs(baseline) > 0.0 else old_cp
            )
            nb.setExceptionParameters(k, p1, p2, new_cp * (u.elementary_charge**2), sig_e, eps_e)

        for i in range(n):
            _, sigma_i, eps_i = nb.getParticleParameters(i)
            nb.setParticleParameters(i, q_e[i] * u.elementary_charge, sigma_i, eps_i)

    return XmlSerializer.serialize(system)


def sample_gb_coords(
    xml_text: str,
    pdb_text: str,
    init_nm: np.ndarray,
    charges: np.ndarray,
    sampler_cfg,
) -> np.ndarray:
    xml_with_charges = _bake_charges_into_xml(xml_text, charges)
    sampler = GBSASampler(
        xml_with_charges,
        pdb_topology=pdb_text,
        init_positions_nm=init_nm,
        config=sampler_cfg,
    )
    return sampler.sample()


def compute_gbn2_hfe_for_charges(
    xml_text: str,
    pdb_text: str,
    init_nm: np.ndarray,
    charges: np.ndarray,
    vacuum_samples: np.ndarray,
    U_A_on_A: np.ndarray,
    sampler_cfg,
    platform: str,
) -> tuple[float, tuple[int, ...]]:
    coords = sample_gb_coords(xml_text, pdb_text, init_nm, charges, sampler_cfg)

    U_B_on_A = _compute_energies_openmm(
        xml_text, pdb_text, charges, vacuum_samples, platform=platform
    )
    U_A_on_B = _compute_vacuum_energies_openmm(
        xml_text, pdb_text, charges, coords, platform=platform
    )
    U_B_on_B = _compute_energies_openmm(
        xml_text, pdb_text, charges, coords, platform=platform
    )

    delta_G = compute_hfe_bar(U_A_on_A, U_B_on_A, U_A_on_B, U_B_on_B)
    return delta_G, tuple(coords.shape)


def charge_comparison_summary(
    predicted_charges: np.ndarray, original_charges: np.ndarray
) -> dict[str, float]:
    if predicted_charges.shape != original_charges.shape:
        raise ValueError(
            f"charge shape mismatch: predicted {predicted_charges.shape}, "
            f"original {original_charges.shape}"
        )

    dq = predicted_charges - original_charges
    if (
        len(predicted_charges) > 1
        and np.std(predicted_charges) > 0
        and np.std(original_charges) > 0
    ):
        pearson = float(np.corrcoef(predicted_charges, original_charges)[0, 1])
    else:
        pearson = float("nan")

    return {
        "n_atoms": int(len(predicted_charges)),
        "net_charge_predicted": float(np.sum(predicted_charges)),
        "net_charge_original_gbn2": float(np.sum(original_charges)),
        "charge_delta_mean": float(np.mean(dq)),
        "charge_delta_mae": float(np.mean(np.abs(dq))),
        "charge_delta_rmse": float(np.sqrt(np.mean(dq**2))),
        "charge_delta_max_abs": float(np.max(np.abs(dq))),
        "charge_pearson_pred_vs_original_gbn2": pearson,
    }


def charge_comparison_rows(
    molecule_index: int,
    smiles: str,
    predicted_charges: np.ndarray,
    original_charges: np.ndarray,
) -> list[dict]:
    rows = []
    for atom_index, (q_pred, q_orig) in enumerate(
        zip(predicted_charges, original_charges)
    ):
        rows.append(
            {
                "molecule_index": molecule_index,
                "smiles": smiles,
                "atom_index": atom_index,
                "predicted_charge": float(q_pred),
                "original_charge_gbn2": float(q_orig),
                "delta_charge_pred_minus_original_gbn2": float(q_pred - q_orig),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Checkpoint/restart helpers
# ---------------------------------------------------------------------------


def append_rows_csv(rows: list[dict], path: str) -> None:
    if not rows:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, mode="a", index=False, header=not out.exists())


def load_completed_indices(result_path: str, retry_failed: bool) -> set[int]:
    path = Path(result_path)
    if not path.exists():
        return set()

    df = pd.read_csv(path)
    if "molecule_index" not in df.columns:
        return set()

    if retry_failed and "status" in df.columns:
        df = df[df["status"].astype(str).str.startswith("success")]

    return set(df["molecule_index"].astype(int).tolist())


def write_failure_checkpoint(
    result_path: str,
    molecule_index: int,
    smiles: str,
    target_kcal: float,
    status: str,
    error_message: str,
) -> None:
    append_rows_csv(
        [
            {
                "molecule_index": molecule_index,
                "smiles": smiles,
                "experimental_delta_G": target_kcal,
                "status": status,
                "error_message": error_message,
            }
        ],
        result_path,
    )


# ---------------------------------------------------------------------------
# Per-molecule processing (one Slurm array task = one molecule)
# ---------------------------------------------------------------------------


def per_molecule_paths(out_dir: str, index: int) -> tuple[Path, Path]:
    out = Path(out_dir)
    return out / f"result_{index:04d}.csv", out / f"charges_{index:04d}.csv"


def is_already_done(result_path: Path, retry_failed: bool) -> bool:
    if not result_path.exists():
        return False
    df = pd.read_csv(result_path)
    if len(df) == 0:
        return False
    status = str(df["status"].iloc[0])
    if retry_failed:
        return status.startswith("success")
    return True


def process_molecule(
    index: int,
    smi: str,
    target_kcal: float,
    model: ChargeGNNV2,
    args: argparse.Namespace,
) -> None:
    result_path, charge_path = per_molecule_paths(args.out_dir, index)
    tag = f"[molecule {index}]"

    print(f"{tag} building graph + vacuum assets for {smi}")
    try:
        mol_ds = MolDataset(
            [smi],
            [target_kcal],
            use_fp=False,
            build_static=True,
            unit_targets="kcal/mol",
            num_vacuum_samples=args.n_vacuum_samples,
        )
    except Exception as exc:
        write_failure_checkpoint(
            str(result_path), index, smi, target_kcal, "failed_static_build", repr(exc)
        )
        print(f"{tag} static asset build failed: {exc}")
        return

    if len(mol_ds) == 0:
        write_failure_checkpoint(
            str(result_path),
            index,
            smi,
            target_kcal,
            "failed_static_build",
            "MolDataset skipped this molecule; see stdout warnings for the reason",
        )
        print(f"{tag} static asset build skipped the molecule")
        return

    sample = mol_ds[0]
    vacuum_samples = sample.meta["vacuum_samples"]
    U_A_on_A_arr = np.array(sample.meta["UA_on_A"])

    sampler_cfg = ExperimentConfig().sampler
    sampler_cfg.n_samples = args.n_gbsa_samples
    # SamplerConfig defaults to platform="CPU"; GBSASampler.sample() runs its
    # warmup + n_samples*thin integration steps through a plain OpenMM
    # Simulation.step() Python loop, so leaving this unset makes the GBN2
    # sampling silently run on CPU (extremely slow: ~2.5M steps here) no
    # matter what --platform requests.
    sampler_cfg.platform = args.platform
    if args.platform.upper() == "CUDA":
        sampler_cfg.cuda_precision = "single"

    try:
        mol_graph = sample.graph
        delta_charges = model(mol_graph).nodes.ravel()
        original_charges_obc2 = np.array(sample.meta["vacuum_charges"], dtype=np.float32)
        predicted_charges = np.array(
            jnp.array(delta_charges, dtype=jnp.float32)
            + jnp.array(original_charges_obc2, dtype=jnp.float32)
        )
    except Exception as exc:
        write_failure_checkpoint(
            str(result_path), index, smi, target_kcal, "failed_charge_prediction", repr(exc)
        )
        print(f"{tag} charge prediction failed: {exc}")
        return

    try:
        gbn2_xml, gbn2_pdb, gbn2_init_nm, original_charges_gbn2 = build_gb_system(
            smi, GBN2_XML
        )
    except Exception as exc:
        write_failure_checkpoint(
            str(result_path), index, smi, target_kcal, "failed_build_gbn2", repr(exc)
        )
        print(f"{tag} GBN2 build failed: {exc}")
        return

    try:
        charge_stats = charge_comparison_summary(predicted_charges, original_charges_gbn2)
        # This index's charge file is only ever written by this task, so overwrite
        # rather than append -- a retry must not leave stale duplicate atom rows.
        if charge_path.exists():
            charge_path.unlink()
        append_rows_csv(
            charge_comparison_rows(index, smi, predicted_charges, original_charges_gbn2),
            str(charge_path),
        )
    except Exception as exc:
        write_failure_checkpoint(
            str(result_path), index, smi, target_kcal, "failed_charge_comparison", repr(exc)
        )
        print(f"{tag} charge comparison failed: {exc}")
        return

    try:
        delta_G_pred_gbn2, pred_shape = compute_gbn2_hfe_for_charges(
            gbn2_xml,
            gbn2_pdb,
            gbn2_init_nm,
            predicted_charges,
            vacuum_samples,
            U_A_on_A_arr,
            sampler_cfg,
            args.platform,
        )
        print(f"{tag} predicted-charge GBN2 sampling/BAR done; coords={pred_shape}")
    except Exception as exc:
        delta_G_pred_gbn2 = float("nan")
        pred_shape = None
        print(f"{tag} predicted-charge GBN2 failed: {exc}")

    try:
        delta_G_orig_gbn2, orig_shape = compute_gbn2_hfe_for_charges(
            gbn2_xml,
            gbn2_pdb,
            gbn2_init_nm,
            original_charges_gbn2,
            vacuum_samples,
            U_A_on_A_arr,
            sampler_cfg,
            args.platform,
        )
        print(f"{tag} original-charge GBN2 sampling/BAR done; coords={orig_shape}")
    except Exception as exc:
        delta_G_orig_gbn2 = float("nan")
        orig_shape = None
        print(f"{tag} original-charge GBN2 failed: {exc}")

    row = {
        "molecule_index": index,
        "smiles": smi,
        "experimental_delta_G": target_kcal,
        "predicted_delta_G_gbn2": delta_G_pred_gbn2,
        "original_charge_delta_G_gbn2": delta_G_orig_gbn2,
        "am1bcc_delta_G_gbn2": delta_G_orig_gbn2,  # alias for backward compatibility
        "error_predicted_gbn2": delta_G_pred_gbn2 - target_kcal,
        "error_original_gbn2": delta_G_orig_gbn2 - target_kcal,
        "predicted_minus_original_gbn2_delta_G": delta_G_pred_gbn2 - delta_G_orig_gbn2,
        "predicted_gbn2_coord_shape": str(pred_shape),
        "original_gbn2_coord_shape": str(orig_shape),
        "status": "success",
        "error_message": "",
        **charge_stats,
    }
    # This index's result file is only ever written by this task, so overwrite
    # rather than append -- a retry must not leave a stale duplicate row.
    if result_path.exists():
        result_path.unlink()
    append_rows_csv([row], str(result_path))

    print(
        f"{tag} {smi} | "
        f"Exp={target_kcal:.3f}  "
        f"GBN2(pred)={delta_G_pred_gbn2:.3f}  "
        f"GBN2(orig)={delta_G_orig_gbn2:.3f}  "
        f"charge_MAE={charge_stats['charge_delta_mae']:.4f} e"
    )


# ---------------------------------------------------------------------------
# Aggregation of per-molecule outputs
# ---------------------------------------------------------------------------


def aggregate(out_dir: str, result_path: str, charge_path: str) -> None:
    out = Path(out_dir)
    result_files = sorted(out.glob("result_*.csv"))
    charge_files = sorted(out.glob("charges_*.csv"))

    if not result_files:
        print(f"No per-molecule result files found under {out_dir}")
        return

    results_df = pd.concat((pd.read_csv(f) for f in result_files), ignore_index=True)
    results_df = results_df.sort_values("molecule_index").reset_index(drop=True)
    Path(result_path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(result_path, index=False)
    print(f"Aggregated {len(result_files)} molecule result files -> {result_path}")

    if charge_files:
        charges_df = pd.concat((pd.read_csv(f) for f in charge_files), ignore_index=True)
        charges_df = charges_df.sort_values(["molecule_index", "atom_index"]).reset_index(
            drop=True
        )
        Path(charge_path).parent.mkdir(parents=True, exist_ok=True)
        charges_df.to_csv(charge_path, index=False)
        print(f"Aggregated {len(charge_files)} molecule charge files -> {charge_path}")

    valid = results_df[results_df.get("status", "success") == "success"].dropna(
        subset=["predicted_delta_G_gbn2", "original_charge_delta_G_gbn2"]
    )
    if len(valid) > 0:
        rmse_pred = float(np.sqrt(np.mean(valid["error_predicted_gbn2"] ** 2)))
        rmse_orig = float(np.sqrt(np.mean(valid["error_original_gbn2"] ** 2)))
        mae_charge = float(np.mean(valid["charge_delta_mae"]))
        print(f"RMSE GBN2 predicted charges: {rmse_pred:.3f} kcal/mol")
        print(f"RMSE GBN2 original charges : {rmse_orig:.3f} kcal/mol")
        print(f"Mean atomwise charge MAE   : {mae_charge:.4f} e")
    else:
        print("No successful molecules yet.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="gbsa_edition/data/cleaned_new_data.csv")
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help="Directory holding one result/charge CSV per molecule index.",
    )
    parser.add_argument("--result-path", default=DEFAULT_RESULT_PATH)
    parser.add_argument("--charge-path", default=DEFAULT_CHARGE_PATH)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--platform", default="CUDA", choices=["CPU", "CUDA"])
    parser.add_argument("--n-vacuum-samples", type=int, default=N_VACUUM_SAMPLES)
    parser.add_argument("--n-gbsa-samples", type=int, default=N_GBSA_SAMPLES)
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help=(
            "Row index into --data to process. Defaults to $SLURM_ARRAY_TASK_ID "
            "when run under a Slurm job array."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="If this index already has a result file, only skip it when that result was a success.",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Skip per-molecule processing; merge all per-molecule CSVs under --out-dir "
        "into --result-path / --charge-path instead.",
    )
    args = parser.parse_args()

    if args.aggregate:
        aggregate(args.out_dir, args.result_path, args.charge_path)
        return

    index = args.index
    if index is None:
        env_idx = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env_idx is None:
            raise SystemExit(
                "Pass --index, or run under a Slurm job array so $SLURM_ARRAY_TASK_ID is set."
            )
        index = int(env_idx)

    df = pd.read_csv(args.data)
    if not (0 <= index < len(df)):
        raise SystemExit(f"index {index} out of range for {len(df)} molecules in {args.data}")

    result_path, _ = per_molecule_paths(args.out_dir, index)
    if is_already_done(result_path, args.retry_failed):
        print(f"[molecule {index}] already completed ({result_path}); skipping")
        return

    smi = str(df.at[index, "smiles"])
    target_kcal = float(df.at[index, "expt"])

    model = load_charge_model(args.checkpoint)
    process_molecule(index, smi, target_kcal, model, args)


if __name__ == "__main__":
    main()
