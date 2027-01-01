# explicit_solvent/pme_energy.py
# NEW PME-consistent energy pipeline for explicit-solvent NPT training.
#
# mm.py's compute_elec_potential[s_batch] approximate the ligand-environment
# electrostatic energy with a real-space-only, no-reciprocal-space Coulomb
# sum — that does NOT reproduce what OpenMM actually computes under
# nonbondedMethod=PME (it's missing the reciprocal (mesh/FFT) term, the Ewald
# self-energy, and 1-4 exception corrections). Under NPT the box also
# fluctuates every frame, so a per-frame box is required too.
#
# jaxmd_backend/pme.py already implements a full smooth-PME energy that is
# built specifically to match OpenMM's NonbondedForce(nonbondedMethod=PME)
# (real + reciprocal + self + exclusion correction, plus the LJ dispersion
# tail correction OpenMM adds by default). This module wires that up for the
# explicit-solvent ligand+water system so the BAR loss can evaluate the true
# (bonded + LJ + PME) energy as a differentiable function of ligand charges,
# instead of the mm.py linear-response proxy — while leaving mm.py's existing
# API untouched for any other caller.
from __future__ import annotations
from typing import Callable, Optional, Tuple

import numpy as np
import jax
import jax.numpy as jnp

import sys as _sys
import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))          # …/explicit_solvent
_gbsa = _os.path.dirname(_here)                               # …/gbsa_edition
if _gbsa not in _sys.path:
    _sys.path.insert(0, _gbsa)

try:
    from jaxmd_backend.adaptor import xml_to_explicit_params, ExplicitSystemParams
    from jaxmd_backend.energy import build_U_periodic_pme_from_params
    from jaxmd_backend.pme import ewald_alpha, recommended_grid_shape
except ImportError:  # pragma: no cover
    from gbsa_edition.jaxmd_backend.adaptor import xml_to_explicit_params, ExplicitSystemParams  # type: ignore
    from gbsa_edition.jaxmd_backend.energy import build_U_periodic_pme_from_params  # type: ignore
    from gbsa_edition.jaxmd_backend.pme import ewald_alpha, recommended_grid_shape  # type: ignore

__all__ = [
    "build_water_params",
    "precompute_grid_shape",
    "build_pme_energy_fn",
    "build_batched_pme_energy_fn",
    "check_energy_matches_openmm",
]


def build_water_params(system_xml: str) -> "ExplicitSystemParams":
    """
    Parse the solvated OpenMM System XML (ligand + TIP3P water, PME) into a
    jaxmd_backend ExplicitSystemParams — bonded terms, PBC nonbonded (LJ +
    charges), and rigid constraints. `nonbonded.q` reflects whatever charges
    were baked into the XML at build time (AM1-BCC, since the dataset's
    factory assigns those before serializing).
    """
    return xml_to_explicit_params(system_xml)


def precompute_grid_shape(
    params: "ExplicitSystemParams",
    cutoff_nm: float,
    ewald_error_tol: float = 5e-4,
) -> Tuple[int, int, int]:
    """
    PME mesh size for this system's (nominal) box — a static (Python-int)
    hyperparameter, not a JAX value. MUST be called with a concrete
    (non-traced) params.box, i.e. outside any jax.jit/eqx.filter_jit trace —
    call this once when the water ensemble is built/cached, then pass the
    result into build_pme_energy_fn/build_batched_pme_energy_fn as
    `grid_shape`. (Attempting to derive this from params.box *inside* a
    jitted loss — as an earlier version of this module did — fails with a
    TracerArrayConversionError, since grid shape must be known at trace time
    but params.box becomes a traced array once water_params is itself passed
    through eqx.filter_jit.)
    """
    alpha = ewald_alpha(cutoff_nm, ewald_error_tol)
    box_np = np.asarray(jax.device_get(params.box))
    return recommended_grid_shape(box_np, alpha, ewald_error_tol)


def build_pme_energy_fn(
    params: "ExplicitSystemParams",
    n_lig: int,
    cutoff_nm: float,
    grid_shape: Tuple[int, int, int],
    ewald_error_tol: float = 5e-4,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Build U(x, box, lig_charges) -> total potential energy (kJ/mol): bonded +
    LJ(+dispersion correction) + PME electrostatics, matching what OpenMM's
    NonbondedForce(nonbondedMethod=PME) computes for this system. `box` is a
    runtime (3,) array of edge lengths (nm) — required per-call since NPT
    changes the box volume every frame. `lig_charges` is a runtime (n_lig,)
    array replacing the first n_lig (ligand) entries of params.nonbonded.q;
    all other (water/ion) charges are held fixed at whatever the System XML
    assigned. This function is JAX-differentiable w.r.t. both x and
    lig_charges.

    `grid_shape` (the PME mesh size) must be precomputed via
    precompute_grid_shape(params, cutoff_nm, ewald_error_tol) — it's a static
    hyperparameter derived from the system's box, and computing it here
    instead would require concretizing params.box, which breaks under jit
    (see precompute_grid_shape's docstring).
    """
    env_q = params.nonbonded.q[n_lig:]

    def U(x: jnp.ndarray, box: jnp.ndarray, lig_charges: jnp.ndarray) -> jnp.ndarray:
        q_full = jnp.concatenate([lig_charges, env_q])
        p = params._replace(nonbonded=params.nonbonded._replace(q=q_full))
        U_fn = build_U_periodic_pme_from_params(
            p,
            cutoff_nm=cutoff_nm,
            ewald_error_tol=ewald_error_tol,
            grid_shape=grid_shape,
        )
        return U_fn(x, box)

    return U


def build_batched_pme_energy_fn(
    params: "ExplicitSystemParams",
    n_lig: int,
    cutoff_nm: float,
    grid_shape: Tuple[int, int, int],
    ewald_error_tol: float = 5e-4,
    frame_batch_size: Optional[int] = None,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Same as build_pme_energy_fn, but mapped over a trajectory: returns
    U_batch(coords, boxes, lig_charges) -> (M,) energies, where coords is
    (M, N_total, 3), boxes is (M, 3) (per-frame edge lengths — NPT varies
    box per frame), and lig_charges is (n_lig,) (shared across all frames).

    frame_batch_size bounds how many frames' PME energies are evaluated in
    one fused XLA op via jax.lax.map(..., batch_size=...): with M frames of a
    full water box (thousands of atoms each), plain jax.vmap over all M at
    once holds every frame's dense pairwise/PME intermediates in GPU memory
    simultaneously, which OOMs once M gets into the hundreds. lax.map with a
    batch_size instead runs sequential chunks of that size (still
    differentiable), bounding peak memory to O(frame_batch_size) regardless
    of M. None (default) reproduces the old plain-vmap behavior.
    """
    U = build_pme_energy_fn(params, n_lig, cutoff_nm, grid_shape, ewald_error_tol)

    def U_batch(
        coords: jnp.ndarray, boxes: jnp.ndarray, lig_charges: jnp.ndarray
    ) -> jnp.ndarray:
        f = lambda xb: U(xb[0], xb[1], lig_charges)
        if frame_batch_size is None:
            return jax.vmap(f)((coords, boxes))
        return jax.lax.map(f, (coords, boxes), batch_size=frame_batch_size)

    return U_batch


def check_energy_matches_openmm(
    system_xml: str,
    pdb_topology: str,
    coords_nm: np.ndarray,
    box_nm: np.ndarray,
    charges_e: np.ndarray,
    n_lig: int,
    cutoff_nm: float,
    sampler_config=None,
    ewald_error_tol: float = 5e-4,
) -> Tuple[float, float]:
    """
    Sanity check: evaluate one frame's potential energy both in OpenMM
    (ground truth) and via this module's JAX PME implementation, for the
    same coordinates/box/charges. Returns (U_openmm, U_jax) in kJ/mol — they
    should agree to within a small numerical tolerance (residual mismatch
    typically comes from OpenMM's actual internal (alpha, grid) choice not
    exactly matching the tolerance-derived heuristic here; see
    build_U_periodic_pme_components_from_params's docstring).

    Uses mm.ExplicitSolventSampler only to query OpenMM's energy at the given
    frame — no new MD is run.
    """
    import openmm as mm
    from openmm import unit as u
    from .mm import ExplicitSolventSampler, ExplicitSamplerConfig

    box_arr = np.asarray(box_nm, dtype=np.float64)
    box_lengths = np.diagonal(box_arr) if box_arr.ndim == 2 else box_arr

    cfg = sampler_config or ExplicitSamplerConfig()
    sampler = ExplicitSolventSampler(
        system_xml,
        pdb_topology=pdb_topology,
        init_positions_nm=coords_nm,
        n_ligand_atoms=n_lig,
        config=cfg,
    )
    sampler.set_charges(charges_e)
    sampler._sim.context.setPeriodicBoxVectors(
        mm.Vec3(box_lengths[0], 0.0, 0.0) * u.nanometer,
        mm.Vec3(0.0, box_lengths[1], 0.0) * u.nanometer,
        mm.Vec3(0.0, 0.0, box_lengths[2]) * u.nanometer,
    )
    sampler._sim.context.setPositions(coords_nm * u.nanometer)
    state = sampler._sim.context.getState(getEnergy=True)
    U_openmm = float(
        state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    )

    params = build_water_params(system_xml)
    grid_shape = precompute_grid_shape(params, cutoff_nm, ewald_error_tol)
    U_fn = build_pme_energy_fn(params, n_lig, cutoff_nm, grid_shape, ewald_error_tol)
    U_jax = float(
        U_fn(
            jnp.asarray(coords_nm, dtype=jnp.float32),
            jnp.asarray(box_lengths, dtype=jnp.float32),
            jnp.asarray(charges_e, dtype=jnp.float32),
        )
    )
    return U_openmm, U_jax
