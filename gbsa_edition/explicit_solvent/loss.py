# explicit_solvent/loss.py
# BAR-based loss for delta-learning explicit-solvent hydration free energy.
#
# Thermodynamic cycle:
#   ΔG_hyd(q_pred) = ΔG_hyd(q_AM1) + ΔΔG_water(q_AM1 → q_pred)
# We assume vacuum-state charges are identical to AM1-BCC (no vacuum
# decoupling), so the only free-energy correction the GNN's δq must explain
# is ΔΔG_water, estimated via BAR between two water-state ensembles:
#   state A — sampled under q_AM1BCC        (dataset's static build)
#   state B — sampled under q_pred          (periodically refreshed MD)
#
# Frame energies for BAR are evaluated with explicit_solvent.pme_energy — a
# JAX PME implementation built to numerically match OpenMM's
# NonbondedForce(nonbondedMethod=PME) (real + reciprocal + self + exclusion
# terms, plus the LJ dispersion correction), not a real-space-only
# approximation. Since the sampler runs NPT, each frame's own box vectors
# are used (box volume fluctuates frame to frame).
#
# `grid_shape` (PME mesh size) must be precomputed once via
# pme_energy.precompute_grid_shape(water_params, cutoff_nm, ewald_error_tol)
# and passed in here as a static (Python-int-tuple) argument — deriving it
# from water_params.box internally would require concretizing a traced array
# once these functions run inside eqx.filter_jit (see precompute_grid_shape's
# docstring).
from __future__ import annotations
from typing import Tuple

import jax
from jax import custom_vjp
import jax.numpy as jnp

import sys as _sys
import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))          # …/explicit_solvent
_gbsa = _os.path.dirname(_here)                               # …/gbsa_edition
if _gbsa not in _sys.path:
    _sys.path.insert(0, _gbsa)

try:
    from fun_bayes_bar import bar_from_z_jax
except ImportError:
    from gbsa_edition.fun_bayes_bar import bar_from_z_jax  # type: ignore

try:
    from explicit_solvent.pme_energy import build_batched_pme_energy_fn, build_pme_energy_fn
except ImportError:
    from pme_energy import build_batched_pme_energy_fn, build_pme_energy_fn  # type: ignore

kB_kJmolK = 8.314462618e-3
kJ_to_kcal = 0.23900573614


def explicit_delta_loss_with_components(
    delta_q: jnp.ndarray,        # (N_lig,) predicted charge correction
    am1bcc_q: jnp.ndarray,       # (N_lig,) reference AM1-BCC charges
    water_params,                # ExplicitSystemParams (bonded + PBC nonbonded)
    n_lig: int,
    grid_shape,                  # (3,) static int tuple — see module docstring
    coords_A: jnp.ndarray,       # (M_A, N_total, 3) state-A (AM1-BCC) frames
    box_A: jnp.ndarray,          # (M_A, 3) state-A per-frame box edge lengths (nm)
    coords_B: jnp.ndarray,       # (M_B, N_total, 3) state-B (predicted-charge) frames
    box_B: jnp.ndarray,          # (M_B, 3) state-B per-frame box edge lengths (nm)
    target: jnp.ndarray,         # scalar: ΔG_exp − ΔG_AM1BCC (kJ/mol)
    cutoff_nm: float,
    ewald_error_tol: float = 5e-4,
    T: float = 298.15,
    frame_batch_size: int | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Returns (loss, ddG_water, err) where:
      ddG_water = BAR estimate of ΔΔG_water(q_AM1BCC → q_pred)  (kJ/mol)
      err       = ddG_water - target
      loss      = err ** 2

    frame_batch_size: see pme_energy.build_batched_pme_energy_fn — bounds
    peak memory when M_A/M_B (frame counts) is large, at the cost of
    serializing the frame energy evaluation into chunks.
    """
    q_pred = am1bcc_q + delta_q
    beta = 1.0 / (kB_kJmolK * T)

    U_batch = build_batched_pme_energy_fn(
        water_params, n_lig, cutoff_nm, grid_shape, ewald_error_tol,
        frame_batch_size=frame_batch_size,
    )

    UA_on_A = U_batch(coords_A, box_A, am1bcc_q)
    UB_on_A = U_batch(coords_A, box_A, q_pred)
    UA_on_B = U_batch(coords_B, box_B, am1bcc_q)
    UB_on_B = U_batch(coords_B, box_B, q_pred)

    zA = beta * (UB_on_A - UA_on_A)   # u_B(x^A) - u_A(x^A)
    zB = beta * (UA_on_B - UB_on_B)   # u_A(x^B) - u_B(x^B)

    df = bar_from_z_jax(zA, zB)   # dimensionless
    ddG_water = df / beta         # kJ/mol

    err = ddG_water - jnp.asarray(target, dtype=ddG_water.dtype)
    loss = err ** 2
    return loss, ddG_water, err


def explicit_delta_loss(
    delta_q: jnp.ndarray,
    am1bcc_q: jnp.ndarray,
    water_params,
    n_lig: int,
    grid_shape,
    coords_A: jnp.ndarray,
    box_A: jnp.ndarray,
    coords_B: jnp.ndarray,
    box_B: jnp.ndarray,
    target: jnp.ndarray,
    cutoff_nm: float,
    ewald_error_tol: float = 5e-4,
    T: float = 298.15,
    frame_batch_size: int | None = None,
) -> jnp.ndarray:
    loss, _, _ = explicit_delta_loss_with_components(
        delta_q, am1bcc_q, water_params, n_lig, grid_shape,
        coords_A, box_A, coords_B, box_B,
        target, cutoff_nm, ewald_error_tol, T,
        frame_batch_size=frame_batch_size,
    )
    return loss


# ---------------------------------------------------------------------------
# Analytic-gradient variant (custom_vjp) — for actual gradient-based training
# ---------------------------------------------------------------------------
# bar_from_z_jax's Newton solve uses lax.while_loop, which JAX cannot
# reverse-mode differentiate through. gbsa_edition/loss.py works around the
# same limitation (see global_charge_resetting_loss_analytic) with a
# hand-derived backward pass: ∂ΔG/∂δq ≈ ⟨∂U_B/∂δq⟩ averaged over the B
# (predicted-charge) ensemble only — the mean-force estimate, exact in the
# thermodynamic-integration limit and the standard approximation this
# codebase already uses for the analogous implicit-solvent loss. This is the
# variant training should actually call; explicit_delta_loss above is for
# forward-only evaluation/diagnostics.
#
# No nondiff_argnums: water_params/coords_A/box_A/coords_B/box_B/am1bcc_q/
# target all become JAX tracers once this runs inside eqx.filter_jit/
# jax.grad, and nondiff_argnums explicitly rejects tracer-valued arguments
# (confirmed by testing — passing water_params there raises
# UnexpectedTracerError). So fwd/bwd keep the primal's exact argument order,
# and bwd returns an explicit zero-valued cotangent matching each
# non-delta_q argument's pytree structure/shape — a bare `None` placeholder
# (an earlier version of this code used one for water_params) mismatches
# JAX's expected structure for an array-valued argument and raises at
# backward time; `None` is only valid for genuinely non-array Python leaves
# (n_lig, grid_shape, cutoff_nm, ewald_error_tol, T).
@custom_vjp
def explicit_delta_loss_analytic(
    delta_q, am1bcc_q, water_params, n_lig, grid_shape,
    coords_A, box_A, coords_B, box_B, target,
    cutoff_nm, ewald_error_tol=5e-4, T=298.15, frame_batch_size=None,
):
    loss, _, _ = explicit_delta_loss_with_components(
        delta_q, am1bcc_q, water_params, n_lig, grid_shape,
        coords_A, box_A, coords_B, box_B,
        target, cutoff_nm, ewald_error_tol, T,
        frame_batch_size=frame_batch_size,
    )
    return loss


def _edl_analytic_fwd(
    delta_q, am1bcc_q, water_params, n_lig, grid_shape,
    coords_A, box_A, coords_B, box_B, target,
    cutoff_nm, ewald_error_tol=5e-4, T=298.15, frame_batch_size=None,
):
    loss, _, err = explicit_delta_loss_with_components(
        delta_q, am1bcc_q, water_params, n_lig, grid_shape,
        coords_A, box_A, coords_B, box_B,
        target, cutoff_nm, ewald_error_tol, T,
        frame_batch_size=frame_batch_size,
    )
    q_pred = am1bcc_q + delta_q
    res = (
        water_params, n_lig, grid_shape, cutoff_nm, ewald_error_tol,
        coords_B, box_B, q_pred, err,
        am1bcc_q, coords_A, box_A, target, frame_batch_size,
    )
    return loss, res


def _edl_analytic_bwd(res, g):
    (water_params, n_lig, grid_shape, cutoff_nm, ewald_error_tol,
     coords_B, box_B, q_pred, err,
     am1bcc_q, coords_A, box_A, target, frame_batch_size) = res

    U = build_pme_energy_fn(water_params, n_lig, cutoff_nm, grid_shape, ewald_error_tol)
    grad_U = lambda xb: jax.grad(U, argnums=2)(xb[0], xb[1], q_pred)
    # Same frame-chunking rationale as pme_energy.build_batched_pme_energy_fn:
    # unchunked vmap holds every frame's per-atom gradient intermediates in
    # memory at once, which OOMs once M_B gets large.
    if frame_batch_size is None:
        dUB_dq = jax.vmap(grad_U)((coords_B, box_B))
    else:
        dUB_dq = jax.lax.map(grad_U, (coords_B, box_B), batch_size=frame_batch_size)
    dG_dq = jnp.mean(dUB_dq, axis=0)  # (n_lig,)

    grad_delta_q = g * (2.0 * err) * dG_dq
    zeros_params = jax.tree_util.tree_map(jnp.zeros_like, water_params)
    # Cotangents in the primal's original argument order:
    # (delta_q, am1bcc_q, water_params, n_lig, grid_shape,
    #  coords_A, box_A, coords_B, box_B, target,
    #  cutoff_nm, ewald_error_tol, T, frame_batch_size)
    return (
        grad_delta_q,
        jnp.zeros_like(am1bcc_q),
        zeros_params,
        None,
        None,
        jnp.zeros_like(coords_A),
        jnp.zeros_like(box_A),
        jnp.zeros_like(coords_B),
        jnp.zeros_like(box_B),
        jnp.zeros_like(target),
        None,
        None,
        None,
        None,
    )


explicit_delta_loss_analytic.defvjp(_edl_analytic_fwd, _edl_analytic_bwd)
