from __future__ import annotations
from typing import Dict, Any, NamedTuple
import jax
from jax import custom_vjp
import jax.numpy as jnp
from jaxmd_backend.energy import (
    build_U_loss_nbgbsa_from_params,
    build_U_loss_nb_from_params,
    build_U_full_from_params_with_charges,
    build_U_vacuum_from_params,
)
from fun_bayes_bar import bayesbar_jax, bar_from_z_jax

# ---- constants ----------------------------------------------------------------
kB_kJmolK = 8.314462618e-3
kJ_to_kcal = 0.23900573614
# ---- loss functions ----------------------------------------------------------


def global_charge_resetting_loss(
    q: jnp.ndarray,  # (N,) predicted charges for state B
    q_vac: jnp.ndarray,  # (N,) vacuum charges for state A
    params: NamedTuple,  # force field params tuple
    sample_coords: jnp.ndarray,  # (M_B, N, 3)   frames ~ π_B
    vacuum_coords: jnp.ndarray,  # (M_A, N, 3)   frames ~ π_A
    ref_F: float,
    T: float = 298.15,
) -> jnp.ndarray:
    # build energy functions
    def v_nb_A(xyz):
        xyz = jax.lax.stop_gradient(xyz)
        U_func = build_U_vacuum_from_params(params)
        return U_func(xyz)

    def v_nbgb_Bq(xyz):
        xyz = jax.lax.stop_gradient(xyz)
        U_func = build_U_full_from_params_with_charges(params, q)
        return U_func(xyz)

    # Energies on A-frames
    UA_on_A = jax.vmap(v_nb_A)(vacuum_coords)
    UB_on_A = jax.vmap(v_nbgb_Bq)(vacuum_coords)
    UA_on_B = jax.vmap(v_nb_A)(sample_coords)
    UB_on_B = jax.vmap(v_nbgb_Bq)(sample_coords)

    beta = 1.0 / (kB_kJmolK * T)
    # BAR inputs
    zA = beta * (UB_on_A - UA_on_A)  # (M_A,)
    zB = beta * (UA_on_B - UB_on_B)  # (M_B,)

    df = bar_from_z_jax(zA, zB)  # dimensionless
    dG = df / beta  # kJ/mol
    return (dG - jnp.asarray(ref_F, dtype=dG.dtype)) ** 2


# ---- Workflow2 custom_vjp example --------------------------------
# Since we know the analytical gradient of the loss wrt q, we can use custom_vjp


@custom_vjp
def global_charge_resetting_loss_analytic(
    q, q_vac, params, sample_coords, vacuum_coords, UA_on_A, UA_on_B, ref_F, T=298.15
):
    beta = 1.0 / (kB_kJmolK * T)

    # compute loss and cache intermediates for backward pass
    # build energy functions
    def v_nbgb_Bq(xyz):
        xyz = jax.lax.stop_gradient(xyz)
        U_func = build_U_full_from_params_with_charges(params, q)
        return U_func(xyz)

    UB_on_A = jax.vmap(v_nbgb_Bq)(vacuum_coords)  # (M_A,)
    UB_on_B = jax.vmap(v_nbgb_Bq)(sample_coords)  # (M_B,)

    zA = beta * (UB_on_A - UA_on_A)
    zB = beta * (UA_on_B - UB_on_B)
    df = bar_from_z_jax(zA, zB)
    dG = df / beta
    err = dG - jnp.asarray(ref_F, dtype="float32")
    return err * err


def _gcr_analytic_fwd(
    q, q_vac, params, sample_coords, vacuum_coords, UA_on_A, UA_on_B, ref_F, T=298.15
):
    beta = 1.0 / (kB_kJmolK * T)

    vacuum_coords = jax.lax.stop_gradient(vacuum_coords)
    sample_coords = jax.lax.stop_gradient(sample_coords)

    # build energy functions
    def v_nbgb_Bq(xyz):
        U_func = build_U_full_from_params_with_charges(params, q)
        return U_func(xyz)

    UB_on_A = jax.vmap(v_nbgb_Bq)(vacuum_coords)  # (M_A,)
    UB_on_B = jax.vmap(v_nbgb_Bq)(sample_coords)  # (M_B,)

    zA = beta * (UB_on_A - UA_on_A)
    zB = beta * (UA_on_B - UB_on_B)

    df = bar_from_z_jax(zA, zB)
    dG = df / beta  # kJ/mol
    err = dG - jnp.asarray(ref_F, dtype=dG.dtype)
    loss = err * err
    sample_coords_detached = jax.lax.stop_gradient(sample_coords)

    # cache: params, B-frames, current q, and err
    res = (params, sample_coords_detached, q, err, beta)
    return loss, res


def _gcr_analytic_bwd(res, g):
    params, sample_coords, q, err, beta = res

    # Rebuild the energy function for gradient computation
    def v_nbgb_Bq_for_grad(xyz, q_arg):
        U_func = build_U_loss_nbgbsa_from_params(params, q_arg)
        return U_func(xyz)

    # ∂ΔF/∂q = ⟨∂U_B/∂q⟩_B  (A uses q_vac ⇒ constant)
    dUB_B = jax.vmap(lambda xyz: jax.grad(v_nbgb_Bq_for_grad, argnums=1)(xyz, q))(
        sample_coords
    )  # (M_B, N)
    dG_dq = jnp.mean(dUB_B, axis=0)  # (N,)

    # dL/dq = g * (2*err) * ∂ΔF/∂q
    grad_q = g * (2.0 * err) * dG_dq
    return (grad_q, None, None, None, None, None, None, None, None)


global_charge_resetting_loss_analytic.defvjp(_gcr_analytic_fwd, _gcr_analytic_bwd)


def delta_G_only(
    q: jnp.ndarray,  # (N,) predicted charges for state B
    q_vac: jnp.ndarray,  # (N,) vacuum charges for state A
    params: NamedTuple,  # force field params dict
    sample_coords: jnp.ndarray,  # (M_B, N, 3)   frames ~ π_B
    vacuum_coords: jnp.ndarray,  # (M_A, N, 3)   frames ~ π_A
    T: float = 298.15,
) -> jnp.ndarray:
    # build energy functions
    def v_nb_A(xyz):
        xyz = jax.lax.stop_gradient(xyz)
        U_func = build_U_vacuum_from_params(params)
        return U_func(xyz)

    def v_nbgb_Bq(xyz):
        xyz = jax.lax.stop_gradient(xyz)
        U_func = build_U_full_from_params_with_charges(params, q)
        return U_func(xyz)

    # Energies on A-frames
    UA_on_A = jax.vmap(v_nb_A)(vacuum_coords)
    UB_on_A = jax.vmap(v_nbgb_Bq)(vacuum_coords)
    UA_on_B = jax.vmap(v_nb_A)(sample_coords)
    UB_on_B = jax.vmap(v_nbgb_Bq)(sample_coords)

    beta = 1.0 / (kB_kJmolK * T)
    # BAR inputs
    zA = beta * (UB_on_A - UA_on_A)  # (M_A,)
    zB = beta * (UA_on_B - UB_on_B)  # (M_B,)

    df = bar_from_z_jax(zA, zB)  # dimensionless
    dG = df / beta  # kJ/mol
    return dG
