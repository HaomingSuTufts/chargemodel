# jaxmd_backend/barostat.py
"""
Isotropic Monte Carlo barostat trial move for constant-pressure (NPT) JAX-MD.

Adapted from OpenMM's MonteCarloBarostat: propose an isotropic log-volume
perturbation, rescale the box and all positions by the same factor, and
accept/reject with the standard NPT Metropolis criterion

    dW = dU + P * dV - n_dof * kT * ln(V_new / V_old)
    accept with probability min(1, exp(-dW / kT))

Kept in its own module (rather than folded into langevin.py) since it
operates on box + position jointly rather than the fixed-box state the
Langevin thermostat kernel expects — this is a purely additive capability;
langevin.py and the existing NVT samplers in sampler.py are untouched.
"""
from __future__ import annotations
from typing import Callable, Tuple
import jax.numpy as jnp
from jax import random as jrandom

__all__ = ["build_kernel", "BAR_NM3_TO_KJMOL"]

# 1 bar * 1 nm^3 * Avogadro's number, expressed in kJ/mol (same constant
# OpenMM's MonteCarloBarostat uses internally for the P*dV term).
BAR_NM3_TO_KJMOL = 0.06022140857


def build_kernel(
    U_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    n_dof: int,
    log_step: float = 0.01,
) -> Callable[..., Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """
    Build a single MC-barostat trial-move function.

    `U_fn(x, box) -> scalar` must be the same periodic potential used by the
    Langevin integrator (e.g. jaxmd_backend.energy.build_U_periodic_from_params
    / build_U_from_explicit_params), evaluated at an explicit runtime `box`
    rather than one baked into a closure — a barostat needs to compare energy
    at the current box against a proposed, different box.

    `n_dof` is the number of unconstrained translational degrees of freedom
    (3*N_particles, minus 3 for the fixed center of mass, minus 1 per rigid
    distance constraint) used in the entropy term.

    `log_step` is the half-width of the uniform trial distribution over
    ln(V_new/V_old); OpenMM's default (untuned) initial value is used.

    Returns a `step(rng_key, position, box, kbT, pressure_bar)` function that
    returns `(new_position, new_box, accepted)`. This function scales *every*
    atom position uniformly (not per-molecule center-of-mass, as OpenMM does)
    — callers with rigid constraints (e.g. SETTLE water) should reproject the
    returned position back onto the constraint manifold (e.g. via
    jaxmd_backend.constraints.build_constraint_fns's constrain_position)
    before resuming dynamics.
    """

    def step(
        rng_key,
        position: jnp.ndarray,
        box: jnp.ndarray,
        kbT: float,
        pressure_bar: float,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        key_scale, key_accept = jrandom.split(rng_key)

        volume = jnp.prod(box)
        d_log_v = jrandom.uniform(key_scale, (), minval=-log_step, maxval=log_step)
        new_volume = volume * jnp.exp(d_log_v)
        scale = (new_volume / volume) ** (1.0 / 3.0)

        new_box = box * scale
        new_position = position * scale

        dU = U_fn(new_position, new_box) - U_fn(position, box)
        dV = new_volume - volume
        w = (
            dU
            + pressure_bar * BAR_NM3_TO_KJMOL * dV
            - n_dof * kbT * jnp.log(new_volume / volume)
        )

        # exp(min(-w/kT, 0)) avoids overflow for very favorable (w << 0) moves
        accept_prob = jnp.exp(jnp.minimum(-w / kbT, 0.0))
        accept = jrandom.uniform(key_accept, ()) < accept_prob

        out_position = jnp.where(accept, new_position, position)
        out_box = jnp.where(accept, new_box, box)
        return out_position, out_box, accept

    return step


if __name__ == "__main__":
    ...
