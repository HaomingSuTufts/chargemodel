# jaxmd_backend/constraints.py
from __future__ import annotations
from typing import Callable, Optional, Tuple
import jax
import jax.numpy as jnp

try:
    from adaptor import Constraints
except ImportError:
    from .adaptor import Constraints

__all__ = ["build_constraint_fns"]


def build_constraint_fns(
    constraints: Optional[Constraints],
    masses: jnp.ndarray,
    *,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> Tuple[Optional[Callable], Optional[Callable]]:
    """
    Build (constrain_position, constrain_momentum) closures implementing
    iterative SHAKE (position) / RATTLE (velocity) rigid distance-constraint
    projection, e.g. for SETTLE-style rigid water triangles.

    The signatures match the `constraint_position`/`constraint_momentum` hooks
    already accepted by jaxmd_backend.langevin.init/build_kernel:
        constrain_position(position) -> position
        constrain_momentum(position, momentum) -> momentum
    so they plug directly into the existing Langevin integrator with no
    changes to langevin.py.

    `position`/`momentum` are (N, 3) arrays (not the flattened (3N,) form);
    `momentum` follows the mass-weighted convention used by langevin.py
    (velocity = momentum / mass). Returns (None, None) — a no-op — when
    `constraints` is None or empty, so callers can pass the results through
    unconditionally.
    """
    if constraints is None or constraints.idx.size == 0:
        return None, None

    ii, jj = constraints.idx[:, 0], constraints.idx[:, 1]
    d0 = constraints.distance
    inv_mi = (1.0 / masses[ii])[:, None]
    inv_mj = (1.0 / masses[jj])[:, None]
    d0_sq = d0 * d0

    def constrain_position(position: jnp.ndarray) -> jnp.ndarray:
        """Iterative SHAKE: project positions so ||x_i - x_j|| == d0 for every constraint."""

        def cond(carry):
            n_iter, pos = carry
            d = pos[ii] - pos[jj]
            r2 = jnp.sum(d * d, axis=-1)
            viol = jnp.max(jnp.abs(r2 - d0_sq))
            return (n_iter < max_iter) & (viol > tol)

        def body(carry):
            n_iter, pos = carry
            d = pos[ii] - pos[jj]
            r2 = jnp.sum(d * d, axis=-1)
            # mass-weighted Lagrange-multiplier-style correction along the
            # current bond vector, recomputed each sweep (Gauss-Seidel over
            # constraints, needed for coupled triangles like rigid water).
            g = (r2 - d0_sq) / (2.0 * (inv_mi[:, 0] + inv_mj[:, 0]) * jnp.maximum(r2, 1e-12))
            correction = g[:, None] * d
            delta = jnp.zeros_like(pos)
            delta = delta.at[ii].add(-inv_mi * correction)
            delta = delta.at[jj].add(inv_mj * correction)
            return (n_iter + 1, pos + delta)

        _, position = jax.lax.while_loop(cond, body, (0, position))
        return position

    def constrain_momentum(position: jnp.ndarray, momentum: jnp.ndarray) -> jnp.ndarray:
        """RATTLE velocity correction: remove relative-velocity components along each (satisfied) bond."""
        d = position[ii] - position[jj]
        r2 = jnp.sum(d * d, axis=-1)

        def cond(carry):
            n_iter, mom = carry
            v = mom[ii] * inv_mi - mom[jj] * inv_mj
            viol = jnp.max(jnp.abs(jnp.sum(d * v, axis=-1)))
            return (n_iter < max_iter) & (viol > tol)

        def body(carry):
            n_iter, mom = carry
            v = mom[ii] * inv_mi - mom[jj] * inv_mj
            lam = jnp.sum(d * v, axis=-1) / ((inv_mi[:, 0] + inv_mj[:, 0]) * jnp.maximum(r2, 1e-12))
            corr = lam[:, None] * d
            delta = jnp.zeros_like(mom)
            delta = delta.at[ii].add(-corr)
            delta = delta.at[jj].add(corr)
            return (n_iter + 1, mom + delta)

        _, momentum = jax.lax.while_loop(cond, body, (0, momentum))
        return momentum

    return constrain_position, constrain_momentum


if __name__ == "__main__":
    ...
