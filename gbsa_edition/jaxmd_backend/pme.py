# jaxmd_backend/pme.py
"""
Smooth Particle Mesh Ewald (PME) electrostatics, matching what OpenMM's
NonbondedForce does with nonbondedMethod=PME:

    E_coulomb = E_real (short-range, erfc, cutoff, dense pairwise)
              + E_recip (long-range, mesh + FFT, all pairs implicitly)
              + E_self  (Ewald self-energy correction)
              + E_excl  (cancels the reciprocal sum's implicit interaction for
                         excluded/1-4-exception pairs, adds back the
                         exception's own scaled full-Coulomb term)

Reference: Essmann, Perera, Berkowitz, Darden, Lee, Pedersen, "A smooth
particle mesh Ewald method", J. Chem. Phys. 103, 8577 (1995).

This module only computes energy (no analytic forces): every operation here
(B-spline weights, FFT, elementwise arithmetic) is JAX-differentiable, so
jax.grad through the returned energy function already gives correct forces
for free — no separate force-interpolation code is needed, unlike a
hand-rolled (non-autodiff) PME implementation.

Kept in its own module rather than folded into energy.py's dense
`_energy_nonbonded_dense_with_exceptions` so the existing minimum-image
dense Coulomb path (energy.py: build_U_periodic_from_params) stays untouched;
energy.py wires this in additively as build_U_periodic_pme_from_params.
"""
from __future__ import annotations
import math
from typing import Callable, Tuple
import jax
import jax.numpy as jnp
from jax.scipy.special import erf, erfc

try:
    from adaptor import Nonbonded
except ImportError:
    from .adaptor import Nonbonded

__all__ = [
    "COUL_K",
    "ewald_alpha",
    "recommended_grid_shape",
    "build_reciprocal_energy_fn",
    "build_pme_coulomb_energy_fn",
]

COUL_K = 138.935456  # kJ*mol^-1*nm*e^-2, same constant as energy.py
_EPS_NUM = 1e-30


def _minimum_image(disp: jnp.ndarray, box: jnp.ndarray) -> jnp.ndarray:
    return disp - box * jnp.round(disp / box)


# ============================================================================
#                        Ewald splitting parameter (alpha)
# ============================================================================


def ewald_alpha(cutoff_nm: float, ewald_error_tol: float = 1e-4) -> float:
    """
    Solve erfc(alpha*cutoff)/cutoff = ewald_error_tol for alpha via bisection
    (same convention OpenMM uses to pick its Ewald splitting parameter from a
    real-space cutoff and an error tolerance). A plain-Python/math.erfc
    computation — alpha is a build-time hyperparameter, not a traced value.
    """
    lo, hi = 0.0, 200.0 / cutoff_nm
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        val = math.erfc(mid * cutoff_nm) / cutoff_nm
        if val > ewald_error_tol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _next_fft_friendly_size(n: int) -> int:
    """Smallest integer >= n whose prime factors are only 2, 3, 5, 7."""
    n = max(int(n), 1)
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def recommended_grid_shape(
    box_nm, alpha: float, ewald_error_tol: float = 1e-4, order: int = 5
) -> Tuple[int, int, int]:
    """
    Heuristic PME grid size per axis (same formula OpenMM uses internally):
    grid_i = ceil(2*alpha*L_i / (3*tol^0.2)), rounded up to an FFT-friendly
    size (only factors of 2/3/5/7) and to at least 2*order.
    """
    factor = 2.0 * alpha / (3.0 * (ewald_error_tol**0.2))
    out = []
    for L in box_nm:
        raw = int(math.ceil(factor * float(L)))
        out.append(_next_fft_friendly_size(max(raw, 2 * order)))
    return tuple(out)


# ============================================================================
#                    Cardinal B-splines (charge spreading)
# ============================================================================


def _bspline(u: jnp.ndarray, n: int) -> jnp.ndarray:
    """Cardinal B-spline M_n(u), support [0, n]. Recursive (Cox-de Boor)."""
    if n == 2:
        return jnp.where((u >= 0.0) & (u <= 2.0), 1.0 - jnp.abs(u - 1.0), 0.0)
    return (u / (n - 1)) * _bspline(u, n - 1) + ((n - u) / (n - 1)) * _bspline(
        u - 1.0, n - 1
    )


def _spline_weights_indices(
    frac: jnp.ndarray, K: int, order: int
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    frac: (N,) fractional coordinates along one axis, in [0, 1).
    Returns (weights, indices), each (N, order): weights[:, k] is the charge
    fraction assigned to grid point indices[:, k] = (floor(s) - k) mod K,
    where s = frac*K. Sums to 1 across k (B-spline partition of unity).
    """
    s = frac * K
    s0 = jnp.floor(s)
    u = s - s0
    ks = jnp.arange(order)
    weights = _bspline(u[:, None] + ks[None, :], order)
    indices = (s0[:, None].astype(jnp.int32) - ks[None, :]) % K
    return weights, indices


def _euler_b_factor(K: int, order: int) -> jnp.ndarray:
    """
    1D Euler exponential-spline correction b(m), m = 0..K-1 (equivalently the
    signed FFT frequency index, since exp(2*pi*i*m*k/K) is K-periodic in m).

    For even K and odd `order`, the Nyquist mode (m = K/2) has phase
    exp(pi*i*k) = (-1)^k there, under which the (symmetric) B-spline values
    M_order(1..order-1) sum to exactly zero -- a genuine 0/0 removable
    singularity (Essmann et al. 1995), not a numerical artifact: the charge
    mesh's own Fourier component at that frequency also vanishes for
    odd-order splines, so the reciprocal-space term contributes 0 there
    regardless of b's value. Standard PME implementations special-case
    b(K/2) = 0 in this situation; without it, dividing by the
    near-machine-epsilon (but nonzero due to floating-point roundoff)
    denominator blows b up to ~1e30+ and corrupts the whole reciprocal sum.
    """
    m = jnp.fft.fftfreq(K) * K
    ks = jnp.arange(1, order)  # M_n evaluated at integers 1..order-1
    m_vals = _bspline(ks.astype(jnp.float64), order)
    phase = jnp.exp(2j * jnp.pi * m[:, None] * ks[None, :] / K)
    denom = jnp.sum(m_vals[None, :] * phase, axis=-1)
    denom_sq = jnp.abs(denom) ** 2
    well_defined = denom_sq > 1e-10
    return jnp.where(well_defined, 1.0 / jnp.where(well_defined, denom_sq, 1.0), 0.0)


# ============================================================================
#                     Reciprocal-space (mesh + FFT) energy
# ============================================================================


def build_reciprocal_energy_fn(
    grid_shape: Tuple[int, int, int], order: int, alpha: float
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Build recip_fn(x_nm, q, box) -> E_recip (WITHOUT the COUL_K prefactor —
    build_pme_coulomb_energy_fn applies it once for all Coulomb terms
    together). `box` is a runtime (3,) array of orthorhombic edge lengths.
    """
    K1, K2, K3 = grid_shape
    b1 = _euler_b_factor(K1, order)
    b2 = _euler_b_factor(K2, order)
    b3 = _euler_b_factor(K3, order)
    B = b1[:, None, None] * b2[None, :, None] * b3[None, None, :]

    def recip_fn(x_nm: jnp.ndarray, q: jnp.ndarray, box: jnp.ndarray) -> jnp.ndarray:
        Lx, Ly, Lz = box[0], box[1], box[2]

        fx = (x_nm[:, 0] / Lx) % 1.0
        fy = (x_nm[:, 1] / Ly) % 1.0
        fz = (x_nm[:, 2] / Lz) % 1.0

        wx, ix = _spline_weights_indices(fx, K1, order)
        wy, iy = _spline_weights_indices(fy, K2, order)
        wz, iz = _spline_weights_indices(fz, K3, order)

        w = (
            wx[:, :, None, None]
            * wy[:, None, :, None]
            * wz[:, None, None, :]
            * q[:, None, None, None]
        )
        idxx = jnp.broadcast_to(ix[:, :, None, None], w.shape)
        idxy = jnp.broadcast_to(iy[:, None, :, None], w.shape)
        idxz = jnp.broadcast_to(iz[:, None, None, :], w.shape)

        Q = jnp.zeros(grid_shape, dtype=x_nm.dtype)
        Q = Q.at[idxx, idxy, idxz].add(w)

        Fq = jnp.fft.fftn(Q)

        # m = n/L (no 2*pi factor: k = 2*pi*m, substituted through so the
        # exp(-k^2/(4a^2))/k^2 term becomes exp(-pi^2 m^2/a^2)/m^2 exactly,
        # per Essmann et al. 1995 eq. 4.7)
        m1 = jnp.fft.fftfreq(K1) * K1 / Lx
        m2 = jnp.fft.fftfreq(K2) * K2 / Ly
        m3 = jnp.fft.fftfreq(K3) * K3 / Lz
        m_sq = (
            m1[:, None, None] ** 2 + m2[None, :, None] ** 2 + m3[None, None, :] ** 2
        )

        nonzero = m_sq > 1e-10
        safe_m_sq = jnp.where(nonzero, m_sq, 1.0)
        exp_term = jnp.where(
            nonzero, jnp.exp(-(jnp.pi**2) * safe_m_sq / (alpha**2)) / safe_m_sq, 0.0
        )

        V = Lx * Ly * Lz
        return (1.0 / (2.0 * jnp.pi * V)) * jnp.sum(
            exp_term * B * jnp.abs(Fq) ** 2
        )

    return recip_fn


# ============================================================================
#                Total Coulomb energy: real + reciprocal + corrections
# ============================================================================


def build_pme_coulomb_energy_fn(
    nb: Nonbonded,
    alpha: float,
    cutoff_nm: float,
    grid_shape: Tuple[int, int, int],
    order: int = 5,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """
    Build U_coul(x, box) -> total electrostatic energy (kJ/mol): the smooth
    PME sum used by OpenMM's NonbondedForce(nonbondedMethod=PME), with 1-4
    exceptions/exclusions handled the same way OpenMM does — the reciprocal
    mesh sum implicitly includes every pair (even excluded ones), so the
    excluded/exception pairs' erf(alpha*r)/r reciprocal-implied contribution
    is subtracted back out and, for exceptions, the scaled full-Coulomb term
    is added in its place.
    """
    q = nb.q
    ex_pairs = nb.ex_pairs
    ex_q_scale = nb.ex_q_scale
    N = q.shape[0]

    recip_fn = build_reciprocal_energy_fn(grid_shape, order, alpha)

    def U_coul(x: jnp.ndarray, box: jnp.ndarray) -> jnp.ndarray:
        disp = _minimum_image(x[:, None, :] - x[None, :, :], box)
        r2 = jnp.sum(disp * disp, axis=-1)
        r = jnp.sqrt(jnp.maximum(r2, _EPS_NUM))
        tri = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)

        exc_mask = jnp.zeros((N, N), dtype=bool)
        if ex_pairs.size > 0:
            ii, jj = ex_pairs[:, 0], ex_pairs[:, 1]
            exc_mask = exc_mask.at[(ii, jj)].set(True).at[(jj, ii)].set(True)

        use = tri & (~exc_mask) & (r < cutoff_nm)
        qq = q[:, None] * q[None, :]
        invr = 1.0 / jnp.where(use, r, 1.0)
        E_real = jnp.sum(
            jnp.where(use, COUL_K * qq * erfc(alpha * r) * invr, 0.0)
        )

        E_corr = jnp.asarray(0.0, x.dtype)
        if ex_pairs.size > 0:
            # NOT minimum-imaged: this correction must exactly cancel the
            # reciprocal-space sum's implicit contribution for this pair, and
            # the reciprocal sum has no notion of a per-pair minimum image —
            # it only sees each particle's actual (possibly-unwrapped)
            # coordinate. Matches OpenMM's NonbondedForce exception handling.
            ii, jj = ex_pairs[:, 0], ex_pairs[:, 1]
            rij_vec = x[ii] - x[jj]
            rij = jnp.maximum(jnp.linalg.norm(rij_vec, axis=-1), _EPS_NUM)
            cp_scaled = ex_q_scale * (q[ii] * q[jj])
            E_corr = jnp.sum(
                COUL_K * (cp_scaled / rij - q[ii] * q[jj] * erf(alpha * rij) / rij)
            )

        E_self = -COUL_K * alpha / jnp.sqrt(jnp.pi) * jnp.sum(q * q)
        E_recip = COUL_K * recip_fn(x, q, box)

        return E_real + E_corr + E_self + E_recip

    return U_coul


if __name__ == "__main__":
    ...
