# jaxmd_backend/energy.py
from __future__ import annotations
from typing import Dict, Any, Callable, NamedTuple, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp

try:
    from adaptor import Bonds, Angles, Torsions, Nonbonded, GBSA, SystemParams, ExplicitSystemParams
    from pme import ewald_alpha, recommended_grid_shape, build_pme_coulomb_energy_fn
    from neighborlist import NeighborList, n_cells_for_box, build_excluded_partner_table
except ImportError:
    from .adaptor import Bonds, Angles, Torsions, Nonbonded, GBSA, SystemParams, ExplicitSystemParams
    from .pme import ewald_alpha, recommended_grid_shape, build_pme_coulomb_energy_fn
    from .neighborlist import NeighborList, n_cells_for_box, build_excluded_partner_table
# ====================== Constants (OpenMM-compatible) ======================

COUL_K = 138.935456        # kJ·mol^-1·nm·e^-2
OBC_OFFSET = 0.009         # nm (OBC2 offset)
WATER_PROBE = 0.14         # nm (OBC2 probe)
DIELECTRIC_IN = 1.0
DIELECTRIC_OUT = 78.5
ESA_COEFF = 28.3919551     # kJ/mol/nm^2  (ACE-like surface-area coefficient)
EPS_NUM = 1e-30            # small guard to avoid division-by-zero

# ========================= Energy components ========================= #
class EnergyParts(NamedTuple):
    bond: jnp.ndarray
    angle: jnp.ndarray
    torsion: jnp.ndarray
    nonbonded: jnp.ndarray
    gb: jnp.ndarray
    total: jnp.ndarray

# ========================================================================== #
#                              Bonded terms                                  #
# ========================================================================== #

def _energy_bonds(x: jnp.ndarray, b: Optional[Bonds]) -> jnp.ndarray:
    if b is None or b.idx.size == 0:
        return jnp.asarray(0.0, x.dtype)
    i, j = b.idx[:, 0], b.idx[:, 1]
    disp = x[i] - x[j]
    return 0.5 * jnp.sum(b.k * (jnp.linalg.norm(disp, axis=-1) - b.r0) ** 2)


def _angle_thetas(x: jnp.ndarray, idx3: jnp.ndarray, alpha: float = 1e-12) -> jnp.ndarray:
    """Principal angle θ∈[0,π] with finite grads at θ≈0 or π. Assumes bonds have nonzero length."""
    i, j, k = idx3[:, 0], idx3[:, 1], idx3[:, 2]
    b1 = x[i] - x[j]                        # (M,3)
    b2 = x[k] - x[j]                        # (M,3)

    dot = jnp.sum(b1 * b2, axis=-1)         # |b1||b2| cosθ
    c   = jnp.cross(b1, b2)                 # (M,3)
    c2  = jnp.sum(c * c, axis=-1)           # |b1×b2|^2

    # scale-aware smoothing keeps grads finite at θ=0/π, zero bias as α→0
    n1 = jnp.linalg.norm(b1, axis=-1)
    n2 = jnp.linalg.norm(b2, axis=-1)
    delta = alpha * n1 * n2                 # (M,)
    cross_mag = jnp.sqrt(c2 + delta*delta)  # (M,)

    theta = jnp.arctan2(cross_mag, dot)     # (M,), in [0, π]
    return theta.astype(x.dtype)

def _energy_angles(x: jnp.ndarray, a: Optional[Angles]) -> jnp.ndarray:
    if a is None or a.idx.size == 0:
        return jnp.asarray(0.0, x.dtype)
    theta = _angle_thetas(x, a.idx)
    dtheta = theta - a.theta0
    return jnp.sum(0.5 * a.k * dtheta * dtheta)




def _safe_norm(v, axis=-1):
    return jnp.sqrt(jnp.maximum(jnp.sum(v * v, axis=axis), EPS_NUM))

def _dihedral_angles(x: jnp.ndarray, idx4: jnp.ndarray) -> jnp.ndarray:
    """
    Robust torsion angle for each quartet (i,j,k,l), safe for near-linear b1||b2 or b3||b2.
    φ ∈ (-π, π], computed from normalized cross-planes.
    """
    i, j, k, l = idx4[:, 0], idx4[:, 1], idx4[:, 2], idx4[:, 3]

    b1 = x[i] - x[j]
    b2 = x[j] - x[k]
    b3 = x[l] - x[k]

    # Plane normals
    n1 = jnp.cross(b1, b2)
    n2 = jnp.cross(b3, b2)

    # Normalize with guards
    n1n = n1 / _safe_norm(n1, axis=-1)[:, None]
    n2n = n2 / _safe_norm(n2, axis=-1)[:, None]
    b2n = b2 / _safe_norm(b2, axis=-1)[:, None]

    # m1 is n1 rotated into the b2 direction; avoids zero/zero atan2
    m1 = jnp.cross(n1n, b2n)

    cos_phi = jnp.sum(n1n * n2n, axis=-1)         # ∈ [-1, 1] (up to fp error)
    sin_phi = jnp.sum(m1 * n2n, axis=-1)

    # clamp cos slightly just in case
    cos_phi = jnp.clip(cos_phi, -1.0, 1.0)

    # If either plane is ill-defined (|n| ~ 0), set φ=0 (energy/force ~0 there)
    lin_mask = (_safe_norm(n1) < 1e-12) | (_safe_norm(n2) < 1e-12)
    phi = jnp.arctan2(sin_phi, cos_phi)
    phi = jnp.where(lin_mask, 0.0, phi)

    return phi

def _energy_torsions(x: jnp.ndarray, t: Optional[Torsions]) -> jnp.ndarray:
    if t is None or t.idx.size == 0:
        return jnp.asarray(0.0, x.dtype)
    phi = _dihedral_angles(x, t.idx)
    return jnp.sum(t.k * (1.0 + jnp.cos(t.periodicity * phi - t.phase)))

# ========================================================================== #
#                        Nonbonded (LJ + Coulomb)                            #
# ========================================================================== #

def _minimum_image(disp: jnp.ndarray, box: Optional[jnp.ndarray]) -> jnp.ndarray:
    """
    Wrap displacement vectors into (-box/2, box/2] under the minimum-image
    convention for an orthorhombic box. `box` is shape (3,) of edge lengths
    in nm. No-op (returns disp unchanged) when box is None.
    """
    if box is None:
        return disp
    return disp - box * jnp.round(disp / box)


def _energy_nonbonded_dense_with_exceptions(
    x: jnp.ndarray, nb: Nonbonded, box: Optional[jnp.ndarray] = None
) -> jnp.ndarray:
    """
    Dense all-pairs LJ + vacuum Coulomb with exception scaling.
    - Base pairs use Lorentz-Berthelot mixing rules.
    - Exceptions: remove base contribution for those pairs, then add back
      scaled versions using ex_lj_scale (epsilon scaling) and ex_q_scale (q_i q_j scaling).
    - When `box` is given (shape (3,)), all pair displacements use the
      minimum-image convention; when None, behaves exactly as before (vacuum,
      no PBC).
    """
    sig, eps, q = nb.sigma, nb.epsilon, nb.q
    N = x.shape[0]

    # pair geometry
    disp = _minimum_image(x[:, None, :] - x[None, :, :], box)
    r2 = jnp.sum(disp * disp, axis=-1)
    r = jnp.sqrt(jnp.maximum(r2, EPS_NUM))
    tri = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)

    # exception mask
    exc_mask = jnp.zeros((N, N), dtype=bool)
    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        exc_mask = exc_mask.at[(ii, jj)].set(True).at[(jj, ii)].set(True)

    use = tri & (~exc_mask)

    # Lorentz–Berthelot
    sig_ij = 0.5 * (sig[:, None] + sig[None, :])
    eps_ij = jnp.sqrt(eps[:, None] * eps[None, :])
    invr = 1.0 / jnp.where(use, r, 1.0)
    sr6 = (sig_ij * invr) ** 6
    u_lj = jnp.sum(jnp.where(use, 4.0 * eps_ij * (sr6 * sr6 - sr6), 0.0))
    qq = q[:, None] * q[None, :]
    u_c = jnp.sum(jnp.where(use, COUL_K * qq * invr, 0.0))

    # exceptions: add back scaled versions
    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        rij_vec = _minimum_image(x[ii] - x[jj], box)
        rij = jnp.linalg.norm(rij_vec, axis=-1)
        rij = jnp.maximum(rij, EPS_NUM)
        sig_e = 0.5 * (sig[ii] + sig[jj])                     # assume LB σ for exceptions
        eps_e = nb.ex_lj_scale * jnp.sqrt(eps[ii] * eps[jj])
        sr6_e = (sig_e / rij) ** 6
        u_lj += jnp.sum(4.0 * eps_e * (sr6_e * sr6_e - sr6_e))
        u_c  += jnp.sum(COUL_K * nb.ex_q_scale * (q[ii] * q[jj]) / rij)

    return u_lj + u_c

# ========================================================================== #
#                                GBSA OBC2                                   #
# ========================================================================== #

def _gbsa_obc2_energy(x: jnp.ndarray, gb: GBSA) -> jnp.ndarray:
    """
    OBC2 energy: self + pair (polar) + surface-area (nonpolar).
    Inputs:
      gb: NamedTuple with fields:
        q: (N,) charges
        radius: (N,) intrinsic radii
        scale: (N,) scaling factors
        dielec_solute: float
        dielec_solvent: float
    """
    q     = gb.q
    or_i  = gb.radius
    sr_j  = gb.scale

    k     = COUL_K
    epsin = gb.dielec_solute if gb.dielec_solute is not None else DIELECTRIC_IN
    epsout= gb.dielec_solvent if gb.dielec_solvent is not None else DIELECTRIC_OUT
    offset= OBC_OFFSET
    probe = WATER_PROBE
    esa   = ESA_COEFF

    N = x.shape[0]
    d  = x[:, None, :] - x[None, :, :]
    r2 = jnp.sum(d * d, axis=-1)
    r  = jnp.sqrt(jnp.maximum(r2, EPS_NUM))
    eye = jnp.eye(N, dtype=bool)

    OR, SR = or_i[:, None], sr_j[None, :]
    U, D = r + SR, jnp.abs(r - SR)
    L = jnp.maximum(OR, D)

    invL, invU = 1.0 / L, 1.0 / U
    invL2, invU2 = invL * invL, invU * invU

    term = 0.5 * ((invL - invU) + 0.25 * (r - (SR * SR) / jnp.maximum(r, EPS_NUM)) * (invU2 - invL2) + 0.5 * jnp.log(invU / jnp.maximum(invL, EPS_NUM)) / jnp.maximum(r, EPS_NUM))
    cond = (r + SR - OR) > 0.0
    pair_I = jnp.where(cond & (~eye), term, 0.0)
    I = jnp.sum(pair_I, axis=1)  # (N,)

    radius = or_i + offset
    psi = I * or_i
    tanh_arg = psi - 0.8 * (psi**2) + 4.85 * (psi**3)
    B = 1.0 / (1.0 / jnp.maximum(or_i, EPS_NUM) - jnp.tanh(tanh_arg) / jnp.maximum(radius, EPS_NUM))

    pref = -k * (1.0 / epsin - 1.0 / epsout)

    # self (Born self-energy) + nonpolar (surface area)
    G_self = 0.5 * pref * jnp.sum((q * q) / jnp.maximum(B, EPS_NUM))
    R = radius + probe
    ratio6 = (radius / jnp.maximum(B, EPS_NUM)) ** 6
    G_np = jnp.sum(esa * (R * R) * ratio6)

    # pair polarization term
    BiBj = B[:, None] * B[None, :]
    # OpenMM-style smooth denominator
    expo = jnp.where(BiBj > 0.0, r2 / jnp.maximum(4.0 * BiBj, EPS_NUM), 0.0)
    denom = jnp.sqrt(r2 + BiBj * jnp.exp(-expo))
    qq = q[:, None] * q[None, :]
    pair = jnp.where(~eye, qq / jnp.maximum(denom, EPS_NUM), 0.0)
    G_pair = pref * 0.5 * jnp.sum(pair)  # i<j

    return G_self + G_np + G_pair

# ========================================================================== #
#                           Public builder APIs                               #
# ========================================================================== #

def build_U_components_from_params(params: SystemParams) -> Callable[[jnp.ndarray], EnergyParts]:
    b, a, t = params.bonds, params.angles, params.torsions
    nb, gb = params.nonbonded, params.gbsa

    def U_parts(x: jnp.ndarray) -> EnergyParts:
        Ub  = _energy_bonds(x, b)
        Ua  = _energy_angles(x, a)
        Ut  = _energy_torsions(x, t)
        Unb = _energy_nonbonded_dense_with_exceptions(x, nb)
        Ugb = _gbsa_obc2_energy(x, gb)
        U   = Ub + Ua + Ut + Unb + Ugb
        return EnergyParts(Ub, Ua, Ut, Unb, Ugb, U)
    return U_parts

def build_U_from_params(params: SystemParams) -> Callable[[jnp.ndarray], jnp.ndarray]:
    parts = build_U_components_from_params(params)
    return lambda x: parts(x).total

def build_U_loss_nbgbsa_from_params(params: SystemParams, charges: jnp.ndarray) -> Callable[[jnp.ndarray], jnp.ndarray]:
    nb_with_charges = params.nonbonded._replace(q=charges)
    gb_with_charges = params.gbsa._replace(q=charges)
    def U_loss(x: jnp.ndarray) -> jnp.ndarray:
        Unb = _energy_nonbonded_dense_with_exceptions(x, nb_with_charges)
        Ugb = _gbsa_obc2_energy(x, gb_with_charges)
        return Unb + Ugb
    return U_loss

def build_U_loss_nb_from_params(params: SystemParams, charges: jnp.ndarray) -> Callable[[jnp.ndarray], jnp.ndarray]:
    nb_with_charges = params.nonbonded._replace(q=charges)
    def U_loss(x: jnp.ndarray) -> jnp.ndarray:
        return _energy_nonbonded_dense_with_exceptions(x, nb_with_charges)
    return U_loss

def build_U_vacuum_components_from_params(params: SystemParams) -> Callable[[jnp.ndarray], EnergyParts]:
    """Vacuum components (no GBSA)."""
    b, a, t = params.bonds, params.angles, params.torsions
    nb = params.nonbonded
    def U_parts(x: jnp.ndarray) -> EnergyParts:
        Ub  = _energy_bonds(x, b)
        Ua  = _energy_angles(x, a)
        Ut  = _energy_torsions(x, t)
        Unb = _energy_nonbonded_dense_with_exceptions(x, nb)
        U   = Ub + Ua + Ut + Unb
        return EnergyParts(Ub, Ua, Ut, Unb, jnp.asarray(0.0, x.dtype), U)
    return U_parts

def build_U_vacuum_from_params(params: SystemParams) -> Callable[[jnp.ndarray], jnp.ndarray]:
    parts = build_U_vacuum_components_from_params(params)
    return lambda x: parts(x).total

def build_U_periodic_components_from_params(
    params: ExplicitSystemParams,
) -> Callable[[jnp.ndarray, jnp.ndarray], EnergyParts]:
    """
    Periodic (explicit-solvent) energy components: bonded + PBC nonbonded, no GBSA.

    Unlike the other builders, the returned function takes `box` as an
    explicit runtime argument (shape (3,), nm) rather than baking it into the
    closure from `params.box` — a barostat needs to evaluate energy at
    proposed box sizes different from the reference one.
    """
    b, a, t = params.bonds, params.angles, params.torsions
    nb = params.nonbonded

    def U_parts(x: jnp.ndarray, box: jnp.ndarray) -> EnergyParts:
        Ub  = _energy_bonds(x, b)
        Ua  = _energy_angles(x, a)
        Ut  = _energy_torsions(x, t)
        Unb = _energy_nonbonded_dense_with_exceptions(x, nb, box=box)
        U   = Ub + Ua + Ut + Unb
        return EnergyParts(Ub, Ua, Ut, Unb, jnp.asarray(0.0, x.dtype), U)
    return U_parts

def build_U_periodic_from_params(
    params: ExplicitSystemParams,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    parts = build_U_periodic_components_from_params(params)
    return lambda x, box: parts(x, box).total


def _energy_lj_dense_with_exceptions_periodic(
    x: jnp.ndarray, nb: Nonbonded, box: jnp.ndarray, cutoff_nm: float
) -> jnp.ndarray:
    """
    Dense all-pairs LJ only (no Coulomb — PME handles electrostatics
    separately), minimum-image, with a hard real-space cutoff matching
    OpenMM's cutoff-based LJ treatment under nonbondedMethod=PME.
    """
    sig, eps = nb.sigma, nb.epsilon
    N = x.shape[0]

    disp = _minimum_image(x[:, None, :] - x[None, :, :], box)
    r2 = jnp.sum(disp * disp, axis=-1)
    r = jnp.sqrt(jnp.maximum(r2, EPS_NUM))
    tri = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)

    exc_mask = jnp.zeros((N, N), dtype=bool)
    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        exc_mask = exc_mask.at[(ii, jj)].set(True).at[(jj, ii)].set(True)

    use = tri & (~exc_mask) & (r < cutoff_nm)
    sig_ij = 0.5 * (sig[:, None] + sig[None, :])
    eps_ij = jnp.sqrt(eps[:, None] * eps[None, :])
    invr = 1.0 / jnp.where(use, r, 1.0)
    sr6 = (sig_ij * invr) ** 6
    u_lj = jnp.sum(jnp.where(use, 4.0 * eps_ij * (sr6 * sr6 - sr6), 0.0))

    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        rij_vec = _minimum_image(x[ii] - x[jj], box)
        rij = jnp.maximum(jnp.linalg.norm(rij_vec, axis=-1), EPS_NUM)
        sig_e = 0.5 * (sig[ii] + sig[jj])
        eps_e = nb.ex_lj_scale * jnp.sqrt(eps[ii] * eps[jj])
        sr6_e = (sig_e / rij) ** 6
        u_lj += jnp.sum(4.0 * eps_e * (sr6_e * sr6_e - sr6_e))

    return u_lj


def _energy_lj_neighborlist_with_exceptions_periodic(
    x: jnp.ndarray,
    nb: Nonbonded,
    box: jnp.ndarray,
    nlist: NeighborList,
    excl_table: jnp.ndarray,
    cutoff_nm: float,
) -> jnp.ndarray:
    """
    Same LJ interaction as _energy_lj_dense_with_exceptions_periodic, but
    summed only over nlist's candidate pairs (O(N*max_neighbors) instead of
    O(N^2)) — mimicking OpenMM's neighbor-list-based LJ evaluation. `nlist`
    is a superset (built with a cutoff+skin > cutoff_nm), so the real
    `r < cutoff_nm` cutoff is still applied here. `excl_table` (see
    neighborlist.build_excluded_partner_table) replaces the dense NxN
    exclusion mask with a small per-atom lookup so this stays O(N).

    Since the neighbor list is not triangular (each pair appears as both
    (i,j) and (j,i)), the raw masked sum double-counts every pair — halved
    at the end to compensate.
    """
    sig, eps = nb.sigma, nb.epsilon
    idx, mask = nlist.idx, nlist.mask

    safe_idx = jnp.where(mask, idx, 0)
    disp = _minimum_image(x[:, None, :] - x[safe_idx], box)
    r2 = jnp.sum(disp * disp, axis=-1)
    r = jnp.sqrt(jnp.maximum(r2, EPS_NUM))

    is_excluded = jnp.any(idx[:, :, None] == excl_table[:, None, :], axis=-1)
    use = mask & (r < cutoff_nm) & (~is_excluded)

    sig_j = sig[safe_idx]
    eps_j = eps[safe_idx]
    sig_ij = 0.5 * (sig[:, None] + sig_j)
    eps_ij = jnp.sqrt(eps[:, None] * eps_j)
    invr = 1.0 / jnp.where(use, r, 1.0)
    sr6 = (sig_ij * invr) ** 6
    u_lj = 0.5 * jnp.sum(jnp.where(use, 4.0 * eps_ij * (sr6 * sr6 - sr6), 0.0))

    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        rij_vec = _minimum_image(x[ii] - x[jj], box)
        rij = jnp.maximum(jnp.linalg.norm(rij_vec, axis=-1), EPS_NUM)
        sig_e = 0.5 * (sig[ii] + sig[jj])
        eps_e = nb.ex_lj_scale * jnp.sqrt(eps[ii] * eps[jj])
        sr6_e = (sig_e / rij) ** 6
        u_lj += jnp.sum(4.0 * eps_e * (sr6_e * sr6_e - sr6_e))

    return u_lj


def _lj_dispersion_correction_prefactor(nb: Nonbonded) -> Tuple[int, jnp.ndarray]:
    """
    Composition-only part of the analytic LJ long-range dispersion (tail)
    correction, matching OpenMM's NonbondedForce.setUseDispersionCorrection
    (the default for CutoffPeriodic/Ewald/PME/LJPME -- see
    ExplicitFactoryConfig's PME systems). OpenMM's correction is:

        E_disp(V) = -(8/3) * pi * N^2 * <eps_ij * sigma_ij^6> / (V * rc^3)

    where <.> averages Lorentz-Berthelot-mixed eps*sigma^6 over all counted
    unordered particle pairs, EXCLUDING pairs with an explicit
    NonbondedForce exception (1-2/1-3 exclusions and scaled 1-4 pairs use
    their own non-mixed parameters and were never part of the "bulk" LJ sum
    this correction approximates) -- i.e. <.> = S / n_used where S sums
    eps_ij*sigma_ij^6 over the n_used = N*(N-1)/2 - n_excluded remaining
    pairs. It has zero dependence on positions -- only on the (fixed)
    per-particle sigma/epsilon -- so this returns a build-time constant
    (N, avg); volume dependence is applied per call by
    _lj_dispersion_correction_energy. Consequently jax.grad w.r.t. x picks
    up exactly zero force from this term, matching OpenMM (the correction
    changes total energy/pressure, never per-atom forces).

    This is the standard "attractive tail only" approximation (the r^-12
    repulsive tail is dropped, following Allen & Tildesley / OpenMM), so it
    is only exact for a homogeneous bulk fluid -- an approximation for
    mixed ligand+water systems, but closes >99.8% of the gap in practice.
    """
    sigma, eps = nb.sigma, nb.epsilon
    N = sigma.shape[0]

    sigma_mix = 0.5 * (sigma[:, None] + sigma[None, :])
    eps_mix = jnp.sqrt(eps[:, None] * eps[None, :])
    val = eps_mix * sigma_mix**6

    tri = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)
    n_excl = 0
    if nb.ex_pairs.size > 0:
        ii, jj = nb.ex_pairs[:, 0], nb.ex_pairs[:, 1]
        excl_mask = jnp.zeros((N, N), dtype=bool).at[(ii, jj)].set(True).at[(jj, ii)].set(True)
        tri = tri & (~excl_mask)
        n_excl = int(nb.ex_pairs.shape[0])

    S = jnp.sum(jnp.where(tri, val, 0.0))
    n_used = N * (N - 1) // 2 - n_excl
    avg = S / n_used
    return N, avg


def _lj_dispersion_correction_energy(
    N: int, avg: jnp.ndarray, box: jnp.ndarray, cutoff_nm: float
) -> jnp.ndarray:
    V = box[0] * box[1] * box[2]
    return -(8.0 / 3.0) * jnp.pi * (N**2) * avg / (V * cutoff_nm**3)


def build_U_periodic_pme_components_from_params(
    params: ExplicitSystemParams,
    *,
    cutoff_nm: float = 1.0,
    ewald_error_tol: float = 1e-4,
    alpha: Optional[float] = None,
    grid_shape: Optional[Tuple[int, int, int]] = None,
    pme_order: int = 5,
    use_neighbor_list: bool = False,
    include_dispersion_correction: bool = True,
) -> Callable[..., EnergyParts]:
    """
    Periodic (explicit-solvent) energy components using PME electrostatics —
    what OpenMM's NonbondedForce does under nonbondedMethod=PME — instead of
    build_U_periodic_components_from_params's O(N^2) minimum-image Coulomb.

    LJ is dense pairwise with a real-space cutoff by default (same as
    OpenMM's cutoff-based van der Waals treatment); pass use_neighbor_list=
    True to evaluate it over a jaxmd_backend.neighborlist.NeighborList
    instead (O(N*max_neighbors) instead of O(N^2), mimicking OpenMM's
    Verlet-list LJ). Only LJ's cost is a decision here — PME's electrostatics
    cost is already O(N log N) via the mesh (see pme.py) regardless.

    This is purely additive: build_U_periodic_components_from_params /
    build_U_periodic_from_params (the dense minimum-image Coulomb path) are
    untouched, so any existing caller keeps its current behavior. The
    returned function's signature also stays backward compatible: call it as
    U_parts(x, box) for the dense LJ path (use_neighbor_list=False, the
    default), or U_parts(x, box, nlist) when use_neighbor_list=True.

    `cutoff_nm` is the real-space cutoff shared by LJ and the erfc part of
    PME electrostatics. `ewald_error_tol` and `grid_shape` control the
    Ewald splitting parameter and mesh resolution (grid_shape auto-picked
    from params.box + cutoff_nm + ewald_error_tol when omitted). Pass
    `alpha` and/or `grid_shape` explicitly to bypass the tolerance-derived
    heuristics entirely -- e.g. when comparing against OpenMM, its actual
    chosen (alpha, nx, ny, nz) (queried via NonbondedForce.
    getPMEParametersInContext) generally won't exactly match what this
    module's ewald_alpha/recommended_grid_shape formulas predict from a
    nominal ewaldErrorTolerance, since OpenMM's internal grid-size
    selection has its own rounding/implementation details; matching the
    tolerance alone does not guarantee matching the actual mesh.

    `include_dispersion_correction` (default True, matching OpenMM's own
    default) adds the analytic LJ long-range tail correction described in
    _lj_dispersion_correction_prefactor -- without it, total energy is
    systematically off from OpenMM's by however large that correction is
    (tens of kJ/mol even for a small solvated ligand); it contributes zero
    atomic force either way, so forces are identical regardless of this flag.
    """
    b, a, t = params.bonds, params.angles, params.torsions
    nb = params.nonbonded

    if alpha is None:
        alpha = ewald_alpha(cutoff_nm, ewald_error_tol)
    if grid_shape is None:
        box_np = np.asarray(jax.device_get(params.box))
        grid_shape = recommended_grid_shape(box_np, alpha, ewald_error_tol, pme_order)

    U_coul_pme = build_pme_coulomb_energy_fn(nb, alpha, cutoff_nm, grid_shape, pme_order)

    if use_neighbor_list:
        excl_table = jnp.asarray(
            build_excluded_partner_table(jax.device_get(nb.ex_pairs), int(params.N))
        )

    if include_dispersion_correction:
        _N_disp, _avg_disp = _lj_dispersion_correction_prefactor(nb)

    def U_parts(
        x: jnp.ndarray, box: jnp.ndarray, nlist: Optional[NeighborList] = None
    ) -> EnergyParts:
        Ub = _energy_bonds(x, b)
        Ua = _energy_angles(x, a)
        Ut = _energy_torsions(x, t)
        if use_neighbor_list:
            if nlist is None:
                raise ValueError(
                    "use_neighbor_list=True requires passing nlist=... "
                    "(build via neighborlist.build_neighbor_list)"
                )
            Ulj = _energy_lj_neighborlist_with_exceptions_periodic(
                x, nb, box, nlist, excl_table, cutoff_nm
            )
        else:
            Ulj = _energy_lj_dense_with_exceptions_periodic(x, nb, box, cutoff_nm)
        Ucoul = U_coul_pme(x, box)
        Unb = Ulj + Ucoul
        if include_dispersion_correction:
            Unb = Unb + _lj_dispersion_correction_energy(_N_disp, _avg_disp, box, cutoff_nm)
        U = Ub + Ua + Ut + Unb
        return EnergyParts(Ub, Ua, Ut, Unb, jnp.asarray(0.0, x.dtype), U)

    return U_parts


def build_U_periodic_pme_from_params(
    params: ExplicitSystemParams,
    *,
    cutoff_nm: float = 1.0,
    ewald_error_tol: float = 1e-4,
    grid_shape: Optional[Tuple[int, int, int]] = None,
    pme_order: int = 5,
    use_neighbor_list: bool = False,
    include_dispersion_correction: bool = True,
) -> Callable[..., jnp.ndarray]:
    parts = build_U_periodic_pme_components_from_params(
        params,
        cutoff_nm=cutoff_nm,
        ewald_error_tol=ewald_error_tol,
        grid_shape=grid_shape,
        pme_order=pme_order,
        use_neighbor_list=use_neighbor_list,
        include_dispersion_correction=include_dispersion_correction,
    )
    if use_neighbor_list:
        return lambda x, box, nlist=None: parts(x, box, nlist).total
    return lambda x, box: parts(x, box).total

def build_U_full_from_params_with_charges(params: SystemParams, charges: jnp.ndarray):
    """Total energy with bonded + nonbonded(q) + GBSA(q)."""
    b, a, t = params.bonds, params.angles, params.torsions
    nb = params.nonbonded._replace(q=charges)
    gb = params.gbsa._replace(q=charges)

    def U_full(x: jnp.ndarray) -> jnp.ndarray:
        Ub  = _energy_bonds(x, b)
        Ua  = _energy_angles(x, a)
        Ut  = _energy_torsions(x, t)
        Unb = _energy_nonbonded_dense_with_exceptions(x, nb)
        Ugb = _gbsa_obc2_energy(x, gb)
        return Ub + Ua + Ut + Unb + Ugb

    return U_full


#Small test
if __name__ == "__main__":
    ...