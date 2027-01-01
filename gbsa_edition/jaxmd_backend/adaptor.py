# adaptor.py
from __future__ import annotations
from typing import Dict, Any, Tuple, Optional, NamedTuple
import xml.etree.ElementTree as ET
import numpy as np
import jax.numpy as jnp

class Bonds(NamedTuple):
    idx: jnp.ndarray  # shape (N_bonds, 2)
    k: jnp.ndarray    # shape (N_bonds,)
    r0: jnp.ndarray   # shape (N_bonds,)

class Angles(NamedTuple):
    idx: jnp.ndarray  # shape (N_angles, 3)
    k: jnp.ndarray    # shape (N_angles,)
    theta0: jnp.ndarray  # shape (N_angles,)

class Torsions(NamedTuple):
    idx: jnp.ndarray      # shape (N_torsions, 4)
    k: jnp.ndarray        # shape (N_torsions,)
    periodicity: jnp.ndarray  # shape (N_torsions,)
    phase: jnp.ndarray    # shape (N_torsions,)

class Nonbonded(NamedTuple):
    sigma: jnp.ndarray        # shape (N_particles,)
    epsilon: jnp.ndarray      # shape (N_particles,)
    q: jnp.ndarray            # shape (N_particles,)
    ex_pairs: jnp.ndarray     # shape (N_exceptions, 2)
    ex_lj_scale: jnp.ndarray  # shape (N_exceptions,)
    ex_q_scale: jnp.ndarray   # shape (N_exceptions,)

class GBSA(NamedTuple):
    q: jnp.ndarray            # shape (N_particles,)
    radius: jnp.ndarray       # shape (N_particles,)
    scale: jnp.ndarray        # shape (N_particles,)
    dielec_solvent: float
    dielec_solute: float
    salt_molar: float

class SystemParams(NamedTuple):
    N: int
    masses: jnp.ndarray               # shape (N,)
    bonds: Optional[Bonds]
    angles: Optional[Angles]
    torsions: Optional[Torsions]
    nonbonded: Nonbonded
    gbsa: GBSA
    box: Optional[jnp.ndarray] = None  # shape (3,), orthorhombic box lengths in nm; None = no PBC

class Constraints(NamedTuple):
    idx: jnp.ndarray       # shape (N_constraints, 2)
    distance: jnp.ndarray  # shape (N_constraints,), target distance in nm

class ExplicitSystemParams(NamedTuple):
    """
    Explicit-solvent system params: bonded (protein/ligand) + PBC nonbonded +
    rigid distance constraints (e.g. SETTLE water triangles). No GBSA field —
    explicit-solvent NPT doesn't use implicit solvent. Kept as its own type
    (rather than extending SystemParams/GBSA) so the implicit-solvent API is
    untouched.
    """
    N: int
    masses: jnp.ndarray                # shape (N,)
    bonds: Optional[Bonds]
    angles: Optional[Angles]
    torsions: Optional[Torsions]
    nonbonded: Nonbonded
    box: jnp.ndarray                   # shape (3,), orthorhombic box lengths in nm
    constraints: Optional[Constraints] # rigid distance constraints; None = none

# ---------- small dtype helpers ----------
def f32(x): return jnp.asarray(x, dtype=jnp.float32)
def i32(x): return jnp.asarray(x, dtype=jnp.int32)
def f64(x): return jnp.asarray(x, dtype=jnp.float64)
# ---------- XML utils ----------
def _get(root: ET.Element, path: str) -> Optional[ET.Element]:
    el = root.find(path)
    return el

def _findall(root: ET.Element, path: str):
    return root.findall(path)

# ---------- box vectors ----------
# OpenMM NonbondedForce.NonbondedMethod values (System XML "method" attribute).
# Only CutoffPeriodic/Ewald/PME/LJPME actually use the box; NoCutoff and
# CutoffNonPeriodic do not, even though XmlSerializer always emits a
# <PeriodicBoxVectors> block (a meaningless default) regardless of method.
_PERIODIC_NONBONDED_METHODS = {2, 3, 4, 5}  # CutoffPeriodic, Ewald, PME, LJPME


def _parse_box_vectors(root: ET.Element, *, orthorhombic_tol: float = 1e-6) -> Optional[np.ndarray]:
    """
    Parse <PeriodicBoxVectors><A .../><B .../><C .../></PeriodicBoxVectors> from
    an OpenMM System XML (as written by XmlSerializer.serialize(system)).

    Returns the (3,) diagonal edge lengths in nm, or None if the System's
    NonbondedForce doesn't actually use the box (NoCutoff/CutoffNonPeriodic —
    e.g. implicit-solvent/vacuum systems). XmlSerializer always writes a
    <PeriodicBoxVectors> block even then, so its mere presence is NOT a valid
    signal of periodicity; the NonbondedForce "method" attribute is.
    Only orthorhombic boxes (A, B, C axis-aligned) are supported right now —
    raises if the box is triclinic, since the PBC code in energy.py assumes a
    diagonal box.
    """
    nb_block = root.find("./Forces/Force[@type='NonbondedForce']")
    if nb_block is None:
        return None
    method = int(nb_block.attrib.get("method", 0))
    if method not in _PERIODIC_NONBONDED_METHODS:
        return None

    box_block = root.find("./PeriodicBoxVectors")
    if box_block is None:
        return None

    A = box_block.find("A").attrib
    B = box_block.find("B").attrib
    C = box_block.find("C").attrib
    vecs = np.array(
        [
            [float(A["x"]), float(A["y"]), float(A["z"])],
            [float(B["x"]), float(B["y"]), float(B["z"])],
            [float(C["x"]), float(C["y"]), float(C["z"])],
        ],
        dtype=np.float64,
    )

    off_diag = vecs - np.diag(np.diag(vecs))
    if np.any(np.abs(off_diag) > orthorhombic_tol):
        raise NotImplementedError(
            "Triclinic PeriodicBoxVectors found, but the jaxmd_backend PBC "
            "energy terms only support orthorhombic boxes so far."
        )

    return np.diag(vecs).astype(np.float32)


# ---------- core: XML -> params dict ----------
def xml_to_params(
    xml_text: str,
    *,
    strict_ex_sigma: bool = False,
    box_nm: Optional[np.ndarray] = None,
) -> Params:
    root = ET.fromstring(xml_text)

    # --- box vectors (None for vacuum/implicit-solvent System XML) ---
    if box_nm is None:
        box_nm = _parse_box_vectors(root)

    # --- N, masses ---
    parts = _findall(root, "./Particles/Particle")
    N = len(parts)
    masses = np.array([float(p.attrib["mass"]) for p in parts], dtype=np.float32)

    # --- Harmonic bonds ---
    bonds_block = _get(root, "./Forces/Force[@type='HarmonicBondForce']")
    if bonds_block is not None:
        idx_b, k_b, r0_b = [], [], []
        bonds_container = bonds_block.find("Bonds")
        iterable = bonds_container.iter("Bond") if bonds_container is not None else bonds_block.iter("Bond")
        for b in iterable:
            i = int(b.attrib["p1"]); j = int(b.attrib["p2"])
            idx_b.append((i, j))
            r0_b.append(float(b.attrib.get("length", b.attrib.get("d"))))  # support "length" or "d"
            k_b.append(float(b.attrib["k"]))
        
        bonds = Bonds(
            idx=i32(idx_b),
            k=f32(k_b),
            r0=f32(r0_b),
        )
    else:
        bonds = None

    # --- Harmonic angles ---
    ang_block = _get(root, "./Forces/Force[@type='HarmonicAngleForce']")
    if ang_block is not None:
        idx_a, k_a, th0 = [], [], []
        angles_container = ang_block.find("Angles")
        iterable = angles_container.iter("Angle") if angles_container is not None else ang_block.iter("Angle")
        for a in iterable:
            ia = int(a.attrib["p1"]); ib = int(a.attrib["p2"]); ic = int(a.attrib["p3"])
            idx_a.append((ia, ib, ic))
            th0.append(float(a.attrib.get("theta", a.attrib.get("a"))))  # support "theta" or "a"
            k_a.append(float(a.attrib["k"]))
        angles = Angles(
            idx=i32(idx_a),
            k=f32(k_a),
            theta0=f32(th0),
        )
    else:
        angles = None

    # --- Periodic torsions ---
    tor_block = _get(root, "./Forces/Force[@type='PeriodicTorsionForce']")
    if tor_block is not None:
        idx_t, k_t, n_t, ph_t = [], [], [], []
        tors_container = tor_block.find("Torsions")
        iterable = tors_container.iter("Torsion") if tors_container is not None else tor_block.iter("Torsion")
        for t in iterable:
            i = int(t.attrib["p1"]); j = int(t.attrib["p2"])
            k = int(t.attrib["p3"]); l = int(t.attrib["p4"])
            idx_t.append((i, j, k, l))
            k_t.append(float(t.attrib["k"]))
            n_t.append(int(t.attrib["periodicity"]))
            ph_t.append(float(t.attrib["phase"]))
        torsions = Torsions(
            idx=i32(idx_t),
            k=f32(k_t),
            periodicity=i32(n_t),
            phase=f32(ph_t),
        )
    else:
        torsions = None

    # --- Nonbonded particles ---
    nb_block = _get(root, "./Forces/Force[@type='NonbondedForce']")
    if nb_block is None:
        raise ValueError("NonbondedForce not found in XML.")

    sigma = np.zeros(N, dtype=np.float32)
    epsilon = np.zeros(N, dtype=np.float32)
    q = np.zeros(N, dtype=np.float32)

    particles_container = nb_block.find("Particles")
    iterable = particles_container.iter("Particle") if particles_container is not None else nb_block.iter("Particle")
    for i, p in enumerate(iterable):
        # FIX 2: accept both OpenMM attribute spellings
        q[i] = float(p.attrib.get("q", p.attrib.get("charge")))
        sigma[i] = float(p.attrib.get("sigma", p.attrib.get("sig")))
        epsilon[i] = float(p.attrib.get("epsilon", p.attrib.get("eps")))

    # --- Exceptions => scale factors for 1–4 terms ---
    ex_pairs, ex_lj_scale, ex_q_scale = [], [], []

    # Precompute default mixed LJ (Lorentz–Berthelot)
    sigma_mix = 0.5 * (sigma[:, None] + sigma[None, :])
    eps_mix = np.sqrt(epsilon[:, None] * epsilon[None, :])

    ex_container = nb_block.find("Exceptions")
    ex_iter = ex_container.iter("Exception") if ex_container is not None else nb_block.iter("Exception")
    for ex in ex_iter:
        i = int(ex.attrib["p1"]); j = int(ex.attrib["p2"])
        cp = float(ex.attrib.get("chargeProd", ex.attrib.get("q", "0.0")))
        sig_ex = float(ex.attrib.get("sigma", ex.attrib.get("sig", "0")))
        eps_ex = float(ex.attrib.get("epsilon", ex.attrib.get("eps", "0")))

        cp_default = float(q[i] * q[j])
        sig_default = float(sigma_mix[i, j])
        eps_default = float(eps_mix[i, j])

        # q scale
        s_q = (cp / cp_default) if abs(cp_default) > 0 else (0.0 if cp == 0.0 else 1.0)

        # LJ scale
        if strict_ex_sigma and abs(sig_ex - sig_default) > 1e-8:
            raise ValueError(f"Exception sigma differs for pair ({i},{j}): {sig_ex} vs {sig_default}")
        s_lj = (eps_ex / eps_default) if eps_default > 0.0 else (0.0 if eps_ex == 0.0 else 1.0)

        ex_pairs.append((i, j))
        ex_q_scale.append(s_q)
        ex_lj_scale.append(s_lj)

    nonbonded = Nonbonded(
        sigma=f32(sigma),
        epsilon=f32(epsilon),
        q=f32(q),
        ex_pairs=i32(ex_pairs),
        ex_lj_scale=f32(ex_lj_scale),
        ex_q_scale=f32(ex_q_scale),
    )

    # --- GB / GBSA ---
    gb_block = _get(root, "./Forces/Force[@type='GBSAOBCForce']")
    is_obc = gb_block is not None
    if not is_obc:
        gb_block = _get(root, "./Forces/Force[@type='CustomGBForce']")
    if gb_block is None:
        raise ValueError("Neither GBSAOBCForce nor CustomGBForce found in XML.")

    dielec_solute = float(gb_block.attrib.get("soluteDielectric", 1.0))
    dielec_solvent = float(gb_block.attrib.get("solventDielectric", 78.5))
    salt_molar = float(gb_block.attrib.get("salt", 0.0))

    gb_q = np.zeros(N, dtype=np.float32)
    gb_r = np.zeros(N, dtype=np.float32)
    gb_sc = np.zeros(N, dtype=np.float32)

    if is_obc:
        # OBC stores per-particle as q/radius/scale
        for i, p in enumerate(gb_block.iter("Particle")):
            gb_q[i] = float(p.attrib["q"])
            gb_r[i] = float(p.attrib["radius"])
            gb_sc[i] = float(p.attrib["scale"])
    else:
        particles_container = gb_block.find("Particles")
        iterable = particles_container.iter("Particle") if particles_container is not None else gb_block.iter("Particle")
        for i, p in enumerate(iterable):
            gb_q[i] = float(p.attrib.get("param1"))  # charge
            gb_r[i] = float(p.attrib.get("param2"))  # "or" (intrinsic radius)
            gb_sc[i] = float(p.attrib.get("param3")) # "sr" (scale-like parameter)

    gbsa = GBSA(
        q=f32(gb_q),
        radius=f32(gb_r),
        scale=f32(gb_sc),
        dielec_solvent=dielec_solvent,
        dielec_solute=dielec_solute,
        salt_molar=salt_molar,
    )

    params = SystemParams(
        N=N,
        masses=f32(masses),
        bonds=bonds,
        angles=angles,
        torsions=torsions,
        nonbonded=nonbonded,
        gbsa=gbsa,
        box=f32(box_nm) if box_nm is not None else None,
    )
    return params


# ---------- core: XML -> explicit-solvent params (no GBSA, has box + constraints) ----------
def xml_to_explicit_params(
    xml_text: str,
    *,
    strict_ex_sigma: bool = False,
    box_nm: Optional[np.ndarray] = None,
) -> ExplicitSystemParams:
    """
    Parse an OpenMM System XML for an explicit-solvent (periodic) system into
    ExplicitSystemParams: bonded + PBC nonbonded + rigid distance constraints
    (e.g. SETTLE water triangles). No GBSA block is read or required — unlike
    xml_to_params, this path is for systems with no GBSAOBCForce/CustomGBForce
    at all (e.g. GAFF+TIP3P explicit-solvent System XML).

    Kept fully separate from xml_to_params (rather than making its GBSA block
    optional) so the implicit-solvent parsing path is untouched.
    """
    root = ET.fromstring(xml_text)

    if box_nm is None:
        box_nm = _parse_box_vectors(root)
    if box_nm is None:
        raise ValueError(
            "No periodic box found: xml_to_explicit_params requires a System "
            "XML whose NonbondedForce uses a periodic method "
            "(CutoffPeriodic/Ewald/PME/LJPME)."
        )

    # --- N, masses ---
    parts = _findall(root, "./Particles/Particle")
    N = len(parts)
    masses = np.array([float(p.attrib["mass"]) for p in parts], dtype=np.float32)

    # --- Harmonic bonds ---
    bonds_block = _get(root, "./Forces/Force[@type='HarmonicBondForce']")
    if bonds_block is not None:
        idx_b, k_b, r0_b = [], [], []
        bonds_container = bonds_block.find("Bonds")
        iterable = bonds_container.iter("Bond") if bonds_container is not None else bonds_block.iter("Bond")
        for b in iterable:
            i = int(b.attrib["p1"]); j = int(b.attrib["p2"])
            idx_b.append((i, j))
            r0_b.append(float(b.attrib.get("length", b.attrib.get("d"))))
            k_b.append(float(b.attrib["k"]))
        bonds = Bonds(idx=i32(idx_b), k=f32(k_b), r0=f32(r0_b))
    else:
        bonds = None

    # --- Harmonic angles ---
    ang_block = _get(root, "./Forces/Force[@type='HarmonicAngleForce']")
    if ang_block is not None:
        idx_a, k_a, th0 = [], [], []
        angles_container = ang_block.find("Angles")
        iterable = angles_container.iter("Angle") if angles_container is not None else ang_block.iter("Angle")
        for a in iterable:
            ia = int(a.attrib["p1"]); ib = int(a.attrib["p2"]); ic = int(a.attrib["p3"])
            idx_a.append((ia, ib, ic))
            th0.append(float(a.attrib.get("theta", a.attrib.get("a"))))
            k_a.append(float(a.attrib["k"]))
        angles = Angles(idx=i32(idx_a), k=f32(k_a), theta0=f32(th0))
    else:
        angles = None

    # --- Periodic torsions ---
    tor_block = _get(root, "./Forces/Force[@type='PeriodicTorsionForce']")
    if tor_block is not None:
        idx_t, k_t, n_t, ph_t = [], [], [], []
        tors_container = tor_block.find("Torsions")
        iterable = tors_container.iter("Torsion") if tors_container is not None else tor_block.iter("Torsion")
        for t in iterable:
            i = int(t.attrib["p1"]); j = int(t.attrib["p2"])
            k = int(t.attrib["p3"]); l = int(t.attrib["p4"])
            idx_t.append((i, j, k, l))
            k_t.append(float(t.attrib["k"]))
            n_t.append(int(t.attrib["periodicity"]))
            ph_t.append(float(t.attrib["phase"]))
        torsions = Torsions(idx=i32(idx_t), k=f32(k_t), periodicity=i32(n_t), phase=f32(ph_t))
    else:
        torsions = None

    # --- Nonbonded particles ---
    nb_block = _get(root, "./Forces/Force[@type='NonbondedForce']")
    if nb_block is None:
        raise ValueError("NonbondedForce not found in XML.")

    sigma = np.zeros(N, dtype=np.float32)
    epsilon = np.zeros(N, dtype=np.float32)
    q = np.zeros(N, dtype=np.float32)

    particles_container = nb_block.find("Particles")
    iterable = particles_container.iter("Particle") if particles_container is not None else nb_block.iter("Particle")
    for i, p in enumerate(iterable):
        q[i] = float(p.attrib.get("q", p.attrib.get("charge")))
        sigma[i] = float(p.attrib.get("sigma", p.attrib.get("sig")))
        epsilon[i] = float(p.attrib.get("epsilon", p.attrib.get("eps")))

    # --- Exceptions => scale factors for 1-4 terms ---
    ex_pairs, ex_lj_scale, ex_q_scale = [], [], []
    sigma_mix = 0.5 * (sigma[:, None] + sigma[None, :])
    eps_mix = np.sqrt(epsilon[:, None] * epsilon[None, :])

    ex_container = nb_block.find("Exceptions")
    ex_iter = ex_container.iter("Exception") if ex_container is not None else nb_block.iter("Exception")
    for ex in ex_iter:
        i = int(ex.attrib["p1"]); j = int(ex.attrib["p2"])
        cp = float(ex.attrib.get("chargeProd", ex.attrib.get("q", "0.0")))
        sig_ex = float(ex.attrib.get("sigma", ex.attrib.get("sig", "0")))
        eps_ex = float(ex.attrib.get("epsilon", ex.attrib.get("eps", "0")))

        cp_default = float(q[i] * q[j])
        sig_default = float(sigma_mix[i, j])
        eps_default = float(eps_mix[i, j])

        s_q = (cp / cp_default) if abs(cp_default) > 0 else (0.0 if cp == 0.0 else 1.0)
        if strict_ex_sigma and abs(sig_ex - sig_default) > 1e-8:
            raise ValueError(f"Exception sigma differs for pair ({i},{j}): {sig_ex} vs {sig_default}")
        s_lj = (eps_ex / eps_default) if eps_default > 0.0 else (0.0 if eps_ex == 0.0 else 1.0)

        ex_pairs.append((i, j))
        ex_q_scale.append(s_q)
        ex_lj_scale.append(s_lj)

    nonbonded = Nonbonded(
        sigma=f32(sigma),
        epsilon=f32(epsilon),
        q=f32(q),
        ex_pairs=i32(ex_pairs),
        ex_lj_scale=f32(ex_lj_scale),
        ex_q_scale=f32(ex_q_scale),
    )

    # --- Rigid distance constraints (e.g. SETTLE water triangles) ---
    constraints_block = root.find("./Constraints")
    if constraints_block is not None:
        idx_c, d_c = [], []
        for c in constraints_block.iter("Constraint"):
            i = int(c.attrib["p1"]); j = int(c.attrib["p2"])
            idx_c.append((i, j))
            d_c.append(float(c.attrib["d"]))
        constraints = Constraints(idx=i32(idx_c), distance=f32(d_c))
    else:
        constraints = None

    return ExplicitSystemParams(
        N=N,
        masses=f32(masses),
        bonds=bonds,
        angles=angles,
        torsions=torsions,
        nonbonded=nonbonded,
        box=f32(box_nm),
        constraints=constraints,
    )


# ---------- small test ----------
if __name__ == "__main__":
    ...
