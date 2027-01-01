# explicit_solvent/mm.py
# OpenMM backend for GAFF+TIP3P explicit-solvent workflows.
# Provides:
#   ExplicitSolventFactory  – build, solvate, and serialize a single-molecule system
#   ExplicitSolventSampler  – load serialized artifacts, set ligand charges, run NPT/NVT MD,
#                             and return (ligand_coords, all_coords) per frame

from __future__ import annotations
from io import StringIO
from typing import Optional, Tuple
import numpy as np
import openmm as mm
from openmm import unit as u, XmlSerializer
from openmm.app import (
    ForceField,
    Modeller,
    PDBFile,
    Simulation,
    PME,
    NoCutoff,
    HBonds,
    AllBonds,
    Topology as OMTopology,
)
from openmmforcefields.generators import GAFFTemplateGenerator
from openff.toolkit.topology import Molecule as OFFMolecule
from openff.units import unit as OFFU

try:
    from .config import ExplicitFactoryConfig, ExplicitSamplerConfig
except ImportError:
    from config import ExplicitFactoryConfig, ExplicitSamplerConfig


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _nonbonded_method(name: str):
    return {"PME": PME, "NoCutoff": NoCutoff}[name]


def _constraints(name: Optional[str]):
    if name is None:
        return None
    return {"HBonds": HBonds, "AllBonds": AllBonds}[name]


def _find_nonbonded(system: mm.System) -> mm.NonbondedForce:
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            return f
    raise ValueError("No NonbondedForce found in System.")


def _set_ligand_charges(
    system: mm.System,
    context: Optional[mm.Context],
    q_e: np.ndarray,
    lig_indices: np.ndarray,
) -> None:
    """
    Update NonbondedForce charges for the ligand atoms (given by lig_indices) AND
    rescale 1–4 exception charge products that involve at least one ligand atom to
    preserve the original GAFF 1–4 electrostatic scaling factor.

        new_chargeprod = scale * new_q_i * new_q_j

    where scale = old_chargeprod / (old_q_i * old_q_j) from the initial build.
    """
    q_e = np.asarray(q_e, dtype=float).reshape(-1)
    if q_e.size != lig_indices.size:
        raise ValueError(
            f"len(q_e)={q_e.size} must match len(lig_indices)={lig_indices.size}"
        )

    nb = _find_nonbonded(system)
    n_total = nb.getNumParticles()

    # Build full charge array (ligand atoms updated, water/ions unchanged)
    old_q = np.empty(n_total, dtype=float)
    new_q = np.empty(n_total, dtype=float)
    for i in range(n_total):
        qi, _, _ = nb.getParticleParameters(i)
        old_q[i] = float(qi.value_in_unit(u.elementary_charge))
        new_q[i] = old_q[i]
    for local_i, global_i in enumerate(lig_indices):
        new_q[global_i] = q_e[local_i]
    lig_index_set = set(int(i) for i in lig_indices)

    # Rescale exception charge products -- only for exceptions that actually
    # involve a ligand atom (water/ion-only exceptions never change, since
    # their charges are untouched here) and whose chargeProd is actually
    # nonzero (baseline==0 always keeps new_cp==old_cp, a guaranteed no-op).
    # Touching EVERY exception unconditionally (including thousands of
    # unrelated water exclusions, previously done via
    # range(nb.getNumExceptions())) is not just wasteful: on OpenMM's CUDA
    # platform it can outright crash for systems whose NonbondedForce has NO
    # nonzero-interaction exceptions anywhere (common for small/rigid
    # ligands like "C(Br)Br", where every ligand-ligand pair is a pure
    # exclusion, same as TIP3P's own internal exclusions) --
    # updateParametersInContext then raises "Error uploading array: the
    # specified vector does not match the size of the array", reproduced in
    # isolation touching even a single such exception to its own unchanged
    # value (see repro_cuda_bug*.py). Skipping genuinely-unchanged
    # exceptions avoids ever calling setExceptionParameters in that case,
    # sidestepping the CUDA kernel's exception-buffer bug entirely.
    for k in range(nb.getNumExceptions()):
        p1, p2, chargeprod, sig_e, eps_e = nb.getExceptionParameters(k)
        if p1 not in lig_index_set and p2 not in lig_index_set:
            continue  # water/ion-only exception -- never changes
        old_cp = float(chargeprod.value_in_unit(u.elementary_charge**2))
        if old_cp == 0.0:
            continue  # baseline==0 always keeps new_cp==old_cp -- no-op
        baseline = old_q[p1] * old_q[p2]
        scale = old_cp / baseline
        new_cp = scale * (new_q[p1] * new_q[p2])
        nb.setExceptionParameters(
            k, p1, p2, new_cp * (u.elementary_charge**2), sig_e, eps_e
        )

    # Set new per-particle charges
    for i in range(n_total):
        _, sigma_i, eps_i = nb.getParticleParameters(i)
        nb.setParticleParameters(i, new_q[i] * u.elementary_charge, sigma_i, eps_i)

    # No live context (ExplicitSolventSampler with lazy_context): the next
    # Context is built from `system`, which now carries the new charges.
    if context is not None:
        nb.updateParametersInContext(context)


# ---------------------------------------------------------------------------
# ExplicitSolventFactory
# ---------------------------------------------------------------------------

class ExplicitSolventFactory:
    """
    Build a single-molecule GAFF+TIP3P solvated System from an OpenFF Molecule.

    After construction the following are available:
        factory.to_xml()            → serialized System XML (str)
        factory.to_pdb_text()       → PDB-format topology (str)
        factory.positions_nm()      → all-atom positions (np.ndarray, shape (N_total, 3))
        factory.n_ligand_atoms      → number of ligand (heavy+H) atoms (int)
        factory.ligand_atom_indices → indices into the combined topology (np.ndarray, int32)
        factory.ligand_charges_e    → GAFF partial charges in elementary charge (np.ndarray, float32)
    """

    def __init__(
        self,
        off_mol: OFFMolecule,
        config: Optional[ExplicitFactoryConfig] = None,
    ):
        if off_mol.conformers is None or len(off_mol.conformers) == 0:
            raise ValueError("OFFMolecule must have at least one conformer.")
        self.cfg = config or ExplicitFactoryConfig()
        self.off_mol = off_mol

        # ── Step 1: GAFF ligand topology + positions ──────────────────────────
        omm_lig_top: OMTopology = off_mol.to_topology().to_openmm()
        lig_pos_nm = np.asarray(
            off_mol.conformers[0].m_as(OFFU.nanometer), dtype=np.float64, order="C"
        )
        # PDBFile.writeFile expects Angstroms
        lig_pos_ang = lig_pos_nm * 10.0

        self.n_ligand_atoms: int = omm_lig_top.getNumAtoms()

        # ── Step 2: ForceField with GAFF + water model ────────────────────────
        gaff = GAFFTemplateGenerator(
            molecules=[off_mol], forcefield=self.cfg.gaff_version
        )
        ff = ForceField(self.cfg.water_ff_xml)
        ff.registerTemplateGenerator(gaff.generator)

        # ── Step 3: Solvate ───────────────────────────────────────────────────
        modeller = Modeller(omm_lig_top, lig_pos_ang * u.angstrom)
        modeller.addSolvent(
            ff,
            model=self.cfg.water_model,
            padding=self.cfg.padding_nm * u.nanometer,
            ionicStrength=self.cfg.ionic_strength_M * u.molar,
        )
        solvated_top = modeller.topology
        solvated_pos = modeller.positions  # OpenMM Quantity in nm

        # Ligand atoms are always the first n_ligand_atoms in the combined topology
        self.ligand_atom_indices: np.ndarray = np.arange(
            self.n_ligand_atoms, dtype=np.int32
        )

        # ── Step 4: Create System ─────────────────────────────────────────────
        nb_method = _nonbonded_method(self.cfg.nonbonded_method)
        constraints = _constraints(self.cfg.constraints)
        hmr_mass = (
            self.cfg.hmr_mass * u.amu
            if self.cfg.hmr_mass is not None and self.cfg.hmr_mass > 0.0
            else None
        )
        self.system = ff.createSystem(
            solvated_top,
            nonbondedMethod=nb_method,
            nonbondedCutoff=self.cfg.nonbonded_cutoff_nm * u.nanometer,
            constraints=constraints,
            hydrogenMass=hmr_mass,
        )

        self._topology = solvated_top
        self._positions = solvated_pos  # OpenMM Quantity (nm)

        # ── Step 5: Extract ligand GAFF charges ───────────────────────────────
        nb = _find_nonbonded(self.system)
        nb.setEwaldErrorTolerance(self.cfg.ewald_error_tolerance)
        self.ligand_charges_e: np.ndarray = np.array(
            [
                nb.getParticleParameters(int(i))[0].value_in_unit(u.elementary_charge)
                for i in self.ligand_atom_indices
            ],
            dtype=np.float32,
        )

        # ── Step 6: Optional energy minimization ──────────────────────────────
        if self.cfg.minimize:
            integrator = mm.VerletIntegrator(1.0 * u.femtosecond)
            if self.cfg.minimize_platform.upper() == "CUDA":
                platform = mm.Platform.getPlatformByName("CUDA")
                props = {"CudaPrecision": "single"}
                sim = Simulation(self._topology, self.system, integrator, platform, props)
            else:
                platform = mm.Platform.getPlatformByName("CPU")
                sim = Simulation(self._topology, self.system, integrator, platform)
            sim.context.setPositions(self._positions)
            try:
                sim.minimizeEnergy()
                state = sim.context.getState(getPositions=True)
                self._positions = state.getPositions(asNumpy=False)
            except Exception:
                pass
            del sim

    # ── Serialization ──────────────────────────────────────────────────────

    def to_xml(self) -> str:
        return XmlSerializer.serialize(self.system)

    def to_pdb_text(self) -> str:
        sio = StringIO()
        pos_ang = np.asarray(
            self._positions.value_in_unit(u.angstrom), dtype=np.float64
        )
        PDBFile.writeFile(self._topology, pos_ang * u.angstrom, sio, keepIds=True)
        return sio.getvalue()

    def positions_nm(self) -> np.ndarray:
        """All-atom positions in nanometers, shape (N_total, 3), float32."""
        pos = self._positions
        if isinstance(pos, u.Quantity):
            arr = pos.value_in_unit(u.nanometer)
        else:
            arr = np.asarray(pos)
        return np.asarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# ExplicitSolventSampler
# ---------------------------------------------------------------------------

class ExplicitSolventSampler:
    """
    NPT (or NVT) molecular dynamics sampler for the fully-coupled explicit-solvent
    system. Designed for use in the charge-optimization training loop.

    Usage
    -----
        sampler = ExplicitSolventSampler(
            xml_text, pdb_topology=pdb_str, init_positions_nm=pos_nm,
            n_ligand_atoms=n_lig, config=ExplicitSamplerConfig(...)
        )
        sampler.set_charges(q_pred)
        lig_coords, all_coords = sampler.sample()
        # lig_coords : (n_samples, n_lig, 3) float32 nm
        # all_coords : (n_samples, N_total, 3) float32 nm

    The caller is responsible for computing the per-frame electrostatic potential
    φ_i from all_coords (ligand + water positions + charges) for the loss function.

    For the PBC/PME-consistent explicit-solvent training pipeline (NPT, where
    the box volume fluctuates every frame), use sample_pbc() instead of
    sample() to also record each frame's box vectors, and pair it with
    build_pme_energy_fn() below rather than compute_elec_potential[s_batch].
    """

    def __init__(
        self,
        xml_text: str,
        *,
        pdb_topology: Optional[str] = None,
        topology: Optional[OMTopology] = None,
        init_positions_nm: np.ndarray,
        n_ligand_atoms: int,
        config: Optional[ExplicitSamplerConfig] = None,
    ):
        if (pdb_topology is None) == (topology is None):
            raise ValueError(
                "Provide exactly one of (pdb_topology, topology). "
                "Prefer pdb_topology (string) for multiprocess safety."
            )

        self.cfg = config or ExplicitSamplerConfig()
        self.n_lig = int(n_ligand_atoms)
        self.system = XmlSerializer.deserialize(xml_text)

        if pdb_topology is not None:
            pdb = PDBFile(StringIO(pdb_topology))
            self.topology = pdb.topology
        else:
            self.topology = topology

        init_positions_nm = np.asarray(init_positions_nm, dtype=np.float64)
        if init_positions_nm.ndim != 2 or init_positions_nm.shape[1] != 3:
            raise ValueError("init_positions_nm must have shape (N_total, 3)")
        self.init_positions = init_positions_nm * u.nanometer
        self.n_total = init_positions_nm.shape[0]

        # Cache water (non-ligand) charges from the system for φ computation
        nb = _find_nonbonded(self.system)
        self._all_charges_e: np.ndarray = np.array(
            [
                nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                for i in range(nb.getNumParticles())
            ],
            dtype=np.float32,
        )

        # Add MonteCarloBarostat for NPT once, before building the context.
        # Must happen here (not inside _initialize_simulation) so re-creating the
        # context via reset_context() doesn't add a second barostat.
        if self.cfg.pressure_bar is not None:
            barostat = mm.MonteCarloBarostat(
                self.cfg.pressure_bar * u.bar,
                self.cfg.temperature_K * u.kelvin,
            )
            self.system.addForce(barostat)

        # lazy_context: no Context until the first sample, and none between
        # samples -- _saved_state carries the trajectory across instead.
        self._lazy = bool(getattr(self.cfg, "lazy_context", False))
        self._saved_state: Optional[mm.State] = None
        if not self._lazy:
            self._initialize_simulation()

    def _ensure_simulation(self) -> None:
        """Lazy mode: build the Context, resuming from the saved State if any."""
        if hasattr(self, "_sim"):
            return
        self._initialize_simulation(state=self._saved_state)

    def _release_simulation(self) -> None:
        """Lazy mode: save the State and free the Context (and its GPU memory)."""
        if not self._lazy or not hasattr(self, "_sim"):
            return
        self._saved_state = self._sim.context.getState(
            getPositions=True, getVelocities=True, getParameters=True
        )
        del self._sim.context
        del self._sim

    def _initialize_simulation(self, state: Optional[mm.State] = None) -> None:
        """
        Create or re-create the OpenMM Simulation context (no force mutations).
        With `state`, resume from it; otherwise start from init_positions.
        """
        if hasattr(self, "_sim"):
            try:
                del self._sim.context
                del self._sim
            except Exception:
                pass

        integrator = mm.LangevinMiddleIntegrator(
            self.cfg.temperature_K * u.kelvin,
            (1.0 / self.cfg.friction_ps) / u.picosecond,
            self.cfg.timestep_fs * u.femtosecond,
        )
        if self.cfg.seed is not None:
            integrator.setRandomNumberSeed(self.cfg.seed)

        if self.cfg.platform.upper() == "CUDA":
            platform = mm.Platform.getPlatformByName("CUDA")
            props = {"CudaPrecision": self.cfg.cuda_precision}
            self._sim = Simulation(
                self.topology, self.system, integrator, platform, props
            )
        else:
            platform = mm.Platform.getPlatformByName("CPU")
            self._sim = Simulation(self.topology, self.system, integrator, platform)

        if state is not None:
            self._sim.context.setState(state)
            return

        self._sim.context.setPositions(self.init_positions)
        self._sim.context.setVelocitiesToTemperature(
            self.cfg.temperature_K * u.kelvin
        )

        if self.cfg.minimize:
            try:
                self._sim.minimizeEnergy()
            except Exception:
                pass

    def __enter__(self) -> "ExplicitSolventSampler":
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            del self._sim.context
            del self._sim
        except Exception:
            pass

    # ── Public API ────────────────────────────────────────────────────────────

    def set_charges(self, q_e: np.ndarray) -> None:
        """
        Update the NonbondedForce charges for the first n_ligand_atoms atoms
        (the GAFF ligand) with new values q_e (elementary charge units).
        Also updates the cached _all_charges_e used for φ computation.
        """
        q_e = np.asarray(q_e, dtype=float).reshape(-1)
        lig_indices = np.arange(self.n_lig, dtype=np.int32)
        context = self._sim.context if hasattr(self, "_sim") else None
        _set_ligand_charges(self.system, context, q_e, lig_indices)
        self._all_charges_e[:self.n_lig] = q_e.astype(np.float32)

    def get_charges(self) -> np.ndarray:
        """Return current ligand charges (elementary charge, float32, shape (n_lig,))."""
        nb = _find_nonbonded(self.system)
        return np.array(
            [
                nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                for i in range(self.n_lig)
            ],
            dtype=np.float32,
        )

    def sample(
        self,
        n_samples: Optional[int] = None,
        thin: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run MD and collect frames.

        Returns
        -------
        lig_coords : np.ndarray, shape (n_samples, n_lig, 3), float32, nanometers
            Ligand atom positions for each saved frame.
        all_coords : np.ndarray, shape (n_samples, N_total, 3), float32, nanometers
            All-atom (ligand + solvent) positions; used downstream to compute
            the electrostatic potential φ_i at each ligand atom.
        """
        self._ensure_simulation()
        try:
            return self._sample(n_samples, thin)
        finally:
            self._release_simulation()

    def _sample(
        self, n_samples: Optional[int], thin: Optional[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = int(n_samples or self.cfg.n_samples)
        thin = int(thin or self.cfg.thin)

        if self.cfg.warmup_steps > 0:
            self._sim.step(self.cfg.warmup_steps)

        lig_coords = np.empty((n_samples, self.n_lig, 3), dtype=np.float32)
        all_coords = np.empty((n_samples, self.n_total, 3), dtype=np.float32)

        for i in range(n_samples):
            if i > 0 and thin > 0:
                self._sim.step(thin)
            state = self._sim.context.getState(getPositions=True)
            pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer).astype(
                np.float32, copy=False
            )
            lig_coords[i] = pos[: self.n_lig]
            all_coords[i] = pos
            del state

        return lig_coords, all_coords

    def sample_pbc(
        self,
        n_samples: Optional[int] = None,
        thin: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Same as sample(), but also records each frame's periodic box vectors.

        Under NPT (the default; see ExplicitSamplerConfig.pressure_bar) the box
        volume fluctuates every frame via the MonteCarloBarostat, so a single
        static box cannot be assumed when later computing PBC-aware energies —
        this is the entry point for the PME-consistent explicit-solvent
        pipeline (see build_pme_energy_fn), which needs a box per frame.

        Returns
        -------
        lig_coords  : (n_samples, n_lig, 3) float32 nm
        all_coords  : (n_samples, N_total, 3) float32 nm
        box_vectors : (n_samples, 3, 3) float32 nm — periodic box per frame
        """
        self._ensure_simulation()
        try:
            return self._sample_pbc(n_samples, thin)
        finally:
            self._release_simulation()

    def _sample_pbc(
        self, n_samples: Optional[int], thin: Optional[int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples = int(n_samples or self.cfg.n_samples)
        thin = int(thin or self.cfg.thin)

        if self.cfg.warmup_steps > 0:
            self._sim.step(self.cfg.warmup_steps)

        lig_coords = np.empty((n_samples, self.n_lig, 3), dtype=np.float32)
        all_coords = np.empty((n_samples, self.n_total, 3), dtype=np.float32)
        box_vectors = np.empty((n_samples, 3, 3), dtype=np.float32)

        for i in range(n_samples):
            if i > 0 and thin > 0:
                self._sim.step(thin)
            state = self._sim.context.getState(getPositions=True)
            pos = state.getPositions(asNumpy=True).value_in_unit(u.nanometer).astype(
                np.float32, copy=False
            )
            box = np.asarray(
                state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer),
                dtype=np.float32,
            )
            lig_coords[i] = pos[: self.n_lig]
            all_coords[i] = pos
            box_vectors[i] = box
            del state

        return lig_coords, all_coords, box_vectors

    def reset_context(self) -> None:
        """Recreate the simulation context to free accumulated memory."""
        import gc
        try:
            if hasattr(self, "_sim") and hasattr(self._sim, "context"):
                self._sim.context.reinitialize(preserveState=False)
                del self._sim.context
            if hasattr(self, "_sim"):
                del self._sim
        except Exception as e:
            print(f"Warning during context cleanup: {e}")
        gc.collect()
        self._saved_state = None
        if not self._lazy:
            self._initialize_simulation()


# ---------------------------------------------------------------------------
# Electrostatic potential helper (used by loss / dataset)
# ---------------------------------------------------------------------------

COUL_K = 138.935456  # kJ mol^-1 nm e^-2


def compute_elec_potential(
    all_coords_nm: np.ndarray,
    all_charges_e: np.ndarray,
    n_lig: int,
    cutoff_nm: Optional[float] = None,
) -> np.ndarray:
    """
    Compute the real-space electrostatic potential at each ligand atom from all
    other atoms (water + other ligand atoms).

        φ_i = Σ_{j ≠ i} COUL_K · q_j / r_ij    [kJ mol^-1 e^-1]

    Parameters
    ----------
    all_coords_nm  : (N_total, 3) float, positions in nm
    all_charges_e  : (N_total,)   float, partial charges in e
    n_lig          : int, first n_lig atoms are the ligand
    cutoff_nm      : optional real-space cutoff (None → no cutoff; recommended: match PME cutoff)

    Returns
    -------
    phi : (n_lig,) float32  in kJ mol^-1 e^-1
    """
    lig_pos = all_coords_nm[:n_lig]           # (n_lig, 3)
    env_pos = all_coords_nm[n_lig:]           # (N_env, 3)
    env_q = all_charges_e[n_lig:]             # (N_env,)

    diff = lig_pos[:, None, :] - env_pos[None, :, :]   # (n_lig, N_env, 3)
    r = np.sqrt(np.maximum(np.sum(diff**2, axis=-1), 1e-20))  # (n_lig, N_env)

    if cutoff_nm is not None:
        mask = r < cutoff_nm
        phi = COUL_K * np.sum(np.where(mask, env_q[None, :] / r, 0.0), axis=-1)
    else:
        phi = COUL_K * np.sum(env_q[None, :] / r, axis=-1)

    # Add intramolecular ligand contribution (i ≠ j, both ligand)
    lig_q = all_charges_e[:n_lig]
    lig_diff = lig_pos[:, None, :] - lig_pos[None, :, :]   # (n_lig, n_lig, 3)
    lig_r = np.sqrt(np.maximum(np.sum(lig_diff**2, axis=-1), 1e-20))
    np.fill_diagonal(lig_r, np.inf)  # exclude self
    phi += COUL_K * np.sum(lig_q[None, :] / lig_r, axis=-1)

    return phi.astype(np.float32)


def charges_from_xml(system_xml: str) -> np.ndarray:
    """
    Extract all-atom charges (elementary charge units) from a serialized
    OpenMM System XML without creating a Simulation context.

    Returns (N_total,) float32.
    """
    system = XmlSerializer.deserialize(system_xml)
    nb = _find_nonbonded(system)
    return np.array(
        [
            nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
            for i in range(nb.getNumParticles())
        ],
        dtype=np.float32,
    )


def compute_elec_potentials_batch(
    all_coords_nm: np.ndarray,
    all_charges_e: np.ndarray,
    n_lig: int,
    cutoff_nm: Optional[float] = None,
) -> np.ndarray:
    """
    Vectorised version over a trajectory.

    Parameters
    ----------
    all_coords_nm : (M, N_total, 3) float
    all_charges_e : (N_total,) float
    n_lig         : int

    Returns
    -------
    phi_batch : (M, n_lig) float32
    """
    M = all_coords_nm.shape[0]
    phi = np.empty((M, n_lig), dtype=np.float32)
    for t in range(M):
        phi[t] = compute_elec_potential(
            all_coords_nm[t], all_charges_e, n_lig, cutoff_nm=cutoff_nm
        )
    return phi


def compute_water_frame_energies(
    system_xml: str,
    pdb_topology: str,
    all_coords_nm: np.ndarray,
    am1bcc_q: np.ndarray,
    n_lig: int,
    config: "ExplicitSamplerConfig",
) -> np.ndarray:
    """
    Evaluate the full OpenMM potential energy (bonded + LJ + PME electrostatics)
    at each stored frame under AM1-BCC charges.

    Parameters
    ----------
    system_xml    : serialized OpenMM System (from ExplicitSolventFactory.to_xml())
    pdb_topology  : serialized topology PDB text
    all_coords_nm : (M, N_total, 3) float — stored water-box frames (nm)
    am1bcc_q      : (N_lig,) float — ligand AM1-BCC charges (e)
    n_lig         : number of ligand atoms
    config        : ExplicitSamplerConfig (platform, precision, etc.)

    Returns
    -------
    energies : (M,) float32  kJ/mol
    """
    sampler = ExplicitSolventSampler(
        system_xml,
        pdb_topology=pdb_topology,
        init_positions_nm=all_coords_nm[0],
        n_ligand_atoms=n_lig,
        config=config,
    )
    sampler.set_charges(am1bcc_q)

    M = all_coords_nm.shape[0]
    energies = np.empty(M, dtype=np.float32)
    for i in range(M):
        pos = all_coords_nm[i] * u.nanometer  # type: ignore[operator]
        sampler._sim.context.setPositions(pos)
        state = sampler._sim.context.getState(getEnergy=True)
        energies[i] = state.getPotentialEnergy().value_in_unit(
            u.kilojoule_per_mole  # type: ignore[attr-defined]
        )
    return energies


def compute_vacuum_frame_energies(
    vacuum_samples: np.ndarray,
    vacuum_params,
) -> np.ndarray:
    """
    Evaluate the full vacuum JAX energy (bonded + NB, no GBSA) at each stored
    frame under the charges embedded in vacuum_params.

    Parameters
    ----------
    vacuum_samples : (M, N_lig, 3) float32 nm
    vacuum_params  : SystemParams NamedTuple (charges must be set to AM1-BCC)

    Returns
    -------
    energies : (M,) float32  kJ/mol

    Note
    ----
    The dataset already stores these values as ``meta["UA_on_A"]``.  This
    function is provided for recomputation with different charges or params.
    """
    import sys as _sys
    import os as _os
    _gbsa = _os.path.dirname(_os.path.abspath(__file__))
    if _gbsa not in _sys.path:
        _sys.path.insert(0, _gbsa)

    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]
    from jaxmd_backend.energy import build_U_vacuum_from_params  # type: ignore[import-not-found]  # noqa: E402

    U_fn = build_U_vacuum_from_params(vacuum_params)
    return np.array(
        jax.vmap(U_fn)(jnp.asarray(vacuum_samples, dtype=jnp.float32)),
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from openff.toolkit.topology import Molecule

    off_mol = Molecule.from_smiles("CCO")
    if not off_mol.conformers:
        off_mol.generate_conformers(n_conformers=1)

    print("Building solvated system for ethanol...")
    cfg = ExplicitFactoryConfig(minimize=True)
    factory = ExplicitSolventFactory(off_mol, config=cfg)

    print(f"  Ligand atoms : {factory.n_ligand_atoms}")
    print(f"  Total atoms  : {factory.positions_nm().shape[0]}")
    print(f"  GAFF charges : {factory.ligand_charges_e}")

    xml_text = factory.to_xml()
    pdb_text = factory.to_pdb_text()
    init_nm  = factory.positions_nm()

    print("Running short NPT MD (50 frames × 100 steps)...")
    sampler_cfg = ExplicitSamplerConfig(
        warmup_steps=200, n_samples=5, thin=100, pressure_bar=1.0
    )
    sampler = ExplicitSolventSampler(
        xml_text,
        pdb_topology=pdb_text,
        init_positions_nm=init_nm,
        n_ligand_atoms=factory.n_ligand_atoms,
        config=sampler_cfg,
    )
    lig_coords, all_coords = sampler.sample()
    print(f"  lig_coords shape : {lig_coords.shape}")   # (5, n_lig, 3)
    print(f"  all_coords shape : {all_coords.shape}")   # (5, N_total, 3)

    print("Computing electrostatic potentials for first frame...")
    phi = compute_elec_potential(
        all_coords[0], sampler._all_charges_e, factory.n_ligand_atoms
    )
    print(f"  phi (kJ/mol/e) : {phi}")
