# mm.py
# Minimal OpenMM backend for GAFF+OBC2 GBSA workflows.
# Provides:
#   - GBSASystemFactory: build & serialize single-molecule implicit-solvent systems
#   - GBSASampler:       load serialized artifacts, set charges, and sample coordinates

from __future__ import annotations
from dataclasses import dataclass
from io import StringIO
from typing import Optional, Iterable, Tuple, Dict, Any
import numpy as np
import openmm as mm
from openmm import unit as u, XmlSerializer
from openmm.app import ForceField, Simulation, PDBFile, Topology as OMTopology
from openmmforcefields.generators import GAFFTemplateGenerator
from openff.toolkit.topology import Molecule as OFFMolecule
from openff.units import unit as OFFU
import copy
try:
    from .config import SamplerConfig, FactoryConfig
except ImportError:
    # Fallback for when running as script
    from config import SamplerConfig, FactoryConfig
# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _find_forces(system: mm.System) -> Tuple[Optional[mm.CustomGBForce], Optional[mm.GBSAOBCForce], Optional[mm.NonbondedForce]]:
    """Locate GBSA and NB forces inside a System."""
    gb_custom = None
    gb_obc = None
    nb = None
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if isinstance(f, mm.CustomGBForce):
            gb_custom = f
        elif isinstance(f, mm.GBSAOBCForce):  
            gb_obc = f
        elif isinstance(f, mm.NonbondedForce):
            nb = f
    return gb_custom, gb_obc, nb


def _set_gb_charges(system: mm.System, context: mm.Context, q_e: np.ndarray) -> None:
    """Update GB charges for CustomGBForce or GBSAOBCForce (units: elementary charge)."""
    q_e = np.asarray(q_e, dtype=float).reshape(-1)
    gb_custom, gb_obc, _ = _find_forces(system)
    if gb_custom is None and gb_obc is None:
        raise RuntimeError("No GB force found to set charges.")

    if gb_custom is not None:
        # Assume per-particle param 0 is charge (common pattern when using CustomGBForce for GB).
        n = gb_custom.getNumParticles()
        if n != q_e.size:
            raise ValueError(f"CustomGBForce particle count {n} != len(q) {q_e.size}")
        for i in range(n):
            params = list(gb_custom.getParticleParameters(i))  # tuple -> list
            if not params:
                raise RuntimeError("CustomGBForce has zero per-particle parameters; cannot set charge.")
            params[0] = q_e[i] * u.elementary_charge
            gb_custom.setParticleParameters(i, params)
        gb_custom.updateParametersInContext(context)

    if gb_obc is not None:
        n = gb_obc.getNumParticles()
        if n != q_e.size:
            raise ValueError(f"GBSAOBCForce particle count {n} != len(q) {q_e.size}")
        for i in range(n):
            charge, radius, scale = gb_obc.getParticleParameters(i)
            gb_obc.setParticleParameters(i, float(q_e[i]), radius, scale)
        gb_obc.updateParametersInContext(context)

def _find_nonbonded(system: mm.System) -> Tuple[int, mm.NonbondedForce]:
    for i, f in enumerate(system.getForces()):
        if isinstance(f, mm.NonbondedForce):
            return i, f
    raise ValueError("No NonbondedForce found in System.")

def _set_nb_charges(system: mm.System, context: mm.Context, q_e: np.ndarray) -> None:
    """
    Update NonbondedForce particle charges (in e) AND rescale each exception's
    charge product to preserve the original 1,4 electrostatic scaling.

        new_chargeprod_ij = (old_chargeprod_ij / (old_q_i * old_q_j)) * (new_q_i * new_q_j)

    If old_q_i * old_q_j == 0, we keep the stored chargeprod (typically 0 for exclusions).

    Args
    ----
    system  : OpenMM System
    context : OpenMM Context attached to `system`
    q_e     : array-like of shape (N,), charges in elementary charge (e)
    """
    q_e = np.asarray(q_e, dtype=float).reshape(-1)

    idx, nb = _find_nonbonded(system)
    n = nb.getNumParticles()
    if n != q_e.size:
        raise ValueError(f"NonbondedForce particle count {n} != len(q) {q_e.size}")

    # 1) Snapshot OLD per-particle charges (in e) BEFORE we mutate anything
    old_q = np.empty(n, dtype=float)
    for i in range(n):
        qi, sigma_i, eps_i = nb.getParticleParameters(i)
        old_q[i] = float(qi.value_in_unit(u.elementary_charge))

    # 2) Rescale exception charge products to preserve 1–4 scaling
    num_exc = nb.getNumExceptions()
    for k in range(num_exc):
        p1, p2, chargeprod, sig_e, eps_e = nb.getExceptionParameters(k)
        old_cp = float(chargeprod.value_in_unit(u.elementary_charge**2))
        baseline = old_q[p1] * old_q[p2]                         # in e^2

        if abs(baseline) > 0.0:
            scale = old_cp / baseline                            # dimensionless scaling factor
            new_cp = scale * (q_e[p1] * q_e[p2])                 # in e^2
        else:
            # If the original product baseline was zero (typical for exclusions),
            # keep whatever OpenMM had stored (usually 0).
            new_cp = old_cp

        nb.setExceptionParameters(
            k, p1, p2,
            new_cp * (u.elementary_charge**2),
            sig_e, eps_e
        )

    # 3) Now set the new per-particle charges
    for i in range(n):
        _, sigma_i, eps_i = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q_e[i] * u.elementary_charge, sigma_i, eps_i)

    # 4) Push all changes to the live Context
    nb.updateParametersInContext(context)


def _zero_nb_charges(system: mm.System) -> None:
    """Zero all NonbondedForce charges in-place (no Context yet)."""
    _, _, nb = _find_forces(system)
    if nb is None:
        return
    for i in range(nb.getNumParticles()):
        charge, sigma, epsilon = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sigma, epsilon)


def _zero_gb_charges(system: mm.System) -> None:
    """Zero all GB charges in-place (no Context yet)."""
    gb_custom, gb_obc, _ = _find_forces(system)
    if gb_custom is not None:
        for i in range(gb_custom.getNumParticles()):
            params = list(gb_custom.getParticleParameters(i))
            if not params:
                continue
            params[0] = 0.0 * u.elementary_charge
            gb_custom.setParticleParameters(i, params)
    if gb_obc is not None:
        for i in range(gb_obc.getNumParticles()):
            charge, radius, scale = gb_obc.getParticleParameters(i)
            gb_obc.setParticleParameters(i, 0.0, radius, scale)





# ---------------------------------------------------------------------------
# System factory
# ---------------------------------------------------------------------------


class GBSASystemFactory:
    """
    Build a single-molecule GAFF+OBC2 (implicit) System from an OpenFF Molecule.
    Provides serialized artifacts for safe, fast reuse:
      - system_xml (str)
      - pdb_topology (str)
      - init_positions (np.ndarray, shape (N,3), in nanometers)
    """

    def __init__(self, off_mol: OFFMolecule, config: Optional[FactoryConfig] = None):
        if off_mol.conformers is None or len(off_mol.conformers) == 0:
            raise ValueError("OFFMolecule must have at least one conformer.")
        self.off_mol = off_mol
        self.cfg = config or FactoryConfig()

        # 1) Build OpenMM Topology and initial positions from OFF molecule
        self._omm_top: OMTopology = off_mol.to_topology().to_openmm()
        # deal with the positions
        self._positions = np.asarray(off_mol.conformers[0].m_as(OFFU.nanometer), dtype=np.float64, order="C") #Warning the openff toolkit has Pint unit, which is not compatible with OpenMM

        # 2) Assemble ForceField with GAFF templates + OBC2
        gaff = GAFFTemplateGenerator(molecules=[off_mol], forcefield=self.cfg.gaff_version)
        ff = ForceField(self.cfg.obc_xml)  # OBC2 first to guarantee GBSA force is present
        ff.registerTemplateGenerator(gaff.generator)

        # 3) Create System
        nb_method = getattr(mm.app, self.cfg.nonbonded_method)
        constraints = None if self.cfg.constraints is None else getattr(mm.app, self.cfg.constraints)
        if self.cfg.hmr_mass is not None and self.cfg.hmr_mass > 0.0:
            hmr_mass = self.cfg.hmr_mass * u.amu
        else:
            hmr_mass = None
        self.system = ff.createSystem(self._omm_top, nonbondedMethod=nb_method, constraints=constraints, hydrogenMass=hmr_mass)

        # 4) Configure dielectric
        gb_custom, gb_obc, _ = _find_forces(self.system)
        if gb_obc is not None:
            gb_obc.setSolventDielectric(self.cfg.dielectric)
            gb_obc.setSoluteDielectric(1.0)

        # 5) Optionally zero charges
        if self.cfg.zero_gb_charges:
            _zero_gb_charges(self.system)
        if self.cfg.zero_nb_charges:
            _zero_nb_charges(self.system)

        # 6) Optionally minimize the system
        if self.cfg.minimize:
            # Small, deterministic relax; avoids doing this every refresh
            integ = mm.VerletIntegrator(1.0 * u.femtosecond)
            if self.cfg.minimize_platform.upper() == "CUDA":
                platform = mm.Platform.getPlatformByName("CUDA")
                props = {"CudaPrecision": "single"}
                sim = Simulation(self._omm_top, self.system, integ, platform, props)
            else:
                platform = mm.Platform.getPlatformByName("CPU")
                sim = Simulation(self._omm_top, self.system, integ, platform)
            sim.context.setPositions(positions=self._positions * u.nanometer)
            try:
                sim.minimizeEnergy()
                state = sim.context.getState(getPositions=True)
                pos_nm = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
                # store as Quantity for downstream serialization
                self._positions = pos_nm * u.nanometer
            except Exception:
                # If any molecule fails to minimize, keep original conformer
                pass
            del sim

    # ---- Serialization helpers ----

    def to_xml(self) -> str:
        return XmlSerializer.serialize(self.system)

    def to_pdb_text(self) -> str:
        sio = StringIO()
        PDBFile.writeFile(self._omm_top, self._positions.value_in_unit(mm.unit.angstrom), sio, keepIds=True) # 1. PDBFile.writeFile expects Angstroms, so we convert nm to Angstroms 2. keepIds=True ensures atom IDs are preserved for consistency
        return sio.getvalue()

    def positions_nm(self) -> np.ndarray:
        return np.asarray(self._positions, dtype=np.float32)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class GBSASampler:
    """
    Charge-aware implicit-solvent dynamics sampler from serialized artifacts.

    Usage:
        sampler = GBSASampler(xml_text, pdb_topology=pdb_str, init_positions_nm=pos_nm, config=SamplerConfig(...))
        sampler.set_charges(q0)          # q0 in elemental charge units
        coords = sampler.sample()        # (n_samples, N, 3) in nanometers (float32)
    """

    def __init__(
        self,
        xml_text: str,
        *,
        pdb_topology: Optional[str] = None,
        topology: Optional[OMTopology] = None,   
        init_positions_nm: np.ndarray,
        config: Optional[SamplerConfig] = None,
    ):
        if (pdb_topology is None) == (topology is None):
            raise ValueError("Provide exactly one of (pdb_topology, topology). Prefer pdb_topology (string) for mp safety.")

        self.cfg = config or SamplerConfig()
        self.system = XmlSerializer.deserialize(xml_text)

        # Topology
        if pdb_topology is not None:
            pdb = PDBFile(StringIO(pdb_topology))
            self.topology = pdb.topology
        else:
            self.topology = topology

        # Positions
        init_positions_nm = np.asarray(init_positions_nm, dtype=np.float64)
        if init_positions_nm.ndim != 2 or init_positions_nm.shape[1] != 3:
            raise ValueError("init_positions_nm must have shape (N, 3)")
        self.init_positions = init_positions_nm * u.nanometer
        
        # NEW: Track context usage
        self._context_uses = 0
        self._max_context_uses = int(getattr(self.cfg, "max_context_uses", 50))
        
        # Initialize simulation
        self._initialize_simulation()
    
    #added
    def _initialize_simulation(self):
        """Create or recreate the simulation context."""
        # Clean up old simulation if it exists
        if hasattr(self, 'sim'):
            try:
                del self.sim.context
                del self.sim
            except Exception:
                pass

        # Integrator + Platform
        integrator = mm.LangevinMiddleIntegrator(
            self.cfg.temperature_K * u.kelvin,
            (1.0 / self.cfg.friction_ps) / u.picosecond if self.cfg.friction_ps != 0 else 0.0 / u.picosecond,
            self.cfg.timestep_fs * u.femtosecond,
        )
        
        if self.cfg.platform.upper() == "CUDA":
            platform = mm.Platform.getPlatformByName("CUDA")
            props = {"CudaPrecision": self.cfg.cuda_precision}
            self.sim = Simulation(self.topology, self.system, integrator, platform, props)
        else:
            platform = mm.Platform.getPlatformByName("CPU")
            self.sim = Simulation(self.topology, self.system, integrator, platform)

        self.sim.context.setPositions(self.init_positions)
        self.sim.context.setVelocitiesToTemperature(self.cfg.temperature_K * u.kelvin)

        if self.cfg.minimize:
            try:
                self.sim.minimizeEnergy()
            except Exception:
                pass

    def __enter__(self) -> "GBSASampler":
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            del self.sim.context
            del self.sim
        except Exception:
            pass
    
    # ---- API ----

    def set_charges(self, q_e: np.ndarray, set_nb_charges: bool = False) -> None:
        """Set GB charges; optionally also push to NonbondedForce (see config)."""
        _set_gb_charges(self.system, self.sim.context, q_e)
        if self.cfg.set_nb_charges or set_nb_charges:
            _set_nb_charges(self.system, self.sim.context, q_e)

    def get_charges(self) -> np.ndarray:
        """Get current GB charges (elementary charge units)."""
        gb_custom, gb_obc, _ = _find_forces(self.system)
        if gb_custom is not None:
            n = gb_custom.getNumParticles()
            charges = np.empty(n, dtype=np.float32)
            for i in range(n):
                params = gb_custom.getParticleParameters(i)
                if not params:
                    raise RuntimeError("CustomGBForce has zero per-particle parameters; cannot get charge.")
                if hasattr(params[0], 'value_in_unit'):
                    charges[i] = params[0].value_in_unit(u.elementary_charge)
                else:
                    charges[i] = float(params[0]) 
            return charges
        elif gb_obc is not None:
            n = gb_obc.getNumParticles()
            charges = np.empty(n, dtype=np.float32)
            for i in range(n):
                charge, radius, scale = gb_obc.getParticleParameters(i)
                charges[i] = charge
            return charges
        else:
            raise RuntimeError("No GB force found to get charges.")

    def sample(self, n_samples: int | None = None, thin: int | None = None) -> np.ndarray:
        n_samples = int(n_samples or self.cfg.n_samples)
        thin = int(thin or self.cfg.thin)

        self._context_uses += 1
        if self._context_uses >= self._max_context_uses:
            self.reset_context()


        if self.cfg.warmup_steps > 0:
            self.sim.step(self.cfg.warmup_steps)

        st = self.sim.context.getState(getPositions=True)
        xyz0_nm = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        N = xyz0_nm.shape[0]
        frames = np.empty((n_samples, N, 3), dtype=np.float32)
        frames[0] = xyz0_nm.astype(np.float32, copy=False)
        del st, xyz0_nm

        for i in range(1, n_samples):
            if thin > 0:
                self.sim.step(thin)
            st = self.sim.context.getState(getPositions=True)
            frames[i] = st.getPositions(asNumpy=True).value_in_unit(u.nanometer).astype(np.float32, copy=False)
            del st

        return frames


    def sample_potential_energies(self, n_samples: int, thin: int) -> np.ndarray:
        self._context_uses += 1
        if self._context_uses >= self._max_context_uses:
            self.reset_context()

        if self.cfg.warmup_steps > 0:
            self.sim.step(self.cfg.warmup_steps)

        E = np.empty((n_samples,), dtype=np.float64)
        for i in range(n_samples):
            if i > 0 and thin > 0:
                self.sim.step(thin)
            st = self.sim.context.getState(getEnergy=True)
            E[i] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            del st
        return E

    
    def reset_context(self):
        """Explicitly reset the context to free memory."""
        try:
            # Explicit cleanup
            if hasattr(self, 'sim') and hasattr(self.sim, 'context'):
                # Clear GPU/CPU caches
                self.sim.context.reinitialize(preserveState=False)
                del self.sim.context
            if hasattr(self, 'sim'):
                del self.sim
        except Exception as e:
            print(f"Warning during context cleanup: {e}")
        
        # Force garbage collection
        import gc
        gc.collect()
        
        # Recreate
        self._initialize_simulation()
        self._context_uses = 0

    def save_xml(self, filepath: str) -> None:
        """Save current System to XML file."""
        with open(filepath, "w") as f:
            f.write(XmlSerializer.serialize(self.system))

# ---------------------------------------------------------------------------
# Vacuum Sampler
# ---------------------------------------------------------------------------

class VacuumSampler:
    """
    Vacuum sampler from serialized artifacts.

    Usage:
        sampler = VacuumSampler(xml_text, pdb_topology=pdb_str, init_positions_nm=pos_nm, config=SamplerConfig(...))
        coords = sampler.sample()        # (n_samples, N, 3) in nanometers (float32)
        energies = sampler.sample_potential_energies()  # (n_samples,) in kJ/mol
    """

    def __init__(
        self,
        xml_text: str,
        *,
        pdb_topology: Optional[str] = None,
        topology: Optional[OMTopology] = None,   # single-process only
        init_positions_nm: np.ndarray,
        config: Optional[SamplerConfig] = None,
    ):
        if (pdb_topology is None) == (topology is None):
            raise ValueError("Provide exactly one of (pdb_topology, topology). Prefer pdb_topology (string) for mp safety.")

        self.cfg = config or SamplerConfig()
        self.system = XmlSerializer.deserialize(xml_text)
        self.system = self._remove_gb_forces(self.system)  # remove GB forces
        # Topology
        if pdb_topology is not None:
            pdb = PDBFile(StringIO(pdb_topology))
            self.topology = pdb.topology
        else:
            self.topology = topology

        # Positions
        init_positions_nm = np.asarray(init_positions_nm, dtype=np.float64)
        if init_positions_nm.ndim != 2 or init_positions_nm.shape[1] != 3:
            raise ValueError("init_positions_nm must have shape (N, 3)")
        positions = init_positions_nm * u.nanometer

        # Integrator + Platform
        integrator = mm.LangevinMiddleIntegrator(
            self.cfg.temperature_K * u.kelvin,
            (1.0 / self.cfg.friction_ps) / u.picosecond if self.cfg.friction_ps != 0 else 0.0 / u.picosecond,
            self.cfg.timestep_fs * u.femtosecond,
        )
        if self.cfg.platform.upper() == "CUDA":
            platform = mm.Platform.getPlatformByName("CUDA")
            props = {"CudaPrecision": self.cfg.cuda_precision}
            self.sim = Simulation(self.topology, self.system, integrator, platform, props)
        else:
            platform = mm.Platform.getPlatformByName("CPU")
            self.sim = Simulation(self.topology, self.system, integrator, platform)
        self.sim.context.setPositions(positions)
        self.sim.context.setVelocitiesToTemperature(self.cfg.temperature_K * u.kelvin)
        if self.cfg.minimize:
            try:
                self.sim.minimizeEnergy()
            except Exception:
                # Not fatal for small molecules
                pass
    def __enter__(self) -> "VaccumSampler":
        return self
    def __exit__(self, exc_type, exc, tb):
        try:
            del self.sim
        except Exception:
            pass
    # ---- API ----
    def sample(self, n_samples: Optional[int] = None, thin: Optional[int] = None) -> np.ndarray:
        """Return positions array of shape (n_samples, N, 3) in nanometers (float32)."""
        n_samples = int(n_samples or self.cfg.n_samples)
        thin = int(thin or self.cfg.thin)

        if self.cfg.warmup_steps > 0:
            self.sim.step(self.cfg.warmup_steps)

        frames = []
        for _ in range(n_samples):
            if thin > 0:
                self.sim.step(thin)
            state = self.sim.context.getState(getPositions=True)
            xyz_nm = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            frames.append(np.asarray(xyz_nm, dtype=np.float32))
        return np.stack(frames, axis=0)

    def sample_potential_energies(self, n_samples: Optional[int] = None, thin: Optional[int] = None) -> np.ndarray:
        """Return potential energy array of shape (n_samples,) in kJ/mol."""
        n_samples = int(n_samples or self.cfg.n_samples)
        thin = int(thin or self.cfg.thin)

        if self.cfg.warmup_steps > 0:
            self.sim.step(self.cfg.warmup_steps)

        energies = []
        for _ in range(n_samples):
            if thin > 0:
                self.sim.step(thin)
            state = self.sim.context.getState(getEnergy=True)
            energy_kj_mol = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            energies.append(float(energy_kj_mol))
        return np.asarray(energies, dtype=np.float32)

    
    def compute_potential_energy_from_given_coord(self, coords_nm: np.ndarray) -> float:
        """Compute potential energy for given coordinates array of shape (N, 3) in nanometers (float32). Return energy in kJ/mol."""
        coords_nm = np.asarray(coords_nm, dtype=np.float64)
        if coords_nm.ndim != 2 or coords_nm.shape[1] != 3:
            raise ValueError("coords_nm must have shape (N, 3)")
        positions = coords_nm * u.nanometer
        self.sim.context.setPositions(positions)
        state = self.sim.context.getState(getEnergy=True)
        energy_kj_mol = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        return float(energy_kj_mol)

    def compute_potential_energies_from_given_coords(self, coords_nm: Iterable[np.ndarray]) -> np.ndarray:
        """Compute potential energies for given coordinates list of arrays of shape (N, 3) in nanometers (float32). Return energies array in kJ/mol."""
        energies = []
        for coords in coords_nm:
            energy = self.compute_potential_energy_from_given_coord(coords)
            energies.append(energy)
        return np.asarray(energies, dtype=np.float32)

    def _remove_gb_forces(self, system: mm.System) -> mm.System:
        """Remove GB forces from the system to create a vaccum system."""
        new_system = mm.System()
        # Copy particles
        for i in range(system.getNumParticles()):
            mass = system.getParticleMass(i)
            new_system.addParticle(mass)
        # Copy other forces except GB forces
        for i in range(system.getNumForces()):
            force = copy.deepcopy(system.getForce(i))
            if isinstance(force, (mm.CustomGBForce, mm.GBSAOBCForce)):
                continue
            new_system.addForce(force)
        # Copy constraints
        for i in range(system.getNumConstraints()):
            p1, p2, distance = system.getConstraintParameters(i)
            new_system.addConstraint(p1, p2, distance)
        return new_system

    def save_xml(self, filepath: str) -> None:
        """Save current System to XML file."""
        with open(filepath, "w") as f:
            f.write(XmlSerializer.serialize(self.system))
    
    
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Example usage
    from openff.toolkit.topology import Molecule

    off_mol = Molecule.from_smiles("CCO")  # Ethanol
    # Generate conformers if needed
    if not off_mol.conformers:
        off_mol.generate_conformers(n_conformers=1)
    factory = GBSASystemFactory(off_mol)
    xml_text = factory.to_xml()
    pdb_text = factory.to_pdb_text()
    init_nm = factory.positions_nm()

    sampler = GBSASampler(xml_text, pdb_topology=pdb_text, init_positions_nm=init_nm)
    sampler.set_charges(np.array([0.1, -0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))  # Example charges
    coords = sampler.sample(n_samples=10)
    print("Sampled coordinates shape:", coords.shape)  # Should be (10, N, 3)
    print(f"sampled last frame:\n{coords[-1]}")  # Last frame coordinates
    charges_in_system = sampler.get_charges()
    print("Charges in system:", charges_in_system) # Should match set charges
