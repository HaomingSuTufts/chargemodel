from __future__ import annotations
from typing import Dict, Any, Optional, Callable, Tuple, NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import random as jrandom
from jax import lax
from functools import partial

try:
    from energy import (
        build_U_from_params,
        build_U_components_from_params,
        build_U_vacuum_from_params,
        build_U_vacuum_components_from_params,
        build_U_periodic_from_params,
        build_U_periodic_components_from_params,
        build_U_periodic_pme_from_params,
        build_U_periodic_pme_components_from_params,
    )
    from langevin import init as lgv_init, build_kernel as lgv_build
    from constraints import build_constraint_fns
    from barostat import build_kernel as build_barostat_kernel
    from neighborlist import build_neighbor_list, n_cells_for_box
except ImportError:
    from .energy import (
        build_U_from_params,
        build_U_components_from_params,
        build_U_vacuum_from_params,
        build_U_vacuum_components_from_params,
        build_U_periodic_from_params,
        build_U_periodic_components_from_params,
        build_U_periodic_pme_from_params,
        build_U_periodic_pme_components_from_params,
    )
    from .langevin import init as lgv_init, build_kernel as lgv_build
    from .constraints import build_constraint_fns
    from .barostat import build_kernel as build_barostat_kernel
    from .neighborlist import build_neighbor_list, n_cells_for_box

kB = 0.00831446261815324  # kJ/(mol*K)

# ------------------------------- unified config helper -------------------------------


def _extract_sampler_config(config_obj) -> Dict[str, Any]:
    """
    Extract sampler configuration from either:
    - A SamplerConfig dataclass (from config.py)
    - A dict-like NVTConfig
    - A plain dict

    Returns a dict with all necessary keys.
    """
    if hasattr(config_obj, "__dict__"):  # dataclass instance
        cfg_dict = {
            "temperature_K": config_obj.temperature_K,
            "timestep_fs": config_obj.timestep_fs,
            "friction_ps": config_obj.friction_ps,
            "warmup_steps": config_obj.warmup_steps,
            "n_samples": config_obj.n_samples,
            "thin": config_obj.thin,
            "seed": config_obj.seed if config_obj.seed is not None else 0,
            "precision": getattr(config_obj, "precision", "float32"),
        }
    else:  # dict-like
        cfg_dict = dict(config_obj)
        # Set defaults for missing keys
        cfg_dict.setdefault("temperature_K", 298.15)
        cfg_dict.setdefault("timestep_fs", 0.5)
        cfg_dict.setdefault("friction_ps", 1.0)
        cfg_dict.setdefault("warmup_steps", 5000)
        cfg_dict.setdefault("n_samples", 2000)
        cfg_dict.setdefault("thin", 100)
        cfg_dict.setdefault("seed", 0)
        cfg_dict.setdefault("precision", "float32")

    return cfg_dict


def _extract_npt_config(config_obj) -> Dict[str, Any]:
    """
    Like _extract_sampler_config, but also pulls the barostat-related fields
    (pressure_bar, barostat_freq) needed by ExplicitNPTSampler. Accepts an
    ExplicitSamplerConfig dataclass (gbsa_edition.explicit_solvent.config) or
    a plain/dict-like config.
    """
    if hasattr(config_obj, "__dict__"):  # dataclass instance
        cfg_dict = {
            "temperature_K": config_obj.temperature_K,
            "timestep_fs": config_obj.timestep_fs,
            "friction_ps": config_obj.friction_ps,
            "warmup_steps": config_obj.warmup_steps,
            "n_samples": config_obj.n_samples,
            "thin": config_obj.thin,
            "seed": config_obj.seed if config_obj.seed is not None else 0,
            "precision": getattr(config_obj, "precision", "float32"),
            "pressure_bar": getattr(config_obj, "pressure_bar", 1.0),
            "barostat_freq": getattr(config_obj, "barostat_freq", 25),
            "use_pme": getattr(config_obj, "use_pme", False),
            "pme_cutoff_nm": getattr(config_obj, "pme_cutoff_nm", 1.0),
            "pme_ewald_error_tol": getattr(config_obj, "pme_ewald_error_tol", 1e-4),
            "pme_grid_shape": getattr(config_obj, "pme_grid_shape", None),
            "pme_order": getattr(config_obj, "pme_order", 4),
            "use_neighbor_list": getattr(config_obj, "use_neighbor_list", False),
            "nlist_skin_nm": getattr(config_obj, "nlist_skin_nm", 0.2),
            "nlist_cell_capacity": getattr(config_obj, "nlist_cell_capacity", 20),
        }
    else:  # dict-like
        cfg_dict = dict(config_obj)
        cfg_dict.setdefault("temperature_K", 298.15)
        cfg_dict.setdefault("timestep_fs", 2.0)
        cfg_dict.setdefault("friction_ps", 1.0)
        cfg_dict.setdefault("warmup_steps", 5000)
        cfg_dict.setdefault("n_samples", 2000)
        cfg_dict.setdefault("thin", 1000)
        cfg_dict.setdefault("seed", 0)
        cfg_dict.setdefault("precision", "float32")
        cfg_dict.setdefault("pressure_bar", 1.0)
        cfg_dict.setdefault("barostat_freq", 25)
        cfg_dict.setdefault("use_pme", False)
        cfg_dict.setdefault("pme_cutoff_nm", 1.0)
        cfg_dict.setdefault("pme_ewald_error_tol", 1e-4)
        cfg_dict.setdefault("pme_grid_shape", None)
        cfg_dict.setdefault("pme_order", 4)
        cfg_dict.setdefault("use_neighbor_list", False)
        cfg_dict.setdefault("nlist_skin_nm", 0.2)
        cfg_dict.setdefault("nlist_cell_capacity", 20)

    return cfg_dict


# ------------------------------- the samplers -------------------------------


class GBSANVTSampler:
    """
    GBSA NVT sampler using Langevin dynamics.

    All sampling parameters (n_samples, thin, warmup) are fixed at initialization.
    The sample() method is fully JIT-compiled and takes no arguments.

    Usage:
        from gbsa_edition.config import SamplerConfig

        params = xml_to_params(xml)
        sampler_cfg = SamplerConfig(
            n_samples=128,
            thin=50,
            temperature_K=310.0
        )
        sampler = GBSANVTSampler(params, init_positions_nm, cfg=sampler_cfg)

        # Sample with current charges
        coords = sampler.sample()  # (n_samples, N, 3)

        # Update charges and sample again
        sampler.set_charges(new_charges)
        coords = sampler.sample()

    Notes:
        - Units: nm, ps, amu, kJ/mol, e (OpenMM convention)
        - First call to sample() will compile (slow), subsequent calls are fast
        - Changing charges requires recompilation
        - Accepts SamplerConfig dataclass or dict-like config
    """

    def __init__(
        self, params: NamedTuple, init_positions_nm: np.ndarray, cfg: Any = None
    ):
        # Extract config from whatever format is provided
        if cfg is None:
            from gbsa_edition.config import SamplerConfig

            cfg = SamplerConfig()

        self.cfg = _extract_sampler_config(cfg)
        self.params = params

        # Fixed sampling parameters
        self.n_samples = int(self.cfg["n_samples"])
        self.thin = int(self.cfg["thin"])
        self.warmup_steps = int(self.cfg["warmup_steps"])

        # precision
        if self.cfg.get("precision", "float32") == "float64":
            jax.config.update("jax_enable_x64", True)
            to_dtype = jnp.float64
        else:
            to_dtype = jnp.float32

        self.N = int(self.params.N)
        x0 = jnp.asarray(init_positions_nm, dtype=to_dtype).reshape(self.N, 3)
        self.x_dtype = x0.dtype

        # thermodynamics
        self.kbT = float(kB * self.cfg["temperature_K"])
        self.dt_ps = float(self.cfg["timestep_fs"] / 1000.0)
        self.gamma_ps = float(self.cfg["friction_ps"])

        # inverse mass metric (3N,) diagonal
        inv_m = (1.0 / self.params.masses).astype(to_dtype)
        self.inv_mass = jnp.repeat(inv_m, 3)

        # potential U(x) with current charges (defaults from params)
        self._set_potential()

        # For vacuum energy (for model optimization etc.)
        self.U_vacuum = build_U_vacuum_from_params(self.params)
        self.U_vacuum_batched = jax.jit(jax.vmap(self.U_vacuum))

        # logp and grad for Langevin: log p(x) = -U, KbT will be handled in integrator
        def logp_and_grad(x_nm: jnp.ndarray):
            x_nm = x_nm.reshape(self.N, 3).astype(self.x_dtype)

            def _logp(xx):
                return -self.U(xx)

            val, g = jax.value_and_grad(_logp)(x_nm)
            return val, g

        self._logp_grad = jax.jit(logp_and_grad)
        self.key = jrandom.PRNGKey(int(self.cfg["seed"]))
        self.key, _ = jrandom.split(self.key)

        # initialize Langevin state
        self.state = lgv_init(
            self.key,
            position=x0,
            inverse_mass_matrix=self.inv_mass,
            kbT=self.kbT,
            logdensity_grad_fn=self._logp_grad,
        )
        self._build_kernel = lgv_build

        # Build the jitted sampling loop
        self._build_jitted_sampler()

    def _set_potential(self):
        """Potential that is sampled. Subclasses override this, not self.U: the
        Langevin gradient is compiled from self.U, so a later swap has no effect."""
        self.U = build_U_from_params(self.params)
        self.U_parts = build_U_components_from_params(self.params)

    def _build_jitted_sampler(self):
        """Build a fully jitted sampling function using lax.scan."""

        # Single step: advance by 'thin' steps and return position
        def single_sample_step(state_and_key, _):
            state, key = state_and_key

            # Build kernel for 'thin' integration steps
            kernel = self._build_kernel(
                num_integration_steps=self.thin, logdensity_grad_fn=self._logp_grad
            )

            # Advance
            key, subkey = jrandom.split(key)
            state, _ = kernel(
                rng_key=subkey,
                state=state,
                step_size=self.dt_ps,
                kbT=self.kbT,
                friction_coefficient=self.gamma_ps,
                inverse_mass_matrix=self.inv_mass,
            )

            return (state, key), state.position

        def jitted_sample_fn(initial_state, initial_key):
            """Pure functional sampling loop."""
            # Warmup
            warmup_kernel = self._build_kernel(
                num_integration_steps=self.warmup_steps,
                logdensity_grad_fn=self._logp_grad,
            )
            key, subkey = jrandom.split(initial_key)
            state, _ = warmup_kernel(
                rng_key=subkey,
                state=initial_state,
                step_size=self.dt_ps,
                kbT=self.kbT,
                friction_coefficient=self.gamma_ps,
                inverse_mass_matrix=self.inv_mass,
            )

            # Production sampling using lax.scan
            (final_state, final_key), coords = lax.scan(
                single_sample_step, (state, key), None, length=self.n_samples
            )

            return coords, final_state, final_key

        self._jitted_sample = jax.jit(jitted_sample_fn)

    # --- public API ---

    def set_charges(self, q_e: np.ndarray, also_nonbonded: bool = True):
        q_e = jnp.asarray(q_e, dtype=self.x_dtype).reshape(-1)
        p = self.params
        gb = p.gbsa._replace(q=q_e)
        nb = p.nonbonded._replace(q=q_e) if also_nonbonded else p.nonbonded
        self.params = p._replace(gbsa=gb, nonbonded=nb)

        # rebuild closures
        self._set_potential()

        # refresh logp/grad closure for Langevin
        def logp_and_grad(x_nm: jnp.ndarray):
            x_nm = x_nm.reshape(self.N, 3).astype(self.x_dtype)

            def _logp(xx):
                return -self.U(xx)

            val, g = jax.value_and_grad(_logp)(x_nm)
            return val, g

        self._logp_grad = jax.jit(logp_and_grad)

        # Rebuild jitted sampler with new energy functions
        self._build_jitted_sampler()

    def sample(self) -> np.ndarray:
        """
        Run warmup once, then collect `n_samples` frames separated by `thin` steps.
        Returns:
            coords: (n_samples, N, 3) float array (host numpy) in nm
        Notes:
            - The integration kernel and the whole sampling loop are JIT-compiled.
            - Preallocation is handled by lax.scan on device for stable memory usage.
            - RNG state and integrator state are persisted across calls.
        """
        # _jitted_sample does: warmup -> scan n_samples times with `thin` steps each
        coords_dev, new_state, new_key = self._jitted_sample(self.state, self.key)

        # Persist updated integrator state and RNG for repeatable continued sampling
        self.state = new_state
        self.key = new_key

        # Move to host, return plain numpy
        return np.asarray(jax.device_get(coords_dev))

    def sample_with_vacuum_energies(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Like sample(), but also return vacuum energies of sampled frames.

        Returns:
            coords: (n_samples, N, 3) float array (host numpy) in nm
            U_vac: (n_samples,) float array (host numpy) in kJ/mol
        """
        coords = self.sample()  # (n_samples, N, 3) on host numpy
        coords_dev = jnp.asarray(coords, dtype=self.x_dtype)

        # Compute vacuum energies on device
        U_vac_dev = self.U_vacuum_batched(coords_dev)  # (n_samples,) on device

        return coords, np.asarray(jax.device_get(U_vac_dev))

    def get_energy(self, coords: np.ndarray) -> float:
        """
        Compute total energy for given coordinates.

        Args:
            coords: (N, 3) array in nm

        Returns:
            energy in kJ/mol
        """
        x = jnp.asarray(coords, dtype=self.x_dtype).reshape(self.N, 3)
        return float(self.U(x))


class VacuumNVTSampler(GBSANVTSampler):
    """
    Vacuum NVT sampler using Langevin dynamics.

    Inherits from GBSANVTSampler but uses vacuum potential energy (no GBSA).
    """

    def _set_potential(self):
        self.U = build_U_vacuum_from_params(self.params)
        self.U_parts = build_U_vacuum_components_from_params(self.params)


class ExplicitNPTSampler:
    """
    Explicit-solvent constant-pressure, constant-temperature (NPT) sampler.

    Adds an isotropic Monte Carlo barostat move (jaxmd_backend.barostat) on
    top of the same Langevin-middle thermostat used by GBSANVTSampler, so
    periodic explicit-solvent systems (adaptor.ExplicitSystemParams — a box
    plus optional SETTLE-style rigid constraints) can be sampled at fixed
    pressure instead of fixed volume.

    This class is purely additive: GBSANVTSampler, VacuumNVTSampler, and the
    langevin.py NVT integrator/API are untouched, and constraints.py's
    (constrain_position, constrain_momentum) hooks plug in unmodified. Set
    cfg.pressure_bar=None to run NVT (fixed box, no barostat moves) through
    the same class/API.

    Usage:
        from gbsa_edition.jaxmd_backend.adaptor import xml_to_explicit_params
        from gbsa_edition.explicit_solvent.config import ExplicitSamplerConfig

        params = xml_to_explicit_params(xml)          # has params.box
        cfg = ExplicitSamplerConfig(pressure_bar=1.0, n_samples=128, thin=1000)
        sampler = ExplicitNPTSampler(params, init_positions_nm, cfg=cfg)

        coords, boxes = sampler.sample()              # (n_samples, N, 3), (n_samples, 3)
        sampler.set_charges(new_charges)
        coords, boxes = sampler.sample()

    Notes:
        - Units: nm, ps, amu, kJ/mol, e, bar (OpenMM convention)
        - cfg.thin and cfg.warmup_steps must each be a multiple of
          cfg.barostat_freq (a barostat move is attempted every
          barostat_freq Langevin integration steps)
        - The barostat rescales all atom positions isotropically (rather than
          per-molecule centers of mass, as OpenMM does), then reprojects onto
          the rigid-constraint manifold via SHAKE when constraints are
          present — a simple atom-scaling MC barostat variant
        - Changing charges requires recompilation
    """

    def __init__(
        self,
        params: "ExplicitSystemParams",
        init_positions_nm: np.ndarray,
        cfg: Any = None,
    ):
        if cfg is None:
            from gbsa_edition.explicit_solvent.config import ExplicitSamplerConfig

            cfg = ExplicitSamplerConfig()

        self.cfg = _extract_npt_config(cfg)
        self.params = params

        self.n_samples = int(self.cfg["n_samples"])
        self.thin = int(self.cfg["thin"])
        self.warmup_steps = int(self.cfg["warmup_steps"])
        self.barostat_freq = int(self.cfg["barostat_freq"])
        self.pressure_bar = self.cfg["pressure_bar"]
        self.npt = self.pressure_bar is not None

        self.use_neighbor_list = bool(self.cfg.get("use_neighbor_list", False))
        if self.use_neighbor_list and not self.cfg.get("use_pme", False):
            raise ValueError(
                "cfg.use_neighbor_list=True requires cfg.use_pme=True — the "
                "dense minimum-image Coulomb builder has no cutoff/neighbor-"
                "list concept to plug a NeighborList's LJ evaluation into."
            )

        if self.thin % self.barostat_freq != 0:
            raise ValueError(
                f"cfg.thin ({self.thin}) must be a multiple of "
                f"cfg.barostat_freq ({self.barostat_freq})"
            )
        if self.warmup_steps % self.barostat_freq != 0:
            raise ValueError(
                f"cfg.warmup_steps ({self.warmup_steps}) must be a multiple of "
                f"cfg.barostat_freq ({self.barostat_freq})"
            )

        # precision
        if self.cfg.get("precision", "float32") == "float64":
            jax.config.update("jax_enable_x64", True)
            to_dtype = jnp.float64
        else:
            to_dtype = jnp.float32

        self.N = int(self.params.N)
        x0 = jnp.asarray(init_positions_nm, dtype=to_dtype).reshape(self.N, 3)
        self.x_dtype = x0.dtype

        # thermodynamics
        self.kbT = float(kB * self.cfg["temperature_K"])
        self.dt_ps = float(self.cfg["timestep_fs"] / 1000.0)
        self.gamma_ps = float(self.cfg["friction_ps"])

        # inverse mass metric (3N,) diagonal
        inv_m = (1.0 / self.params.masses).astype(to_dtype)
        self.inv_mass = jnp.repeat(inv_m, 3)

        # periodic potential U(x, box) with current charges — dense
        # minimum-image Coulomb by default, or PME when cfg.use_pme=True
        self.U_periodic, self.U_periodic_parts = self._build_periodic_U()

        # translational DOF for the barostat entropy term: 3N - 3 (fixed COM)
        # minus 1 per rigid distance constraint
        n_constraints = (
            0
            if self.params.constraints is None
            else int(self.params.constraints.idx.shape[0])
        )
        self.n_dof = 3 * self.N - 3 - n_constraints

        # rigid SETTLE-style constraints (None, None) if params.constraints is None
        self.constrain_position, self.constrain_momentum = build_constraint_fns(
            self.params.constraints, self.params.masses
        )

        self.key = jrandom.PRNGKey(int(self.cfg["seed"]))
        self.key, init_key = jrandom.split(self.key)
        self.box = jnp.asarray(self.params.box, dtype=self.x_dtype)

        # NeighborList setup (only when cfg.use_neighbor_list=True); n_cells is
        # fixed from the reference box for the life of this sampler so array
        # shapes stay static across jax.jit calls (see neighborlist.py).
        if self.use_neighbor_list:
            self.nlist_cutoff_nm = float(self.cfg["pme_cutoff_nm"])
            self.nlist_skin_nm = float(self.cfg.get("nlist_skin_nm", 0.2))
            self.nlist_cell_capacity = int(self.cfg.get("nlist_cell_capacity", 20))
            self.nlist_n_cells = n_cells_for_box(
                np.asarray(jax.device_get(self.box)),
                self.nlist_cutoff_nm + self.nlist_skin_nm,
            )
            self.nlist = build_neighbor_list(
                x0,
                self.box,
                self.nlist_cutoff_nm,
                self.nlist_skin_nm,
                self.nlist_cell_capacity,
                self.nlist_n_cells,
            )
        else:
            self.nlist = None

        def logp_and_grad_at(box, nlist=None):
            def fn(x_nm):
                x_nm = x_nm.reshape(self.N, 3).astype(self.x_dtype)

                def _logp(xx):
                    if self.use_neighbor_list:
                        return -self.U_periodic(xx, box, nlist)
                    return -self.U_periodic(xx, box)

                return jax.value_and_grad(_logp)(x_nm)

            return fn

        self._logp_grad_at = logp_and_grad_at

        def barostat_step_at(nlist=None):
            if self.use_neighbor_list:
                U_fn = lambda xx, bb: self.U_periodic(xx, bb, nlist)
            else:
                U_fn = self.U_periodic
            return build_barostat_kernel(U_fn, self.n_dof)

        self._barostat_step_at = barostat_step_at

        # initialize Langevin state at the reference box (+ neighbor list)
        self.state = lgv_init(
            init_key,
            position=x0,
            inverse_mass_matrix=self.inv_mass,
            kbT=self.kbT,
            logdensity_grad_fn=logp_and_grad_at(self.box, self.nlist),
            constraint_position=self.constrain_position,
            constraint_momentum=self.constrain_momentum,
        )
        self._build_kernel = lgv_build

        # Build the jitted sampling loop
        self._build_jitted_sampler()

    def _rebuild_nlist(self, position, box):
        """Rebuild the neighbor list (no-op, returns None, when not enabled)."""
        if not self.use_neighbor_list:
            return None
        return build_neighbor_list(
            position,
            box,
            self.nlist_cutoff_nm,
            self.nlist_skin_nm,
            self.nlist_cell_capacity,
            self.nlist_n_cells,
        )

    def _build_jitted_sampler(self):
        """
        Build a fully jitted sampling function using lax.scan, interleaving
        `barostat_freq`-step Langevin blocks with a single MC barostat trial
        move (skipped entirely when self.npt is False). When
        cfg.use_neighbor_list=True, the NeighborList is also rebuilt once per
        block (same barostat_freq-step granularity) from the block's
        starting position/box — the skin buffer (cfg.nlist_skin_nm) is what
        keeps that list valid for the barostat_freq Langevin steps run
        against it before the next rebuild.
        """
        n_sub_thin = self.thin // self.barostat_freq
        n_sub_warmup = self.warmup_steps // self.barostat_freq

        def sub_block(carry, _):
            state, box, key, nlist = carry

            kernel = self._build_kernel(
                num_integration_steps=self.barostat_freq,
                logdensity_grad_fn=self._logp_grad_at(box, nlist),
                constraint_position=self.constrain_position,
                constraint_momentum=self.constrain_momentum,
            )
            key, subkey = jrandom.split(key)
            state, _ = kernel(
                rng_key=subkey,
                state=state,
                step_size=self.dt_ps,
                kbT=self.kbT,
                friction_coefficient=self.gamma_ps,
                inverse_mass_matrix=self.inv_mass,
            )

            if self.npt:
                key, subkey = jrandom.split(key)
                barostat_step = self._barostat_step_at(nlist)
                new_position, box, _ = barostat_step(
                    subkey, state.position, box, self.kbT, self.pressure_bar
                )
                if self.constrain_position is not None:
                    new_position = self.constrain_position(new_position)
                state = state._replace(position=new_position)

            nlist = self._rebuild_nlist(state.position, box)

            return (state, box, key, nlist), None

        def run_block(state, box, key, nlist, n_sub):
            (state, box, key, nlist), _ = lax.scan(
                sub_block, (state, box, key, nlist), None, length=n_sub
            )
            return state, box, key, nlist

        def single_sample_step(carry, _):
            state, box, key, nlist = carry
            state, box, key, nlist = run_block(state, box, key, nlist, n_sub_thin)
            return (state, box, key, nlist), (state.position, box)

        def jitted_sample_fn(initial_state, initial_box, initial_key, initial_nlist):
            """Pure functional sampling loop."""
            state, box, key, nlist = run_block(
                initial_state, initial_box, initial_key, initial_nlist, n_sub_warmup
            )

            (final_state, final_box, final_key, final_nlist), (coords, boxes) = lax.scan(
                single_sample_step, (state, box, key, nlist), None, length=self.n_samples
            )

            return coords, boxes, final_state, final_box, final_key, final_nlist

        self._jitted_sample = jax.jit(jitted_sample_fn)

    # --- public API ---

    def _build_periodic_U(self):
        """
        Build (U_periodic, U_periodic_parts) for the current self.params.
        Dense minimum-image Coulomb (build_U_periodic_from_params) by default
        — unchanged, O(N^2) — or Smooth PME (build_U_periodic_pme_from_params,
        see energy.py/pme.py) when cfg.use_pme=True, which replaces the O(N^2)
        electrostatics with an O(N log N) mesh+FFT sum (matching OpenMM's
        NonbondedForce nonbondedMethod=PME); LJ stays dense+cutoff either way.
        """
        if self.cfg.get("use_pme", False):
            U = build_U_periodic_pme_from_params(
                self.params,
                cutoff_nm=self.cfg["pme_cutoff_nm"],
                ewald_error_tol=self.cfg["pme_ewald_error_tol"],
                grid_shape=self.cfg["pme_grid_shape"],
                pme_order=self.cfg["pme_order"],
                use_neighbor_list=self.use_neighbor_list,
            )
            U_parts = build_U_periodic_pme_components_from_params(
                self.params,
                cutoff_nm=self.cfg["pme_cutoff_nm"],
                ewald_error_tol=self.cfg["pme_ewald_error_tol"],
                grid_shape=self.cfg["pme_grid_shape"],
                pme_order=self.cfg["pme_order"],
                use_neighbor_list=self.use_neighbor_list,
            )
        else:
            U = build_U_periodic_from_params(self.params)
            U_parts = build_U_periodic_components_from_params(self.params)
        return U, U_parts

    def set_charges(self, q_e: np.ndarray):
        q_e = jnp.asarray(q_e, dtype=self.x_dtype).reshape(-1)
        nb = self.params.nonbonded._replace(q=q_e)
        self.params = self.params._replace(nonbonded=nb)

        # rebuild closures (barostat_step_at is rebuilt lazily per-block
        # inside _build_jitted_sampler, since it also closes over self.U_periodic)
        self.U_periodic, self.U_periodic_parts = self._build_periodic_U()

        # Rebuild jitted sampler with new energy functions
        self._build_jitted_sampler()

    def sample(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run warmup once, then collect `n_samples` frames separated by `thin`
        steps (with barostat moves attempted every `barostat_freq` steps).

        Returns:
            coords: (n_samples, N, 3) float array (host numpy) in nm
            boxes:  (n_samples, 3) float array (host numpy) in nm
        Notes:
            - The integration kernel and the whole sampling loop are JIT-compiled.
            - RNG state, integrator state, and the current box are persisted
              across calls.
        """
        coords_dev, boxes_dev, new_state, new_box, new_key, new_nlist = self._jitted_sample(
            self.state, self.box, self.key, self.nlist
        )

        self.state = new_state
        self.box = new_box
        self.key = new_key
        self.nlist = new_nlist

        return (
            np.asarray(jax.device_get(coords_dev)),
            np.asarray(jax.device_get(boxes_dev)),
        )

    def get_box(self) -> np.ndarray:
        """Current box edge lengths (3,), nm, host numpy."""
        return np.asarray(jax.device_get(self.box))

    def get_energy(self, coords: np.ndarray, box: Optional[np.ndarray] = None) -> float:
        """
        Compute total periodic energy for given coordinates (and box; defaults
        to the sampler's current box if omitted).

        Args:
            coords: (N, 3) array in nm
            box: (3,) array in nm, or None to use the current box

        Returns:
            energy in kJ/mol
        """
        x = jnp.asarray(coords, dtype=self.x_dtype).reshape(self.N, 3)
        box = self.box if box is None else jnp.asarray(box, dtype=self.x_dtype)
        if self.use_neighbor_list:
            nlist = self._rebuild_nlist(x, box)
            return float(self.U_periodic(x, box, nlist))
        return float(self.U_periodic(x, box))


if __name__ == "__main__":
    ...
