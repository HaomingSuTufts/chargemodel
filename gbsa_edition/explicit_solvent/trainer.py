# explicit_solvent/trainer.py
# Delta-learning trainer for explicit-solvent hydration free energy optimization.
#
# Training loop mirrors Delta_Learning_Trainer from gbsa_edition/trainer.py, but:
#   - Water re-sampling can go through a pooled Ray actor set (see
#     explicit_solvent/ray_sampler.py, mirroring gbsa_edition/sampler.py's
#     SamplerWorker/create_pool/refresh_pool pattern) when
#     cfg.num_actors > 1 — refreshing all molecules' water ensembles
#     concurrently instead of one OpenMM MD run at a time. With
#     cfg.num_actors <= 1 (the default), refresh stays sequential via
#     dataset.refresh_water_cache, unchanged from before.
#   - No vacuum decoupling: AM1-BCC is assumed exact in vacuum, so the residual
#     is estimated purely from a two-state BAR in water — state A sampled under
#     AM1-BCC charges (fixed, from the static build), state B sampled under the
#     current model's predicted charges (periodically refreshed). Both states
#     are NPT (box vectors vary per frame; see dataset.py's water_box_nm).
#   - Frame energies for BAR come from explicit_solvent.pme_energy — a JAX PME
#     implementation matching OpenMM's NonbondedForce(nonbondedMethod=PME) —
#     evaluated directly on (coords, box, charges), not a linear-response proxy.
#   - Cache stores (am1bcc_q, water_params, coords_A, box_A, coords_B, box_B, target)
#   - Loss = explicit_delta_loss from explicit_solvent/loss.py
from __future__ import annotations

import dataclasses
import gc
import glob
import json
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

try:
    from explicit_solvent.config import ExplicitTrainerConfig
    from explicit_solvent.dataset import ExplicitMolDataset
    from explicit_solvent.loss import (
        explicit_delta_loss,
        explicit_delta_loss_analytic,
        explicit_delta_loss_with_components,
    )
    from explicit_solvent.pme_energy import (
        build_batched_pme_energy_fn,
        build_water_params,
        precompute_grid_shape,
    )
    from explicit_solvent import ray_sampler
    from explicit_solvent import sir_pool
except ImportError:
    from config import ExplicitTrainerConfig  # type: ignore
    from dataset import ExplicitMolDataset  # type: ignore
    from loss import (  # type: ignore
        explicit_delta_loss,
        explicit_delta_loss_analytic,
        explicit_delta_loss_with_components,
    )
    from pme_energy import (  # type: ignore
        build_batched_pme_energy_fn,
        build_water_params,
        precompute_grid_shape,
    )
    import ray_sampler  # type: ignore
    import sir_pool  # type: ignore

# Must match loss.py's kB_kJmolK exactly -- both convert the same BAR
# dimensionless z's to/from kJ/mol via the same Boltzmann constant.
_kB_kJmolK = 8.314462618e-3

try:
    from models.models import ChargeGNNV2
except ImportError:
    pass  # allow import without models present

kj_to_kcal: float = 0.23900573614

# ---------------------------------------------------------------------------
# Optimizer update helper (same pattern as implicit trainer)
# ---------------------------------------------------------------------------


def _update_model(model, grads, optimizer, opt_state):
    # optax needs a `params` pytree with the same structure as `grads`.
    # eqx.filter_value_and_grad returns None for every non-array leaf (model's
    # plain int/float attributes, e.g. num_layers/eps) — filtering here keeps
    # only array leaves so optax's tree_map-based update doesn't see a
    # structural mismatch (an array leaf where grads has None).
    updates, new_opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    return eqx.apply_updates(model, updates), new_opt_state


# ---------------------------------------------------------------------------
# Cache entry type alias
# (am1bcc_q, water_params, n_lig, grid_shape,
#  coords_A, box_A [state-A/AM1BCC, fixed],
#  coords_B, box_B [state-B/predicted, refreshed],
#  target)
# grid_shape (PME mesh size) is a static Python int-tuple, precomputed once
# per molecule at cache-load time — see pme_energy.precompute_grid_shape.
# ---------------------------------------------------------------------------
CacheEntry = Tuple[
    jnp.ndarray,
    Any,
    int,
    Tuple[int, int, int],
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]


class ExplicitDeltaTrainer:
    """
    Self-consistent delta-learning trainer for explicit-solvent ΔG_hyd.

    Each epoch:
      1. (Every refresh_interval epochs) Update each molecule's state-B
         cache for the current q_pred via sampling-importance-resampling
         (SIR, see _sir_reweight_water_cache) -- cheap, no MD. Only
         molecules where SIR itself has become too depleted (post-resampling
         ESS below cfg.ess_md_fallback_threshold) fall back to an actual
         OpenMM re-sample.
      2. Compute mean loss over training set and update model via autograd.
      3. Log and checkpoint.
    """

    def __init__(
        self,
        model,
        dataset: ExplicitMolDataset,
        cfg: Optional[ExplicitTrainerConfig] = None,
        opt: Optional[optax.GradientTransformation] = None,
        debug: bool = False,
    ):
        self.model = model
        self.dataset = dataset
        self.cfg = cfg or ExplicitTrainerConfig()
        self.optimizer = (
            optax.chain(
                optax.adamw(
                    learning_rate=self.cfg.lr,
                    weight_decay=self.cfg.weight_decay,
                )
            )
            if opt is None
            else opt
        )
        self.opt_state = self.optimizer.init(eqx.filter(self.model, eqx.is_array))
        self.debug = debug

        # Data-parallel training devices (see cfg.num_train_devices). All
        # local devices JAX can see are candidates -- this process's
        # CUDA_VISIBLE_DEVICES (sbatch_script/explicit_train_test.sh's
        # TRAIN_GPUS) determines which physical GPUs that actually is.
        # self._train_devices[0] is where self.model/self.opt_state live
        # and where the combined (post-aggregation) gradient update happens;
        # a single-entry list reproduces the original single-device behavior
        # exactly.
        available = jax.local_devices()

        # Data-parallel shards must all run on the SAME device type. An XLA
        # executable is compiled for one specific device kind, and JAX will
        # happily hand a program compiled for one shard's device to another
        # shard whose inputs have identical shapes -- which XLA then rejects
        # at execution time:
        #
        #   INVALID_ARGUMENT: executable is built for device CUDA:0 of type
        #   "NVIDIA A100-PCIE-40GB"; cannot run it on device CUDA:1 of type
        #   "NVIDIA A100-SXM4-40GB"
        #
        # (job 3783980, on pax144 -- some nodes carry a mix of A100 PCIE and
        # SXM4 cards behind a single "a100-40G" SLURM feature, so --constraint
        # cannot rule this out.) This only became reachable once molecules
        # were jitted individually and dealt round-robin across devices: with
        # the old one-program-per-shard layout each shard held a different set
        # of molecules, hence different shapes and its own cache entry, so
        # cross-device reuse never came up. Two same-shaped molecules on
        # different devices now share a cache entry, and on a mixed node that
        # is fatal. Restrict to one kind rather than trusting any cache layer
        # to key on it.
        if available:
            primary_kind = available[0].device_kind
            homogeneous = [d for d in available if d.device_kind == primary_kind]
            if len(homogeneous) != len(available):
                other = sorted(
                    {d.device_kind for d in available if d.device_kind != primary_kind}
                )
                print(
                    f"[WARN] mixed GPU types visible to this process: "
                    f"{len(homogeneous)}x '{primary_kind}' plus {', '.join(other)}. "
                    f"Restricting data-parallel training to the '{primary_kind}' "
                    f"device(s) -- a compiled executable cannot be shared across "
                    f"device types. Re-submit on a homogeneous node to use them all."
                )
            available = homogeneous

        n_train = max(1, min(self.cfg.num_train_devices, len(available)))
        if self.cfg.num_train_devices > len(available):
            print(
                f"[WARN] cfg.num_train_devices={self.cfg.num_train_devices} but only "
                f"{len(available)} usable device(s) for this process -- using {n_train}."
            )
        self._train_devices = available[:n_train]
        print(
            f"Data-parallel training on {len(self._train_devices)} x "
            f"'{self._train_devices[0].device_kind}'"
            if self._train_devices
            else "No training devices resolved"
        )

        # smiles → CacheEntry
        self.cache_train: Dict[str, CacheEntry] = {}
        self.cache_val: Dict[str, CacheEntry] = {}
        # smiles → dataset index (for refresh_water_cache)
        self._train_idx: Dict[str, int] = {}
        self._val_idx: Dict[str, int] = {}

        # Optional Ray actor pool for parallel water-cache refresh (see
        # ray_sampler.py). Populated by init_sampling_pool(); left None (and
        # _refresh_water_cache falls back to the sequential path) whenever
        # cfg.num_actors <= 1.
        self._pool_id: Optional[str] = None
        self._smiles_to_job_id: Dict[str, int] = {}
        self._job_id_to_smiles: Dict[int, str] = {}

        # smiles → charges that generated the CURRENT state-B cache frames
        # (am1bcc_q initially, since state B starts as a copy of state A --
        # see _load_cache). Used by _water_cache_ess_frac to decide whether
        # a molecule's state-B ensemble still has enough importance-sampling
        # overlap with the current q_pred, or needs an actual MD re-sample.
        self._q_at_refresh: Dict[str, np.ndarray] = {}
        # smiles → q_pred a dispatched-but-not-yet-completed refresh job was
        # sent with, so _q_at_refresh can be updated once results land.
        self._pending_q_pred: Dict[str, np.ndarray] = {}

        # GPU-backed SIR actor pool (see sir_pool.py). Populated by
        # init_sir_pool() when cfg.num_sir_actors > 0; left None otherwise,
        # in which case _refresh_water_cache_pooled falls back to
        # _sir_reweight_water_cache's in-driver sequential path.
        self._sir_pool_id: Optional[str] = None
        self._sir_smiles_to_job_id: Dict[str, int] = {}
        self._sir_job_id_to_smiles: Dict[int, str] = {}

        # Drives the SIR resampling draw in _sir_reweight_water_cache.
        self._resample_rng = np.random.default_rng(self.cfg.resample_seed)

        # smiles -> U_batch closure (build_batched_pme_energy_fn's return
        # value), reused across every refresh round by _sir_reweight_water_cache.
        # build_batched_pme_energy_fn returns a plain Python closure, not an
        # @jax.jit-wrapped one -- it only becomes part of a compiled program
        # when called *inside* an eqx.filter_jit (training goes through
        # _loss_and_grad_one). Calling it standalone every refresh round (as
        # SIR reweighting does) would otherwise trigger a fresh XLA compile
        # per molecule per epoch (~754 = 377 molecules x 2 energy evals every
        # single epoch), fragmenting the BFC allocator -- the same failure
        # mode documented in explicit_train_test.sh's ACTOR_CPUS comment, and
        # what caused an OOM crash on the second refresh round in practice.
        # Caching the closures here is what keeps that compile off the
        # per-epoch path; _loss_and_grad_one relies on JAX's own jit cache
        # for the equivalent reuse on the training side.
        self._ess_energy_fns: Dict[str, Any] = {}

        # Set by request_stop() (e.g. a SIGUSR1 handler installed by the
        # driver script when SLURM is about to hit the job's time limit).
        # Checked once per epoch in fit() so a checkpoint is written and
        # fit() returns cleanly instead of being killed mid-epoch.
        self._stop_requested: bool = False

    def request_stop(self) -> None:
        """Ask fit() to checkpoint and return at the next epoch boundary."""
        self._stop_requested = True

    def __del__(self):
        if self._pool_id:
            ray_sampler.destroy_pool(self._pool_id)
        if self._sir_pool_id:
            sir_pool.destroy_sir_pool(self._sir_pool_id)

    def close(self):
        """Manually close the Ray sampling/SIR pools, if any were created."""
        if self._pool_id:
            ray_sampler.destroy_pool(self._pool_id)
            self._pool_id = None
        if self._sir_pool_id:
            sir_pool.destroy_sir_pool(self._sir_pool_id)
            self._sir_pool_id = None

    # -----------------------------------------------------------------------
    # Ray pool management (parallel water-cache refresh)
    # -----------------------------------------------------------------------

    def init_sampling_pool(
        self, train_ds: ExplicitMolDataset, val_ds: Optional[ExplicitMolDataset] = None
    ) -> None:
        """
        Build one persistent Ray actor pool covering every molecule in
        train_ds (+ val_ds), so _refresh_water_cache can later dispatch all
        molecules' NPT re-sampling in a single batched, concurrent round
        instead of a Python for-loop over dataset.refresh_water_cache.
        Call once, after _load_cache, before the first refresh.
        """
        sampler_kwargs = dataclasses.asdict(self.dataset.sampler_cfg)

        systems = []
        smi_list = []
        for ds in ([train_ds] if val_ds is None else [train_ds, val_ds]):
            for i in range(len(ds)):
                rec = ds[i]
                meta = rec.meta
                systems.append(
                    (
                        meta["system_xml"],
                        meta["pdb_text"],
                        meta["init_positions_nm"],
                        int(meta["n_ligand_atoms"]),
                        sampler_kwargs,
                        rec.smiles,
                    )
                )
                smi_list.append(rec.smiles)

        self._pool_id = ray_sampler.create_pool(
            systems,
            address=self.cfg.ray_address,
            num_actors=max(1, self.cfg.num_actors),
            actor_cpus=self.cfg.actor_cpus,
            actor_gpus=self.cfg.actor_gpus,
        )
        self._smiles_to_job_id = {smi: jid for jid, smi in enumerate(smi_list)}
        self._job_id_to_smiles = {jid: smi for jid, smi in enumerate(smi_list)}

    def init_sir_pool(self, train_ds: ExplicitMolDataset) -> None:
        """
        Build one persistent GPU-backed SIR actor pool (see sir_pool.py)
        covering every molecule in train_ds's cache (self.cache_train --
        only train molecules ever get their state-B cache refreshed). Call
        once, after _load_cache, before the first refresh. Only meaningful
        when cfg.num_sir_actors > 0; otherwise _refresh_water_cache_pooled
        stays on the in-driver sequential _sir_reweight_water_cache path.
        """
        specs = []
        smi_list = []
        for i in range(len(train_ds)):
            rec = train_ds[i]
            smi = rec.smiles
            _aq, water_params, n_lig, grid_shape, _cA, _bA, _cB, _bB, _tgt = self.cache_train[smi]
            ctx = (
                water_params,
                n_lig,
                self.dataset.cutoff_nm,
                grid_shape,
                self.dataset.ewald_error_tolerance,
                self.cfg.ess_frame_batch_size,
            )
            specs.append((ctx, smi))
            smi_list.append(smi)

        self._sir_pool_id = sir_pool.create_sir_pool(
            specs,
            address=self.cfg.ray_address,
            num_actors=max(1, self.cfg.num_sir_actors),
            temperature_K=self.cfg.temperature_K,
        )
        self._sir_smiles_to_job_id = {smi: jid for jid, smi in enumerate(smi_list)}
        self._sir_job_id_to_smiles = {jid: smi for jid, smi in enumerate(smi_list)}

    # -----------------------------------------------------------------------
    # Cache management
    # -----------------------------------------------------------------------

    def _load_cache(
        self,
        ds: ExplicitMolDataset,
        cache: Dict[str, CacheEntry],
        idx_map: Dict[str, int],
    ) -> None:
        """
        Populate cache and index map from a dataset.

        State B (predicted-charge ensemble) starts as a copy of state A
        (AM1-BCC ensemble) — a warm start assuming small initial δq — and is
        replaced by _refresh_water_cache once training begins.
        """
        for i in range(len(ds)):
            rec = ds[i]
            meta = rec.meta
            water_params = build_water_params(meta["system_xml"])
            # Static hyperparameter (PME mesh size) — must be derived from a
            # concrete params.box here, outside any jit trace; see
            # pme_energy.precompute_grid_shape's docstring.
            grid_shape = precompute_grid_shape(
                water_params, self.dataset.cutoff_nm, self.dataset.ewald_error_tolerance
            )
            # Cache entries are plain numpy (host) arrays, not jnp (device)
            # arrays: with 377 molecules resident the whole run, keeping
            # these permanently on-device wasted several GB of GPU memory
            # between refresh rounds for no benefit, since every consumer
            # (_epoch_loss_and_grad_sharded's explicit per-molecule
            # jax.device_put, and the forward-only _epoch_loss_only) already
            # transfers host arrays to whichever device it needs on its own
            # -- storing jnp here just meant an extra device-to-device hop
            # for sharded training and 377 small standalone host->device
            # dispatches per refresh round for nothing (see
            # _write_cache_state_b). Note this does mean the unchanging
            # state-A arrays (coords_A/box_A/am1bcc_q/water_params) are
            # re-transferred every epoch; see _epoch_loss_and_grad_sharded.
            coords_A = np.asarray(meta["water_all_coords"], dtype=np.float32)
            box_A = np.asarray(meta["water_box_nm"], dtype=np.float32)
            entry: CacheEntry = (
                np.asarray(meta["am1bcc_charges"], dtype=np.float32),
                water_params,
                int(meta["n_ligand_atoms"]),
                grid_shape,
                coords_A,
                box_A,
                coords_A,
                box_A,
                np.asarray(rec.target.y, dtype=np.float32),
            )
            cache[rec.smiles] = entry
            idx_map[rec.smiles] = i
            self._q_at_refresh[rec.smiles] = np.asarray(
                meta["am1bcc_charges"], dtype=np.float32
            )

    def _log_gpu_mem(self, tag: str) -> None:
        """
        Print JAX's GPU memory_stats() under `tag`, if available (GPU
        backend only -- silently no-ops on CPU). Diagnostic for the
        recurring OOM in _sir_reweight_water_cache: bytes_in_use climbing
        monotonically would indicate a genuine leak (e.g. _ess_energy_fns'
        cached closures retaining device buffers); a shrinking
        largest_free_block_bytes while bytes_in_use stays roughly flat would
        indicate fragmentation instead (plenty of total free memory, but no
        single contiguous block big enough for a new allocation) -- the two
        have very different fixes.
        """
        try:
            devices = jax.local_devices(backend="gpu")
            if not devices:
                return
            stats = devices[0].memory_stats()
        except Exception as e:  # noqa: BLE001 -- diagnostic-only, must never crash training
            print(f"[gpu-mem] {tag}: memory_stats() failed ({e!r})")
            return
        if stats is None:
            print(f"[gpu-mem] {tag}: memory_stats() unavailable on this backend")
            return
        def gb(k):
            v = stats.get(k)
            return f"{v / 1e9:.3f}GB" if v is not None else "n/a"
        print(
            f"[gpu-mem] {tag}: bytes_in_use={gb('bytes_in_use')} "
            f"peak_bytes_in_use={gb('peak_bytes_in_use')} "
            f"largest_free_block_bytes={gb('largest_free_block_bytes')} "
            f"bytes_limit={gb('bytes_limit')} pool_bytes={gb('pool_bytes')}"
        )

    def _sir_reweight_water_cache(
        self, smi: str, entry: CacheEntry, q_old: np.ndarray, q_new: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Sampling-importance-resampling (SIR): each existing state-B frame x_i
        (generated under q_old) has probability w_i ∝ exp(-beta*(U_new(x_i) -
        U_old(x_i))) of being a representative sample of q_new's Boltzmann
        distribution. Draw a new frame set of the same size from the
        existing frames WITH REPLACEMENT according to these normalized
        weights -- likely configurations are kept (and may be duplicated,
        i.e. "reweighted"), unlikely ones are dropped ("rejected") -- purely
        from cached frames and forward JAX energy evaluations, no new MD.

        Returns (resampled_coords, resampled_box, ess_frac). ess_frac (post-
        resampling effective-sample-size fraction) is a depletion diagnostic
        for the caller: if only a handful of distinct frames dominate the
        weights, resampling mostly duplicates those few and the ensemble
        stops carrying new information -- the caller falls back to real MD
        only in that regime.
        """
        _aq, water_params, n_lig, grid_shape, _cA, _bA, coords_B, box_B, _tgt = entry
        beta = 1.0 / (_kB_kJmolK * self.cfg.temperature_K)
        U_batch = self._ess_energy_fns.get(smi)
        if U_batch is None:
            U_batch = build_batched_pme_energy_fn(
                water_params,
                n_lig,
                self.dataset.cutoff_nm,
                grid_shape,
                self.dataset.ewald_error_tolerance,
                frame_batch_size=self.cfg.ess_frame_batch_size,
            )
            self._ess_energy_fns[smi] = U_batch
        U_old = U_batch(coords_B, box_B, jnp.asarray(q_old, dtype=jnp.float32))
        U_new = U_batch(coords_B, box_B, jnp.asarray(q_new, dtype=jnp.float32))
        z = beta * (U_new - U_old)  # -log(w_i) up to an additive constant
        log_w = -z
        log_w = log_w - jnp.max(log_w)  # normalize for numerical stability
        w = jnp.asarray(jnp.exp(log_w))
        w_np = np.asarray(w / jnp.sum(w))
        ess_frac = float(1.0 / np.sum(w_np**2)) / w_np.shape[0]

        M = w_np.shape[0]
        idx = self._resample_rng.choice(M, size=M, replace=True, p=w_np)
        return np.asarray(coords_B)[idx], np.asarray(box_B)[idx], ess_frac

    def _refresh_water_cache(
        self,
        ds: ExplicitMolDataset,
        cache: Dict[str, CacheEntry],
        idx_map: Dict[str, int],
        label: str = "train",
    ) -> None:
        """
        Update every molecule's state-B cache for the current q_pred via SIR
        reweighting (_sir_reweight_water_cache) -- cheap, no MD. Only
        molecules where SIR itself has become too depleted (post-resampling
        ESS below cfg.ess_md_fallback_threshold -- weights have collapsed
        onto so few distinct frames that resampling just duplicates them)
        fall back to an actual OpenMM re-sample.

        Uses the Ray pool (all molecules resampled concurrently in one round)
        when init_sampling_pool() has been called; otherwise falls back to
        the original one-molecule-at-a-time ds.refresh_water_cache loop.

        `label` only tags the log lines with which split is being refreshed
        ("train"/"val") -- both go through identical machinery, since
        init_sampling_pool() registers train and val molecules in the same
        actor pool and every step below keys off smiles, not split.
        """
        if self._pool_id is not None:
            self._refresh_water_cache_pooled(ds, cache, label=label)
            return

        self._log_gpu_mem("refresh start (sequential)")
        n_resampled = 0
        for i in range(len(ds)):
            rec = ds[i]
            smi = rec.smiles
            delta_q = self._predict_delta_q(rec)
            am1bcc_q = np.asarray(rec.meta["am1bcc_charges"], dtype=np.float32)
            q_pred = am1bcc_q + delta_q

            q_gen = self._q_at_refresh.get(smi, am1bcc_q)
            coords_rs, box_rs, ess_frac = self._sir_reweight_water_cache(smi, cache[smi], q_gen, q_pred)
            if ess_frac >= self.cfg.ess_md_fallback_threshold:
                self._write_cache_state_b(cache, smi, coords_rs, box_rs)
                self._q_at_refresh[smi] = q_pred
                # Each SIR call is a standalone XLA dispatch outside the big
                # fused training program -- occasional gc.collect() is a
                # cheap defensive measure against buildup across ~377 of
                # these per round (see ess_frame_batch_size comment in
                # config.py). Thinned to every 100 (was 25): with the
                # correct JAX allocator now set (cuda_malloc_async, see
                # explicit_train_head.sh) this is just a light backstop, not
                # the primary fragmentation defense it used to stand in for.
                if i % 100 == 0:
                    gc.collect()
                    self._log_gpu_mem(f"refresh molecule {i}/{len(ds)} (sequential)")
                continue

            # `ds`, NOT self.dataset: idx_map's indices are positions within
            # the dataset that was passed in, so resolving them against the
            # trainer's (training) dataset would re-sample a completely
            # different molecule whenever this is called for the val split.
            # Latent until refresh_val made val take this path too.
            all_coords, box_nm = ds.refresh_water_cache(idx_map[smi], q_pred)
            self._write_cache_state_b(cache, smi, all_coords, box_nm)
            self._q_at_refresh[smi] = q_pred
            n_resampled += 1
        self._log_gpu_mem("refresh end (sequential)")
        print(
            f"[{label}] water-cache refresh: {n_resampled}/{len(ds)} molecules needed a "
            f"real MD re-sample (SIR depleted below {self.cfg.ess_md_fallback_threshold}); "
            f"rest updated via SIR reweighting"
        )

    def _sir_pass_sequential(
        self, ds: ExplicitMolDataset, cache: Dict[str, CacheEntry]
    ) -> Tuple[Optional[int], list]:
        """
        In-driver, one-molecule-at-a-time SIR pass (the original path, used
        when cfg.num_sir_actors <= 0). Shares the training process's GPU --
        fine at small scale, but this is what OOM'd on the full training set
        (see logs/explicit_train_test.2594163.out/.err). Returns
        (n_reweighted, jobs) for the caller to dispatch any MD fallback
        jobs, or (None, []) if a stop request cut the pass short.
        """
        jobs = []
        n_reweighted = 0
        self._log_gpu_mem("refresh start (pooled, sequential SIR)")
        for i in range(len(ds)):
            # GNN inference here is negligible per-molecule, but this loop
            # runs before refresh_pool's own should_stop polling begins --
            # without a check here, a signal landing during this phase goes
            # unnoticed until the whole (many-hour) refresh round completes.
            if self._stop_requested:
                print(
                    f"_sir_pass_sequential: stop requested while building "
                    f"jobs ({i}/{len(ds)} done) -- abandoning this refresh round."
                )
                return None, []
            rec = ds[i]
            smi = rec.smiles
            delta_q = self._predict_delta_q(rec)
            am1bcc_q = np.asarray(rec.meta["am1bcc_charges"], dtype=np.float32)
            q_pred = am1bcc_q + delta_q

            q_gen = self._q_at_refresh.get(smi, am1bcc_q)
            coords_rs, box_rs, ess_frac = self._sir_reweight_water_cache(smi, cache[smi], q_gen, q_pred)
            if ess_frac >= self.cfg.ess_md_fallback_threshold:
                # SIR resample is trustworthy enough -- adopt it, no MD needed.
                self._write_cache_state_b(cache, smi, coords_rs, box_rs)
                self._q_at_refresh[smi] = q_pred
                n_reweighted += 1
                # Defensive periodic GC against per-call device-buffer
                # buildup across ~377 standalone SIR dispatches in one round.
                # Thinned to every 100 (was 25) now that the correct JAX
                # allocator is set (cuda_malloc_async) -- this is a light
                # backstop, not the primary fragmentation defense anymore.
                if i % 100 == 0:
                    gc.collect()
                    self._log_gpu_mem(f"refresh molecule {i}/{len(ds)} (pooled, sequential SIR)")
                continue

            # SIR itself has collapsed onto too few distinct frames -- only
            # now is a real MD re-sample worth its cost.
            jobs.append((self._smiles_to_job_id[smi], q_pred))
            self._pending_q_pred[smi] = q_pred

        self._log_gpu_mem("refresh end of SIR pass (pooled, sequential SIR)")
        return n_reweighted, jobs

    def _sir_pass_gpu_pool(
        self, ds: ExplicitMolDataset, cache: Dict[str, CacheEntry]
    ) -> Tuple[Optional[int], list]:
        """
        GPU-pool SIR pass (cfg.num_sir_actors > 0, see sir_pool.py): every
        molecule's SIR reweighting is dispatched as one batched round to a
        pool of actors, each pinned to its own GPU -- physically separate
        from the training process's GPU, so the two can never fragment or
        starve each other's memory (the failure mode _sir_pass_sequential
        hit on the full training set). Also parallelizes the round itself
        across however many GPUs are dedicated to the pool. Returns
        (n_reweighted, jobs) for the caller to dispatch any MD fallback
        jobs, or (None, []) if a stop request cut the pass short.
        """
        self._log_gpu_mem("refresh start (pooled, GPU SIR)")
        sir_jobs = []
        q_pred_by_smi: Dict[str, np.ndarray] = {}
        for i in range(len(ds)):
            if self._stop_requested:
                print(
                    f"_sir_pass_gpu_pool: stop requested while building "
                    f"jobs ({i}/{len(ds)} done) -- abandoning this refresh round."
                )
                return None, []
            rec = ds[i]
            smi = rec.smiles
            delta_q = self._predict_delta_q(rec)
            am1bcc_q = np.asarray(rec.meta["am1bcc_charges"], dtype=np.float32)
            q_pred = am1bcc_q + delta_q
            q_pred_by_smi[smi] = q_pred

            q_gen = self._q_at_refresh.get(smi, am1bcc_q)
            _aq, _wp, _nl, _gs, _cA, _bA, coords_B, box_B, _tgt = cache[smi]
            seed = int(self._resample_rng.integers(0, 2**31 - 1))
            sir_jobs.append((
                self._sir_smiles_to_job_id[smi], q_gen, q_pred, coords_B, box_B, seed,
            ))

        results = sir_pool.sir_reweight_pool(
            self._sir_pool_id, sir_jobs, should_stop=lambda: self._stop_requested
        )

        n_reweighted = 0
        jobs = []
        seen: set = set()
        for job_id, res in results:
            smi = self._sir_job_id_to_smiles[job_id]
            seen.add(smi)
            q_pred = q_pred_by_smi[smi]
            ess_frac = res["ess_frac"]
            if ess_frac >= self.cfg.ess_md_fallback_threshold:
                self._write_cache_state_b(cache, smi, res["coords"], res["box_nm"])
                self._q_at_refresh[smi] = q_pred
                n_reweighted += 1
                continue
            jobs.append((self._smiles_to_job_id[smi], q_pred))
            self._pending_q_pred[smi] = q_pred

        missing = len(sir_jobs) - len(seen)
        if missing > 0:
            print(
                f"_sir_pass_gpu_pool: {missing}/{len(sir_jobs)} molecule(s) had no "
                "result this round (actor failure or stop request) -- keeping "
                "their prior/stale state-B cache entry"
            )
        self._log_gpu_mem("refresh end of SIR pass (pooled, GPU SIR)")
        return n_reweighted, jobs

    def _sir_pass_disabled(
        self, ds: ExplicitMolDataset, cache: Dict[str, CacheEntry]
    ) -> Tuple[Optional[int], list]:
        """
        cfg.disable_sir experiment hook: skip SIR reweighting's PME energy
        evaluations entirely and dispatch every molecule for a real OpenMM
        MD re-sample every round -- e.g. to test whether GPU-accelerated MD
        (ExplicitSamplerConfig.platform="CUDA") alone is fast enough without
        SIR. Returns (0, jobs=every molecule), or (None, []) if a stop
        request cut the pass short.
        """
        jobs = []
        for i in range(len(ds)):
            if self._stop_requested:
                print(
                    f"_sir_pass_disabled: stop requested while building "
                    f"jobs ({i}/{len(ds)} done) -- abandoning this refresh round."
                )
                return None, []
            rec = ds[i]
            smi = rec.smiles
            delta_q = self._predict_delta_q(rec)
            am1bcc_q = np.asarray(rec.meta["am1bcc_charges"], dtype=np.float32)
            q_pred = am1bcc_q + delta_q
            jobs.append((self._smiles_to_job_id[smi], q_pred))
            self._pending_q_pred[smi] = q_pred
        return 0, jobs

    def _refresh_water_cache_pooled(
        self, ds: ExplicitMolDataset, cache: Dict[str, CacheEntry], label: str = "train"
    ) -> None:
        if self.cfg.disable_sir:
            n_reweighted, jobs = self._sir_pass_disabled(ds, cache)
        elif self._sir_pool_id is not None:
            n_reweighted, jobs = self._sir_pass_gpu_pool(ds, cache)
        else:
            n_reweighted, jobs = self._sir_pass_sequential(ds, cache)
        if n_reweighted is None:
            return  # stop requested mid-pass -- already logged/handled by the helper

        print(
            f"[{label}] water-cache refresh: {n_reweighted}/{len(ds)} molecules updated via "
            f"SIR reweighting (no MD); dispatching {len(jobs)}/{len(ds)} depleted molecules "
            f"for a real MD re-sample"
        )
        if not jobs:
            return

        if (
            self.cfg.disable_sir
            and self.cfg.reset_context_every_refresh
            and self._pool_id is not None
        ):
            # Only in "solid resample" mode, where every molecule (hence
            # every actor) is getting a fresh real MD run this round anyway
            # -- see config.py's reset_context_every_refresh for why this is
            # skipped when only a few molecules fell back from SIR.
            self._log_gpu_mem("refresh: resetting sampler contexts before real-MD dispatch")
            ray_sampler.clear_context_in_pool(self._pool_id)

        results = ray_sampler.refresh_pool(
            self._pool_id, jobs, should_stop=lambda: self._stop_requested
        )
        self._log_gpu_mem("real-MD refresh: results received, before writing state B")
        for job_id, res in results:
            smi = self._job_id_to_smiles[job_id]
            if smi not in cache:
                continue  # this job belongs to the other split's cache
            error = res.get("error")
            if error is not None:
                # "nan_detected" (non-finite MD output) or "sample_failed"
                # (the OpenMM call itself raised -- e.g. a CUDA-platform
                # updateParametersInContext size mismatch, see
                # ray_sampler.run_idx_batch's per-task exception handling)
                # -- either way, no usable coords/box_nm this round; keep
                # the molecule's prior/stale state-B cache entry and retry
                # next refresh round.
                print(f"[WARN] water refresh for {smi} failed ({error}); keeping stale state B")
                self._pending_q_pred.pop(smi, None)
                continue
            self._write_cache_state_b(cache, smi, res["coords"], res["box_nm"])
            self._q_at_refresh[smi] = self._pending_q_pred.pop(smi)
        # _write_cache_state_b is now a pure host-side (numpy) dict update --
        # no per-molecule device allocation happens in this loop any more
        # (see CacheEntry's numpy-array note in _load_cache), so the
        # gc.collect()-every-25 that used to live here no longer has
        # anything to clean up.
        self._log_gpu_mem("real-MD refresh: done writing state B")

    @staticmethod
    def _write_cache_state_b(cache: Dict[str, CacheEntry], smi: str, all_coords, box_nm) -> None:
        aq, water_params, n_lig, grid_shape, coords_A, box_A, _cB, _bB, tgt = cache[smi]
        cache[smi] = (
            aq,
            water_params,
            n_lig,
            grid_shape,
            coords_A,
            box_A,
            np.asarray(all_coords, dtype=np.float32),
            np.asarray(box_nm, dtype=np.float32),
            tgt,
        )

    # -----------------------------------------------------------------------
    # Model inference
    # -----------------------------------------------------------------------

    def _predict_delta_q(self, rec) -> np.ndarray:
        """Run GNN and return δq as (N_lig,) float32 numpy array."""
        out = self.model(rec.graph, mask=None)
        return np.asarray(jnp.ravel(out.nodes), dtype=np.float32)

    # -----------------------------------------------------------------------
    # Loss computation (JIT-compiled per epoch)
    # -----------------------------------------------------------------------

    @staticmethod
    def _loss_one(
        model,
        graph,
        am1bcc_q,
        water_params,
        n_lig,
        grid_shape,
        coords_A,
        box_A,
        coords_B,
        box_B,
        target,
        cutoff_nm,
        ewald_tol,
        T,
        frame_batch_size,
        use_analytic: bool = True,
    ):
        # use_analytic selects explicit_delta_loss_analytic (custom_vjp, hand-
        # derived backward pass) for training, vs. plain explicit_delta_loss
        # for gradient-free evaluation (validation/diagnostics). This isn't
        # just an optimization: under eqx.filter_jit with no surrounding
        # jax.grad, custom_vjp's primitive stages *all* of its positional
        # args (including static Python ints like n_lig) into the jaxpr,
        # promoting them to tracers and breaking `params.nonbonded.q[n_lig:]`
        # in pme_energy.py (IndexError: slice entries must be static
        # integers). Under jax.grad (training), custom_vjp's partial-eval
        # instead runs the forward function eagerly with concrete args, so
        # the bug never surfaces there — but validate()/_epoch_loss_only
        # call this with no grad active, so they must use the plain version.
        out = model(graph, mask=None)
        delta_q = jnp.ravel(out.nodes)
        loss_fn = explicit_delta_loss_analytic if use_analytic else explicit_delta_loss
        return loss_fn(
            delta_q,
            am1bcc_q,
            water_params,
            n_lig,
            grid_shape,
            coords_A,
            box_A,
            coords_B,
            box_B,
            target,
            cutoff_nm,
            ewald_tol,
            T,
            frame_batch_size,
        )

    # -- Per-molecule loss, JIT-compiled once and then reused for the rest of
    # the run -------------------------------------------------------------
    #
    # This used to be a single eqx.filter_jit whose body was a Python list
    # comprehension over every molecule in the (shard's) epoch: ~94 molecules
    # x 4 U_batch calls each (loss.py's UA_on_A/UB_on_A/UA_on_B/UB_on_B),
    # every one of them a full PME graph over a ~1300-atom solvated box, all
    # unrolled into one jaxpr under filter_value_and_grad. Molecules have
    # different atom counts and grid_shapes, so nothing was shared between
    # them and each of the K shards traced its own copy from scratch.
    #
    # Tracing that is pure single-threaded Python, and it is NOT what
    # JAX_COMPILATION_CACHE_DIR caches -- that cache is keyed on the finished
    # jaxpr, so you have to trace before you can look anything up. Every
    # process start therefore paid the full cost again: job 3758604 sat in
    # jax's trace_to_jaxpr for 5h53m with all four A100s at 0% utilization
    # and one core pinned at 94%, before XLA compilation had even begun. The
    # same symptom was previously misattributed to the NFS-backed .jax_cache
    # (jobs 3734060/3753492) and then to shard size (the K=2/K=4 retries);
    # neither was the cause, which is why neither fix helped.
    #
    # Jitting one molecule at a time gives one small program per distinct
    # molecule shape instead. Each traces and compiles in seconds -- the
    # debug diagnostics measured ~5.9s per molecule for this same PME loss
    # run fully eagerly -- and JAX then reuses it for every later epoch, with
    # JAX_COMPILATION_CACHE_DIR persisting it across restarts. Steady state
    # is the useful one: the compiled program stays put and each epoch only
    # feeds it the refreshed state-B coordinates and the current model's
    # charges. Per-molecule GPU work (4 PME lax.maps over 100-frame chunks)
    # is far more than enough to keep an A100 busy, so nothing is lost by not
    # fusing molecules together.
    @staticmethod
    @eqx.filter_jit
    def _loss_and_grad_one(
        model,
        graph,
        am1bcc_q,
        water_params,
        n_lig,
        grid_shape,
        coords_A,
        box_A,
        coords_B,
        box_B,
        target,
        cutoff_nm,
        ewald_tol,
        T,
        frame_batch_size,
    ):
        def _loss(m):
            return ExplicitDeltaTrainer._loss_one(
                m,
                graph,
                am1bcc_q,
                water_params,
                n_lig,
                grid_shape,
                coords_A,
                box_A,
                coords_B,
                box_B,
                target,
                cutoff_nm,
                ewald_tol,
                T,
                frame_batch_size,
                use_analytic=True,
            )

        # Same eqx.filter_value_and_grad as before, just scoped to one
        # molecule: grads are None at every non-array model leaf, which is
        # what self.opt_state's structure was built from at __init__ time.
        return eqx.filter_value_and_grad(_loss)(model)

    @staticmethod
    @eqx.filter_jit
    def _loss_only_one(
        model,
        graph,
        am1bcc_q,
        water_params,
        n_lig,
        grid_shape,
        coords_A,
        box_A,
        coords_B,
        box_B,
        target,
        cutoff_nm,
        ewald_tol,
        T,
        frame_batch_size,
    ):
        return ExplicitDeltaTrainer._loss_one(
            model,
            graph,
            am1bcc_q,
            water_params,
            n_lig,
            grid_shape,
            coords_A,
            box_A,
            coords_B,
            box_B,
            target,
            cutoff_nm,
            ewald_tol,
            T,
            frame_batch_size,
            use_analytic=False,
        )

    def _epoch_loss_and_grad_sharded(
        self,
        model,
        graphs,
        am1bcc_q_t,
        water_params_t,
        n_lig_t,
        grid_shape_t,
        coords_A_t,
        box_A_t,
        coords_B_t,
        box_B_t,
        targets_t,
        cutoff_nm,
        ewald_tol,
        T,
        frame_batch_size,
    ):
        """
        Epoch loss + gradient: per-molecule jitted loss+grad (see
        _loss_and_grad_one) accumulated into one mean gradient, so the
        optimizer still sees a single combined update, identical in
        shape/semantics to averaging over all molecules at once.

        With cfg.num_train_devices > 1 the molecules are dealt round-robin
        across self._train_devices and each device accumulates its own
        partial sum; the partials move to the primary device and combine at
        the end. K == 1 is the same code path with one device (this replaces
        the old separate single-device _epoch_loss_and_grad entry point).

        Each molecule's arrays are transferred and dispatched individually
        rather than device_put as one whole-shard pytree: JAX dispatch is
        async, so the transfers pipeline behind the compute, and a molecule's
        inputs become collectable as soon as its computation retires --
        bounding peak memory to the handful of molecules actually in flight
        instead of the whole shard.

        n_lig_t/grid_shape_t are deliberately NOT device_put -- they must
        stay plain Python ints/tuples (used for static slicing inside
        pme_energy.py), not become traced 0-d arrays.
        """
        devices = self._train_devices
        K = len(devices)
        N = len(graphs)

        # jax.device_put(model, dev) directly would move EVERY leaf of the
        # model to dev, including non-array hyperparameters that equinox
        # normally keeps as plain Python values (and so returns None
        # gradients for, in eqx.filter_value_and_grad). device_put converts
        # a plain int/float leaf into a real 0-d jax.Array, and equinox then
        # treats it as differentiable -- producing a REAL (non-None)
        # gradient there instead of None, which mismatches self.opt_state's
        # structure (built once from the original model at __init__ time)
        # and crashes optax's update with "unsupported operand type(s) for
        # *: 'float' and 'NoneType'" (hit in practice, job 3505010).
        # Partition once here (same model every shard -- no need to redo
        # this pytree traversal K times) so only the genuine array leaves
        # move per-shard; static leaves stay untouched.
        array_part, static_part = eqx.partition(model, eqx.is_array)
        shard_models = [
            eqx.combine(jax.device_put(array_part, dev), static_part) for dev in devices
        ]

        # Per-device running (loss_sum, grad_sum, n_molecules).
        acc = [None] * K

        for i in range(N):
            k = i % K
            dev = devices[k]
            # One combined device_put per molecule instead of 8 separate
            # calls -- same data moved, one dispatch instead of eight.
            (
                graph_i,
                am1bcc_q_i,
                water_params_i,
                coords_A_i,
                box_A_i,
                coords_B_i,
                box_B_i,
                target_i,
            ) = jax.device_put(
                (
                    graphs[i],
                    am1bcc_q_t[i],
                    water_params_t[i],
                    coords_A_t[i],
                    box_A_t[i],
                    coords_B_t[i],
                    box_B_t[i],
                    targets_t[i],
                ),
                dev,
            )
            loss_i, grads_i = ExplicitDeltaTrainer._loss_and_grad_one(
                shard_models[k],
                graph_i,
                am1bcc_q_i,
                water_params_i,
                n_lig_t[i],
                grid_shape_t[i],
                coords_A_i,
                box_A_i,
                coords_B_i,
                box_B_i,
                target_i,
                cutoff_nm,
                ewald_tol,
                T,
                frame_batch_size,
            )
            if acc[k] is None:
                acc[k] = (loss_i, grads_i, 1)
            else:
                loss_sum, grad_sum, n = acc[k]
                acc[k] = (
                    loss_sum + loss_i,
                    # tree_map skips None leaves (it reads them as empty
                    # subtrees), and both operands have None in exactly the
                    # same places, so the filtered-out model leaves stay
                    # None all the way through to optax.
                    jax.tree_util.tree_map(jnp.add, grad_sum, grads_i),
                    n + 1,
                )

        primary = devices[0]
        filled = [a for a in acc if a is not None]
        total_n = sum(n for _, _, n in filled)

        loss_sum_on_primary = jnp.sum(
            jnp.stack([jax.device_put(l, primary) for l, _, _ in filled])
        )
        mean_loss = loss_sum_on_primary / total_n

        grads_on_primary = [jax.device_put(g, primary) for _, g, _ in filled]
        grad_total = grads_on_primary[0]
        for g in grads_on_primary[1:]:
            grad_total = jax.tree_util.tree_map(jnp.add, grad_total, g)
        mean_grads = jax.tree_util.tree_map(lambda x: x / total_n, grad_total)

        return mean_loss, mean_grads

    def _epoch_loss_only(
        self,
        model,
        graphs,
        am1bcc_q_t,
        water_params_t,
        n_lig_t,
        grid_shape_t,
        coords_A_t,
        box_A_t,
        coords_B_t,
        box_B_t,
        targets_t,
        cutoff_nm,
        ewald_tol,
        T,
        frame_batch_size,
    ):
        """
        Forward-only epoch loss (validation/evaluation) -- the same
        per-molecule jit structure as _epoch_loss_and_grad_sharded, minus the
        gradient, and so with the same one-small-program-per-molecule
        compile behaviour rather than one unrolled mega-jaxpr.

        Runs on the default device (where self.model lives); validation is
        not sharded.
        """
        total = None
        for i in range(len(graphs)):
            loss_i = ExplicitDeltaTrainer._loss_only_one(
                model,
                graphs[i],
                am1bcc_q_t[i],
                water_params_t[i],
                n_lig_t[i],
                grid_shape_t[i],
                coords_A_t[i],
                box_A_t[i],
                coords_B_t[i],
                box_B_t[i],
                targets_t[i],
                cutoff_nm,
                ewald_tol,
                T,
                frame_batch_size,
            )
            total = loss_i if total is None else total + loss_i
        return total / len(graphs)

    # -----------------------------------------------------------------------
    # Batch data helpers
    # -----------------------------------------------------------------------

    def _gather_epoch_data(self, ds, cache):
        (
            graphs,
            am1bcc_qs,
            water_params_l,
            n_lig_l,
            grid_shape_l,
            coords_As,
            box_As,
            coords_Bs,
            box_Bs,
            targets,
        ) = ([], [], [], [], [], [], [], [], [], [])
        for i in range(len(ds)):
            rec = ds[i]
            aq, water_params, n_lig, grid_shape, coords_A, box_A, coords_B, box_B, tgt = (
                cache[rec.smiles]
            )
            graphs.append(rec.graph)
            am1bcc_qs.append(aq)
            water_params_l.append(water_params)
            n_lig_l.append(n_lig)
            grid_shape_l.append(grid_shape)
            coords_As.append(coords_A)
            box_As.append(box_A)
            coords_Bs.append(coords_B)
            box_Bs.append(box_B)
            targets.append(tgt)
        return (
            graphs,
            am1bcc_qs,
            water_params_l,
            n_lig_l,
            grid_shape_l,
            coords_As,
            box_As,
            coords_Bs,
            box_Bs,
            targets,
        )

    # -----------------------------------------------------------------------
    # Debug diagnostics
    # -----------------------------------------------------------------------

    def _print_diagnostics(self, ds, cache):
        print("\n[DEBUG] --- Per-example ΔG diagnostics ---")
        T = self.cfg.temperature_K
        cutoff_nm = self.dataset.cutoff_nm
        ewald_tol = self.dataset.ewald_error_tolerance
        for i in range(len(ds)):
            rec = ds[i]
            aq, water_params, n_lig, grid_shape, coords_A, box_A, coords_B, box_B, tgt = (
                cache[rec.smiles]
            )
            out = self.model(rec.graph, mask=None)
            delta_q = jnp.ravel(out.nodes)
            _, ddG_wat, err = explicit_delta_loss_with_components(
                delta_q,
                aq,
                water_params,
                n_lig,
                grid_shape,
                coords_A,
                box_A,
                coords_B,
                box_B,
                tgt,
                cutoff_nm,
                ewald_tol,
                T,
                frame_batch_size=self.cfg.frame_batch_size,
            )
            print(
                f"[{i:03d}] δq‖∞={float(jnp.max(jnp.abs(delta_q))):.4f}e  "
                f"ΔΔG_wat={float(ddG_wat)*kj_to_kcal:.3f}  "
                f"err={float(err)*kj_to_kcal:.3f}  "
                f"target={float(tgt)*kj_to_kcal:.3f}  kcal/mol"
            )
        print("[DEBUG] --- End diagnostics ---\n")

    # -----------------------------------------------------------------------
    # Main training loop
    # -----------------------------------------------------------------------

    def fit(
        self,
        train_ds: ExplicitMolDataset,
        val_ds: Optional[ExplicitMolDataset] = None,
        start_epoch: int = 1,
    ) -> int:
        """
        Returns the last epoch actually completed (== cfg.num_epochs on a
        normal finish, < cfg.num_epochs if request_stop() cut the run short).
        """
        last_epoch = start_epoch - 1
        self._load_cache(train_ds, self.cache_train, self._train_idx)
        if val_ds is not None:
            self._load_cache(val_ds, self.cache_val, self._val_idx)

        if self.cfg.num_actors > 1 and self._pool_id is None:
            self.init_sampling_pool(train_ds, val_ds)

        if self.cfg.num_sir_actors > 0 and self._sir_pool_id is None:
            self.init_sir_pool(train_ds)

        T = self.cfg.temperature_K
        cutoff_nm = self.dataset.cutoff_nm
        ewald_tol = self.dataset.ewald_error_tolerance

        for epoch in range(start_epoch, self.cfg.num_epochs + 1):
            if self._stop_requested:
                print(
                    f"Epoch {epoch}: stop requested -- checkpointing and "
                    "returning early (job likely near its time limit)."
                )
                self.save_checkpoint(
                    f"{self.cfg.checkpoint_path}_epoch{epoch - 1}.eqx", epoch=epoch - 1
                )
                return last_epoch

            # Self-consistent water refresh
            if epoch > 1 and (epoch - 1) % self.cfg.refresh_interval == 0:
                if (
                    self.cfg.sir_switch_epoch is not None
                    and epoch >= self.cfg.sir_switch_epoch
                    and not self.cfg.disable_sir
                ):
                    print(
                        f"Epoch {epoch}: reached sir_switch_epoch="
                        f"{self.cfg.sir_switch_epoch} -- switching from SIR "
                        "reweighting to real-MD resample every round for "
                        "fine-tuning (config.py's sir_switch_epoch)."
                    )
                    self.cfg.disable_sir = True
                t0 = time.time()
                self._refresh_water_cache(
                    train_ds, self.cache_train, self._train_idx, label="train"
                )
                print(f"Epoch {epoch}: water cache refreshed in {time.time()-t0:.1f}s")

                # Same refresh for the held-out split (cfg.refresh_val). Without
                # this, validate()'s BAR estimate keeps scoring every val
                # molecule off state-A (AM1-BCC) frames alone, since
                # _load_cache seeds coords_B := coords_A and nothing ever
                # updated it -- see cfg.refresh_val for why that silently
                # biases val_loss as δq grows. Done here, inside the same
                # refresh_interval gate, so train and val ensembles always
                # correspond to the same model state; the actor pool already
                # covers val molecules (init_sampling_pool is called with
                # val_ds), so this needs no extra setup.
                if val_ds is not None and self.cfg.refresh_val:
                    t0 = time.time()
                    self._refresh_water_cache(
                        val_ds, self.cache_val, self._val_idx, label="val"
                    )
                    print(
                        f"Epoch {epoch}: val water cache refreshed in "
                        f"{time.time()-t0:.1f}s"
                    )

                # A refresh round can run for many hours -- far longer than
                # SLURM's time limit (see logs/explicit_train_test.2221016.out:
                # a single round took 161893.7s). _refresh_water_cache_pooled
                # can now return early on request_stop() instead of blocking
                # until every actor finishes, so re-check right away rather
                # than waiting until the top of the *next* iteration: if the
                # signal already landed, there's no time left for a full
                # epoch of training anyway before SLURM kills the job.
                if self._stop_requested:
                    print(
                        f"Epoch {epoch}: stop requested during water-cache "
                        "refresh -- checkpointing and returning early."
                    )
                    self.save_checkpoint(
                        f"{self.cfg.checkpoint_path}_epoch{epoch - 1}.eqx", epoch=epoch - 1
                    )
                    return last_epoch

            # Build epoch tensors
            (
                graphs,
                aq_list,
                water_params_list,
                n_lig_list,
                grid_shape_list,
                coordsA_list,
                boxA_list,
                coordsB_list,
                boxB_list,
                tgt_list,
            ) = self._gather_epoch_data(train_ds, self.cache_train)

            if self.debug:
                self._print_diagnostics(train_ds, self.cache_train)

            t0 = time.time()
            # One entry point for every K now that molecules are jitted
            # individually (see _loss_and_grad_one): the single-device case
            # is just K == 1 through the same loop, so there's no longer a
            # separate unsharded _epoch_loss_and_grad to branch to.
            mean_loss, mean_grads = self._epoch_loss_and_grad_sharded(
                self.model,
                tuple(graphs),
                tuple(aq_list),
                tuple(water_params_list),
                tuple(n_lig_list),
                tuple(grid_shape_list),
                tuple(coordsA_list),
                tuple(boxA_list),
                tuple(coordsB_list),
                tuple(boxB_list),
                tuple(tgt_list),
                cutoff_nm,
                ewald_tol,
                T,
                self.cfg.frame_batch_size,
            )
            self.model, self.opt_state = _update_model(
                self.model, mean_grads, self.optimizer, self.opt_state
            )
            print(
                f"Epoch {epoch:4d}  loss={float(mean_loss):.6f}  "
                f"({time.time()-t0:.2f}s)"
            )
            self._log_gpu_mem(f"after epoch {epoch} training")

            if val_ds is not None:
                val_loss = self.validate(val_ds)
                print(f"          val_loss={val_loss:.6f}")

            if epoch % self.cfg.checkpoint_interval == 0:
                self.save_checkpoint(f"{self.cfg.checkpoint_path}_epoch{epoch}.eqx", epoch=epoch)

            last_epoch = epoch
            gc.collect()
            self._log_gpu_mem(f"after epoch {epoch} end-of-loop gc")

        # Loop ran to completion (an early stop returns above instead of
        # reaching here) -- persist a final checkpoint tagged with the last
        # epoch so resume logic and find_latest_checkpoint() see training as
        # done, even if num_epochs isn't a multiple of checkpoint_interval.
        self.save_checkpoint(
            f"{self.cfg.checkpoint_path}_epoch{self.cfg.num_epochs}.eqx",
            epoch=self.cfg.num_epochs,
        )
        return last_epoch

    # -----------------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------------

    def validate(self, val_ds: ExplicitMolDataset) -> float:
        T = self.cfg.temperature_K
        cutoff_nm = self.dataset.cutoff_nm
        ewald_tol = self.dataset.ewald_error_tolerance
        (
            graphs,
            aq_list,
            water_params_list,
            n_lig_list,
            grid_shape_list,
            coordsA_list,
            boxA_list,
            coordsB_list,
            boxB_list,
            tgt_list,
        ) = self._gather_epoch_data(val_ds, self.cache_val)
        val_loss = self._epoch_loss_only(
            self.model,
            tuple(graphs),
            tuple(aq_list),
            tuple(water_params_list),
            tuple(n_lig_list),
            tuple(grid_shape_list),
            tuple(coordsA_list),
            tuple(boxA_list),
            tuple(coordsB_list),
            tuple(boxB_list),
            tuple(tgt_list),
            cutoff_nm,
            ewald_tol,
            T,
            self.cfg.frame_batch_size,
        )
        return float(val_loss)

    # -----------------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------------

    def save_checkpoint(self, path: str, epoch: Optional[int] = None) -> None:
        """
        Save model weights to `path`, plus a sibling `path.opt` (optimizer
        state, so momentum/Adam moments survive a resume) and `path.meta.json`
        (epoch number, so find_latest_checkpoint()/resume can pick up where
        training left off instead of restarting the LR schedule at epoch 1).
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        eqx.tree_serialise_leaves(path, self.model)
        eqx.tree_serialise_leaves(path + ".opt", self.opt_state)
        with open(path + ".meta.json", "w") as f:
            json.dump({"epoch": epoch}, f)
        print(f"Checkpoint saved → {path}")

    def load_checkpoint(self, path: str) -> int:
        """
        Load model weights (and optimizer state, if a sibling `path.opt`
        exists) from `path`. Returns the epoch recorded in `path.meta.json`
        (0 if absent, e.g. loading a checkpoint saved before this metadata
        existed) so callers can resume `fit(..., start_epoch=epoch + 1)`.
        """
        self.model = eqx.tree_deserialise_leaves(path, self.model)
        opt_path = path + ".opt"
        if os.path.exists(opt_path):
            self.opt_state = eqx.tree_deserialise_leaves(opt_path, self.opt_state)
        else:
            self.opt_state = self.optimizer.init(eqx.filter(self.model, eqx.is_array))
        epoch = 0
        meta_path = path + ".meta.json"
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                epoch = json.load(f).get("epoch") or 0
        print(f"Checkpoint loaded ← {path} (epoch {epoch})")
        return epoch


def find_latest_checkpoint(checkpoint_path: str) -> Tuple[Optional[str], int]:
    """
    Scan for files matching `{checkpoint_path}_epoch<N>.eqx` and return the
    path with the largest N (plus N itself), or (None, 0) if none exist.
    Used by driver scripts to resume training after a requeued/restarted
    SLURM job instead of starting over from a freshly-initialized model.
    """
    pattern = f"{checkpoint_path}_epoch*.eqx"
    best_path, best_epoch = None, 0
    for candidate in glob.glob(pattern):
        m = re.search(r"_epoch(\d+)\.eqx$", candidate)
        if m is None:
            continue
        epoch = int(m.group(1))
        if epoch > best_epoch:
            best_epoch, best_path = epoch, candidate
    return best_path, best_epoch
