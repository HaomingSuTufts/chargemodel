# explicit_solvent/sir_pool.py
# Pooled, GPU-backed Ray actors for sampling-importance-resampling (SIR)
# water-cache reweighting, mirroring ray_sampler.py's
# ExplicitSamplerWorker/create_pool/refresh_pool pattern but for JAX PME
# energy evaluation instead of OpenMM MD.
#
# Motivation: trainer.py's _sir_reweight_water_cache calls
# pme_energy.build_batched_pme_energy_fn eagerly, standalone, once per
# molecule per refresh round -- outside the one big fused JAX program that
# the training loss uses. Doing that for all ~377 molecules on the SAME
# GPU that also hosts the training program means both compete for one
# capped, fragmenting BFC memory pool, which crashed with OOM in practice
# (see logs/explicit_train_test.2594163.out and .err). This module instead
# spreads the ~377 molecules' SIR reweighting across a pool of Ray actors,
# each pinned to its own GPU (num_gpus=1) on the same node the trainer's
# GPU 0 is used for training -- physically separate memory pools, so
# training's allocator state can never starve/fragment SIR's, and vice
# versa. As a side effect this also parallelizes the refresh round itself
# (previously a strictly sequential Python for-loop) across however many
# GPUs are dedicated to the pool.
from __future__ import annotations
import os
import gc
import uuid
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ray

import sys as _sys
import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))          # …/explicit_solvent
_gbsa = _os.path.dirname(_here)                               # …/gbsa_edition
if _gbsa not in _sys.path:
    _sys.path.insert(0, _gbsa)

try:
    from explicit_solvent.pme_energy import build_batched_pme_energy_fn
except ImportError:
    from pme_energy import build_batched_pme_energy_fn  # type: ignore

logger = logging.getLogger(__name__)

# Per-molecule static context: (water_params, n_lig, cutoff_nm, grid_shape,
# ewald_error_tol, frame_batch_size)
MolContext = Tuple[Any, int, float, Tuple[int, int, int], float, Optional[int]]
# Job: (job_id, q_old, q_new, coords_B, box_B, seed)
Job = Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]
Result = Dict[str, Any]

_kB_kJmolK = 8.314462618e-3

_SIR_POOLS: Dict[str, Dict[str, Any]] = {}


def _ensure_ray(address: Optional[str]) -> None:
    if not ray.is_initialized():
        pythonpath = os.environ.get("PYTHONPATH", "")
        parts = pythonpath.split(os.pathsep) if pythonpath else []
        if _gbsa not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([_gbsa] + parts) if parts else _gbsa
        os.environ.setdefault("RAY_DISABLE_DASHBOARD", "1")
        ray.init(
            address=address,
            ignore_reinit_error=True,
            logging_level="ERROR",
            include_dashboard=False,
        )


def _to_f32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.float32)


@ray.remote(num_cpus=1, num_gpus=1)
class SIRReweightWorker:
    """
    Holds a batch of molecules' static PME contexts persistently, building
    each one's energy-evaluation closure lazily on first use and reusing it
    for every subsequent refresh round (same caching rationale as
    trainer.py's now-removed per-driver _ess_energy_fns cache) -- but here
    scoped to this actor's own dedicated GPU, so it never competes with the
    training process's GPU for memory.
    """

    def __init__(self, temperature_K: float):
        self.beta = 1.0 / (_kB_kJmolK * temperature_K)
        self.contexts: Dict[int, MolContext] = {}
        self.energy_fns: Dict[int, Any] = {}

    def load_batch(self, specs: List[Tuple[int, MolContext]]) -> None:
        for local_idx, ctx in specs:
            self.contexts[int(local_idx)] = ctx

    def run_idx_batch(
        self, tasks: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]
    ) -> List[Tuple[int, Result]]:
        """
        tasks: [(job_id, local_idx, q_old, q_new, coords_B, box_B, seed), ...]
        returns: [(job_id, {"coords": (M,N,3) f32, "box_nm": (M,3) f32,
                             "ess_frac": float}), ...]
        """
        import jax.numpy as jnp  # imported inside the actor process

        out: List[Tuple[int, Result]] = []
        for job_id, local_idx, q_old, q_new, coords_B, box_B, seed in tasks:
            water_params, n_lig, cutoff_nm, grid_shape, ewald_tol, frame_batch_size = (
                self.contexts[int(local_idx)]
            )
            U_batch = self.energy_fns.get(int(local_idx))
            if U_batch is None:
                U_batch = build_batched_pme_energy_fn(
                    water_params, n_lig, cutoff_nm, grid_shape, ewald_tol,
                    frame_batch_size=frame_batch_size,
                )
                self.energy_fns[int(local_idx)] = U_batch

            U_old = U_batch(coords_B, box_B, jnp.asarray(_to_f32(q_old)))
            U_new = U_batch(coords_B, box_B, jnp.asarray(_to_f32(q_new)))
            z = self.beta * (U_new - U_old)
            log_w = -z
            log_w = log_w - jnp.max(log_w)
            w = jnp.exp(log_w)
            w_np = np.asarray(w / jnp.sum(w))
            ess_frac = float(1.0 / np.sum(w_np**2)) / w_np.shape[0]

            M = w_np.shape[0]
            rng = np.random.default_rng(int(seed))
            idx = rng.choice(M, size=M, replace=True, p=w_np)
            out.append((
                int(job_id),
                {
                    "coords": np.asarray(coords_B)[idx],
                    "box_nm": np.asarray(box_B)[idx],
                    "ess_frac": ess_frac,
                },
            ))
        return out


def create_sir_pool(
    specs: List[Tuple[MolContext, str]],
    *,
    address: Optional[str] = None,
    num_actors: int = 1,
    temperature_K: float = 298.15,
) -> str:
    """
    specs: [(mol_context, smi), ...], one per molecule that may need SIR
    reweighting (i.e. cache_train's molecules).
    """
    _ensure_ray(address)
    assert len(specs) > 0, "create_sir_pool: specs must be non-empty"

    actors = [
        SIRReweightWorker.options(num_cpus=1, num_gpus=1).remote(temperature_K=temperature_K)
        for _ in range(max(1, num_actors))
    ]

    N = len(specs)
    route: Dict[int, Tuple[int, int]] = {}
    # Round-robin is enough here (unlike ray_sampler.create_pool's bin-
    # packing by atom count for long-running MD): a SIR energy eval is two
    # cheap forward PME passes, not a multi-minute MD trajectory, so
    # straggler skew across actors matters far less than balancing raw
    # actor count did for MD.
    actor_specs: List[List[Tuple[int, MolContext]]] = [[] for _ in actors]
    for gidx, (ctx, _smi) in enumerate(specs):
        ai = gidx % len(actors)
        local_idx = len(actor_specs[ai])
        actor_specs[ai].append((local_idx, ctx))
        route[gidx] = (ai, local_idx)

    load_futs = [
        actor.load_batch.remote(actor_specs[ai])
        for ai, actor in enumerate(actors)
        if actor_specs[ai]
    ]
    ray.get(load_futs)

    pool_id = str(uuid.uuid4())
    _SIR_POOLS[pool_id] = {"actors": actors, "route": route, "n": N}
    return pool_id


def sir_reweight_pool(
    pool_id: str,
    jobs: List[Job],
    should_stop: Optional[Any] = None,
    poll_timeout_s: float = 5.0,
) -> List[Tuple[int, Result]]:
    """
    jobs: [(job_id, q_old, q_new, coords_B, box_B, seed), ...].
    Returns [(job_id, result), ...] for whatever completed -- same
    should_stop/streaming-collection contract as ray_sampler.refresh_pool,
    so a SIGUSR1 checkpoint request doesn't have to wait for the whole
    round.
    """
    pool = _SIR_POOLS.get(pool_id)
    assert pool is not None, f"Unknown pool_id: {pool_id}"
    actors = pool["actors"]
    route = pool["route"]

    tasks_by_actor: Dict[int, List[Tuple[int, int, Any, Any, Any, Any, int]]] = {
        i: [] for i in range(len(actors))
    }
    order: List[int] = []
    for job_id, q_old, q_new, coords_B, box_B, seed in jobs:
        ai, lidx = route[job_id]
        tasks_by_actor[ai].append((job_id, lidx, _to_f32(q_old), _to_f32(q_new), _to_f32(coords_B), _to_f32(box_B), seed))
        order.append(job_id)

    fut_to_actor: Dict[Any, int] = {}
    futs = []
    for ai, actor in enumerate(actors):
        actor_tasks = tasks_by_actor[ai]
        if not actor_tasks:
            continue
        fut = actor.run_idx_batch.remote(actor_tasks)
        fut_to_actor[fut] = ai
        futs.append(fut)

    results_indexed: List[Tuple[int, Result]] = []
    pending_futs = list(futs)
    while pending_futs:
        if should_stop is not None and should_stop():
            abandoned = sum(len(tasks_by_actor[fut_to_actor[f]]) for f in pending_futs)
            logger.warning(
                f"sir_reweight_pool: stop requested -- abandoning {len(pending_futs)} "
                f"in-flight actor task(s) covering {abandoned} job(s)"
            )
            break
        done, pending_futs = ray.wait(pending_futs, num_returns=1, timeout=poll_timeout_s)
        if not done:
            continue
        fut = done[0]
        ai = fut_to_actor[fut]
        try:
            results_indexed.extend(ray.get(fut))
        except Exception as e:
            actor_job_ids = [jid for jid, *_ in tasks_by_actor[ai]]
            logger.warning(
                f"sir_reweight_pool: actor {ai} failed ({e}); losing "
                f"{len(actor_job_ids)} job(s) this round"
            )

    by_id: Dict[int, Result] = {jid: res for jid, res in results_indexed}
    results = [(jid, by_id[jid]) for jid in order if jid in by_id]
    gc.collect()
    return results


def destroy_sir_pool(pool_id: str) -> None:
    pool = _SIR_POOLS.pop(pool_id, None)
    if not pool:
        return
    for a in pool["actors"]:
        try:
            ray.kill(a, no_restart=True)
        except Exception:
            pass
