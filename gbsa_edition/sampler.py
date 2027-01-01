# sampler_new.py — CPU-only, pooled ray sampling
from __future__ import annotations
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["JAX_NO_INITIALIZE_CUDA_PLUGINS"] = "1"
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir="
from typing import Any, Dict, List, Tuple, Optional
import uuid
import numpy as np
import ray
from jaxmd_backend.sampler import GBSANVTSampler as GBSASampler
from config import SamplerConfig
import gc
import logging

logger = logging.getLogger(__name__)
# ---------------------------------------
# Types
# ---------------------------------------
# System = (params, init_positions_nm, q, sampler_kwargs, smi)
System = Tuple[dict, Any, Any, Dict[str, Any], str]
Result = Dict[str, Any]
Job = Tuple[int, Any]

# global registry of pools: pool_id -> {actors, route}
_RAY_POOLS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------
# Env helpers
# ---------------------------------------


def _ensure_ray(address: Optional[str]) -> None:
    if not ray.is_initialized():
        # Ray's dashboard agent probes for a GPU via `subprocess.check_output
        # (["nvidia-smi"])` unconditionally on startup; in sandboxes where
        # that binary exists but isn't executable (PermissionError, not
        # "not found"), the agent crashes and the raylet fate-shares with it
        # — killing the whole local cluster before any actor ever runs.
        # include_dashboard=False alone doesn't stop this (the agent process
        # still starts); RAY_DISABLE_DASHBOARD does.
        os.environ.setdefault("RAY_DISABLE_DASHBOARD", "1")
        ray.init(
            address=address,
            ignore_reinit_error=True,
            logging_level="ERROR",
            include_dashboard=False,
        )


def _to_f32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.float32)


# ---------------------------------------
# Pooled worker
# ---------------------------------------
@ray.remote(num_cpus=1, num_gpus=0)
class SamplerWorker:
    """
    Holds a minibatch of systems persistently.
    After load, each step only sends (job_id/local_idx, new_charges).
    """

    def __init__(
        self,
        sampler_kwargs: Dict[str, Any],
        env_threads: Optional[Dict[str, int]] = None,
    ):
        # clamp env vars for JAX, ONLY CPU
        if env_threads is not None:
            for k, v in env_threads.items():
                os.environ[k] = str(v)
        os.environ["JAX_PLATFORMS"] = "cpu"
        self.base_kwargs = dict(sampler_kwargs)
        # Per-actor state
        self.samplers: Dict[int, Any] = {}  # local_idx -> GBSASampler
        self.smis: Dict[int, str] = {}  # local_idx -> SMILES

    @staticmethod
    def _resolve(x):
        if isinstance(x, ray.ObjectRef):
            return ray.get(x)
        else:
            return x

    def run_one(self, gidx: int, lidx: int, q_like) -> Tuple[int, Result]:
        sampler = self.samplers[int(lidx)]
        q0 = _to_f32(self._resolve(q_like)).reshape(-1)
        coords = None

        try:
            set_nb = bool(self.base_kwargs.get("set_nb_charges", True))
            sampler.set_charges(q0, also_nonbonded=set_nb)
            coords, UA_on_B = sampler.sample_with_vacuum_energies()
            return int(gidx), {
                "coords": coords.astype("float32", copy=False),
                "UA_on_B": UA_on_B.astype("float32", copy=False),
            }
        finally:
            del q0
            if coords is not None:
                del coords
            if UA_on_B is not None:
                del UA_on_B

    def load_batch(self, specs: List[Tuple[int, Any, Any, str]]) -> None:
        """
        specs: [(local_idx, params_like, init_like, smi), ...]
        """
        for item in specs:
            local_idx, params_like, init_like, smi = item
            params = self._resolve(params_like)
            init_nm = self._resolve(init_like)

            config = SamplerConfig(**self.base_kwargs)
            sampler = GBSASampler(
                params=params,
                init_positions_nm=_to_f32(init_nm),
                cfg=config,
            )
            self.samplers[int(local_idx)] = sampler
            self.smis[int(local_idx)] = smi

    def run_idx_batch(
        self, tasks: List[Tuple[int, int, Any]]
    ) -> List[Tuple[int, Result]]:
        """
        Batch version of run_one.

        tasks: [(job_id (global_idx), local_idx, q_like), ...]
        returns: [(job_id, result_dict), ...] where result_dict contains:
            - "coords": (n_samples, N, 3) float32
            - "UA_on_B": (n_samples,) float32
            - optionally "error": "nan_detected" if NaNs are present
        """
        out: List[Tuple[int, Result]] = []

        for gidx, lidx, q_like in tasks:
            sampler = self.samplers[int(lidx)]
            q0 = _to_f32(self._resolve(q_like)).reshape(-1)

            coords = None
            UA_on_B = None
            try:
                set_nb = bool(self.base_kwargs.get("set_nb_charges", True))
                sampler.set_charges(q0, also_nonbonded=set_nb)

                # Same as run_one: sample coords + vacuum energies
                coords, UA_on_B = sampler.sample_with_vacuum_energies()

                res: Result = {
                    "coords": coords.astype("float32", copy=False),
                    "UA_on_B": UA_on_B.astype("float32", copy=False),
                }

                # Mark jobs with NaNs for logging on the driver
                if (not np.isfinite(coords).all()) or (not np.isfinite(UA_on_B).all()):
                    res["error"] = "nan_detected"

                out.append((int(gidx), res))
            finally:
                # Clean up
                del q0
                if coords is not None:
                    del coords
                if UA_on_B is not None:
                    del UA_on_B

        return out

    def reset_context(self) -> None:
        # GBSANVTSampler is pure JAX with no persistent OpenMM Context to
        # reinitialize (unlike ExplicitSolventSampler), so there's nothing to
        # reset — this only exists so clear_context_in_pool() doesn't crash
        # with a missing-actor-method error if it's ever called.
        pass


# ---------------------------------------
# Pool lifecycle
# ---------------------------------------
def create_pool(
    systems: List[System],
    *,
    address: Optional[str] = None,
    num_actors: int = 1,
    actor_cpus: float = 1.0,
    actor_gpus: float = 0.0,
    env_threads: Optional[Dict[str, int]] = {
        "OMP_NUM_THREADS": 2,
        "MKL_NUM_THREADS": 2,
    },
) -> str:
    """
    Distribute all systems to persistent actors and build samplers once.
    Returns a pool_id.
    """
    _ensure_ray(address)

    assert len(systems) > 0, "create_pool: systems must be non-empty"
    base_kwargs = dict(systems[0][3])
    # Create actors
    actors = [
        SamplerWorker.options(
            num_cpus=actor_cpus,
            num_gpus=actor_gpus,
            resources={"sampler": max(0.01, float(actor_cpus))},
        ).remote(sampler_kwargs=base_kwargs, env_threads=env_threads)
        for _ in range(max(1, num_actors))
    ]

    """
    actors = [
        SamplerWorker.options(
            num_cpus=actor_cpus, 
            num_gpus=actor_gpus,
        ).remote(
            sampler_kwargs=base_kwargs,
            env_threads=env_threads
        )
        for _ in range(max(1, num_actors))
    ]    
    """
    N = len(systems)
    chunk = (N + len(actors) - 1) // len(actors)
    route: Dict[int, Tuple[int, int]] = {}

    # Stage and send batches to each actor
    load_futs = []
    for ai, actor in enumerate(actors):
        start = ai * chunk
        end = min(N, (ai + 1) * chunk)
        if start >= end:
            break

        specs: List[Tuple[int, Any, Any, str]] = []
        local_idx = 0
        for gidx in range(start, end):
            params, init_nm, _q0, _skw, smi = systems[gidx]
            # Stage big blobs once into the object store
            params_ref = ray.put(params)
            init_ref = ray.put(init_nm)
            specs.append((local_idx, params_ref, init_ref, smi))
            route[gidx] = (ai, local_idx)
            local_idx += 1

        load_futs.append(actor.load_batch.remote(specs))

    # Ensure actors are ready
    ray.get(load_futs)

    pool_id = str(uuid.uuid4())
    _RAY_POOLS[pool_id] = {"actors": actors, "route": route, "n": N}
    return pool_id


def refresh_pool(pool_id: str, jobs: List[Job]) -> List[Tuple[int, Result]]:
    """
    Steady-state refresh: send only (job_id, new_charges) for any subset of systems.
    Uses run_one method to process one job at a time per actor.
    Returns list of (job_id, result) aligned with the input order.
    Logs and marks jobs with NaN values.
    """
    pool = _RAY_POOLS.get(pool_id)
    assert pool is not None, f"Unknown pool_id: {pool_id}"

    actors = pool["actors"]
    route = pool["route"]

    # Group tasks per actor to reduce Ray call overhead
    tasks_by_actor: Dict[int, List[Tuple[int, int, Any]]] = {
        i: [] for i in range(len(actors))
    }
    order: List[int] = []  # preserve input ordering

    for job_id, new_q in jobs:
        ai, lidx = route[job_id]  # (actor_index, local_index)
        q_ref = ray.put(_to_f32(new_q))
        # run_idx_batch expects (job_id, local_idx, q_like)
        tasks_by_actor[ai].append((job_id, lidx, q_ref))
        order.append(job_id)

    # Submit one batched call per actor that has work
    futs = []
    for ai, actor in enumerate(actors):
        actor_tasks = tasks_by_actor[ai]
        if not actor_tasks:
            continue
        futs.append(actor.run_idx_batch.remote(actor_tasks))

    # Gather and flatten results from all actors
    results_indexed_lists: List[List[Tuple[int, Result]]] = ray.get(futs)
    results_indexed: List[Tuple[int, Result]] = [
        item for sublist in results_indexed_lists for item in sublist
    ]

    # Sort by original input order and log NaN occurrences
    by_id: Dict[int, Result] = {}
    nan_count = 0
    for jid, res in results_indexed:
        by_id[jid] = res
        if res.get("error") == "nan_detected":
            nan_count += 1

    if nan_count > 0:
        logger.warning(
            f"refresh_pool: {nan_count}/{len(jobs)} jobs contained NaN values"
        )

    results = [(jid, by_id[jid]) for jid in order]
    gc.collect()
    return results


def destroy_pool(pool_id: str) -> None:
    pool = _RAY_POOLS.pop(pool_id, None)
    if not pool:
        return
    for a in pool["actors"]:
        try:
            ray.kill(a, no_restart=True)
        except Exception:
            pass


def clear_context_in_pool(pool_id: str) -> None:
    pool = _RAY_POOLS.get(pool_id)
    assert pool is not None, f"Unknown pool_id: {pool_id}"
    futs = [actor.reset_context.remote() for actor in pool["actors"]]
    gc.collect()
    ray.get(futs)


# ---------------------------------------
# Convenience: one-shot run for all systems (uses initial q0)
# ---------------------------------------
def run_all_once(
    systems: List[System],
    *,
    address: Optional[str] = None,
    num_actors: int = 1,
    actor_cpus: float = 1.0,
    actor_gpus: float = 0.0,
    env_threads: Optional[Dict[str, int]] = None,
) -> List[Tuple[int, Result]]:
    """
    Create a pool, run one refresh using each system's initial q0, then destroy the pool.
    Returns list of (job_id, result) for all systems.
    """
    pool_id = create_pool(
        systems,
        address=address,
        num_actors=num_actors,
        actor_cpus=actor_cpus,
        actor_gpus=actor_gpus,
        env_threads=env_threads,
    )
    try:
        jobs: List[Job] = [(i, systems[i][3]) for i in range(len(systems))]
        return refresh_pool(pool_id, jobs)
    finally:
        destroy_pool(pool_id)
