# explicit_solvent/ray_sampler.py
# Pooled Ray sampling for explicit-solvent NPT MD, mirroring the pattern
# already used for implicit-solvent GBSA sampling (gbsa_edition/sampler.py:
# SamplerWorker/create_pool/refresh_pool/destroy_pool). Persistent actors
# each hold a batch of mm.ExplicitSolventSampler instances (built once from a
# System XML + PDB topology + starting positions); after that, each
# "refresh" round only ships (job_id, new_charges) — the expensive Context
# construction happens once at load time, not on every sampling call.
#
# Motivation: both ExplicitMolDataset's initial per-molecule NPT build and
# ExplicitDeltaTrainer's periodic water-cache refresh previously ran OpenMM
# MD one molecule at a time in a Python for-loop — for a training set of any
# real size, that dominates wall-clock. This lets N molecules' MD run
# concurrently across ray actors/cores (or nodes, via `address`).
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
    from explicit_solvent.mm import ExplicitSolventSampler
    from explicit_solvent.config import ExplicitSamplerConfig
except ImportError:
    from mm import ExplicitSolventSampler  # type: ignore
    from config import ExplicitSamplerConfig  # type: ignore

logger = logging.getLogger(__name__)

# System = (system_xml, pdb_text, init_positions_nm, n_ligand_atoms, sampler_kwargs, smi)
System = Tuple[str, str, np.ndarray, int, Dict[str, Any], str]
Result = Dict[str, Any]
Job = Tuple[int, np.ndarray]  # (job_id, new_charges)

_RAY_POOLS: Dict[str, Dict[str, Any]] = {}


def _ensure_ray(address: Optional[str]) -> None:
    if not ray.is_initialized():
        # Ray workers are separate Python processes that don't inherit this
        # driver's in-memory sys.path — without gbsa_edition/ on PYTHONPATH,
        # `import explicit_solvent...` inside the actor fails with
        # ModuleNotFoundError. Ray forwards the driver's env vars (including
        # PYTHONPATH) to local workers by default, so setting it here (before
        # ray.init) is enough — no runtime_env needed for the local case.
        pythonpath = os.environ.get("PYTHONPATH", "")
        parts = pythonpath.split(os.pathsep) if pythonpath else []
        if _gbsa not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([_gbsa] + parts) if parts else _gbsa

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


@ray.remote(num_cpus=1, num_gpus=0)
class ExplicitSamplerWorker:
    """Holds a batch of ExplicitSolventSampler instances persistently."""

    def __init__(
        self,
        sampler_kwargs: Dict[str, Any],
        env_threads: Optional[Dict[str, int]] = None,
    ):
        if env_threads is not None:
            for k, v in env_threads.items():
                os.environ[k] = str(v)
        self.base_kwargs = dict(sampler_kwargs)
        self.samplers: Dict[int, ExplicitSolventSampler] = {}
        self.smis: Dict[int, str] = {}

    @staticmethod
    def _resolve(x):
        return ray.get(x) if isinstance(x, ray.ObjectRef) else x

    @staticmethod
    def _gpu_mem_used_mb() -> Optional[float]:
        """
        Best-effort: total memory.used (MiB) across whatever GPU(s) this
        actor's own CUDA_VISIBLE_DEVICES restricts nvidia-smi to seeing (Ray
        sets that per-actor for num_gpus=1 actors) -- a diagnostic for
        whether reset_context() actually frees sampler-side GPU memory
        round to round, since only the training driver's own GPU memory was
        ever logged before (trainer.py's _log_gpu_mem), leaving the sampler
        actors' own memory growth (if any) invisible. None on any failure
        (e.g. a CPU-only actor with no GPU, or nvidia-smi unavailable) --
        this must never break sampling itself.
        """
        try:
            import subprocess
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                timeout=10,
            ).decode()
            return sum(float(x) for x in out.split())
        except Exception:
            return None

    def load_batch(
        self, specs: List[Tuple[int, Any, Any, Any, int, str]]
    ) -> None:
        """specs: [(local_idx, xml_like, pdb_like, init_like, n_lig, smi), ...]"""
        for local_idx, xml_like, pdb_like, init_like, n_lig, smi in specs:
            xml_text = self._resolve(xml_like)
            pdb_text = self._resolve(pdb_like)
            init_nm = self._resolve(init_like)
            # lazy_context: an actor owns hundreds of molecules when the pool is
            # small, and one resident CUDA context per molecule exhausts its GPU
            # (see ExplicitSamplerConfig.lazy_context). Only one is live at a time.
            cfg = ExplicitSamplerConfig(**{**self.base_kwargs, "lazy_context": True})
            sampler = ExplicitSolventSampler(
                xml_text,
                pdb_topology=pdb_text,
                init_positions_nm=_to_f32(init_nm),
                n_ligand_atoms=int(n_lig),
                config=cfg,
            )
            self.samplers[int(local_idx)] = sampler
            self.smis[int(local_idx)] = smi

    def run_idx_batch(
        self, tasks: List[Tuple[int, int, Any]]
    ) -> List[Tuple[int, Result]]:
        """
        tasks: [(job_id, local_idx, q_like), ...]
        returns: [(job_id, {"coords": (M,N,3) f32, "box_nm": (M,3) f32[, "error": ...]}), ...]
        """
        out: List[Tuple[int, Result]] = []
        for job_id, local_idx, q_like in tasks:
            sampler = self.samplers[int(local_idx)]
            q = _to_f32(self._resolve(q_like)).reshape(-1)

            coords = None
            box_nm = None
            try:
                try:
                    sampler.set_charges(q)
                    _lig_coords, coords, box_vectors = sampler.sample_pbc()
                    box_nm = np.diagonal(box_vectors, axis1=1, axis2=2).astype(np.float32)

                    res: Result = {
                        "coords": coords.astype("float32", copy=False),
                        "box_nm": box_nm.astype("float32", copy=False),
                    }
                    if (not np.isfinite(coords).all()) or (not np.isfinite(box_nm).all()):
                        res["error"] = "nan_detected"
                    out.append((int(job_id), res))
                except Exception as e:
                    # One molecule's OpenMM failure (e.g. a CUDA-platform
                    # updateParametersInContext size mismatch -- seen in
                    # practice on job 3380137) must not lose every *other*
                    # molecule sharing this actor: this used to be an
                    # unhandled exception that aborted run_idx_batch mid-loop,
                    # silently losing the whole remaining batch (dozens of
                    # otherwise-fine molecules) to one bad one. Isolate it to
                    # just this job_id instead, and try to recover the
                    # sampler's context so subsequent molecules on this actor
                    # (and this same one, next round) aren't left stuck on a
                    # possibly-corrupted Context.
                    logger.warning(
                        f"run_idx_batch: job_id={job_id} (local_idx={local_idx}, "
                        f"smi={self.smis.get(int(local_idx))!r}) failed: {e!r}"
                    )
                    try:
                        sampler.reset_context()
                    except Exception as reset_e:
                        logger.warning(
                            f"run_idx_batch: reset_context() after failure also "
                            f"failed for job_id={job_id}: {reset_e!r}"
                        )
                    out.append((int(job_id), {"error": "sample_failed"}))
            finally:
                del q
                if coords is not None:
                    del coords
                if box_nm is not None:
                    del box_nm
        return out

    def reset_context(self) -> Tuple[Optional[float], Optional[float]]:
        mem_before = self._gpu_mem_used_mb()
        for sampler in self.samplers.values():
            sampler.reset_context()
        mem_after = self._gpu_mem_used_mb()
        return mem_before, mem_after


def create_pool(
    systems: List[System],
    *,
    address: Optional[str] = None,
    num_actors: int = 1,
    actor_cpus: float = 1.0,
    actor_gpus: float = 0.0,
    env_threads: Optional[Dict[str, int]] = None,
) -> str:
    """Distribute all systems across persistent actors and build samplers once."""
    _ensure_ray(address)
    assert len(systems) > 0, "create_pool: systems must be non-empty"

    if env_threads is None:
        # OpenMM's CPU platform (mm.py's Simulation construction sets no
        # Threads property) defaults to spawning one internal thread per
        # *visible* logical core, not per Ray-allocated CPU -- with many
        # actors packed onto one node, that's severe oversubscription unless
        # capped here to match what Ray actually gave this actor.
        # OPENMM_CPU_THREADS is the env var OpenMM's CPU platform reads;
        # OMP/MKL_NUM_THREADS bound any BLAS calls the same way.
        n_threads = max(1, int(actor_cpus))
        env_threads = {
            "OMP_NUM_THREADS": n_threads,
            "MKL_NUM_THREADS": n_threads,
            "OPENMM_CPU_THREADS": n_threads,
        }

    base_kwargs = dict(systems[0][4])
    actors = [
        ExplicitSamplerWorker.options(
            num_cpus=actor_cpus,
            num_gpus=actor_gpus,
        ).remote(sampler_kwargs=base_kwargs, env_threads=env_threads)
        for _ in range(max(1, num_actors))
    ]

    N = len(systems)
    route: Dict[int, Tuple[int, int]] = {}

    # Assign systems to actors by greedy longest-processing-time-first
    # bin-packing on total atom count (init_positions_nm's length), rather
    # than contiguous index chunking. MD cost per molecule scales with total
    # system size (mostly solvent, since box size grows with the padded
    # solute) -- a few oversized molecules landing on the same actor made
    # that actor a straggler the rest of the pool sat idle waiting on.
    sizes = [len(np.asarray(s[2])) for s in systems]
    order = sorted(range(N), key=lambda i: sizes[i], reverse=True)
    actor_specs: List[List[Tuple[int, Any, Any, Any, int, str]]] = [[] for _ in actors]
    actor_loads = [0] * len(actors)
    for gidx in order:
        ai = min(range(len(actors)), key=lambda a: actor_loads[a])
        xml_text, pdb_text, init_nm, n_lig, _skw, smi = systems[gidx]
        xml_ref = ray.put(xml_text)
        pdb_ref = ray.put(pdb_text)
        init_ref = ray.put(init_nm)
        local_idx = len(actor_specs[ai])
        actor_specs[ai].append((local_idx, xml_ref, pdb_ref, init_ref, n_lig, smi))
        route[gidx] = (ai, local_idx)
        actor_loads[ai] += sizes[gidx]

    load_futs = []
    for ai, actor in enumerate(actors):
        specs = actor_specs[ai]
        if not specs:
            continue
        load_futs.append(actor.load_batch.remote(specs))

    ray.get(load_futs)

    pool_id = str(uuid.uuid4())
    _RAY_POOLS[pool_id] = {"actors": actors, "route": route, "n": N}
    return pool_id


def refresh_pool(
    pool_id: str,
    jobs: List[Job],
    should_stop: Optional[Any] = None,
    poll_timeout_s: float = 5.0,
) -> List[Tuple[int, Result]]:
    """
    jobs: [(job_id, new_charges), ...] — a subset or all of the pool's systems.
    Returns [(job_id, result), ...] aligned with the input order.

    should_stop: optional zero-arg callable polled every `poll_timeout_s`
    while waiting on actors. If it returns True, this returns immediately
    with whatever results have arrived so far -- the still-running actor
    tasks are abandoned (fire-and-forget; the actors are persistent and
    will simply be reused, or torn down, by the caller). This exists so a
    SIGUSR1 checkpoint request doesn't have to wait for an entire refresh
    round (which can run many hours longer than SLURM's time limit, see
    logs/explicit_train_test.2221016.out's "water cache refreshed in
    161893.7s") before the training loop gets a chance to save and exit.
    """
    pool = _RAY_POOLS.get(pool_id)
    assert pool is not None, f"Unknown pool_id: {pool_id}"

    actors = pool["actors"]
    route = pool["route"]

    tasks_by_actor: Dict[int, List[Tuple[int, int, Any]]] = {
        i: [] for i in range(len(actors))
    }
    order: List[int] = []

    for job_id, new_q in jobs:
        ai, lidx = route[job_id]
        q_ref = ray.put(_to_f32(new_q))
        tasks_by_actor[ai].append((job_id, lidx, q_ref))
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

    # Isolate each actor's future instead of one bulk ray.get(futs): if a
    # single actor's node dies mid-round, only that actor's assigned jobs are
    # lost -- the other actors' already-completed results still come back.
    # (Callers of refresh_pool already treat a missing job_id as a
    # recoverable skip -- dataset.py logs+drops the molecule, trainer.py
    # keeps the molecule's prior/stale cache entry -- so silently omitting
    # lost jobs here is safe.)
    results_indexed: List[Tuple[int, Result]] = []
    lost_job_ids: List[int] = []
    pending_futs = list(futs)
    while pending_futs:
        if should_stop is not None and should_stop():
            abandoned = sum(
                len(tasks_by_actor[fut_to_actor[f]]) for f in pending_futs
            )
            logger.warning(
                f"refresh_pool: stop requested -- abandoning {len(pending_futs)} "
                f"in-flight actor task(s) covering {abandoned} job(s); their "
                "molecules keep their prior/stale cache entry this round"
            )
            break
        done, pending_futs = ray.wait(
            pending_futs, num_returns=1, timeout=poll_timeout_s
        )
        if not done:
            continue  # timed out with nothing ready -- loop back to should_stop()
        fut = done[0]
        ai = fut_to_actor[fut]
        try:
            results_indexed.extend(ray.get(fut))
        except Exception as e:
            actor_job_ids = [jid for jid, _lidx, _q in tasks_by_actor[ai]]
            lost_job_ids.extend(actor_job_ids)
            logger.warning(
                f"refresh_pool: actor {ai} failed ({e}); losing "
                f"{len(actor_job_ids)} job(s) this round: {actor_job_ids}"
            )

    by_id: Dict[int, Result] = {}
    nan_count = 0
    for jid, res in results_indexed:
        by_id[jid] = res
        if res.get("error") == "nan_detected":
            nan_count += 1
    if nan_count > 0:
        logger.warning(f"refresh_pool: {nan_count}/{len(jobs)} jobs contained NaN values")
    if lost_job_ids:
        logger.warning(
            f"refresh_pool: {len(lost_job_ids)}/{len(jobs)} job(s) lost to actor "
            f"failures this round"
        )

    results = [(jid, by_id[jid]) for jid in order if jid in by_id]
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
    results = ray.get(futs)
    # Direct evidence of whether reset_context() actually frees sampler-side
    # GPU memory (see ExplicitSamplerWorker._gpu_mem_used_mb) -- the
    # training driver's own _log_gpu_mem never sees this, since these
    # actors run as separate processes on separate (worker) nodes/GPUs.
    before = [b for b, _a in results if b is not None]
    after = [a for _b, a in results if a is not None]
    if before and after:
        # print(), not logger.info(): this module's logger has no configured
        # handler in the training driver process, so info-level messages
        # are silently dropped by Python's WARNING-level lastResort handler
        # -- print() guarantees this actually lands in the job's .out log.
        print(
            f"clear_context_in_pool: sampler GPU memory.used before reset "
            f"(summed across {len(before)} actor(s)' visible GPUs)="
            f"{sum(before):.0f}MiB, after={sum(after):.0f}MiB"
        )


def run_all_once(
    systems: List[System],
    initial_charges: List[np.ndarray],
    *,
    address: Optional[str] = None,
    num_actors: int = 1,
    actor_cpus: float = 1.0,
    actor_gpus: float = 0.0,
    env_threads: Optional[Dict[str, int]] = None,
) -> List[Tuple[int, Result]]:
    """
    Create a pool, sample each system once with initial_charges[i] (aligned
    with systems), then destroy the pool. Convenience for one-shot parallel
    dataset builds.
    """
    assert len(initial_charges) == len(systems)
    pool_id = create_pool(
        systems,
        address=address,
        num_actors=num_actors,
        actor_cpus=actor_cpus,
        actor_gpus=actor_gpus,
        env_threads=env_threads,
    )
    try:
        jobs: List[Job] = [(i, initial_charges[i]) for i in range(len(systems))]
        return refresh_pool(pool_id, jobs)
    finally:
        destroy_pool(pool_id)
