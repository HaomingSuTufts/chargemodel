# explicit_solvent/config.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


def _detect_openmm_platform() -> str:
    """
    Return 'CUDA' if OpenMM can successfully initialize a CUDA context on
    this machine, 'CPU' otherwise.  Called once at module import time so
    the probe cost is paid only on first import.
    """
    try:
        import openmm as mm
        system = mm.System()
        system.addParticle(1.0)
        integrator = mm.VerletIntegrator(0.001)
        platform = mm.Platform.getPlatformByName("CUDA")
        ctx = mm.Context(system, integrator, platform)
        del ctx, integrator, system
        return "CUDA"
    except Exception:
        return "CPU"


_DEFAULT_PLATFORM: str = _detect_openmm_platform()


@dataclass
class ExplicitFactoryConfig:
    gaff_version: str = "gaff-2.11"
    water_model: str = "tip3p"             # passed to Modeller.addSolvent
    water_ff_xml: str = "amber/tip3p_standard.xml"
    padding_nm: float = 1.2                # solvation box padding in nm
    ionic_strength_M: float = 0.0          # NaCl ionic strength (mol/L)
    nonbonded_method: str = "PME"
    nonbonded_cutoff_nm: float = 1.0
    ewald_error_tolerance: float = 5e-4    # OpenMM NonbondedForce default; set explicitly so
                                            # jax PME builders can be given the same value
    constraints: Optional[str] = "HBonds"  # None | "HBonds" | "AllBonds"
    hmr_mass: Optional[float] = None       # hydrogen mass repartitioning (amu)
    minimize: bool = True
    minimize_platform: str = _DEFAULT_PLATFORM


@dataclass
class ExplicitTrainerConfig:
    num_epochs: int = 300
    lr: float = 5e-4
    weight_decay: float = 0.0
    refresh_interval: int = 10       # check (cheap) whether water needs updating every N epochs
    # Refresh the VALIDATION split's state-B ensemble on the same cadence as
    # training's, rather than leaving it frozen at the state-A (AM1-BCC)
    # ensemble it was loaded with.
    #
    # Leaving it frozen -- which is what this code did unconditionally before
    # this flag existed -- makes val_loss quietly wrong in a way that gets
    # worse as training proceeds: explicit_delta_loss's BAR estimate needs
    # frames from *both* end states, and with coords_B still equal to
    # coords_A every val molecule's ΔΔG is estimated entirely from frames
    # sampled at AM1-BCC charges. That is fine at epoch 1, when δq ≈ 0 and
    # the two ensembles genuinely coincide, and increasingly biased after
    # that. It also makes val_loss non-comparable to the training loss, which
    # IS scored against a freshly re-sampled state B -- the reason train loss
    # sat *above* val loss for the whole of job 3772257 (e.g. epoch 87:
    # train=25.07 vs val=23.76) despite val being the held-out split.
    #
    # Costs a real MD re-sample of the val molecules every refresh round
    # (~1/3 more sampler work for a 377/126 train/val split). Set False to go
    # back to the old frozen-val behaviour if that cost ever matters more
    # than a trustworthy val_loss.
    refresh_val: bool = True
    # Instead of unconditionally re-running OpenMM MD for every molecule
    # every refresh_interval epochs, state B is updated via sampling-
    # importance-resampling (SIR, see trainer.py's
    # _sir_reweight_water_cache): each existing cached frame's probability of
    # representing q_pred's Boltzmann distribution becomes its resampling
    # weight, so likely configurations are kept/duplicated and unlikely ones
    # are dropped -- purely from cached frames and cheap forward JAX energy
    # evals, no new MD. A real MD re-sample is only dispatched when SIR
    # itself is too depleted (post-resampling effective-sample-size fraction
    # below this threshold -- weights have collapsed onto too few distinct
    # frames for resampling to carry new information). Lower = fewer MD
    # re-samples tolerated for longer before falling back; higher = falls
    # back to real MD more readily.
    ess_md_fallback_threshold: float = 0.1
    # Seed for the SIR resampling draw (np.random.default_rng) -- not the MD
    # sampler's own seed (see ExplicitSamplerConfig.seed).
    resample_seed: int = 0
    checkpoint_path: str = "gbsa_edition/checkpoints/explicit_checkpoint"
    checkpoint_interval: int = 10
    temperature_K: float = 298.15
    # ray / actors — parallel water-cache refresh across molecules (see
    # explicit_solvent/ray_sampler.py). num_actors <= 1 keeps the old
    # sequential (one-molecule-at-a-time) refresh path.
    ray_address: Optional[str] = None
    num_actors: int = 1
    actor_cpus: float = 1.0
    actor_gpus: float = 0.0
    # GPU-backed actor pool for SIR reweighting (see explicit_solvent/
    # sir_pool.py) -- spreads _refresh_water_cache_pooled's per-molecule SIR
    # energy evaluations across `num_sir_actors` actors, each pinned to its
    # own GPU (num_gpus=1), physically separate from the training process's
    # own GPU. <= 0 keeps the old in-driver sequential path
    # (_sir_reweight_water_cache, one GPU shared with training) -- fine for
    # small datasets, but that shared-GPU path OOM'd on the full (377-
    # molecule) training set once training's own memory footprint was also
    # resident (see logs/explicit_train_test.2594163.out/.err).
    num_sir_actors: int = 0
    # Experiment hook: skip SIR reweighting entirely and always dispatch a
    # real OpenMM MD re-sample every refresh round (see trainer.py's
    # _sir_pass_disabled) -- to isolate whether GPU-accelerated MD alone
    # (ExplicitSamplerConfig.platform="CUDA" + ray_sampler's actor_gpus) is
    # fast enough without SIR reweighting's added complexity.
    disable_sir: bool = False
    # Staged sampling schedule: run cheap SIR reweighting (disable_sir=False)
    # through most of training -- fine while charges are still moving a lot
    # and gradients mostly need direction, not a high-precision ddG estimate
    # -- then, once training reaches this epoch, flip disable_sir to True so
    # every remaining refresh round does a real OpenMM MD re-sample for every
    # molecule ("solid resample" fine-tuning), trading SIR's cheapness for
    # unbiased frames right when small, precise moves near the optimum need
    # a trustworthy loss estimate. None (default) never auto-switches --
    # disable_sir stays whatever it was set to at startup. The switch is
    # checked (and applied at most once) at the top of every refresh round in
    # fit(), so it also fires correctly on a resume that starts already past
    # this epoch.
    sir_switch_epoch: Optional[int] = None
    # Only meaningful once disable_sir is True (directly, or via
    # sir_switch_epoch above): recreate every sampler actor's OpenMM Context
    # (ray_sampler.clear_context_in_pool) before each round's real-MD
    # dispatch. Every molecule already runs a fresh MD in this mode, so the
    # extra warmup_steps this costs is a small fraction of the round's total
    # simulation steps -- worth paying to bound whatever was accumulating in
    # a long-lived Context and correlated with refresh rounds getting
    # progressively slower under repeated real-MD resampling (8066.5s ->
    # 20784.4s -> 25734.9s across 3 consecutive rounds on job 3569177, same
    # 377 molecules and same actor pool each round). Not applied when only a
    # handful of molecules fall back to MD under SIR's own ess_md_fallback_
    # threshold, since an actor hosts several molecules and resetting would
    # also discard the other, non-fallback molecules' equilibrated state on
    # that same actor for no reason.
    reset_context_every_refresh: bool = True
    # Bounds peak GPU memory in the PME frame-energy evaluations (see
    # pme_energy.build_batched_pme_energy_fn) by chunking the M water frames
    # instead of evaluating all of them in one fused vmap. None reproduces
    # the old unchunked behavior; set to e.g. 100 when num_water_samples is
    # large enough to OOM.
    frame_batch_size: Optional[int] = None
    # Data-parallel training across multiple GPUs: the ~377-molecule batch
    # (each molecule a distinct atom-count/grid-shape program, all normally
    # fused into ONE jit on ONE device -- see _epoch_loss_and_grad) is split
    # into num_train_devices round-robin shards, each shard's loss+grad
    # computed on its own device, then gradients are combined (molecule-
    # count-weighted average) before a single optimizer update. Reduces
    # peak per-device memory roughly by num_train_devices -- addresses the
    # same OOM class as job 3393700's GPU_0_bfc RESOURCE_EXHAUSTED (bytes_
    # in_use growing epoch to epoch until even a tiny allocation failed) at
    # its root, instead of only mitigating it with periodic gc.collect().
    # 1 (default) keeps the original single-device behavior. Requires the
    # training driver's CUDA_VISIBLE_DEVICES to actually include that many
    # GPUs (see sbatch_script/explicit_train_test.sh's TRAIN_GPUS).
    num_train_devices: int = 1
    # Same idea, but for _sir_reweight_water_cache's per-molecule energy
    # evaluations specifically. Unlike training's frame_batch_size=100 call
    # (one energy eval fused into the single big per-epoch training program,
    # where XLA can plan buffer reuse across the whole graph), SIR reweighting
    # dispatches ~377 separate standalone XLA calls per refresh round outside
    # that fused program -- each competing for whatever's left of the capped
    # (XLA_PYTHON_CLIENT_MEM_FRACTION) GPU pool after training's own buffers.
    # A smaller batch here bounds each individual call's peak memory more
    # tightly, since 377 small dispatches fragment the allocator worse than
    # one large fused one regardless of any single call's chunk size. Set
    # lower still if OOMs recur during water-cache refresh.
    ess_frame_batch_size: Optional[int] = 20


@dataclass
class ExplicitSamplerConfig:
    platform: str = _DEFAULT_PLATFORM       # auto-detected: "CUDA" or "CPU"
    cuda_precision: str = "mixed"
    temperature_K: float = 298.15
    pressure_bar: float = 1.0             # None → NVT; float → NPT with MonteCarloBarostat
    friction_ps: float = 1.0
    timestep_fs: float = 2.0
    warmup_steps: int = 5000
    n_samples: int = 500
    thin: int = 1000                       # steps between saved frames; 2 fs * 1000 = 2 ps/frame
    seed: Optional[int] = None
    minimize: bool = False
    set_nb_charges: bool = True            # whether to push predicted q to NonbondedForce
    # Hold an OpenMM Context only while sampling: build it on demand, and after
    # each sample()/sample_pbc() save the State (positions, velocities, box)
    # and free it, so the next call continues the same trajectory. Lets one
    # Ray sampler actor own hundreds of molecules without keeping hundreds of
    # CUDA contexts resident on its GPU (with 2 GPU actors for the ~513
    # train+val molecules, context creation failed with "No compatible CUDA
    # device is available" -- jobs 4292010, 4292729).
    lazy_context: bool = False
