# explicit_solvent/train_test_real.py
# Full-scale training run of ExplicitDeltaTrainer (explicit_solvent/trainer.py)
# on data/md_results_with_expt.csv, with a held-out test set.
#
# data/md_results_with_expt.csv columns: smiles, md_mean, md_std, expt
#   md_mean = MD-estimated hydration free energy under AM1-BCC charges
#             (kcal/mol) -> plugged in as ExplicitMolDataset's am1bcc_dg_col
#   expt    = experimental hydration free energy (kcal/mol) -> target_col
#
# Dataset uses the same train/val/test split as the implicit-solvent model
# (gbsa_edition/data/split.csv, see SPLIT_CSV below). The model (JAX) runs on the head node's GPU (auto-detected;
# see sbatch_script/explicit_train_test.sh's --gpus-per-task), while all
# OpenMM sampling (NPT MD + minimization, on CPU-only worker nodes via the
# Ray pool) is forced onto CPU regardless of GPU presence -- see
# factory_cfg/sampler_cfg below. Per-molecule production trajectory is
# >=2 ns / >=1000 samples.
#
# SLURM's per-job time limit is capped at 2 days on this partition, well
# short of what a full run needs, so this script is resumable: it looks for
# the highest-epoch checkpoint under cfg.checkpoint_path and picks up from
# there, and installs a SIGUSR1 handler (sent by the sbatch driver shortly
# before the time limit) that checkpoints and exits cleanly so the driver's
# `scontrol requeue` can pick up where training left off. Run from the repo
# root:
#   python gbsa_edition/explicit_solvent/train_test_real.py
import os
import signal
import sys

_here = os.path.dirname(os.path.abspath(__file__))  # .../explicit_solvent
_gbsa = os.path.dirname(_here)  # .../gbsa_edition
sys.path.insert(0, _gbsa)
sys.path.insert(0, _here)

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pandas as pd
from rdkit import Chem

from explicit_solvent.config import (
    ExplicitFactoryConfig,
    ExplicitSamplerConfig,
    ExplicitTrainerConfig,
)
from explicit_solvent.dataset import ExplicitMolDataset
from explicit_solvent.trainer import ExplicitDeltaTrainer, find_latest_checkpoint
from models.models import ChargeGNNV2

CSV_PATH = "data/md_results_with_expt.csv"

# Proof-of-concept hook: restrict the whole run to acyclic hydrocarbons
# (alkanes/alkenes/alkynes -- no rings/aromatics). These have small, fast
# NPT boxes (much shorter water-cache refresh per molecule) and the
# MD-vs-expt gap is still non-trivial (e.g. alkenes are off by ~0.8-1.0
# kcal/mol), so there's real signal to test whether the charge-correction
# model closes it -- while being much cheaper to iterate on than the full
# 642-molecule set. Separate cache/checkpoint paths so this doesn't collide
# with (or get accidentally resumed from) a full-dataset run.
HYDROCARBONS_ONLY = os.environ.get("EXPLICIT_HYDROCARBONS_ONLY", "0") == "1"
_SUBSET_TAG = "_hydrocarbons" if HYDROCARBONS_ONLY else ""
# Extra tag for one-off debug runs (e.g. reproducing the CUDA-platform
# OpenMM bug on a small subset) so they get their own cache/checkpoint path
# instead of colliding with (or forcing a rebuild of) an existing subset's
# real cache/checkpoints.
_DEBUG_TAG = os.environ.get("EXPLICIT_DEBUG_TAG", "")
if _DEBUG_TAG:
    _SUBSET_TAG += f"_{_DEBUG_TAG}"
# "_sharedsplit": runs on the shared implicit/explicit split below. The old
# seed-0 60/20/20 permutation's caches/checkpoints (explicit_test_cache*,
# checkpoints/explicit_test*) have molecules that are now in test in their
# train set, so this must never resume from them.
_SUBSET_TAG += "_sharedsplit"
CACHE_DIR = f"gbsa_edition/data/explicit_test_cache{_SUBSET_TAG}"
# Retraining writes here, so it never resumes from the shipped weights.
CHECKPOINT_PATH = f"checkpoints/explicit_retrain{_SUBSET_TAG}/explicit_test"

# Train/val/test assignment per SMILES, shared with the implicit-solvent model
# (gbsa_edition/delta_train.py) so the two are directly comparable. Recovered
# from the implicit run's train_cache.pkl/val_cache.pkl (test = the remaining
# SAMPL molecules). data/md_results_with_expt.csv has the same SMILES as
# SAMPL.csv.
SPLIT_CSV = "gbsa_edition/data/split.csv"

# Per-molecule production sampling: n_samples * thin * timestep_fs must be
# >= 2 ns, and n_samples itself must be >= 1000. 1000 samples * 1000 steps
# (thin) * 2 fs = 2,000,000 fs = 2 ns exactly satisfies both floors.
# Overridable via env vars for smoke tests, where a physically-accurate
# trajectory doesn't matter -- only that the pipeline runs end-to-end.
NUM_WATER_SAMPLES = int(os.environ.get("EXPLICIT_NUM_WATER_SAMPLES", 1000))
THIN = int(os.environ.get("EXPLICIT_THIN", 1000))
TIMESTEP_FS = 2.0
WARMUP_STEPS = int(os.environ.get("EXPLICIT_WARMUP_STEPS", 5000))


def is_acyclic_hydrocarbon(smi: str) -> bool:
    """True for alkanes/alkenes/alkynes: only C and H, no rings."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False
    if any(atom.GetSymbol() not in ("C", "H") for atom in mol.GetAtoms()):
        return False
    return mol.GetRingInfo().NumRings() == 0


def zero_init_readout(model):
    cr = model.charge_reserve
    cr = eqx.tree_at(lambda m: m.q_proj.weight, cr, jnp.zeros_like(cr.q_proj.weight))
    cr = eqx.tree_at(lambda m: m.q_proj.bias, cr, jnp.zeros_like(cr.q_proj.bias))
    return eqx.tree_at(lambda m: m.charge_reserve, model, cr)


def main():
    # Install a SIGUSR1 handler immediately, before dataset building even
    # starts. The dataset-build calls below (train_ds/val_ds/test_ds) can
    # each run for hours, and previously the only SIGUSR1 handler was
    # installed after all three finished -- a signal arriving during a build
    # (e.g. logs/explicit_train_test_hydrocarbons.3260921.out: killed with
    # exit 138 mid val_ds build, at exactly the 8h time-limit-minus-180s
    # mark) hit Python's default disposition for SIGUSR1 (terminate) instead
    # of being caught, so the job died instead of requeueing. Exiting here
    # is still useful even with no trainer/model to checkpoint yet: each
    # dataset split is cached to disk as soon as it finishes building (see
    # build_dataset's save_path), so a clean exit + requeue skips rebuilding
    # whichever splits already completed instead of starting over.
    signal.signal(signal.SIGUSR1, lambda _signum, _frame: sys.exit(REQUEUE_EXIT_CODE))

    # All molecules are kept (including 1-2 heavy-atom solutes such as "N",
    # "C", "CF"), so train/val/test match the implicit-solvent model's split
    # molecule for molecule.
    df = pd.read_csv(CSV_PATH)

    if HYDROCARBONS_ONLY:
        df = df[df["smiles"].map(is_acyclic_hydrocarbon)].reset_index(drop=True)
        print(
            f"EXPLICIT_HYDROCARBONS_ONLY=1: restricted to {len(df)} acyclic "
            "alkane/alkene/alkyne molecules"
        )

    # Smoke-test hook: cap to the first N molecules so a short debug sbatch
    # run (e.g. 1 hour) can get through NPT sampling and reach an epoch,
    # instead of spending the whole window building 628-molecule datasets.
    smoke_n = os.environ.get("EXPLICIT_SMOKE_TEST_N")
    if smoke_n is not None:
        df = df.head(int(smoke_n)).reset_index(drop=True)
        print(f"EXPLICIT_SMOKE_TEST_N={smoke_n}: truncated to {len(df)} molecules")

    split_of = pd.read_csv(SPLIT_CSV).set_index("smiles")["split"]
    split = df["smiles"].map(split_of)
    missing = df.loc[split.isna(), "smiles"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} molecules not in {SPLIT_CSV}: {missing[:5]}")

    train_df = df[split == "train"].reset_index(drop=True)
    val_df = df[split == "val"].reset_index(drop=True)
    test_df = df[split == "test"].reset_index(drop=True)
    print(
        f"Split {len(df)} molecules per {SPLIT_CSV}: "
        f"{len(train_df)} train / {len(val_df)} val / {len(test_df)} test"
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    train_csv = os.path.join(CACHE_DIR, "train.csv")
    val_csv = os.path.join(CACHE_DIR, "val.csv")
    test_csv = os.path.join(CACHE_DIR, "test.csv")
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    # Sampling platform: CPU by default (the old multi-node layout had no
    # GPU on the sampler worker nodes, so this stayed CPU-only everywhere
    # for consistency across the Ray pool). Now that everything runs on one
    # node with 8 GPUs (see sbatch_script/explicit_train_test.sh) and GPU 0
    # is reserved for the training driver, EXPLICIT_SAMPLER_GPU=1 lets the
    # (rare, depleted-ESS-fallback, or -- with EXPLICIT_DISABLE_SIR=1 --
    # every-round) OpenMM MD re-sample run on the spare GPUs 1..N instead,
    # one actor per GPU (see ray_sampler.create_pool's actor_gpus).
    sampler_gpu = os.environ.get("EXPLICIT_SAMPLER_GPU", "0") == "1"
    sampler_platform = "CUDA" if sampler_gpu else "CPU"
    factory_cfg = ExplicitFactoryConfig(minimize_platform=sampler_platform)
    sampler_cfg = ExplicitSamplerConfig(
        platform=sampler_platform,
        warmup_steps=WARMUP_STEPS,
        n_samples=NUM_WATER_SAMPLES,
        thin=THIN,
        timestep_fs=TIMESTEP_FS,
    )

    # water_all_coords/box_nm frame count = num_water_samples (dataset.py's
    # _build_water passes it straight to sampler.sample_pbc as an explicit
    # n_samples override), so it must be part of the cache key: ExplicitMolDataset
    # loads unconditionally from save_path if present, ignoring whatever config
    # is passed in. A stale cache built with a different num_water_samples gets
    # silently reused otherwise, and pme_energy.U_batch's frame evaluation
    # scales with the actual frame count loaded from cache, not whatever this
    # script currently requests.
    cache_tag = f"nws{NUM_WATER_SAMPLES}"

    # Same Ray pool used for the trainer's periodic water-cache refresh (see
    # ExplicitDeltaTrainer.init_sampling_pool) also parallelizes each
    # dataset's *initial* per-molecule NPT build (ExplicitMolDataset ->
    # _run_distributed_npt_build) -- otherwise building train/val/test would
    # run one molecule's 2 ns MD at a time on a single core.
    num_actors = int(os.environ.get("EXPLICIT_NUM_ACTORS", "1"))
    # OpenMM's CPU platform is multithreaded -- one core per actor (the old
    # default) ran every NPT simulation single-threaded, which dominates
    # wall-clock (see sbatch_script/explicit_train_test.sh's ACTOR_CPUS
    # comment). num_actors above is already sized (worker_cpus / actor_cpus)
    # by the sbatch driver so the two stay consistent.
    actor_cpus = float(os.environ.get("EXPLICIT_ACTOR_CPUS", "1"))
    # GPU-backed MD sampler actors (EXPLICIT_SAMPLER_GPU=1 above): each actor
    # gets a whole GPU instead of actor_cpus CPU cores. 0.0 (default) keeps
    # the old CPU-only sampler pool.
    actor_gpus = float(os.environ.get("EXPLICIT_ACTOR_GPUS", "0"))
    ray_address = os.environ.get("RAY_ADDRESS")
    # Data-parallel training across multiple GPUs (see trainer.py's
    # _epoch_loss_and_grad_sharded) -- 1 (default) keeps the original
    # single-device behavior. Requires this process's own
    # CUDA_VISIBLE_DEVICES to actually include that many GPUs (see
    # sbatch_script/explicit_train_test.sh's TRAIN_GPUS).
    num_train_devices = int(os.environ.get("EXPLICIT_NUM_TRAIN_DEVICES", "1"))
    # GPU-backed SIR-reweighting actor pool (see trainer.py's init_sir_pool
    # and explicit_solvent/sir_pool.py) -- 0 keeps the old in-driver
    # sequential SIR path (shares the training driver's own GPU, which OOM'd
    # on the full training set once training's own memory was also
    # resident). The sbatch driver sizes this to the GPUs it reserved for
    # the pool (CUDA_VISIBLE_DEVICES-restricted, disjoint from the training
    # driver's own GPU 0) and can afford a bigger per-call frame batch than
    # the shared-GPU path needed, since each actor has a dedicated GPU.
    num_sir_actors = int(os.environ.get("EXPLICIT_NUM_SIR_ACTORS", "0"))
    sir_frame_batch_size = int(os.environ.get("EXPLICIT_SIR_FRAME_BATCH_SIZE", "20"))
    # Experiment hook: skip SIR reweighting entirely and always dispatch a
    # real OpenMM MD re-sample every refresh round -- to isolate whether
    # GPU-accelerated MD alone (EXPLICIT_SAMPLER_GPU=1) is fast enough
    # without SIR's added complexity, before deciding whether SIR is worth
    # keeping at all.
    disable_sir = os.environ.get("EXPLICIT_DISABLE_SIR", "0") == "1"
    # Staged sampling schedule (config.py's sir_switch_epoch): run cheap SIR
    # through most of training, then switch to a real MD resample every round
    # for a fine-tuning tail once past this epoch. Unset (default) means no
    # auto-switch -- disable_sir above stays fixed for the whole run.
    _sir_switch_epoch_env = os.environ.get("EXPLICIT_SIR_SWITCH_EPOCH", "")
    sir_switch_epoch = int(_sir_switch_epoch_env) if _sir_switch_epoch_env else None
    reset_context_every_refresh = (
        os.environ.get("EXPLICIT_RESET_CONTEXT_EVERY_REFRESH", "1") == "1"
    )
    # Re-sample the val split's state-B ensemble alongside training's (see
    # config.py's refresh_val). On by default: a val_loss scored against a
    # frozen AM1-BCC ensemble is biased once δq grows, and val_loss is what
    # picks the final checkpoint. EXPLICIT_REFRESH_VAL=0 restores the old
    # frozen-val behaviour, which costs ~1/3 less sampler work per round.
    refresh_val = os.environ.get("EXPLICIT_REFRESH_VAL", "1") == "1"

    def build_dataset(csv_path, tag):
        return ExplicitMolDataset(
            csv_path,
            num_water_samples=NUM_WATER_SAMPLES,
            am1bcc_dg_col="md_mean",
            target_col="expt",
            unit_targets="kcal/mol",
            use_fp=False,
            build_static=True,
            factory_config=factory_cfg,
            sampler_config=sampler_cfg,
            save_path=os.path.join(CACHE_DIR, f"{tag}_cache_{cache_tag}.pkl"),
            ray_address=ray_address,
            num_actors=num_actors,
            actor_cpus=actor_cpus,
            actor_gpus=actor_gpus,
        )

    train_ds = build_dataset(train_csv, "train")
    val_ds = build_dataset(val_csv, "val")
    test_ds = build_dataset(test_csv, "test")
    print(
        f"Built train_ds ({len(train_ds)} mols), val_ds ({len(val_ds)} mols), "
        f"test_ds ({len(test_ds)} mols)"
    )

    key = jax.random.PRNGKey(0)
    model = ChargeGNNV2(
        num_layers=3, node_dim=100, edge_dim=32, hidden_dim=128, out_dim=1, key=key
    )
    array_param, not_array_param = eqx.partition(model, eqx.is_array)
    array_param = jax.tree.map(lambda x: x.astype(jnp.float32), array_param)
    model = eqx.combine(array_param, not_array_param)
    model = zero_init_readout(model)

    cfg = ExplicitTrainerConfig(
        num_epochs=300,
        lr=5e-4,
        refresh_interval=1,
        checkpoint_path=CHECKPOINT_PATH,
        # Every epoch, not every 5: each epoch's water-cache refresh alone
        # can run for hours (real OpenMM MD, cfg.disable_sir), and this run
        # has crashed for several independent reasons (CUDA platform bug,
        # GPU OOM, a worker node's raylet dying) -- checkpointing every 5
        # epochs meant up to 4 of those expensive epochs could be silently
        # lost on any one of those. save_checkpoint already persists both
        # model weights AND optimizer state (Adam's momentum/variance, i.e.
        # the accumulated gradient history that actually matters for a
        # resume -- not the instantaneous per-step gradient itself, which
        # isn't meaningful to resume from), so checkpointing every epoch
        # costs one extra (cheap, local-disk) save per epoch in exchange for
        # never losing more than the single in-progress epoch to a crash.
        checkpoint_interval=1,
        num_actors=num_actors,
        actor_cpus=actor_cpus,
        actor_gpus=actor_gpus,
        ray_address=ray_address,
        num_sir_actors=0 if disable_sir else num_sir_actors,
        disable_sir=disable_sir,
        sir_switch_epoch=sir_switch_epoch,
        reset_context_every_refresh=reset_context_every_refresh,
        refresh_val=refresh_val,
        ess_frame_batch_size=sir_frame_batch_size,
        num_train_devices=num_train_devices,
        # 1000 water frames/molecule x ~1300 atoms/frame OOMs if evaluated in
        # one fused vmap (see pme_energy.build_batched_pme_energy_fn) -- chunk
        # frame energies in groups of 100 instead, bounding peak memory to
        # roughly what a 100-frame run used.
        frame_batch_size=100,
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
    )
    # debug=True runs _print_diagnostics over the whole training set at the
    # top of every epoch -- one eager (un-jitted) PME loss evaluation per
    # molecule, measured at ~5.9s each, i.e. ~37 min per epoch of 377 print
    # lines on job 3758604. Off by default; set EXPLICIT_DEBUG=1 to get the
    # per-example ΔΔG table back for a one-off investigation.
    debug = os.environ.get("EXPLICIT_DEBUG", "0") not in ("", "0", "false", "False")
    trainer = ExplicitDeltaTrainer(model, train_ds, cfg=cfg, opt=opt, debug=debug)

    # Now that the trainer/model exist, upgrade from the early bare-exit
    # handler (installed at the top of main(), for the dataset-build phase)
    # to this checkpoint-aware one: it lets fit() save the model at the next
    # epoch boundary and return cleanly so the requeued job resumes mid
    # training instead of just re-skipping already-cached dataset builds.
    signal.signal(signal.SIGUSR1, lambda _signum, _frame: trainer.request_stop())

    ckpt_path, _ = find_latest_checkpoint(cfg.checkpoint_path)
    start_epoch = 1
    if ckpt_path is not None:
        loaded_epoch = trainer.load_checkpoint(ckpt_path)
        start_epoch = loaded_epoch + 1
        print(f"Resuming from {ckpt_path}: starting at epoch {start_epoch}")

    last_epoch = trainer.fit(train_ds, val_ds, start_epoch=start_epoch)

    if last_epoch < cfg.num_epochs:
        print(
            f"\n[STOPPED] training paused at epoch {last_epoch}/{cfg.num_epochs} "
            "(SIGUSR1 / time limit) -- requeue the sbatch job to continue."
        )
        trainer.close()
        return REQUEUE_EXIT_CODE

    test_loss = trainer.validate(test_ds)
    print(f"\n[TEST] held-out test_loss={test_loss:.6f} over {len(test_ds)} molecules")
    trainer.close()
    print("\n[OK] explicit-solvent training run completed.")
    return 0


# Distinct from any exception traceback's exit code (1) so the sbatch driver
# can tell "SIGUSR1 cut this run short, requeue me" apart from "this crashed".
REQUEUE_EXIT_CODE = 75

if __name__ == "__main__":
    # main() raising an unhandled exception here (e.g. job 3393700's GPU
    # RESOURCE_EXHAUSTED in _write_cache_state_b) prints a traceback via
    # Python's default excepthook, but the process doesn't actually
    # terminate promptly: Ray/JAX spawn several non-daemon background
    # threads (gRPC clients, async dispatch workers, ...), and CPython
    # keeps the process alive until every one of them finishes before a
    # top-level exception can actually end it -- which, with those threads
    # still churning, can mean never. The sbatch driver's `wait "$train_pid"`
    # then never returns, so the whole node sits allocated and idle-crashed
    # for the rest of the 2-day time limit instead of failing fast and
    # freeing it up (or letting `scontrol requeue` retry). os._exit() skips
    # that thread-draining shutdown entirely and terminates immediately.
    try:
        exit_code = main()
    except SystemExit as e:
        exit_code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code = 1
    import os as _os
    _os._exit(exit_code if isinstance(exit_code, int) else 0)
