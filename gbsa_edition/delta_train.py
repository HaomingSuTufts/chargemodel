from trainer import Delta_Learning_Trainer
from models.models import ChargeGNNV2
from dataset import MolDataset
import pandas as pd
import jax
import jax.numpy as jnp
import os
import equinox as eqx
import numpy as np
import optax
from config import ExperimentConfig


def zero_init_readout(model):
    cr = model.charge_reserve
    cr = eqx.tree_at(
        lambda m: m.q_proj.weight,
        cr,
        jnp.zeros_like(cr.q_proj.weight),
    )
    cr = eqx.tree_at(
        lambda m: m.q_proj.bias,
        cr,
        jnp.zeros_like(cr.q_proj.bias),
    )
    model = eqx.tree_at(
        lambda m: m.charge_reserve,
        model,
        cr,
    )
    return model


def main():

    # Load dataset
    df = pd.read_csv("gbsa_edition/data/SAMPL.csv")
    # Optional size overrides for smoke tests; unset = full run.
    smoke_n = os.environ.get("IMPLICIT_SMOKE_N")
    n_vac = int(os.environ.get("IMPLICIT_VACUUM_SAMPLES", 8000))
    smiles = df["smiles"].tolist()
    targets_kcal = df["expt"].tolist()
    # Fixed 60/20/20 split used for the shipped weights (gbsa_edition/data/split.csv).
    split = df["smiles"].map(
        pd.read_csv("gbsa_edition/data/split.csv").set_index("smiles")["split"])
    train_smiles = df.smiles[split == "train"].tolist()
    train_targets_kcal = df.expt[split == "train"].tolist()
    val_smiles = df.smiles[split == "val"].tolist()
    val_targets_kcal = df.expt[split == "val"].tolist()
    if smoke_n:
        train_smiles, train_targets_kcal = train_smiles[:int(smoke_n)], train_targets_kcal[:int(smoke_n)]
        val_smiles, val_targets_kcal = val_smiles[:int(smoke_n)], val_targets_kcal[:int(smoke_n)]
    train_ds = MolDataset(
        train_smiles,
        train_targets_kcal,
        use_fp=False,
        build_static=True,
        unit_targets="kcal/mol",
        num_vacuum_samples=n_vac,
        save_path="gbsa_edition/data/train_cache.pkl",
    )
    val_ds = MolDataset(
        val_smiles,
        val_targets_kcal,
        use_fp=False,
        build_static=True,
        unit_targets="kcal/mol",
        num_vacuum_samples=n_vac,
        save_path="gbsa_edition/data/val_cache.pkl",
    )
    key = jax.random.PRNGKey(0)
    model = ChargeGNNV2(
        num_layers=5, node_dim=100, edge_dim=32, hidden_dim=256, out_dim=1, key=key
    )
    # set the model parameters as single precision to save memory
    array_param, not_array_param = eqx.partition(model, eqx.is_array)
    array_param = jax.tree.map(lambda x: x.astype(jax.numpy.float32), array_param)
    model = eqx.combine(array_param, not_array_param)
    # set the readout layer of charge reserve to zero for delta learning
    model = zero_init_readout(model)

    cfg = ExperimentConfig().trainer
    # Overwrite the checkpoint path to avoid overwriting the previous model
    cfg.checkpoint_path = "checkpoints/implicit_retrain"
    cfg.num_actors = int(os.environ.get("IMPLICIT_NUM_ACTORS", cfg.num_actors))
    cfg.num_epochs = int(os.environ.get("IMPLICIT_EPOCHS", cfg.num_epochs))
    cfg.checkpoint_interval = int(os.environ.get("IMPLICIT_CHECKPOINT_INTERVAL", cfg.checkpoint_interval))
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
    )
    trainer = Delta_Learning_Trainer(model, cfg, opt, debug=False)
    for name in ("warmup_steps", "n_samples", "thin"):
        value = os.environ.get(f"IMPLICIT_{name.upper()}")
        if value:
            setattr(trainer.sampler_cfg, name, int(value))
    os.makedirs("checkpoints", exist_ok=True)
    trainer.fit(train_ds, val_ds)
    # Save the trained model
    trainer.save_checkpoint("checkpoints/implicit_retrain_final.eqx")
    trainer.close()  # stop the Ray actors before the interpreter exits


if __name__ == "__main__":
    main()
