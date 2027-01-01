# config.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple, Dict, List, Any


# ---------- Sampler / MM ----------
@dataclass
class FactoryConfig:
    gaff_version: str = "gaff-2.11"  # GAFF version to use
    obc_xml: str = "implicit/obc2.xml"  # OBC2 XML file path
    nonbonded_method: str = (
        "NoCutoff"  # Nonbonded method for OpenMM (e.g., "NoCutoff", "PME") Recommended: "NoCutoff" for GBSA for small molecules
    )
    constraints: Optional[str] = (
        None  # Constraints for OpenMM (e.g., "HBonds", "AllBonds", None) HBonds is for higher timesteps for efficiency
    )
    dielectric: float = 78.5  # Solvent dielectric constant for GBSA
    zero_gb_charges: bool = False  # Whether to zero GB charges in the system
    zero_nb_charges: bool = (
        False  # Whether to zero NonbondedForce charges in the system which will affect vaccum molecule interactions
    )
    minimize: bool = (
        True  # Whether to minimize the system after creation if True we will minimize the system ebergy and return this as the final coordinates
    )
    minimize_platform: str = "CPU"  # "CPU" or "CUDA
    hmr_mass: float = (
        None  # The mass (in amu) to set heavy hydrogens to when using HMR. If None or 0.0, no HMR is applied.
    )


@dataclass
class SamplerConfig:
    platform: str = "CPU"  # "CPU"
    precision: Optional[str] = None
    temperature_K: float = 298.15
    friction_ps: float = 1.0
    timestep_fs: float = 2.0
    set_nb_charges: bool = True  # if set all nonbonded charges as the same value
    # Sampling control
    warmup_steps: int = 4000
    n_samples: int = 5000
    thin: int = 500  # keep one every thin steps #2fs * 500 steps = 1ps per sample
    seed: Optional[int] = None
    minimize: bool = False  # whether to minimize the system before sampling


# ---------- Training ----------
@dataclass
class TrainerConfig:
    num_epochs: int = 300
    lr: float = 5e-4
    weight_decay: float = 0.0
    # cache refresh policy
    refresh_after_epoch: bool = True
    # ray / actors
    ray_address: Optional[str] = None
    num_actors: int = 64
    actor_cpus: float = 1.0
    actor_gpus: float = 0.0
    loss_function: str = "analytic"  # "analytic" or "exact"
    pool_reset_every: int = 100
    set_nb_charges: bool = (
        True  # whether to set all nonbonded charges the same value during sampling
    )
    checkpoint_path: Optional[str] = (
        "gbsa_edition/checkpoints/"  # Path to save checkpoints, if None, no checkpointing
    )
    checkpoint_interval: int = 10  # Save checkpoint every n epochs


# ---------- Model ----------
@dataclass
class ModelConfig:
    hidden_dim: int = 256
    num_layers: int = 3


# ---------- Composite / convenience ----------
@dataclass
class ExperimentConfig:
    factory: FactoryConfig = field(default_factory=FactoryConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factory": asdict(self.factory),
            "sampler": asdict(self.sampler),
            "trainer": asdict(self.trainer),
            "model": asdict(self.model),
        }

    def update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        for key, sub_dict in config_dict.items():
            if hasattr(self, key):
                sub_config = getattr(self, key)
                for sub_key, value in sub_dict.items():
                    if hasattr(sub_config, sub_key):
                        setattr(sub_config, sub_key, value)
                    else:
                        raise ValueError(
                            f"Unknown configuration key: {sub_key} in {key}"
                        )
            else:
                raise ValueError(f"Unknown configuration section: {key}")

    def save_to_json(self, filepath: str) -> None:
        import json

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    @staticmethod
    def load_from_json(filepath: str) -> ExperimentConfig:
        import json

        with open(filepath, "r") as f:
            config_dict = json.load(f)
        config = ExperimentConfig()
        config.update_from_dict(config_dict)
        return config
