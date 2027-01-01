# dataset.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, List, Sequence, Tuple, Any, Callable, NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
import jraph
from utils import from_rdkit_mol_to_jraph, get_net_charge
from rdkit import Chem
import os
import pickle as pkl
import warnings

CACHE_VERSION = 1  # Increment this if cache format changes
KCAL_TO_KJ = 4.184
# -------------------------
# Core record/target types
# -------------------------


@dataclass(frozen=True)
class Target:
    y: float
    meta: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class MolRecord:
    smiles: str
    graph: jraph.GraphsTuple
    target: Target
    # meta contains ONLY serializable blobs:
    # - init_positions: np.ndarray (N,3) float32 in nanometers
    # - system_params: NamedTuple
    # - vacuum_charges: np.ndarray (N,) float64 : initial guess of vacuum charges
    # - vacuum_samples: np.ndarray (num_vacuum_samples, N, 3)  in nanometers
    # - UA_on_A: np.ndarray (num_vacuum_samples,) float32 precomputed vacuum energies, unit: kJ/mol
    meta: Dict[str, Any]


# -------------------------
# Dataset
# -------------------------


class MolDataset:
    """
    Builds padded graphs padding mask and (optionally) caches static MM artifacts per molecule:
      * initial positions (nm, np.float32)
      * system params (NamedTuple)
      * vacuum charges (np.ndarray (N,) float64): initial guess of vacuum charges
      * vacuum samples (np.ndarray (num_vacuum_samples, N, 3) float32 in nm)
      * precomputed vacuum energies UA_on_A (np.ndarray (num_vacuum_samples,) float32) in kJ/mol

    Everything in meta is picklable—safe for multiprocess sampling.
    """

    def __init__(
        self,
        smiles: Sequence[str],
        targets: Sequence[float],
        num_vacuum_samples: int = 300,
        use_fp: bool = True,
        *,
        unit_targets: str | None = None,
        build_static: bool = False,
        static_builder: Optional[
            Callable[
                [str],
                Tuple[
                    np.ndarray,
                    Any,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ],
            ]
        ] = None,
        rng: Optional[np.random.Generator] = None,
        save_path: Optional[str] = None,
    ) -> None:
        assert len(smiles) == len(targets), "smiles and targets length mismatch"
        self._rng = np.random.default_rng() if rng is None else rng
        self._records: List[MolRecord] = []
        self.num_vacuum_samples = int(num_vacuum_samples)

        # Try to load cache first
        loaded_from_cache = False
        if save_path is not None and os.path.exists(save_path):
            try:
                self.load_processed_data(save_path)
                print(f"Loaded processed data from cache at {save_path}")
                loaded_from_cache = True
            except Exception as e:
                print(f"Failed to load cache at {save_path}; rebuilding. Reason: {e}")

        # Build from scratch if not loaded from cache
        if not loaded_from_cache:
            for smi, y in zip(smiles, targets):
                y = float(y)
                if unit_targets == "kcal/mol":
                    y *= KCAL_TO_KJ  # convert to kJ/mol
                elif unit_targets is not None and unit_targets != "kJ/mol":
                    raise ValueError(f"Unsupported unit_targets: {unit_targets}")
                mol = Chem.MolFromSmiles(smi)
                mol = Chem.AddHs(mol)
                graph = from_rdkit_mol_to_jraph(mol, use_fp=use_fp)

                # Meta placeholders. UA_on_A must be defined even if we don't build static data.
                init_pos = None
                system_params = None
                vacuum_charges = None
                vacuum_samples = None
                UA_on_A = None

                if build_static:
                    try:
                        # Capture any warnings emitted during static build, but only treat critical ones as failures.
                        with warnings.catch_warnings(record=True) as warns:
                            warnings.simplefilter("always")
                            if static_builder is None:
                                (
                                    init_pos,
                                    system_params,
                                    vacuum_charges,
                                    vacuum_samples,
                                    UA_on_A,
                                ) = self._default_static_builder(smi)
                            else:
                                (
                                    init_pos,
                                    system_params,
                                    vacuum_charges,
                                    vacuum_samples,
                                    UA_on_A,
                                ) = static_builder(smi)

                            # Filter out benign deprecation warnings
                            critical_warns = []
                            for w in warns:
                                msg = str(w.message).lower()
                                # Skip known benign warnings
                                if "jaxopt is no longer maintained" in msg:
                                    continue
                                if "np.compat" in msg and "deprecated" in msg:
                                    continue
                                # Add other patterns to skip as needed
                                critical_warns.append(w)

                            if len(critical_warns) > 0:
                                warn_msgs = "; ".join(
                                    str(w.message) for w in critical_warns
                                )
                                print(
                                    f"Warning: building static assets for {smi} emitted warning(s); skipping. Details: {warn_msgs}"
                                )
                                continue
                    except Exception as e:
                        # If building static data fails, skip this molecule entirely.
                        print(
                            f"Warning: failed to build static assets for {smi}; skipping. Reason: {e}"
                        )
                        continue
                rec = MolRecord(
                    smiles=smi,
                    graph=graph,
                    target=Target(y=y),
                    meta={
                        "init_positions": init_pos,
                        "system_params": system_params,
                        "vacuum_charges": vacuum_charges,
                        "vacuum_samples": vacuum_samples,
                        "UA_on_A": UA_on_A,
                    },
                )
                self._records.append(rec)

            # Save cache if requested
            if save_path is not None:
                try:
                    self.save_processed_data(save_path)
                    print(f"Saved processed data to {save_path}")
                except Exception as e:
                    print(f"Warning: failed to save processed data to {save_path}: {e}")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> MolRecord:
        return self._records[idx]

    def _default_static_builder(
        self, smi: str
    ) -> Tuple[np.ndarray, Any, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build:
        - Parameters needed for GBSA sampling
            - init_positions: np.ndarray (N,3) float32 in nanometers
            - system_params: NamedTuple (opaque)
            - vacuum_charges: np.ndarray (N,) float32
            - vacuum_samples: np.ndarray (num_vacuum_samples, N, 3) in nm
            - UA_on_A: np.ndarray (num_vacuum_samples,) kJ/mol

        Returns:
            init_positions, system_params, vacuum_charges, vacuum_samples, UA_on_A
        """
        from openff.toolkit.topology import Molecule as OFFMolecule
        from mm import GBSASystemFactory
        from jaxmd_backend.adaptor import xml_to_params
        from jaxmd_backend.energy import build_U_vacuum_from_params
        from jaxmd_backend.sampler import VacuumNVTSampler
        from config import SamplerConfig

        # Construct OFF molecule + conformer
        off_mol = OFFMolecule.from_smiles(smi, allow_undefined_stereo=True)
        if not off_mol.conformers:
            off_mol.generate_conformers(n_conformers=1)

        # Build GBSA system
        factory = GBSASystemFactory(off_mol)
        xml_text = factory.to_xml()
        init_nm = factory.positions_nm()

        # Convert XML to JAX-friendly params
        system_params = xml_to_params(xml_text)

        # Extract vacuum charges from system params
        vacuum_charges = system_params.nonbonded.q.astype(np.float32)

        # Create sampler config for vacuum sampling
        vacuum_sampler_cfg = SamplerConfig(
            n_samples=self.num_vacuum_samples,
            thin=50,
            warmup_steps=2000,
            temperature_K=298.15,
            timestep_fs=2.0,
            friction_ps=1.0,
            seed=self._rng.integers(0, 2**30),
        )

        # Sample vacuum conformations
        vacuum_sampler = VacuumNVTSampler(
            system_params, init_nm, cfg=vacuum_sampler_cfg
        )
        vacuum_samples = vacuum_sampler.sample()  # (num_vacuum_samples, N, 3) in nm

        U_vac = build_U_vacuum_from_params(system_params)
        vacuum_samples_j = jnp.array(vacuum_samples)
        UA_on_A = jax.vmap(U_vac)(vacuum_samples_j)
        return (
            init_nm.astype(np.float32),
            system_params,
            vacuum_charges,
            vacuum_samples.astype(np.float32),
            np.array(UA_on_A),
        )

    def save_processed_data(self, path: str) -> None:
        """Atomically save processed dataset to a pickle file with a small header."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pkl.dump(self._records, f)

    def load_processed_data(self, path: str) -> None:
        """Load processed dataset from a pickle file."""
        with open(path, "rb") as f:
            self._records = pkl.load(f)


# -------------------------
# DataLoader
# -------------------------
def _nearest_pow2(x: int) -> int:
    y = 1
    while y < x:
        y <<= 1
    return y


def _pad_batched_to_pow2(
    batched: jraph.GraphsTuple,
) -> tuple[jraph.GraphsTuple, jnp.ndarray]:
    """
    Pad a batched GraphsTuple to power-of-two sizes (+1 dummy graph) and
    return (padded_graphs, node_mask_flat).
    node_mask_flat: (n_node_padded,) float32 with 1.0 for real nodes and 0.0 for padded nodes.
    """
    # total real nodes/edges & number of real graphs (before adding dummy)
    total_nodes = int(np.array(batched.n_node).sum())
    total_edges = int(np.array(batched.n_edge).sum())
    num_graphs = int(np.array(batched.n_node).shape[0])

    # choose power-of-two padding targets (+1 dummy graph keeps shapes stable)
    pad_nodes_to = _nearest_pow2(total_nodes) + 1
    pad_edges_to = _nearest_pow2(total_edges)
    pad_graphs_to = num_graphs + 1

    padded = jraph.pad_with_graphs(
        batched,
        n_node=pad_nodes_to,
        n_edge=pad_edges_to,
        n_graph=pad_graphs_to,
    )

    # node mask over the flattened node axis of the padded batch
    real_nodes = total_nodes
    node_mask = jnp.concatenate(
        [
            jnp.ones((real_nodes,), dtype=jnp.float32),
            jnp.zeros((pad_nodes_to - real_nodes,), dtype=jnp.float32),
        ],
        axis=0,
    )
    return padded, node_mask


class MolDataLoader:
    """
    Collates into:
      {
        "graphs": GraphsTuple (padded to power-of-two, +1 dummy graph),
        "targets": (B,) float32,            # graph-level targets
        "smiles": List[str],
        "netcharges": (B,) float32,
        "node_mask": (N_pad,) float32,      # 1 for real nodes, 0 for padded nodes
      }
    """

    def __init__(
        self,
        dataset: MolDataset,
        batch_size: int = 1,
        shuffle: bool = True,
        drop_last: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.rng = np.random.default_rng() if rng is None else rng

    def __iter__(self):
        n = len(self.dataset)
        indices = np.arange(n, dtype=np.int32)
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            if end > n and self.drop_last:
                break
            recs = [self.dataset[int(i)] for i in indices[start:end]]
            yield self._collate(recs)

    def __len__(self) -> int:
        n = len(self.dataset)
        return (
            n // self.batch_size
            if self.drop_last
            else (n + self.batch_size - 1) // self.batch_size
        )

    def _collate(self, records: List[MolRecord]) -> Dict[str, Any]:
        # 1) batch variable-sized graphs (NO per-item padding!)
        graphs = [rec.graph for rec in records]
        batched = jraph.batch_np(graphs)

        # 2) pad once per-batch to power-of-two (+1 dummy graph)
        padded_graphs, node_mask = _pad_batched_to_pow2(batched)

        # 3) graph-level targets & net charges
        targets = jnp.array([rec.target.y for rec in records], dtype=jnp.float32)

        # Extract net charges robustly: handle different shapes for graph.globals
        netcharges_list = []
        for rec in records:
            globals_arr = np.asarray(rec.graph.globals)
            # If a scalar is present, take it; otherwise, take the first element.
            if globals_arr.size == 0:
                netcharges_list.append(0.0)
            else:
                netcharges_list.append(float(np.ravel(globals_arr)[0]))

        netcharges = jnp.array(netcharges_list, dtype=jnp.float32)

        # Add an extra dummy entry to correspond to the dummy graph added by padding
        netcharges = jnp.concatenate(
            [netcharges, jnp.array([0.0], dtype=jnp.float32)], axis=0
        )
        padded_graphs = padded_graphs._replace(globals=netcharges)

        # 4) Extract concrete node counts per graph BEFORE padding
        n_nodes_per_graph = [int(np.array(rec.graph.n_node)[0]) for rec in records]
        n_nodes_per_graph = tuple(
            n_nodes_per_graph
        )  # make it a tuple for static_argnames

        return {
            "graphs": padded_graphs,
            "targets": targets,
            "smiles": [rec.smiles for rec in records],
            "node_mask": node_mask,
            "n_nodes_per_graph": n_nodes_per_graph,
        }


if __name__ == "__main__":
    smiles = ["CCO", "CCN"]
    targets = [1.0, 2.0]
    ds = MolDataset(
        smiles,
        targets,
        unit_targets="kcal/mol",
        build_static=True,
        save_path="test_cache.pkl",
    )
    print(f"Dataset size: {len(ds)}")
    print("First record:", ds[0])
    print(f"sampled vacuum positions shape: {ds[0].meta['vacuum_samples'].shape}")
    print(f"precomputed vacuum energies shape: {ds[0].meta['UA_on_A'].shape}")
    dataloader = MolDataLoader(ds, batch_size=2, shuffle=False)
    for batch in dataloader:
        print("Batch keys:", batch.keys())
        print("Batched graphs:", batch["graphs"])
        print("Targets:", batch["targets"])
        print("Node mask:", batch["node_mask"])
        print("n_nodes_per_graph:", batch["n_nodes_per_graph"])
