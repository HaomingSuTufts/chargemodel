# explicit_solvent/dataset.py
from __future__ import annotations
import dataclasses
import os
import pickle
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import jraph
from rdkit import Chem

# ---------------------------------------------------------------------------
# Shared graph utility — ensure gbsa_edition/ is on sys.path so sibling
# modules (utils, mm, jaxmd_backend, …) resolve whether this file is run
# as a script or imported as part of the package.
# ---------------------------------------------------------------------------
import sys as _sys
import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))          # …/explicit_solvent
_gbsa = _os.path.dirname(_here)                               # …/gbsa_edition
if _gbsa not in _sys.path:
    _sys.path.insert(0, _gbsa)

from utils import from_rdkit_mol_to_jraph  # type: ignore[import-not-found]  # noqa: E402

KCAL_TO_KJ = 4.184

# ---------------------------------------------------------------------------
# Core record types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    y: float
    meta: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class MolRecord:
    """
    One molecule entry for explicit-solvent delta-learning training.

    target.y = ΔG_exp − ΔG_AM1BCC  (kJ/mol)
        The residual free energy the model's δq must recover.

    We assume vacuum-state charges do not need re-parameterization (AM1-BCC
    is taken as exact in vacuum), so no vacuum decoupling is built or used —
    training minimizes the residual purely from a water-state BAR estimate
    between the AM1-BCC charge state and the predicted-charge state.

    meta keys (all populated after static build):
      am1bcc_charges        : (N_lig,) float32   – reference AM1-BCC charges (e)
      am1bcc_dg             : float               – AM1-BCC ΔG_hyd from alchemical decoupling (kJ/mol)
      system_xml            : str                 – serialized solvated OpenMM System
      pdb_text              : str                 – serialized solvated topology (PDB)
      n_ligand_atoms        : int
      init_positions_nm     : (N_total, 3) float32 – all-atom starting positions (nm)
      water_all_coords      : (M_wat, N_total, 3) float32 – full box positions per frame (nm),
        sampled under AM1-BCC charges (BAR state A)
      water_box_nm          : (M_wat, 3) float32 – periodic box edge lengths per frame (nm).
        NPT (the default sampler config) fluctuates box volume every frame, so
        energies/BAR must use each frame's own box, not one static box.

    Water energies (for BAR) are evaluated with explicit_solvent.pme_energy,
    a JAX PME implementation built to match OpenMM's
    NonbondedForce(nonbondedMethod=PME) — not a real-space-only approximation —
    from system_xml + water_all_coords + water_box_nm, as a function of
    arbitrary trial ligand charges.
    """

    smiles: str
    graph: jraph.GraphsTuple
    target: Target
    meta: Dict[str, Any]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ExplicitMolDataset:
    """
    Dataset for explicit-solvent hydration free-energy **delta learning**.

    The GNN predicts δq (charge corrections on top of AM1-BCC) rather than
    absolute charges.  The training target stored per molecule is:

        target.y = ΔG_exp − ΔG_AM1BCC   (kJ/mol)

    where ΔG_AM1BCC is the alchemical decoupling result already computed with
    make_abs_system.py and stored in the CSV.  At training time the loss asks:
    does the charge perturbation q_AM1BCC → q_AM1BCC + δq in the fully-coupled
    water box equal this residual? (Vacuum-state charges are assumed identical
    to AM1-BCC, so no vacuum decoupling is needed — the residual is entirely a
    water-state BAR estimate.)

    Expected CSV columns (names are configurable):
        smiles            SMILES string
        am1bcc_dg         AM1-BCC alchemical ΔG_hyd from make_abs_system.py (float).
        exp_dg            Experimental ΔG_hyd (float).

    Static build for each molecule:
      1. Build a GAFF+TIP3P solvated system (ExplicitSolventFactory).
      2. Set ligand charges to the force-field-assigned AM1-BCC values and run
         NPT MD (fully-coupled state) → water_all_coords, water_box_nm.

    Atom-ordering note: the CSV charges must align with the atom ordering that
    OpenFF produces for the given SMILES (which matches RDKit ordering because
    OpenFF uses the RDKit backend for SMILES parsing).
    """

    def __init__(
        self,
        csv_path: str,
        num_water_samples: int = 500,
        smiles_col: str = "smiles",
        am1bcc_dg_col: str = "am1bcc_dg",  # AM1-BCC alchemical ΔG column
        target_col: str = "exp_dg",
        unit_targets: str = "kcal/mol",
        use_fp: bool = True,
        build_static: bool = True,
        factory_config=None,
        sampler_config=None,
        rng: Optional[np.random.Generator] = None,
        save_path: Optional[str] = None,
        ray_address: Optional[str] = None,
        num_actors: int = 1,
        actor_cpus: float = 1.0,
        actor_gpus: float = 0.0,
    ) -> None:
        self._rng = np.random.default_rng() if rng is None else rng
        self._records: List[MolRecord] = []
        self.num_water_samples = int(num_water_samples)

        try:
            from explicit_solvent.config import (
                ExplicitFactoryConfig,
                ExplicitSamplerConfig,
            )
        except ImportError:
            try:
                from config import ExplicitFactoryConfig, ExplicitSamplerConfig  # type: ignore
            except ImportError:
                from .config import ExplicitFactoryConfig, ExplicitSamplerConfig  # type: ignore

        self._factory_cfg = factory_config or ExplicitFactoryConfig()
        self._sampler_cfg = sampler_config or ExplicitSamplerConfig()
        self.sampler_cfg = self._sampler_cfg  # public alias (e.g. for ray_sampler pool setup)
        self.cutoff_nm = self._factory_cfg.nonbonded_cutoff_nm
        self.ewald_error_tolerance = self._factory_cfg.ewald_error_tolerance

        # ── Try loading from cache ────────────────────────────────────────────
        loaded = False
        if save_path is not None and os.path.exists(save_path):
            try:
                self._load(save_path)
                print(f"Loaded processed data from cache: {save_path}")
                loaded = True
            except Exception as e:
                print(f"Cache load failed ({e}); rebuilding.")

        if not loaded:
            df = pd.read_csv(csv_path)
            # When distributing the NPT build across a Ray pool (num_actors > 1),
            # the per-molecule factory build (GAFF param assignment + solvation +
            # minimization) still runs here sequentially -- it's comparatively
            # cheap -- but the expensive part (sample_pbc's num_water_samples-frame
            # NPT MD) is deferred and batched across actors/nodes after this loop,
            # mirroring ExplicitDeltaTrainer's _refresh_water_cache_pooled.
            distribute = build_static and num_actors > 1
            pending: List[Dict[str, Any]] = []

            for _, row in df.iterrows():
                smi = str(row[smiles_col]).strip()

                # AM1-BCC alchemical ΔG (from make_abs_system.py decoupling)
                am1bcc_dg = float(row[am1bcc_dg_col])
                if unit_targets == "kcal/mol":
                    am1bcc_dg *= KCAL_TO_KJ
                elif unit_targets not in (None, "kJ/mol"):
                    raise ValueError(f"Unsupported unit_targets: {unit_targets!r}")

                # Experimental ΔG
                exp_dg = float(row[target_col])
                if unit_targets == "kcal/mol":
                    exp_dg *= KCAL_TO_KJ

                # Delta-learning target: residual the model's δq must correct
                y = exp_dg - am1bcc_dg

                mol = Chem.MolFromSmiles(smi)
                mol = Chem.AddHs(mol)
                graph = from_rdkit_mol_to_jraph(mol, use_fp=use_fp)

                meta: Dict[str, Any] = {
                    "am1bcc_charges": None,   # filled after _build_water
                    "am1bcc_dg": am1bcc_dg,
                    "system_xml": None,
                    "pdb_text": None,
                    "n_ligand_atoms": None,
                    "init_positions_nm": None,
                    "water_all_coords": None,
                    "water_box_nm": None,
                }

                if build_static:
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            if distribute:
                                # Charges come from the force field (GAFFTemplateGenerator)
                                am1bcc_q, xml, pdb, init_nm, n_lig = self._build_factory_only(smi)
                            else:
                                wat = self._build_water(smi)
                                am1bcc_q, xml, pdb, init_nm, n_lig, wat_all, wat_box = wat

                        critical = [
                            w
                            for w in caught
                            if "jaxopt is no longer maintained"
                            not in str(w.message).lower()
                            and not (
                                "np.compat" in str(w.message).lower()
                                and "deprecated" in str(w.message).lower()
                            )
                        ]
                        if critical:
                            msgs = "; ".join(str(w.message) for w in critical)
                            print(
                                f"Warning: static build for {smi} raised "
                                f"warning(s); skipping. Details: {msgs}"
                            )
                            continue

                        if distribute:
                            pending.append(
                                {
                                    "smi": smi,
                                    "graph": graph,
                                    "y": y,
                                    "meta": meta,
                                    "am1bcc_q": am1bcc_q,
                                    "xml": xml,
                                    "pdb": pdb,
                                    "init_nm": init_nm,
                                    "n_lig": n_lig,
                                }
                            )
                            continue  # record appended after the batched NPT run below

                        meta.update(
                            {
                                "am1bcc_charges": am1bcc_q,
                                "am1bcc_dg": am1bcc_dg,
                                "system_xml": xml,
                                "pdb_text": pdb,
                                "n_ligand_atoms": n_lig,
                                "init_positions_nm": init_nm,
                                "water_all_coords": wat_all,
                                "water_box_nm": wat_box,
                            }
                        )
                    except Exception as e:
                        print(
                            f"Warning: static build failed for {smi}; "
                            f"skipping. Reason: {e}"
                        )
                        continue

                self._records.append(
                    MolRecord(
                        smiles=smi,
                        graph=graph,
                        target=Target(y=y),
                        meta=meta,
                    )
                )

            if distribute and pending:
                self._run_distributed_npt_build(
                    pending,
                    ray_address=ray_address,
                    num_actors=num_actors,
                    actor_cpus=actor_cpus,
                    actor_gpus=actor_gpus,
                )

            if save_path is not None:
                try:
                    self._save(save_path)
                    print(f"Saved processed data to {save_path}")
                except Exception as e:
                    print(f"Warning: could not save cache: {e}")

    # ── Collection protocol ───────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> MolRecord:
        return self._records[idx]

    # ── Static builders ───────────────────────────────────────────────────────

    def _build_factory_only(
        self, smi: str
    ) -> Tuple[np.ndarray, str, str, np.ndarray, int]:
        """
        Build the solvated GAFF+TIP3P system and extract AM1-BCC charges from
        the force field (GAFFTemplateGenerator) -- everything _build_water
        does except the NPT MD itself. Split out so the (comparatively cheap)
        factory build can stay sequential per-molecule while the expensive
        NPT sampling is batched across a Ray pool by
        _run_distributed_npt_build / ray_sampler.run_all_once.

        Returns (am1bcc_q, system_xml, pdb_text, init_positions_nm, n_ligand_atoms)
        """
        from openff.toolkit.topology import Molecule as OFFMolecule

        try:
            from explicit_solvent.mm import ExplicitSolventFactory
        except ImportError:
            from mm import ExplicitSolventFactory  # type: ignore

        off_mol = OFFMolecule.from_smiles(smi, allow_undefined_stereo=True)
        if not off_mol.conformers:
            off_mol.generate_conformers(n_conformers=1)

        factory = ExplicitSolventFactory(off_mol, config=self._factory_cfg)
        n_lig = factory.n_ligand_atoms
        # AM1-BCC charges assigned by GAFFTemplateGenerator during system creation
        am1bcc_q = np.asarray(factory.ligand_charges_e, dtype=np.float32)

        xml_text = factory.to_xml()
        pdb_text = factory.to_pdb_text()
        init_nm = factory.positions_nm()

        return (am1bcc_q, xml_text, pdb_text, init_nm, n_lig)

    def _build_water(
        self, smi: str
    ) -> Tuple[np.ndarray, str, str, np.ndarray, int, np.ndarray, np.ndarray]:
        """
        Build solvated system, extract AM1-BCC charges from the force field,
        and run NPT MD, recording each frame's box vectors (needed downstream
        for PME-consistent, box-aware energy evaluation — see pme_energy.py).

        Sequential single-molecule path (used when num_actors <= 1). For
        num_actors > 1, __init__ instead calls _build_factory_only per
        molecule and defers the NPT run to _run_distributed_npt_build.

        Returns (am1bcc_q, system_xml, pdb_text, init_positions_nm,
                 n_ligand_atoms, water_all_coords, water_box_nm)
        """
        try:
            from explicit_solvent.mm import ExplicitSolventSampler
        except ImportError:
            from mm import ExplicitSolventSampler  # type: ignore

        am1bcc_q, xml_text, pdb_text, init_nm, n_lig = self._build_factory_only(smi)

        sampler = ExplicitSolventSampler(
            xml_text,
            pdb_topology=pdb_text,
            init_positions_nm=init_nm,
            n_ligand_atoms=n_lig,
            config=self._sampler_cfg,
        )
        sampler.set_charges(am1bcc_q)

        # NPT: box volume fluctuates every frame, so sample_pbc() (not sample())
        # is used to record each frame's own box vectors.
        _lig_coords, all_coords, box_vectors = sampler.sample_pbc(
            n_samples=self.num_water_samples
        )
        box_nm = np.diagonal(box_vectors, axis1=1, axis2=2).astype(np.float32)

        return (am1bcc_q, xml_text, pdb_text, init_nm, n_lig, all_coords, box_nm)

    def _run_distributed_npt_build(
        self,
        pending: List[Dict[str, Any]],
        *,
        ray_address: Optional[str],
        num_actors: int,
        actor_cpus: float,
        actor_gpus: float,
    ) -> None:
        """
        Run the initial (state-A, AM1-BCC-charge) NPT sampling for every
        molecule in `pending` concurrently across a Ray actor pool, then
        append one MolRecord per successfully-sampled molecule to
        self._records. Mirrors ExplicitDeltaTrainer._refresh_water_cache_pooled,
        but as a one-shot build (ray_sampler.run_all_once) rather than a
        persistent pool reused across training epochs.

        `pending` entries (see __init__): dicts with keys smi, graph, y, meta,
        am1bcc_q, xml, pdb, init_nm, n_lig -- everything _build_factory_only
        produced, plus the record's graph/target/meta scaffolding.
        """
        try:
            from explicit_solvent import ray_sampler
        except ImportError:
            import ray_sampler  # type: ignore

        sampler_kwargs = dataclasses.asdict(self._sampler_cfg)
        systems = [
            (item["xml"], item["pdb"], item["init_nm"], item["n_lig"], sampler_kwargs, item["smi"])
            for item in pending
        ]
        initial_charges = [item["am1bcc_q"] for item in pending]

        print(
            f"Building {len(pending)} molecules' initial NPT ensembles across "
            f"a Ray pool ({num_actors} actor(s), address={ray_address!r})..."
        )
        results = ray_sampler.run_all_once(
            systems,
            initial_charges,
            address=ray_address,
            num_actors=num_actors,
            actor_cpus=actor_cpus,
            actor_gpus=actor_gpus,
        )
        by_id: Dict[int, Any] = dict(results)

        # A node dying mid-build only drops the handful of molecules routed
        # to that node's actors (see ray_sampler.refresh_pool's per-actor
        # failure isolation) -- everyone else's results already came back.
        # One retry against a fresh pool, scoped to just the missing subset,
        # recovers those rather than losing them for good; if the retry
        # pool also can't finish them, the per-molecule skip below still
        # applies as a last resort.
        missing = [i for i in range(len(pending)) if i not in by_id]
        if missing and len(missing) < len(pending):
            print(
                f"{len(missing)}/{len(pending)} molecule(s) lost to an actor "
                f"failure; retrying just those on a fresh pool..."
            )
            retry_systems = [systems[i] for i in missing]
            retry_charges = [initial_charges[i] for i in missing]
            retry_results = ray_sampler.run_all_once(
                retry_systems,
                retry_charges,
                address=ray_address,
                num_actors=min(num_actors, len(missing)),
                actor_cpus=actor_cpus,
                actor_gpus=actor_gpus,
            )
            recovered = 0
            for local_i, res in retry_results:
                orig_i = missing[local_i]
                # Any "error" key (not just "nan_detected" -- e.g.
                # "sample_failed" from ray_sampler.run_idx_batch's per-task
                # exception handling) means no usable coords/box_nm.
                if res is not None and res.get("error") is None:
                    recovered += 1
                by_id[orig_i] = res
            print(f"Retry recovered {recovered}/{len(missing)} molecule(s).")

        for i, item in enumerate(pending):
            res = by_id.get(i)
            if res is None or res.get("error") is not None:
                print(
                    f"Warning: distributed NPT build failed/non-finite for "
                    f"{item['smi']} ({res.get('error') if res else 'no result'}); "
                    "skipping."
                )
                continue

            meta = dict(item["meta"])
            meta.update(
                {
                    "am1bcc_charges": item["am1bcc_q"],
                    "system_xml": item["xml"],
                    "pdb_text": item["pdb"],
                    "n_ligand_atoms": item["n_lig"],
                    "init_positions_nm": item["init_nm"],
                    "water_all_coords": res["coords"],
                    "water_box_nm": res["box_nm"],
                }
            )
            self._records.append(
                MolRecord(
                    smiles=item["smi"],
                    graph=item["graph"],
                    target=Target(y=item["y"]),
                    meta=meta,
                )
            )

    # ── Charge-refresh helper (called by trainer during training) ─────────────

    def refresh_water_cache(
        self, idx: int, new_charges: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Re-run NPT water-box simulation for molecule *idx* with *new_charges*.
        Returns (water_all_coords, water_box_nm) computed with new_charges.

        The trainer writes these back into its own cache.
        """
        rec = self._records[idx]

        try:
            from explicit_solvent.mm import ExplicitSolventSampler
        except ImportError:
            from mm import ExplicitSolventSampler  # type: ignore[import-not-found]

        n_lig = rec.meta["n_ligand_atoms"]
        sampler = ExplicitSolventSampler(
            rec.meta["system_xml"],
            pdb_topology=rec.meta["pdb_text"],
            init_positions_nm=rec.meta["init_positions_nm"],
            n_ligand_atoms=n_lig,
            config=self._sampler_cfg,
        )
        sampler.set_charges(new_charges)
        _lig_coords, all_coords, box_vectors = sampler.sample_pbc(
            n_samples=self.num_water_samples
        )
        box_nm = np.diagonal(box_vectors, axis1=1, axis2=2).astype(np.float32)
        return all_coords, box_nm

    # ── Persistence ──────────────────────────────────────────────────────────

    def _save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._records, f)

    def _load(self, path: str) -> None:
        with open(path, "rb") as f:
            self._records = pickle.load(f)



# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import csv
    import tempfile

    # (smiles, am1bcc_dg kcal/mol, exp_dg kcal/mol)
    # Note: no am1bcc_charges column — charges are read from the OpenMM system.
    test_cases = [("CCO", -5.5, -5.01), ("CC(=O)O", -6.7, -6.70)]
    rows = [
        {"smiles": smi, "am1bcc_dg": am1_dg, "exp_dg": exp_dg}
        for smi, am1_dg, exp_dg in test_cases
    ]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["smiles", "am1bcc_dg", "exp_dg"])
        writer.writeheader()
        writer.writerows(rows)
        csv_path = f.name

    print(f"Test CSV written to {csv_path}")

    try:
        from explicit_solvent.config import ExplicitFactoryConfig, ExplicitSamplerConfig
    except ImportError:
        from config import ExplicitFactoryConfig, ExplicitSamplerConfig  # type: ignore

    factory_cfg = ExplicitFactoryConfig(minimize=False)
    sampler_cfg = ExplicitSamplerConfig(
        warmup_steps=100,
        n_samples=3,
        thin=50,
        pressure_bar=None,  # NVT for speed in smoke test
    )

    ds = ExplicitMolDataset(
        csv_path,
        num_water_samples=3,
        build_static=True,
        factory_config=factory_cfg,
        sampler_config=sampler_cfg,
        save_path="/tmp/explicit_test_cache.pkl",
    )

    print(f"\nDataset size: {len(ds)}")
    if len(ds) > 0:
        rec = ds[0]
        print(f"SMILES             : {rec.smiles}")
        print(f"Target             : {rec.target.y:.3f} kJ/mol")
        print(f"n_ligand_atoms     : {rec.meta['n_ligand_atoms']}")
        print(f"water_all_coords   : {rec.meta['water_all_coords'].shape}")
        print(f"water_box_nm       : {rec.meta['water_box_nm'].shape}")
        print(f"am1bcc_charges     : {rec.meta['am1bcc_charges'].shape}")
        print(f"am1bcc_dg          : {rec.meta['am1bcc_dg']:.3f} kJ/mol")
