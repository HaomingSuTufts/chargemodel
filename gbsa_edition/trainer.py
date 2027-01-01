# trainer.py
from __future__ import annotations
import os
import pickle
from typing import Dict, Tuple, List, Any, Optional
from xml.parsers.expat import model
import numpy as np
import jax
import jax.numpy as jnp
from jax.tree_util import tree_map, tree_leaves
import equinox as eqx
import optax
import jraph
from models.models import ChargeGNNV2
from dataset import MolDataset
from loss import (
    global_charge_resetting_loss,
    global_charge_resetting_loss_analytic,
    delta_G_only,
)
import gc
from sampler import create_pool, refresh_pool, destroy_pool
from config import TrainerConfig, SamplerConfig
import time

# -------------------------------
# Helper functions
# -------------------------------

kj_to_kcal = 0.23900573614


def update_model_params(
    model: ChargeGNNV2,
    grads: Any,
    optimizer: optax.GradientTransformation,
    old_opt_state: optax.OptState,
) -> Tuple[ChargeGNNV2, optax.OptState]:
    updates, new_opt_state = optimizer.update(grads, old_opt_state, eqx.filter(model, eqx.is_array))
    new_model = eqx.apply_updates(model, updates)
    return new_model, new_opt_state


# -------------------------------
# Trainer
# -------------------------------
class Trainer:
    def __init__(
        self,
        model: ChargeGNNV2,
        cfg: TrainerConfig,
        opt: Optional[optax.GradientTransformation] = None,
        debug: bool = False,
    ):
        self.model = model
        self.cfg = cfg
        self.sampler_cfg = (
            SamplerConfig()
        )  # default sampler config; can be modified externally
        self.optimizer = optax.adam(learning_rate=1e-3) if opt is None else opt
        self.opt_state = self.optimizer.init(eqx.filter(self.model, eqx.is_array))

        # cache: smiles -> (params, coords_nm[M,N,3], vacuum_coords[M,N,3], vacuum_charges[N], UA_on_A[M], UA_on_B[M])
        self.cache_train: Dict[
            str, Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self.cache_val: Dict[
            str, Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._pool_id: Optional[str] = None
        self._smiles_to_job_id: Dict[str, int] = {}  # smi -> global job_id in pool
        self._job_id_to_smiles: Dict[int, str] = {}  # job_id -> smi
        self._rec_by_smiles: Dict[str, Any] = {}  # smi -> MolRecord (train+val)
        # loss function selector
        self.loss_fn = global_charge_resetting_loss_analytic
        # jit compiled single-graph prediction for cache refreshes
        self._pred_jit = jax.jit(self._pred)
        self.debug = debug
        self._debug_compute_dG = delta_G_only

    def _sampler_kwargs_base(self) -> Dict[str, Any]:
        sc = self.sampler_cfg
        return dict(
            temperature_K=sc.temperature_K,
            friction_ps=sc.friction_ps,
            timestep_fs=sc.timestep_fs,
            warmup_steps=sc.warmup_steps,
            thin=sc.thin,
            n_samples=int(sc.n_samples),
            minimize=sc.minimize,
            platform=sc.platform,
            precision=(sc.precision or "single"),
            set_nb_charges=getattr(self.cfg, "set_nb_charges", True),
        )

    def _build_systems_for_dataset(self, dataset) -> tuple[list, list]:
        """
        Returns (systems, recs) for this dataset.
        systems entries are: (xml_text, pdb_text, init_nm, q0, sampler_kwargs, smi)
        """
        systems, recs = [], []
        base_kwargs = self._sampler_kwargs_base()

        for i in range(len(dataset)):
            rec = dataset[i]
            smi = rec.smiles
            meta = rec.meta
            init_nm = meta["init_positions"]
            sys_params = meta["system_params"]
            q0 = self._predict_q(rec)
            systems.append((sys_params, init_nm, q0, dict(base_kwargs), smi))
            recs.append(rec)
            self._rec_by_smiles[smi] = rec
        return systems, recs

    def init_sampling_pool(self, train_ds, val_ds=None):
        """Create pooled Ray actors, preload all systems (train + optional val), run first sampling, and fill caches."""
        self._rec_by_smiles.clear()
        systems_train, recs_train = self._build_systems_for_dataset(train_ds)
        systems_all = list(systems_train)
        train_count = len(systems_train)

        recs_val = []
        if val_ds is not None:
            systems_val, recs_val = self._build_systems_for_dataset(val_ds)
            systems_all.extend(systems_val)

        # Create pool
        self._pool_id = create_pool(
            systems_all,
            address=self.cfg.ray_address,
            num_actors=max(1, self.cfg.num_actors),
            actor_cpus=self.cfg.actor_cpus,
            actor_gpus=self.cfg.actor_gpus,
        )

        # Build id maps
        self._smiles_to_job_id.clear()
        self._job_id_to_smiles.clear()
        for jid, sys in enumerate(systems_all):
            smi = sys[4]
            self._smiles_to_job_id[smi] = jid
            self._job_id_to_smiles[jid] = smi

        # Initial sampling using each system's initial q0
        first_jobs = [(jid, systems_all[jid][2]) for jid in range(len(systems_all))]
        first_results = refresh_pool(self._pool_id, first_jobs)

        # Fill caches
        self.cache_train, self.cache_val = {}, {}
        for jid, res in first_results:
            smi = self._job_id_to_smiles[jid]
            rec = self._rec_by_smiles[smi]
            coords = jnp.asarray(res["coords"], dtype=jnp.float32)
            sys_params = rec.meta["system_params"]
            q_vac = jnp.asarray(rec.meta["vacuum_charges"], dtype=jnp.float32)
            vac_coords = jnp.asarray(rec.meta["vacuum_samples"], dtype=jnp.float32)
            UA_on_A = jnp.asarray(rec.meta["UA_on_A"], dtype=jnp.float32)
            UA_on_B = jnp.asarray(res["UA_on_B"], dtype=jnp.float32)
            item = (sys_params, coords, vac_coords, q_vac, UA_on_A, UA_on_B)
            if jid < train_count:
                self.cache_train[smi] = item
            else:
                self.cache_val[smi] = item

    def _write_cache_entry(self, smi: str, coords: np.ndarray, UA_on_B: np.ndarray):
        """Update coords and UA_on_B for a given molecule in the right split cache."""
        if smi in self.cache_train:
            sys_params, _old_coords, vac, vac_charges, UA_on_A, _old_UA_on_B = (
                self.cache_train[smi]
            )
            self.cache_train[smi] = (
                sys_params,
                coords,
                vac,
                vac_charges,
                UA_on_A,
                UA_on_B,
            )
        elif smi in self.cache_val:
            sys_params, _old_coords, vac, vac_charges, UA_on_A, _old_UA_on_B = (
                self.cache_val[smi]
            )
            self.cache_val[smi] = (
                sys_params,
                coords,
                vac,
                vac_charges,
                UA_on_A,
                UA_on_B,
            )
        else:
            raise KeyError(f"SMILES {smi} not found in either cache.")

    def refresh_cache_for_all(self):
        """Offline protocol: recompute q for ALL molecules and refresh coordinates once."""
        if not self._pool_id:
            return
        jobs = []
        for smi in self.cache_train.keys():
            jid = self._smiles_to_job_id[smi]
            rec = self._rec_by_smiles[smi]
            q_new = self._predict_q(rec)
            jobs.append((jid, q_new))
        for smi in self.cache_val.keys():
            jid = self._smiles_to_job_id[smi]
            rec = self._rec_by_smiles[smi]
            q_new = self._predict_q(rec)
            jobs.append((jid, q_new))
        if not jobs:
            return
        results = refresh_pool(self._pool_id, jobs)
        for jid, res in results:
            smi = self._job_id_to_smiles[jid]
            self._write_cache_entry(
                smi, res["coords"], jnp.asarray(res["UA_on_B"], dtype=jnp.float32)
            )

    def fit(self, train_ds, val_ds=None):
        # one-time pooled init (also fills caches)
        self.init_sampling_pool(train_ds, val_ds)

        for epoch in range(1, self.cfg.num_epochs + 1):
            # Keep params fixed this epoch; make coords consistent with them.
            self.refresh_cache_for_all()
            # Collect the graphs, targets, sys_params, coords, q_vac for the whole dataset
            graphs = []
            targets = []
            sys_params = []
            coords_Bs = []
            coords_As = []
            q_vac_list = []
            UA_on_A_list = []
            UA_on_B_list = []
            for i in range(len(train_ds)):
                rec = train_ds[i]
                smi = rec.smiles
                graphs.append(rec.graph)
                targets.append(jnp.asarray(rec.target.y, dtype=jnp.float32))
                (
                    sys_param,
                    coords_B,
                    coords_A,
                    q_vac,
                    UA_on_A,
                    UA_on_B,
                ) = self.cache_train[smi]
                sys_params.append(sys_param)
                coords_Bs.append(coords_B)
                coords_As.append(coords_A)
                q_vac_list.append(q_vac)
                UA_on_A_list.append(UA_on_A)
                UA_on_B_list.append(UA_on_B)

            # ----------- DEBUG -----------
            if self.debug:
                print("\n[DEBUG] --- Per-example ΔG diagnostics ---")
                for i, g in enumerate(graphs):
                    sys_param = sys_params[i]
                    coord_B = coords_Bs[i]
                    coord_A = coords_As[i]
                    q_vac_i = q_vac_list[i]
                    ref_F_i = float(targets[i])
                    out_graph = self.model(g, mask=None)
                    pred_q = jnp.ravel(out_graph.nodes)
                    dG_pred = self._debug_compute_dG(
                        q=pred_q,
                        q_vac=q_vac_i,
                        params=sys_param,
                        sample_coords=coord_B,
                        vacuum_coords=coord_A,
                        T=298.15,
                    )
                    print(
                        f"[{i:03d}] pred ΔG = {dG_pred * kj_to_kcal: .4f} kcal/mol | "
                        f"ref ΔG = {ref_F_i * kj_to_kcal: .4f} kcal/mol"
                    )

                print("[DEBUG] --- End diagnostics ---\n")
            # ----------- END DEBUG -----------

            # define the loss function
            def loss_on_model(m: ChargeGNNV2) -> jnp.ndarray:
                per_example_losses = []
                for i, g in enumerate(graphs):
                    sys_param = sys_params[i]
                    coord_B = coords_Bs[i]
                    coord_A = coords_As[i]
                    q_vac_i = q_vac_list[i]
                    target_i = targets[i]
                    UA_on_A_i = UA_on_A_list[i]
                    UA_on_B_i = UA_on_B_list[i]

                    out_graph = m(g, mask=None)
                    pred_q = jnp.ravel(out_graph.nodes)
                    loss_i = self.loss_fn(
                        pred_q,
                        q_vac_i,
                        sys_param,
                        coord_B,
                        coord_A,
                        UA_on_A_i,
                        UA_on_B_i,
                        target_i,
                    )
                    per_example_losses.append(loss_i)
                return jnp.mean(jnp.stack(per_example_losses))

            # perform a train step over the whole dataset
            loss, grads = eqx.filter_value_and_grad(loss_on_model)(self.model)
            # update model params
            self.model, self.opt_state = update_model_params(
                self.model, grads, self.optimizer, self.opt_state
            )
            print(f"Epoch {epoch}, training loss: {loss:.6f}")
            # validate
            if val_ds is not None:
                val_loss = self.validate(val_ds)
                print(f"Epoch {epoch}, validation loss: {val_loss:.6f}")
            # save checkpoint
            if epoch % self.cfg.checkpoint_interval == 0:
                self.save_checkpoint(self.cfg.checkpoint_path)
                print(f"Epoch {epoch}, checkpoint saved.")
            # clean up
            gc.collect()

    # ---------- validation ----------
    def validate(self, val_ds) -> float:
        # Build data for validation
        graphs = []
        targets = []
        sys_params = []
        coords_Bs = []
        coords_As = []
        q_vac_list = []
        UA_on_A_list = []
        UA_on_B_list = []
        for i in range(len(val_ds)):
            rec = val_ds[i]
            smi = rec.smiles
            graphs.append(rec.graph)
            targets.append(jnp.asarray(rec.target.y, dtype=jnp.float32))
            (
                sys_param,
                coords_B,
                coords_A,
                q_vac,
                UA_on_A,
                UA_on_B,
            ) = self.cache_val[smi]
            sys_params.append(sys_param)
            coords_Bs.append(coords_B)
            coords_As.append(coords_A)
            q_vac_list.append(q_vac)
            UA_on_A_list.append(UA_on_A)
            UA_on_B_list.append(UA_on_B)
        # perform a validation step over the whole dataset
        for i, g in enumerate(graphs):
            sys_param = sys_params[i]
            coord_B = coords_Bs[i]
            coord_A = coords_As[i]
            q_vac_i = q_vac_list[i]
            UA_on_A_i = UA_on_A_list[i]
            UA_on_B_i = UA_on_B_list[i]
            target_i = targets[i]

            out_graph = self.model(g, mask=None)
            pred_q = jnp.ravel(out_graph.nodes)
            loss_i = self.loss_fn(
                pred_q,
                q_vac_i,
                sys_param,
                coord_B,
                coord_A,
                UA_on_A_i,
                UA_on_B_i,
                target_i,
            )
            if i == 0:
                val_loss = loss_i
            else:
                val_loss += loss_i
        val_loss = val_loss / len(graphs)
        return val_loss

    # ---------- prediction ----------
    # for jit compilation
    def _pred(self, graphs, mask):
        return self.model(graphs, mask=mask)

    def _predict_q(self, rec) -> np.ndarray:
        """Predict charges for a record (unpadded). Shape: (N,) float32."""
        mask = jnp.ones((int(np.array(rec.graph.n_node)[0]),))
        out_graph = self._pred_jit(rec.graph, mask=mask)
        q = jnp.ravel(out_graph.nodes)
        return np.asarray(q, dtype=np.float32)

    # ---------- checkpointing ----------
    def load_checkpoint(self, checkpoint_path: str):
        if not os.path.isfile(checkpoint_path):
            raise ValueError(f"Checkpoint path {checkpoint_path} is not a valid file.")
        self.model = eqx.tree_deserialise_leaves(checkpoint_path, self.model)
        # Re-init optimizer state to match loaded model shapes
        self.opt_state = self.optimizer.init(eqx.filter(self.model, eqx.is_array))
        print(f"Checkpoint loaded from {checkpoint_path}")

    def save_checkpoint(self, checkpoint_path: str):
        """Save the model parameters to a checkpoint file."""
        ckdir = os.path.dirname(checkpoint_path)
        if ckdir and not os.path.isdir(ckdir):
            os.makedirs(ckdir, exist_ok=True)
        eqx.tree_serialise_leaves(checkpoint_path, self.model)
        print(f"Checkpoint saved to {checkpoint_path}")

    def __del__(self):
        if self._pool_id:
            destroy_pool(self._pool_id)

    def close(self):
        """Manually close the sampling pool."""
        if self._pool_id:
            destroy_pool(self._pool_id)
            self._pool_id = None


class Delta_Learning_Trainer(Trainer):
    @staticmethod
    def _loss_one(
        model: ChargeGNNV2,
        graph,
        sys_param,
        coord_B,
        coord_A,
        UA_on_A,
        UA_on_B,
        q_vac,
        target,
    ):
        """Loss for a single molecule."""
        out_graph = model(graph, mask=None)

        # delta-learning: model outputs δq, add vacuum charge
        delta_q = jnp.ravel(out_graph.nodes)
        q_vac = jnp.asarray(q_vac, dtype=jnp.float32)
        pred_q = delta_q + q_vac

        return global_charge_resetting_loss_analytic(
            pred_q,
            q_vac,
            sys_param,
            coord_B,
            coord_A,
            UA_on_A,
            UA_on_B,
            target,
        )

    @staticmethod
    @eqx.filter_jit
    def _epoch_loss_and_grad(
        model: ChargeGNNV2,
        graphs,
        sys_params,
        coords_Bs,
        coords_As,
        UA_on_A_list,
        UA_on_B_list,
        q_vac_list,
        targets,
    ):
        """
        Compute mean loss over ALL molecules and gradients w.r.t. model.
        graphs, sys_params, ... should all be tuples with the same length.
        """

        def epoch_loss(m):
            losses = []
            for i in range(len(graphs)):
                losses.append(
                    Delta_Learning_Trainer._loss_one(
                        m,
                        graphs[i],
                        sys_params[i],
                        coords_Bs[i],
                        coords_As[i],
                        UA_on_A_list[i],
                        UA_on_B_list[i],
                        q_vac_list[i],
                        targets[i],
                    )
                )
            return jnp.stack(losses).mean()

        return eqx.filter_value_and_grad(epoch_loss)(model)

    @staticmethod
    @eqx.filter_jit
    def _epoch_loss_only(
        model: ChargeGNNV2,
        graphs,
        sys_params,
        coords_Bs,
        coords_As,
        UA_on_A_list,
        UA_on_B_list,
        q_vac_list,
        targets,
    ):
        """
        Same as above, but only returns mean loss (for validation).
        """
        losses = []
        for i in range(len(graphs)):
            losses.append(
                Delta_Learning_Trainer._loss_one(
                    model,
                    graphs[i],
                    sys_params[i],
                    coords_Bs[i],
                    coords_As[i],
                    UA_on_A_list[i],
                    UA_on_B_list[i],
                    q_vac_list[i],
                    targets[i],
                )
            )
        return jnp.stack(losses).mean()

    def fit(self, train_ds, val_ds=None):
        self.init_sampling_pool(train_ds, val_ds)

        for epoch in range(1, self.cfg.num_epochs + 1):
            start_sampling = time.time()
            self.refresh_cache_for_all()
            end_sampling = time.time()
            print(
                f"Epoch {epoch}, sampling time: {end_sampling - start_sampling:.2f} s"
            )
            loss_start = time.time()
            # --- build epoch data ---
            graphs = []
            targets = []
            sys_params = []
            coords_Bs = []
            coords_As = []
            q_vac_list = []
            UA_on_A_list = []
            UA_on_B_list = []
            for i in range(len(train_ds)):
                rec = train_ds[i]
                smi = rec.smiles
                graphs.append(rec.graph)
                targets.append(jnp.asarray(rec.target.y, dtype=jnp.float32))
                (
                    sys_param,
                    coords_B,
                    coords_A,
                    q_vac,
                    UA_on_A,
                    UA_on_B,
                ) = self.cache_train[smi]
                sys_params.append(sys_param)
                coords_Bs.append(jnp.asarray(coords_B, dtype=jnp.float32))
                coords_As.append(jnp.asarray(coords_A, dtype=jnp.float32))
                q_vac_list.append(jnp.asarray(q_vac, dtype=jnp.float32))
                UA_on_A_list.append(jnp.asarray(UA_on_A, dtype=jnp.float32))
                UA_on_B_list.append(jnp.asarray(UA_on_B, dtype=jnp.float32))
            if self.debug:
                print("\n[DEBUG] --- Per-example ΔG diagnostics ---")
                for i, g in enumerate(graphs):
                    sys_param = sys_params[i]
                    coord_B = coords_Bs[i]
                    coord_A = coords_As[i]
                    q_vac_i = q_vac_list[i]
                    ref_F_i = float(targets[i])
                    out_graph = self.model(g, mask=None)
                    pred_q = jnp.ravel(out_graph.nodes) + jnp.array(
                        q_vac_i, dtype=jnp.float32
                    )
                    print(f"DEBUG: pred_q : {pred_q}")
                    dG_pred = self._debug_compute_dG(
                        q=pred_q,
                        q_vac=q_vac_i,
                        params=sys_param,
                        sample_coords=coord_B,
                        vacuum_coords=coord_A,
                        T=298.15,
                    )
                    print(
                        f"[{i:03d}] pred ΔG = {dG_pred * kj_to_kcal: .4f} kcal/mol | "
                        f"ref ΔG = {ref_F_i * kj_to_kcal: .4f} kcal/mol"
                    )

                print("[DEBUG] --- End diagnostics ---\n")

            graphs_t = tuple(graphs)
            sys_params_t = tuple(sys_params)
            coords_Bs_t = tuple(coords_Bs)
            coords_As_t = tuple(coords_As)
            q_vac_t = tuple(q_vac_list)
            UA_on_A_t = tuple(UA_on_A_list)
            UA_on_B_t = tuple(UA_on_B_list)
            targets_t = tuple(targets)

            # One big jitted call for the entire epoch
            mean_loss, mean_grads = self._epoch_loss_and_grad(
                self.model,
                graphs_t,
                sys_params_t,
                coords_Bs_t,
                coords_As_t,
                UA_on_A_t,
                UA_on_B_t,
                q_vac_t,
                targets_t,
            )

            # Single optimizer update with the mean gradient
            self.model, self.opt_state = update_model_params(
                self.model,
                mean_grads,
                self.optimizer,
                self.opt_state,
            )

            loss_end = time.time()
            print(
                f"Epoch {epoch}, training loss: {float(mean_loss):.6f} "
                f"(computed in {loss_end - loss_start:.2f} seconds)"
            )

            evaluation_start = time.time()
            if val_ds is not None:
                val_loss = self.validate(val_ds)
                print(
                    f"Epoch {epoch}, validation loss: {val_loss:.6f} (computed in {time.time() - evaluation_start:.2f} seconds)   "
                )

            if epoch % self.cfg.checkpoint_interval == 0:
                checkpoint_path = f"{self.cfg.checkpoint_path}_epoch{epoch}.eqx"
                self.save_checkpoint(checkpoint_path)

            gc.collect()

    # ---------- validation ----------
    def validate(self, val_ds) -> float:
        # gather per-molecule data
        graphs = []
        targets = []
        sys_params = []
        coords_Bs = []
        coords_As = []
        q_vac_list = []
        UA_on_A_list = []
        UA_on_B_list = []

        for i in range(len(val_ds)):
            rec = val_ds[i]
            smi = rec.smiles
            graphs.append(rec.graph)
            targets.append(jnp.asarray(rec.target.y, dtype=jnp.float32))

            (
                sys_param,
                coords_B,
                coords_A,
                q_vac,
                UA_on_A,
                UA_on_B,
            ) = self.cache_val[smi]

            sys_params.append(sys_param)
            coords_Bs.append(jnp.asarray(coords_B, dtype=jnp.float32))
            coords_As.append(jnp.asarray(coords_A, dtype=jnp.float32))
            q_vac_list.append(jnp.asarray(q_vac, dtype=jnp.float32))
            UA_on_A_list.append(jnp.asarray(UA_on_A, dtype=jnp.float32))
            UA_on_B_list.append(jnp.asarray(UA_on_B, dtype=jnp.float32))

        graphs_t = tuple(graphs)
        sys_params_t = tuple(sys_params)
        coords_Bs_t = tuple(coords_Bs)
        coords_As_t = tuple(coords_As)
        UA_on_A_t = tuple(UA_on_A_list)
        UA_on_B_t = tuple(UA_on_B_list)
        q_vac_t = tuple(q_vac_list)
        targets_t = tuple(targets)

        val_loss = self._epoch_loss_only(
            self.model,
            graphs_t,
            sys_params_t,
            coords_Bs_t,
            coords_As_t,
            UA_on_A_t,
            UA_on_B_t,
            q_vac_t,
            targets_t,
        )
        return float(val_loss)

    # ---------- prediction ----------

    def _predict_q(self, rec) -> np.ndarray:
        """Predict *physical* charges for a record (unpadded). Shape: (N,) float32."""
        mask = jnp.ones((int(np.array(rec.graph.n_node)[0]),))
        out_graph = self._pred_jit(rec.graph, mask=mask)
        delta_q = jnp.ravel(out_graph.nodes)
        q_vac = jnp.asarray(rec.meta["vacuum_charges"], dtype=jnp.float32)
        q = delta_q + q_vac
        return np.asarray(q, dtype=np.float32)


# -------------------------------

if __name__ == "__main__":
    from models.models import ChargeGNNV2

    # toy example to demonstrate usage
    smiles = ["CCCCl", "CN(C)C=O"]

    targets_kcal = [-0.33, -7.81]  # example solvation free energies in kcal/mol
    # build static artifacts in the dataset to enable fast sampling

    ds = MolDataset(
        smiles,
        targets_kcal,
        unit_targets="kcal/mol",
        build_static=True,
        use_fp=False,
        num_vacuum_samples=5000,
    )
    key = jax.random.PRNGKey(42)
    model = ChargeGNNV2(
        num_layers=3,
        node_dim=100,
        edge_dim=32,
        hidden_dim=128,
        out_dim=1,
        key=key,
    )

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

    model = zero_init_readout(model)
    opt = optax.chain(optax.adam(learning_rate=5e-3))
    config = TrainerConfig()
    config.num_actors = 1
    config.n_samples = 1000
    config.num_epochs = 15  # keep small for demo
    trainer = Delta_Learning_Trainer(model, config, opt, debug=True)
    trained_model = trainer.fit(ds, val_ds=ds)
