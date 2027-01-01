"""Regression test: VacuumNVTSampler must integrate the vacuum potential, not GBSA.

Run from the repo root: pytest gbsa_edition/test/test_vacuum_sampler.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax
import jax.numpy as jnp
from openff.toolkit.topology import Molecule

from jaxmd_backend.adaptor import xml_to_params
from jaxmd_backend.energy import build_U_from_params, build_U_vacuum_from_params
from jaxmd_backend.sampler import GBSANVTSampler, VacuumNVTSampler
from mm import GBSASystemFactory

CFG = dict(timestep_fs=2.0, warmup_steps=10, n_samples=2, thin=5, seed=0)


@pytest.fixture(scope="module")
def system():
    mol = Molecule.from_smiles("OCCO")
    mol.generate_conformers(n_conformers=1)
    factory = GBSASystemFactory(mol)
    return xml_to_params(factory.to_xml()), np.asarray(factory.positions_nm(), np.float32)


@pytest.mark.parametrize("cls, build", [(GBSANVTSampler, build_U_from_params),
                                        (VacuumNVTSampler, build_U_vacuum_from_params)])
def test_langevin_force_matches_potential(system, cls, build):
    params, x0 = system
    sampler = cls(params, x0, CFG)

    def check(p):
        x = jnp.asarray(x0)
        expected = -jax.grad(build(p))(x)
        np.testing.assert_allclose(sampler._logp_grad(x)[1], expected, rtol=1e-4, atol=1e-2)

    check(params)
    sampler.sample()
    q = 0.5 * np.asarray(params.nonbonded.q)          # charges change: same kind of potential
    sampler.set_charges(q)
    check(sampler.params)
