# Utility functions for the project
from typing import Optional, Union, Literal
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import jax.numpy as jnp
import jraph
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
from rdkit import Chem
from rdkit.Chem import AllChem
import networkx as nx
from openff.toolkit.topology import Molecule


DEBYE_PER_E_ANG = 4.80320427  # 1 e·Å = 4.80320427 Debye
# define elements list
SUPPORTED_ELEMENTS = [
    "Pad",
    "H",
    "C",
    "N",
    "O",
    "F",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
    "Unk",
]

def fp_rdkit(atom: Chem.Atom) -> jnp.ndarray:
    """
    Generate a fingerprint for an RDKit atom.

    Args:
        atom (Chem.Atom): The RDKit atom to generate the fingerprint for.

    Returns:
        jnp.ndarray: A JAX array representing the fingerprint of the atom.
    """
    element = atom.GetSymbol()
    if element not in SUPPORTED_ELEMENTS:
        raise ValueError(f"Element {element} is not supported.")

    HYBRIDIZATION_RDKIT = {
        Chem.rdchem.HybridizationType.SP: jnp.array([1, 0, 0, 0, 0], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.SP2: jnp.array([0, 1, 0, 0, 0], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.SP3: jnp.array([0, 0, 1, 0, 0], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.SP3D: jnp.array([0, 0, 0, 1, 0], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.SP3D2: jnp.array([0, 0, 0, 0, 1], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.S : jnp.array([0, 0, 0, 0, 0], dtype=jnp.float32),
        Chem.rdchem.HybridizationType.UNSPECIFIED: jnp.array([0, 0, 0, 0, 0], dtype=jnp.float32),
    }
        
    return jnp.concatenate(
    [
        jnp.array(
            [
                atom.GetTotalDegree(),
                atom.GetTotalValence(),
                atom.GetValence(Chem.ValenceType.EXPLICIT),
                atom.GetIsAromatic() * 1.0,
                atom.GetMass(),
                atom.IsInRingSize(3) * 1.0,
                atom.IsInRingSize(4) * 1.0,
                atom.IsInRingSize(5) * 1.0,
                atom.IsInRingSize(6) * 1.0,
                atom.IsInRingSize(7) * 1.0,
                atom.IsInRingSize(8) * 1.0,
            ],
            dtype=jnp.float32
        ),
        HYBRIDIZATION_RDKIT[atom.GetHybridization()],
    ],
    axis=0
    )

def from_rdkit_mol_to_jraph(mol: Chem.Mol, use_fp: bool = True) -> jraph.GraphsTuple:
    """
    Convert a smiles string to a Jraph GraphsTuple.

    Args:
        mol (str): The SMILES string of the molecule.
        use_fp (bool): Whether to append the fp_rdkit features.

    Returns:
        jraph.GraphsTuple: Graph representation of the molecule.
    """
    num_atoms = mol.GetNumAtoms()

    # ----- Node Features -----
    # One-hot encoding for atomic numbers 
    atom_numbers = jnp.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=jnp.int32)
    one_hot = (atom_numbers[:, None] == jnp.arange(100)[None, :]).astype(jnp.float32)  # shape: (n_atoms, 100)

    # fp_rdkit features
    fp_features = jnp.stack([fp_rdkit(atom) for atom in mol.GetAtoms()], axis=0)

    if use_fp:
        node_features = jnp.concatenate([one_hot, fp_features], axis=-1)  # shape: (n_atoms, 117)
    else:
        node_features = one_hot  # shape: (n_atoms, 100)

    # ----- Edge Construction -----
    bonds = list(mol.GetBonds())
    senders = []
    receivers = []
    edge_feats = []

    for bond in bonds:
        a_idx = bond.GetBeginAtomIdx()
        b_idx = bond.GetEndAtomIdx()
        bond_type_val = float(bond.GetBondTypeAsDouble())  # numeric bond order

        # Add both directions
        senders.extend([a_idx, b_idx])
        receivers.extend([b_idx, a_idx])
        edge_feats.extend([[bond_type_val], [bond_type_val]])

    senders = jnp.array(senders, dtype=jnp.int32)
    receivers = jnp.array(receivers, dtype=jnp.int32)
    edge_feats = jnp.array(edge_feats, dtype=jnp.float32)

    #compute the net charge
    netcharge = 0
    # ----- GraphsTuple -----
    return jraph.GraphsTuple(
        n_node=jnp.array([num_atoms], dtype=jnp.int32),
        n_edge=jnp.array([len(senders)], dtype=jnp.int32),
        nodes= jnp.asarray(node_features, dtype=jnp.float32),  # [N, F_node]
        edges=edge_feats,
        senders=senders,
        receivers=receivers,
        globals=jnp.array([netcharge], dtype=jnp.float32),
    )


    

def get_net_charge(mol: Chem.Mol) -> int:
    """
    Get the net charge of a molecule from its SMILES string.

    Args:
        mol : Chem.Mol: The RDKit Mol object of the molecule.

    Returns:
        int: The net charge of the molecule.
    """
    if mol is None:
        raise ValueError("Invalid RDKit Mol object.")
    mol = Chem.AddHs(mol)  # Add hydrogens for accurate charge calculation
    return int(Chem.GetFormalCharge(mol))

def compute_dipole_moment(coords: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """
    Compute the dipole moment vector of a molecule.

    Args:
        coords (np.ndarray): Array of shape (N, 3) representing atomic coordinates.
        charges (np.ndarray): Array of shape (N,) representing atomic charges.

    Returns:
        np.ndarray: Dipole moment vector of shape (3,).
    """
    if coords.shape[0] != charges.shape[0]:
        raise ValueError("Number of coordinates must match number of charges.")
    dipole = np.sum(coords * charges[:, np.newaxis], axis=0)
    return dipole

def compute_pred_netcharge(charges: np.ndarray) -> float:
    """
    Compute the predicted net charge from atomic charges.

    Args:
        charges (np.ndarray): Array of shape (N,) representing atomic charges.
    Returns:
        float: Predicted net charge.
    """
    return float(np.sum(charges))

