# jaxmd_backend/neighborlist.py
"""
Cell-list neighbor list for short-range periodic pairwise sums, mimicking how
OpenMM avoids evaluating all N^2 pairs for LJ: bin atoms into
cutoff(+skin)-sized cells, gather each atom's candidates from its 27
neighboring cells (fixed capacity — JAX needs static shapes) into a padded
(N, max_neighbors) array, and rebuild periodically rather than every step (a
skin buffer keeps a stale list valid while atoms drift a little between
rebuilds, same idea as OpenMM's Verlet-list skin).

Purely additive: only consumed by the new NPT/PME periodic pipeline
(energy.py's neighbor-list LJ builder + sampler.py's ExplicitNPTSampler);
the dense O(N^2) GBSA/vacuum/periodic builders and the NVT samplers never
import this module and are untouched.
"""
from __future__ import annotations
from typing import NamedTuple, Tuple
import numpy as np
import jax.numpy as jnp

__all__ = [
    "NeighborList",
    "n_cells_for_box",
    "build_neighbor_list",
    "build_excluded_partner_table",
]


class NeighborList(NamedTuple):
    idx: jnp.ndarray  # (N, max_neighbors) int32, candidate neighbor atom index
    mask: jnp.ndarray  # (N, max_neighbors) bool, True where idx is a genuine neighbor within cutoff+skin (self excluded)


def n_cells_for_box(box, cell_size: float) -> Tuple[int, int, int]:
    """
    Number of cells per axis such that each cell is >= cell_size (pass
    cutoff + skin). At least 3 cells per axis so the 3x3x3 neighbor-cell
    scheme (with periodic wraparound) never double-counts a pair.
    """
    return tuple(max(int(float(L) // cell_size), 3) for L in box)


_OFFSETS = np.array(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int32,
)  # (27, 3)


def build_neighbor_list(
    x: jnp.ndarray,
    box: jnp.ndarray,
    cutoff_nm: float,
    skin_nm: float,
    cell_capacity: int,
    n_cells: Tuple[int, int, int],
) -> NeighborList:
    """
    Rebuild the neighbor list from scratch for the current positions/box.

    `n_cells` must stay fixed across a whole simulation run (pick once from
    the reference box via n_cells_for_box(box, cutoff_nm+skin_nm)) so array
    shapes stay static for jax.jit; as the box fluctuates slightly under NPT,
    actual cell size = box/n_cells drifts too, which is fine as long as it
    doesn't drop below cutoff+skin (true for the small volume moves a
    barostat makes near equilibrium — not re-checked here).

    `cell_capacity` is the max atoms tolerated per cell; if exceeded, excess
    atoms silently overwrite the table's last slot for that cell rather than
    raising (pick generously — same tradeoff any fixed-capacity JAX neighbor
    list, e.g. jax_md's, has to make).
    """
    N = x.shape[0]
    nx, ny, nz = n_cells
    n_cells_total = nx * ny * nz
    list_cutoff = cutoff_nm + skin_nm

    frac = (x / box) % 1.0
    cx = jnp.clip(jnp.floor(frac[:, 0] * nx).astype(jnp.int32), 0, nx - 1)
    cy = jnp.clip(jnp.floor(frac[:, 1] * ny).astype(jnp.int32), 0, ny - 1)
    cz = jnp.clip(jnp.floor(frac[:, 2] * nz).astype(jnp.int32), 0, nz - 1)
    flat_cell = (cx * ny + cy) * nz + cz  # (N,)

    # bucket atoms into a (n_cells_total, cell_capacity) table via
    # sort-by-cell + rank-within-cell (no python-level loops, static shapes)
    order = jnp.argsort(flat_cell)
    sorted_cell = flat_cell[order]
    first_occurrence = jnp.searchsorted(sorted_cell, sorted_cell, side="left")
    rank = jnp.arange(N) - first_occurrence
    slot = jnp.minimum(rank, cell_capacity - 1)

    table = jnp.full((n_cells_total, cell_capacity), -1, dtype=jnp.int32)
    table = table.at[sorted_cell, slot].set(order)

    ix_grid, iy_grid, iz_grid = jnp.meshgrid(
        jnp.arange(nx), jnp.arange(ny), jnp.arange(nz), indexing="ij"
    )
    ix_grid, iy_grid, iz_grid = ix_grid.reshape(-1), iy_grid.reshape(-1), iz_grid.reshape(-1)

    offsets = jnp.asarray(_OFFSETS)
    nbx = (ix_grid[:, None] + offsets[None, :, 0]) % nx  # (n_cells_total, 27)
    nby = (iy_grid[:, None] + offsets[None, :, 1]) % ny
    nbz = (iz_grid[:, None] + offsets[None, :, 2]) % nz
    neighbor_cell_flat = (nbx * ny + nby) * nz + nbz  # (n_cells_total, 27)

    candidates_per_cell = table[neighbor_cell_flat]  # (n_cells_total, 27, cell_capacity)
    candidates_per_cell = candidates_per_cell.reshape(n_cells_total, 27 * cell_capacity)
    candidates = candidates_per_cell[flat_cell]  # (N, 27*cell_capacity)

    valid = (candidates >= 0) & (candidates != jnp.arange(N)[:, None])

    safe_idx = jnp.where(valid, candidates, 0)
    disp = x[:, None, :] - x[safe_idx]
    disp = disp - box * jnp.round(disp / box)
    r2 = jnp.sum(disp * disp, axis=-1)
    within = valid & (r2 < list_cutoff * list_cutoff)

    return NeighborList(idx=candidates.astype(jnp.int32), mask=within)


def build_excluded_partner_table(ex_pairs, N: int) -> np.ndarray:
    """
    (N, max_excl) int32 table of each atom's excluded/exception partner atom
    indices (-1 padded); max_excl is however many any single atom actually
    has (small in practice: bonded 1-2/1-3/1-4 neighbors). Built once, at
    builder-construction time, from the static topology (ex_pairs never
    changes when only charges are updated) — O(N*max_excl) memory rather
    than the O(N^2) a dense per-pair exclusion mask would cost.
    """
    ex_pairs = np.asarray(ex_pairs)
    partners = [[] for _ in range(N)]
    for i, j in ex_pairs:
        partners[int(i)].append(int(j))
        partners[int(j)].append(int(i))
    max_excl = max((len(p) for p in partners), default=0)
    max_excl = max(max_excl, 1)
    table = np.full((N, max_excl), -1, dtype=np.int32)
    for i, plist in enumerate(partners):
        table[i, : len(plist)] = plist
    return table


if __name__ == "__main__":
    ...
