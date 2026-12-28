"""Hexagonal-lattice index helpers: the axial-coordinate grid and the
conversion of row-staggered (offset) maps to it.

Cells are stored on an (rows, cols, nz) array in axial coordinates: the six
in-plane neighbours of (r, c) are (r, c+-1), (r+-1, c) and (r+1, c-1) /
(r-1, c+1). FEMFFUSION-style offset (row-staggered) maps convert in with
`offset_to_axial`.

No solver takes a :class:`HexGrid`: the one-cell-per-hexagon diffusion solver
was removed on 2026-12-28. Hexagonal cores are solved on the triangular
lattice (:class:`~garnet.tri.TriGrid`, :class:`~garnet.HexLattice`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np



@dataclass(frozen=True)
class HexGrid:
    """Axial-coordinate hex lattice: shape (rows, cols, nz), flat-to-flat pitch."""

    shape: tuple
    pitch: float           # flat-to-flat = centre-to-centre spacing, cm
    height: float = 1.0    # total z extent, cm

    def __post_init__(self):
        if len(self.shape) != 3:
            raise ValueError("hex shape must be (rows, cols, nz)")
        if self.pitch <= 0 or self.height <= 0:
            raise ValueError("pitch and height must be positive")

    @property
    def n_cells(self) -> int:
        r, c, z = self.shape
        return r * c * z

    @property
    def dz(self) -> float:
        return self.height / self.shape[2]

    @property
    def cell_volume(self) -> float:
        return (math.sqrt(3.0) / 2.0) * self.pitch**2 * self.dz


def offset_to_axial(offset_map: np.ndarray) -> np.ndarray:
    """Convert a row-staggered (odd rows shifted right) offset map to axial.

    Cell (r, c) moves to axial column c - r//2; the array is widened and padded
    with 0 (void) so every cell keeps six well-defined neighbour slots.
    """
    offset_map = np.asarray(offset_map)
    nrow, ncol = offset_map.shape
    shift = (nrow - 1) // 2
    out = np.zeros((nrow, ncol + shift), dtype=offset_map.dtype)
    for r in range(nrow):
        s = shift - r // 2
        out[r, s:s + ncol] = offset_map[r]
    return out
