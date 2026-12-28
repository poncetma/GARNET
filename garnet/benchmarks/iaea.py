"""3D IAEA PWR k-eigenvalue benchmark.

The classic IAEA-3D two-group benchmark (Benchmark Problem Book, ANL-7416
Suppl. 2, 1977): a 17 x 17 x 19 Cartesian lattice of 20 cm nodes (340 x 340 x
380 cm), octagonal core embedded in the square with excised corners. Five
homogenized two-group compositions: radial/axial reflector (1), rodded
reflector (2), exterior fuel (3), interior fuel (4) and rodded fuel (5). The
control rods are partially inserted, so the upper axial region differs from the
core. Boundaries are an albedo condition (FEMFFUSION BC=3, factor 0.4695) on
all faces.

Geometry and cross sections transcribed from the FEMFFUSION repository
(examples/3D_IAEA, https://github.com/Zonni/FEMFFUSION): the per-plane maps use
that example's Geometry_Points row ranges, and the boundary uses its
Albedo_Factors.

One difference from FEMFFUSION's input (since 2026-12-16, code review of
2026-12-15): the top reflector's rodded-reflector node (material 2) of row 4
sits at column 12, above the full-length rod at (4, 12), and not at column 11
as in FEMFFUSION's map, where it is above unrodded interior fuel and leaves the
rod at (4, 12) without rodded reflector. Every other plane of the problem, and
the other twelve rods of the top plane, are symmetric under the eight
symmetries of the square (mirror rows, mirror columns, transpose); the
FEMFFUSION node breaks that symmetry alone. The evidence is this internal
consistency (the 13 rods of ``core_rodded`` against the 13 rodded-reflector
nodes above them), not a reading of the benchmark book's figure.
``build_iaea(layout="femffusion")`` restores FEMFFUSION's map, for
like-with-like comparisons with FEMFFUSION's results (its FE3 reference
below and vv/verification/code-to-code/garnet-vs-femffusion).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._arguments import renamed_argument
from ..grid import Grid
from ..materials import Material

NODE_PITCH = 20.0     # cm
ALBEDO = 0.4695       # FEMFFUSION Albedo_Factors (both groups)

# Four distinct axial planes; "." is outside the octagonal core.
_PLANES = {
    "reflector": [
        ".....1111111.....", "...11111111111...", "..1111111111111..",
        ".111111111111111.", ".111111111111111.", "11111111111111111",
        "11111111111111111", "11111111111111111", "11111111111111111",
        "11111111111111111", "11111111111111111", "11111111111111111",
        ".111111111111111.", ".111111111111111.", "..1111111111111..",
        "...11111111111...", ".....1111111.....",
    ],
    "core": [
        ".....1111111.....", "...11133333111...", "..1133344433311..",
        ".113344444443311.", ".133544454445331.", "11344444444444311",
        "13344444444444331", "13444444444444431", "13445444544454431",
        "13444444444444431", "13344444444444331", "11344444444444311",
        ".133544454445331.", ".113344444443311.", "..1133344433311..",
        "...11133333111...", ".....1111111.....",
    ],
    "core_rodded": [
        ".....1111111.....", "...11133333111...", "..1133344433311..",
        ".113344444443311.", ".133544454445331.", "11344444444444311",
        "13344454445444331", "13444444444444431", "13445444544454431",
        "13444444444444431", "13344454445444331", "11344444444444311",
        ".133544454445331.", ".113344444443311.", "..1133344433311..",
        "...11133333111...", ".....1111111.....",
    ],
    "top_rodded": [
        ".....1111111.....", "...11111111111...", "..1111111111111..",
        ".111111111111111.", ".111211121112111.", "11111111111111111",
        "11111121112111111", "11111111111111111", "11112111211121111",
        "11111111111111111", "11111121112111111", "11111111111111111",
        ".111211121112111.", ".111111111111111.", "..1111111111111..",
        "...11111111111...", ".....1111111.....",
    ],
}
# Bottom reflector, 13 core layers, 4 rodded-core layers, top rodded reflector.
_AXIAL = (["reflector"] + ["core"] * 13 + ["core_rodded"] * 4 + ["top_rodded"])

# FEMFFUSION's examples/3D_IAEA puts the top-reflector rod of row 4 at column
# 11 (above unrodded fuel) instead of 12 (above the rod): layout="femffusion".
_TOP_ROD_ROW4 = {"specification": (4, 12), "femffusion": (4, 11)}
LAYOUTS = tuple(_TOP_ROD_ROW4)

# Two-group data per material:
#   (Sigma_tr1, Sigma_a1, nuSigma_f1, Sigma_1->2, Sigma_tr2, Sigma_a2, nuSigma_f2)
_XS = {
    1: (0.166667, 0.000, 0.000, 0.040, 1.111111, 0.010, 0.000),  # reflector
    2: (0.166667, 0.000, 0.000, 0.040, 1.111111, 0.055, 0.000),  # rodded reflector
    3: (0.222222, 0.010, 0.000, 0.020, 0.833333, 0.080, 0.135),  # exterior fuel
    4: (0.222222, 0.010, 0.000, 0.020, 0.833333, 0.085, 0.135),  # interior fuel
    5: (0.222222, 0.010, 0.000, 0.020, 0.833333, 0.130, 0.135),  # rodded fuel
}

# Converged diffusion limit of this exact problem (same data, albedo 0.4695):
# FEMFFUSION FE3 refinements 0/1/2, +-0.1 pcm; the GARNET GH200 mesh ladder
# extrapolates to 1.0290729 +- 0.8 pcm. Stored with the FE3 node-power map in
# vv/verification/code-to-code/garnet-vs-femffusion/data/reference/iaea3d.json.
K_FEMFFUSION_FE3 = 1.0290729

# Published 3D benchmark eigenvalue (IAEA Benchmark Problem 11-A2). It is
# rounded to 1 pcm and is not quite converged: it sits 4.3 pcm below the
# converged limit above. Kept for comparison with the literature only.
K_PUBLISHED = 1.02903

# Reference eigenvalue: the converged limit (decided 2026-12-05), not the
# published value. It and its node map were solved on FEMFFUSION's layout
# (layout="femffusion"). Moving the top-reflector rod to (4, 12) raises
# GARNET's k by +0.007 / +0.013 / +0.016 / +0.019 pcm at 1 / 2 / 3 / 4 cells per
# node (CPU, tol_k 1e-9, 2026-12-16), inside the limit's +-0.1 pcm, so the
# value serves both layouts; the move does not explain the 4.3 pcm to
# K_PUBLISHED. The node powers do move locally: the top core node under
# (4, 11) by 2.1 / 4.7 / 6.3 / 7.1 % at the same meshes (axially integrated
# radial powers by <= 0.09 %), so node-power comparisons with the FE3 map
# belong to layout="femffusion".
K_REFERENCE = K_FEMFFUSION_FE3


def _material(mid: int) -> Material:
    tr1, a1, nsf1, s12, tr2, a2, nsf2 = _XS[mid]
    return Material(
        name=f"iaea-{mid}",
        diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
        sigma_a=[a1, a2],
        nu_sigma_f=[nsf1, nsf2],
        sigma_s=[[0.0, s12], [0.0, 0.0]],
        chi=[1.0, 0.0],
    )


def _plane_array(name: str) -> np.ndarray:
    rows = _PLANES[name]
    return np.array([[0 if ch == "." else int(ch) for ch in row] for row in rows],
                    dtype=np.int64)


@dataclass
class IaeaProblem:
    grid: Grid
    materials: list
    material_map: np.ndarray
    active: np.ndarray
    bc: object
    mask_bc: object


@renamed_argument("cells_per_node")
def build_iaea(refine: int = 1, layout: str = "specification") -> IaeaProblem:
    """Assemble the 3D IAEA core.

    refine : cells per node side; each 20 cm node is split into r x r x r
    cells (base lattice 17 x 17 x 19).
    layout : ``"specification"`` (default since 2026-12-16): the top-reflector
    rod of row 4 above the rod at (4, 12), every plane symmetric;
    ``"femffusion"``: FEMFFUSION's examples/3D_IAEA map, with that node at
    (4, 11), the problem its FE3 reference (``K_FEMFFUSION_FE3``, the node map
    of garnet-vs-femffusion/data/reference/iaea3d.json) was solved on.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    r = refine
    base = np.stack([_plane_array(name) for name in _AXIAL], axis=2)  # 17x17x19
    if base.shape != (17, 17, 19):
        raise ValueError("IAEA map must be 17 x 17 x 19")
    if layout == "femffusion":
        top = _AXIAL.index("top_rodded")
        (i, j), (fi, fj) = _TOP_ROD_ROW4["specification"], _TOP_ROD_ROW4["femffusion"]
        base[i, j, top], base[fi, fj, top] = 1, 2
    vol = np.kron(base, np.ones((r, r, r), dtype=np.int64))
    mmap = vol                                    # 0 = void, 1..5 = material
    active = mmap > 0

    nx, ny, nz = 17 * r, 17 * r, 19 * r
    grid = Grid(shape=(nx, ny, nz),
                size=(17 * NODE_PITCH, 17 * NODE_PITCH, 19 * NODE_PITCH))

    void = Material(name="void", diffusion=[1.0, 1.0], sigma_a=[0.0, 0.0],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0], [0.0, 0.0]])
    materials = [void] + [_material(mid) for mid in range(1, 6)]

    # Albedo boundary (0.4695) on every outer and core-surface face.
    return IaeaProblem(grid=grid, materials=materials, material_map=mmap,
                       active=active, bc=ALBEDO, mask_bc=ALBEDO)
