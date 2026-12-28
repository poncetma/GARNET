"""2D BIBLIS two-group PWR k-eigenvalue benchmark.

Classic two-dimensional PWR quarter-symmetric core (Nakata & Martin, Nucl.
Sci. Eng. 85, 289-305 (1983)). A 17 x 17 lattice of 23.1226 cm assemblies on
a Cartesian grid; the octagonal core is embedded in the square with the corner
positions excised (vacuum boundary on the core surface). Eight homogenized
two-group compositions (material 3 is the radial reflector); one downscatter,
no upscatter, no fission spectrum in the thermal group.

Geometry and cross sections transcribed from the FEMFFUSION repository
(examples/2D_BIBLIS, https://github.com/Zonni/FEMFFUSION): the composition map
combines that example's Geometry_Matrix (active-cell pattern) with the .xsec
Materials layout, and boundaries are vacuum (FEMFFUSION BC=2). The default
cross sections are the published benchmark specification (Mueller & Weiss
1991); they differ from FEMFFUSION's biblis.xsec in one entry, material 1's
thermal absorption (see SIGMA_A2_MAT1_FEMFFUSION), which build_biblis(...,
xs="femffusion") restores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._arguments import renamed_argument
from ..grid import Grid
from ..materials import Material

ASSEMBLY_PITCH = 23.1226  # cm

# 17 x 17 composition map: digit = material id (1..8), "." = outside the core.
_MAP = [
    "....333333333....",
    "..3334444444333..",
    ".334481111184433.",
    ".344517171715443.",
    "33452828182825433",
    "34818282628281843",
    "34172818281827143",
    "34118281818281143",
    "34171628182617143",
    "34118281818281143",
    "34172818281827143",
    "34818282628281843",
    "33452828182825433",
    ".344517171715443.",
    ".334481111184433.",
    "..3334444444333..",
    "....333333333....",
]

# Two-group data per material, the published specification (E.Z. Mueller &
# Z.J. Weiss, Ann. Nucl. Energy 18 (9), 535-544 (1991)) as tabulated in the
# FEMFFUSION Validation Report (UPV, 2022,
# https://femffusion.webs.upv.es/wp-content/uploads/2022/11/FEMFFUSION_Validation_report.pdf,
# Table 4); transcribed from FEMFFUSION's biblis.xsec, whose entries all agree
# with that Table 4 except material 1's Sigma_a2 (SIGMA_A2_MAT1_FEMFFUSION below):
#   (Sigma_tr1, Sigma_a1, nuSigma_f1, Sigma_1->2, Sigma_tr2, Sigma_a2, nuSigma_f2)
# D_g = 1 / (3 Sigma_tr,g). Material 3 is the non-fissile reflector.
_XS = {
    1: (0.232126276695, 0.0095042, 0.0058708, 0.017754, 0.917010545621, 0.0750580, 0.0960670),
    2: (0.232029328507, 0.0096785, 0.0061908, 0.017621, 0.916758342501, 0.0784360, 0.1035800),
    3: (0.252525252525, 0.0026562, 0.0000000, 0.023106, 1.202501202500, 0.0715960, 0.0000000),
    4: (0.231658442792, 0.0103630, 0.0074527, 0.017101, 0.916254352208, 0.0914080, 0.1323600),
    5: (0.231787311963, 0.0100030, 0.0061908, 0.017290, 0.909504320146, 0.0848280, 0.1035800),
    6: (0.231722859460, 0.0101320, 0.0064285, 0.017192, 0.909504320146, 0.0873140, 0.1091100),
    7: (0.231658442792, 0.0101650, 0.0061908, 0.017125, 0.906043308870, 0.0880240, 0.1035800),
    8: (0.231594061928, 0.0102940, 0.0064285, 0.017027, 0.905797101449, 0.0905100, 0.1091100),
}

# Material-1 thermal absorption: published 0.0750580 cm^-1 (the default, _XS
# above); FEMFFUSION's biblis.xsec carries 0.0750058 (two digits swapped). The
# FEMFFUSION value raises k by +15.3 pcm (GARNET, r = 8 and 16 cells/assembly)
# and accounts for the gap between FEMFFUSION's converged 1.025258
# (K_FEMFFUSION) and the published 1.02511: 1.025258 - 0.000153 = 1.025105.
# build_biblis(xs="femffusion") uses it, to compare like with like against
# FEMFFUSION itself.
SIGMA_A2_MAT1_PUBLISHED = 0.0750580
SIGMA_A2_MAT1_FEMFFUSION = 0.0750058

# Published reference eigenvalue and assembly powers (analytic nodal code PANIC,
# 4 x 4 nodes per assembly; D.L. Vogel 1991), as given by A. Cherezov,
# A. Vasiliev, H. Ferroukhi, "Low precision preconditioning for solving neutron
# diffusion eigenvalue problem by finite element method", Ann. Nucl. Energy 206
# (2024) 110575 (open access, CC BY), Section 3.1.1 (k0 = 1.02511) and Fig. 2
# ("REF" row of each cell; the paper's 5th/7th-9th-order FEM reproduces them to
# <= 0.13 % and k to 1.02511/1.02510, Table 4). Same problem data as Mueller &
# Weiss (1991), i.e. the default _XS. GARNET at r = 32 cells/assembly: +0.54 pcm,
# assembly powers 0.116 % max / 0.055 % RMS.
K_PUBLISHED = 1.02511

# Default reference k, paired with the default (published) data.
K_REFERENCE = K_PUBLISHED

# Converged diffusion eigenvalue with FEMFFUSION's data (xs="femffusion"):
# FEMFFUSION degree-3 finite elements on its own examples/2D_BIBLIS input
# (vacuum, BC=2) at refinements 0/1/2 (1.025346, 1.025279, 1.025263; observed
# order 2.07), Richardson-extrapolated, +-0.5 pcm; degree 4 at refinement 1
# gives 1.025264. See docs/theory/data/biblis_femffusion.json. This was
# K_REFERENCE until 2026-12-04, when the default data moved to the published
# specification. (The 1.0287 carried before that was GARNET's own result at
# 2 cells per assembly, not a published value.)
K_FEMFFUSION = 1.025258

# Octant-symmetric quarter core, [row][col] with [0][0] the central assembly,
# rows/columns running outwards (Fig. 2 positions 1..8); in _MAP coordinates
# QUARTER[i][j] is assembly (8 + i, 8 + j). None = reflector. Normalised to a
# mean of 1 over the 193 fuel assemblies (centre weight 1, axes 2, others 4:
# the weighted mean of these 3-decimal values is 1.00012). The cell colours of
# Fig. 2 reproduce _MAP's compositions in this octant position by position.
ASSEMBLY_POWER_PUBLISHED = (
    (1.091, 1.102, 1.243, 1.221, 1.089, 0.982, 1.095, 1.015),
    (1.102, 1.118, 1.134, 1.224, 1.068, 1.032, 1.072, 0.971),
    (1.243, 1.134, 1.122, 1.105, 1.120, 0.924, 0.931, 0.825),
    (1.221, 1.224, 1.105, 1.161, 1.039, 0.950, 0.765, 0.545),
    (1.089, 1.068, 1.120, 1.039, 1.123, 0.993, 0.874, None),
    (0.982, 1.032, 0.924, 0.950, 0.993, 1.200, 0.684, None),
    (1.095, 1.072, 0.931, 0.765, 0.874, 0.684, None, None),
    (1.015, 0.971, 0.825, 0.545, None, None, None, None),
)


def assembly_power_published() -> np.ndarray:
    """ASSEMBLY_POWER_PUBLISHED unfolded to the full 17 x 17 _MAP layout (NaN off-fuel)."""
    q = np.array([[np.nan if v is None else v for v in row]
                  for row in ASSEMBLY_POWER_PUBLISHED], dtype=float)
    idx = np.abs(np.arange(-7, 8))                  # fuel spans _MAP rows/cols 1..15
    full = np.full((17, 17), np.nan)
    full[1:16, 1:16] = q[np.ix_(idx, idx)]
    return full


def _material(mid: int, xs=None) -> Material:
    tr1, a1, nsf1, s12, tr2, a2, nsf2 = _XS[mid] if xs is None else xs[mid]
    return Material(
        name=f"biblis-{mid}",
        diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
        sigma_a=[a1, a2],
        nu_sigma_f=[nsf1, nsf2],
        sigma_s=[[0.0, s12], [0.0, 0.0]],
        chi=[1.0, 0.0],
    )


@dataclass
class BiblisProblem:
    grid: Grid
    materials: list
    material_map: np.ndarray
    active: np.ndarray
    bc: object
    mask_bc: object


@renamed_argument("cells_per_assembly")
def build_biblis(refine: int = 1, xs: str = "published") -> BiblisProblem:
    """Assemble the 2D BIBLIS core.

    refine : cells per assembly side; each 23.1226 cm assembly is split into
    r x r cells (base lattice 17 x 17).
    xs : "published" (default) is the benchmark specification, _XS (pairs with
    K_PUBLISHED = K_REFERENCE and ASSEMBLY_POWER_PUBLISHED); "femffusion" is
    FEMFFUSION's biblis.xsec, i.e. material 1's thermal absorption replaced by
    SIGMA_A2_MAT1_FEMFFUSION (pairs with K_FEMFFUSION).
    """
    if xs not in ("published", "femffusion"):
        raise ValueError(f"xs must be 'published' or 'femffusion', not {xs!r}")
    table = dict(_XS)
    if xs == "femffusion":
        tr1, a1, nsf1, s12, tr2, _, nsf2 = _XS[1]
        table[1] = (tr1, a1, nsf1, s12, tr2, SIGMA_A2_MAT1_FEMFFUSION, nsf2)
    r = refine
    base = np.array([[0 if ch == "." else int(ch) for ch in row] for row in _MAP],
                    dtype=np.int64)
    if base.shape != (17, 17):
        raise ValueError("BIBLIS map must be 17 x 17")
    comp = np.kron(base, np.ones((r, r), dtype=np.int64))  # 17r x 17r
    mmap = comp[:, :, None]                                 # 0 = void, 1..8 = material
    active = mmap > 0

    n = 17 * r
    L = 17 * ASSEMBLY_PITCH
    grid = Grid(shape=(n, n, 1), size=(L, L, ASSEMBLY_PITCH))

    # Index 0 is the inert void filler for the excised corners.
    void = Material(name="void", diffusion=[1.0, 1.0], sigma_a=[0.0, 0.0],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0], [0.0, 0.0]])
    materials = [void] + [_material(mid, table) for mid in range(1, 9)]

    # Vacuum on the in-plane (x, y) faces; reflective on z (2D = infinite slab).
    bc = ("vacuum", "vacuum", "reflective")
    return BiblisProblem(grid=grid, materials=materials, material_map=mmap,
                         active=active, bc=bc, mask_bc="vacuum")
