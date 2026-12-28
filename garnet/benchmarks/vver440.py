"""2D VVER-440 hexagonal PWR k-eigenvalue benchmark.

Two-group hexagonal core (Chao & Shatilla, Nucl. Sci. Eng. 121, 210-225
(1995)): 349 fuel assemblies plus a reflector ring, 14.7 cm hex pitch, vacuum
boundary. Eight compositions: 1-3 fuel, 4 the radial reflector (the outer
ring; nuSigma_f = 0), and 5-8 in-core assemblies with nuSigma_f > 0 -- 6/7 are
near-copies of fuel 2/1, 5 the high-absorption control-assembly positions
(centre + six), and 8 a copy of 5 on two of those six, the ones perturbed by
the "ramp_hex" transient (so the static map is 60-degree symmetric only up to
8 -> 5). This is the hexagonal-geometry case: it runs on the
body-fitted triangular lattice (:class:`~garnet.TriGrid`).

Geometry and cross sections transcribed from the FEMFFUSION repository
(examples/2D_VVER440); the FEMFFUSION row-staggered map is converted to axial
coordinates by `offset_to_axial`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..hexraster import rasterize_hex_sites
from ..materials import Kinetics, Material
from ..tri import TriGrid

HEX_PITCH = 14.7  # cm, flat-to-flat / centre-to-centre
VVER_KINETICS = Kinetics(velocities=[1.25e7, 2.5e5], beta=[0.0065], decay=[0.07841])

# FEMFFUSION 2D diffusion reference eigenvalue for this core: the mesh- and
# degree-converged value of FEMFFUSION's own examples/2D_VVER440 input.
#
# Provenance: FEMFFUSION commit 1611f90fb14f0f1c0119f327234bfefba015e806
# (2025-07-28; deal.II 9.5.2, PETSc 3.19.6, SLEPc 3.19.2), run on merlin7
# (cn011) on 2026-12-04 (V&V requests 0049/0051, tools/
# femffusion_reference_ladders.py vver440; outputs in
# results/femffusion-refs/out/vver440/). Input 2D_VVER440_FE3.prm on
# VVER440.msh (1263 quadrilaterals, 3 per assembly), vacuum BC, with FE degree
# and N_Refinements varied and EPS_Tolerance 1e-8 (FEMFFUSION_LADDER below;
# FEMFFUSION prints k with 7 significant digits, 0.1 pcm). Six independent
# (degree, refinement) pairs agree on 1.003441, so the reference is converged
# to the printed digit (+-0.05 pcm).
K_REFERENCE = 1.003441

# FEMFFUSION ladder behind K_REFERENCE: (FE degree, N_Refinements, cells, DoFs, k).
FEMFFUSION_LADDER = (
    (3, 0, 1263, 23186, 1.003492),
    (3, 1, 5052, 91838, 1.003443),
    (3, 2, 20208, 365546, 1.003441),
    (3, 3, 80832, 1458578, 1.003441),
    (4, 0, 1263, 41018, 1.003444),
    (4, 1, 5052, 162866, 1.003441),
    (4, 2, 20208, 649058, 1.003441),
    (5, 0, 1263, 63902, 1.003441),
    (5, 1, 5052, 254102, 1.003441),
)

# The value this module used until 2026-12-04 (first repository commit c3b3733,
# labelled "FEMFFUSION FE3 diffusion"): the shipped 2D_VVER440_FE3.prm as is
# (FE degree 3, no refinement, EPS_Tolerance 5e-4) prints 1.003495 in the run
# above, so it is that single unrefined FE3 solve, 4.9 pcm above the converged
# K_REFERENCE (5.4 pcm for the unrounded 1.003495). Kept for comparisons only.
K_FE3_R0 = 1.00349

# The PARCS deck in the same FEMFFUSION folder is a different model (other
# cross sections, albedo 0.5; k = 1.009703 in its stored output) and is no
# check of the default model. It is the ORIGINAL Chao & Shatilla problem, which
# is available below as build_vver440(xs="chao-shatilla") with a published
# reference (2026-12-07): F. Fayez, PhD thesis, Universitat Politecnica de
# Valencia (riunet 10251/65353), section 2.3.6, Table 2.15 (cross sections),
# Fig. 2.14 (map), Table 2.16 (k), Fig. 2.15 (assembly powers of a 1/12 sector,
# FEM p = 6 and the Chao & Shatilla reference [74]). Same 349 + reflector map
# as the default model (FEMFFUSION's 6/7/8 are near-copies of 2/1/5), but the
# five original compositions: control assemblies without fission (thesis
# material 4) and slightly different fuel and reflector data; k = 1.00970
# (reference [74]; Fayez FEM p = 4-6: 1.00971; PARCS 1.009703), 627 pcm above
# the default model's 1.003441.

# Row-staggered (offset) assembly map; "." is outside the core.
_OFFSET = [
    "44444.................", "4443333444............", "4433332333344.........",
    "43633722733634........", "44333121212133344.....", "433312121121213334....",
    "4337218216125127334...", "43221221211212212234..", "433221121222121122334.",
    "43711612611621611734..", "433221121222121122334.", "4331122212112122211334",
    "463281162151261152364.", "4331122212112122211334", "433221121222121122334.",
    "43711612611621611734..", "433221121222121122334.", "43221221211212212234..",
    "4337215216125127334...", "433312121121213334....", "44333121212133344.....",
    "43633722733634........", "4433332333344.........", "4443333444............",
    "44444.................",
]

# (Sigma_tr1, Sigma_a1, nuSigma_f1, Sigma_1->2, Sigma_tr2, Sigma_a2, nuSigma_f2)
_XS = {
    1: (2.47545e-1, 0.008312, 0.004413, 0.016976, 9.00718e-1, 0.064282, 0.072784),
    2: (2.49179e-1, 0.008745, 0.005491, 0.016000, 9.07249e-1, 0.079145, 0.104256),
    3: (2.50201e-1, 0.009411, 0.006990, 0.014974, 9.17841e-1, 0.099536, 0.147261),
    4: (2.30279e-1, 0.000933, 0.000000, 0.032215, 1.324111e0, 0.033037, 0.000000),
    5: (2.70626e-1, 0.012120, 0.001345, 0.020782, 1.388732e0, 0.118846, 0.027352),
    6: (2.491789e-1, 0.008747, 0.005492, 0.015996, 9.070813e-1, 0.079153, 0.104316),
    7: (2.475442e-1, 0.008317, 0.004416, 0.016968, 9.00470e-1, 0.064282, 0.072846),
    8: (2.706419e-1, 0.012123, 0.001342, 0.020785, 1.389224e0, 0.118870, 0.027299),
}


# --- the original Chao & Shatilla problem (xs="chao-shatilla") ---------------
# Fayez thesis Table 2.15 (thesis material numbering):
# (D1, D2, Sigma_a1, Sigma_a2, Sigma_1->2, nuSigma_f1, nuSigma_f2, Sigma_f1, Sigma_f2)
XS_CHAO_SHATILLA = {
    1: (1.34660, 0.37169, 8.3620e-3, 6.4277e-2, 1.6893e-2, 4.4488e-3, 7.3753e-2, 2.21676e-3, 3.94368e-2),
    2: (1.33770, 0.36918, 8.7970e-3, 7.9361e-2, 1.5912e-2, 5.5337e-3, 1.0581e-1, 2.792120e-3, 5.657200e-2),
    3: (1.33220, 0.36502, 9.46200e-3, 1.00100e-1, 1.4888e-2, 7.0391e-3, 1.4964e-1, 3.590680e-3, 8.000000e-2),
    4: (1.19530, 0.19313, 1.33720e-2, 1.34980e-1, 2.2264e-2, 0.0, 0.0, 0.0, 0.0),        # control
    5: (1.44850, 0.25176, 9.2200e-4, 3.2839e-2, 3.2262e-2, 0.0, 0.0, 0.0, 0.0),         # reflector
}
# map id (FEMFFUSION numbering of _OFFSET) -> thesis material
MAP_TO_CHAO_SHATILLA = {1: 1, 2: 2, 3: 3, 4: 5, 5: 4, 6: 2, 7: 1, 8: 4}
K_CHAO_SHATILLA = 1.00970          # reference [74] of the thesis (5 digits)
K_CHAO_SHATILLA_FAYEZ = 1.00971    # Fayez h-p FEM, p = 4, 5 (Table 2.16)

# Fayez Fig. 2.15: assembly powers of the 1/12 sector between a row through the
# core centre and the 30-degree line, rows bottom-up, each entry (thesis
# material, Fayez FEM p = 6, Chao & Shatilla reference); ``None`` marks the
# reflector hexes of the figure. Normalized to mean 1 over the fissile
# assemblies (thesis materials 1-3; checked: including the control positions
# in the mean does not reproduce the figure). Entry j of row r is the site
# (R0 + r, C0 + r + j) from the centre (R0, C0) (chao_shatilla_sector_sites);
# with MAP_TO_CHAO_SHATILLA every entry has the map's material, in all 12
# symmetric images of the sector. Read from the figure (vector glyphs, no text
# layer), 4 decimals; the two columns differ by up to 0.22 % (the reference is
# a nodal ANC-H solution, the FEM is converged).
CHAO_SHATILLA_SECTOR_POWER = (
    ((4, 0.0, 0.0), (1, .5226, .5221), (2, .8694, .8700), (2, .9420, .9425), (1, .7188, .7178),
     (1, .5850, .5842), (4, 0.0, 0.0), (2, .9637, .9639), (3, 1.5064, 1.5076), (2, .9932, .9928), None),
    ((2, .8303, .8309), (1, .7343, .7333), (2, .9425, .9430), (2, .8860, .8864), (2, .7781, .7783),
     (1, .7115, .7104), (1, .9483, .9462), (3, 1.4212, 1.4220), (3, .8789, .8803), None),
    ((2, .9517, .9523), (1, .7482, .7472), (1, .7492, .7481), (2, 1.0185, 1.0188), (2, 1.1867, 1.1869),
     (3, 1.5182, 1.5193), (3, 1.1258, 1.1271), None),
    ((2, .9769, .9775), (1, .8416, .8405), (1, .9484, .9469), (1, 1.0093, 1.0071), (3, 1.3049, 1.3061), None),
    ((2, 1.2051, 1.2053), (2, 1.2983, 1.2981), (3, 1.4200, 1.4210), (3, .8860, .8873), None),
    ((2, 1.1990, 1.1983), (3, 1.0119, 1.0130), None),
)


def chao_shatilla_sector_sites():
    """[(site (R, C), (thesis material, Fayez p=6 power, reference power))] for the
    fuel and control entries of CHAO_SHATILLA_SECTOR_POWER, in figure order."""
    from ..hexraster import hex_site_xy

    sites = _hex_sites()
    xy = {rc: np.array(hex_site_xy(*rc, 1.0)) for rc in sites}
    c = np.mean(list(xy.values()), axis=0)
    R0, C0 = min(sites, key=lambda rc: float(np.linalg.norm(xy[rc] - c)))
    return [((R0 + r, C0 + r + j), e) for r, row in enumerate(CHAO_SHATILLA_SECTOR_POWER)
            for j, e in enumerate(row) if e is not None]


def vver440_assembly_powers(problem, flux, refine: int, weight: str = "kappa_fission"):
    """{site (R, C): power} of every fissile assembly, normalized to mean 1 over
    the fissile assemblies, from a TriDiffusionEigenSolver flux of
    ``build_vver440(refine, ...)``. weight: "kappa_fission" (Sigma_f, the
    published power of the chao-shatilla data) or "nu_sigma_f"."""
    from ..hexraster import cell_sites

    w = np.stack([np.asarray(getattr(m, weight)) if getattr(m, weight, None) is not None
                  else np.zeros(2) for m in problem.materials])
    dens = np.einsum("g...,...g->...", np.asarray(flux), w[problem.material_map])
    if dens.ndim == 4:
        dens = dens[..., 0]
    raster = rasterize_hex_sites(_hex_sites(), HEX_PITCH, refine)
    if raster.material_map.shape != problem.material_map.shape:
        raise ValueError("refine does not match the problem's raster")
    Rs, Cs = cell_sites(raster, HEX_PITCH)
    inside = problem.material_map > 0
    nsite = {}
    for R, C, d in zip(Rs[inside], Cs[inside], dens[inside]):
        acc = nsite.setdefault((int(R), int(C)), [0.0, 0])
        acc[0] += float(d)
        acc[1] += 1
    fissile = {mid for mid in range(1, 9)
               if np.asarray(problem.materials[mid].nu_sigma_f).sum() > 0}
    sites = _hex_sites()
    ap = {rc: v[0] / v[1] for rc, v in nsite.items() if sites.get(rc) in fissile}
    mean = float(np.mean(list(ap.values())))
    return {rc: v / mean for rc, v in ap.items()}


def _material_chao_shatilla(mid: int) -> Material:
    d1, d2, a1, a2, s12, n1, n2, f1, f2 = XS_CHAO_SHATILLA[MAP_TO_CHAO_SHATILLA[mid]]
    return Material(name=f"vver-cs-{MAP_TO_CHAO_SHATILLA[mid]}", diffusion=[d1, d2],
                    sigma_a=[a1, a2], nu_sigma_f=[n1, n2], sigma_s=[[0.0, s12], [0.0, 0.0]],
                    chi=[1.0, 0.0], kappa_fission=[f1, f2])


def _material(mid: int) -> Material:
    tr1, a1, nsf1, s12, tr2, a2, nsf2 = _XS[mid]
    return Material(
        name=f"vver-{mid}",
        diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
        sigma_a=[a1, a2], nu_sigma_f=[nsf1, nsf2],
        sigma_s=[[0.0, s12], [0.0, 0.0]], chi=[1.0, 0.0],
    )


def _material8_ramp(sigma_a2_thermal: float) -> Material:
    """Material 8 (perturbed control-assembly copy of 5) with a new thermal absorption."""
    tr1, a1, nsf1, s12, tr2, _, nsf2 = _XS[8]
    return Material(
        name=f"vver-8 (Sa2={sigma_a2_thermal:.6f})",
        diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
        sigma_a=[a1, sigma_a2_thermal], nu_sigma_f=[nsf1, nsf2],
        sigma_s=[[0.0, s12], [0.0, 0.0]], chi=[1.0, 0.0])


def _ramp_hex_sigma_a2(t: float) -> float:
    """FEMFFUSION 'Ramp_hex': material-8 thermal Sigma_a ramps 0.118870 -> 0.016917
    over t in [0, 1] s, then back to 0.118870 over [1, 2] s (constant afterwards)."""
    hi, lo = 0.118870, 0.016917
    if t <= 1.0:
        return hi * (1.0 - t) + lo * t
    if t < 2.0:
        return hi * (t - 1.0) + lo * (2.0 - t)
    return hi


# Bulk +0.1$ insertion: material 1 (102 assemblies, spread across the core)
# thermal Sigma_a scaled by (1 - 0.0035); a distributed, well-resolved
# perturbation far below prompt-critical (FEMFFUSION Ramp, Slope=-3.5, Cut=1 ms).
_BULK_FRACTION = 0.0035


def _bulk_factor(t: float) -> float:
    return 1.0 + (-3.5) * min(t, 0.001)         # -> 1 - 0.0035 for t >= 1 ms


def _material1_bulk(factor: float) -> Material:
    tr1, a1, nsf1, s12, tr2, a2, nsf2 = _XS[1]
    return Material(
        name=f"vver-1 (Sa2 x{factor:.5f})",
        diffusion=[1.0 / (3.0 * tr1), 1.0 / (3.0 * tr2)],
        sigma_a=[a1, a2 * factor], nu_sigma_f=[nsf1, nsf2],
        sigma_s=[[0.0, s12], [0.0, 0.0]], chi=[1.0, 0.0])


def _hex_sites() -> dict:
    """Assembly map as {(R, C) axial site: material id}.

    Site (R, C) sits at x = C + R/2 pitches (hexraster.hex_site_xy), so each
    .xsec row is centred on a common x AND counter-sheared by -R/2, making the
    core a true hexagon (not the sheared parallelogram of naive placement).
    The centring is done in half-pitch units so it is exact: row r of n sites
    is centred when 2*C0 = 2*X0 - r - (n - 1), which the map's stagger keeps
    even on every row. (Rounding each row separately with // shifted every
    odd row a full pitch and broke the hexagon.)
    """
    raw = []
    for row in _OFFSET:
        vals = [0 if ch == "." else int(ch) for ch in row]
        nz = [i for i, v in enumerate(vals) if v > 0]
        raw.append([vals[i] for i in range(nz[0], nz[-1] + 1)])
    x0_2 = max(r + len(rowvals) - 1 for r, rowvals in enumerate(raw))  # 2*X0, C >= 0
    sites = {}
    for r, rowvals in enumerate(raw):
        start2 = x0_2 - r - (len(rowvals) - 1)
        if start2 % 2:
            raise ValueError(f"VVER-440 map row {r} cannot be centred on the lattice")
        for c, mid in enumerate(rowvals):
            if mid > 0:
                sites[(r, start2 // 2 + c)] = mid
    return sites


@dataclass
class Vver440Problem:
    grid: TriGrid
    materials: list
    material_map: np.ndarray
    active: np.ndarray
    mask_bc: object
    kinetics: object = None
    problem_at: object = None  # callable t -> (materials, material_map)

    def to_model(self):
        """The time-zero core as a :class:`~garnet.TriReactor`; pass
        ``at=problem.problem_at`` to its ``transient()`` for the perturbation."""
        from ..model import TriReactor
        return TriReactor(self.grid, self.materials, self.material_map, active=self.active,
                          mask_bc=self.mask_bc, kinetics=self.kinetics, name="VVER-440")


def build_vver440(refine: int = 1, perturbation: str = "none",
                  xs: str = "femffusion") -> Vver440Problem:
    """Assemble the 2D VVER-440 core on a body-fitted triangular mesh.

    refine       : triangular refinement; each assembly is split into 6 r^2
                   triangles (r=1 already gives the correct hexagonal geometry).
    perturbation : "none" (static k), "ramp_hex" (material-8 thermal ramp), or
                   "bulk" (distributed +0.1$ step on material 1).
    xs           : "femffusion" (default; FEMFFUSION's examples/2D_VVER440 data,
                   reference K_REFERENCE) or "chao-shatilla" (the original
                   problem, Fayez thesis Table 2.15; references K_CHAO_SHATILLA
                   and CHAO_SHATILLA_SECTOR_POWER; static only). The
                   chao-shatilla materials carry kappa_fission = Sigma_f, the
                   power weighting of the published map.

    Use with TriDiffusionEigenSolver, or TransientSolver(..., group_operator=
    TriGroupOperator, eig_solver=TriDiffusionEigenSolver).
    """
    raster = rasterize_hex_sites(_hex_sites(), HEX_PITCH, refine)
    mmap, side = raster.material_map, raster.side
    active = mmap > 0
    grid = TriGrid(shape=mmap.shape, side=side)
    void = Material(name="void", diffusion=[1.0, 1.0], sigma_a=[0.0, 0.0],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0], [0.0, 0.0]])
    if xs == "femffusion":
        materials = [void] + [_material(mid) for mid in range(1, 9)]
    elif xs == "chao-shatilla":
        if perturbation != "none":
            raise ValueError("the chao-shatilla data have no transient perturbation")
        materials = [void] + [_material_chao_shatilla(mid) for mid in range(1, 9)]
    else:
        raise ValueError(f"xs must be 'femffusion' or 'chao-shatilla', got {xs!r}")

    problem_at = None
    if perturbation != "none":
        cache: dict[float, list] = {}
        if perturbation == "ramp_hex":
            key_fn, swap = (lambda t: round(_ramp_hex_sigma_a2(t), 9),
                            lambda key: ("m8", _material8_ramp(key)))
        elif perturbation == "bulk":
            key_fn, swap = (lambda t: round(_bulk_factor(t), 9),
                            lambda key: ("m1", _material1_bulk(key)))
        else:
            raise ValueError(f"unknown perturbation {perturbation!r}")

        def problem_at(t: float):
            key = key_fn(t)
            if key not in cache:
                mats = list(materials)
                which, m = swap(key)
                mats[8 if which == "m8" else 1] = m
                cache[key] = mats
            return cache[key], mmap

    return Vver440Problem(grid=grid, materials=materials, material_map=mmap,
                          active=active, mask_bc="vacuum",
                          kinetics=VVER_KINETICS, problem_at=problem_at)


def build_vver440_msh(msh_path):
    """Read the FEMFFUSION VVER-440 Gmsh mesh and assign materials by the .xsec
    reading order (each assembly's 3 quads share a tag = its 1-based index).

    Returns (mesh, materials, cell_material, alpha_boundary) for
    UnstructuredDiffusionSolver. `msh_path` is examples/2D_VVER440/VVER440.msh
    in a FEMFFUSION checkout.
    """
    from ..mesh import read_gmsh
    mesh = read_gmsh(msh_path)
    void = Material(name="void", diffusion=[1.0, 1.0], sigma_a=[0.0, 0.0],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0], [0.0, 0.0]])
    materials = [void] + [_material(mid) for mid in range(1, 9)]
    # material id per assembly, in reading order (assembly tag k -> _MATSEQ[k-1])
    cell_material = np.array([_MATSEQ[t - 1] for t in mesh.cell_tag])
    return mesh, materials, cell_material, 0.5


# Assembly materials in .xsec reading order (row by row), for the .msh loader.
_MATSEQ = [int(c) for row in _OFFSET for c in row if c != "."]
