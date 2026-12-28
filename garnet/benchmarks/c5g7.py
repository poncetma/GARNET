"""OECD/NEA C5G7 MOX benchmark (2D), NEA/NSC/DOC(2001)4.

Quarter core, 7 energy groups: a 2x2 checkerboard of UO2 and MOX 17x17 fuel
assemblies against the two reflective symmetry planes, surrounded by a
21.42 cm water reflector, vacuum on the outer boundary.

C5G7 is specified as a *transport* benchmark with explicit cylindrical fuel
pins. For a Cartesian diffusion solver we apply the standard first-order
treatment: each 1.26 cm pin cell is homogenized by volume-weighting the pin
and moderator cross sections (fuel volume is conserved exactly and the
quarter-core symmetry is preserved). Heterogeneity remains at the pin-cell
level: six distinct homogenized pin types plus the pure water reflector. The
outer vacuum boundary is modeled as zero flux by default, which is accurate
here because a full assembly-width of water separates it from the fuel: it is
within 1.4 pcm of the vacuum condition (``outer_bc="vacuum"``) for every
SPN/SDPN order (vv/validation/carreno2024-sdpn).

Expect k_eff within a few hundred pcm of the transport reference — the
residual is the physics gap (diffusion + volume homogenization vs. transport),
not solver error; the solver's own discretization converges with refine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._arguments import renamed_argument
from ..grid import Grid
from ..materials import Material
from ._c5g7_data import C5G7_XS

# MCNP transport reference for the 2D configuration (benchmark report).
K_REFERENCE_2D = 1.18655

PIN_PITCH = 1.26          # cm
PIN_RADIUS = 0.54         # cm
N_PIN = 17                # pins per assembly side
ASSEMBLY_PITCH = N_PIN * PIN_PITCH  # 21.42 cm
FUEL_FRACTION = np.pi * PIN_RADIUS**2 / PIN_PITCH**2

# 17x17 assembly maps (from the benchmark spec, transcribed via OpenMOC's
# sample-input/benchmarks/c5g7/lattices.py). G = guide tube, F = fission
# chamber; U = UO2; m/o/x = 4.3% / 7.0% / 8.7% MOX.
UO2_LATTICE = [
    "UUUUUUUUUUUUUUUUU",
    "UUUUUUUUUUUUUUUUU",
    "UUUUUGUUGUUGUUUUU",
    "UUUGUUUUUUUUUGUUU",
    "UUUUUUUUUUUUUUUUU",
    "UUGUUGUUGUUGUUGUU",
    "UUUUUUUUUUUUUUUUU",
    "UUUUUUUUUUUUUUUUU",
    "UUGUUGUUFUUGUUGUU",
    "UUUUUUUUUUUUUUUUU",
    "UUUUUUUUUUUUUUUUU",
    "UUGUUGUUGUUGUUGUU",
    "UUUUUUUUUUUUUUUUU",
    "UUUGUUUUUUUUUGUUU",
    "UUUUUGUUGUUGUUUUU",
    "UUUUUUUUUUUUUUUUU",
    "UUUUUUUUUUUUUUUUU",
]
MOX_LATTICE = [
    "mmmmmmmmmmmmmmmmm",
    "mooooooooooooooom",
    "mooooGooGooGoooom",
    "mooGoxxxxxxxoGoom",
    "moooxxxxxxxxxooom",
    "moGxxGxxGxxGxxGom",
    "mooxxxxxxxxxxxoom",
    "mooxxxxxxxxxxxoom",
    "moGxxGxxFxxGxxGom",
    "mooxxxxxxxxxxxoom",
    "mooxxxxxxxxxxxoom",
    "moGxxGxxGxxGxxGom",
    "moooxxxxxxxxxooom",
    "mooGoxxxxxxxoGoom",
    "mooooGooGooGoooom",
    "mooooooooooooooom",
    "mmmmmmmmmmmmmmmmm",
]
# Quarter core, row 0 against one symmetry plane, column 0 against the other.
CORE_LAYOUT = ["UM.", "MU.", "..."]  # U/M = assembly, '.' = water reflector

PIN_XS_NAME = {"U": "UO2", "m": "MOX-4.3%", "o": "MOX-7%", "x": "MOX-8.7%",
               "G": "Guide Tube", "F": "Fission Chamber"}


def _material_from_xs(name: str, total, nu_fission, chi, scatter) -> Material:
    total = np.asarray(total)
    scatter = np.asarray(scatter)
    chi = np.asarray(chi)
    if chi.sum() > 0:
        chi = chi / chi.sum()
    return Material(
        name=name,
        diffusion=1.0 / (3.0 * total),  # transport-corrected total -> D
        sigma_a=total - scatter.sum(axis=1),
        nu_sigma_f=nu_fission,
        sigma_s=scatter,
        chi=chi,
        total=total,
    )


def c5g7_materials() -> dict[str, Material]:
    """The eight original seven-group transport materials, keyed by name.

    These are the supplied region constants before pin-cell homogenization,
    including the control rod. Each call constructs independent Materials
    through the same conversion used by the existing C5G7 geometry builder.
    """
    return {name: _material_from_xs(name, xs["total"], xs["nu_fission"],
                                    xs["chi"], xs["scatter"])
            for name, xs in C5G7_XS.items()}


def _homogenized_pin(pin_char: str) -> tuple[Material, np.ndarray]:
    """Volume-weighted mix of a pin with its surrounding moderator.

    Returns (Material, fission cross section) for the homogenized pin cell.
    """
    pin = {k: np.asarray(v) for k, v in C5G7_XS[PIN_XS_NAME[pin_char]].items()}
    wat = {k: np.asarray(v) for k, v in C5G7_XS["Water"].items()}
    f = FUEL_FRACTION
    mix = lambda key: f * pin[key] + (1.0 - f) * wat[key]
    mat = _material_from_xs(
        name=f"{PIN_XS_NAME[pin_char]} pin cell",
        total=mix("total"),
        nu_fission=mix("nu_fission"),
        chi=pin["chi"],  # water is non-fissile; emission spectrum is the pin's
        scatter=mix("scatter"),
    )
    return mat, mix("fission")


def _pure_pin(pin_char: str) -> tuple[Material, np.ndarray]:
    """The pin's own (un-homogenized) material -- the cylinder interior, used by
    the pin-resolved geometry. Returns (Material, fission cross section)."""
    xs = C5G7_XS[PIN_XS_NAME[pin_char]]
    mat = _material_from_xs(name=PIN_XS_NAME[pin_char], total=xs["total"],
                            nu_fission=xs["nu_fission"], chi=xs["chi"],
                            scatter=xs["scatter"])
    return mat, np.asarray(xs["fission"])


@dataclass
class C5G7Problem:
    grid: Grid
    materials: list
    material_map: np.ndarray
    bc: tuple
    fission_xs: np.ndarray   # (n_materials, G), for pin-power post-processing
    pin_map: np.ndarray      # (51, 51) material indices at pin-cell level
    cells_per_pin: int
    mix_material: np.ndarray = None   # pin-resolved: per-cell blend partner
    mix_weight: np.ndarray = None     # pin-resolved: fuel-covered area fraction

    def to_model(self):
        """This core as a :class:`~garnet.Model`, with the pin-resolved volume mix."""
        from ..model import Model
        return Model.from_grid(self.grid, self.materials, self.material_map, bc=self.bc,
                               mix_material=self.mix_material, mix_weight=self.mix_weight)


def pin_coverage(s: int, sub: int | None = None) -> np.ndarray:
    """Fraction of each of the s x s sub-cells of a pin covered by the centred
    r = 0.54 cm fuel cylinder (identical for every pin). Exact by default
    (closed-form square/circle intersection); an integer ``sub`` instead counts
    the fraction of sub x sub sample points inside the circle, the rule used
    before 2026-10-30 with sub = 16."""
    R = PIN_RADIUS / PIN_PITCH
    if sub is None:
        from ..model import _disk_polygon_area
        edges = np.arange(s + 1) / s - 0.5
        frac = np.empty((s, s))
        for i in range(s):
            for j in range(s):
                square = np.array([[edges[i], edges[j]], [edges[i + 1], edges[j]],
                                   [edges[i + 1], edges[j + 1]], [edges[i], edges[j + 1]]])
                frac[i, j] = min(_disk_polygon_area(square, R) * s * s, 1.0)
        return frac
    off = (np.arange(s) + 0.5) / s - 0.5                    # sub-cell centres
    soff = (np.arange(sub) + 0.5) / sub - 0.5               # points within a sub-cell (in cell units)
    frac = np.empty((s, s))
    for i, cx in enumerate(off):
        for j, cy in enumerate(off):
            px = cx + soff / s
            py = cy + soff / s
            d2 = px[:, None]**2 + py[None, :]**2
            frac[i, j] = np.mean(d2 < R * R)
    return frac


@renamed_argument("cells_per_pin")
def build_c5g7_2d(refine: int = 2,
                  pin_resolved: bool = False, exact_area: bool = True,
                  outer_bc: str = "zero-flux") -> C5G7Problem:
    """Assemble the 2D quarter-core problem on a Cartesian grid.

    refine       : spatial cells per pin-cell side; the 64.26 cm quarter core
    becomes a (51 * refine)^2 x 1 grid. z is reflective (exact 2D).

    pin_resolved: when True, follow the benchmark's heterogeneous geometry -- the
    r = 0.54 cm fuel cylinder is rasterized onto the fine mesh (interior cells
    take the pin's own material, the rest water) instead of volume-homogenizing
    each pin cell. The staircase fuel area converges to pi r^2 / pitch^2 as
    refine grows, so this needs a fine mesh (refine >= 8-10). This
    is the pin-resolved treatment used by pin-transport codes and by the FE
    solutions of Carreno et al. (2024); the default (False) keeps the fast
    volume-homogenized pin cells.

    exact_area: pin-resolved only. True (default) computes each cell's
    covered fraction in closed form, so every pin holds exactly pi r^2 of fuel.
    False restores the 16 x 16-point sampling used before 2026-10-30, which
    misstates the fuel area by -0.66% at refine = 4 and +0.06% at 8 and
    moves k by +226 and -22 pcm (vv/validation/carreno2024-sdpn).

    outer_bc: boundary on the two outer faces. The benchmark specifies
    "vacuum"; the default "zero-flux" keeps earlier results unchanged.
    """
    chars = ["U", "m", "o", "x", "G", "F"]
    build_pin = _pure_pin if pin_resolved else _homogenized_pin
    materials, fission = [], []
    for c in chars:
        mat, fis = build_pin(c)
        materials.append(mat)
        fission.append(fis)
    water = C5G7_XS["Water"]
    materials.append(_material_from_xs("Water reflector", water["total"],
                                       water["nu_fission"], water["chi"],
                                       water["scatter"]))
    fission.append(np.asarray(water["fission"]))
    idx = {c: i for i, c in enumerate(chars)}
    water_idx = len(chars)

    # Pin-cell material map, [row, col] with row 0 / col 0 on the symmetry planes.
    n = N_PIN * len(CORE_LAYOUT)
    pin_map = np.full((n, n), water_idx, dtype=np.int64)
    lattices = {"U": UO2_LATTICE, "M": MOX_LATTICE}
    for bj, row in enumerate(CORE_LAYOUT):
        for bi, block in enumerate(row):
            if block == ".":
                continue
            for pj, prow in enumerate(lattices[block]):
                for pi, c in enumerate(prow):
                    pin_map[bj * N_PIN + pj, bi * N_PIN + pi] = idx[c]

    # Expand to the solve grid: [row, col] -> [x=col, y=row], z thickness 1 cell.
    s = refine
    expanded = np.kron(pin_map, np.ones((s, s), dtype=np.int64))
    mix_material = mix_weight = None
    if pin_resolved:
        # Carve the r = 0.54 cm fuel cylinder out of each pin cell with exact
        # area weighting: cells fully inside the circle take the pin material,
        # fully outside cells are water, and boundary cells blend pin + water by
        # their covered area fraction (mix_material / mix_weight). This conserves
        # the pi r^2 / pitch^2 fuel loading at *any* resolution -- a plain
        # in/out raster does not, and its fuel area (hence k) swings wildly with
        # refine.
        frac = np.tile(pin_coverage(s, None if exact_area else 16), (n, n))
        frac[expanded == water_idx] = 0.0                  # water pins: no fuel
        eps = 1e-9
        full = frac >= 1.0 - eps
        part = (frac > eps) & ~full
        base = np.where(full, expanded, water_idx)         # pure interior / water
        mm = np.where(part, expanded, -1)                  # blend partner
        wt = np.where(part, frac, 0.0)
        material_map = base.T[:, :, None].copy()
        mix_material = mm.T[:, :, None].copy()
        mix_weight = wt.T[:, :, None].copy()
    else:
        material_map = expanded.T[:, :, None].copy()

    L = n * PIN_PITCH  # 64.26 cm
    grid = Grid(shape=(n * s, n * s, 1), size=(L, L, PIN_PITCH))
    bc = (("reflective", outer_bc),      # x: symmetry plane, outer boundary
          ("reflective", outer_bc),      # y: symmetry plane, outer boundary
          "reflective")                  # z: exact 2D
    return C5G7Problem(grid=grid, materials=materials, material_map=material_map,
                       bc=bc, fission_xs=np.array(fission), pin_map=pin_map,
                       cells_per_pin=s, mix_material=mix_material,
                       mix_weight=mix_weight)


def pin_powers(problem: C5G7Problem, flux) -> np.ndarray:
    """Pin fission rates, (51, 51) indexed [row = y, col = x] like ``pin_map``,
    normalized to a mean of 1 over the 1056 fuel pins and 0 elsewhere.

    flux: scalar flux, shape (G, nx, ny, 1), as ``Result.flux_numpy``. Blended
    cells of the pin-resolved geometry use their blended fission cross
    section. This is the normalization of the benchmark's reference pin powers.
    """
    phi = np.asarray(flux)
    sigf = problem.fission_xs[problem.material_map[:, :, 0]]          # (nx, ny, G)
    if problem.mix_material is not None:
        mix = problem.mix_material[:, :, 0]
        w = np.where(mix >= 0, problem.mix_weight[:, :, 0], 0.0)[..., None]
        sigf = (1.0 - w) * sigf + w * problem.fission_xs[np.maximum(mix, 0)]
    rate = np.einsum("xyg,gxy->xy", sigf, phi[:, :, :, 0])
    s, n = problem.cells_per_pin, problem.pin_map.shape[0]
    pins = rate.reshape(n, s, n, s).sum(axis=(1, 3)).T
    fuel = problem.pin_map < 4                                         # UO2 and the 3 MOX
    pins = np.where(fuel, pins, 0.0)
    return pins / pins[fuel].mean()


# ---- 3D extension (NEA/NSC/DOC(2005)16): Unrodded, Rodded A, Rodded B ---------
# Geometry as in OpenMOC's sample-input/benchmarks/c5g7/c5g7-3d-{unrodded,
# rodded-A,rodded-B}.py, lattices.py and surfaces.py: a 64.26 cm cube, quarter
# core; reflective on the two radial symmetry planes and the bottom, vacuum on
# the two outer faces and the top. Bottom to top: three 14.28 cm fuel slices,
# then a 21.42 cm water reflector. Above the four fuel assemblies the reflector
# keeps the 17 x 17 lattice: water pins, control rods in the guide-tube
# positions, the fission chamber in the centre ("Reflector Rodded Assembly",
# in every configuration). Rods in the fuel: Rodded A, the inner UO2 assembly
# in the top slice; Rodded B, the inner UO2 in the top two slices and both
# MOX assemblies in the top slice. Stimpson, Collins and Downar, NSE 185(2)
# (2017) describe Rodded B the same way (rod 28.56 cm into the inner UO2,
# 14.28 cm into both MOX).

C5G7_3D_HEIGHT = 64.26               # cm
C5G7_3D_SLICE = 14.28                # cm, fuel slice (pin-power planes)
C5G7_3D_FUEL = 3 * C5G7_3D_SLICE     # 42.84 cm
C5G7_3D_CONFIGS = ("unrodded", "rodded-A", "rodded-B")

#: Rodded assemblies per fuel slice (bottom, middle, top), as (row, col) of
#: CORE_LAYOUT: (0, 0) inner UO2, (0, 1) and (1, 0) MOX, (1, 1) outer UO2.
C5G7_3D_RODS = {
    "unrodded": ((), (), ()),
    "rodded-A": ((), (), ((0, 0),)),
    "rodded-B": ((), ((0, 0),), ((0, 0), (0, 1), (1, 0))),
}

#: Reference eigenvalues. Heterogeneous pins (the benchmark): MCNP, as quoted
#: by Stimpson et al. (2017), Tables IV, VI, VII (+/- 6 pcm). Volume-homogenized
#: pin cells (this builder's pins): Shift, Stimpson et al. Tables VIII-X
#: (+/- 0.5, 0.5, 0.6 pcm).
C5G7_3D_K_REFERENCE = {
    "heterogeneous": {"unrodded": 1.14308, "rodded-A": 1.12806, "rodded-B": 1.07777},
    "homogenized": {"unrodded": 1.14554, "rodded-A": 1.12934, "rodded-B": 1.07468},
}


@dataclass
class C5G73DProblem:
    grid: Grid
    materials: list
    material_map: np.ndarray         # (nx, ny, nz)
    bc: tuple
    fission_xs: np.ndarray           # (n_materials, G)
    config: str
    cells_per_pin: int
    full_core: bool
    pin_maps: list                   # per layer: (n, n) pin-level material map (quarter)
    k_reference: float               # Shift, homogenized pins

    @property
    def nz(self):
        return self.grid.shape[2]

    def to_model(self):
        """This core as a :class:`~garnet.Model`."""
        from ..model import Model
        return Model.from_grid(self.grid, self.materials, self.material_map, bc=self.bc)


@renamed_argument("cells_per_pin")
def build_c5g7_3d(config: str = "unrodded", refine: int = 2, dz: float = 3.57,
                  full_core: bool = True) -> C5G73DProblem:
    """The C5G7 3D extension with volume-homogenized pin cells (the variant
    of Stimpson et al. 2017, Tables VIII-X, whose Shift reference is
    :data:`C5G7_3D_K_REFERENCE` ["homogenized"]) on a Cartesian grid.

    ``refine`` cells per 1.26 cm pin side; ``dz`` layer height, which
    must divide 7.14 cm (so layers align with the slices and the reflector).
    ``full_core``: unfold the quarter core across both symmetry planes
    (vacuum all round, the same solution by symmetry) for solvers with vacuum
    radial sides only; False keeps the quarter with ``bc`` reflective on x-
    and y-low. The axial ``bc`` is reflective at the bottom, vacuum at the top.
    """
    if config not in C5G7_3D_CONFIGS:
        raise ValueError(f"config must be one of {C5G7_3D_CONFIGS}")
    nper = 7.14 / dz
    if dz <= 0 or abs(nper - round(nper)) > 1e-9:
        raise ValueError("dz must divide 7.14 cm")
    chars = ["U", "m", "o", "x", "G", "F", "C"]
    xs_name = dict(PIN_XS_NAME, C="Control Rod")
    materials, fission = [], []
    wat = {k: np.asarray(v) for k, v in C5G7_XS["Water"].items()}
    for c in chars:
        pin = {k: np.asarray(v) for k, v in C5G7_XS[xs_name[c]].items()}
        f = FUEL_FRACTION
        mix = lambda key: f * pin[key] + (1.0 - f) * wat[key]   # noqa: E731
        materials.append(_material_from_xs(
            name=f"{xs_name[c]} pin cell", total=mix("total"), nu_fission=mix("nu_fission"),
            chi=pin["chi"], scatter=mix("scatter")))
        fission.append(mix("fission"))
    materials.append(_material_from_xs("Water", wat["total"], wat["nu_fission"],
                                       wat["chi"], wat["scatter"]))
    fission.append(np.asarray(wat["fission"]))
    idx = {c: i for i, c in enumerate(chars)}
    W = len(chars)                                           # water
    n = N_PIN * len(CORE_LAYOUT)
    lattices = {"U": UO2_LATTICE, "M": MOX_LATTICE}

    def layer(rodded, reflector):
        pm = np.full((n, n), W, dtype=np.int64)
        for bj, row in enumerate(CORE_LAYOUT):
            for bi, block in enumerate(row):
                if block == ".":
                    continue
                for pj, prow in enumerate(lattices[block]):
                    for pi, c in enumerate(prow):
                        if reflector:                        # water pins, rods, chamber
                            c = {"G": "C", "F": "F"}.get(c, None)
                        elif c == "G" and (bj, bi) in rodded:
                            c = "C"
                        pm[bj * N_PIN + pj, bi * N_PIN + pi] = W if c is None else idx[c]
        return pm

    slices = [layer(rods, False) for rods in C5G7_3D_RODS[config]]
    refl = layer((), True)
    per_slice = int(round(C5G7_3D_SLICE / dz))
    n_refl = int(round((C5G7_3D_HEIGHT - C5G7_3D_FUEL) / dz))
    pin_maps = [s for s in slices for _ in range(per_slice)] + [refl] * n_refl
    s = int(refine)

    def to_grid(pm):
        if full_core:                                        # mirror rows and columns
            pm = np.concatenate([pm[::-1], pm], axis=0)
            pm = np.concatenate([pm[:, ::-1], pm], axis=1)
        return np.kron(pm, np.ones((s, s), dtype=np.int64)).T    # [x=col, y=row]

    mmap = np.stack([to_grid(pm) for pm in pin_maps], axis=2)
    L = n * PIN_PITCH * (2 if full_core else 1)
    grid = Grid(shape=mmap.shape, size=(L, L, C5G7_3D_HEIGHT))
    radial = "vacuum" if full_core else ("reflective", "vacuum")
    bc = (radial, radial, ("reflective", "vacuum"))
    return C5G73DProblem(grid=grid, materials=materials, material_map=mmap, bc=bc,
                         fission_xs=np.array(fission), config=config, cells_per_pin=s,
                         full_core=full_core, pin_maps=pin_maps,
                         k_reference=C5G7_3D_K_REFERENCE["homogenized"][config])


def c5g7_3d_pin_powers(problem: C5G73DProblem, flux) -> np.ndarray:
    """Pin fission rates of the quarter core's 34 x 34 fuel pins per 14.28 cm
    fuel slice (bottom, middle, top), [slice, row, col] with row 0 / col 0 on
    the symmetry planes, normalized to a mean of 1 over the fuel pins (the
    benchmark's 34 x 34 x 3 layout). A full-core flux is folded (the four
    quadrants averaged)."""
    flux = np.asarray(flux)
    G = flux.shape[0]
    fis = np.zeros(flux.shape[1:])
    for g in range(G):
        fis += problem.fission_xs[problem.material_map, g] * flux[g]
    s = problem.cells_per_pin
    nx, ny, nz = fis.shape
    per = fis.reshape(nx // s, s, ny // s, s, nz).sum(axis=(1, 3))    # [x pin, y pin, z]
    if problem.full_core:
        h = per.shape[0] // 2
        per = 0.25 * (per[h:, h:] + per[h - 1::-1, h:] + per[h:, h - 1::-1]
                      + per[h - 1::-1, h - 1::-1])
    per_slice = int(round(nz * C5G7_3D_SLICE / C5G7_3D_HEIGHT))
    out = np.stack([per[:, :, i * per_slice:(i + 1) * per_slice].sum(axis=2) for i in range(3)])
    out = out.transpose(0, 2, 1)[:, :2 * N_PIN, :2 * N_PIN]               # [slice, row, col]
    # fuel pins: UO2 and the three MOX (material indices 0-3); guide tubes,
    # rods and the fission chamber are not fuel
    fuel = np.stack([problem.pin_maps[i * per_slice][:2 * N_PIN, :2 * N_PIN] < 4
                     for i in range(3)])
    return np.where(fuel, out / out[fuel].mean(), 0.0)
