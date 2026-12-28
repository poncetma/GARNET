"""Takeda Model 1 (small LWR, two groups) on triangular prisms, full core.

Specification: Takeda and Ikeda, NEACRP-L-330 (1991), Appendix 1 (Model 1)
and Appendix 3 (cross sections, printed p. 92; checked against the scanned
report 2026-11-28). The benchmark is given as a quarter core with symmetry
planes at x = 0, y = 0, z = 0:

* core         0 < x, y, z < 15 cm;
* rod channel  15 < x < 20, 0 < y < 5, 0 < z < 25 (case 1: empty (void
  material), case 2: control rod inserted over the full height);
* reflector    everything else up to 25 cm; vacuum outer faces.

The triangular 2D/1D solver needs vacuum radial boundaries, so the
triangular model is the full core, x, y, z in (-25, 25): one 15 x 15 cm
core half-height above and below z = 0, two 5 x 10 cm channels at
15 < |x| < 20, |y| < 5. The Cartesian builder,
:func:`build_takeda1_cartesian`, builds that full core by default, or with
``quarter=True`` the benchmark's own domain with reflective x = 0, y = 0,
z = 0 (Cartesian 2D/1D takes reflective radial sides since 2026-12-27).

Data: two groups, transport-corrected isotropic cross sections (the
"Transport" column is used as Sigma_t; D = 1/(3 Sigma_tr)). References:
k = 0.97800 (case 1) and 0.96240 (case 2), +/- 0.0006 (Takeda and Ikeda;
quoted by Stimpson et al., NSE 185 (2017) and Young et al., M&C 2017),
rodded region-averaged fluxes in :data:`REFERENCE_FLUX_CASE2`.

Mesh: the solver lattice has horizontal triangle rows of height
H = side * sqrt(3)/2, row i spanning y in (i H, (i+1) H); cell (i, j, 0)
points up with its base from x0 = j side + i side/2 to x0 + side, cell
(i, j, 1) points down with its top from x0 + side/2 to x0 + 3 side/2 (the
neighbour structure of :class:`~garnet.tri_sn.TriSNTransportSolver`).
``refine`` rows per 5 cm align every y interface with row boundaries;
x interfaces cut triangles, which get the volume-weighted blend of their
exact area fractions (one blended material per distinct fraction set).
The outer x faces are zigzags of triangle edges; each row keeps a centred
run of triangles whose count tracks the exact row area (error diffusion over
the rows), so the active volume is exact to a fraction of one triangle. Layers of height ``dz`` must divide 5 cm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._arguments import renamed_argument
from ..materials import Material
from ..tri import TriGrid

# (Sigma_tr, Sigma_a, nu Sigma_f, Sigma_s[from, to]); report Appendix 3.
_DATA = {
    "core": ([2.23775e-01, 1.03864e+00], [8.52709e-03, 1.58196e-01],
             [9.09319e-03, 2.90183e-01], [[1.92423e-01, 2.28253e-02], [0.0, 8.80439e-01]]),
    "reflector": ([2.50367e-01, 1.64482e+00], [4.16392e-04, 2.02999e-02],
                  [0.0, 0.0], [[1.93446e-01, 5.65042e-02], [0.0, 1.62452e+00]]),
    "rod": ([8.52325e-02, 2.17460e-01], [1.74439e-02, 1.82224e-01],
            [0.0, 0.0], [[6.77241e-02, 6.45461e-05], [0.0, 3.52358e-02]]),
    "void": ([1.28407e-02, 1.20676e-02], [4.65132e-05, 1.32890e-03],
             [0.0, 0.0], [[1.27700e-02, 2.40997e-05], [0.0, 1.07387e-02]]),
}

REFERENCE_K = {1: 0.97800, 2: 0.96240}
REFERENCE_K_SIGMA = 0.0006
# Region-averaged fluxes, case 2, production-normalized over the quarter core
# (sum_g int nu Sigma_f phi dV = 1 over 25^3 cm^3); Stimpson et al. Table II.
REFERENCE_FLUX_CASE2 = {"core": (4.9125e-03, 8.6921e-04),
                        "reflector": (5.9109e-04, 8.7897e-04),
                        "channel": (1.2247e-03, 2.4604e-04)}
# Quarter-core region volumes, cm^3
REGION_VOLUME = {"core": 15.0**3, "channel": 5.0 * 5.0 * 25.0,
                 "reflector": 25.0**3 - 15.0**3 - 5.0 * 5.0 * 25.0}


def takeda1_materials():
    """The four pure materials (core, reflector, rod, void)."""
    out = {}
    for name, (st, sa, nsf, ss) in _DATA.items():
        st, sa, nsf, ss = (np.array(x, float) for x in (st, sa, nsf, ss))
        assert np.allclose(sa + ss.sum(axis=1), st, rtol=2e-5), name
        out[name] = Material(diffusion=1.0 / (3.0 * st), sigma_a=sa, nu_sigma_f=nsf,
                             sigma_s=ss, total=st, chi=np.array([1.0, 0.0]))
    return out


def _clip(poly, x0, x1, y0, y1):
    """Sutherland-Hodgman clip of a convex polygon (k, 2) to a box."""
    def edge(pts, inside, cross):
        out = []
        n = len(pts)
        for k in range(n):
            p, q = pts[k], pts[(k + 1) % n]
            ip, iq = inside(p), inside(q)
            if ip:
                out.append(p)
            if ip != iq:
                out.append(cross(p, q))
        return out

    def cx(x):
        return lambda p, q: (x, p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0]))

    def cy(y):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]), y)

    pts = [tuple(p) for p in poly]
    for inside, cross in ((lambda p: p[0] >= x0, cx(x0)), (lambda p: p[0] <= x1, cx(x1)),
                          (lambda p: p[1] >= y0, cy(y0)), (lambda p: p[1] <= y1, cy(y1))):
        if not pts:
            return 0.0
        pts = edge(pts, inside, cross)
    if len(pts) < 3:
        return 0.0
    a = np.array(pts)
    return 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], -1)) - np.dot(a[:, 1], np.roll(a[:, 0], -1)))


@dataclass
class Takeda1Problem:
    grid: TriGrid
    materials: list
    material_map: np.ndarray       # (nr, nc, 2, nz)
    active: np.ndarray             # (nr, nc, 2)
    region_fraction: dict          # region -> (nr, nc, 2, nz) volume fraction
    case: int

    def region_flux(self, flux):
        """Region-averaged group fluxes {region: (phi_1, phi_2)} with the
        benchmark's normalization: unit production in the 25^3 cm^3 model,
        i.e. a total production of 8 in the full core."""
        flux = np.asarray(flux)
        V = self.grid.cell_volume
        nsf = np.stack([np.array([m.nu_sigma_f[g] for m in self.materials])[self.material_map]
                        for g in range(flux.shape[0])])
        act = self.active[..., None]
        production = float(np.sum(nsf * flux * act) * V)
        scale = 8.0 / production
        out = {}
        for region, frac in self.region_fraction.items():
            vol = float(np.sum(frac * act) * V)
            out[region] = tuple(float(np.sum(flux[g] * frac * act) * V / vol * scale)
                                for g in range(flux.shape[0]))
        return out


@renamed_argument("n_per_5cm")
def build_takeda1(case: int = 2, refine: int = 5, dz: float = 5.0) -> Takeda1Problem:
    """Full-core Takeda Model 1 on triangular prisms (see module docstring):
    ``refine`` triangle rows per 5 cm, layers of height ``dz``."""
    if case not in (1, 2):
        raise ValueError("case must be 1 (void channel) or 2 (rod inserted)")
    nzh = 25.0 / dz
    if abs(nzh - round(nzh)) > 1e-9 or abs(15.0 / dz - round(15.0 / dz)) > 1e-9:
        raise ValueError("dz must divide 5 cm")
    nz = 2 * int(round(nzh))
    H = 5.0 / refine
    side = 2.0 * H / np.sqrt(3.0)
    nr = int(round(50.0 / H))
    # x0(i, j) = j side + i side/2 - shift; cover x in (-25, 25) for every row
    jmin = int(np.floor((-25.0 - (nr - 1) * side / 2.0) / side)) - 1
    jmax = int(np.ceil(25.0 / side)) + 1
    nc = jmax - jmin + 1
    pure = takeda1_materials()
    chan = "void" if case == 1 else "rod"
    # regions in the x-y plane, as boxes (core and channel); reflector = rest
    core_box = (-15.0, 15.0, -15.0, 15.0)
    chan_boxes = ((15.0, 20.0, -5.0, 5.0), (-20.0, -15.0, -5.0, 5.0))
    fc = np.zeros((nr, nc, 2))
    fch = np.zeros((nr, nc, 2))
    active = np.zeros((nr, nc, 2), bool)
    cent = np.zeros((nr, nc, 2))
    for i in range(nr):
        y0 = -25.0 + i * H
        for jj in range(nc):
            x0 = (jmin + jj) * side + i * side / 2.0
            tris = (np.array([[x0, y0], [x0 + side, y0], [x0 + side / 2, y0 + H]]),
                    np.array([[x0 + side / 2, y0 + H], [x0 + side, y0],
                              [x0 + 1.5 * side, y0 + H]]))
            for t, tri in enumerate(tris):
                area = np.sqrt(3.0) / 4.0 * side**2
                fc[i, jj, t] = _clip(tri, *core_box) / area
                fch[i, jj, t] = sum(_clip(tri, *b) for b in chan_boxes) / area
                cent[i, jj, t] = tri[:, 0].mean()
    # outer x faces: every row holds a contiguous, centred run of triangles
    # whose count follows the exact row area 50 H with error diffusion over
    # the rows, so the zigzag faces sit at |x| = 25 on average (a centroid
    # cut would bias every row the same way: +0.6 % reflector at 5 rows/5 cm)
    area = np.sqrt(3.0) / 4.0 * side**2
    carry = 0.0
    for i in range(nr):
        exact = 50.0 * H / area + carry
        count = int(round(exact))
        carry = exact - count
        order = np.argsort(cent[i].ravel())
        xs = cent[i].ravel()[order]
        best = min(range(len(xs) - count + 1),
                   key=lambda a: abs(xs[a:a + count].mean()))
        flat = np.zeros(nc * 2, bool)
        flat[order[best:best + count]] = True
        active[i] = flat.reshape(nc, 2)
    zc = -25.0 + (np.arange(nz) + 0.5) * dz
    core_layer = np.abs(zc) < 15.0
    # per (cell, layer): fractions of core, channel material, reflector
    f_core = fc[..., None] * core_layer
    f_chan = np.broadcast_to(fch[..., None], (nr, nc, 2, nz))
    f_refl = 1.0 - f_core - f_chan
    keys = np.round(np.stack([f_core, f_chan], -1), 12)
    mats, index = [], {}
    mmap = np.zeros((nr, nc, 2, nz), int)
    names = ("core", chan, "reflector")
    for pos in zip(*np.nonzero(np.broadcast_to(active[..., None], mmap.shape))):
        key = tuple(keys[pos])
        if key not in index:
            w = (key[0], key[1], 1.0 - key[0] - key[1])
            st = sum(wi * pure[n].total for wi, n in zip(w, names))
            ss = sum(wi * pure[n].sigma_s for wi, n in zip(w, names))
            sa = sum(wi * pure[n].sigma_a for wi, n in zip(w, names))
            nsf = sum(wi * pure[n].nu_sigma_f for wi, n in zip(w, names))
            index[key] = len(mats)
            mats.append(Material(diffusion=1.0 / (3.0 * st), sigma_a=sa, nu_sigma_f=nsf,
                                 sigma_s=ss, total=st, chi=np.array([1.0, 0.0])))
        mmap[pos] = index[key]
    grid = TriGrid((nr, nc, 2, nz), side, height=50.0)
    region = {"core": f_core, "channel": np.ascontiguousarray(f_chan),
              "reflector": f_refl}
    return Takeda1Problem(grid, mats, mmap, active, region, case)


@dataclass
class Takeda1CartesianProblem:
    grid: object                   # garnet Grid (nx, ny, nz)
    materials: list
    material_map: np.ndarray       # (nx, ny, nz)
    region_fraction: dict          # region -> (nx, ny, nz) indicator
    case: int
    quarter: bool = False          # the benchmark's own domain (x, y, z in (0, 25))
    radial_bc: object = "vacuum"   # CartSN2D1DSolver radial_bc for this domain
    axial_bc: object = "vacuum"    # ... and axial_bc

    def region_flux(self, flux):
        """Region-averaged group fluxes, normalized as
        :meth:`Takeda1Problem.region_flux` (unit production in 25^3 cm^3)."""
        flux = np.asarray(flux)
        V = float(np.prod(np.asarray(self.grid.size) / np.asarray(self.grid.shape)))
        nsf = np.stack([np.array([m.nu_sigma_f[g] for m in self.materials])[self.material_map]
                        for g in range(flux.shape[0])])
        copies = float(np.prod(self.grid.size)) / 25.0**3        # 8 (full core) or 1
        scale = copies / float(np.sum(nsf * flux) * V)
        out = {}
        for region, frac in self.region_fraction.items():
            vol = float(np.sum(frac) * V)
            out[region] = tuple(float(np.sum(flux[g] * frac) * V / vol * scale)
                                for g in range(flux.shape[0]))
        return out


@renamed_argument("cells_per_5cm")
def build_takeda1_cartesian(case: int = 2, refine: int = 4,
                            dz: float = 5.0, quarter: bool = False) -> Takeda1CartesianProblem:
    """Takeda Model 1 on a Cartesian grid: every region boundary lies on a
    cell face, so the geometry is exact (no blended cells, no zigzag faces).
    ``refine`` cells per 5 cm radially; layers of height ``dz``
    dividing 5 cm.

    Default: the full core, x, y, z in (-25, 25), vacuum on all six faces
    (``radial_bc`` = ``axial_bc`` = "vacuum").
    ``quarter=True``: the benchmark's own domain (NEACRP-L-330 Model 1,
    called the quarter core by Stimpson et al. 2017): x, y, z in (0, 25),
    reflective on the symmetry planes x = 0, y = 0 and z = 0, vacuum on the
    outer faces -- ``radial_bc = (("reflective", "vacuum"), ("reflective",
    "vacuum"))``, ``axial_bc = ("reflective", "vacuum")``. It is the radial
    quarter and the upper axial half of the full core (1/8 of its volume);
    the same mesh restricted to x, y, z > 0, so the two give the same
    discrete k and the quarter's flux is the full core's (+, +, +) octant."""
    from ..grid import Grid
    if case not in (1, 2):
        raise ValueError("case must be 1 (void channel) or 2 (rod inserted)")
    if abs(5.0 / dz - round(5.0 / dz)) > 1e-9:
        raise ValueError("dz must divide 5 cm")
    half = 5 * int(refine)                 # cells per 25 cm
    nzh = int(round(25.0 / dz))
    h = 25.0 / half
    if quarter:
        n, nz, lo = half, nzh, 0.0
    else:
        n, nz, lo = 2 * half, 2 * nzh, -25.0
    xc = lo + (np.arange(n) + 0.5) * h
    zc = lo + (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(xc, xc, zc, indexing="ij")
    core = (np.abs(X) < 15.0) & (np.abs(Y) < 15.0) & (np.abs(Z) < 15.0)
    chan = (np.abs(X) > 15.0) & (np.abs(X) < 20.0) & (np.abs(Y) < 5.0)
    pure = takeda1_materials()
    mats = [pure["core"], pure["void" if case == 1 else "rod"], pure["reflector"]]
    mmap = np.where(core, 0, np.where(chan, 1, 2))
    region = {"core": core.astype(float), "channel": chan.astype(float),
              "reflector": (~core & ~chan).astype(float)}
    size = 25.0 if quarter else 50.0
    if quarter:
        bcs = dict(radial_bc=(("reflective", "vacuum"), ("reflective", "vacuum")),
                   axial_bc=("reflective", "vacuum"))
    else:
        bcs = dict(radial_bc="vacuum", axial_bc="vacuum")
    return Takeda1CartesianProblem(Grid((n, n, nz), (size, size, size)), mats, mmap,
                                   region, case, quarter=bool(quarter), **bcs)
