"""Takeda model 1 on its own (quarter-core) domain: Cartesian 2D/1D with
reflective radial sides (garnet.cart_2d1d radial_bc) and a reflective
lower axial end, against the full core.

``build_takeda1_cartesian(quarter=True)`` is the benchmark's domain, x, y, z
in (0, 25) with reflective x = 0, y = 0, z = 0 (NEACRP-L-330 Model 1; the
"quarter core" of Stimpson et al. 2017). Its mesh is the full core's mesh
restricted to x, y, z > 0, the full core is mirror-symmetric, the product
quadrature is closed under mu -> -mu and eta -> -eta, the staged sweep
reflects exactly, and the nodal transverse-leakage fit uses a mirrored ghost
at every end. So the two discrete problems are the same problem, and the
quarter must reproduce the full core's k and (+, +, +) octant flux to
round-off, not to a discretisation tolerance. Measured 2026-12-27 (CPU,
2.5 cm cells, 5 cm nodal planes, S2 x 8): |dk| <= 2e-13, octant flux
<= 3e-11 relative, the same outer count. The tolerances below (k 1e-9, flux
1e-8 at tol_k 1e-10) leave room for a different iterate path only.

Negative controls (results/code-review-2026-12-15/takeda/cartesian/
break_plugin.py and breaks.sh: one monkeypatch per pytest run, nothing
edited; logs in breaks/, 2026-12-27):
- vacuum instead of reflective on the y = 0 face of the quarter build: the
  four equivalence tests fail (k 0.740 against 0.949, ~21,000 pcm);
- the staged sweep without the mirror gather (vacuum incoming on the
  reflective sides): 11 of 12 CPU tests fail (all sweep and equivalence
  tests; the refusal test passes);
- the x and y mirror maps swapped: 11 of 12 fail;
- the stages in reverse order (mirror read before it is swept): 11 of 12
  fail.
- Not breaks of the fixed point, so passing as expected: the planar DSA
  with vacuum sides, and the CMFD face families keeping the reflective
  faces (the drift CMFD reproduces the zero transport current there).
"""

import warnings

import numpy as np
import pytest

from garnet.backend import asnumpy
from garnet.benchmarks.takeda import build_takeda1_cartesian
from garnet.cart_2d1d import CartesianPlanes, CartSN2D1DSolver

QUARTER = (("reflective", "vacuum"), ("reflective", "vacuum"))
HALF_X = (("reflective", "vacuum"), ("vacuum", "vacuum"))
HIGH_Y = (("vacuum", "vacuum"), ("vacuum", "reflective"))


def _mirror(a, sides):
    """Unfold quarter fields (..., nx, ny) about the reflective sides."""
    if sides[0][0] == "reflective":
        a = np.concatenate([a[..., ::-1, :], a], axis=-2)
    if sides[1][0] == "reflective":
        a = np.concatenate([a[..., ::-1], a], axis=-1)
    if sides[1][1] == "reflective":
        a = np.concatenate([a, a[..., ::-1]], axis=-1)
    return a


def _own(sides, nx, ny):
    """The quarter's cells inside the unfolded domain."""
    sx = slice(nx, None) if sides[0][0] == "reflective" else slice(0, nx)
    sy = slice(ny, None) if sides[1][0] == "reflective" else slice(0, ny)
    return sx, sy


def _planes(st, sides, engine, **kw):
    z = 0 * st
    p = CartesianPlanes((st.shape[2], st.shape[3], st.shape[1]), 1.1, 0.7, st, z, z, z,
                        [[None, None], [None, None]], n_polar=2, n_azi=8,
                        radial_bc=sides, **kw)
    p.WAVEFRONT_ENGINE = engine
    return p


@pytest.mark.parametrize("engine", ["batched", "fused"])
@pytest.mark.parametrize("sides", [QUARTER, HALF_X, HIGH_Y], ids=["x0y0", "x0", "y1"])
def test_reflective_sweep_equals_the_mirrored_full_sweep(sides, engine):
    """One sweep with reflective sides equals the vacuum sweep of the
    unfolded (mirror-symmetric) domain on the quarter's cells: scalar flux
    and the four outward current families, the currents through a
    reflective side zero. "fused" on NumPy is the kernel's transcription
    (the GPU kernel's indexing and the stage tables)."""
    rng = np.random.default_rng(11)
    nx, ny, nz = 4, 3, 2
    st = rng.uniform(0.1, 2.0, (2, nz, nx, ny))
    q = rng.uniform(0.5, 2.0, (nz, nx, ny))
    quarter = _planes(st, sides, engine)
    stf = _mirror(st, sides)
    full = _planes(stf, "vacuum", "batched")
    sx, sy = _own(sides, nx, ny)
    for g in range(2):
        pq, Jq = quarter._sweep_currents(g, q.ravel())
        pf, Jf = full._sweep_currents(g, _mirror(q, sides).ravel())
        pf = pf.reshape(nz, full.nx, full.ny)[:, sx, sy]
        np.testing.assert_allclose(pq.reshape(nz, nx, ny), pf, rtol=1e-12, atol=0)
        # family k of the full domain on the quarter's cells: +x, -x, +y, -y
        for fam, (a, b) in enumerate(zip(Jq, Jf)):
            a, b = asnumpy(a), asnumpy(b)[:, sx, sy]
            side = ("x1", "x0", "y1", "y0")[fam]
            refl = dict(zip(("x0", "x1", "y0", "y1"), sides[0] + sides[1]))[side]
            if refl == "reflective":
                edge = {"x1": (slice(None), -1), "x0": (slice(None), 0),
                        "y1": (slice(None), slice(None), -1),
                        "y0": (slice(None), slice(None), 0)}[side]
                assert np.abs(a[edge]).max() < 1e-13 * np.abs(a).max()
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13 * np.abs(b).max())


def test_reflective_sides_refusals():
    """Two facing mirrors (no vacuum side to start the staged sweep) and the
    atomic GPU kernel (vacuum sides only) are refused."""
    st = np.ones((2, 1, 3, 3))
    with pytest.raises(ValueError, match="one reflective side per axis"):
        _planes(st, (("reflective", "reflective"), ("vacuum", "vacuum")), "batched")
    with pytest.raises(ValueError, match="one reflective side per axis"):
        _planes(st, "reflective", "batched")
    with pytest.raises(ValueError, match="'vacuum' or 'reflective'"):
        _planes(st, ((0.5, "vacuum"), ("vacuum", "vacuum")), "batched")
    p = _planes(st, QUARTER, "atomic")
    with pytest.raises(ValueError):
        p._wavefront_engine()


def _solve(case, axial, quarter, radial_bc=None, **extra):
    warnings.filterwarnings("ignore")
    p = build_takeda1_cartesian(case=case, refine=2, dz=5.0, quarter=quarter)
    s = CartSN2D1DSolver(p.grid, p.materials, p.material_map,
                         radial_bc=p.radial_bc if radial_bc is None else radial_bc,
                         axial_bc=p.axial_bc, n_polar=2, n_azi=8, axial_solver=axial,
                         axial_discretization="nodal", **extra)
    r = s.solve(tol_k=1e-10, tol_source=1e-9, max_outer=200)
    assert r.converged
    return p, r


_FULL = {}


def _full(case, axial):
    if (case, axial) not in _FULL:
        _FULL[case, axial] = _solve(case, axial, False)
    return _FULL[case, axial]


@pytest.mark.parametrize("case, axial, extra", [
    (2, "diffusion", {}), (2, "sp3", {}), (1, "sp3", {}),
    (2, "sp3", {"cmfd_coarsening": 2})], ids=["c2-diffusion", "c2-sp3", "c1-sp3",
                                              "c2-sp3-coarse2"])
def test_quarter_core_matches_the_full_core(case, axial, extra):
    """Takeda case 1 / 2, 2.5 cm cells, 5 cm nodal planes: the quarter core
    (reflective x = 0, y = 0, z = 0) gives the full core's k, its (+, +, +)
    octant flux shape and the benchmark-normalized region fluxes."""
    pf, rf = _full(case, axial)
    pq, rq = _solve(case, axial, True, **extra)
    assert pq.grid.shape == tuple(n // 2 for n in pf.grid.shape)
    assert rq.k_eff == pytest.approx(rf.k_eff, abs=1e-9)
    ff, fq = np.asarray(rf.flux), np.asarray(rq.flux)
    n, nz = pq.grid.shape[0], pq.grid.shape[2]
    octant = ff[:, n:, n:, nz:]
    np.testing.assert_allclose(fq / fq.sum(), octant / octant.sum(), rtol=1e-8,
                               atol=1e-10 * (octant / octant.sum()).max())
    rfull, rquar = pf.region_flux(ff), pq.region_flux(fq)
    for region in rfull:
        np.testing.assert_allclose(rquar[region], rfull[region], rtol=1e-8)


def test_a_vacuum_symmetry_face_is_not_the_quarter_core():
    """Sensitivity: vacuum instead of reflective on the y = 0 plane loses
    the neutrons of the other half; k must move far beyond the 1e-9 of the
    equivalence test (it moves by thousands of pcm)."""
    _, rf = _full(2, "diffusion")
    _, rv = _solve(2, "diffusion", True, radial_bc=HALF_X)
    assert abs(rv.k_eff - rf.k_eff) > 1e-2


def test_gpu_fused_reflective_sweep_matches_the_batched_sweep():
    """GPU: the staged fused kernel (one launch per stage, the mirror gather
    on the device) equals the staged batched CuPy sweep."""
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CuPy or a CUDA device is unavailable")
    rng = np.random.default_rng(5)
    nx, ny, nz = 17, 40, 3
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
    q = rng.uniform(0.0, 3.0, nx * ny * nz)
    fused = _planes(st, QUARTER, "fused", device="gpu")
    batched = _planes(st, QUARTER, "batched", device="gpu")
    for g in range(2):
        pf, Jf = fused._sweep_currents(g, q)
        pb, Jb = batched._sweep_currents(g, q)
        np.testing.assert_allclose(pf, pb, rtol=1e-12, atol=1e-14)
        for a, b in zip(Jf, Jb):
            np.testing.assert_allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=1e-11, atol=1e-13)
