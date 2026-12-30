"""Fused level sweep (garnet._fused_sweep) and the Wielandt CMFD option of the
triangular / prism S_N solver.

The fused sweep must reproduce the levels engine to round-off: it builds the
same step or SCB cell blocks, only per (direction, cell) in registers instead
of from precomputed tables. On CPU the NumPy form of its algorithm runs (same
tables, same order); on GPU the CUDA kernel. Negative controls: zeroing the
internal SCB corner coupling in the fused tables moves k by > 50 pcm here,
dropping the axial neighbours of the step tables by > 1000 pcm.
"""

import warnings

import numpy as np
import pytest

from garnet import TriGrid
from garnet.tri_sn import TriSNTransportSolver

from test_tri_sn_2d1d import isotropic_materials, p2_materials

TIGHT = dict(tol_k=1e-11, tol_source=1e-10)


def _problem(shape, order):
    mats = p2_materials() if order else isotropic_materials()
    grid = TriGrid(shape, 1.7, height=4.0)
    mm = np.zeros(shape, int)
    mm[1, 2] = 1
    act = np.ones(shape, bool)
    act[2, 0] = False
    return grid, mats, mm, act


def _solve(shape, order, scheme, corners=2, device="cpu", **kw):
    grid, mats, mm, act = _problem(shape, order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = TriSNTransportSolver(grid, mats, mm, active=act, engine="levels", device=device,
                                 n_polar=2, n_azi=8,
                                 scheme=scheme, scb_form="cell", scattering_order=order,
                                 quadrature_check="warn", axial_corners=corners, **kw)
        return s, s.solve(**TIGHT)


CASES = [((3, 4, 2), "step", 2), ((3, 4, 2), "scb", 2), ((3, 4, 2, 3), "step", 2),
         ((3, 4, 2, 3), "scb", 1), ((3, 4, 2, 3), "scb", 2)]


# CPU (the NumPy form, slow): one case per scheme and geometry, P2 where the
# per-direction source path matters; the GPU test below runs every case.
CPU_CASES = [((3, 4, 2), "step", 2, 0), ((3, 4, 2), "scb", 2, 2),
             ((3, 4, 2, 3), "step", 2, 2), ((3, 4, 2, 3), "scb", 1, 0),
             ((3, 4, 2, 3), "scb", 2, 2)]


@pytest.mark.parametrize("shape,scheme,corners,order", CPU_CASES)
def test_fused_sweep_reproduces_the_levels_engine(shape, scheme, corners, order):
    _, ref = _solve(shape, order, scheme, corners)
    _, fused = _solve(shape, order, scheme, corners, sweep="fused")
    assert ref.converged and fused.converged
    assert fused.k_eff == pytest.approx(ref.k_eff, abs=1e-13)
    np.testing.assert_allclose(fused.flux, ref.flux, rtol=1e-11, atol=1e-15)


CORNER_CASES = [((3, 4, 2), 2), ((3, 4, 2, 3), 1), ((3, 4, 2, 3), 2)]


def _corner_pair(shape, corners, order, adjoint=False, device="cpu"):
    grid, mats, mm, act = _problem(shape, order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [TriSNTransportSolver(
            grid, mats, mm, active=act, engine="levels", device=device, n_polar=2, n_azi=8,
            scheme="scb", scattering_order=order, quadrature_check="warn", adjoint=adjoint,
            axial_corners=corners, sweep=sweep) for sweep in ("levels", "fused")]


def _corner_sweep_gap(pair, g, time_source):
    """Largest difference of the two engines' angular flux over its maximum,
    for one sweep of random corner sources."""
    a = pair[0]
    xp, rng, n = a.xp, np.random.default_rng(g), a._scb["K"] * a._nco
    q = xp.asarray(rng.uniform(0.1, 1.0, n))
    S = xp.asarray(rng.normal(scale=0.05, size=(len(a._mom_l), n))) if a._aniso else None
    extra = xp.asarray(rng.uniform(0.0, 1.0, (a.M * a._scb["K"], a._nco)))
    psi = []
    for s in pair:
        s._bufs["IF"][...] = extra
        psi.append(s._corner_sweep(g, q, S, True if time_source else None)[2].copy())
    return float(xp.abs(psi[1] - psi[0]).max() / xp.abs(psi[0]).max())


def _corner_check(device, tol):
    for shape, corners in CORNER_CASES:
        for order in (0, 2):
            for adjoint in (False, True):
                pair = _corner_pair(shape, corners, order, adjoint, device)
                for time_source in (False, True):
                    gap = max(_corner_sweep_gap(pair, g, time_source) for g in range(pair[0].G))
                    assert gap < tol, (shape, corners, order, adjoint, time_source, gap)


def test_the_corner_form_sweeps_as_the_levels_engine():
    """The corner form (the default SCB): one sweep of random corner sources,
    P0 and P2, forward and adjoint, with and without a time step's source per
    direction and corner. Agreement 1e-15."""
    _corner_check("cpu", 1e-12)


@pytest.mark.parametrize("defect", ["two-corner faces", "forward block", "no time source"])
def test_the_corner_comparison_sees_a_broken_sweep(defect):
    """The cell form's internal faces, the forward block in the adjoint, or the
    time source left out: 3e-2 to 0.8 off."""
    pair = _corner_pair((3, 4, 2, 3), 2, 0, adjoint=defect == "forward block")
    fused = pair[1]
    from garnet._fused_sweep import FusedSweep
    fused._fused = sweep = FusedSweep(fused)
    run = sweep._run_numpy

    def broken(g, psi, src, stride, iface=None):
        if defect == "no time source":
            return run(g, psi, src, stride, None)
        if defect == "forward block":
            fused.adjoint = False
            try:
                return run(g, psi, src, stride, iface)
            finally:
                fused.adjoint = True
        sweep.corner = False                     # a uniform source: the block alone
        try:
            return run(g, psi, src[..., 0].reshape(-1), stride, iface)
        finally:
            sweep.corner = True
    sweep._run_numpy = broken
    if defect == "two-corner faces":
        n = fused._scb["K"] * fused._nco
        psi = [s._corner_sweep(0, np.ones(n))[2].copy() for s in pair]
        gap = np.abs(psi[1] - psi[0]).max() / psi[0].max()
    else:
        gap = _corner_sweep_gap(pair, 0, True)
    print(defect, gap)
    assert gap > 1e-3


@pytest.mark.parametrize("sweep", ["levels", "fused"])
def test_chunked_corner_sum_reproduces_the_single_reduction(sweep, monkeypatch):
    """The SCB corner sum psi (M, K, 3) -> (M, K) runs in direction chunks
    when its input passes ``_REDUCE_LIMIT`` (CuPy's CUB reduction faults
    beyond 2**31 elements). With the limit lowered to 5 directions per chunk
    (M = 32 here: six full chunks and a remainder of 2) the eigensolve must
    equal the single-call one. Negative controls (2026-11-28): the last
    full chunk or only the remainder chunk skipped -> the eigensolve breaks
    down ("Factor is exactly singular"), both sweeps."""
    import garnet.tri_sn as tri_sn

    kw = {} if sweep == "levels" else dict(sweep="fused")
    s, ref = _solve((3, 4, 2), 0, "scb", **kw)
    K, M = s._scb["K"], s.M
    assert M % 5 != 0
    monkeypatch.setattr(tri_sn, "_REDUCE_LIMIT", 5 * K * 3)
    _, chunked = _solve((3, 4, 2), 0, "scb", **kw)
    assert ref.converged and chunked.converged
    assert chunked.k_eff == pytest.approx(ref.k_eff, abs=1e-13)
    np.testing.assert_allclose(chunked.flux, ref.flux, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("defect", ["scb-internal", "step-axial"])
def test_fused_sweep_comparison_sees_a_broken_table(defect, monkeypatch):
    from garnet import _fused_sweep
    orig = _fused_sweep.FusedSweep.__init__

    def broken(self, solver):
        orig(self, solver)
        if defect == "scb-internal":           # internal corner coupling lost
            half = self.h_nrm.size // 2
            self.h_nrm[half:] = 0.0
            self.nrm = self.xp.asarray(self.h_nrm)
        else:                                  # axial upwind neighbours lost
            self.h_nbr[:, 3:] = -1
            self.nbr = self.xp.asarray(self.h_nbr)

    shape, scheme = ((3, 4, 2), "scb") if defect == "scb-internal" else ((3, 4, 2, 3), "step")
    _, ref = _solve(shape, 0, scheme)
    monkeypatch.setattr(_fused_sweep.FusedSweep, "__init__", broken)
    _, bad = _solve(shape, 0, scheme, sweep="fused")
    limit = 5e-4 if defect == "scb-internal" else 1e-2
    assert abs(bad.k_eff - ref.k_eff) > limit * ref.k_eff


@pytest.mark.parametrize("shape", [(3, 4, 2), (3, 4, 2, 3)])
def test_wielandt_cmfd_assembly_and_eigenpair_match_the_power_cmfd(shape):
    """The device-assembled CMFD equals _cmfd_matrix / _cmfd_matrix_3d bit
    for bit, and the Wielandt CMFD gives the power-CMFD eigenpair."""
    s, ref = _solve(shape, 2, "scb")
    _, wl = _solve(shape, 2, "scb", cmfd_eigen="wielandt")
    grid, mats, mm, act = _problem(shape, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = TriSNTransportSolver(grid, mats, mm, active=act, engine="levels",
                                 n_polar=2, n_azi=8, scheme="scb", scb_form="cell",
                                 scattering_order=2, quadrature_check="warn",
                                 cmfd_eigen="wielandt")
    rng = np.random.default_rng(1)
    ps = rng.uniform(0.5, 2.0, t.N) * t._act_flat
    for g in range(t.G):
        if t.is3d:
            cur = [rng.normal(size=f[0].shape) for f in t._faces_3d()]
            host = t._cmfd_matrix_3d(g, ps, cur)
        else:
            cur = rng.normal(size=(6, t.nr, t.nc))
            host = t._cmfd_matrix(g, ps, cur)
        assert abs(t._wielandt_cmfd().matrix(g, ps, cur) - host).max() == 0.0
    assert ref.converged and wl.converged
    assert wl.k_eff == pytest.approx(ref.k_eff, abs=1e-11)
    np.testing.assert_allclose(wl.flux, ref.flux, rtol=1e-6, atol=1e-14)


def _cuda():
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA runtime")
    return cp


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("shape,scheme,corners", CASES)
def test_gpu_fused_kernel_reproduces_the_levels_engine(shape, scheme, corners, order):
    _cuda()
    _, ref = _solve(shape, order, scheme, corners, device="gpu")
    _, fused = _solve(shape, order, scheme, corners, device="gpu", sweep="fused")
    assert ref.converged and fused.converged
    assert fused.k_eff == pytest.approx(ref.k_eff, abs=1e-12)
    np.testing.assert_allclose(np.asarray(fused.flux.get() if hasattr(fused.flux, "get")
                                          else fused.flux),
                               np.asarray(ref.flux.get() if hasattr(ref.flux, "get")
                                          else ref.flux), rtol=1e-10, atol=1e-15)


def test_gpu_the_corner_form_sweeps_as_the_levels_engine():
    _cuda()
    _corner_check("gpu", 1e-11)


@pytest.mark.parametrize("shape,corners", CORNER_CASES)
def test_gpu_the_corner_form_solves_as_the_levels_engine(shape, corners):
    _cuda()
    a, b = (s.solve(**TIGHT) for s in _corner_pair(shape, corners, 2, device="gpu"))
    assert a.converged and b.converged
    assert b.k_eff == pytest.approx(a.k_eff, abs=1e-12)
    np.testing.assert_allclose(b.flux, a.flux, rtol=1e-9, atol=1e-15)


def test_gpu_fused_single_sweep_equals_levels_sweep():
    """One sweep of a random source, 3D SCB with six corners and P2 angular
    source: the CUDA kernel's angular flux equals the levels engine's."""
    cp = _cuda()
    grid, mats, mm, act = _problem((4, 5, 2, 4), 2)
    kw = dict(active=act, engine="levels", device="gpu", n_polar=2, n_azi=8, scheme="scb", scb_form="cell",
              scattering_order=2, quadrature_check="warn")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = TriSNTransportSolver(grid, mats, mm, **kw)
        b = TriSNTransportSolver(grid, mats, mm, sweep="fused", **kw)
    rng = np.random.default_rng(2)
    src = cp.asarray(rng.uniform(0.1, 1.0, a.N) * a._act_flat)
    ang = cp.asarray(rng.normal(scale=0.05, size=(a.M, a.N)))
    for g in range(a.G):
        pa, ma = a._sweep_aniso_dev(g, src, ang)
        pa, ma = pa.copy(), ma.copy()
        pb, mb = b._sweep_aniso_dev(g, src, ang)
        np.testing.assert_allclose(cp.asnumpy(b._bufs["psi"]), cp.asnumpy(a._bufs["psi"]),
                                   rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(cp.asnumpy(mb), cp.asnumpy(ma), rtol=1e-12, atol=1e-15)


def test_gpu_step_current_fold_on_device_equals_host_fold():
    """Step currents folded on the device (``_step_currents_dev``) equal the
    host fold of the same angular flux: random psi, all six edge types,
    inactive cells and vacuum boundaries included."""
    cp = _cuda()
    grid, mats, mm, act = _problem((5, 6, 2), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = TriSNTransportSolver(grid, mats, mm, active=act, engine="levels", device="gpu",
                                 n_polar=4, n_azi=8, scheme="step", quadrature_check="warn")
    psi = np.random.default_rng(3).uniform(0.1, 2.0, (s.M, s.N))
    dev = s._currents_from_psi(0, cp.asarray(psi))
    host = s._currents_from_psi(0, psi)
    assert np.abs(host).max() > 0.1
    np.testing.assert_allclose(dev, host, rtol=1e-12, atol=1e-13)


def test_gpu_scb_current_fold_on_device_equals_host_fold():
    """SCB half-edge currents folded on the device (``_scb_currents_dev``,
    per (type, corner, face) family, in cell chunks) equal the host fold of
    the same corner angular flux: random psi, inactive cells and vacuum
    boundaries included, with the default and a tiny chunk size. Negative
    control (scratch, 2026-11-28): inflow term dropped -> off by O(1)."""
    cp = _cuda()
    grid, mats, mm, act = _problem((5, 6, 2), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = TriSNTransportSolver(grid, mats, mm, active=act, engine="levels", device="gpu",
                                 n_polar=4, n_azi=8, scheme="scb", scb_form="cell", quadrature_check="warn")
    K = s._scb["K"]
    psi = np.random.default_rng(4).uniform(0.1, 2.0, s.M * 3 * K)   # the sweep's flat buffer
    host = s._currents_from_psi(0, psi)
    dev = s._currents_from_psi(0, cp.asarray(psi))
    s._jh_dev = None
    dev_chunked = s._scb_currents_dev(cp.asarray(psi), chunk=5)
    assert np.abs(host).max() > 0.1
    np.testing.assert_allclose(dev, host, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(dev_chunked, host, rtol=1e-12, atol=1e-13)
