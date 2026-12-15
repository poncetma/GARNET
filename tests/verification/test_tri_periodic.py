"""Periodic triangular lattices for diffusion, SP_N and SDP_N (TriGroupOperator).

``bc="periodic"`` wraps a TriGrid into a torus: down row 0 meets up row nr-1,
down column 0 meets up column nc-1 and, on prisms, layer 0 meets layer nz-1.
The wrap faces are interior faces with the interior weights. SP_N/SDP_N build
every moment's leakage with the same operator, so they wrap with it.

Exact references:

* a homogeneous torus is an infinite medium: k = k_inf exactly (7/6 here), for
  every method, in 2-D and on prisms;
* translation invariance: on a heterogeneous torus, rolling the material map by
  one rhombus row, one column or one layer gives the same k and the rolled
  flux (a missing, misplaced or mis-weighted wrap face breaks it);
* the operator: A 1 = removal (each wrap face's diagonal matches its
  coupling), the assembled matrix is A (apply) and symmetric without
  discontinuity factors, apply_transpose is its transpose with per-cell
  factors;
* an active mask: a wrap face between an active and an inactive cell takes
  mask_bc, so rolling the mask with the map leaves k unchanged;
* the Model API's steady and transient diffusion/SP_N solves are the
  low-level solvers bit for bit.

On a GPU (``GARNET_TEST_DEVICE=gpu``, the GH200 jobs) the fused stencil
kernel does the interior faces and the wrap terms follow it: the device
operator must equal the NumPy one, and a device solve the CPU solve.

Broken on purpose (each fails here): the row wrap's coupling dropped, the
column wrap coupled to the wrong column, the axial wrap's diagonal dropped,
the wrap couplings left out of apply_transpose, a masked wrap face given no
mask_bc term; on the GPU, the wrap terms left out after the fused kernel.
"""

import os

import numpy as np
import pytest

import garnet
from garnet import Kinetics, Material, TriReactor
from garnet.tri import (TriDiffusionEigenSolver, TriGrid, TriGroupOperator, TriSDP1UEigenSolver,
                        TriSDP3EigenSolver, TriSP3UEigenSolver, TriSP5EigenSolver,
                        tri_partial_currents)

FUEL = Material(name="fuel", diffusion=[1.0, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.005, 0.12], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
KINF = (0.005 + 0.02 / 0.08 * 0.12) / (0.01 + 0.02)          # 7/6, exact
ABSORBER = Material(name="absorber", diffusion=[0.8, 0.3], sigma_a=[0.03, 0.4],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.015], [0.0, 0.0]])
MODERATOR = Material(name="moderator", diffusion=[1.3, 0.25], sigma_a=[0.001, 0.02],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.05], [0.0, 0.0]])
TOL = dict(tol_k=1e-11, tol_source=1e-10)
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
ON_GPU = pytest.mark.skipif(DEVICE != "gpu", reason="GPU run only (GARNET_TEST_DEVICE=gpu)")
SOLVERS = {"diffusion": TriDiffusionEigenSolver, "sp3": TriSP3UEigenSolver,
           "sdp1": TriSDP1UEigenSolver, "sdp3": TriSDP3EigenSolver, "sp5": TriSP5EigenSolver}


def _grid(shape):
    return TriGrid(shape=shape, side=3.0, **({"height": 9.0} if len(shape) == 4 else {}))


def _lattice(shape, seed=3):
    """A heterogeneous map with no symmetry of its own."""
    rng = np.random.default_rng(seed)
    return rng.choice(3, size=shape, p=[0.6, 0.15, 0.25])


def _solve(method, shape, mmap, bc="periodic", active=None):
    g = _grid(shape)
    kw = {} if active is None else dict(active=active, mask_bc="vacuum")
    return SOLVERS[method](g, [FUEL, ABSORBER, MODERATOR], mmap, bc=bc, device="cpu",
                           **kw).solve(**TOL)


@pytest.mark.parametrize("shape", [(6, 6, 2), (4, 4, 2, 3)])
@pytest.mark.parametrize("method", list(SOLVERS))
def test_a_homogeneous_torus_is_k_infinite(method, shape):
    r = _solve(method, shape, np.zeros(shape, dtype=np.int64))
    assert r.k_eff == pytest.approx(KINF, abs=1e-9)
    flux = np.asarray(r.flux_numpy).reshape(2, -1)
    assert (flux.min(axis=1) / flux.max(axis=1) > 1 - 1e-8).all()   # flat in each group


@pytest.mark.parametrize("axis, shape", [(0, (6, 5, 2)), (1, (6, 5, 2)), (3, (4, 4, 2, 5))])
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp3"])
def test_rolling_the_lattice_around_the_torus_changes_nothing(method, axis, shape):
    mmap = _lattice(shape)
    ref = _solve(method, shape, mmap)
    rolled = _solve(method, shape, np.roll(mmap, 1, axis=axis))
    assert rolled.k_eff == pytest.approx(ref.k_eff, abs=1e-10)
    np.testing.assert_allclose(np.asarray(rolled.flux_numpy),
                               np.roll(np.asarray(ref.flux_numpy), 1, axis=axis + 1),
                               rtol=1e-7, atol=1e-12)
    # the wrap matters: the same map without it is a different problem
    vacuum = _solve(method, shape, mmap, bc="vacuum")
    assert abs(vacuum.k_eff - ref.k_eff) > 0.05


@pytest.mark.parametrize("shape", [(5, 4, 2), (3, 4, 2, 4)])
def test_the_operator_wraps_consistently(shape):
    rng = np.random.default_rng(7)
    g = _grid(shape)
    D = rng.uniform(0.5, 2.0, shape)
    removal = rng.uniform(0.01, 0.1, shape)
    op = TriGroupOperator(np, g, D, removal, bc="periodic")
    # every face is interior: A 1 = removal
    np.testing.assert_allclose(op.apply(np.ones(shape)), removal, rtol=1e-12, atol=1e-15)
    A = op.assemble().toarray()
    x = rng.normal(size=shape)
    np.testing.assert_allclose(op.apply(x).ravel(), A @ x.ravel(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(A, A.T, rtol=1e-13, atol=1e-15)
    # per-cell discontinuity factors: non-symmetric, transpose still exact
    df = rng.uniform(0.8, 1.25, shape)
    opf = TriGroupOperator(np, g, D, removal, bc="periodic", df=df)
    Af = opf.assemble().toarray()
    assert np.abs(Af - Af.T).max() > 1e-3
    np.testing.assert_allclose(opf.apply(x).ravel(), Af @ x.ravel(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(opf.apply_transpose(x).ravel(), Af.T @ x.ravel(),
                               rtol=1e-12, atol=1e-13)


def test_a_masked_wrap_face_takes_mask_bc():
    shape = (6, 6, 2)
    mmap = _lattice(shape, seed=11)
    active = np.ones(shape, bool)
    active[0, 2:4, :] = False                 # cells on the wrap seam
    active[3, :2, 1] = False
    ref = _solve("diffusion", shape, mmap, active=active)
    for axis in (0, 1):
        rolled = _solve("diffusion", shape, np.roll(mmap, 2, axis=axis),
                        active=np.roll(active, 2, axis=axis))
        assert rolled.k_eff == pytest.approx(ref.k_eff, abs=1e-10)
    # the excised cells leak (mask_bc vacuum): below the unmasked torus
    assert ref.k_eff < _solve("diffusion", shape, mmap).k_eff - 1e-3


def test_one_axis_wrapped_and_the_others_kept():
    """Rows periodic, columns vacuum: rolling rows changes nothing, rolling
    columns does."""
    shape = (6, 6, 2)
    mmap = _lattice(shape, seed=5)
    bc = ("periodic", "vacuum", "vacuum")
    ref = _solve("diffusion", shape, mmap, bc=bc)
    assert _solve("diffusion", shape, np.roll(mmap, 1, axis=0), bc=bc).k_eff == \
        pytest.approx(ref.k_eff, abs=1e-10)
    assert abs(_solve("diffusion", shape, np.roll(mmap, 1, axis=1), bc=bc).k_eff
               - ref.k_eff) > 1e-5


def test_face_walking_helpers_refuse_a_torus():
    shape = (4, 4, 2)
    op = TriGroupOperator(np, _grid(shape), np.ones(shape), np.full(shape, 0.1), bc="periodic")
    with pytest.raises(NotImplementedError, match="periodic"):
        tri_partial_currents(op, np.ones(shape), np.zeros(shape, dtype=np.int64))
    with pytest.raises(NotImplementedError, match="per-face"):
        ones = np.ones((4, 4))
        TriGroupOperator(np, _grid(shape), np.ones(shape), np.full(shape, 0.1), bc="periodic",
                         df=(ones, ones, ones[1:], ones[1:], ones[:, 1:], ones[:, 1:]))


# ------------------------------------------------------------------ Model API
@pytest.mark.parametrize("bc", ["periodic", ("periodic", "periodic", "vacuum"),
                                ("vacuum", "vacuum", "periodic")])
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp3"])
def test_model_api_is_the_low_level_solver(method, bc):
    shape = (4, 4, 2, 3)
    mmap = _lattice(shape, seed=2)
    materials = [FUEL, ABSORBER, MODERATOR]
    result = TriReactor(_grid(shape), materials, mmap, bc=bc).steady(method, device="cpu", **TOL)
    raw = SOLVERS[method](_grid(shape), materials, mmap, bc=bc, device="cpu",
                          active=np.ones(shape, bool), mask_bc="vacuum").solve(**TOL)
    assert result.k_eff == raw.k_eff
    np.testing.assert_array_equal(result.flux, np.asarray(raw.flux_numpy))


def test_periodic_diffusion_transient():
    shape = (4, 4, 2)
    kinetics = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
    reactor = TriReactor(_grid(shape), [FUEL, ABSORBER, MODERATOR], _lattice(shape),
                         bc="periodic").set_kinetics(kinetics)
    still = reactor.transient(0.03, 0.01, device="cpu", tol_step=1e-10)
    # 5e-8 measured: the floor of transient()'s default t = 0 eigen tolerance
    assert np.abs(np.asarray(still.power) - 1.0).max() < 1e-6
    # a uniform absorption increase: power falls, the same on a rolled lattice
    hot = {"fuel": FUEL.replace(sigma_a=FUEL.sigma_a * [1.0, 1.01])}
    falls = reactor.transient(0.03, 0.01, device="cpu", tol_step=1e-10,
                              materials_at=lambda t: hot if t > 0 else {})
    rolled = TriReactor(_grid(shape), [FUEL, ABSORBER, MODERATOR], np.roll(_lattice(shape), 1, 0),
                        bc="periodic").set_kinetics(kinetics)
    falls_rolled = rolled.transient(0.03, 0.01, device="cpu", tol_step=1e-10,
                                    materials_at=lambda t: hot if t > 0 else {})
    assert falls.power[-1] < 0.99
    np.testing.assert_allclose(falls_rolled.power, falls.power, rtol=1e-8)


def test_quasi_static_still_refuses_a_torus():
    shape = (4, 4, 2)
    reactor = TriReactor(_grid(shape), [FUEL], np.zeros(shape, dtype=np.int64), bc="periodic")
    reactor.set_kinetics(Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08]))
    with pytest.raises(ValueError, match="periodic lattice"):
        reactor.transient(0.04, 0.01, device="cpu",
                          time=garnet.TimeControl(quasistatic=garnet.QuasiStatic(shape_dt=0.02)))


# ------------------------------------------------------------------ GPU
@ON_GPU
@pytest.mark.parametrize("shape", [(5, 4, 2), (3, 4, 2, 4)])
def test_the_device_operator_is_the_numpy_operator(shape):
    """The fused kernel plus the wrap terms (forward and transpose, with and
    without discontinuity factors) against the NumPy slice path."""
    import cupy as cp
    from garnet import kernels
    assert kernels.use_fused(cp, "stencil")          # the path under test runs
    rng = np.random.default_rng(13)
    g = _grid(shape)
    D, removal = rng.uniform(0.5, 2.0, shape), rng.uniform(0.01, 0.1, shape)
    x = rng.normal(size=shape)
    for df in (None, rng.uniform(0.8, 1.25, shape)):
        host = TriGroupOperator(np, g, D, removal, bc="periodic", df=df)
        dev = TriGroupOperator(cp, g, cp.asarray(D), cp.asarray(removal), bc="periodic",
                               df=None if df is None else cp.asarray(df))
        xd = cp.asarray(x)
        np.testing.assert_allclose(cp.asnumpy(dev.apply(xd)), host.apply(x), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(cp.asnumpy(dev.apply_transpose(xd)), host.apply_transpose(x),
                                   rtol=1e-12, atol=1e-13)
        out = cp.empty_like(xd)                      # the out= form the solvers use
        dev.apply(xd, out=out)
        np.testing.assert_allclose(cp.asnumpy(out), host.apply(x), rtol=1e-12, atol=1e-13)


@ON_GPU
@pytest.mark.parametrize("shape", [(6, 5, 2), (4, 4, 2, 5)])
@pytest.mark.parametrize("method", ["diffusion", "sp3"])
def test_a_device_solve_on_a_torus_is_the_cpu_solve(method, shape):
    mmap = _lattice(shape)
    cpu = _solve(method, shape, mmap)
    gpu = SOLVERS[method](_grid(shape), [FUEL, ABSORBER, MODERATOR], mmap, bc="periodic",
                          device="gpu").solve(**TOL)
    assert gpu.k_eff == pytest.approx(cpu.k_eff, abs=1e-9)
    np.testing.assert_allclose(np.asarray(gpu.flux_numpy), np.asarray(cpu.flux_numpy),
                               rtol=1e-6, atol=1e-12)
