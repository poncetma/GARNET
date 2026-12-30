"""Moving precursors on triangular lattices and with the 2D/1D transient
(added 2026-12-14; plan: docs/model_api_expansion_plan.md, "Future: moving
precursors", items 3-4; user documentation: docs/precursor_drift.md).

* The lattice operator (:class:`~garnet.precursor_drift.TriPrecursorFlow`):
  a uniform in-plane field is discretely divergence-free; axial flow on
  prisms is the Cartesian column bit for bit in the precursors; flow along
  the rows converges at first order to the analytic once-through profile
  (cell averages of beta S / lambda (1 - exp(-lambda s / u)), s the path
  from the inlet edge); the level sweep and its adjoint are the LU solves;
  walls carry nothing.
* Triangular diffusion: a radial torus with axial flow is the Cartesian
  column (k to 1e-10) and converges to the analytic flat-flux k-loss
  (204.84 pcm, six U-235 families, 8 s loop).
* Triangular S_N: the same analytic loss at first order (an infinite,
  optically thin medium), a flat null transient, bit for bit at rest.
* 2D/1D (Cartesian and triangular planes, FD and nodal axial closures):
  identical layers with reflective ends and an in-plane flow are the 2-D S_N
  engine with drift (k to 1e-10, the transient power to 1e-9); with axial
  flow the null transient stays flat and a field at rest is the solver
  without flow bit for bit; checkpoints restore the march exactly.

Broken on purpose (2026-12-14), each failing here: a face normal of the
lattice flipped; the drift's emission left out of the triangular S_N
eigenproblem; chi_eff left out of the 2D/1D CMFD; the nodal refit with the
material chi; the stacked-layout index ignored.
"""

import math

import numpy as np
import pytest

from garnet import Kinetics, Material, TimeControl, TriReactor
from garnet.grid import Grid
from garnet.precursor_drift import (TRI_FACE_NORMALS, ExternalLoop, PrecursorFlow,
                                    TriPrecursorFlow)
from garnet.sn import SNTransportSolver
from garnet.sn2d1d_stepper import TransientSN2D1DSolver
from garnet.stencil import BC_REFLECTIVE
from garnet.transient import TransientSNSolver, TransientSolver
from garnet.tri import TriDiffusionEigenSolver, TriGrid, TriGroupOperator
from garnet.tri_sn import TriSNTransportSolver

BETA6 = np.array([0.00021, 0.00141, 0.00127, 0.00255, 0.00074, 0.00027])
LAM6 = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
STEADY = dict(tol_k=1e-11, tol_source=1e-10)
# a start whose own error (moving fuel, triangles: 1e-9 to 1e-8 in the power of
# the first steps with STEADY, and it varies between machines) is far below
# what the powers are compared to
START = dict(tol_k=1e-13, tol_source=1e-12)
S3 = math.sqrt(3.0)


def _velocity(grid, ux=0.0, uy=0.0, uz=0.0):
    v = np.zeros((3,) + tuple(grid.shape))
    v[0], v[1], v[2] = ux, uy, uz
    return v


def _analytic_loss(L=200.0, u=20.0, tau=8.0):
    """1 - k / k_inf of a flat flux: sum_i beta_i (1 - f_i), f_i the share
    of family i decaying in the core (core transit L / u, loop tau)."""
    tc = L / u
    a, b = np.exp(-LAM6 * tc), np.exp(-LAM6 * tau)
    return float(BETA6 @ ((1 - b) * (1 - a) / (LAM6 * tc * (1 - a * b))))


# ------------------------------------------------------------- the operator
def test_a_triangular_grid_builds_the_lattice_flow():
    g = TriGrid((3, 4, 2), 1.5, 2.0)
    flow = PrecursorFlow(g, _velocity(g, ux=1.0))
    assert type(flow) is TriPrecursorFlow and isinstance(flow, PrecursorFlow)
    with pytest.raises(ValueError, match="no z flow"):
        PrecursorFlow(g, _velocity(g, uz=1.0))
    with pytest.raises(TypeError, match="TriGrid"):
        TriPrecursorFlow(Grid((3, 1, 1), (3.0, 1.0, 1.0)), np.zeros((3, 3, 1, 1)))


@pytest.mark.parametrize("angle", [0.0, 0.7, 2.0, 4.0])
def test_a_uniform_in_plane_field_is_divergence_free(angle):
    """Face flows u . n A of a uniform field sum to zero on every triangle
    (the three outward normals of an equilateral triangle sum to zero); the
    same field given per face builds the same operator."""
    g = TriGrid((6, 7, 2, 2), 2.0, 4.0)
    ux, uy = 3.0 * math.cos(angle), 3.0 * math.sin(angle)
    flow = PrecursorFlow(g, _velocity(g, ux, uy))
    assert np.abs(flow.divergence).max() < 1e-14 * 3.0 / 2.0
    assert flow.imbalance < 1e-14 and flow.acyclic
    un = {k: n[0] * ux + n[1] * uy for k, n in TRI_FACE_NORMALS.items()}
    nr, nc, _, nz = g.shape
    faces = (np.full((nr, nc, nz), un["hyp"]), np.full((nr + 1, nc, nz), un["v"]),
             np.full((nr, nc + 1, nz), un["h"]), np.zeros((nr, nc, 2, nz + 1)))
    per_face = PrecursorFlow(g, face_velocity=faces)
    np.testing.assert_allclose(per_face.diag, flow.diag, rtol=1e-14)
    assert abs(per_face.offdiag - flow.offdiag).max() < 1e-14 * abs(flow.offdiag).max()


@pytest.mark.parametrize("shape", [(3, 4, 2), (3, 4, 2, 3)])
def test_face_flow_is_face_velocity_times_area_bit_for_bit(shape):
    """TriPrecursorFlow(face_flow=u A) is face_velocity=u bit for bit, 2-D
    and prisms, walls included (vf-1; broken on purpose: the areas applied
    to face_flow too -> fails)."""
    rng = np.random.default_rng(2)
    g = TriGrid(shape, 1.5, 6.0)
    nr, nc = shape[:2]
    tail = shape[3:]
    u = [rng.normal(size=(nr, nc) + tail), rng.normal(size=(nr + 1, nc) + tail),
         rng.normal(size=(nr, nc + 1) + tail)]
    if len(shape) == 4:
        u.append(rng.normal(size=(nr, nc, 2, shape[3] + 1)))
    fluid = np.ones(shape, bool)
    fluid[1, 1, 0] = False
    ref = PrecursorFlow(g, face_velocity=u, fluid=fluid)
    h, dz = g.side, g.dz
    areas = [h * dz] * 3 + [0.25 * S3 * h * h]
    flux = PrecursorFlow(g, face_flow=[f * a for f, a in zip(u, areas)], fluid=fluid)
    for name in ("diag", "inlet", "outlet", "divergence"):
        assert np.array_equal(getattr(flux, name), getattr(ref, name)), name
    assert (flux.offdiag != ref.offdiag).nnz == 0
    with pytest.raises(ValueError, match="exactly one of"):
        PrecursorFlow(g, face_velocity=u, face_flow=u)


def test_axial_flow_on_prisms_is_the_cartesian_column():
    nz, H, lam, beta, tau = 40, 120.0, 0.3, 0.002, 4.0
    src = np.linspace(0.5, 1.5, nz)
    g3 = TriGrid((3, 2, 2, nz), 1.5, H)
    f3 = PrecursorFlow(g3, _velocity(g3, uz=11.0), loop=ExternalLoop(transit_time=tau))
    (c3,), out3, in3 = f3.steady_precursors([beta], [lam], np.broadcast_to(src, g3.shape))
    gc = Grid((1, 1, nz), (1.0, 1.0, H))
    fc = PrecursorFlow(gc, _velocity(gc, uz=11.0), loop=ExternalLoop(transit_time=tau))
    (cc,), outc, inc = fc.steady_precursors([beta], [lam], src.reshape(1, 1, nz))
    np.testing.assert_allclose(c3, np.broadcast_to(cc.reshape(nz), g3.shape), rtol=1e-14)
    np.testing.assert_allclose(out3, outc, rtol=1e-14)
    np.testing.assert_allclose(in3, inc, rtol=1e-14)


def _profile_error(n):
    """Flow +y (along the rows) through an n x n rhombus, once through: the
    upwind cell averages against the analytic profile. The lower edge is the
    line y = x / sqrt(3) (the TriRaster frame, lattice origin 0); there are
    no flows across the vertical edges."""
    h, u, lam, beta = 30.0 / n, 10.0, 0.4, 0.003
    g = TriGrid((n, n, 2), h, 1.0)
    flow = PrecursorFlow(g, _velocity(g, uy=u))
    (c,), _, _ = flow.steady_precursors([beta], [lam], np.ones(g.shape))
    # cell vertices: O = a (0, h) + b (h sqrt(3)/2, h/2); down O, O+av, O+bv;
    # up O+av, O+bv, O+av+bv
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    av, bv = np.array([h * S3 / 2, h / 2]), np.array([0.0, h])
    O = a[..., None] * bv + b[..., None] * av
    verts = [np.stack([O, O + av, O + bv], -2), np.stack([O + av, O + bv, O + av + bv], -2)]
    m = 40                                    # sub-triangle centroids, all of equal area
    pts = []
    for i in range(m):
        for j in range(m - i):
            pts.append(((i + 1 / 3) / m, (j + 1 / 3) / m))
            if i + j < m - 1:
                pts.append(((i + 2 / 3) / m, (j + 2 / 3) / m))
    l1, l2 = np.array(pts).T
    exact = np.empty(g.shape)
    for t, V in enumerate(verts):
        P = (V[..., 0, None, :] + l1[:, None] * (V[..., 1, None, :] - V[..., 0, None, :])
             + l2[:, None] * (V[..., 2, None, :] - V[..., 0, None, :]))
        s = P[..., 1] - P[..., 0] / S3
        exact[:, :, t] = (beta / lam) * (1 - np.exp(-lam * s / u)).mean(axis=-1)
    return np.abs(c - exact).max() / exact.max()


def test_in_plane_profile_converges_at_first_order():
    e = [_profile_error(n) for n in (8, 16, 32)]
    # measured 0.153, 0.0825, 0.0429 (ratios 1.85, 1.92)
    assert e[2] < 0.05
    assert 1.75 < e[0] / e[1] < 2.1 and 1.85 < e[1] / e[2] < 2.1


def test_sweeps_adjoint_recirculation_and_walls():
    rng = np.random.default_rng(1)
    g = TriGrid((5, 4, 2, 3), 1.0, 3.0)
    v = rng.normal(size=(3,) + g.shape)
    v[2] += 3.0
    flow = PrecursorFlow(g, v)
    assert flow.acyclic
    rhs = rng.random(flow.n)
    A = flow._matrix(0.4, 1.3)
    assert np.abs(A @ flow.solve(0.4, 1.3, rhs) - rhs).max() < 1e-13
    assert np.abs(A.T @ flow.solve_transposed(0.4, 1.3, rhs) - rhs).max() < 1e-13
    # a vortex: the flow graph has cycles, the sparse LU solves it
    gv = TriGrid((6, 6, 2), 1.0, 1.0)
    from garnet.coupling import cell_centroids
    from garnet.hexraster import TriRaster
    xy = cell_centroids(gv, TriRaster(np.zeros(gv.shape, int), 1.0, (1, 1))).reshape(gv.shape + (2,))
    c = xy.reshape(-1, 2).mean(axis=0)
    vortex = np.zeros((3,) + gv.shape)
    vortex[0], vortex[1] = -(xy[..., 1] - c[1]), xy[..., 0] - c[0]
    swirl = PrecursorFlow(gv, vortex)
    assert not swirl.acyclic
    b = rng.random(swirl.n)
    assert np.abs(swirl._matrix(0.2, 1.0) @ swirl.solve(0.2, 1.0, b) - b).max() < 1e-12
    # walls: nothing reaches a non-fluid cell, nothing crosses into one
    fluid = rng.random(g.shape) > 0.3
    walled = PrecursorFlow(g, rng.normal(size=(3,) + g.shape), fluid=fluid)
    assert not np.any(walled.moving & ~fluid)


# ------------------------------------------------------ triangular diffusion
TWO_GROUP = Material(diffusion=[1.3, 0.4], sigma_a=[0.012, 0.09], nu_sigma_f=[0.007, 0.13],
                     sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
KIN6 = Kinetics(velocities=[1e7, 2e5], beta=BETA6, decay=LAM6, chi_delayed=[1.0, 0.0])


def test_triangular_diffusion_with_axial_flow_is_the_cartesian_column():
    """A radial torus of identical prisms is the 1-D column: the triangular
    operator, flow and coupling against the verified Cartesian ones."""
    nz, L = 40, 200.0
    gt = TriGrid((2, 2, 2, nz), 2.0, L)
    tri = TransientSolver(gt, lambda t: ([TWO_GROUP], np.zeros(gt.shape, int)), KIN6,
                          bc=("periodic", "periodic", "reflective"), device="cpu",
                          group_operator=TriGroupOperator, eig_solver=TriDiffusionEigenSolver,
                          precursor_flow=PrecursorFlow(gt, _velocity(gt, uz=20.0),
                                                       loop=ExternalLoop(transit_time=8.0)))
    rt = tri.solve(t_end=0.2, dt=0.1, tol_step=1e-10, steady_kwargs=TIGHT)
    gc = Grid((1, 1, nz), (1.0, 1.0, L))
    col = TransientSolver(gc, lambda t: ([TWO_GROUP], np.zeros(gc.shape, int)), KIN6,
                          bc=BC_REFLECTIVE, device="cpu",
                          precursor_flow=PrecursorFlow(gc, _velocity(gc, uz=20.0),
                                                       loop=ExternalLoop(transit_time=8.0)))
    rc = col.solve(t_end=0.2, dt=0.1, tol_step=1e-10, steady_kwargs=TIGHT)
    assert rt.k0 == pytest.approx(rc.k0, rel=1e-10)                # measured 4.3e-12
    # eight triangles per column cell: the same power, an eighth per cell
    np.testing.assert_allclose(rt.precursor_outlet[-1], rc.precursor_outlet[-1] / 8, rtol=1e-8)
    assert np.abs(np.asarray(rt.power) - 1.0).max() < 1e-9


def test_triangular_diffusion_converges_to_the_analytic_loss():
    m = Material(diffusion=[1e4], sigma_a=[0.01], nu_sigma_f=[0.0102], sigma_s=[[0.0]], chi=[1.0])
    kin = Kinetics(velocities=[2e5], beta=BETA6, decay=LAM6, chi_delayed=[1.0])
    exact = _analytic_loss()
    assert 1e5 * exact == pytest.approx(204.84, abs=0.01)
    errors = []
    for nz in (100, 200):
        g = TriGrid((2, 2, 2, nz), 2.0, 200.0)
        s = TransientSolver(g, lambda t: ([m], np.zeros(g.shape, int)), kin, bc="periodic",
                            device="cpu", group_operator=TriGroupOperator,
                            eig_solver=TriDiffusionEigenSolver,
                            precursor_flow=PrecursorFlow(g, _velocity(g, uz=20.0),
                                                         loop=ExternalLoop(transit_time=8.0)))
        r = s.solve(t_end=0.1, dt=0.1, tol_step=1e-8, steady_kwargs=TIGHT)
        errors.append(abs((1 - r.k0 / 1.02) / exact - 1))
    # measured 1.51e-3 and 7.56e-4
    assert errors[1] < 1e-3 and 1.9 < errors[0] / errors[1] < 2.1


# ------------------------------------------------------- triangular S_N
def _thin_sn(nz):
    """One group, Sigma_t = 1e-4 / cm: a 200 cm torus is optically thin, the
    flux flat, k_inf = 1.02."""
    g = TriGrid((2, 2, 2, nz), 2.0, 200.0)
    m = Material(diffusion=[1.0 / 3e-4], sigma_a=[1e-4], nu_sigma_f=[1.02e-4],
                 sigma_s=[[0.0]], chi=[1.0])
    kin = Kinetics(velocities=[2e5], beta=BETA6, decay=LAM6, chi_delayed=[1.0])
    s = TransientSNSolver(g, lambda t: ([m], np.zeros(g.shape, int)), kin,
                          engine_cls=TriSNTransportSolver, bc=("periodic", "periodic"),
                          device="cpu", n_polar=1, n_azi=4, engine="lu",
                          precursor_flow=PrecursorFlow(g, _velocity(g, uz=20.0),
                                                       loop=ExternalLoop(transit_time=8.0)))
    return s.solve(t_end=0.2, dt=0.1, tol_step=1e-9, time=TimeControl(scheme="backward-euler"),
                   steady_kwargs=STEADY)


def test_triangular_sn_converges_to_the_analytic_loss():
    exact = _analytic_loss()
    runs = [_thin_sn(nz) for nz in (50, 100)]
    errors = [abs((1 - r.k0 / 1.02) / exact - 1) for r in runs]
    # measured 3.03e-3 and 1.51e-3 (the triangular diffusion: 1.51e-3 at 100)
    assert errors[1] < 1.7e-3 and 1.9 < errors[0] / errors[1] < 2.1
    assert max(np.abs(np.asarray(r.power) - 1.0).max() for r in runs) < 1e-10


# ------------------------------------------- in-plane flow: 2D/1D against 2-D S_N
def _mat(st, ss, nsf):
    st, ss = np.array(st), np.array(ss)
    return Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1), nu_sigma_f=np.array(nsf),
                    sigma_s=ss, total=st, chi=np.array([1.0, 0.0]))


FUEL = _mat([0.22, 1.0], [[0.19, 0.022], [0.0, 0.88]], [0.009, 0.29])
HOT = _mat([0.22, 1.0], [[0.19, 0.022], [0.0, 0.875]], [0.009, 0.29])
REFL = _mat([0.085, 0.22], [[0.068, 6e-5], [0.0, 0.035]], [0.0, 0.0])
MATS = [FUEL, REFL, HOT]
KIN2 = Kinetics(velocities=[1e7, 3e5], beta=[0.0012, 0.0024], decay=[0.08, 1.2],
                chi_delayed=[1.0, 0.0])
STEP = dict(t_end=0.1, dt=0.025, tol_step=1e-10, time=TimeControl(scheme="bdf2"),
            steady_kwargs=STEADY)


def _hot_at(plane_map):
    def at(t):
        m = plane_map.copy()
        m[m == 0] = 2 if t > 0 else 0
        return m
    return at


def _layers(field, nz):
    return np.repeat(np.asarray(field)[..., None], nz, axis=-1)


def _cartesian_channel():
    nx, ny, h = 8, 5, 4.0
    mm = np.ones((nx, ny), int)
    mm[:, 1:4] = 0                                    # a fuel channel along x
    return mm, h


@pytest.mark.parametrize("axial", ["fd", "nodal"])
def test_cartesian_2d1d_layers_are_the_2d_sn_engine_with_drift(axial):
    """Identical layers, reflective ends, the same in-plane flow in every
    layer: every plane is the 2-D S_N engine's problem (garnet.sn, as
    test_cart_2d1d's z-invariant case), drift and loop included."""
    mm, h = _cartesian_channel()
    nx, ny = mm.shape
    nz = 3
    at = _hot_at(mm)
    g2 = Grid((nx, ny, 1), (nx * h, ny * h, 1.0))
    flow2 = PrecursorFlow(g2, _velocity(g2, ux=30.0), fluid=(mm == 0)[..., None],
                          loop=ExternalLoop(transit_time=2.0))
    two_d = TransientSNSolver(g2, lambda t: (MATS, at(t)[..., None]), KIN2,
                              engine_cls=SNTransportSolver, bc="vacuum", device="cpu",
                              precursor_flow=flow2, n_polar=2, n_azi=8).solve(**STEP)
    g3 = Grid((nx, ny, nz), (nx * h, ny * h, 15.0))
    flow3 = PrecursorFlow(g3, _velocity(g3, ux=30.0), fluid=_layers(mm == 0, nz),
                          loop=ExternalLoop(transit_time=2.0))
    stacked = TransientSN2D1DSolver(g3, lambda t: (MATS, _layers(at(t), nz)), KIN2,
                                    precursor_flow=flow3, axial_bc="reflective", n_polar=2,
                                    n_azi=8, axial_discretization=axial).solve(**STEP)
    assert stacked.k0 == pytest.approx(two_d.k0, rel=1e-10)        # measured 2.8e-12
    np.testing.assert_allclose(stacked.power, two_d.power, rtol=1e-9)   # 8.8e-11
    # the same concentrations, spread over nz layers by the power normalization
    np.testing.assert_allclose(np.asarray(stacked.precursor_outlet[-1]) * nz,
                               two_d.precursor_outlet[-1], rtol=1e-8)
    assert stacked.power[-1] < 0.1                       # a real transient


def _tri_band():
    nr, nc, h = 6, 6, 4.0
    mm = np.ones((nr, nc, 2), int)
    mm[:, 2:4, :] = 0                                 # a fuel band along the rows (+y)
    return mm, h


@pytest.mark.parametrize("axial", ["fd", "nodal"])
def test_triangular_2d1d_layers_are_the_2d_sn_engine_with_drift(axial):
    """The same on triangular planes (the 2D/1D engine's stacking with gap
    rows: the drift's stacked-layout index)."""
    mm, h = _tri_band()
    nz = 3
    # with tol_step 1e-10 the powers agree to 1.1e-9, with STEADY to 1.6e-9
    tight = dict(STEP, tol_step=1e-11, steady_kwargs=START)
    at = _hot_at(mm)
    g2 = TriGrid(mm.shape, h, 1.0)
    flow2 = PrecursorFlow(g2, _velocity(g2, uy=30.0), fluid=mm == 0,
                          loop=ExternalLoop(transit_time=2.0))
    two_d = TransientSNSolver(g2, lambda t: (MATS, at(t)), KIN2, engine_cls=TriSNTransportSolver,
                              bc="vacuum", device="cpu", precursor_flow=flow2,
                              n_polar=2, n_azi=8).solve(**tight)
    g3 = TriGrid(mm.shape + (nz,), h, 15.0)
    flow3 = PrecursorFlow(g3, _velocity(g3, uy=30.0), fluid=_layers(mm == 0, nz),
                          loop=ExternalLoop(transit_time=2.0))
    stacked = TransientSN2D1DSolver(g3, lambda t: (MATS, _layers(at(t), nz)), KIN2,
                                    precursor_flow=flow3, axial_bc="reflective", n_polar=2,
                                    n_azi=8, axial_discretization=axial).solve(**tight)
    assert stacked.k0 == pytest.approx(two_d.k0, rel=1e-10)        # measured 1.2e-13
    np.testing.assert_allclose(stacked.power, two_d.power, rtol=1e-9)   # 5.4e-11
    np.testing.assert_allclose(np.asarray(stacked.precursor_outlet[-1]) * nz,
                               two_d.precursor_outlet[-1], rtol=1e-8)


def test_triangular_sn_at_rest_is_the_solver_without_flow():
    mm, h = _tri_band()
    at = _hot_at(mm)
    g2 = TriGrid(mm.shape, h, 1.0)

    def run(flow):
        return TransientSNSolver(g2, lambda t: (MATS, at(t)), KIN2,
                                 engine_cls=TriSNTransportSolver, bc="vacuum", device="cpu",
                                 precursor_flow=flow, n_polar=2, n_azi=8).solve(**STEP)
    plain = run(None)
    still = run(PrecursorFlow(g2, _velocity(g2), fluid=mm == 0, loop=ExternalLoop(2.0)))
    moving = run(PrecursorFlow(g2, _velocity(g2, uy=30.0), fluid=mm == 0, loop=ExternalLoop(2.0)))
    assert still.k0 == plain.k0
    np.testing.assert_array_equal(still.power, plain.power)
    # measured 238.06 pcm (235.7 with the step scheme, the default until
    # 2026-12-29): the drift matters in these comparisons
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 == pytest.approx(238.06, abs=1.0)


# ----------------------------------------------------- axial flow in 2D/1D
def _axial_core(kind):
    nz = 12
    if kind == "cartesian":
        g = Grid((5, 5, nz), (20.0, 20.0, 120.0))
        mm = np.ones(g.shape, int)
        mm[1:4, 1:4] = 0
    else:
        g = TriGrid((5, 5, 2, nz), 4.0, 120.0)
        mm = np.ones(g.shape, int)
        mm[1:4, 1:4] = 0
    return g, mm


# measured drift effects (pcm) and null-transient floors at tol_step; the
# triangles with the corner SCB, the default since 2026-12-29 (step: 137.08 and
# 130.57; k0 0.330 against 0.440 with the corners and 0.407 on a refined mesh)
AXIAL_CASES = {("cartesian", "fd"): (137.31, 1e-10), ("cartesian", "nodal"): (133.55, 1e-8),
               ("triangular", "fd"): (138.34, 1e-10), ("triangular", "nodal"): (134.35, 1e-7)}


@pytest.mark.parametrize("kind,axial", list(AXIAL_CASES))
def test_2d1d_axial_flow_null_transient_and_rest(kind, axial):
    """Upward flow through the fuel columns with a loop: the t = 0 state is
    the march's equilibrium (a null transient stays at P = 1 to its step
    tolerance, as without flow), and a field at rest is the solver without
    flow bit for bit. The nodal refit takes the eigenproblem's chi_eff: with
    the material chi the Cartesian null transient drifted 7.2e-3."""
    effect, tol = AXIAL_CASES[(kind, axial)]
    g, mm = _axial_core(kind)

    def run(u):
        flow = None if u is None else PrecursorFlow(g, _velocity(g, uz=u), fluid=mm == 0,
                                                    loop=ExternalLoop(transit_time=3.0))
        return TransientSN2D1DSolver(g, lambda t: (MATS, mm), KIN2, precursor_flow=flow,
                                     axial_bc="vacuum", n_polar=2, n_azi=8,
                                     axial_discretization=axial).solve(
            t_end=0.3, dt=0.025, tol_step=tol, time=TimeControl(scheme="bdf2"),
            # START is out of the Cartesian engine's reach (with the AMG CMFD)
            steady_kwargs=START if kind == "triangular" else STEADY)
    plain, still, moving = run(None), run(0.0), run(40.0)
    if kind == "cartesian":
        assert still.k0 == plain.k0
        np.testing.assert_array_equal(still.power, plain.power)
    else:
        # two builds of the triangular 2D/1D path are not bit-equal on some
        # CPUs, flow or no flow (issue #6: 3e-16 in k on Grace, job 909117)
        assert still.k0 == pytest.approx(plain.k0, rel=1e-9)
        np.testing.assert_allclose(still.power, plain.power, rtol=1e-9)
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 == pytest.approx(effect, abs=0.5)
    floor = np.abs(np.asarray(plain.power) - 1.0).max()
    assert np.abs(np.asarray(moving.power) - 1.0).max() < max(3 * floor, 30 * tol)


def test_2d1d_checkpoint_with_drift_restores_the_march():
    """The delay line joins the 2D/1D checkpoint: a rollback over discarded
    steps and a fresh stepper restored from the bytes continue the march."""
    mm, h = _cartesian_channel()
    nx, ny = mm.shape
    nz = 3
    at = _hot_at(mm)
    g3 = Grid((nx, ny, nz), (nx * h, ny * h, 15.0))
    flow = PrecursorFlow(g3, _velocity(g3, ux=30.0), fluid=_layers(mm == 0, nz),
                         loop=ExternalLoop(transit_time=0.06))

    def stepper():
        s = TransientSN2D1DSolver(g3, lambda t: (MATS, _layers(at(t), nz)), KIN2,
                                  precursor_flow=flow, axial_bc="reflective", n_polar=2,
                                  n_azi=8).stepper(tol_step=1e-10, steady_kwargs=STEADY,
                                                   time_scheme="bdf2")
        s.initialize(0.02)
        return s
    whole = stepper()
    for _ in range(5):
        whole.advance(0.02)
    first = stepper()
    for _ in range(2):
        first.advance(0.02)
    snapshot, data = first.save_state(), first.state_to_bytes()
    for _ in range(2):
        first.advance(0.02)
    first.restore_state(snapshot)
    fresh = stepper()
    fresh.restore_state(fresh.state_from_bytes(data))
    for march in (first, fresh):
        for _ in range(3):
            march.advance(0.02)
        np.testing.assert_allclose(march.result().power, whole.result().power, rtol=1e-12)
        np.testing.assert_allclose(march.result().precursor_inlet[-1],
                                   whole.result().precursor_inlet[-1], rtol=1e-12)


# ------------------------------------------------------------ the model API
@pytest.mark.parametrize("method", ["sn-2d1d", "sn", "diffusion"])
def test_a_tri_reactor_steps_with_drift(method):
    """TriReactor.stepper(precursor_flow=...) on prisms (2D/1D) and on the
    2-D lattice (S_N, diffusion): the drift lowers k0, the loop is traced,
    and the null march stays at P = 1."""
    mm, h = _tri_band()
    nz = 3 if method == "sn-2d1d" else None
    grid = TriGrid(mm.shape + ((nz,) if nz else ()), h, 15.0 if nz else 1.0)
    fuel_map = _layers(mm, nz) if nz else mm
    flow = PrecursorFlow(grid, _velocity(grid, uy=30.0), fluid=fuel_map == 0,
                         loop=ExternalLoop(transit_time=2.0))
    reactor = TriReactor(grid, [FUEL, REFL], fuel_map).set_kinetics(KIN2)
    options = dict(device="cpu", method=method, tol_step=1e-9)
    if method != "diffusion":
        options["steady_kwargs"] = STEADY

    def march(f):
        s = reactor.stepper(0.05, 0.025, precursor_flow=f, **options)
        s.advance(0.025)
        s.advance(0.025)
        return s
    plain, moving = march(None).result(), march(flow).result()
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 > 100.0
    result = moving
    assert len(result.precursor_outlet) == 3
    assert np.abs(np.asarray(result.power) - 1.0).max() < 1e-7


# -------------------------------------------------------------- refusals
def test_unsupported_combinations_are_refused():
    g = Grid((4, 3, 2), (8.0, 6.0, 4.0))
    flow = PrecursorFlow(g, _velocity(g, ux=1.0))
    mm = np.zeros(g.shape, int)
    with pytest.raises(NotImplementedError, match="2D/1D transient"):
        TransientSNSolver(g, lambda t: ([FUEL], mm), KIN2, engine_cls=SNTransportSolver,
                          bc="vacuum", precursor_flow=flow, n_polar=2, n_azi=4).solve(
            t_end=0.1, dt=0.1)
    # a 2D/1D eigenproblem carries the drift in the fission spectrum: the
    # precursors must stay in cells that fission
    mmr, h = _cartesian_channel()
    g3 = Grid(mmr.shape + (2,), (mmr.shape[0] * h, mmr.shape[1] * h, 10.0))
    everywhere = PrecursorFlow(g3, _velocity(g3, ux=30.0), loop=ExternalLoop(transit_time=2.0))
    with pytest.raises(ValueError, match="without fission"):
        TransientSN2D1DSolver(g3, lambda t: (MATS, _layers(mmr, 2)), KIN2,
                              precursor_flow=everywhere, axial_bc="reflective",
                              n_polar=2, n_azi=8).solve(t_end=0.025, dt=0.025)
    with pytest.raises(TypeError, match="PrecursorFlow"):
        TransientSN2D1DSolver(g3, lambda t: (MATS, _layers(mmr, 2)), KIN2, precursor_flow=1.0)


# ------------------------------------------------------------------ GPU
def test_gpu_equals_cpu():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU device")
    except Exception as exc:                                # no CuPy or no runtime
        pytest.skip(f"GPU unavailable: {exc}")
    mm, h = _tri_band()
    nz = 3
    at = _hot_at(mm)
    g3 = TriGrid(mm.shape + (nz,), h, 15.0)
    flow = PrecursorFlow(g3, _velocity(g3, uy=30.0), fluid=_layers(mm == 0, nz),
                         loop=ExternalLoop(transit_time=2.0))
    runs = {}
    for device in ("cpu", "gpu"):
        runs[device] = TransientSN2D1DSolver(
            g3, lambda t: (MATS, _layers(at(t), nz)), KIN2, precursor_flow=flow,
            axial_bc="vacuum", n_polar=2, n_azi=8, device=device).solve(**STEP)
    assert runs["gpu"].k0 == pytest.approx(runs["cpu"].k0, rel=1e-9)
    np.testing.assert_allclose(runs["gpu"].power, runs["cpu"].power, rtol=1e-7)
    g2 = TriGrid(mm.shape, h, 1.0)
    flow2 = PrecursorFlow(g2, _velocity(g2, uy=30.0), fluid=mm == 0,
                          loop=ExternalLoop(transit_time=2.0))
    for device in ("cpu", "gpu"):
        runs["2d-" + device] = TransientSNSolver(
            g2, lambda t: (MATS, at(t)), KIN2, engine_cls=TriSNTransportSolver, bc="vacuum",
            device=device, precursor_flow=flow2, n_polar=2, n_azi=8).solve(**STEP)
    assert runs["2d-gpu"].k0 == pytest.approx(runs["2d-cpu"].k0, rel=1e-9)
    np.testing.assert_allclose(runs["2d-gpu"].power, runs["2d-cpu"].power, rtol=1e-7)


@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_a_moving_fuel_step_gives_up_a_rebalance_that_does_not_apply(scheme, monkeypatch):
    """The first step after the insertion: the core balance has no positive
    factor (Fx - W(delta) < 0), and the clamped rebalance, always on with moving
    fuel, fights the Anderson mixing: 52 sweeps (step), 270 (corner SCB, over
    the 200 allowed), against 26 and 30 without it. Same power."""
    from garnet._step_kernel import FixedPointDriver
    from garnet.transient import StepNotConverged
    mm, h = _tri_band()
    at = _hot_at(mm)
    g2 = TriGrid(mm.shape, h, 1.0)

    def step(**kw):
        return TransientSNSolver(
            g2, lambda t: (MATS, at(t)), KIN2, engine_cls=TriSNTransportSolver, bc="vacuum",
            device="cpu", n_polar=2, n_azi=8, scheme=scheme,
            precursor_flow=PrecursorFlow(g2, _velocity(g2, uy=30.0), fluid=mm == 0,
                                         loop=ExternalLoop(2.0))
            ).solve(**dict(STEP, t_end=STEP["dt"], max_sweeps=400), **kw)
    good = step()
    solve = FixedPointDriver.solve
    monkeypatch.setattr(FixedPointDriver, "solve", lambda self, *a, **kw: solve(
        self, *a, **dict(kw, rebalance_fallback=False)))
    assert good.step_iterations[0] <= 35
    try:
        kept = step()
    except StepNotConverged:            # or it diverges, on the last digits of the start (scb)
        return
    assert kept.step_iterations[0] >= 45
    assert good.power[-1] == pytest.approx(kept.power[-1], rel=1e-8)
