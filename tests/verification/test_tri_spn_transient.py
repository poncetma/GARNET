"""SP_N and SDP_N transients on triangular lattices (added 2026-12-14).

The transients take the triangular moment stencil (TriGroupOperator, as the
steady TriSP*/TriSDP* solvers do) and the model routes a TriReactor's
``transient(method=...)`` / ``stepper(method=...)`` to them:

* every method starts from ``steady(method)``'s state (k0 equal) and equals
  the hand-built solver bit for bit; SP1 is the triangular diffusion
  transient;
* "sp3" on triangles is :class:`~garnet.transient.TransientSP3Solver`, the
  block form of the steady TriSP3EigenSolver: the U-form of order 1 carries
  another per-moment vacuum term there (k0 2.5 pcm off ``steady("sp3")`` on
  the hex core below). Where no vacuum term enters (a periodic lattice) or
  both carry the coupled Marshak one (Cartesian), block and U-form agree --
  to 4e-11 in k and 1.4e-8 in power, independent of the tolerances, exactly
  as SDP1's block and U-form transients do;
* a homogeneous periodic lattice keeps k_inf (7/6) and a flat null march;
* moving precursors: a radial torus of prisms with axial flow is the
  Cartesian column, every order (k to 1e-10, the 1/8 per-cell share of the
  outlet), null transients flat.

Broken on purpose (2026-12-14), each failing here: the structured stencil
on the triangular grid (op_cls dropped); the tri "sp3" mapped to the
U-form; the steady eigen solver of the march without the triangular
stencil.
"""

import numpy as np
import pytest

from garnet import HexLattice, Kinetics, Material, TriReactor
from garnet.grid import Grid
from garnet.precursor_drift import ExternalLoop, PrecursorFlow
from garnet.stencil import BC_REFLECTIVE
from garnet.transient import (TransientSDP1Solver, TransientSDPNSolver, TransientSP3Solver,
                              TransientSPNSolver)
from garnet.tri import TriGrid

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                total=[0.24, 0.83])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]], total=[0.26, 1.11])
HOT = FUEL.replace(name="fuel", sigma_a=[0.010, 0.0795])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
STEP = dict(t_end=0.03, dt=0.01, tol_step=1e-10)
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)

METHODS = {"sp1": (TransientSPNSolver, dict(order=0)), "sp3": (TransientSP3Solver, {}),
           "sp5": (TransientSPNSolver, dict(order=2)), "sp7": (TransientSPNSolver, dict(order=3)),
           "sdp1": (TransientSDP1Solver, {}), "sdp2": (TransientSDPNSolver, dict(order=2)),
           "sdp3": (TransientSDPNSolver, dict(order=3))}


@pytest.fixture(scope="module")
def core():
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .set_kinetics(KIN).build())


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


@pytest.mark.parametrize("method", list(METHODS))
def test_a_tri_reactor_transient_is_the_hand_built_solver(core, method):
    result = core.transient(**STEP, method=method, materials_at=_hot, device="cpu",
                            steady_kwargs=TIGHT)
    hot = core.with_materials({"fuel": HOT})

    def problem(t):
        return ((hot if t > 0 else core).materials, core.material_map)

    cls, kw = METHODS[method]
    raw = cls(core.grid, problem, KIN, bc=core.bc, active=core.active, mask_bc=core.mask_bc,
              device="cpu", **kw).solve(**STEP, steady_kwargs=TIGHT)
    np.testing.assert_array_equal(result.power, raw.power)
    assert result.method == method and result.power[-1] > 2.5
    # the same steady state as steady(method): measured bit for bit
    k = core.steady(method, device="cpu", **TIGHT).k_eff
    assert result.k0 == pytest.approx(k, abs=1e-12)


def test_sp1_is_the_triangular_diffusion_transient(core):
    sp1 = core.transient(**STEP, method="sp1", materials_at=_hot, device="cpu",
                         steady_kwargs=TIGHT)
    diffusion = core.transient(**STEP, materials_at=_hot, device="cpu", steady_kwargs=TIGHT)
    assert sp1.k0 == pytest.approx(diffusion.k0, rel=1e-12)
    # Two code paths each converged to tol_step 1e-10: 4.7e-14 apart on x86,
    # 2.4e-11 on Grace (job 910315)
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=1e-9)


def test_the_u_form_is_another_vacuum_term_on_triangles(core):
    """Why "sp3" maps to the block on triangles: the U-form SP3 transient
    starts 2.1e-5 in k away from steady("sp3") (the block's per-moment
    Robin term against the U-form's)."""
    u_form = TransientSPNSolver(core.grid, lambda t: (core.materials, core.material_map), KIN,
                                bc=core.bc, active=core.active, mask_bc=core.mask_bc,
                                device="cpu", order=1).solve(t_end=0.01, dt=0.01,
                                                             steady_kwargs=TIGHT)
    k = core.steady("sp3", device="cpu", **TIGHT).k_eff
    assert 1e-5 < abs(u_form.k0 - k) < 1e-4                    # measured 2.13e-5


@pytest.mark.parametrize("method", ["sdp3", "sp5"])
def test_quasi_static_shapes_on_triangles_are_the_full_transient_at_shape_dt_dt(core, method):
    """TimeControl(quasistatic=...) with SP_N/SDP_N shapes on a TriReactor
    (the shape eigen solver takes the triangular stencil too): with
    shape_dt == dt IQS is the full transient -- measured 2.1e-8 (SDP3) and
    1.7e-9 (SP5), as on Cartesian grids (1.2e-8 SDP3, 2.7e-9 SP3)."""
    from garnet import QuasiStatic, TimeControl
    kw = dict(method=method, materials_at=_hot, device="cpu", steady_kwargs=TIGHT)
    full = core.transient(0.03, 0.01, tol_step=1e-11, **kw)
    iqs = core.transient(0.03, 0.01, time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)),
                         iqs_kwargs={"tol_step": 1e-11}, **kw)
    assert full.power[-1] > 2.5
    np.testing.assert_allclose(iqs.power, full.power, rtol=1e-7)
    # the triangular "sp3" is the two-moment block, which IQS does not take
    # (as sdp1)
    with pytest.raises(NotImplementedError, match="on triangles not sp3"):
        core.transient(0.03, 0.01, method="sp3", materials_at=_hot, device="cpu",
                       time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)))


F2 = Material(name="f", diffusion=[1.3, 0.4], sigma_a=[0.012, 0.09], nu_sigma_f=[0.007, 0.13],
              sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0], total=[0.25, 0.9])
A2 = Material(name="a", diffusion=[1.1, 0.3], sigma_a=[0.02, 0.3], nu_sigma_f=[0.0, 0.0],
              sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0], total=[0.3, 1.2])
H2 = F2.replace(sigma_a=[0.012, 0.0895])
KIN2 = Kinetics(velocities=[1e7, 2e5], beta=[0.0012, 0.0024], decay=[0.08, 1.2],
                chi_delayed=[1.0, 0.0])


# SDP1's block carries no Marshak term (only the SP3 variant does), its
# U-form does: Cartesian with vacuum faces compares SP3 alone
@pytest.mark.parametrize("block,lattice", [(TransientSP3Solver, "periodic triangles"),
                                           (TransientSDP1Solver, "periodic triangles"),
                                           (TransientSP3Solver, "Cartesian with Marshak")])
def test_block_and_u_form_agree_where_the_boundary_is_exact(block, lattice):
    if lattice == "periodic triangles":
        grid, bc = TriGrid((4, 4, 2), 3.0, 1.0), "periodic"
    else:
        grid = Grid((6, 6, 1), (18.0, 18.0, 1.0))
        bc = (("reflective", "vacuum"), ("reflective", "vacuum"), "reflective")
    mm = np.zeros(grid.shape, int)
    mm[1, 1] = 1

    def problem(t):
        m = mm.copy()
        m[2:, 2:][m[2:, 2:] == 0] = 2 if t > 0 else 0
        return [F2, A2, H2], m
    run = dict(t_end=0.05, dt=0.01, tol_step=1e-11, steady_kwargs=TIGHT)
    a = block(grid, problem, KIN2, bc=bc, device="cpu").solve(**run)
    u_cls = TransientSPNSolver if block is TransientSP3Solver else TransientSDPNSolver
    b = u_cls(grid, problem, KIN2, bc=bc, device="cpu", order=1).solve(**run)
    # measured 4e-11 and 6e-11 in k, 1.4e-8 and 2.7e-8 in power, for SP3 and
    # SDP1 alike and at tol_step 1e-10 to 1e-13
    assert a.k0 == pytest.approx(b.k0, rel=1e-9)
    np.testing.assert_allclose(a.power, b.power, rtol=1e-7)
    assert a.power[-1] > 1.3


@pytest.mark.parametrize("method", ["sp3", "sdp3", "sp5"])
def test_a_homogeneous_periodic_lattice_keeps_k_inf(method):
    """Flat flux on a torus: k_inf = (0.005 + 0.02 / 0.08 * 0.12) / 0.03 = 7/6
    for every angular order, and the null march stays flat."""
    fuel = Material(name="fuel", diffusion=[1.0, 0.4], sigma_a=[0.01, 0.08],
                    nu_sigma_f=[0.005, 0.12], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
    grid = TriGrid((4, 4, 2, 3), 2.0, 6.0)
    reactor = TriReactor(grid, [fuel], np.zeros(grid.shape, dtype=np.int64),
                         bc="periodic").set_kinetics(KIN)
    result = reactor.transient(0.03, 0.01, method=method, device="cpu", tol_step=1e-10,
                               steady_kwargs=TIGHT)
    assert result.k0 == pytest.approx(7.0 / 6.0, rel=1e-10)
    assert np.abs(np.asarray(result.power) - 1.0).max() < 1e-9


@pytest.mark.parametrize("cls,kw", [(TransientSP3Solver, {}), (TransientSDP1Solver, {}),
                                    (TransientSPNSolver, dict(order=1)),
                                    (TransientSDPNSolver, dict(order=3)),
                                    (TransientSPNSolver, dict(order=2))],
                         ids=["sp3-block", "sdp1", "sp3-u", "sdp3", "sp5"])
def test_drift_on_a_torus_of_prisms_is_the_cartesian_column(cls, kw):
    nz, L = 30, 150.0
    gt = TriGrid((2, 2, 2, nz), 2.0, L)
    gc = Grid((1, 1, nz), (1.0, 1.0, L))

    def flow(grid):
        v = np.zeros((3,) + grid.shape)
        v[2] = 20.0
        return PrecursorFlow(grid, v, loop=ExternalLoop(transit_time=5.0))
    run = dict(t_end=0.2, dt=0.1, tol_step=1e-10, steady_kwargs=TIGHT)
    tri = cls(gt, lambda t: ([F2], np.zeros(gt.shape, int)), KIN2,
              bc=("periodic", "periodic", "reflective"), device="cpu",
              precursor_flow=flow(gt), **kw).solve(**run)
    col = cls(gc, lambda t: ([F2], np.zeros(gc.shape, int)), KIN2, bc=BC_REFLECTIVE,
              device="cpu", precursor_flow=flow(gc), **kw).solve(**run)
    plain = cls(gt, lambda t: ([F2], np.zeros(gt.shape, int)), KIN2,
                bc=("periodic", "periodic", "reflective"), device="cpu", **kw).solve(
        t_end=0.1, dt=0.1, steady_kwargs=TIGHT)
    assert tri.k0 == pytest.approx(col.k0, rel=1e-10)                  # measured <= 3.5e-12
    np.testing.assert_allclose(tri.precursor_outlet[-1], np.asarray(col.precursor_outlet[-1]) / 8,
                               rtol=1e-8)
    assert 1e5 * (plain.k0 - tri.k0) / plain.k0 == pytest.approx(74.22, abs=0.05)
    assert np.abs(np.asarray(tri.power) - 1.0).max() < 1e-9


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_a_tri_reactor_stepper_with_drift(method):
    """Model.stepper(method=..., precursor_flow=...) on a TriReactor: the
    unified march with the drift (2-D lattice, a fuel band along the rows)."""
    mm = np.ones((6, 6, 2), int)
    mm[:, 2:4, :] = 0
    grid = TriGrid(mm.shape, 4.0, 1.0)
    fuel = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                    nu_sigma_f=[0.009, 0.29], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                    total=[0.24, 0.83])
    v = np.zeros((3,) + grid.shape)
    v[1] = 30.0
    flow = PrecursorFlow(grid, v, fluid=mm == 0, loop=ExternalLoop(transit_time=2.0))
    reactor = TriReactor(grid, [fuel, REFL], mm).set_kinetics(KIN2)

    def march(f):
        s = reactor.stepper(0.05, 0.025, device="cpu", method=method, precursor_flow=f,
                            tol_step=1e-10, steady_kwargs=TIGHT)
        s.advance(0.025)
        s.advance(0.025)
        return s.result()
    plain, moving = march(None), march(flow)
    # measured 237.7 (sp3) and 237.8 pcm (sdp3)
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 == pytest.approx(237.8, abs=0.5)
    assert len(moving.precursor_outlet) == 3
    # null marches: 3.0e-8 and 5.6e-9 with flow, 3.8e-9 and 1.9e-8 without
    # (this lattice's floor, the same at tol_step 1e-9 and 1e-10)
    assert np.abs(np.asarray(moving.power) - 1.0).max() < 1e-7
