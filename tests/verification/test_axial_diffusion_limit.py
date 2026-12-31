"""``axial_diffusion_limit`` of the 2D/1D solvers against 3-D S_N (2026-12-30).

In a column of near-void the axial diffusion coefficient 1 / (3 Sigma_t) is
metres long, and diffusion along z leaks far more than the directions of the
neutrons allow. Free streaming in a long channel of width d has D of about
d / 3.
"""

import numpy as np
import pytest

from garnet import Material, TriGrid, TriSN2D1DSolver, TriSNTransportSolver
from garnet.benchmarks import hpmr_core, hpmr_problem

FUEL = Material(name="fuel", diffusion=[1 / 1.2], sigma_a=[0.02], nu_sigma_f=[0.03],
                sigma_s=[[0.38]], chi=[1.0], total=[0.4])
AIR = Material(name="air", diffusion=[1 / 0.006], sigma_a=[1e-5], nu_sigma_f=[0.0],
               sigma_s=[[0.00199]], chi=[0.0], total=[0.002])
SIDE = 6.0
WIDTH = 2 * SIDE * np.sqrt(3) / 2                     # flat to flat of the channel, cm
KW = dict(n_polar=2, n_azi=8, engine="lu")
TOL = dict(tol_k=1e-7, tol_source=1e-6)
CLOSURES = [("diffusion", "fd"), ("sp3", "fd"), ("sp3", "nodal"), ("sdp1", "nodal")]


def _core(channel):
    grid = TriGrid((6, 6, 2, 10), SIDE, 60.0)
    mmap = np.zeros(grid.shape, int)
    if channel:
        mmap[2:4, 2:4] = 1
    return grid, [FUEL, AIR], mmap


def _k(channel, limit, closure=("sp3", "nodal")):
    r = TriSN2D1DSolver(*_core(channel), axial_solver=closure[0], axial_discretization=closure[1],
                        axial_diffusion_limit=limit, **KW).solve(**TOL)
    assert r.converged
    return r.k_eff


@pytest.fixture(scope="module")
def k_sn():
    r = TriSNTransportSolver(*_core(True), bc="vacuum", **KW).solve(**TOL)
    assert r.converged
    return r.k_eff


@pytest.mark.parametrize("closure", CLOSURES, ids="-".join)
def test_an_air_channel_against_3d_sn(k_sn, closure):
    """Without the limit SP3 (nodal) is 4225 pcm below 3-D S_N, with d / 3
    917 pcm above it. Without a channel the methods differ by 197 pcm."""
    free, limited = (1e5 * (_k(True, limit, closure) - k_sn) for limit in (None, WIDTH / 3))
    print("pcm", closure, round(free), round(limited))
    assert free < -3000.0
    assert abs(limited) < 0.4 * abs(free)


def test_a_limit_above_every_coefficient_changes_nothing():
    """The fuel's D is 0.83 cm: a limit of 3 cm must not touch it, one below
    it does (broken on purpose)."""
    k = _k(False, None)
    assert _k(False, 3.0) == k
    assert abs(_k(False, 0.4) - k) > 1e-3


@pytest.mark.parametrize("limit", [0.0, -1.0, np.nan])
def test_a_limit_must_be_a_length(limit):
    with pytest.raises(ValueError, match="axial_diffusion_limit"):
        TriSN2D1DSolver(*_core(True), axial_diffusion_limit=limit, **KW)


def test_a_limit_per_cell():
    """One value in the channel and inf elsewhere is the plain limit, as that
    is above the fuel's D; in the fuel instead, it changes nothing."""
    grid, _, mmap = _core(True)
    channel = np.where(mmap == 1, WIDTH / 3, np.inf)
    k = _k(True, WIDTH / 3)
    assert _k(True, channel) == k
    assert _k(True, np.stack([channel])) == k                       # by group
    assert abs(_k(True, np.where(mmap == 0, WIDTH / 3, np.inf)) - k) > 1e-2


@pytest.mark.parametrize("refine", [1, 8])
def test_the_limits_of_the_hpmr(refine):
    """Volumes at exact area: the central cell 620 cm2 on every mesh, the pure
    air around the drums only where the mesh resolves it."""
    from garnet.benchmarks import hpmr
    from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin
    p = hpmr_problem(refine, 10, drums=0.0, data="endfb8")
    limit = hpmr.hpmr_axial_diffusion_limit(p, 9.0, 0.7)
    assert limit.shape == (11, *p.grid.shape)
    area = np.sqrt(3) / 4 * p.grid.side ** 2
    central = limit[0] == 9.0
    assert area * central[..., 0].sum() == pytest.approx(np.sqrt(3) / 2 * hpmr.PITCH ** 2)
    air = np.asarray(p.material_map) == hpmr.CENTRAL
    assert (air & ~central).any() == (refine == 8)
    body = np.asarray(p.materials[hpmr.DRUM_BE].diffusion)
    assert body[0] > 0.7 > body[-1]
    around = np.isfinite(limit[0]) & ~central
    assert around[air & ~central].all()
    for g in (0, 10):
        assert np.all(limit[g][around] == max(0.7, body[g]))
    fuel = np.asarray(p.material_map) == hpmr.FUEL
    assert np.isinf(limit[:, fuel]).all()
    with pytest.raises(ValueError, match="published"):
        hpmr.hpmr_axial_diffusion_limit(hpmr_problem(4, 10, data="placeholder", absorber="raster",
                                                     geometry="former"))


def test_the_published_hpmr_carries_its_limits():
    """to_model() of the published 3-D core sets the limits, which 2D/1D takes
    unless solver_kwargs says otherwise, also after a change of materials, on a
    refined mesh and in a transient. Broken on purpose (attribute dropped): the
    solver's limit is None. The former core and other reactors have none."""
    from garnet import SN2D1D
    from garnet import _model_transport as mt
    from garnet.benchmarks import hpmr
    from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin
    p = hpmr_problem(1, 10, drums=0.0, data="endfb8")
    p.kinetics = None                                   # the default has two groups
    limit = hpmr.hpmr_axial_diffusion_limit(p)
    core = p.to_model()
    planes = SN2D1D(n_polar=1, n_azi=4, engine="levels")

    def used(model, **solver_kwargs):
        return mt.sn2d1d_solver(model, "cpu", False, planes, solver_kwargs).axial_diffusion_limit
    np.testing.assert_array_equal(used(core), limit)
    np.testing.assert_array_equal(used(core.with_materials(list(core.materials))), limit)
    assert used(core, axial_diffusion_limit=None) is None
    assert used(core, axial_diffusion_limit=5.0) == 5.0
    _, options = mt.sn2d1d_options(core, "cpu", planes, None)             # the transient's too
    np.testing.assert_array_equal(options["axial_diffusion_limit"], limit)

    fine = core.refine(where=["central"], levels=1)
    solver = mt.mesh_solver(fine, "cpu", False, planes, None, "sn-2d1d")
    np.testing.assert_array_equal(solver.axial_diffusion_limit,
                                  limit.reshape(11, -1)[:, fine.parent])
    assert mt.mesh_solver(fine, "cpu", False, planes, dict(axial_diffusion_limit=None),
                          "sn-2d1d").axial_diffusion_limit is None
    mt.mesh_solver(fine, "cpu", False, None, None)                        # S_N has no such option

    former = hpmr_core(4, 10, data="placeholder", geometry="former")
    assert former.axial_diffusion_limit is None
    assert hpmr_core(4, data="placeholder").axial_diffusion_limit is None


def test_every_published_core_has_limits():
    """The drums painted by cell centres (absorber="raster") leave air around
    them too; smeared drums only the central cell. Without limits there
    (until 2026-12-31) k at refine 4 was more than 100 pcm off its value."""
    from garnet.benchmarks import hpmr
    from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin
    for absorber, gaps in (("raster", True), ("smeared", False)):
        p = hpmr_problem(4, 10, drums=0.0, data="endfb8", absorber=absorber)
        limit = p.axial_diffusion_limit
        air = np.asarray(p.material_map) == hpmr.CENTRAL
        np.testing.assert_array_equal(np.isfinite(limit[0]), air)
        assert np.any(limit[0][air] != hpmr.CENTRAL_AXIAL_LIMIT) == gaps


def test_a_third_of_the_width_is_the_non_local_coefficient():
    """In a long empty channel with thick walls the non-local axial coefficient
    (Larsen, Morel, Lou, M&C 2017), the mean of mu^2 times the path to the wall
    over all directions, is pi/4 times the path in the plane. Its mean over a
    convex section of area A is int l^2 db / (2 A) for the chords l, averaged
    over their directions: d/3 for a circle, 0.35 d for a hexagon. Without the
    factor pi/4 it is 27 % higher."""
    from garnet.benchmarks import hpmr

    def mean_coefficient(chords, area, step):
        return np.pi / 4 * np.mean([(l ** 2).sum() * step / (2 * area) for l in chords])
    b, step = np.linspace(-1, 1, 20001, retstep=True)
    circle = mean_coefficient([2 * np.sqrt(1 - b ** 2)], np.pi, step) / 2
    assert circle == pytest.approx(1 / 3, rel=1e-6)

    normals = np.array([(np.cos(a), np.sin(a)) for a in np.arange(6) * np.pi / 3])
    b, step = np.linspace(-1.2, 1.2, 4001, retstep=True)
    chords = []
    for angle in (np.arange(60) + 0.5) * np.pi / 180:
        across, along = normals @ (-np.sin(angle), np.cos(angle)), normals @ (np.cos(angle), np.sin(angle))
        t = (1 - np.outer(across, b)) / along[:, None]             # half-planes n.x < 1
        chords.append(np.maximum(t[along > 0].min(0) - t[along < 0].max(0), 0))
    hexagon = mean_coefficient(chords, 2 * np.sqrt(3), step) / 2
    assert hexagon == pytest.approx(0.3495, abs=5e-4)
    assert hpmr.CENTRAL_AXIAL_LIMIT / hpmr.PITCH == pytest.approx(hexagon, rel=0.05)
