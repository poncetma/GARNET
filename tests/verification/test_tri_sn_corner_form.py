"""SCB with scb_form="corner" in TriSNTransportSolver: the source by corner and
the mean of the triangle's corners on its internal faces.

The independent check is garnet.mesh_sn, which assembles the same scheme from a
general mesh. Broken on purpose: the mean replaced by the two-corner average, a
source flat over the cell, and the adjoint without the reversed block.
"""

import numpy as np
import pytest

from garnet import SN, Material, TriGrid, Unsupported
from garnet.mesh_sn import MeshSNTransportSolver
from garnet.tri_sn import TriSNTransportSolver
from test_lattice_refine_mesh import _lattice, _order

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
ENGINES = ("lu", "levels")


def _solver(reactor, **kw):
    kw = dict(dict(scheme="scb", scb_form="corner", device="cpu"), **kw)
    return TriSNTransportSolver(reactor.grid, reactor.materials, reactor.material_map,
                                active=reactor.active, mix_material=reactor.mix_material,
                                mix_weight=reactor.mix_weight, **kw)


@pytest.fixture(scope="module")
def core():
    """A 7-hexagon core with a drum: reactor, its mesh and the mesh S_N answer."""
    lattice = _lattice(3)
    reactor, mesh = lattice.build(), lattice.refine_mesh(levels=0)
    result = MeshSNTransportSolver(mesh.mesh, mesh.materials, mesh.material_map, scheme="scb",
                                   mix_material=mesh._mix_material,
                                   mix_weight=mesh._mix_weight).solve(**TIGHT)
    return reactor, mesh, result


@pytest.mark.parametrize("kw", [dict(engine="lu"), dict(engine="levels"),
                                dict(engine="lu", acceleration="dsa-gmres"),
                                dict(engine="levels", acceleration="si"),
                                dict(engine="levels", cmfd_coarsening=2),
                                dict(engine="lu", cmfd_eigen="wielandt"),
                                dict(engine="lu", outer_acceleration="power"),
                                dict(engine="lu", lu_cache="group")],
                         ids=lambda kw: "-".join(map(str, kw.values())))
def test_equals_the_mesh_solver(core, kw):
    reactor, mesh, b = core
    a = _solver(reactor, **kw).solve(**TIGHT)
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=1e-9)
    fa, fb = a.flux[:, reactor.active], b.flux[:, _order(mesh, reactor)]
    np.testing.assert_allclose(fa / fa.sum(), fb / fb.sum(), rtol=1e-6)
    # the default form is thousands of pcm away on this coarse lattice
    assert abs(_solver(reactor, scb_form="cell").solve(**TIGHT).k_eff / b.k_eff - 1) > 0.05


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("broken", ["average", "flat source"])
def test_each_half_of_the_correction_matters(core, broken, engine, monkeypatch):
    reactor, _, b = core
    if broken == "flat source":
        sweep = TriSNTransportSolver._corner_sweep
        monkeypatch.setattr(TriSNTransportSolver, "_corner_sweep", lambda self, g, q, S=None, q_time=None: sweep(
            self, g, self._corner_spread(self._corner_mean(q)), S, q_time))
    elif engine == "lu":
        pytest.skip("the LU assembly has the mean built in")
    else:
        monkeypatch.setattr(TriSNTransportSolver, "_mean_faces", lambda *a: None)
    k = _solver(reactor, engine=engine).solve(**TIGHT).k_eff
    assert abs(k / b.k_eff - 1) > 1e-3


def _with_moments(reactor, order=2):
    """The reactor's materials with P1 and P2 scattering added (true totals)."""
    out = []
    for m in reactor.materials:
        s0 = np.asarray(m.sigma_s, float).copy()
        removal = np.asarray(m.sigma_a, float) + s0.sum(1) - np.diag(s0)
        total = np.maximum(1.0 / (3.0 * np.asarray(m.diffusion, float)), 1.2 * removal)
        np.fill_diagonal(s0, total - removal)
        out.append(Material(name=m.name, diffusion=1.0 / (3.0 * total), sigma_a=m.sigma_a,
                            nu_sigma_f=m.nu_sigma_f, chi=m.chi, sigma_s=s0,
                            total=total, sigma_s_moments=np.stack([s0, 0.4 * s0, 0.15 * s0])))
    return out


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("corners", [None, 1, 2])
def test_engines_and_adjoint_agree(corners, order):
    """Triangles (None) and prisms with one or two axial corners, P0 and P2:
    LU = levels, and the adjoint k = the forward k."""
    reactor = _lattice(2).build()
    grid, extra = reactor.grid, dict(scattering_order=order, scheme="scb", scb_form="corner",
                                     n_polar=2 if order == 0 else 3, device="cpu")
    fields = [reactor.material_map, reactor.active, reactor.mix_material, reactor.mix_weight]
    if corners:
        grid = TriGrid(grid.shape + (3,), side=grid.side, height=12.0)
        fields = [np.repeat(np.asarray(f)[..., None], 3, -1) for f in fields]
        extra["axial_corners"] = corners
    cells, active, mix, weight = fields
    k = [TriSNTransportSolver(grid, _with_moments(reactor), cells, active=active,
                              mix_material=mix, mix_weight=weight, engine=engine, adjoint=adjoint,
                              **extra).solve(tol_k=1e-9, tol_source=1e-8)
         for engine, adjoint in (("lu", False), ("levels", False), ("levels", True), ("lu", True))]
    assert all(r.converged for r in k)
    for r in k[1:]:
        assert r.k_eff == pytest.approx(k[0].k_eff, rel=3e-8)


def test_an_adjoint_without_the_reversed_block_misses(core, monkeypatch):
    """The mean is not symmetric: the forward block gives another k."""
    reactor, _, b = core
    mean = TriSNTransportSolver._mean_faces

    def forward_block(self, *args):
        self.adjoint = False
        mean(self, *args)
        self.adjoint = True
    monkeypatch.setattr(TriSNTransportSolver, "_mean_faces", forward_block)
    k = _solver(reactor, engine="levels", adjoint=True).solve(**TIGHT).k_eff
    assert 1e-7 < abs(k / b.k_eff - 1) < 1e-2


@pytest.mark.parametrize("corners", [1, 2])
def test_a_uniform_prism_stack_is_the_plane(corners):
    reactor = _lattice(2).build()
    grid = TriGrid(reactor.grid.shape + (2,), side=reactor.grid.side, height=6.0)
    ex = lambda f: np.repeat(np.asarray(f)[..., None], 2, -1)
    flat = _solver(reactor, n_polar=2).solve(**TIGHT).k_eff
    stack = TriSNTransportSolver(grid, reactor.materials, ex(reactor.material_map),
                                 active=ex(reactor.active), mix_material=ex(reactor.mix_material),
                                 mix_weight=ex(reactor.mix_weight), scheme="scb", engine="lu",
                                 scb_form="corner", bc=("vacuum", "periodic"), n_polar=2,
                                 axial_corners=corners, device="cpu").solve(**TIGHT)
    assert stack.k_eff == pytest.approx(flat, rel=1e-8)


def test_isotropic_moments_change_nothing_and_p2_does(core):
    reactor, _, _ = core
    mats = _with_moments(reactor)
    zero = [m.replace(sigma_s_moments=m.sigma_s_moments * np.array([1, 0, 0])[:, None, None])
            for m in mats]

    def k(materials, order):
        return TriSNTransportSolver(reactor.grid, materials, reactor.material_map,
                                    active=reactor.active, mix_material=reactor.mix_material,
                                    mix_weight=reactor.mix_weight, scheme="scb",
                                    scb_form="corner", scattering_order=order,
                                    device="cpu").solve(**TIGHT).k_eff
    p0 = k(mats, 0)
    assert k(zero, 2) == pytest.approx(p0, rel=1e-9)
    assert abs(k(mats, 2) / p0 - 1) > 1e-3


@pytest.mark.parametrize("engine", ["levels"])
def test_partial_currents_equal_the_mesh_solvers_and_close_the_balance(core, engine):
    """Both tallies on the same cells, computed from unrelated sweeps; the net
    currents of every region balance its production and absorption. With sources
    flat in each cell instead of the corner shape the balance misses by > 1e-3."""
    reactor, mesh, b = core
    order = _order(mesh, reactor)
    solver = _solver(reactor, engine=engine)
    a = solver.solve(**TIGHT)
    regions = np.zeros(reactor.active.shape, int)
    centers = np.empty(regions.shape + (2,))
    centers[reactor.active] = mesh.mesh.centroid[order]
    middle = mesh.mesh.centroid.mean(axis=0)
    regions[reactor.active] = (1 + (centers[reactor.active][:, 0] > middle[0])
                               + 2 * (centers[reactor.active][:, 1] > middle[1]))
    on_mesh = np.empty(mesh.mesh.n_cells, int)
    on_mesh[order] = regions[reactor.active]
    twin = MeshSNTransportSolver(mesh.mesh, mesh.materials, mesh.material_map, scheme="scb",
                                 mix_material=mesh._mix_material, mix_weight=mesh._mix_weight,
                                 device="cpu")
    b = twin.solve(**TIGHT)
    ia, ba = solver.region_partial_currents(a, regions)
    ib, bb = twin.region_partial_currents(b, on_mesh)
    scale = a.flux[:, reactor.active].sum() / b.flux.sum()
    assert set(ia) == set(ib) and set(ba) == set(bb) and len(ia) >= 8
    top = max(np.abs(v).max() for v in ia.values())
    for x, y in ((ia, ib), (ba, bb)):
        for key in x:
            np.testing.assert_allclose(x[key], scale * y[key], atol=1e-6 * top)
    G, area = a.flux.shape[0], reactor.grid.cell_volume
    phi = a.flux.reshape(G, -1)
    fission = sum(solver.nsf[g].reshape(-1) * phi[g] for g in range(G)) / a.k_eff
    for r in range(1, 5):
        own = regions.reshape(-1) == r
        gain = area * (fission[own].sum() - sum(
            (solver.st[g].reshape(-1) * phi[g])[own].sum()
            - sum((solver.scatter[g][h].reshape(-1) * phi[g])[own].sum()
                  for h in range(G) if h != g and solver.scatter[g][h] is not None)
            - (solver.ss_self[g].reshape(-1) * phi[g])[own].sum() for g in range(G)))
        net = sum(v[:, 0].sum() - v[:, 1].sum() for (p, _), v in ia.items() if p == r)
        net += (ba[r][:, 0] - ba[r][:, 1]).sum() if r in ba else 0.0
        assert net == pytest.approx(gain, abs=1e-6 * top)


def test_refusals(core):
    reactor, _, _ = core
    with pytest.raises(ValueError, match="scb_form"):
        _solver(reactor, scb_form="linear")
    with pytest.raises(ValueError, match="scheme='scb'"):
        _solver(reactor, scheme="step")
    result = _solver(reactor, engine="levels").solve()
    k = reactor.steady("sn", device="cpu", transport=SN(scheme="scb"),
                       solver_kwargs={"scb_form": "corner"}).k_eff
    assert k == pytest.approx(result.k_eff, rel=1e-6)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("graphs", [True, False])
def test_gpu(core, order, graphs):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    reactor, _, _ = core
    k = [TriSNTransportSolver(reactor.grid, _with_moments(reactor), reactor.material_map,
                              active=reactor.active, mix_material=reactor.mix_material,
                              mix_weight=reactor.mix_weight, scheme="scb", scb_form="corner",
                              scattering_order=order, graphs=graphs, engine="levels",
                              device=device).solve(tol_k=1e-9, tol_source=1e-8).k_eff
         for device in ("cpu", "gpu")]
    assert k[1] == pytest.approx(k[0], rel=1e-8)


def _thick_block(ratio=0.999, **kw):
    """Graphite-like prisms, 8 cm side and 20 cm high, one group with a fixed source."""
    s0 = np.array([[0.4 * ratio]])
    m = Material(diffusion=[1 / 1.2], sigma_a=[0.4 * (1 - ratio)],
                 nu_sigma_f=[0.4 * (1 - ratio)], sigma_s=[[0.0]], total=[0.4],
                 sigma_s_moments=np.stack([s0, 0.3 * s0]))
    kw = dict(dict(scheme="scb", engine="levels", device="cpu"), **kw)
    s = TriSNTransportSolver(TriGrid((4, 4, 2, 4), 8.0, height=80.0), [m],
                             np.zeros((4, 4, 2, 4), int), n_polar=2, n_azi=4, **kw)
    q = s.xp.asarray(np.random.default_rng(0).uniform(0.5, 1.0, s.N))
    return s, s._corner_spread(q) if s._corner else q


def _group_solve(s, q, tol):
    s._corner_start([np.zeros(s.N)])
    n = s._sweep_count
    x = s._solve_group_corner(0, np.zeros_like(q), s.chi, s.scatter, tol, extra=q)
    return x, s._sweep_count - n


def test_thick_prisms_go_over_to_gmres(monkeypatch):
    """DSA source iteration does not contract on 20 cm layers. With GMRES the
    group solve takes 45 sweeps and ends 5e-7 off (until 2026-12-30: 269
    sweeps, 2e-5 off). The tight solution is checked on
    its own equation, phi = sweep(q + Sigma_s phi).
    Broken: without the hand-over the iteration diverges."""
    s, q = _thick_block()
    x, sweeps = _group_solve(s, q, 1e-6)
    assert s._krylov_groups == {0} and sweeps < 80
    tight, _ = _group_solve(s, q, 1e-11)
    phi = s._cphi[0]
    left = s._corner_sweep(0, q + s._cfield(s.ss_self[0]) * phi)[0] - phi
    assert np.max(np.abs(left)) < 1e-10 * np.max(phi)
    np.testing.assert_allclose(x, tight, rtol=5e-6)
    monkeypatch.setattr(TriSNTransportSolver, "KRYLOV_RATE", 1e300)
    s, q = _thick_block()
    s.max_inner = 100
    bad, _ = _group_solve(s, q, 1e-6)
    assert not np.max(np.abs(bad / tight - 1)) < 1e-2


def test_a_fast_group_solve_stays_with_the_dsa_iteration():
    s, q = _thick_block(ratio=0.3)
    _group_solve(s, q, 1e-8)
    assert not s._krylov_groups


FORMS = [dict(scheme="scb", scb_form="cell"), dict(scheme="step")]
FORM_IDS = ["cell", "step"]


def _cell_solve(s, q, tol):
    """Flux, higher moments (None for P0) and sweeps of a cell-form or step group solve."""
    n, zero, mom = s._sweep_count, np.zeros(s.N), None
    if s._aniso:
        none = np.zeros((len(s._mom_l), s.N))
        x, mom = s._solve_group_aniso(0, q, none, zero, none, tol)
    else:
        x = s._solve_group(0, q, zero, tol)
    return x, mom, s._sweep_count - n


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("kw", FORMS, ids=FORM_IDS)
def test_thick_prisms_go_over_to_gmres_in_the_cell_form_and_step(kw, order, engine, monkeypatch):
    """14 sweeps to 5e-7 .. 9e-7 (139-143 for P0 until 2026-12-30, when a slow
    DSA was dropped). The tight solution is checked on its own equation (left:
    below 6e-13).
    Broken: without the hand-over the iteration diverges (off by 18 or more);
    with the P1 moments left out of the GMRES operator the equation is missed
    by 6e-3."""
    s, q = _thick_block(engine=engine, scattering_order=order, **kw)
    x, _, sweeps = _cell_solve(s, q, 1e-6)
    assert s._krylov_groups == {0} and sweeps < 40
    tight, mom, _ = _cell_solve(s, q, 1e-11)
    source = q + s.ss_self[0].reshape(-1) * tight
    if order:                                    # one sweep of the solution's own source
        own = np.stack([s._scat_l[l - 1][0][0] * m for l, m in zip(s._mom_l, mom)])
        sweep = s._sweep_aniso_dev if engine == "levels" else s._sweep_aniso_lu
        again = sweep(0, source, s._expand(own))[0]
    else:
        again = s._sweep(0, source)
    assert np.max(np.abs(again - tight)) < 1e-10 * np.max(tight)
    np.testing.assert_allclose(x, tight, rtol=5e-6)
    monkeypatch.setattr(TriSNTransportSolver, "KRYLOV_RATE_CELL", 1e300)
    s, q = _thick_block(engine=engine, scattering_order=order, **kw)
    s.max_inner = 100
    bad = _cell_solve(s, q, 1e-6)[0]
    assert not np.max(np.abs(bad / tight - 1)) < 1e-2


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("kw", [dict(scb_form="corner"), *FORMS], ids=["corner", *FORM_IDS])
def test_groups_solved_by_gmres_agree_on_a_gpu(kw, order):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    k = []
    for device in ("cpu", "gpu"):
        s, _ = _thick_block(scattering_order=order, device=device, **kw)
        k.append(s.solve(tol_k=1e-9, tol_source=1e-8).k_eff)
        assert s._krylov_groups == {0}              # else nothing is tested
    assert k[1] == pytest.approx(k[0], rel=1e-8)


@pytest.mark.parametrize("engine, order", [("lu", 0), ("levels", 0), ("levels", 1)])
@pytest.mark.parametrize("kw", FORMS, ids=FORM_IDS)
def test_a_thick_time_step_goes_over_to_gmres(kw, engine, order):
    """The same in a time step, against source iteration without DSA or GMRES.
    18-23 sweeps instead of 245-266, off by 1e-10 at most (allowed: 1e-8).
    Broken: without the hand-over it diverges (levels P1: 79 and 118 sweeps);
    a time source left in the GMRES operator misses by 0.2, one erased by it
    (levels, SCB) by 0.08 in the angular flux, P1 moments left out of it by
    0.06."""
    theta, out = [0.004], []
    for acceleration, tol in (("si", 1e-13), ("dsa", 1e-10)):
        s, q = _thick_block(0.98, engine=engine, scattering_order=order, sigma_t_shift=theta,
                            acceleration=acceleration, max_inner=3000, **kw)
        s.t_setup(theta)
        shape = ((s.M, s.N) if s.scheme == "step" else (s.M, s._scb["K"], s._scb.get("nc", 3)))
        old = np.random.default_rng(1).uniform(20.0, 60.0, shape)
        n = s._sweep_count
        phi, psi, _ = s.t_solve_group(0, q, old, tol, None, s.t_state0()[0])
        out.append((phi, psi, s._sweep_count - n))
    assert s._krylov_groups == {0} and out[1][2] < 40
    for a, b in zip(out[1][:2], out[0][:2]):
        np.testing.assert_allclose(a, b, rtol=1e-8)


@pytest.mark.parametrize("kw", FORMS, ids=FORM_IDS)
def test_an_ordinary_p1_core_stays_with_the_dsa_iteration(kw):
    """Where DSA keeps 50-70 % of the change GMRES costs more than it saves: 67
    (cell) and 72 sweeps (step). Broken: with the corner form's KRYLOV_RATE of
    0.5 both go over and take 95 and 90."""
    def mat(st, s0, nsf, chi):
        st, s0 = np.array(st), np.array(s0)
        return Material(diffusion=1 / (3 * st), sigma_a=st - s0.sum(1), nu_sigma_f=nsf, chi=chi,
                        sigma_s=s0, total=st,
                        sigma_s_moments=np.stack([s0, 0.3 * np.diag(np.diag(s0))]))
    cells = np.ones((6, 6, 2, 6), int)
    cells[1:-1, 1:-1, :, 1:-1] = 0
    s = TriSNTransportSolver(
        TriGrid(cells.shape, 2.0, height=30.0),
        [mat([0.35, 0.45], [[0.335, 0.012], [0.0, 0.435]], [0.003, 0.016], [1.0, 0.0]),
         mat([0.4, 0.42], [[0.392, 0.0078], [0.0, 0.4197]], [0.0, 0.0], [0.0, 0.0])],
        cells, n_polar=2, n_azi=4, engine="levels", device="cpu", scattering_order=1, **kw)
    result = s.solve()
    assert result.converged and not s._krylov_groups and result.n_sweeps < 80
