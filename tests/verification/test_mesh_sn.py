"""S_N on 2-D unstructured meshes (garnet.mesh_sn), step and SCB.

Against the triangular engine cell for cell, k_inf, the neutron balance, the
order across hanging nodes, and rotated meshes. Broken on purpose (each
fails at least one test): corners paired the wrong way round across a face, the
exchange between corners dropped, equal corner volumes, two-corner averages in
triangles, a source flat over the cell, hanging faces 5 % too
long, a reflective face fed by the wrong ordinate or by none, face currents
off by 0.1 %.
"""

import numpy as np
import pytest

from garnet import SN, HexLattice, Material, MeshModel, Unsupported, assemble_mesh
from garnet.mesh_sn import MeshSNTransportSolver, polygon_faces
from test_lattice_refine_mesh import _lattice, _order
from test_mesh_moment_correction import FUEL, WATER, _model, triangles

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
SCHEMES = ("step", "scb")


def _sn(scheme, **kw):
    return dict(device="cpu", transport=SN(scheme=scheme, **kw), **TIGHT)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_equals_the_triangular_engine(scheme, adjoint):
    """A hex lattice with a drum (volume-mixed cells), no cell split; the
    engine's "cell" form of SCB."""
    lattice = _lattice(3)
    reactor, mesh = lattice.build(), lattice.refine_mesh(levels=0)
    a = mesh.steady("sn", adjoint=adjoint, solver_kwargs={"tri_engine_scb": True},
                    **_sn(scheme))
    b = reactor.steady("sn", adjoint=adjoint, **_sn(scheme),
                       solver_kwargs={"scb_form": "cell"} if scheme == "scb" else None)
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=1e-9)
    fa = a.flux_numpy[:, _order(mesh, reactor)]
    fb = np.asarray(b.flux_numpy)[:, reactor.active]
    np.testing.assert_allclose(fa / fa.sum(), fb / fb.sum(), rtol=1e-6)


def _swap_halves(solver):
    n = len(solver.mesh.faces)
    solver.up_b = np.concatenate([solver.up_b[n:], solver.up_b[:n]])


def _no_exchange(solver):
    solver.in_v = 0.0 * solver.in_v


@pytest.mark.parametrize("change", [_swap_halves, _no_exchange])
def test_broken_corners_miss(change):
    mesh = _lattice(3).refine_mesh(levels=0)

    def solver():
        return MeshSNTransportSolver(mesh.mesh, mesh.materials, mesh.material_map, scheme="scb",
                                     tri_engine_scb=True,
                                     mix_material=mesh._mix_material, mix_weight=mesh._mix_weight)
    k = solver().solve(**TIGHT).k_eff
    broken = solver()
    change(broken)
    assert abs(broken.solve(**TIGHT).k_eff / k - 1) > 1e-3


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_reflected_medium_gives_k_infinity(scheme):
    """Hanging nodes and distorted triangles, reflective all round: flat flux."""
    removal = np.array([0.028, 0.085])
    k_inf = 0.0085 / removal[0] + 0.018 / removal[0] * 0.150 / removal[1]
    square = _model(4).refine(lambda c: c[0] > 6 and c[1] > 6, levels=2)
    for mesh in (square.mesh, triangles(5, 20.0)):
        solver = MeshSNTransportSolver(mesh, [FUEL], bc="reflective", scheme=scheme)
        result = solver.solve(**TIGHT)
        assert result.k_eff == pytest.approx(k_inf, rel=1e-8)
        assert np.ptp(result.flux, axis=1).max() < 1e-6 * result.flux.max()
    # broken: the reflective faces' incoming flux dropped (vacuum)
    leaky = MeshSNTransportSolver(triangles(5, 20.0), [FUEL], bc="vacuum", scheme=scheme)
    assert leaky.solve(**TIGHT).k_eff < 0.9 * k_inf


@pytest.mark.parametrize("scheme", SCHEMES)
def test_neutron_balance_over_hanging_nodes(scheme):
    """Production / k = absorption + boundary leakage, group sums, with the
    currents of one more sweep; and in every cell of each group."""
    model = _model(8).refine(lambda c: c[0] > 6 and c[1] > 6, levels=2)
    solver = MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                                   scheme=scheme)
    r = solver.solve(**TIGHT)
    volume, phi = solver.point_volume, solver.point_flux
    home, cells = solver.home, solver.grid.cell_volume
    chi, nsf, st, ss = (x.reshape(2, -1)[:, home]
                        for x in (solver.chi, solver.nsf, solver.st, solver.ss_self))
    scatter = [[None if s is None else s[home] for s in row] for row in solver.scatter]
    leak = 0.0
    for g in range(2):
        q = chi[g] * (nsf * phi).sum(0) / r.k_eff + ss[g] * phi[g]
        for gf in range(2):
            if gf != g and scatter[gf][g] is not None:
                q = q + scatter[gf][g] * phi[gf]
        p, back, J, Jb = solver._sweep(g, q, solver._incoming[g], currents=True)
        cell = np.bincount(home, (st[g] * p - q) * volume, cells.size)
        cell += np.bincount(solver.grid.face_owner, J, cells.size)
        cell -= np.bincount(solver.grid.face_neighbor, J, cells.size)
        cell += np.bincount(solver.grid.boundary_owner, Jb, cells.size)
        assert np.abs(cell).max() < 1e-12 * np.abs(q * volume).max()
        reflective = np.array(solver.grid.boundary_conditions) == "reflective"
        assert np.abs(Jb[reflective]).max() < 1e-6 * Jb.max()
        leak += Jb.sum()
    absorbed = sum(((st[g] - ss[g]) * phi[g] * volume).sum() for g in range(2))
    absorbed -= sum((s * phi[gf] * volume).sum() for gf, row in enumerate(scatter)
                    for s in row if s is not None)
    made = ((nsf * phi).sum(0) * volume).sum() / r.k_eff
    assert leak > 0.01 * made
    assert made == pytest.approx(absorbed + leak, rel=1e-7)


def test_the_adjoint_has_the_forward_k():
    """Triangles (whose three-corner mean is not symmetric: without the reversed
    block the adjoint misses by about 1 pcm) and squares, vacuum and reflective."""
    square = _model(4).refine(lambda c: c[0] > 6 and c[1] > 6)
    drum = _lattice(3).refine_mesh("drums", levels=1)
    for model in (square, drum):
        k = [model.steady("sn", adjoint=a, **_sn("scb")).k_eff for a in (False, True)]
        assert k[1] == pytest.approx(k[0], rel=3e-9)


def test_order_across_a_hanging_interface():
    """A quarter split once, n = 8, 16, 32, against diamond difference at 128:
    SCB second order, step first order; SCB is far closer."""
    ref = _model(128).steady("sn", device="cpu", tol_k=1e-8, tol_source=1e-7).k_eff
    where = lambda c: c[0] > 6.0 and c[1] > 6.0
    error = {s: np.array([(_model(n).refine(where).steady("sn", **_sn(s)).k_eff / ref - 1) * 1e5
                          for n in (8, 16, 32)]) for s in SCHEMES}
    print("pcm", error)
    ratio = {s: np.abs(e[:-1] / e[1:]) for s, e in error.items()}
    assert np.all(ratio["scb"] > 2.8) and ratio["scb"][1] > 3.3
    assert np.all(ratio["step"] > 1.6) and ratio["step"][1] < 2.3
    assert abs(error["scb"][2]) < 0.25 * abs(error["step"][2])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_reflected_quarter_is_the_whole_core(scheme):
    """The unfolded core, cells mirrored, against the quarter with two
    reflective sides, both with the corner region refined."""
    from garnet import Model
    from test_model_refine import FUEL as F, WATER as W
    whole = (Model((48.0, 48.0), (16, 16)).fill(W).add_box(F, x=(12.0, 36.0), y=(12.0, 36.0))
             .set_boundary("vacuum"))
    a = whole.refine(lambda c: abs(c[0] - 24) > 6 and abs(c[1] - 24) > 6)
    b = _model(8).refine(lambda c: c[0] > 6 and c[1] > 6)
    ka, kb = (m.steady("sn", **_sn(scheme)).k_eff for m in (a, b))
    assert ka == pytest.approx(kb, rel=1e-8)


def test_distorted_triangles_converge_to_the_same_answer():
    """SCB on randomly distorted triangles (vacuum all round) against squares."""
    from garnet import Grid
    from garnet.sn import SNTransportSolver
    x = (np.arange(96) + 0.5) / 4
    where = (np.maximum.outer(x, x) > 12.0).astype(int)[..., None]
    ref = SNTransportSolver(Grid((96, 96, 1), (24.0, 24.0, 1.0)), [FUEL, WATER],
                            material_map=where, n_polar=3, n_azi=12, device="cpu",
                            bc=("vacuum",) * 3).solve(tol_k=1e-8, tol_source=1e-7).k_eff
    error = []
    for n in (8, 16, 32):
        mesh = triangles(n, 24.0, 0.2, keep=n // 2)
        cells = (mesh.centroid > 12.0).any(axis=1).astype(int)
        k = MeshSNTransportSolver(mesh, [FUEL, WATER], cells, scheme="scb").solve(**TIGHT).k_eff
        error.append((k / ref - 1) * 1e5)
    print("pcm", error)
    assert abs(error[2]) < 0.4 * abs(error[1]) < 0.4 * abs(error[0])


def test_iterations_reach_one_answer():
    model = _model(8).refine(lambda c: c[0] > 6 and c[1] > 6)
    grid = model._mesh_grid()[0]
    runs = [MeshSNTransportSolver(grid, model.materials, model.material_map, scheme="scb",
                                  acceleration=a, outer_acceleration=o).solve(**TIGHT)
            for a, o in (("dsa-gmres", "cmfd"), ("gmres", "cmfd"), ("dsa-gmres", "power"))]
    for run in runs[1:]:
        assert run.k_eff == pytest.approx(runs[0].k_eff, rel=1e-8)
    assert all(run.converged for run in runs)
    assert runs[0].n_sweeps < runs[1].n_sweeps      # 285 and 307; 1.5 cm cells are thick


def _refined(name):
    return (_model(8).refine(lambda c: c[0] > 6 and c[1] > 6, levels=2) if name == "squares"
            else _lattice(3).refine_mesh("drums", levels=1))


def _solve(model, device="cpu", **kw):
    return MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                                 mix_material=model._mix_material, mix_weight=model._mix_weight,
                                 device=device, **kw).solve(**TIGHT)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("name", ["squares", "drum"])
def test_level_engine_equals_lu(name, scheme, adjoint):
    """Cells of 4 and 5 corners with mirrors, triangles with hanging nodes."""
    model = _refined(name)
    a, b = (_solve(model, scheme=scheme, adjoint=adjoint, engine=e) for e in ("levels", "lu"))
    assert a.converged and a.outer_iterations == b.outer_iterations
    assert a.k_eff == pytest.approx(b.k_eff, rel=1e-11)
    np.testing.assert_allclose(a.flux, b.flux, rtol=1e-8)


@pytest.mark.parametrize("part", ["upwind", "wall", "current"])
def test_broken_levels_miss(part, monkeypatch):
    """A wrong upwind corner, no mirrored inflow; wrong currents only cost outers."""
    from garnet._mesh_sweep import LevelSweep
    model = _refined("squares")
    good = _solve(model, scheme="scb", engine="levels")
    init, outgoing, currents = LevelSweep.__init__, LevelSweep.outgoing, LevelSweep.currents
    if part == "upwind":
        def broken(self, *args):
            init(self, *args)
            self.upwind[:, :2] = self.upwind[:, 1::-1].copy()
        monkeypatch.setattr(LevelSweep, "__init__", broken)
    elif part == "wall":
        monkeypatch.setattr(LevelSweep, "outgoing", lambda self, psi: 0.0 * outgoing(self, psi))
    else:
        monkeypatch.setattr(LevelSweep, "currents", lambda self, psi: tuple(
            1.02 * x for x in currents(self, psi)))
    bad = MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                                scheme="scb", engine="levels").solve(max_outer=40, **TIGHT)
    assert abs(bad.k_eff / good.k_eff - 1) > 1e-4 or not bad.converged


@pytest.mark.parametrize("cells", [150, 30, 1])
@pytest.mark.parametrize("name", ["squares", "drum"])
def test_the_cmfd_blocks_do_not_change_the_answer(name, cells):
    model = _refined(name)
    solver = MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                                   mix_material=model._mix_material,
                                   mix_weight=model._mix_weight, scheme="scb", cmfd_cells=cells)
    assert cells / 3 <= solver.cmfd_cells <= cells < solver.N
    a, b = solver.solve(**TIGHT), _solve(model, scheme="scb")
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=1e-9)
    np.testing.assert_allclose(a.flux / a.flux.sum(), b.flux / b.flux.sum(), rtol=1e-6)


def test_the_sweep_tables_order_every_pair_after_its_upwind_ones():
    """What the GPU's thread blocks rely on: a block's pairs are one ordinate's, and all
    that a pair reads in its block is from an earlier level."""
    model = _refined("drum")
    solver = MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                                   mix_material=model._mix_material, mix_weight=model._mix_weight,
                                   scheme="scb", engine="levels")
    t, N = solver._levels, solver.N
    row = np.repeat(np.arange(t.start.size - 1), np.diff(t.start))
    level, block = np.divmod(row, t.blocks)
    assert np.array_equal(np.sort(t.pairs), np.arange(solver.M * N))
    assert all(np.unique(t.pairs[block == b] // N).size == 1 for b in range(t.blocks))
    assert np.all(level < t.depth[block])
    at = np.empty(solver.M * N, int)
    at[t.pairs] = level
    upwind = t.upwind.reshape(t.pairs.size, -1)
    pair, slot = np.nonzero(upwind >= 0)
    source = t.pairs[pair] // N * N + upwind[pair, slot] // t.S
    assert pair.size and np.all(at[source] < level[pair])


@pytest.mark.parametrize("mode", ["blocks", "graph", "launches"])
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("name", ["squares", "drum"])
def test_gpu(name, scheme, mode, monkeypatch):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    model = _refined(name)
    from garnet._mesh_sweep import LevelSweep
    monkeypatch.setattr(LevelSweep, "MODE", "blocks" if mode == "blocks" else "launches")
    a = _solve(model, device="gpu", scheme=scheme, graphs=mode == "graph")
    b = _solve(model, scheme=scheme)
    assert a.k_eff == pytest.approx(b.k_eff, rel=1e-10)
    np.testing.assert_allclose(a.flux, b.flux, rtol=1e-7)


def test_polygon_faces_go_round_the_cell():
    mesh = _model(4).refine(lambda c: c[0] > 6 and c[1] > 6).mesh
    cell, face, sign, start = polygon_faces(mesh)
    count = np.diff(start)
    assert set(count) == {4, 5}                          # a hanging node adds a face
    vector = np.concatenate([mesh.face_normal, mesh.bface_normal])
    length = np.array([f[2] for f in mesh.faces] + [f[1] for f in mesh.bfaces])
    total = np.zeros((mesh.n_cells, 2))
    np.add.at(total, cell, sign[:, None] * (vector * length[:, None])[face])
    assert np.abs(total).max() < 1e-12


def test_the_corner_source_is_what_makes_coarse_scb_accurate():
    """n = 8, a quarter split: +236 pcm with the source by corner, -5131 with
    the source flat over the cell."""
    ref = _model(128).steady("sn", device="cpu", tol_k=1e-8, tol_source=1e-7).k_eff
    model = _model(8).refine(lambda c: c[0] > 6 and c[1] > 6)
    corner, cell = ((model.steady("sn", solver_kwargs={"tri_engine_scb": s}, **_sn("scb")).k_eff
                     / ref - 1) * 1e5 for s in (False, True))
    assert abs(corner) < 400 and abs(cell) > 10 * abs(corner)


def _absorber_error(n, skew, tri_engine_scb):
    """Largest relative error of the mean angular flux over three ordinates:
    uniform source in an absorbing square, vacuum, triangles."""
    side, absorber = 4.0, Material(name="absorber", diffusion=[1 / 3], sigma_a=[1.0],
                                   nu_sigma_f=[0.1], chi=[1.0], sigma_s=[[0.0]])
    solver = MeshSNTransportSolver(triangles(n, side, skew), [absorber], scheme="scb",
                                   n_polar=1, tri_engine_scb=tri_engine_scb)
    u = (np.arange(1000) + 0.5) / 1000
    X, Y = np.meshgrid(u, u, indexing="ij")
    worst = 0.0
    for m in (0, 1, 4):
        (ox, oy), order = solver._omega[m] / side, solver._order[m]
        # distance back to the inflow side
        s = np.minimum(X / ox if ox > 0 else (X - 1) / ox, Y / oy if oy > 0 else (Y - 1) / oy)
        psi = solver._factors(0)[m].solve(solver.volume[order])
        worst = max(worst, abs((psi @ solver.volume[order]) / side**2
                               / (1 - np.exp(-s)).mean() - 1))
    return worst


@pytest.mark.parametrize("skew", [0.0, 0.2])
def test_scb_is_second_order_on_triangles(skew):
    """Against the exact flux: error ratios above 3.4 per halving. The
    triangular engine's form falls to 2.1 (right triangles) and 2.7 (skewed)."""
    error, engine = (np.array([_absorber_error(n, skew, form) for n in (16, 32, 64)])
                     for form in (False, True))
    print(error[:-1] / error[1:], engine[:-1] / engine[1:])
    assert np.all(error[:-1] / error[1:] > 3.4)
    assert engine[1] / engine[2] < 2.9


def test_corner_volumes_beside_a_hanging_node():
    """A square with a hanging node in the middle of one side: 1/8 of the cell
    for that corner, 3/16 for its two neighbours, 1/4 for the others. (Equal
    corner volumes pass every other test here.)"""
    mesh = _model(4).refine(lambda c: c[0] > 6 and c[1] > 6).mesh
    solver = MeshSNTransportSolver(mesh, [FUEL], scheme="scb")
    parts = [np.sort(solver.volume[solver.cell == c]) / solver.grid.cell_volume[c]
             for c in range(mesh.n_cells)]
    hanging = [p for p in parts if p.size == 5]
    assert hanging
    for p in parts:
        np.testing.assert_allclose(
            p, [1 / 8, 3 / 16, 3 / 16, 1 / 4, 1 / 4] if p.size == 5 else [1 / 4] * 4, rtol=1e-12)


def test_settings_and_refusals():
    model = _model(4).refine(levels=0)
    for bad, match in ((dict(transport=SN(scheme="diamond")), "diamond"),
                       (dict(transport=SN(scattering_order=1)), "isotropic"),
                       (dict(device="gpu", transport=SN(engine="lu")), "CPU|CuPy|cupy|GPU")):
        with pytest.raises((ValueError, RuntimeError, ImportError), match=match):
            model.steady("sn", **dict(dict(device="cpu"), **bad))
    with pytest.raises(Unsupported, match="albedo"):
        _model(4).refine(levels=0).set_boundary(0.3).steady("sn", device="cpu")
    # a wall at 45 degrees maps 12 azimuths onto themselves, one at 40 does not
    for angle, fine in ((45.0, True), (40.0, False)):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        mesh = assemble_mesh([(0, 0), (c, s), (c - s, s + c), (-s, c)], [(0, 1, 2, 3)], [0])
        if fine:
            # one thin cell without leakage: residual far below the error
            r = MeshSNTransportSolver(mesh, [FUEL], bc="reflective").solve(**TIGHT)
            assert r.converged and r.outer_iterations < 20
            assert r.k_eff == pytest.approx(0.0085 / 0.028 + 0.018 / 0.028 * 0.150 / 0.085,
                                            rel=1e-8)
        else:
            with pytest.raises(ValueError, match="n_azi"):
                MeshSNTransportSolver(mesh, [FUEL], bc="reflective")


@pytest.mark.parametrize("scheme,limit", [("step", 13), ("scb", 19)])
def test_outers_do_not_follow_the_upscatter_or_the_corner_shape(scheme, limit):
    """10 and 13 outers. Before 2026-12-28 17 and 26: the flux was not scaled with
    its fission source, so the upscatter lagged, and the shape inside a cell, which
    the CMFD leaves alone, was not mixed."""
    from test_mesh_moment_correction import _model
    from test_model_refine import FUEL, WATER
    up = lambda m: m.replace(sigma_s=[[0.0, m.sigma_s[0][1]], [10.0 * m.sigma_a[1], 0.0]])
    model = _model(4).refine(lambda c: c[0] > 6 and c[1] > 6, levels=1).with_materials(
        {FUEL.name: up(FUEL), WATER.name: up(WATER)})
    r = model.steady("sn", device="cpu", transport=SN(scheme=scheme, n_polar=1, n_azi=12),
                     tol_k=1e-9, tol_source=1e-8)
    assert r.converged and r.outer_iterations <= limit, r.outer_iterations
