"""S_N on 3-D meshes of whole layers (garnet._mesh_layers), step and SCB.

Against the triangular engine's prisms cell for cell, a uniform stack between
mirrors against its plane, a half core with a mirror against the whole one, and
the neutron balance in every cell of a mesh with hanging nodes.
"""

import numpy as np
import pytest

from garnet import SN, Kinetics
from garnet._mesh_layers import LayeredMesh
from garnet.mesh_sn import MeshSNTransportSolver
from test_lattice_refine_mesh import _lattice, _order
from test_model_refine import FUEL, WATER

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
FORMS = [("step", 1), ("scb", 1), ("scb", 2)]


def _sn(scheme, corners=2, **kw):
    options = dict(axial_corners=corners) if scheme == "scb" else {}
    return dict(device="cpu", transport=SN(scheme=scheme, n_polar=1, n_azi=12, **kw),
                solver_kwargs=options, **TIGHT)


def _box(nz=4, z=("reflective", "vacuum"), height=40.0, fuel=None, n=4):
    from garnet import Model
    model = Model((24.0, 24.0, height), (n, n, nz)).fill(WATER)
    model.add_box(FUEL, x=(0.0, 12.0), y=(0.0, 12.0), z=fuel or (0.0, height))
    return model.set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"), z=z)


def _corner(model):
    return model.refine(lambda c: c[0] > 6 and c[1] > 6, levels=1)


@pytest.fixture(scope="module")
def prisms():
    """A hex core with a drum and an axial cap, z vacuum at both ends."""
    lattice = _lattice(2, 4)
    lattice.extrude(20.0, 4, boundary="vacuum")
    return lattice, lattice.build(), lattice.refine_mesh(levels=0)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("scheme,corners", FORMS)
def test_equals_the_triangular_prisms(prisms, scheme, corners, adjoint):
    _, reactor, mesh = prisms
    a = mesh.steady("sn", adjoint=adjoint, **_sn(scheme, corners))
    kw = _sn(scheme, corners)
    if scheme == "scb":
        kw["solver_kwargs"]["scb_form"] = "corner"
    b = reactor.steady("sn", adjoint=adjoint, **kw)
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=2e-9)
    fa = a.flux_numpy[:, _order(mesh, reactor)]
    fb = np.asarray(b.flux_numpy)[:, reactor.active]
    np.testing.assert_allclose(fa / fa.sum(), fb / fb.sum(), rtol=1e-6)


@pytest.mark.parametrize("scheme,corners", FORMS)
def test_a_uniform_stack_between_mirrors_is_the_plane(scheme, corners):
    """Hanging nodes in the plane; the 3-D ordinates are the plane's, twice."""
    from test_mesh_moment_correction import _model
    plane = _corner(_model(4)).steady("sn", **_sn(scheme) | dict(solver_kwargs=None))
    stack = _corner(_box(3, "reflective")).steady("sn", **_sn(scheme, corners))
    assert stack.k_eff == pytest.approx(plane.k_eff, rel=2e-9)
    # broken: one leaking end
    leaky = _corner(_box(3)).steady("sn", **_sn(scheme, corners))
    assert leaky.k_eff < 0.99 * plane.k_eff


@pytest.mark.parametrize("scheme,corners", FORMS)
def test_half_a_core_is_the_whole_one(scheme, corners):
    half = _corner(_box(2, height=20.0, fuel=(0.0, 10.0))).steady("sn", **_sn(scheme, corners))
    whole = _corner(_box(4, "vacuum", height=40.0, fuel=(10.0, 30.0))).steady(
        "sn", **_sn(scheme, corners))
    assert half.k_eff == pytest.approx(whole.k_eff, rel=2e-9)


@pytest.mark.parametrize("scheme,corners", FORMS)
def test_balance_in_every_cell(scheme, corners):
    model = _corner(_box(3, fuel=(0.0, 25.0)))
    s = MeshSNTransportSolver(model._mesh_grid()[0], model.materials, model.material_map,
                              scheme=scheme, axial_corners=corners, n_polar=1, n_azi=8,
                              device="cpu")
    r = s.solve(**TIGHT)
    grid, V = s.grid, s.grid.cell_volume
    fission = (s.nsf * r.flux).sum(0) / r.k_eff
    for g in range(2):
        source = s.chi[g] * fission + sum(s.scatter[f][g] * r.flux[f] for f in range(2)
                                          if s.scatter[f][g] is not None)
        q = (source + s.ss_self[g] * r.flux[g])[s.home] if scheme == "step" else (
            (s.chi[g] / r.k_eff)[s.home] * sum(s.nsf[f][s.home] * s.point_flux[f]
                                               for f in range(2))
            + sum(s.scatter[f][g][s.home] * s.point_flux[f] for f in range(2)
                  if s.scatter[f][g] is not None) + s.ss_self[g][s.home] * s.point_flux[g])
        _, _, J, Jb = s._sweep(g, q, s._incoming[g], currents=True)
        leak = (np.bincount(grid.face_owner, J, s.N) - np.bincount(grid.face_neighbor, J, s.N)
                + np.bincount(grid.boundary_owner, Jb, s.N))
        gap = leak + (s.st[g] - s.ss_self[g]) * r.flux[g] * V - source * V
        assert np.abs(gap).max() < 1e-7 * (source * V).max()
        assert np.abs(leak).max() > 1e-2 * (source * V).max()


@pytest.mark.parametrize("part", ["axial", "ring", "turn"])
def test_broken_links_miss(prisms, part, monkeypatch):
    """Halves of a prism not exchanging, a triangle's mean over both halves, a
    neighbour's corners swapped."""
    _, _, mesh = prisms
    good = mesh.steady("sn", **_sn("scb")).k_eff
    links = LayeredMesh.links

    def broken(self, p, halves):
        out = links(self, p, halves)
        if part == "axial":
            out.in_v = out.in_v * (out.in_v[:, 2:] == 0.0)
        elif part == "ring":
            out.in_v = out.in_v * np.array([1.0, 1.0, 1.1])
        else:
            n = len(p.up_a) // 2
            out.up_b[:2 * n] = np.concatenate([out.up_b[n:2 * n], out.up_b[:n]])
        return out
    monkeypatch.setattr(LayeredMesh, "links", broken)
    bad = mesh.steady("sn", **dict(_sn("scb"), max_outer=60))
    assert abs(bad.k_eff / good - 1) > 1e-5 or not bad.converged


def test_engines_blocks_and_transient(prisms):
    kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                        chi_delayed=[1.0, 0.0])
    model = _corner(_box(3, fuel=(0.0, 25.0)).set_kinetics(kinetics))
    lu, levels = (model.steady("sn", **_sn("scb", engine=e)) for e in ("lu", "levels"))
    assert levels.k_eff == pytest.approx(lu.k_eff, rel=1e-11)
    kw = _sn("scb")
    kw["solver_kwargs"]["cmfd_cells"] = 30
    assert model.steady("sn", **kw).k_eff == pytest.approx(lu.k_eff, rel=1e-9)
    hot = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.003)

    def power(change, engine):
        return model.transient(0.02, 0.01, method="sn", device="cpu", tol_step=1e-9,
                               materials_at=(lambda t: {FUEL.name: hot} if t > 0 else {})
                               if change else None, steady_kwargs=TIGHT,
                               transport=SN(scheme="scb", n_polar=1, n_azi=8,
                                            engine=engine)).power
    np.testing.assert_allclose(power(False, "lu"), 1.0, atol=1e-7)
    a, b = power(True, "lu"), power(True, "levels")
    assert a[-1] > 1.05
    np.testing.assert_allclose(a, b, rtol=2e-8)


def test_multigrid_preconditioner_and_shared_blocks():
    """The multigrid group preconditioner of large 3-D meshes against the LU one,
    and the level sweep, whose tables hold each corner block once per cell shape."""
    pytest.importorskip("pyamg")
    model = _corner(_box(6, fuel=(0.0, 25.0), n=8))
    kw = _sn("scb")
    lu, amg = (model.steady("sn", keep_solver=True, **dict(kw, solver_kwargs=dict(dsa_solver=d)))
               for d in ("lu", "amg"))
    assert amg.converged and amg.k_eff == pytest.approx(lu.k_eff, rel=2e-9)
    # The two V-cycles nearly solve the diffusion problem (to 1.3 %;
    # 100 % if they do nothing).
    # The sweep count does not tell: this box takes as many with no preconditioner.
    n = lu.solver._dsa[0].__self__.shape[0]
    for b in (np.ones(n), np.random.default_rng(1).random(n)):
        for g in range(2):
            x, y = (r.solver._dsa_solver(g)(b) for r in (lu, amg))
            assert np.linalg.norm(y - x) < 0.03 * np.linalg.norm(x)
    levels = model.steady("sn", keep_solver=True, **dict(
        kw, transport=SN(scheme="scb", n_polar=1, n_azi=12, engine="levels")))
    assert levels.k_eff == pytest.approx(lu.k_eff, rel=2e-9)
    s = levels.solver
    assert len(s._levels.kinds[0]) < 0.1 * s.M * s.N


def test_thick_corners_converge():
    """21 outers; 65 while the corner shapes were not mixed."""
    r = _corner(_box(2, fuel=(0.0, 20.0))).steady("sn", device="cpu", tol_k=1e-9, tol_source=1e-8,
                                                  transport=SN(scheme="scb", n_polar=1, n_azi=12))
    assert r.converged and r.outer_iterations < 35


def test_split_layers_are_refused():
    with pytest.raises(ValueError, match="whole layers"):
        _box(2).refine(lambda c: c[0] > 6, axial=True).steady("sn", **_sn("step"))


@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_gpu(scheme):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    model = _corner(_box(3, fuel=(0.0, 25.0)))
    a, b = (model.steady("sn", **dict(_sn(scheme), device=d)) for d in ("gpu", "cpu"))
    assert a.k_eff == pytest.approx(b.k_eff, rel=1e-10)
