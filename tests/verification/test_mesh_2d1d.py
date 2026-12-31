"""2D/1D on meshes of whole layers (garnet.mesh_2d1d), hanging nodes included.

Against the triangular 2D/1D solver cell for cell with every axial closure,
steady and in time; against a dense solve put together from the 2-D plane
solver's matrices and columns written out here, on a plane with hanging nodes;
and against the plane itself between axial mirrors.
"""

import numpy as np
import pytest

from garnet import SN, SN2D1D, Kinetics, TimeControl
from garnet.capabilities import Unsupported
from garnet.mesh_2d1d import MeshSN2D1DEngine, MeshSN2D1DSolver
from garnet.sn_2d1d import TriSN2D1DSolver
from test_lattice_refine_mesh import _lattice, _order
from test_mesh_moment_correction import _model
from test_mesh_sn_3d import TIGHT, _box, _corner
from test_model_refine import FUEL

CLOSURES = [("diffusion", "fd"), ("sp3", "fd"), ("diffusion", "nodal"), ("sp3", "nodal"),
            ("sdp1", "nodal"), ("sp5", "nodal")]
KINETICS = Kinetics(velocities=[1e7, 2e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                    chi_delayed=[1.0, 0.0])
HOT = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.004)


def _solve(model, scheme="step", axial="diffusion", discretization="fd", n_polar=1, n_azi=12,
           engine=None, device="cpu", **solver_kwargs):
    return model.steady("sn-2d1d", device=device, solver_kwargs=solver_kwargs, **TIGHT,
                        transport=SN2D1D(scheme=scheme, n_polar=n_polar, n_azi=n_azi, axial=axial,
                                         axial_discretization=discretization, engine=engine))


@pytest.fixture(scope="module")
def prisms():
    """A hex core with a drum and an axial cap, z vacuum at both ends."""
    lattice = _lattice(2, 4)
    lattice.set_kinetics(KINETICS)
    lattice.extrude(20.0, 4, boundary="vacuum")
    return lattice, lattice.build(), lattice.refine_mesh(levels=0)


@pytest.mark.parametrize("axial,discretization", CLOSURES)
@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_equals_the_triangular_2d1d(prisms, scheme, axial, discretization):
    """k to 3e-12 and cell fluxes to 7e-10 when written; one closure for another
    moves k by 60 pcm or more."""
    _, reactor, mesh = prisms
    form = dict(tri_engine_scb=True) if scheme == "scb" else {}
    a = _solve(mesh, scheme, axial, discretization, **form)
    b = _solve(reactor, scheme, axial, discretization,
               **(dict(scb_form="cell") if scheme == "scb" else {}))
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=2e-9)
    fa = a.flux_numpy[:, _order(mesh, reactor)]
    fb = np.asarray(b.flux_numpy)[:, reactor.active]
    np.testing.assert_allclose(fa / fa.sum(), fb / fb.sum(), rtol=1e-6)


def test_the_axial_diffusion_limit_is_the_triangular_one(prisms):
    """A limit below the materials' D moves k by the same amount in both."""
    _, reactor, mesh = prisms
    a, b, free = (_solve(m, "step", "sp3", "nodal", axial_diffusion_limit=limit)
                  for m, limit in ((mesh, 0.3), (reactor, 0.3), (mesh, None)))
    assert a.k_eff == pytest.approx(b.k_eff, rel=2e-9)
    assert abs(a.k_eff - free.k_eff) > 1e-4


def _open_box(nz, height, fuel_top):
    """Vacuum sides: the streaming matrices do not hold a mirror's inflow."""
    box = _box(nz, height=height, fuel=(0.0, fuel_top))
    return _corner(box.set_boundary(x="vacuum", y="vacuum", z=("reflective", "vacuum")))


def _dense_k(scheme, nz, height, fuel_top, corners=True):
    """k of :func:`_open_box` (mirror below, vacuum elsewhere) from the 2-D
    solver's streaming matrices; ``corners=False``: each corner takes the axial
    leakage of its cell's mean flux, a wrong operator."""
    kw = dict(device="cpu", transport=SN(scheme=scheme, n_polar=1, n_azi=12), keep_solver=True)
    plane = _corner(_model(4).set_boundary("vacuum")).steady("sn", **kw).solver
    stack = _open_box(nz, height, fuel_top)
    solver3 = MeshSN2D1DSolver(stack.mesh, stack._materials, stack._cellmat, device="cpu",
                               n_polar=1, n_azi=12, bc=stack._face_bc)
    n, G, dz, V, home = plane.cell.size, plane.G, height / nz, plane.volume, plane.cell
    # the 3-D cell over every plane cell, by position
    at = {tuple(np.round(c, 6)): i for i, c in enumerate(stack.mesh.centroid)}
    cells = np.array([[at[(*np.round(c, 6), round((l + 0.5) * dz, 6))]
                       for c in plane.grid.centroid] for l in range(nz)])[:, home]
    data = lambda x: np.asarray(x).reshape(-1)[cells]                   # (nz, n)
    A = np.eye(G * nz * n).reshape(G, nz, n, G, nz, n)
    F = np.zeros_like(A)
    mean = np.zeros((n, n))
    mean[np.arange(n), np.arange(n)] = 1.0
    if not corners:
        mean = (home[:, None] == home[None]) * V / np.bincount(home, weights=V)[home][:, None]
    for g in range(G):
        st = data(solver3.st[g])
        D = 1.0 / (3.0 * st)
        for l in range(nz):
            T = sum(w * np.linalg.inv(plane._streaming(m).toarray() + np.diag(st[l] * V))
                    for m, w in enumerate(plane.w)) * V                 # source -> flux
            A[g, l, :, g, l] -= T * data(solver3.ss_self[g])[l]
            for d in (-1, 1):
                if 0 <= l + d < nz:
                    c = 1.0 / (dz / (2 * D[l]) + dz / (2 * D[l + d])) / dz
                    A[g, l, :, g, l] += T @ (c[:, None] * mean)
                    A[g, l, :, g, l + d] -= T @ (c[:, None] * mean)
                elif d == 1:
                    c = 1.0 / (2.0 + dz / (2 * D[l])) / dz
                    A[g, l, :, g, l] += T @ (c[:, None] * mean)
            for f in range(G):
                if f != g and solver3.scatter[f][g] is not None:
                    A[g, l, :, f, l] -= T * data(solver3.scatter[f][g])[l]
                F[g, l, :, f, l] += T * (data(solver3.chi[g]) * data(solver3.nsf[f]))[l]
    size = G * nz * n
    return np.linalg.eigvals(np.linalg.solve(A.reshape(size, size), F.reshape(size, size))
                             ).real.max()


@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_hanging_nodes_against_a_dense_solve(scheme):
    model = _open_box(3, 12.0, 8.0)
    k = _solve(model, scheme).k_eff
    assert k == pytest.approx(_dense_k(scheme, 3, 12.0, 8.0), rel=2e-9)
    if scheme == "scb":            # broken: the leakage of the cell, not of the corner
        wrong = _dense_k(scheme, 3, 12.0, 8.0, corners=False)
        assert abs(wrong / k - 1.0) > 1e-5


@pytest.mark.parametrize("axial,discretization", [("diffusion", "fd"), ("sp3", "nodal")])
def test_a_uniform_stack_between_mirrors_is_the_plane(axial, discretization):
    plane = _corner(_model(4)).steady("sn", device="cpu", **TIGHT,
                                      transport=SN(scheme="scb", n_polar=1, n_azi=12))
    stack = _solve(_corner(_box(3, "reflective")), "scb", axial, discretization)
    assert stack.k_eff == pytest.approx(plane.k_eff, rel=2e-9)
    # broken: one leaking end
    assert _solve(_corner(_box(3)), "scb", axial, discretization).k_eff < 0.99 * plane.k_eff


def test_engines_blocks_and_thin_layers():
    """The level sweep, a CMFD on blocks and the multigrid preconditioner leave
    k alone, on layers of 1.25 cm (where a lagged leakage diverges)."""
    model = _corner(_box(32, fuel=(0.0, 20.0)))
    a = _solve(model)
    assert a.converged and a.outer_iterations < 20
    assert a.sweeps == a.raw.n_sweeps > 0
    for kw in (dict(engine="levels"), dict(cmfd_cells=300), dict(dsa_solver="amg")):
        if "dsa_solver" in kw:
            pytest.importorskip("pyamg")
        b = _solve(model, **kw)
        assert b.converged and b.k_eff == pytest.approx(a.k_eff, rel=2e-9), kw


@pytest.mark.parametrize("part", ["currents", "drift", "leakage"])
def test_a_missing_part_misses(prisms, part, monkeypatch):
    """Broken: no axial currents in the CMFD, no drift, no leakage in the planes."""
    _, reactor, mesh = prisms
    good = _solve(reactor, "step", "sp3", "nodal").k_eff
    if part == "currents":
        monkeypatch.setattr(MeshSN2D1DSolver, "_finish_currents", lambda self, *a: None)
    elif part == "drift":
        monkeypatch.setattr(MeshSN2D1DSolver, "_renew_drift", lambda self, *a: None)
    else:
        monkeypatch.setattr(MeshSN2D1DSolver, "_within",
                            lambda self, g, x: self.ss_self[g].reshape(-1)[self.home] * x)
    bad = mesh.steady("sn-2d1d", device="cpu", max_outer=40, **TIGHT, transport=SN2D1D(
        n_polar=1, n_azi=12, axial="sp3", axial_discretization="nodal"))
    assert not bad.converged or abs(bad.k_eff / good - 1.0) > 1e-3


def _run(model, change, scheme="backward-euler", dt=0.01, steps=3, device="cpu", after=0.0,
         space=None, **kw):
    return model.transient(steps * dt, dt, method="sn-2d1d", device=device,
                           materials_at=lambda t: change if t > after else {}, tol_step=1e-10,
                           steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10),
                           time=TimeControl(scheme=scheme),
                           transport=SN2D1D(n_polar=1, n_azi=12, scheme=space), **kw)


@pytest.mark.parametrize("scheme", ["backward-euler", "bdf2", "crank-nicolson"])
def test_the_triangular_2d1d_gives_the_same_transient(prisms, scheme, monkeypatch):
    """The change moves Sigma_t, so the axial leakage jumps with it (which
    Crank-Nicolson's restart needs)."""
    _, reactor, mesh = prisms
    name = next(m.name for m in reactor.materials if np.any(m.nu_sigma_f))
    fuel = next(m for m in reactor.materials if m.name == name)
    change = {name: fuel.replace(nu_sigma_f=1.004 * np.asarray(fuel.nu_sigma_f),
                                 diffusion=1.02 * np.asarray(fuel.diffusion))}
    event = dict(after=0.01, event_times=[0.01], space="step")
    a, b = _run(mesh, change, scheme, **event), _run(reactor, change, scheme, **event)
    assert abs(b.power[-1] - 1.0) > 1e-2
    np.testing.assert_allclose(a.power, b.power, rtol=1e-7)
    if scheme == "crank-nicolson":        # broken: the jump of the leakage left out
        real = MeshSN2D1DEngine.t_local_source
        monkeypatch.setattr(MeshSN2D1DEngine, "t_local_source",
                            lambda self, g, phi: 0.0 * real(self, g, phi))
        assert np.abs(_run(mesh, change, scheme, **event).power / b.power - 1.0).max() > 1e-6


def test_unperturbed_refined_core_stays():
    model = _corner(_box(4, fuel=(0.0, 20.0)).set_kinetics(KINETICS))
    still = _run(model, {})
    np.testing.assert_allclose(still.power, 1.0, atol=1e-7)
    assert _run(model, {FUEL.name: HOT}).power[-1] > 1.001


def test_refusals(prisms):
    _, _, mesh = prisms
    with pytest.raises(Unsupported, match="3-D mesh"):
        _corner(_model(4)).steady("sn-2d1d", device="cpu")
    with pytest.raises(Unsupported, match="no adjoint"):
        mesh.steady("sn-2d1d", device="cpu", adjoint=True)
    with pytest.raises(Unsupported, match="isotropic"):
        mesh.steady("sn-2d1d", device="cpu", transport=SN2D1D(scattering_order=1))
    with pytest.raises(ValueError, match="needs axial_discretization"):
        _solve(mesh, axial="sp5")
    with pytest.raises(Unsupported, match="finite-difference"):
        mesh.transient(0.01, 0.01, method="sn-2d1d", device="cpu",
                       transport=SN2D1D(n_polar=1, n_azi=12, axial="sp3"))


@pytest.mark.parametrize("scheme,axial,discretization", [("step", "diffusion", "fd"),
                                                         ("scb", "sp3", "nodal")])
def test_gpu(scheme, axial, discretization):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    model = _corner(_box(4, fuel=(0.0, 20.0)))
    a = _solve(model, scheme, axial, discretization)
    b = _solve(model, scheme, axial, discretization, device="gpu")
    assert b.k_eff == pytest.approx(a.k_eff, rel=2e-9)
