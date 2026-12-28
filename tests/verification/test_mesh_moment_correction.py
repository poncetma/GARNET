"""SP_N/SDP_N with the non-orthogonal correction, coupled Marshak vacuum included.

Next to a vacuum face the moments' gradients are coupled by the boundary law
(MeshGrid.coupled_vacuum_correction). Checked by: a linear field that satisfies
the law (zero leakage), one moment against diffusion, the exact transpose, and
convergence to the Cartesian solvers. Broken on purpose: that coupling dropped
(the moments' own "reflective" gradients kept), the correction off.
"""

import numpy as np
import pytest

from garnet import (Grid, Material, MeshDiffusionEigenSolver, MeshGrid, MeshGroupOperator,
                    MeshSDPNEigenSolver, MeshSPNEigenSolver, assemble_mesh)
from garnet.solver import SDPNEigenSolver, SPNEigenSolver
from garnet.spn import _SDPN_C, _SDPN_G, _SPN_C, _SPN_G, SDPNGroupOperator

FUEL = Material([1.4, 0.4], [0.010, 0.085], [0.0085, 0.150], [[0, 0.018], [0, 0]], [1, 0],
                total=[0.30, 0.90])
WATER = Material([1.6, 0.25], [0.0004, 0.012], [0, 0], [[0, 0.045], [0, 0]], [1, 0],
                 total=[0.25, 1.40])
FAMILIES = {"spn": (MeshSPNEigenSolver, _SPN_C, _SPN_G), "sdpn": (MeshSDPNEigenSolver, _SDPN_C, _SDPN_G)}
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def triangles(n, size=1.0, jitter=0.2, keep=None):
    """n x n squares cut in two, the inner nodes moved at random."""
    rng = np.random.default_rng(3)
    x = np.linspace(0.0, size, n + 1)
    nodes = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    shift = rng.uniform(-jitter, jitter, (n - 1, n - 1, 2)) * size / n
    if keep is not None:
        shift[keep - 1] = shift[:, keep - 1] = 0.0          # nodes on a material interface
    nodes[1:-1, 1:-1] += shift
    at = lambda i, j: i * (n + 1) + j
    cells = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
            cells += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    return assemble_mesh(nodes.reshape(-1, 2), cells, [0] * len(cells))


def _without_coupling(monkeypatch):
    monkeypatch.setattr(MeshGrid, "coupled_vacuum_correction", lambda *a: None)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_linear_field_obeying_the_vacuum_law_has_no_leakage(family, order, monkeypatch):
    """U = a + b x with D_i b_i = sum_j g_ij a_j: the coupled law at x = 0,
    reflective in y. Zero leakage in every cell away from x = 1."""
    _, tables, g = FAMILIES[family]
    mesh = triangles(8)
    center = np.asarray(mesh.bface_center)
    grid = MeshGrid(mesh, ["vacuum" if x < 1e-9 else "reflective" for x in center[:, 0]])
    M, n = order + 1, mesh.n_cells
    D = np.array([0.7] + [1.0 / ((4 * i - 1) * 1.3) for i in range(2, M + 1)])
    a = np.linspace(1.0, -0.4, M)
    b = np.asarray(g[order], float) @ a / D
    u = a[:, None] + b[:, None] * mesh.centroid[:, 0]
    far = mesh.centroid[:, 0] < 0.7

    def leakage():
        op = SDPNGroupOperator(np, grid, np.full(n, D[0]), np.full(n, 1.3), np.full(n, 0.2),
                               order=order, coeffs=tables, boundary_g=g[order],
                               op_cls=MeshGroupOperator, bc=None)
        c = np.asarray(tables[order], float)
        reaction = (0.2 * c[0] + 1.3 * c[1:].sum(axis=0)) @ u * mesh.area
        return np.abs((op.apply(u) - reaction)[:, far]).max() / np.abs(D * b).max()
    assert leakage() < 1e-13
    _without_coupling(monkeypatch)
    assert leakage() > 1e-4


def _core(n, jitter=0.2):
    mesh = triangles(n, 24.0, jitter, keep=n // 2)
    return mesh, ((mesh.centroid > 12.0).any(axis=1)).astype(int)


def test_one_moment_is_diffusion(monkeypatch):
    mesh, cells = _core(8)
    args = (mesh, [FUEL, WATER], cells)
    k = MeshDiffusionEigenSolver(*args, device="cpu").solve(**TIGHT).k_eff
    sp1 = lambda: MeshSPNEigenSolver(*args, order=0, device="cpu").solve(**TIGHT).k_eff
    assert sp1() == pytest.approx(k, rel=1e-9)
    _without_coupling(monkeypatch)
    assert abs(sp1() / k - 1) > 1e-6


@pytest.mark.parametrize("marshak", [True, False])
@pytest.mark.parametrize("family, order", [("spn", 1), ("sdpn", 1), ("sdpn", 3)])
def test_the_adjoint_is_the_exact_transpose(family, order, marshak, monkeypatch):
    mesh, cells = _core(4)
    solver = FAMILIES[family][0](mesh, [FUEL, WATER], cells, order=order, device="cpu",
                                 marshak_vacuum=marshak)
    op = solver.ops[1]
    shape = (order + 1, mesh.n_cells)
    basis = np.eye(int(np.prod(shape)))
    dense = lambda f: np.column_stack([f(e.reshape(shape)).ravel() for e in basis])
    A, AT = dense(op.apply), dense(op.apply_transpose)
    np.testing.assert_allclose(AT, A.T, atol=1e-13 * np.abs(A).max())
    assert np.abs(A - A.T).max() > 1e-3 * np.abs(A).max()
    forward = solver.solve(**TIGHT)
    adjoint = solver.solve(adjoint=True, **TIGHT)
    assert adjoint.k_eff == pytest.approx(forward.k_eff, rel=1e-8)


@pytest.mark.parametrize("family", FAMILIES)
def test_converges_to_the_cartesian_solver(family, monkeypatch):
    """SP3/SDP1 on jittered triangles against the 96 x 96 Cartesian grid."""
    cls, structured = FAMILIES[family][0], dict(spn=SPNEigenSolver, sdpn=SDPNEigenSolver)[family]
    structured = type("Order1", (structured,), dict(_order=1))
    x = (np.arange(96) + 0.5) / 4
    where = (np.maximum.outer(x, x) > 12.0).astype(int)[..., None]
    ref = structured(Grid((96, 96, 1), (24.0, 24.0, 1.0)), [FUEL, WATER], where,
                     bc=("vacuum", "vacuum", "reflective"), device="cpu").solve(**TIGHT).k_eff

    def errors(sizes, **kw):
        out = []
        for n in sizes:
            mesh, cells = _core(n)
            grid = MeshGrid(mesh, "vacuum", **kw)
            k = cls(grid, [FUEL, WATER], cells, order=1, device="cpu").solve(**TIGHT).k_eff
            out.append((k / ref - 1) * 1e5)
        return np.array(out)
    good = errors((8, 16, 32))
    plain = errors((16, 32), nonorthogonal_correction=False)
    _without_coupling(monkeypatch)
    uncoupled = errors((16, 32))
    print(family, "pcm", good, "plain", plain, "uncoupled", uncoupled)
    assert abs(good[2]) < 0.4 * abs(good[1]) and abs(good[2]) < 150.0
    assert abs(plain[1]) > 5 * abs(good[2])


# ---- the model API ---------------------------------------------------------------
MODEL_TIGHT = dict(device="cpu", tol_k=1e-11, tol_source=1e-10)


def _model(n):
    from garnet import Model
    from test_model_refine import FUEL as F, WATER as W
    model = Model((24.0, 24.0), (n, n)).fill(W)
    return model.add_box(F, x=(0.0, 12.0), y=(0.0, 12.0)).set_boundary(
        x=("reflective", "vacuum"), y=("reflective", "vacuum"))


@pytest.mark.parametrize("method", ["sp1", "sp3", "sp7", "sdp1", "sdp2", "sdp3"])
def test_a_refined_model_split_nowhere_or_everywhere_is_the_model(method):
    for model, mesh in ((_model(8), _model(8).refine(levels=0)),
                        (_model(16), _model(8).refine(levels=1))):
        k = model.steady(method, **MODEL_TIGHT).k_eff
        assert mesh.steady(method, **MODEL_TIGHT).k_eff == pytest.approx(k, rel=1e-9)
        adjoint = mesh.steady(method, adjoint=True, **MODEL_TIGHT)
        assert adjoint.adjoint and adjoint.k_eff == pytest.approx(k, rel=1e-8)


@pytest.mark.parametrize("method", ["sp3", "sdp1"])
def test_order_across_a_hanging_interface(method, monkeypatch):
    """A quarter split once, at n = 8, 16, 32, against the uniform n = 128."""
    ref = _model(128).steady(method, device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff
    where = lambda c: c[0] > 6.0 and c[1] > 6.0

    def errors(**kw):
        return np.array([(_model(n).refine(where).steady(method, **MODEL_TIGHT, **kw).k_eff
                          / ref - 1) * 1e5 for n in (8, 16, 32)])
    good, plain = errors(), errors(solver_kwargs=dict(nonorthogonal_correction=False))
    print(method, "hanging pcm", good, "plain", plain)
    assert np.all(np.abs(good[1:]) < 0.4 * np.abs(good[:-1]))


@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_transients_on_a_mesh_are_the_structured_ones(method):
    """Uniformly split mesh against the finer grid, with several schemes, and a
    refined corner: the unperturbed core stays critical."""
    from garnet import Kinetics, TimeControl
    from test_model_refine import FUEL as F
    kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                        chi_delayed=[1.0, 0.0])
    hot = F.replace(nu_sigma_f=np.asarray(F.nu_sigma_f) * 1.003)
    run = dict(materials_at=lambda t: {F.name: hot} if t > 0 else {}, device="cpu",
               method=method, tol_step=1e-9,
               steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10))
    fine = _model(16).set_kinetics(kinetics)
    mesh = _model(8).set_kinetics(kinetics).refine(levels=1)
    for scheme in ("backward-euler", "bdf2", "crank-nicolson"):
        a, b = (m.transient(0.03, 0.01, time=TimeControl(scheme=scheme), **run).power for m in (mesh, fine))
        assert b[-1] > 1.1
        np.testing.assert_allclose(a, b, rtol=1e-7)
    corner = _model(8).set_kinetics(kinetics).refine(lambda c: c[0] > 12.0 and c[1] > 12.0)
    still = corner.transient(0.03, 0.01, **dict(run, materials_at=None)).power
    np.testing.assert_allclose(still, 1.0, atol=1e-7)
    moved = corner.transient(0.03, 0.01, **run).power
    assert moved[-1] == pytest.approx(b[-1], rel=0.02)
