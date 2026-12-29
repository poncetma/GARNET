"""The sparse-LU preconditioner of mesh SP_N/SDP_N (``block_preconditioner``).

Core: 2-D fuel with a strip of strong absorber meshed in thin cells (0.01 cm next
to 1 cm), as the B4C rings of a drum meshed along its arc. The matrix is checked
column by column against the matrix-free operator; the eigenvalue against the
Jacobi-preconditioned solve. Broken on purpose: the coupled vacuum, or the moment
coupling, left out of the matrix; the transposed solve replaced by the forward one.
"""

import numpy as np
import pytest

import garnet.solver as solver_module
from garnet import Material, MeshSDPNEigenSolver, MeshSPNEigenSolver, assemble_mesh

FUEL = Material([1.4, 0.4], [0.010, 0.085], [0.0085, 0.150], [[0, 0.018], [0, 0]], [1, 0],
                total=[0.30, 0.90])
ABSORBER = Material([0.8, 0.005], [0.05, 60.0], [0, 0], [[0, 0.001], [0, 0]], [1, 0],
                    total=[0.42, 67.0])
CLASSES = {"spn": MeshSPNEigenSolver, "sdpn": MeshSDPNEigenSolver}
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def strip(thin=20, skew=0.0):
    """Quadrilaterals over 12 cm x 6 cm; an absorber strip 0.2 cm wide in ``thin`` cells."""
    x = np.concatenate([np.linspace(0, 6, 7), 6 + np.linspace(0, 0.2, thin + 1)[1:],
                        6.2 + np.linspace(0, 6, 7)[1:]])
    y = np.linspace(0, 6, 7)
    nodes = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    nodes[..., 0] += skew * nodes[..., 1]
    at = lambda i, j: i * len(y) + j
    cells = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
             for i in range(len(x) - 1) for j in range(len(y) - 1)]
    middle = 0.5 * (x[1:] + x[:-1])
    tags = np.repeat(((middle > 6) & (middle < 6.2)).astype(int), len(y) - 1)
    return assemble_mesh(nodes.reshape(-1, 2), cells, tags), tags


def build(family, order, choice="auto", **kw):
    mesh, tags = strip(**kw)
    return CLASSES[family](mesh, [FUEL, ABSORBER], tags, order=order,
                           block_preconditioner=choice, device="cpu")     # the LU is host-only


@pytest.mark.parametrize("family, order", [("spn", 1), ("spn", 2), ("sdpn", 1), ("sdpn", 3)])
def test_the_matrix_is_the_operator(family, order):
    """On an orthogonal mesh, column by column to round-off. Broken: without the
    coupled vacuum or the moment coupling the largest entry error is above 1e-3."""
    s = build(family, order, thin=3)
    for op in s.ops:
        n = op.M * s.grid.n_cells
        columns = np.stack([op.apply(e.reshape((op.M,) + s.grid.shape)).ravel()
                            for e in np.eye(n)], axis=1)
        scale = abs(columns).max()
        matrix = solver_module._moment_block_matrix(op).toarray()
        np.testing.assert_allclose(matrix, columns, atol=1e-14 * scale, rtol=0)
        for name, value in (("marshak", None), ("coupling", {})):
            kept = getattr(op, name)
            setattr(op, name, value)
            broken = solver_module._moment_block_matrix(op).toarray()
            setattr(op, name, kept)
            assert abs(broken - columns).max() > 1e-3


@pytest.mark.parametrize("skew", [0.0, 0.3])
@pytest.mark.parametrize("family, order", [("spn", 1), ("sdpn", 2)])
def test_same_eigenvalue_in_far_fewer_iterations(family, order, skew):
    """Forward and adjoint, also on a skewed mesh, where the LU leaves out the
    non-orthogonal correction."""
    lu, jacobi = build(family, order, skew=skew), build(family, order, "jacobi", skew=skew)
    assert (lu.block_preconditioner, jacobi.block_preconditioner) == ("lu", "jacobi")
    for adjoint in (False, True):
        a, b = (s.solve(adjoint=adjoint, **TIGHT) for s in (lu, jacobi))
        assert a.converged and b.converged
        assert a.k_eff == pytest.approx(b.k_eff, abs=2e-8)
        assert 5 * a.inner_iterations < b.inner_iterations, (a.inner_iterations, b.inner_iterations)


def test_the_adjoint_needs_the_transposed_factor():
    """SDP_2's block is not symmetric: the transposed LU solves its transpose
    to round-off, the forward one does not."""
    s = build("sdpn", 2)
    op = s.ops[1]
    b = np.random.default_rng(1).random((op.M,) + s.grid.shape)
    for solve, small in ((s._adjoint_preconds[1], True), (s.preconds[1], False)):
        error = np.abs(op.apply_transpose(solve(b)) - b).max()
        assert (error < 1e-9) == small, error


def test_choices():
    assert build("spn", 1).block_preconditioner == "lu"
    with pytest.raises(ValueError, match="block_preconditioner"):
        build("spn", 1, "ilu")
    mesh, tags = strip()
    s = MeshSPNEigenSolver(mesh, [FUEL, ABSORBER], tags, order=1, precond_degree=2,
                            device="cpu")
    assert s.block_preconditioner == "jacobi"
