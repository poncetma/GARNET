"""Group solves of a mesh's nonsymmetric diffusion operator by CG on its symmetric part inside GMRES, and the accelerated
adjoint (2027-01-02): the same eigenpairs as with plain GMRES, for fewer products with the full operator."""

import numpy as np
import pytest

from garnet import solver as solvers
from garnet.benchmarks import hpmr_problem
from garnet.linalg import gmres
from garnet.mesh import MeshGroupOperator

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


@pytest.fixture(scope="module")
def plane():
    return hpmr_problem(2, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=6.0).to_model()


def _count(monkeypatch):
    """Products with the full operators, forward and transposed."""
    seen = [0]
    for name in ("apply", "apply_transpose"):
        plain = getattr(MeshGroupOperator, name)

        def counted(self, *a, _plain=plain, **k):
            seen[0] += self._noc is not None
            return _plain(self, *a, **k)
        monkeypatch.setattr(MeshGroupOperator, name, counted)
    return seen


@pytest.mark.parametrize("adjoint", [False, True], ids=["forward", "adjoint"])
@pytest.mark.parametrize("shift", [None, 0.3])
def test_the_split_group_solves_keep_the_eigenpair(plane, monkeypatch, adjoint, shift):
    seen, found = _count(monkeypatch), []
    for choice in ({}, dict(linear_solver=gmres)):
        s = plane._eigen_solver("diffusion", "cpu", choice)
        assert (s._symmetric_parts is None) == bool(choice) and not s.ops[0].symmetric
        seen[0] = 0
        r = s.solve(adjoint=adjoint, wielandt_shift=shift, **TIGHT)
        found.append((r.k_eff, np.asarray(r.flux) / np.sum(r.flux), seen[0]))
        assert r.converged
    (k, flux, few), (k_plain, flux_plain, many) = found
    print("products with the full operator", few, "plain GMRES", many)
    assert abs(k - k_plain) < 1e-9
    np.testing.assert_allclose(flux, flux_plain, rtol=0, atol=1e-7 * flux_plain.max())
    assert few < 0.5 * many


def test_the_adjoint_takes_the_shift_and_anderson(plane, monkeypatch):
    """No upscatter here, so the forward solve takes no shift; the adjoint without one needs many more outers. An
    adjoint whose source changes sign is solved again without Anderson."""
    s = plane._eigen_solver("diffusion", "cpu", {})
    assert not s.has_upscatter
    forward = s.solve(**TIGHT)
    assert s.wielandt_shift_used is None
    fast = s.solve(adjoint=True, **TIGHT)
    assert s.wielandt_shift_used == solvers.AUTO_WIELANDT_SHIFT
    slow = s.solve(adjoint=True, wielandt_shift=None, **TIGHT)
    for r in (fast, slow):
        assert abs(r.k_eff - forward.k_eff) < 1e-9
    assert fast.outer_iterations < 0.5 * slow.outer_iterations
    depths, plain = [], solvers.SourceAnderson

    def watched(depth, *a, **k):
        depths.append(depth)
        return plain(depth, *a, **k)
    monkeypatch.setattr(solvers, "SourceAnderson", watched)
    monkeypatch.setattr(solvers, "_one_sign", lambda *a, **k: False)
    again = s.solve(adjoint=True, **TIGHT)
    assert depths == [8, 1] and abs(again.k_eff - forward.k_eff) < 1e-9


def test_the_sign_tells_the_fundamental_mode():
    x = np.linspace(0.0, 1.0, 200)
    assert solvers._one_sign(np, np.sin(np.pi * x)) and solvers._one_sign(np, -np.sin(np.pi * x))
    assert not solvers._one_sign(np, np.sin(2 * np.pi * x)) and not solvers._one_sign(np, np.sin(3 * np.pi * x))
    assert solvers._one_sign(np, np.where(x < 0.003, -0.01, 1.0))                     # an overshoot in one cell


def test_sp3_in_three_dimensions():
    """SP_N blocks on prisms: CG on the block without the correction."""
    from garnet.solver import MeshSPNEigenSolver
    m = hpmr_problem(1, 10, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=8.0,
                     central="air").to_model()
    found = []
    for choice in ({}, dict(linear_solver=gmres)):
        s = MeshSPNEigenSolver(m.mesh, m._materials, m._cellmat, order=1, mix_material=m._mix_material,
                               mix_weight=m._mix_weight, device="cpu", boundary_conditions="vacuum", **choice)
        assert (s._symmetric_parts is None) == bool(choice)
        assert type(s.ops[0]) and s._moment_op_cls is MeshGroupOperator
        found.append(s.solve(tol_k=1e-9, tol_source=1e-8))
    assert all(r.converged for r in found) and abs(found[0].k_eff - found[1].k_eff) < 1e-8
    print("SP3", found[0].solve_seconds, found[1].solve_seconds)
