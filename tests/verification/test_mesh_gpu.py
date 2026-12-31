"""The unstructured-mesh solvers on the GPU equal their CPU runs (added
2026-12-11: every other mesh test runs on the CPU). Small problems, one solve
per device: mesh diffusion with unequal face and boundary discontinuity
factors (forward and adjoint), a skewed bare mesh (non-orthogonal correction,
GMRES), the mesh SP3/SDP1 solvers (coupled Marshak vacuum), a two-step mesh
transient, and UnstructuredDiffusionSolver. Skipped without a usable GPU."""

import numpy as np
import pytest

from garnet import (MeshDiffusionEigenSolver, MeshGroupOperator, MeshSDP1EigenSolver,
                    MeshSP3EigenSolver, TransientSolver, UnstructuredDiffusionSolver)
from garnet.backend import asnumpy
from garnet.mesh import MeshGrid

from test_mesh_moments import materials, rectangles
from test_mesh_skewed import MAT, _diagonal_cut_square
from test_mesh_solver_contracts import KIN, _mesh_problem

TIGHT = dict(tol_k=1e-11, tol_source=1e-10)


@pytest.fixture(scope="module", autouse=True)
def gpu():
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU device")
    except Exception as exc:                       # runtime present, driver not
        pytest.skip(f"GPU runtime unavailable: {exc}")


def _same(run, k_rel=1e-9, flux_rel=1e-7):
    """run(device) -> (k, flux): the GPU run equals the CPU run."""
    (k_cpu, f_cpu), (k_gpu, f_gpu) = run("cpu"), run("gpu")
    assert k_gpu == pytest.approx(k_cpu, rel=k_rel)
    f_cpu, f_gpu = np.asarray(asnumpy(f_cpu)), np.asarray(asnumpy(f_gpu))
    np.testing.assert_allclose(f_gpu / f_gpu.max(), f_cpu / f_cpu.max(), rtol=flux_rel, atol=1e-12)


def _slab():
    """Four unequal rectangles, two materials, vacuum at both x ends."""
    mesh = rectangles([1., 2., 1.5, 3.], 2.)
    specs = ["vacuum" if S == 2. else "reflective" for owner, S, d in mesh.bfaces]
    return mesh, specs, [0, 1, 0, 1]


@pytest.mark.parametrize("adjoint", [False, True])
def test_mesh_diffusion_with_unequal_factors(adjoint):
    mesh, specs, cm = _slab()
    rng = np.random.default_rng(5)
    face_df = rng.uniform(.8, 1.25, (2, len(mesh.faces), 2))      # nonsymmetric operator
    boundary_df = rng.uniform(.8, 1.25, (2, len(mesh.bfaces)))

    def run(device):
        r = MeshDiffusionEigenSolver(mesh, materials(), cm, boundary_conditions=specs,
                                     face_df=face_df, boundary_df=boundary_df,
                                     device=device).solve(adjoint=adjoint, **TIGHT)
        return r.k_eff, r.flux
    _same(run)


def test_skewed_bare_mesh_with_the_correction():
    mesh = _diagonal_cut_square(6, perturb=0.3)
    cm = np.zeros(mesh.n_cells, int)

    def run(device):
        r = MeshDiffusionEigenSolver(mesh, [MAT], cm, boundary_conditions="vacuum",
                                     device=device).solve(**TIGHT)
        return r.k_eff, r.flux
    _same(run)


@pytest.mark.parametrize("cls", [MeshSP3EigenSolver, MeshSDP1EigenSolver])
def test_mesh_moment_solvers_with_marshak(cls):
    mesh, specs, cm = _slab()

    def run(device):
        solver = cls(mesh, materials(), cm, boundary_conditions=specs, device=device)
        assert solver.marshak_vacuum
        r = solver.solve(tol_k=1e-10, tol_source=1e-9)
        return r.k_eff, r.flux
    _same(run, k_rel=1e-8, flux_rel=1e-6)


def test_two_step_mesh_transient():
    q, problem_at = _mesh_problem()

    def run(device):
        r = TransientSolver(MeshGrid(q.mesh, q.alpha_boundary), problem_at, KIN,
                            group_operator=MeshGroupOperator,
                            eig_solver=MeshDiffusionEigenSolver, device=device,
                            linear_solver="gmres").solve(0.02, 0.01, tol_step=1e-10,
                                                         steady_kwargs=TIGHT)
        return r.power[-1], r.power
    _same(run)


def test_unstructured_diffusion_solver():
    mesh = _diagonal_cut_square(6, perturb=0.3)
    cm = np.zeros(mesh.n_cells, int)

    def run(device):
        r = UnstructuredDiffusionSolver(mesh, [MAT], cm, device=device).solve(**TIGHT)
        return r.k_eff, r.flux
    _same(run)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_moments_on_a_refined_mesh(method):
    """Hanging nodes: the correction and its coupled vacuum part (a sparse
    matrix on the device), forward, adjoint and two transient steps."""
    from garnet import Kinetics
    from test_mesh_moment_correction import _model
    from test_model_refine import FUEL
    kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                        chi_delayed=[1.0, 0.0])
    mesh = _model(8).set_kinetics(kinetics).refine(lambda c: c[0] > 12.0 and c[1] > 12.0)
    for adjoint in (False, True):
        def run(device):
            r = mesh.steady(method, device=device, adjoint=adjoint, **TIGHT)
            return r.k_eff, r.flux
        _same(run)
    hot = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.003)
    power = [mesh.transient(0.02, 0.01, method=method, device=device, tol_step=1e-9,
                            materials_at=lambda t: {"fuel": hot} if t > 0 else {},
                            steady_kwargs=TIGHT).power for device in ("cpu", "gpu")]
    assert power[0][-1] > 1.1
    np.testing.assert_allclose(power[1], power[0], rtol=1e-7)


@pytest.mark.parametrize("cls", [MeshSP3EigenSolver, MeshSDP1EigenSolver])
def test_moment_solvers_take_the_lu_on_a_gpu(cls):
    """On a mesh of equal cells too, where a GPU took Jacobi until 2026-12-31. Same k, several
    times fewer inner iterations."""
    mesh, cells = rectangles([1.0] * 24, 2.0), [0, 1] * 12
    runs = {}
    for choice in ("auto", "jacobi"):
        s = cls(mesh, materials(), cells, device="gpu", block_preconditioner=choice)
        assert s.block_preconditioner == ("lu" if choice == "auto" else "jacobi")
        runs[choice] = s.solve(**TIGHT)
    assert runs["auto"].k_eff == pytest.approx(runs["jacobi"].k_eff, abs=1e-9)
    assert 2 * runs["auto"].inner_iterations < runs["jacobi"].inner_iterations
