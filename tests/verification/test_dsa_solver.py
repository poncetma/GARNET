"""The DSA's diffusion solves on a CPU: LU in a symmetric ordering, or multigrid cycles on larger 3-D meshes
(the memory review, 2027-01-01). They accelerate the transport iteration: k and flux do not depend on them."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from garnet import SN, SN2D1D, Material, TriReactor, linalg
from garnet.tri import TriGrid

FUEL = Material(name="fuel", diffusion=[1.4, 0.5], sigma_a=[0.01, 0.08], chi=[1.0, 0.0],
                nu_sigma_f=[0.007, 0.13], sigma_s=[[0.3, 0.02], [0.0, 1.0]])
REFLECTOR = Material(name="reflector", diffusion=[1.2, 0.3], sigma_a=[0.0005, 0.01], chi=[1.0, 0.0],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.25, 0.03], [0.0, 1.1]])
pytest.importorskip("pyamg")


def _core(n=10, nz=6):
    grid = TriGrid((n, n, 2, nz), 6.0, 60.0)
    cells = np.zeros(grid.shape, dtype=np.int64)
    cells[:2], cells[..., 0] = 1, 1
    return TriReactor(grid, [FUEL, REFLECTOR], cells, bc="vacuum")


def _laplacian(n):
    one = sp.diags([-1.0, 2.05, -1.0], [-1, 0, 1], shape=(n, n))
    eye = sp.identity(n)
    return (sp.kron(sp.kron(one, eye), eye) + sp.kron(sp.kron(eye, one), eye)
            + sp.kron(sp.kron(eye, eye), one)).tocsr()


def test_the_symmetric_ordering_solves_exactly_with_less_fill():
    """Broken on purpose: SuperLU's default ordering has twice the fill."""
    A, b = _laplacian(14), np.random.default_rng(1).random(14**3)
    solve = linalg.diffusion_accelerator(A, "lu")
    np.testing.assert_allclose(A @ solve(b), b, atol=1e-12)
    assert solve.__self__.nnz < 0.7 * splu(A.tocsc()).nnz


def test_the_automatic_choice():
    """Broken on purpose: a rule without the dimension takes multigrid on planes too."""
    A = _laplacian(6)
    def kind(**options):
        return "lu" if hasattr(linalg.diffusion_accelerator(A, **options), "__self__") else "amg"
    assert kind(three_d=True, cells=linalg.DSA_AMG_CELLS + 1) == "amg"
    assert kind(three_d=True, cells=linalg.DSA_AMG_CELLS) == kind(three_d=False, cells=10**6) == "lu"
    assert kind(method="amg") == "amg" and kind(method="lu", three_d=True, cells=10**6) == "lu"
    with pytest.raises(ValueError, match="dsa_solver"):
        linalg.diffusion_accelerator(A, "cg")


def test_multigrid_solves_to_a_hundredth_on_flat_cells():
    """Strong in-plane and weak axial coupling, as flat prisms have: a residual below 1e-2. Broken on purpose: two
    fixed cycles leave more."""
    n = 24
    one, eye = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)), sp.identity(n)
    A = (20.0 * sp.kron(sp.kron(one, eye), eye) + 20.0 * sp.kron(sp.kron(eye, one), eye)
         + sp.kron(sp.kron(eye, eye), one) + 1e-3 * sp.identity(n**3)).tocsr()
    b = np.ones(n**3)
    left = [np.linalg.norm(A @ linalg.diffusion_accelerator(A, "amg", fixed=f)(b) - b) / np.linalg.norm(b) for f in (False, True)]
    assert left[0] <= 1e-2 < left[1]


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_k_and_flux_do_not_depend_on_it(method):
    """Converged to 1e-9 with both, in about the same sweeps."""
    transport = SN(n_polar=1, n_azi=4, engine="levels") if method == "sn" else SN2D1D(n_polar=1, n_azi=4, engine="levels")
    made, real, results = [], linalg.diffusion_accelerator, {}
    import garnet.tri_sn as tri_sn

    def spy(A, name="auto", **options):
        made.append((name, options["three_d"], options["cells"]))
        return real(A, name, **options)
    tri_sn.diffusion_accelerator, core = spy, _core()
    try:
        for name in ("lu", "amg"):
            made.clear()
            results[name] = core.steady(method, device="cpu", transport=transport, solver_kwargs=dict(dsa_solver=name),
                                        tol_k=1e-9, tol_source=1e-8)
            assert made and set(made) == {(name, True, core.active.sum())}
    finally:
        tri_sn.diffusion_accelerator = real
    lu, amg = results["lu"], results["amg"]
    assert lu.converged and amg.converged
    assert amg.k_eff == pytest.approx(lu.k_eff, abs=1e-8)
    np.testing.assert_allclose(amg.flux, lu.flux, rtol=1e-6)
    assert abs(amg.sweeps - lu.sweeps) <= 0.03 * lu.sweeps


def test_a_wrong_name_is_refused():
    with pytest.raises(ValueError, match="dsa_solver"):
        _core().steady("sn", device="cpu", solver_kwargs=dict(dsa_solver="ilu"))
