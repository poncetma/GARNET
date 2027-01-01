"""Every steady method and geometry returns the same attributes (docs/model_api_overhaul_plan.md,
step 6), with the meaning ReactorResult's docstring gives them."""

import json

import numpy as np
import pytest

import garnet
from garnet import SN, SN2D1D, CylindricalModel, EigenControl, Material, MeshModel, Model, TriReactor
from garnet.mesh import assemble_mesh
from garnet.tri import TriGrid

FUEL = Material(name="fuel", diffusion=[1.4, 0.9, 0.4], sigma_a=[0.01, 0.02, 0.08], chi=[1.0, 0.0, 0.0],
                nu_sigma_f=[0.006, 0.01, 0.14], sigma_s=[[0.0, 0.02, 0.0], [0.0, 0.0, 0.05], [0.0, 0.04, 0.0]])
QUAD = dict(n_polar=2, n_azi=4)
MOMENT = ("diffusion", "sp3", "sdp1")


def _cartesian(nz=None):
    size, cells = ((40, 40), (6, 6)) if nz is None else ((40, 40, 40), (6, 6, nz))
    return Model(size=size, cells=cells).fill(FUEL).set_boundary("vacuum")


def _triangular(nz=None):
    grid = TriGrid((6, 6, 2) if nz is None else (6, 6, 2, nz), 7.0, 40.0)
    return TriReactor(grid, [FUEL], np.zeros(grid.shape, dtype=np.int64), bc="vacuum")


def _mesh():
    x = np.linspace(0.0, 40.0, 7)
    X, Y = np.meshgrid(x, x, indexing="ij")
    at = np.arange(49).reshape(7, 7)
    cells = [t for i in range(6) for j in range(6)
             for t in ((at[i, j], at[i + 1, j], at[i + 1, j + 1]), (at[i, j], at[i + 1, j + 1], at[i, j + 1]))]
    return (MeshModel(assemble_mesh(np.c_[X.ravel(), Y.ravel()], cells, [0] * 72))
            .fill(FUEL).set_boundary("vacuum"))


CASES = [("cartesian", _cartesian, m, None) for m in MOMENT]
CASES += [("triangular", _triangular, m, None) for m in MOMENT] + [("mesh", _mesh, m, None) for m in MOMENT]
CASES += [("r-z", lambda: CylindricalModel(radius=30, height=40, cells=(6, 8)).fill(FUEL).set_boundary("vacuum"),
           "diffusion", None)]
CASES += [(g, f, "sn", SN(**QUAD)) for g, f in (("cartesian", _cartesian), ("triangular", _triangular), ("mesh", _mesh))]
CASES += [(g, lambda f=f: f(4), "sn-2d1d", SN2D1D(**QUAD)) for g, f in (("cartesian", _cartesian), ("triangular", _triangular))]


@pytest.mark.parametrize("geometry, build, method, transport", CASES, ids=[f"{c[0]}-{c[2]}" for c in CASES])
def test_every_method_returns_the_same_attributes(geometry, build, method, transport):
    """Broken on purpose: a history dropped by an engine is None here, a requested device stays "auto"."""
    model = build()
    r = model.steady(method, transport=transport, keep_solver=True)
    assert r.converged and r.geometry == geometry and r.method == method and not r.adjoint
    cells = r.flux.shape[1:]
    assert r.precision == "float64" and r.device not in (None, "auto")
    for values, kind in ((r.active, bool), (r.material_map, np.integer), (r.cell_volumes, np.floating)):
        assert values.shape == cells and np.issubdtype(values.dtype, kind)
    assert [m.name for m in r.materials] == ["fuel"]
    assert r.mix_material is None and r.mix_weight is None and r.absorber_fraction() is None
    assert r.boundary_conditions is not None and r.model is model
    assert len(r.k_history) == len(r.source_error_history) == r.outer_iterations
    assert r.k_history[-1] == pytest.approx(r.k_eff, rel=1e-12)
    assert r.source_error_history[-1] < 1e-4 < max(r.source_error_history)
    transported = method.startswith("sn")
    assert (r.sweeps is not None) == transported and r.inner_iterations > 0
    assert r.wielandt_shift == (0.3 if r.solver is not None and hasattr(r.solver, "wielandt_shift_used") else None)
    if method in ("sp3", "sdp1"):
        np.testing.assert_allclose(r.moments()[:, 0], r.flux, rtol=1e-9)
    elif transported:
        assert r.angular_moments(1)["current"].shape == (3, 3, *cells)
    for other in (r.angular_moments if not transported else r.moments,):
        with pytest.raises(ValueError):
            other()
    # the view and the dictionary take them from the result
    view, out = garnet.steady_view(r), r.basic_results()
    for name in ("geometry", "precision", "k_history", "source_error_history", "wielandt_shift", "timings", "device"):
        assert getattr(view, name) == getattr(r, name), name
    assert out["wielandt_shift"] == r.wielandt_shift and out["geometry"] == geometry
    json.dumps(out)


def test_the_arrays_are_those_of_the_solved_state():
    model = _cartesian()
    other = FUEL.replace(name="other", sigma_a=[0.02, 0.03, 0.09])
    model.add_box(other, x=(0, 20))
    r = model.steady(device="cpu")
    before = r.material_map.copy()
    model.add_box(FUEL, x=(0, 20))
    np.testing.assert_array_equal(r.material_map, before)
    assert (before == 1).sum() == 18
    with pytest.raises(ValueError, match="read-only"):
        r.material_map[...] = 0
    with pytest.raises(ValueError, match="read-only"):
        r.active[...] = False


def test_settings_show_in_the_result():
    r = _cartesian().steady(device="cpu", eigen=EigenControl(shift=0.1, dtype="float32"), tol_k=1e-5, tol_source=1e-4)
    assert r.wielandt_shift == 0.1 and r.precision == "float32"
    assert _cartesian().steady(device="cpu", eigen=EigenControl(shift=None)).wielandt_shift is None


def test_a_bare_solvers_result_has_them_through_the_view():
    model = _triangular()
    solver = model._eigen_solver("diffusion", "cpu")
    view = garnet.steady_view(solver.solve(), model, solver=solver)
    assert view.wielandt_shift == 0.3 and len(view.k_history) == view.outer_iterations
    assert view.geometry == "triangular" and len(view.source_error_history) == view.outer_iterations
