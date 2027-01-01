"""The eigenvalue iteration's settings: the automatic Wielandt shift, ``EigenControl``, and the
settings of ``SN`` and ``SN2D1D`` added on 2027-01-01.

Broken on purpose: see each test. The shift is a matter of cost, so k is compared
to the plain iteration and the iteration counts show that it ran.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import garnet
from garnet import (SN, SN2D1D, DiffusionEigenSolver, EigenControl, HexLattice, Material, MeshModel,
                    Model, TriDiffusionEigenSolver, TriReactor, Unsupported)
from garnet.mesh import assemble_mesh
from garnet.solver import AUTO_WIELANDT_SHIFT, _PowerIterationSolver
from garnet.tri import TriGrid

DOWN = [[0.0, 0.02, 0.0], [0.0, 0.0, 0.05], [0.0, 0.0, 0.0]]
UP = [[0.0, 0.02, 0.0], [0.0, 0.0, 0.05], [0.0, 0.04, 0.0]]


def _fuel(scatter):
    return Material(name="fuel", diffusion=[1.4, 0.9, 0.4], sigma_a=[0.01, 0.02, 0.08],
                    nu_sigma_f=[0.006, 0.01, 0.14], sigma_s=scatter, chi=[1.0, 0.0, 0.0])


def _cartesian(scatter=UP):
    return Model(size=(60, 60), cells=(12, 12)).fill(_fuel(scatter)).set_boundary("vacuum")


def _triangular(scatter=UP, shape=(8, 8, 2)):
    grid = TriGrid(shape, 6.0, 40.0)
    return TriReactor(grid, [_fuel(scatter)], np.zeros(grid.shape, dtype=np.int64), bc="vacuum")


def _mesh(scatter=UP, n=8):
    x = np.linspace(0.0, 50.0, n + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    at = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    cells = [t for i in range(n) for j in range(n)
             for t in ((at[i, j], at[i + 1, j], at[i + 1, j + 1]),
                       (at[i, j], at[i + 1, j + 1], at[i, j + 1]))]
    return (MeshModel(assemble_mesh(np.c_[X.ravel(), Y.ravel()], cells, [0] * len(cells)))
            .fill(_fuel(scatter)).set_boundary("vacuum"))


MODELS = dict(cartesian=_cartesian, triangular=_triangular, mesh=_mesh)


# ------------------------------------------------------------ the automatic shift
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp2"])
def test_the_shift_is_on_with_upscatter_and_k_is_the_same(method, adjoint):
    """Broken on purpose: with the former default (None) the outers are equal."""
    tol = dict(device="cpu", adjoint=adjoint, tol_k=1e-9, tol_source=1e-8, keep_solver=True)
    auto = _cartesian().steady(method, **tol)
    plain = _cartesian().steady(method, eigen=EigenControl(shift=None), **tol)
    assert auto.converged and plain.converged
    assert auto.solver.wielandt_shift_used == AUTO_WIELANDT_SHIFT
    assert plain.solver.wielandt_shift_used is None
    assert auto.k_eff == pytest.approx(plain.k_eff, abs=2e-8)
    np.testing.assert_allclose(auto.flux / auto.flux.sum(), plain.flux / plain.flux.sum(),
                               rtol=1e-5)
    assert auto.outer_iterations < plain.outer_iterations


def test_the_shift_stays_off_without_upscatter_and_where_it_cannot_run():
    """Broken on purpose: a rule that looks at the number of groups only turns it on."""
    down = _cartesian(DOWN).steady(device="cpu", keep_solver=True)
    assert down.solver.wielandt_shift_used is None
    assert not down.solver.has_upscatter
    coarse = _cartesian().steady(device="cpu", keep_solver=True,
                                 eigen=EigenControl(cmfd=dict(blocks=(3, 3, 1))))
    assert coarse.solver.wielandt_shift_used is None and coarse.solver.cmfd_seconds > 0.0
    s = coarse.solver
    s.delayed_drift = lambda F: [0.0 * F] * 3                 # moving fuel
    s.solve(tol_k=1e-5, tol_source=1e-4)
    assert s.wielandt_shift_used is None
    with pytest.raises(Unsupported, match="Wielandt"):
        s.solve(wielandt_shift=0.3)


def test_multigroup_settings_need_the_shift():
    up, down = (_cartesian(x)._eigen_solver(device="cpu") for x in (UP, DOWN))
    up.solve(multigroup_kwargs=dict(restart=5), tol_k=1e-5, tol_source=1e-4)
    with pytest.raises(ValueError, match="multigroup_kwargs"):
        down.solve(multigroup_kwargs=dict(restart=5))
    with pytest.raises(ValueError, match="multigroup_kwargs"):
        up.solve(wielandt_shift=None, multigroup_kwargs=dict(restart=5))
    with pytest.raises(ValueError, match="auto"):
        up.solve(wielandt_shift="on")


@pytest.mark.parametrize("states_free, restart", [(1000, 20), (60, 16), (41, 10), (20, None)])
def test_the_shifted_solves_vectors_must_fit_on_a_gpu(states_free, restart):
    """2 restart + 4 copies of the group states within 0.6 of the free memory (a stand-in for
    CuPy; no GPU needed). Broken on purpose: without the test every case keeps restart 20."""
    state = [np.zeros((10, 10)) for _ in range(3)]
    size = sum(s.nbytes for s in state)
    device = SimpleNamespace(mem_info=(states_free * size // 2, 0))
    xp = SimpleNamespace(get_default_memory_pool=lambda: SimpleNamespace(
        free_bytes=lambda: states_free * size - states_free * size // 2),
        cuda=SimpleNamespace(Device=lambda: device))
    solver = SimpleNamespace(xp=xp, _initial_state=lambda: state)
    shift, options = _PowerIterationSolver._auto_shift(solver, None)
    if restart is None:
        assert shift is None and options is None
    else:
        assert shift == AUTO_WIELANDT_SHIFT and options == dict(restart=restart)
        assert (2 * restart + 4) * size <= 0.6 * states_free * size
    assert _PowerIterationSolver._auto_shift(solver, dict(restart=30)) == (
        AUTO_WIELANDT_SHIFT, dict(restart=30))


# ------------------------------------------------------------ steady(eigen=)
@pytest.mark.parametrize("kind", MODELS)
def test_every_setting_reaches_the_solver(kind, monkeypatch):
    """Broken on purpose: a field dropped from EigenControl.solve_options is missing here."""
    seen = {}

    def solve(self, *args, **kwargs):
        seen.update(kwargs, precision=self.dtype)
        raise RuntimeError("stop")
    monkeypatch.setattr(_PowerIterationSolver, "solve", solve)
    monkeypatch.setattr("garnet.model._check_keywords", lambda *a: None)
    eigen = EigenControl(shift=0.2, shift_mode="adaptive", anderson_depth=3, cmfd=dict(blocks=2),
                         dtype="float32")
    with pytest.raises(RuntimeError, match="stop"):
        MODELS[kind]().steady("sp3", device="cpu", eigen=eigen)
    assert {k: seen[k] for k in ("wielandt_shift", "wielandt_mode", "anderson_depth", "cmfd")} == dict(
        wielandt_shift=0.2, wielandt_mode="adaptive", anderson_depth=3, cmfd=dict(blocks=2))
    assert np.dtype(seen["precision"]) == np.float32


@pytest.mark.parametrize("kind", MODELS)
def test_the_former_keywords_warn_and_give_the_same(kind):
    model, tol = MODELS[kind](), dict(device="cpu", tol_k=1e-7, tol_source=1e-6)
    new = model.steady("sp3", eigen=EigenControl(shift=0.1, anderson_depth=2), **tol)
    with pytest.warns(DeprecationWarning, match="EigenControl"):
        old = model.steady("sp3", wielandt_shift=0.1, anderson_depth=2, **tol)
    assert old.k_eff == new.k_eff and old.outer_iterations == new.outer_iterations
    with pytest.raises(TypeError, match="eigen"):
        model.steady("sp3", wielandt_shift=0.1, eigen=EigenControl(), **tol)


def test_wrong_settings_are_refused():
    model = _cartesian()
    for bad in (dict(shift=0.0), dict(shift="on"), dict(shift=float("inf")), dict(shift_mode="x"),
                dict(anderson_depth=0), dict(dtype="float16")):
        with pytest.raises(ValueError, match="EigenControl"):
            EigenControl(**bad)
    with pytest.raises(TypeError, match="EigenControl"):
        model.steady(eigen=dict(shift=0.1))
    with pytest.raises(Unsupported, match="transport="):
        model.steady("sn", eigen=EigenControl(), device="cpu")
    with pytest.raises(TypeError, match="both"):
        model.steady(eigen=EigenControl(dtype="float32"), solver_kwargs=dict(dtype=np.float32))


def test_the_models_solve_to_the_solvers_tolerances():
    """Until 2027-01-01 the models took 1e-6 and 1e-5: up to 1.1 pcm off on the 3-D HP-MR (SDP1)."""
    def defaults(f):
        p = inspect.signature(f).parameters
        return p["tol_k"].default, p["tol_source"].default
    want = defaults(DiffusionEigenSolver.solve)
    assert want == defaults(TriDiffusionEigenSolver.solve) == (1e-7, 1e-6)
    for cls in (Model, TriReactor, HexLattice, MeshModel):
        assert defaults(cls.steady) == want, cls.__name__


# ------------------------------------------------------------ SN and SN2D1D
def _attributes(model, method, transport):
    """The solver a steady() call builds, unsolved."""
    from garnet import _model_transport as t
    if method == "sn-2d1d":
        return t.sn2d1d_solver(model, "cpu", False, transport, None)
    if isinstance(model, TriReactor):
        return t.tri_solver(model, "sn", "cpu", False, transport, None, None)
    if isinstance(model, MeshModel):
        return t.mesh_solver(model, "cpu", False, transport, None)
    return t.cartesian_solver(model, "sn", "cpu", False, transport, None, None)


def test_the_new_sn_settings_reach_the_engines():
    """Broken on purpose: a name left out of SN.engine_options keeps the engine's default."""
    s = _attributes(_triangular(), "sn", SN(scb_form="cell", cmfd_coarsening=2, engine="levels",
                                            sweep="fused"))
    d = _attributes(_triangular(), "sn", SN())
    assert (s.scb_form, s.cmfd_coarsening, s.sweep) == ("cell", 2, "fused")
    assert (d.scb_form, d.cmfd_coarsening, d.sweep) == ("corner", 1, "levels")
    c = _attributes(_cartesian(), "sn", SN(cmfd_coarsening=3))
    assert c.cmfd_coarsening == 3 and _attributes(_cartesian(), "sn", SN()).cmfd_coarsening == 1


def test_the_new_2d1d_settings_reach_the_solver():
    model = _triangular(shape=(6, 6, 2, 4))
    s = _attributes(model, "sn-2d1d", SN2D1D(scb_form="cell", engine="levels", sweep="fused",
                                             cmfd_coarsening=2, inner="sweep"))
    d = _attributes(model, "sn-2d1d", SN2D1D())
    assert (s.planar.scb_form, s.planar.sweep, s.cmfd_coarsening, s.inner) == ("cell", "fused", 2, "sweep")
    assert (d.planar.scb_form, d.planar.sweep, d.inner) == ("corner", "levels", "krylov")


def test_transport_settings_an_engine_lacks_are_refused():
    for model, bad, text in ((_cartesian(), SN(scb_form="corner"), "scb_form"),
                             (_cartesian(), SN(cmfd_coarsening="auto"), "auto"),
                             (_mesh(), SN(cmfd_coarsening=2), "cmfd_cells"),
                             (_mesh(), SN(sweep="fused"), "sweep")):
        with pytest.raises(ValueError, match=text):
            _attributes(model, "sn", bad)
    for bad in (dict(cmfd_coarsening=0), dict(cmfd_coarsening="b"), dict(sweep="x"), dict(scb_form="x")):
        with pytest.raises(ValueError, match="SN"):
            SN(**bad)
        with pytest.raises(ValueError, match="SN"):
            SN2D1D(**bad)
    with pytest.raises(ValueError, match="inner"):
        SN2D1D(inner="x")
