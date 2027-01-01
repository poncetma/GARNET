"""What the solvers keep in memory (the memory review, 2027-01-01): nothing of a finished solve or
transient stays until a garbage collection, and Krylov vectors hold the core's cells only."""

import gc

import numpy as np
import pytest

from garnet import SN, SN2D1D, AdaptiveBDF, AdaptiveFTM, Kinetics, Material, TimeControl, TriReactor
from garnet.linalg import CoreVectors, FGMRESWorkspace, core_cells, fgmres
from garnet.solver import Fields
from garnet.tri import TriGrid

FUEL = Material(name="fuel", diffusion=[1.4, 0.9, 0.4], sigma_a=[0.01, 0.02, 0.08], chi=[1.0, 0.0, 0.0],
                nu_sigma_f=[0.006, 0.01, 0.14], sigma_s=[[0.0, 0.02, 0.0], [0.0, 0.0, 0.05], [0.0, 0.04, 0.0]])
KINETICS = Kinetics(velocities=[1e9, 1e7, 3e5], beta=[0.0065], decay=[0.08])


def _core(nz=None, n=12, radius=4.2):
    grid = TriGrid((n, n, 2) if nz is None else (n, n, 2, nz), 6.0, 40.0)
    i, j = np.indices((n, n))
    plane = np.repeat((np.hypot(i - n / 2 + 0.5, j - n / 2 + 0.5) < radius)[..., None], 2, axis=2)
    active = plane if nz is None else np.repeat(plane[..., None], nz, axis=-1)
    assert active.mean() < 0.5
    return TriReactor(grid, [FUEL], np.zeros(grid.shape, dtype=np.int64), active=active, kinetics=KINETICS)


@pytest.fixture
def collected():
    """No garbage collection during a test: what goes, goes by itself."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _solvers_alive():
    return [type(o).__name__ for o in gc.get_objects()
            if isinstance(o, (Fields, FGMRESWorkspace)) or type(o).__name__.endswith(("SNTransportSolver", "SN2D1DSolver"))]


@pytest.mark.parametrize("method, nz", [("diffusion", None), ("sp3", None), ("sdp2", None), ("sn", None), ("sn-2d1d", 4)])
def test_a_steady_solve_leaves_no_solver_behind(method, nz, collected):
    """Broken on purpose: the eigenvalue driver's own method as the mixer's callback, as until
    2027-01-01, keeps the whole solver."""
    transport = {"sn": SN(n_polar=1, n_azi=4), "sn-2d1d": SN2D1D(n_polar=1, n_azi=4)}.get(method)
    core = _core(nz)
    before = _solvers_alive()
    result = core.steady(method, device="cpu", transport=transport)
    assert result.converged and _solvers_alive() == before


STEPS = {"backward-euler": TimeControl(), "bdf2": TimeControl(scheme="bdf2"), "ftm2": TimeControl(scheme="ftm2"),
         "adaptive-bdf": TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-3)),
         "adaptive-ftm": TimeControl(scheme="ftm2", adaptive=AdaptiveFTM(rtol=1e-3))}


@pytest.mark.parametrize("step_solver", ["monolithic", "fixed-point"])
@pytest.mark.parametrize("method", ["diffusion", "sp3"])
@pytest.mark.parametrize("scheme", STEPS)
def test_a_transient_leaves_its_result_only(method, step_solver, scheme, collected):
    """Broken on purpose: the mixer's callback, as above."""
    if scheme.startswith("adaptive") and step_solver != "monolithic":
        pytest.skip("adaptive steps are monolithic")
    core = _core()
    hot = [FUEL.replace(sigma_a=[0.01, 0.02, 0.0801])]
    before = _solvers_alive()
    result = core.transient(0.03, 0.01, method=method, materials_at=lambda t: core.materials if t <= 0 else hot,
                            device="cpu", time=STEPS[scheme], step_solver=step_solver)
    assert result.power[-1] < 1.0 and _solvers_alive() == before


@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp2"])
def test_a_time_steps_vectors_hold_the_cores_cells_only(method, monkeypatch):
    """The same power and flux as with vectors of the whole array, in the same iterations."""
    from garnet import _diffusion_step, _moment_step
    core, shapes, like = _core(), [], FGMRESWorkspace.like.__func__

    def spy(cls, template, *args, **kwargs):
        shapes.append(template.shape)
        return like(cls, template, *args, **kwargs)
    monkeypatch.setattr(FGMRESWorkspace, "like", classmethod(spy))

    def run():
        shapes.clear()
        r = core.transient(0.03, 0.01, method=method, device="cpu",
                           materials_at=lambda t: core.materials if t <= 0 else [FUEL.replace(sigma_a=[0.01, 0.02, 0.081])])
        return r, shapes[-1]
    packed, small = run()
    for module in (_diffusion_step, _moment_step):
        monkeypatch.setattr(module, "core_cells", lambda *args: None)
    whole, large = run()
    assert small[-1] == core.active.sum() and large[-3:] == core.grid.shape
    np.testing.assert_allclose(packed.power, whole.power, rtol=1e-12)
    np.testing.assert_allclose(packed.raw.flux, whole.raw.flux, rtol=1e-9, atol=1e-12 * np.max(whole.raw.flux))
    assert list(packed.raw.step_iterations) == list(whole.raw.step_iterations)
    assert packed.power[-1] < 0.999


def test_core_vectors_solve_what_fgmres_solves():
    """A non-symmetric system on a third of an array, two groups. Broken on purpose: a permuted
    unpack gives another solution."""
    rng = np.random.default_rng(5)
    active = (np.arange(60) % 3 == 0).reshape(5, 12)
    n = int(active.sum())
    A = 4.0 * np.eye(2 * n) + 0.5 * rng.random((2 * n, 2 * n)) / n

    def apply(x):
        out = np.zeros_like(x)
        out[:, active] = (A @ x[:, active].ravel()).reshape(2, n)
        return out
    b = np.zeros((2, 5, 12))
    b[:, active] = rng.random((2, n))
    cells = core_cells(active, np)
    vectors = CoreVectors(np, (5, 12), cells)
    np.testing.assert_array_equal(vectors.unpack(vectors.pack(b)), b)
    x, iterations = vectors.fgmres(apply, b, np.zeros_like(b), None, precond=lambda r: 0.25 * r, rtol=1e-12, restart=30,
                                   workspace=vectors.workspace(b, 30))
    full, same = fgmres(apply, b, np.zeros_like(b), None, np, precond=lambda r: 0.25 * r, rtol=1e-12, restart=30)
    assert iterations == same
    np.testing.assert_allclose(x, full, atol=1e-13)
    np.testing.assert_allclose(x[:, active].ravel(), np.linalg.solve(A, b[:, active].ravel()), atol=1e-11)
    assert core_cells(np.ones((5, 12), bool), np) is None and core_cells(None, np) is None
    assert not vectors.fits(FGMRESWorkspace.like(b, restart=30), b, 30)
    assert vectors.fits(vectors.workspace(b, 30), b, 30) and not vectors.fits(vectors.workspace(b, 20), b, 30)


@pytest.mark.parametrize("method, nz", [("sn", None), ("sn", 4), ("sn-2d1d", 4)])
@pytest.mark.parametrize("scb_form", ["corner", "cell"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_cells_share_their_corner_blocks(method, nz, scb_form, adjoint, monkeypatch):
    """S_N on a CPU stores each distinct corner block once: the sweeps are those of a block per cell to
    the last bit, also after new cross sections in some cells. Broken on purpose: without the cross
    sections in the key, or with the classes kept over an update, the flux differs."""
    from garnet import _model_transport as build
    from garnet.tri_sn import TriSNTransportSolver
    grid = _core(nz).grid
    cells = np.zeros(grid.shape, dtype=np.int64)
    cells[3:6] = 1
    other = FUEL.replace(name="other", diffusion=[1.1, 0.7, 0.3])
    core = TriReactor(grid, [FUEL, other], cells, active=_core(nz).active, bc="vacuum", kinetics=KINETICS)
    options = dict(n_polar=1, n_azi=4, engine="levels", scb_form=scb_form)

    def sweeps():
        if method == "sn":
            solver = plane = build.tri_solver(core, "sn", "cpu", False, SN(**options), None, dict(adjoint=adjoint))
        else:
            solver = build.sn2d1d_solver(core, "cpu", False, SN2D1D(**options), None)
            plane = solver.planar
        fluxes = []
        for _ in range(2):
            rng = np.random.default_rng(3)
            for g in range(3):
                plane._bufs["rhs"][...] = rng.random(plane._bufs["rhs"].shape)
                plane._run_levels(g, False)
                fluxes.append(plane._bufs["psi"].copy())
            plane.st = plane.st.copy()
            inside = np.flatnonzero(plane._act_flat)
            plane.st.reshape(3, -1)[:, inside[::3]] *= 1.3     # cells of both materials
            plane._refresh_lv_tables()
        return plane, fluxes
    plane, shared = sweeps()
    plane._run_levels(0, False)
    tables = plane._lv_group[0]
    assert tables[0].blocks.shape[0] < 0.5 * sum(level.index.size for level in tables)
    monkeypatch.setattr(TriSNTransportSolver, "_block_classes", lambda self: None)
    plane, own = sweeps()
    assert not hasattr(plane._lv_tables(0)[0], "blocks")
    for a, b in zip(shared, own):
        np.testing.assert_array_equal(a, b)
    assert abs(shared[3] - shared[0]).max() > 0.01 * abs(shared[0]).max()


def test_the_levels_share_one_scratch():
    """The corner sweep's work arrays are views of the widest level's."""
    from garnet import _model_transport as build
    core = _core(4)
    core = TriReactor(core.grid, [FUEL], core.material_map, active=core.active, bc="vacuum")
    solver = build.tri_solver(core, "sn", "cpu", False, SN(n_polar=1, n_azi=4, engine="levels"), None, None)
    work = solver._bufs["work"]
    assert len(work) > 2 and max(len(w.corner_flux) for w in work) > min(len(w.corner_flux) for w in work)
    for name in work[0]._fields:
        arrays = [getattr(w, name) for w in work]
        assert all(np.shares_memory(arrays[0], a) for a in arrays)


def test_the_core_cells_take_a_mask_from_the_host():
    """On a GPU a solver's ``active`` may be a NumPy array, which CuPy's flatnonzero refuses (the automatic
    shift of diffusion on the 3-D HP-MR stopped there, request 0329). Broken on purpose: without asarray."""
    from types import SimpleNamespace

    class Device(np.ndarray):
        pass

    def flatnonzero(a):
        if not isinstance(a, Device):
            raise TypeError("'a' must be a cupy.ndarray object")
        return np.flatnonzero(np.asarray(a))
    device = SimpleNamespace(asarray=lambda a: np.asarray(a).view(Device), flatnonzero=flatnonzero)
    np.testing.assert_array_equal(core_cells(np.array([0, 1, 0, 0, 1], bool), device), [1, 4])
