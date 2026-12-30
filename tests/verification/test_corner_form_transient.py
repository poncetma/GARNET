"""Transients with scb_form="corner" on the triangular S_N and 2D/1D engines,
against the mesh engines (garnet.mesh_sn_transient, garnet.mesh_2d1d), whose
stepper holds corners as cells of their own.

The triangular stepper holds cells: precursors have no corner shape of their
own and are emitted with that of the present production. So the two agree to
round-off with next to no delayed neutrons, and closely with them.
"""

import numpy as np
import pytest

from garnet import SN, SN2D1D, Kinetics, TimeControl
from garnet.tri_sn import TriSNTransportSolver
from test_lattice_refine_mesh import _lattice

STEADY = dict(tol_k=1e-11, tol_source=1e-10)
DELAYED = Kinetics(velocities=[1e7, 2e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                   chi_delayed=[1.0, 0.0])
PROMPT = Kinetics(velocities=[1e7, 2e5], beta=[1e-12, 1e-12], decay=[0.08, 1.2],
                  chi_delayed=[1.0, 0.0])


def _core(kinetics, method, mesh=False):
    lattice = _lattice(2, 3).set_kinetics(kinetics) if method == "sn-2d1d" else \
        _lattice(3).set_kinetics(kinetics)
    if method == "sn-2d1d":
        lattice.extrude(20.0, 3, boundary="vacuum")
    return lattice.refine_mesh(levels=0).set_kinetics(kinetics) if mesh else lattice.build()


def _run(model, method="sn", dt=1e-3, steps=3, hot=1.004, engine=None, scheme="backward-euler",
         tol_step=1e-9, solver_kwargs=None, device="cpu", after=0.0, diffusion=1.0, **kw):
    fuel = max(model.materials, key=lambda m: np.max(m.nu_sigma_f))
    new = fuel.replace(nu_sigma_f=np.asarray(fuel.nu_sigma_f) * hot,
                       diffusion=np.asarray(fuel.diffusion) * diffusion)
    triangular = type(model).__name__ != "MeshModel"
    transport = (SN if method == "sn" else SN2D1D)(scheme="scb", n_polar=1, n_azi=12,
                                                   engine=engine)
    return model.transient(
        steps * dt, dt, materials_at=lambda t: {fuel.name: new} if t > after else {}, method=method,
        device=device, tol_step=tol_step, steady_kwargs=STEADY, transport=transport,
        time=TimeControl(scheme=scheme), solver_kwargs=dict(
            dict(scb_form="corner") if triangular else {}, **(solver_kwargs or {})), **kw).power


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
@pytest.mark.parametrize("scheme", ["backward-euler", "bdf2", "crank-nicolson"])
def test_equals_the_mesh_engine(method, scheme):
    a, b = (_run(_core(PROMPT, method, mesh), method, scheme=scheme) for mesh in (False, True))
    assert b[-1] > 1.05
    np.testing.assert_allclose(a, b, rtol=1e-7)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_crank_nicolson_restarts_by_corner(method, monkeypatch):
    """Sigma_t jumps at a time step: the restart's rate needs the scattering of
    every corner, as its collisions. Broken (until 2026-12-29): one value per
    cell, whose wrong shape Crank-Nicolson never damps."""
    kw = dict(scheme="crank-nicolson", after=1e-3, event_times=[1e-3], diffusion=1.02,
              hot=1.02)
    a, b = (_run(_core(PROMPT, method, mesh), method, **kw) for mesh in (False, True))
    assert abs(b[-1] - 1.0) > 1e-3
    np.testing.assert_allclose(a, b, rtol=1e-7)
    from garnet.sn2d1d_stepper import _Engine2D1D
    engine = TriSNTransportSolver if method == "sn" else _Engine2D1D
    monkeypatch.setattr(engine, "t_source_psi", lambda self, g, iso, state: self.t_cell_to_psi(iso))
    try:
        broken = _run(_core(PROMPT, method), method, max_sweeps=60, **kw)
    except RuntimeError:
        return
    assert np.max(np.abs(broken / b - 1)) > 1e-4


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_delayed_neutrons(method):
    a, b = (_run(_core(DELAYED, method, mesh), method, dt=0.01) for mesh in (False, True))
    assert b[-1] > 1.05
    np.testing.assert_allclose(a, b, rtol=1e-5)
    # broken: the default form, one source per cell
    c = _run(_core(DELAYED, method), method, dt=0.01, solver_kwargs=dict(scb_form="cell"))
    assert abs(c[-1] / b[-1] - 1) > 1e-4


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_unperturbed_core_stays(method):
    np.testing.assert_allclose(_run(_core(DELAYED, method), method, hot=1.0), 1.0, atol=1e-8)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_engines_and_step_cmfd_agree(method):
    core = _core(DELAYED, method)
    runs = [_run(core, method, engine=e, solver_kwargs=kw) for e, kw in (
        ("lu", None), ("levels", None), ("levels", dict(step_acceleration="none")))]
    for r in runs[1:]:
        np.testing.assert_allclose(r, runs[0], rtol=2e-8)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_broken_time_source_by_cell(method, monkeypatch):
    core = _core(PROMPT, method)
    good, real = _run(core, method, engine="lu", dt=1e-4), TriSNTransportSolver._corner_time_source

    def flat(self, g, psi_old):
        return real(self, g, np.broadcast_to(psi_old.mean(-1, keepdims=True), psi_old.shape))
    monkeypatch.setattr(TriSNTransportSolver, "_corner_time_source", flat)
    try:
        bad = _run(core, method, engine="lu", dt=1e-4, max_sweeps=60)
    except RuntimeError:
        return
    assert np.max(np.abs(bad / good - 1)) > 1e-5


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_gpu(method):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    core = _core(DELAYED, method)
    np.testing.assert_allclose(_run(core, method, device="gpu"), _run(core, method), rtol=2e-8)


def test_without_the_step_cmfd_the_source_is_iterated_per_corner(monkeypatch):
    """Iterating on the cell source alone leaves the shape inside the triangles
    to a lag that the Anderson mixing does not see: 46 sweeps for the first step
    here against 24, the cell form 14. The same power."""
    from garnet import TransientSNSolver, TriSNTransportSolver
    from garnet import sn_stepper
    from test_precursor_drift_tri_2d1d import KIN2, MATS, STEP, _hot_at, _tri_band
    from garnet.tri import TriGrid
    mm, h = _tri_band()
    at = _hot_at(mm)

    def step():
        return TransientSNSolver(
            TriGrid(mm.shape, h, 1.0), lambda t: (MATS, at(t)), KIN2,
            engine_cls=TriSNTransportSolver, bc="vacuum", device="cpu", scheme="scb",
            n_polar=2, n_azi=8).solve(**dict(STEP, t_end=STEP["dt"]))
    good = step()
    monkeypatch.delattr(TriSNTransportSolver, "t_corner_source")      # the cell source
    cells = step()
    assert good.step_iterations[0] <= 30 and cells.step_iterations[0] >= 40
    assert good.power[-1] == pytest.approx(cells.power[-1], rel=1e-8)


def test_the_fused_sweep_takes_the_same_steps():
    """The time source reaches the fused sweep per direction and corner. On NumPy
    its Python form runs, slowly: one step."""
    a, b = (_run(_core(DELAYED, "sn"), engine="levels", steps=1,
                 solver_kwargs=dict(sweep=sweep)) for sweep in ("levels", "fused"))
    assert a[-1] > 1.01
    np.testing.assert_allclose(b, a, rtol=1e-11)
