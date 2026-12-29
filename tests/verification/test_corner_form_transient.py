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
         tol_step=1e-9, solver_kwargs=None, device="cpu", **kw):
    fuel = max(model.materials, key=lambda m: np.max(m.nu_sigma_f))
    new = fuel.replace(nu_sigma_f=np.asarray(fuel.nu_sigma_f) * hot)
    triangular = type(model).__name__ != "MeshModel"
    transport = (SN if method == "sn" else SN2D1D)(scheme="scb", n_polar=1, n_azi=12,
                                                   engine=engine)
    return model.transient(
        steps * dt, dt, materials_at=lambda t: {fuel.name: new} if t > 0 else {}, method=method,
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
