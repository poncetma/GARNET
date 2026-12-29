"""When an S_N step with the step CMFD may stop (2026-12-28).

After a coarse correction the plain sweep's change understates the error, so
the driver also waits for the correction itself to be below 5 tol_step
(``T_CMFD_CORRECTION``, garnet._step_kernel.FixedPointDriver). Largest power
error over five 1 ms steps, in units of tol_step (1e-8), against tol_step
1e-10, with the test / without it (the broken control):

    2-D triangles, step 1.9 / 4.0, SCB (cell form) 1.4 / 6.2; prisms, step 2.1 / 12.9
Corner SCB: 1.05 / 1.05.
"""

import numpy as np
import pytest

import test_sn2d1d_transient as T
from garnet import TriGrid
from garnet.transient import TransientSNSolver
from garnet.tri_sn import TriSNTransportSolver

TOL = 1e-8


def _power(prisms, scheme, tol_step, form="cell"):
    nz = (T.NZ,) if prisms else ()
    layers = T.LAYERS if prisms else T.LAYERS[..., 0]
    active = np.asarray(T.ACTIVE)
    if prisms:
        active = np.repeat(active[..., None], T.NZ, -1)
    grid = TriGrid((T.NR, T.NC, 2) + nz, 1.7, **(dict(height=6.0) if prisms else {}))
    hot = np.where(layers == 0, 2, layers)
    solver = TransientSNSolver(
        grid, lambda t: ([T.FUEL, T.ABSORBER, T.HOT], layers if t <= 0 else hot), T.KIN,
        engine_cls=TriSNTransportSolver, engine="levels", scheme=scheme, active=active,
        scb_form=form,
        n_polar=2, n_azi=8, bc="vacuum", device="cpu", step_acceleration="cmfd")
    return np.array(solver.solve(5e-3, 1e-3, tol_step=tol_step,
                                 steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11)).power)


@pytest.mark.parametrize("prisms, scheme, broken", [
    (False, "step", 3.0), (False, "scb", 4.0), (True, "step", 8.0)])
def test_a_step_waits_for_small_corrections(prisms, scheme, broken, monkeypatch):
    exact = _power(prisms, scheme, 1e-10)
    good = np.max(np.abs(_power(prisms, scheme, TOL) / exact - 1)) / TOL
    monkeypatch.setattr(TriSNTransportSolver, "T_CMFD_CORRECTION", None)
    early = np.max(np.abs(_power(prisms, scheme, TOL) / exact - 1)) / TOL
    print("errors / tol_step", good, early)
    assert good < 3.0 and early > broken


def test_the_corner_form_with_and_without_the_wait(monkeypatch):
    """Corner SCB, its corner fluxes mixed: 1.05 tol_step off either way, so
    this case says nothing about the wait there."""
    exact = _power(False, "scb", 1e-10, "corner")
    for limit in (TriSNTransportSolver.T_CMFD_CORRECTION, None):
        monkeypatch.setattr(TriSNTransportSolver, "T_CMFD_CORRECTION", limit)
        assert np.max(np.abs(_power(False, "scb", TOL, "corner") / exact - 1)) / TOL < 3.0
