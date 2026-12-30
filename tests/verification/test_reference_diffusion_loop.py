"""The frozen diffusion loop (garnet.reference.diffusion_loop, transient.py at
ddf4523) against the live TransientSolver, which since 2026-12-09 marches on
the shared driver (garnet.time_march over the loop's step body) and hands the
FTM family to this frozen loop. Bit for bit: FTM (routed), adaptive BDF with
automatic order (time_march.adaptive_march), fixed BDF2 and CN across an event
(time_march.march; restart and theta re-seed through the loop's hooks).
results/time-unify/step5_compare.py / step5_adaptive.py cover 20 fixed and 3
adaptive cases on two-group x-z and r-z cores."""

import numpy as np
import pytest

import test_kinetics_reference as R
from garnet.reference.diffusion_loop import TransientSolver as ReferenceSolver
from garnet.transient import TransientSolver

STEP = R._step_problem(R._one_group(), R._one_group(R.STEP))
CASES = {
    "ftm-bdf2": dict(dt=R.T_END / 40, time_scheme="ftm-bdf2"),
    "adaptive-ftm2": dict(dt=1e-3, time_scheme="ftm2", step_solver="monolithic",
                          multigroup_kwargs={"rtol": 1e-13},
                          adaptive_ftm={"rtol": 1e-4, "min_dt": 1e-10}),
    "adaptive-bdf3": dict(dt=1e-3, time_scheme="bdf3", step_solver="monolithic",
                          multigroup_kwargs={"rtol": 1e-13},
                          adaptive_bdf={"rtol": 1e-4, "automatic_order": True}),
    "bdf2-event": dict(dt=R.T_END / 40, time_scheme="bdf2",
                       bdf_restart_times=[R.T_END / 2]),
    "cn-event": dict(dt=R.T_END / 40, time_scheme="crank-nicolson",
                     bdf_restart_times=[R.T_END / 2]),
    # moved from the loop's own controller onto garnet.time_march (2026-12-11)
    "bdf2-aligned": dict(dt=R.T_END / 40, time_scheme="bdf2",
                         step_alignment_times=[R.T_END / 4, R.T_END / 2]),
    "adaptive-bdf2-aligned": dict(dt=1e-3, time_scheme="bdf2", step_solver="monolithic",
                                  multigroup_kwargs={"rtol": 1e-13},
                                  adaptive_bdf={"rtol": 1e-4},
                                  step_alignment_times=[R.T_END / 3, R.T_END / 2]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_reference_loop_runs_and_equals_the_live_solver(case):
    results = [cls(R.GRID, STEP, R.KIN, bc="reflective", device="cpu").solve(
        t_end=R.T_END, tol_step=1e-12, **{"step_solver": "fixed-point", **CASES[case]}) for cls in (ReferenceSolver, TransientSolver)]
    np.testing.assert_array_equal(results[0].times, results[1].times)
    np.testing.assert_array_equal(results[0].power, results[1].power)
    reference = R._step_reference(R._one_group(), R._one_group(R.STEP), R.KIN,
                                  [R.T_END])[0]
    assert results[0].power[-1] == pytest.approx(reference, rel=5e-3)   # ftm-bdf2 at T/40: 1.0e-3


# ---- moved from the loop's own controller (2026-12-11) -----------------------------
# Adaptive BDF with per-material kinetics and with a coupled driver's hooks ran
# on the loop's controller until it was retired; on garnet.time_march they must
# take the frozen loop's steps, bit for bit.
from garnet import Kinetics  # noqa: E402

PER_MATERIAL = Kinetics(velocities=np.atleast_2d(R.KIN.velocities),
                        beta=np.atleast_2d(R.KIN.beta), decay=R.KIN.decay)
ADAPTIVE = dict(dt=1e-3, time_scheme="bdf3", step_solver="monolithic",
                multigroup_kwargs={"rtol": 1e-13},
                adaptive_bdf={"rtol": 1e-4, "automatic_order": True})


def _both(kinetics=R.KIN, **hooks):
    """The frozen loop and the live solver on the same problem and hooks."""
    out = []
    for cls in (ReferenceSolver, TransientSolver):
        solver = cls(R.GRID, STEP, kinetics, bc="reflective", device="cpu", **hooks)
        out.append(solver.solve(t_end=R.T_END, tol_step=1e-12, **ADAPTIVE))
    return out


def test_adaptive_bdf_with_per_material_kinetics_equals_the_frozen_loop():
    """Per-material tables (one row per material): the start-up prediction is
    the step body's own, which takes them."""
    frozen, live = _both(PER_MATERIAL)
    np.testing.assert_array_equal(frozen.times, live.times)
    np.testing.assert_array_equal(frozen.power, live.power)
    assert list(frozen.time_orders) == list(live.time_orders)


def test_adaptive_bdf_with_the_coupled_hooks_equals_the_frozen_loop():
    """A coupled driver's state in the error norm (adaptive_error_state), its
    candidate-order defects (adaptive_order_error_state) and the order
    callback: the same steps, orders, rejections and callbacks. The external
    state is a smooth stand-in, sin(40 t), predicted by explicit Euler (the
    order hook: a degree-limited Taylor prediction)."""
    def external(t, dt):
        return [np.array([np.sin(40 * t)])], [np.array([np.sin(40 * (t - dt))
                                                        + 40 * dt * np.cos(40 * (t - dt))])]

    def external_order(t, dt, order):
        t0 = t - dt
        terms = [np.sin(40 * t0), 40 * dt * np.cos(40 * t0),
                 -0.5 * (40 * dt) ** 2 * np.sin(40 * t0)]
        return [np.array([np.sin(40 * t)])], [np.array([sum(terms[:order + 1])])]

    calls = {}
    runs = []
    for cls in (ReferenceSolver, TransientSolver):
        orders = calls.setdefault(cls.__module__, [])
        solver = cls(R.GRID, STEP, R.KIN, bc="reflective", device="cpu",
                     adaptive_error_state=external, adaptive_order_error_state=external_order,
                     adaptive_order_callback=orders.append)
        runs.append(solver.solve(t_end=R.T_END, tol_step=1e-12, **ADAPTIVE))
    frozen, live = runs
    np.testing.assert_array_equal(frozen.times, live.times)
    np.testing.assert_array_equal(frozen.power, live.power)
    assert frozen.rejected_steps == live.rejected_steps
    first, second = calls.values()
    assert first == second and len(first) == len(live.times) - 1
    # Broken on purpose: without the external state the controller steps elsewhere.
    plain = TransientSolver(R.GRID, STEP, R.KIN, bc="reflective", device="cpu").solve(
        t_end=R.T_END, tol_step=1e-12, **ADAPTIVE)
    assert len(plain.times) != len(live.times) or not np.array_equal(plain.times, live.times)


def test_the_loop_no_longer_runs_its_own_bdf_controller_or_schedule():
    """The step body refuses what moved to garnet.time_march."""
    solver = TransientSolver(R.GRID, STEP, R.KIN, bc="reflective", device="cpu")
    with pytest.raises(ValueError, match="time_march"):
        solver._loop_solve(R.T_END, 1e-3, step_solver="monolithic", time_scheme="bdf2",
                           adaptive_bdf={"rtol": 1e-4}, _march_only=True)
    with pytest.raises(RuntimeError, match="_march_only"):
        solver._loop_solve(R.T_END, 1e-3)
