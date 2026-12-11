"""Checkpoint / rollback of the diffusion transient (DiffusionTransientStepper
over TransientSolver's march closures), every time scheme and both step
solvers, on the tiny two-group fuel / reflector core of test_spn_rollback
(two delayed families, per-family delayed spectra; Cartesian).

* the stepper IS solve: a constant-width march through the stepper equals
  TransientSolver.solve bit for bit (times, power, flux, precursors, step
  iterations, orders);
* rollback: 2 steps, checkpoint, 2 steps with DIFFERENT materials, restore,
  2 steps == 4 uninterrupted steps, bit for bit -- the BDF / theta / FTM
  histories, precursor histories and the in-place flux (aliased by the batch
  stack and Krylov workspaces) all come back;
* implicit coupling in every step (Picard on a lumped fuel temperature, every
  iteration restored to the step's checkpoint) == a plain march fed the
  accepted inputs, bit for bit;
* serialized checkpoints restart a fresh stepper bit for bit;
* BDF2 on variable widths (a host's windows) converges at second order.

Measured 2026-12-03 (CPU; results/diffusion-refactor/diffusion_rollback_margins.py):
all identities exactly 0 for every scheme. Broken, not restored: the
time-scheme history 3.8 (BDF2) / 2.8 (theta 0.7) / 2.7 (FTM2); the
precursors 4.5e-3; the flux alone only 1.2e-13 (it is the warm start -- the
scheme history carries the march). Coupled steps with the first iteration's
inputs instead: 0.46-0.58. Variable-width BDF2: error ratio 4.14 on halving;
coefficients frozen at the first width 1.24.
"""

import numpy as np
import pytest

import test_spn_rollback as R
from garnet.backend import asnumpy
from garnet.diffusion_stepper import DiffusionTransientStepper
from garnet.transient import TransientSolver

SCHEMES = {
    "be": dict(),
    "bdf2": dict(time_scheme="bdf2"),
    "bdf3": dict(time_scheme="bdf3"),
    "cn": dict(time_scheme="crank-nicolson"),
    "theta07": dict(time_weight=0.7),
    "ftm2": dict(time_scheme="ftm2"),
    "mono-bdf2": dict(time_scheme="bdf2", step_solver="monolithic"),
    "rebalance": dict(rebalance=True, anderson_depth=1),
}
OPTS = dict(tol_step=1e-10, steady_kwargs=R.STEADY)
DT = R.DT


def _solver(problem=None):
    grid, mmap = R._grid("cartesian")
    s = TransientSolver(grid, None, R.KIN, bc=R.BC, device="cpu")
    return s, mmap


def _stepper(scheme, problem=R._step_problem):
    s, mmap = _solver()
    st = DiffusionTransientStepper(s, **OPTS, **SCHEMES[scheme])
    st.set_problem(lambda t, inputs: problem(t, inputs, mmap), with_inputs=True)
    return st


def _distance(a, b):
    ra, rb = a.result(), b.result()
    if len(ra.power) != len(rb.power):
        return np.inf
    return max(float(np.max(np.abs(ra.times - rb.times))),
               float(np.max(np.abs(ra.power - rb.power))),
               float(np.max(np.abs(asnumpy(ra.flux) - asnumpy(rb.flux)))),
               float(np.max(np.abs(asnumpy(ra.precursors) - asnumpy(rb.precursors)))))


def _march(st, n, dt=DT):
    st.initialize(dt)
    for _ in range(n):
        st.advance(dt)
    return st


def _march_with_rollback(st, restore=None):
    st.initialize(DT)
    for _ in range(2):
        st.advance(DT)
    snap = st.save_state()
    st.set_input("wrong", [1.0])
    for _ in range(2):
        st.advance(DT)
    (restore or (lambda s, x: s.restore_state(x)))(st, snap)
    for _ in range(2):
        st.advance(DT)
    return st


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_the_stepper_is_solve(scheme):
    st = _march(_stepper(scheme), 5)
    s, mmap = _solver()
    s.problem_at = lambda t: R._step_problem(t, {}, mmap)
    ref = s.solve(t_end=5 * DT, dt=DT, **OPTS, **SCHEMES[scheme])
    got = st.result()
    assert np.array_equal(got.times, ref.times)
    assert np.array_equal(got.power, ref.power)
    assert np.array_equal(asnumpy(got.flux), asnumpy(ref.flux))
    assert np.array_equal(asnumpy(got.precursors), asnumpy(ref.precursors))
    assert got.step_iterations == ref.step_iterations
    assert got.time_orders == ref.time_orders


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_rollback_reproduces_the_uninterrupted_march(scheme):
    rolled = _march_with_rollback(_stepper(scheme))
    plain = _march(_stepper(scheme), 4)
    assert rolled.time == plain.time == pytest.approx(4 * DT)
    assert _distance(rolled, plain) == 0.0


def _restore_without_scheme(st, snap):
    """Broken: the time-scheme history is not rolled back."""
    held = st._march.scheme()
    st.restore_state(snap)
    st._march.restore(dict(snap["march"], scheme=held))


@pytest.mark.parametrize("scheme", ["bdf2", "theta07", "ftm2"])
def test_broken_restore_without_the_scheme_history_misses(scheme):
    rolled = _march_with_rollback(_stepper(scheme), restore=_restore_without_scheme)
    plain = _march(_stepper(scheme), 4)
    assert _distance(rolled, plain) > 1e-6


def test_broken_restore_without_the_precursors_misses():
    def restore(st, snap):
        march = dict(snap["march"])
        march["precursors"] = st._march.capture()["precursors"]
        march["precursor_history"] = [march["precursors"]] + march["precursor_history"][1:]
        st.restore_state(dict(snap, march=march))
    rolled = _march_with_rollback(_stepper("bdf2"), restore=restore)
    plain = _march(_stepper("bdf2"), 4)
    assert _distance(rolled, plain) > 1e-6


# ---- implicit coupling in every step ------------------------------------------------
def _coupled(scheme, its=4, n_steps=4):
    st = _stepper(scheme, R._feedback_problem)
    st.initialize(DT)
    tf, accepted = np.array([R.T_FUEL0]), []
    for _ in range(n_steps):
        snap = st.save_state()
        x = tf
        for k in range(its):
            if k:
                st.restore_state(snap)
            used = x
            st.set_input("tf", x)
            st.advance(DT)
            x = R._lumped(st, tf, DT)
        accepted.append(used)
        tf = x
    return st, accepted


def _plain_with(scheme, inputs):
    st = _stepper(scheme, R._feedback_problem)
    st.initialize(DT)
    for x in inputs:
        st.set_input("tf", x)
        st.advance(DT)
    return st


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_implicit_coupling_in_every_step_equals_a_plain_march(scheme):
    coupled, accepted = _coupled(scheme)
    assert _distance(coupled, _plain_with(scheme, accepted)) == 0.0
    first, _ = _coupled(scheme, its=1)
    assert _distance(first, _plain_with(scheme, accepted)) > 1e-6


@pytest.mark.parametrize("scheme", ["be", "bdf2", "ftm2", "mono-bdf2"])
def test_serialized_checkpoint_restarts_a_fresh_stepper(scheme):
    first = _march(_stepper(scheme), 2)
    data = first.state_to_bytes()
    first.advance(DT)
    fresh = _stepper(scheme)
    fresh.initialize(DT)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(DT)
    assert _distance(fresh, first) == 0.0


# ---- variable widths -------------------------------------------------------------------
PATTERN = np.array([1.0, 1.6, 0.7, 1.3])


def _final_power(widths, scheme="bdf2"):
    st = _stepper(scheme)
    st.initialize(widths[0])
    for w in widths:
        st.advance(float(w))
    return st.power, st.time


def _bdf2_error_ratio():
    """Error at mean width h and h/2 (the pattern tiled 3 and 6 times, to
    t = 12 h) against a uniform march at h/16."""
    h = 0.004
    ref, t_ref = _final_power([h / 16] * 192)
    errs = []
    for k in (1, 2):
        p, t = _final_power(np.tile(PATTERN * h / k / PATTERN.mean(), 3 * k))
        assert t == pytest.approx(t_ref)
        errs.append(abs(p - ref))
    return errs[0] / errs[1]


def test_variable_width_bdf2_converges_at_second_order():
    assert 3.3 < _bdf2_error_ratio() < 4.8


def test_broken_fixed_coefficients_on_variable_widths_lose_an_order(monkeypatch):
    """BDF2 coefficients frozen at the first width: ratio 1.24 instead of
    4.14 -- the widths the host imposes must reach the coefficients."""
    from garnet.timescheme import BDF
    orig = BDF.prepare_step

    def frozen(self, step, dt):
        if not hasattr(self, "_frozen_dt"):
            self._frozen_dt = dt
        return orig(self, step, self._frozen_dt)
    monkeypatch.setattr(BDF, "prepare_step", frozen)
    assert _bdf2_error_ratio() < 2.5


def test_theta_refuses_a_width_change():
    st = _stepper("theta07")
    st.initialize(DT)
    st.advance(DT)
    with pytest.raises(ValueError, match="theta"):
        st.advance(DT / 2)


def test_schedule_driving_options_are_refused():
    s, _ = _solver()
    for kw in (dict(bdf_restart_times=[0.01]), dict(step_alignment_times=[0.01]),
               dict(bdf_startup="graded")):
        with pytest.raises(NotImplementedError):
            DiffusionTransientStepper(s, **kw)
    with pytest.raises(ValueError, match="t_end"):          # adaptive: needs the horizon
        DiffusionTransientStepper(s, adaptive_bdf={})


@pytest.mark.parametrize("scheme", ["bdf2", "bdf3"])
def test_restart_marks_of_a_discarded_window_do_not_survive_the_rollback(scheme):
    """Adaptive BDF restarts its history at every window start by marking the
    index of the step to come. The marks are part of the checkpoint: step
    indices repeat after a restore, and a mark left by a discarded iteration
    fired on another step of the re-march, in the middle of a window. Host
    pattern: a RollbackController sub-cycling a 20 ms coupling window in two
    10 ms windows, iterated twice with two fuel temperatures; the iterated
    march must be the one-pass march with the final temperature.

    Before (2026-12-11; restart_steps not in capture()/restore()): the stale
    mark restarted the BDF history under the controller, which had built its
    predictor from the full history, and the next step raised "insufficient
    accepted step-width history" (bdf2 and bdf3). BDF1 has no history to
    lose and was unaffected."""
    from garnet.rollback import RollbackController
    width = 0.01

    def host(temperatures):
        solver, mmap = _solver()
        stepper = DiffusionTransientStepper(
            solver, t_end=0.08, tol_step=1e-10, steady_kwargs=R.STEADY, time_scheme=scheme,
            step_solver="monolithic", adaptive_bdf=dict(rtol=1e-4, min_dt=1e-6))
        stepper.set_problem(lambda t, inputs: R._feedback_problem(t, inputs, mmap),
                            with_inputs=True)
        stepper.initialize(width)
        control = RollbackController(stepper, max_step=width)
        control.begin_window(2 * width)
        control.advance_window()
        control.accept_window()
        control.begin_window(2 * width)                 # the iterated window
        for i, temperature in enumerate(temperatures):
            if i:
                control.retry_window()
            stepper.set_input("tf", [temperature])
            control.advance_window()
        control.accept_window()
        return stepper

    once = host([R.T_FUEL0 + 60.0])
    iterated = host([R.T_FUEL0 + 5.0, R.T_FUEL0 + 60.0])
    assert iterated.step_count == once.step_count
    assert _distance(iterated, once) == 0.0
    # the two temperatures give different marches (the iteration discards one)
    assert host([R.T_FUEL0 + 5.0]).step_count != once.step_count

