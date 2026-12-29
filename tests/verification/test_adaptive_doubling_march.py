"""garnet.time_march.AdaptiveDoublingMarch: the step-doubling controller of
adaptive FTM, moved out of the diffusion loop (2026-12-29).

* diffusion takes the frozen loop's steps bit for bit: every field of the
  result (widths, rejections, errors, trials, frequencies, work counters),
  every estimator, across an event;
* it needs a stepper, not a diffusion solver: a scalar trapezoidal stepper
  against the exact exponential;
* a trial that does not converge is retried narrower;
* a rollback across a restart does not depend on what was tried in between.
"""

import copy
import dataclasses

import numpy as np
import pytest

import test_spn_rollback as R
from garnet.diffusion_stepper import DiffusionTransientStepper
from garnet.reference.diffusion_loop import TransientSolver as FrozenSolver
from garnet.time_march import adaptive_doubling_march
from garnet.transient import StepNotConverged, TransientSolver

EVENT = 0.03
NOT_COMPARED = {"solve_seconds", "steady", "step_driver_counts"}


def _assert_field(a, b, name):
    if isinstance(b, list):
        assert repr(a) == repr(b), name
    else:
        np.testing.assert_array_equal(a, b, err_msg=name)


def _after_event(t, inputs, mmap):
    return R._step_problem(1.0 if t > EVENT else 0.0, inputs, mmap)


def _solve(cls, event=EVENT, **options):
    grid, mmap = R._grid("cartesian")
    solver = cls(grid, lambda t: (_after_event(t, {}, mmap) if event else
                                R._step_problem(t, {}, mmap)), R.KIN, bc=R.BC, device="cpu")
    return solver.solve(t_end=0.06, dt=0.01, tol_step=1e-10, step_solver="monolithic",
                        steady_kwargs=R.STEADY, bdf_restart_times=[event] if event else [],
                        step_alignment_times=[0.05], **options)


@pytest.mark.parametrize("scheme, estimator, extra, ftm", [
    ("ftm2", "step-doubling", {}, None),
    ("ftm2", "history", {"output_rtol": 1e-3}, None),
    ("ftm-bdf2", "history-audit", {}, None),
    ("ftm-bdf2", "history", {}, None),
    ("ftm2", "step-doubling", {"rtol": 1e-3}, {"frequency_iterations": 2}),
])
def test_diffusion_takes_the_frozen_loops_steps(scheme, estimator, extra, ftm):
    """FTM2 without the event: the frozen loop seeds it from before the jump
    (test_spn_ftm.py has the live one's order). Broken (the two half steps
    recorded as two; the full step accepted, not the halves; the error 100
    times too small): all fail; the order taken as the
    largest of the trials': the ftm-bdf2 cases. (That of the coarse step alone
    changes nothing: it is the lowest.)"""
    options = dict(time_scheme=scheme, ftm_kwargs=ftm,
                   adaptive_ftm=dict({"rtol": 1e-4, "min_dt": 1e-10, "estimator": estimator},
                                     **extra))
    event = None if scheme == "ftm2" else EVENT
    frozen, live = _solve(FrozenSolver, event, **options), _solve(TransientSolver, event, **options)
    assert live.rejected_steps >= 3 and live.times[-1] == 0.06
    assert (event is None or event in live.times) and 0.05 in live.times
    for name in (f.name for f in dataclasses.fields(live)):
        if name not in NOT_COMPARED and hasattr(frozen, name):
            _assert_field(getattr(frozen, name), getattr(live, name), name)


def test_a_trial_with_a_non_positive_end_state_is_the_controllers_to_reject():
    """+2.55 $ from t = 0 under ftm-bdf2 (test_review_diffusion_nonpositive_
    step.py's data): the first full step, 10 ms of BDF1, has a negative power.
    It is the coarse solution of a trial like any other, whose finite error
    sets the next width, as in the frozen loop. Broken (trials refused, not
    provisional): that error is infinite."""
    import test_review_diffusion_nonpositive_step as P
    from garnet import Grid
    grid = Grid(shape=(8, 8, 1), size=(60.0, 60.0, 1.0))
    mmap = np.ones(grid.shape, dtype=int)
    mmap[:6, :6] = 0
    before, after = [P.FUEL, P.REFL], [P.STRONG, P.REFL]
    runs = [cls(grid, lambda t: (after if t > 0 else before, mmap), P.KIN,
                bc=("vacuum", "vacuum", "reflective"),
                device="cpu").solve(t_end=0.01, dt=0.01, tol_step=1e-10, time_scheme="ftm-bdf2",
                                    step_solver="monolithic", adaptive_ftm={"rtol": 1e-2})
            for cls in (FrozenSolver, TransientSolver)]
    assert runs[1].rejected_steps >= 1 and np.all(np.isfinite(runs[1].rejected_errors))
    for name in ("times", "power", "rejected_errors", "rejected_step_widths", "local_errors"):
        _assert_field(getattr(runs[0], name), getattr(runs[1], name), name)


# ---- any stepper ---------------------------------------------------------------------
class _Trapezoid:
    """u' = rate(t) u by the trapezoidal rule: the smallest stepper."""

    class scheme:
        name = "trapezoid"

    step_order = 2

    def __init__(self, rate, fail_above=np.inf):
        self.rate, self.fail_above = rate, fail_above
        self.solver = self                      # (its hooks: on_step alone)
        self.seen, self.restarts, self.failed = [], [], 0
        self.on_step = lambda t, flux, power: self.seen.append((t, power))

    def initialize(self, dt):
        self.times, self.powers, self.u, self.after = [0.0], [1.0], np.ones(1), False

    time = property(lambda self: self.times[-1])
    power = property(lambda self: self.powers[-1])
    step_count = property(lambda self: len(self.times) - 1)

    def advance(self, h, *, to=None):
        if h > self.fail_above:
            self.failed += 1
            raise StepNotConverged("too wide", t=to, sweeps=7)
        a = self.rate(self.time, right=True), self.rate(to, right=False)
        self.u = self.u * (1 + 0.5 * h * a[0]) / (1 - 0.5 * h * a[1])
        self.times.append(to)
        self.powers.append(float(self.u[0]))
        self.on_step(to, self.u, self.powers[-1])
        return dataclasses.make_dataclass("Info", ["sweeps", "feedback_iterations"])(1, None)

    def restart(self):
        self.restarts.append(self.time)

    def error_state(self):
        return [self.u]

    def save_state(self):
        return copy.deepcopy((self.times, self.powers, self.u))

    def restore_state(self, snapshot):
        self.times, self.powers, self.u = copy.deepcopy(snapshot)

    def merge_steps(self, count, width):
        del self.times[-count:-1], self.powers[-count:-1]

    def result(self):
        from garnet.transient import TransientResult
        return TransientResult(times=np.array(self.times), power=np.array(self.powers), k0=1.0,
                               steady=None, flux=self.u, precursors=None,
                               total_inner_iterations=0, solve_seconds=0.0, device="cpu")


def _rate(t, right):
    return -3.0 if t < 0.5 or (t == 0.5 and not right) else 8.0


def test_a_scalar_stepper_follows_the_exact_solution_across_an_event():
    """The error falls with rtol at the rate of a second-order step (width ~
    rtol^(1/3), global error ~ width^2: a factor 100^(2/3) = 21.5 for rtol /
    100); on_step sees the accepted ends once each. Broken (the full step
    accepted instead of the halves): the end errors are 4 times larger, over
    the absolute bound."""
    errors = {}
    for rtol in (1e-4, 1e-6):
        stepper = _Trapezoid(_rate)
        result = adaptive_doubling_march(stepper, 1.0, 0.1, {"rtol": rtol, "max_factor": 5.0},
                                         restart_times=[0.5])
        exact = np.where(result.times <= 0.5, np.exp(-3.0 * result.times),
                         np.exp(-1.5 + 8.0 * (result.times - 0.5)))
        errors[rtol] = np.abs(result.power / exact - 1.0).max()
        assert stepper.restarts == [0.5]
        assert [t for t, _ in stepper.seen] == list(result.times[1:])
        np.testing.assert_allclose(np.diff(result.times), result.step_widths, rtol=1e-12)
        assert max(result.local_errors) <= 1.0
        assert sum(result.step_iterations) == 3 * len(result.step_widths)
    assert 15.0 < errors[1e-4] / errors[1e-6] < 30.0
    assert errors[1e-6] < 4e-5                     # 2.1e-5


def test_a_trial_that_does_not_converge_is_retried_narrower():
    stepper = _Trapezoid(_rate, fail_above=0.004)
    result = adaptive_doubling_march(stepper, 0.4, 0.1, {"rtol": 1e-2})
    assert stepper.failed >= 5 and result.rejected_errors.count(np.inf) == stepper.failed
    assert max(result.step_widths) <= 0.004
    assert result.power[-1] == pytest.approx(np.exp(-1.2), rel=1e-5)
    with pytest.raises(RuntimeError, match="adaptive FTM: the step"):
        adaptive_doubling_march(_Trapezoid(_rate, fail_above=1e-9), 0.4, 0.1,
                                {"min_dt": 1e-3})


# ---- rollback across a restart -------------------------------------------------------
@pytest.mark.parametrize("scheme", ["ftm2", "ftm-bdf2", "bdf2"])
@pytest.mark.parametrize("driver", ["own", "shared"])
def test_a_restart_is_not_seeded_from_a_discarded_branch(scheme, driver):
    """restart(), checkpoint, a step with other materials and width, restore,
    the step again: the uninterrupted march. The step restarted the history a
    second time, from the discarded branch's fields and width (FTM2: its
    derivative; ftm-bdf2: the last bit of the population)."""
    def march(detour):
        grid, mmap = R._grid("cartesian")
        stepper = DiffusionTransientStepper(
            TransientSolver(grid, None, R.KIN, bc=R.BC, device="cpu"), tol_step=1e-10,
            steady_kwargs=R.STEADY, time_scheme=scheme, step_driver=driver)
        stepper.set_problem(lambda t, inputs: _after_event(t, inputs, mmap), with_inputs=True)
        stepper.initialize(0.01)
        for _ in range(3):
            stepper.advance(0.01)
        stepper.restart()
        if detour:
            snapshot = stepper.save_state()
            stepper.set_input("wrong", [1.0])
            stepper.advance(0.004)
            stepper.restore_state(snapshot)
        for _ in range(2):
            stepper.advance(0.01)
        return stepper
    assert R._distance(march(True), march(False)) == 0.0
