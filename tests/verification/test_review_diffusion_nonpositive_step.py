"""rb-2 (2026-12-26): the diffusion transient refuses a step whose
end-of-step fission source is not positive, as the transport steppers do
since rb-0 (garnet._step_kernel.FixedPointDriver.solve; the rb-0 test is
test_a_step_with_no_positive_solution_is_refused in
test_review_stage2_kernel.py).

The core and step are rb-0's: the 8x8 2-group Cartesian core, +2 % thermal
nu-Sigma_f after t = 5 ms (+2.55 $, prompt-supercritical). Backward Euler
amplifies a step by 1 / (1 - alpha dt), negative once alpha dt > 1; at
dt 10 ms TransientSolver's loop returned P = -2.714, 1.93, -3.84, 3.33
with the fixed point (default rebalance) and the same to 1e-6 with the
monolithic solve, so the negative power is the linear BE system's own
solution, not an accepted iterate. Diagnostics:
results/code-review-2026-12-15/rb-2/.

The deliberate break is recorded in the test (CPU, 2026-12-26).
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from garnet import AdaptiveBDF, Kinetics, Material, Model, TimeControl
from garnet.transient import StepNotConverged

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
STRONG = FUEL.replace(nu_sigma_f=[0.006, 0.1326])    # +2 % thermal production
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
T_EVENT = 0.005


@functools.lru_cache(maxsize=None)
def _box_core():
    return (Model(size=(60.0, 60.0), cells=(8, 8)).fill(REFL)
            .add_box(FUEL, x=(0, 45), y=(0, 45)).set_boundary("vacuum")).set_kinetics(KIN)


def _strong_march(dt, steps=4, window=None, **kwargs):
    """``steps`` advances of ``window`` (default ``dt``) on the strong step;
    the stepper's result."""
    window = dt if window is None else window
    stepper = _box_core().stepper(steps * window, dt, device="cpu", method="diffusion",
                                  materials_at=lambda t: {"fuel": STRONG} if t > T_EVENT else {},
                                  **kwargs)
    for _ in range(steps):
        stepper.advance(window)
    return stepper.result()


def test_a_diffusion_step_with_no_positive_solution_is_refused():
    """At BE 10 ms the first step's equations have the solution P = -2.714:
    refused with StepNotConverged by the fixed point and by the monolithic
    step solver alike. At 5 ms every step is positive (16.4, 174, 1793).
    Under adaptive BDF with the error control opened wide (rtol = atol =
    1e6), only the refusal rejects: the 10 ms trial is refused (error inf at
    t = 0.01), retried at 5 ms, and the march stays positive. Broken
    (garnet.transient._non_physical_step returning None, CPU, 2026-12-26):
    the fixed-point march at 10 ms returned P = -2.714 and the first
    pytest.raises failed (DID NOT RAISE); with only the monolithic check
    broken, the second pytest.raises failed."""
    for kwargs in ({}, {"step_solver": "monolithic"}):
        with pytest.raises(StepNotConverged, match="non-physical fission source"):
            _strong_march(0.01, **kwargs)
    result = _strong_march(0.005)
    assert np.all(np.asarray(result.power) > 0.0)
    assert result.power[-1] > 1000.0                 # 1793: the excursion is marched

    result = _strong_march(0.01, steps=2, time=TimeControl(
        adaptive=AdaptiveBDF(rtol=1e6, atol=1e6, max_dt=0.01)))
    assert result.rejected_errors[:1] == [np.inf]
    assert result.rejected_times[0] == pytest.approx(0.01)
    assert result.times[1] == pytest.approx(0.005)  # the retry, half as wide
    assert result.times[-1] == pytest.approx(0.02)
    assert np.all(np.asarray(result.power) > 0.0)


def test_a_monolithic_step_out_of_iterations_is_refused_the_same_way():
    """FGMRES held to 7 iterations cannot solve a 4 ms step after the event
    (11 needed) but a 0.1 ms one: a fixed march stops with StepNotConverged,
    an adaptive one retries narrower. Until 2026-12-29 the diffusion step let
    FGMRES's own RuntimeError through, which the adaptive march does not catch
    (SP_N/SDP_N converted it): on that code both halves of this test fail."""
    short = dict(step_solver="monolithic", multigroup_kwargs=dict(maxiter=7))
    with pytest.raises(StepNotConverged, match="FGMRES failed to converge") as failure:
        _strong_march(0.004, steps=2, **short)
    assert failure.value.t == pytest.approx(0.008) and failure.value.sweeps == 7
    result = _strong_march(0.008, steps=1, time=TimeControl(
        adaptive=AdaptiveBDF(rtol=1e6, atol=1e6, max_dt=0.004)), **short)
    assert np.inf in result.rejected_errors
    assert result.times[-1] == pytest.approx(0.008)
