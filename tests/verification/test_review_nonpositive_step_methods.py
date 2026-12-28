"""rb-4 (2026-12-27): the non-positive step refusal on every transport
method and time scheme.

rb-0 put the refusal at the end of the shared within-step fixed point
(garnet._step_kernel.FixedPointDriver.solve), after convergence and
independent of the time scheme. Every SP_N/SDP_N, S_N (Cartesian, tri
with the "lu" and "levels" engines, prisms) and 2D/1D transient step goes
through it: TransientSDPNSolver / TransientSNSolver / TransientSN2D1DSolver
.solve march SDPNTransientStepper / SNTransientStepper /
SN2D1DTransientStepper (a subclass, no _step of its own), whose _step calls
the driver, under any scheme and under the adaptive march. The IQS
shapes run the same steppers. The diffusion transient has its own loop,
refused since rb-2 (test_review_diffusion_nonpositive_step.py). These
tests pin that coverage beyond rb-0's BE SP3/SDP3 test
(test_a_step_with_no_positive_solution_is_refused in
test_review_stage2_kernel.py).

The step is rb-0's: +2 % thermal nu-Sigma_f (+2.55 $ on the 8x8 core,
prompt supercritical). Measured with the guard (results/code-review-
2026-12-15/rb-4/probe_*.log): SP3 BDF2 after a BE step of the same
width gives -8.74 at 10 ms, -2.70 at 15 ms and -1.82 at 20 ms; CN at
20 ms gives -2.70; Cartesian S_N at BE 10 ms -2.82; on the 7-hex disk,
tri S_N gives -1.97 at 10 ms with either engine and -11.2 at 5 ms; prism
S_N (n_polar 1) gives -1.68 and 2D/1D (Anderson depth 5) -1.87 at
10 ms. Under its own default (plain Picard, rebalance on) 2D/1D does not
converge at all there (amplitude error inf after 200 or 600 sweeps) and
is refused by the sweep limit instead.

The deliberate break is recorded in each test (CPU, 2026-12-27): the
non-positive check in FixedPointDriver.solve disabled in-process
(results/code-review-2026-12-15/rb-4/break_test.py).
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from garnet import (SN, SN2D1D, AdaptiveBDF, HexLattice, Kinetics, Material, Model,
                    TimeControl)
from garnet.transient import StepNotConverged

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
STRONG = FUEL.replace(nu_sigma_f=[0.006, 0.1326])    # +2 % thermal production
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
MESSAGE = "non-physical fission source"


@functools.lru_cache(maxsize=None)
def _core(kind):
    if kind == "box":
        return (Model(size=(60.0, 60.0), cells=(8, 8)).fill(REFL)
                .add_box(FUEL, x=(0, 45), y=(0, 45)).set_boundary("vacuum")).set_kinetics(KIN)
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    if kind == "prism":
        lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN)
    return lattice.build()


def _stepper(kind, method, dt, t_event, horizon, **kwargs):
    return _core(kind).stepper(horizon, dt, device="cpu", method=method,
                               materials_at=lambda t: {"fuel": STRONG} if t > t_event else {},
                               **kwargs)


def test_sp3_bdf2_and_crank_nicolson_refuse_a_step_with_no_positive_solution():
    """SP3 under BDF2: a BE step of the unperturbed core, then the strong
    step as a true second-order step (the history not restarted), 10 ms:
    its equations give P = -8.74, refused; the first step stands (P = 1).
    Crank-Nicolson's amplification (1 + x/2) / (1 - x/2) turns negative
    past x = 2: at 20 ms (-2.70), refused. Broken: the BDF2 advance did
    not raise, and the first pytest.raises failed (DID NOT RAISE)."""
    stepper = _stepper("box", "sp3", 0.01, 0.015, 0.02, time=TimeControl(scheme="bdf2"))
    stepper.advance(0.01)
    assert stepper.power == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(StepNotConverged, match=MESSAGE):
        stepper.advance(0.01)
    stepper = _stepper("box", "sp3", 0.02, 0.005, 0.02,
                       time=TimeControl(scheme="crank-nicolson"))
    with pytest.raises(StepNotConverged, match=MESSAGE):
        stepper.advance(0.02)


@pytest.mark.parametrize("kind, method, kwargs", [
    ("box", "sn", {"transport": SN(n_polar=1, n_azi=4)}),
    ("hex", "sn", {"transport": SN(n_polar=1, n_azi=4), "solver_kwargs": {"engine": "lu"}}),
    ("hex", "sn", {"transport": SN(n_polar=1, n_azi=4),
                   "solver_kwargs": {"engine": "levels"}}),
    ("prism", "sn", {"transport": SN(n_polar=1, n_azi=4)}),
    ("prism", "sn-2d1d", {"transport": SN2D1D(n_polar=1, n_azi=4), "anderson_depth": 5,
                          "rebalance": False}),
], ids=["cartesian-sn", "tri-sn-lu", "tri-sn-levels", "prism-sn", "2d1d"])
def test_transport_refuses_a_step_with_no_positive_solution(kind, method, kwargs):
    """BE 10 ms on the strong step: Cartesian S_N -2.82, tri S_N -1.97
    (both engines), prism S_N -1.68, 2D/1D (Anderson depth 5) -1.87, each
    refused at the end of the shared fixed point. Broken: all five cases
    failed (DID NOT RAISE)."""
    stepper = _stepper(kind, method, 0.01, 0.005, 0.01, **kwargs)
    with pytest.raises(StepNotConverged, match=MESSAGE):
        stepper.advance(0.01)


def test_the_adaptive_march_retries_a_refused_step_narrower():
    """SP3 under adaptive BDF with the error control opened wide (rtol =
    atol = 1e6), so that only the refusal rejects: the 10 ms trial across
    the event is refused (error inf at t = 0.01), retried at 5 ms, and
    the march reaches 20 ms with every power positive (16.8 at 10 ms).
    Broken: the 10 ms trial was accepted (no rejection: rejected_errors
    empty) and the first assertion failed."""
    stepper = _stepper("box", "sp3", 0.01, 0.005, 0.02,
                       time=TimeControl(adaptive=AdaptiveBDF(rtol=1e6, atol=1e6, max_dt=0.01)))
    for _ in range(2):
        stepper.advance(0.01)
    result = stepper.result()
    assert result.rejected_errors[:1] == [np.inf]
    assert result.rejected_times[0] == pytest.approx(0.01)
    assert result.times[1] == pytest.approx(0.005)
    assert result.times[-1] == pytest.approx(0.02)
    assert np.all(np.asarray(result.power) > 0.0)
