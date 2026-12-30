"""The diffusion step's within-step fixed point on the transport steppers'
driver (garnet._step_kernel.FixedPointDriver, step_driver="shared", the
default) against the loop in TransientSolver ("own", the former default).

* with anderson_depth >= 2 the two are the same iteration: bit for bit, every
  time scheme, across an event, the FTM family against the frozen loop, and
  moving fuel;
* with anderson_depth=1 (Picard, rebalanced) the driver also has the 2-cycle
  switch and the rebalance relaxation. On a small leaky core they act: the own
  loop stalls at 400 sweeps, the driver takes 11-16, and lands on the
  monolithic step's solution;
* checkpoints are interchangeable; what has no fixed-point step is refused.

Measured 2026-12-29 (CPU). Deliberate breaks are recorded in each test.
"""

import numpy as np
import pytest

import test_precursor_drift as D
import test_spn_rollback as R
from garnet import Grid, Kinetics, Material, TransientSolver
from garnet._step_kernel import FixedPointDriver
from garnet.backend import asnumpy
from garnet.capabilities import Unsupported
from garnet.diffusion_stepper import DiffusionTransientStepper
from garnet.reference.diffusion_loop import TransientSolver as FrozenSolver
from garnet.transient import StepNotConverged

SCHEMES = {
    "be": dict(),
    "bdf2": dict(time_scheme="bdf2"),
    "bdf3-graded": dict(time_scheme="bdf3", bdf_startup="graded"),
    "cn": dict(time_scheme="crank-nicolson"),
    "theta07": dict(time_weight=0.7),
    "ftm": dict(time_scheme="ftm"),
    "ftm2": dict(time_scheme="ftm2"),
    "ftm-bdf2": dict(time_scheme="ftm-bdf2"),
    "ftm2-fixed-frequency": dict(time_scheme="ftm2", ftm_kwargs={"frequency": 0.4}),
}


@pytest.fixture
def driver_steps(monkeypatch):
    """The steps FixedPointDriver.solve took: that "shared" runs on it at all
    is invisible in results that agree bit for bit."""
    calls = []
    original = FixedPointDriver.solve

    def record(self, t, *args, **kwargs):
        calls.append(t)
        return original(self, t, *args, **kwargs)

    monkeypatch.setattr(FixedPointDriver, "solve", record)
    return calls


def _solve(driver, **options):
    grid, mmap = R._grid("cartesian")
    solver = TransientSolver(grid, lambda t: R._step_problem(t, {}, mmap), R.KIN, bc=R.BC,
                             device="cpu")
    return solver.solve(t_end=8 * R.DT, dt=R.DT, tol_step=1e-9, step_driver=driver,
                        steady_kwargs=R.STEADY, **dict(dict(bdf_restart_times=[4 * R.DT]), **options))


def _assert_same(a, b):
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.power, b.power)
    np.testing.assert_array_equal(asnumpy(a.flux), asnumpy(b.flux))
    np.testing.assert_array_equal(asnumpy(a.precursors), asnumpy(b.precursors))
    assert a.step_iterations == b.step_iterations
    assert a.total_inner_iterations == b.total_inner_iterations


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_shared_driver_is_the_own_loop_bit_for_bit(scheme, driver_steps):
    """Upscattering two-group core, two delayed families, an absorption step
    at t = 0 and a restart event in the middle (not for FTM2: refused there on
    the own loop, test_the_own_loop_refuses_ftm2_across_an_event). Broken (the switch ignored,
    the driver's source dropped, its amplitude tolerance x100): all fail; FTM
    left on the frozen loop: the four FTM cases."""
    options = dict(SCHEMES[scheme], **({"bdf_restart_times": []} if "ftm2" in scheme else {}))
    own = _solve("own", **options)
    assert driver_steps == []
    shared = _solve("shared", **options)
    assert driver_steps == list(shared.times[1:])
    _assert_same(own, shared)
    assert abs(own.power[-1] - 1.0) > 0.05       # the transient moved
    assert own.step_frequencies == shared.step_frequencies
    assert own.ftm_fallback_reasons == shared.ftm_fallback_reasons
    # (the frozen loop has no such field: it is not on this driver)
    assert not getattr(own, "step_driver_counts", {})
    assert set(shared.step_driver_counts) == {"cycle_switches", "rebalance_relaxations",
                                              "rebalance_fallbacks", "anderson_restarts"}


def test_the_own_loop_refuses_ftm2_across_an_event():
    """The frozen loop seeds FTM2 from before the event (first order after a
    jump); the live loop does not (test_spn_ftm.py)."""
    with pytest.raises(Unsupported, match="first order after a jump"):
        _solve("own", time_scheme="ftm2")
    assert _solve("shared", time_scheme="ftm2").times[-1] > 0


@pytest.mark.parametrize("scheme", ["backward-euler", "bdf2", "crank-nicolson", "ftm-bdf2"])
def test_rebalanced_steps_are_the_frozen_loops_bit_for_bit(scheme):
    """Both drivers sweep through the same DiffusionStepAdapter, so comparing
    them with each other cannot show a fault in it: the frozen loop, with its
    own sweep and rescaling, can. Broken (the adapter's rescale without
    effect): the flux differs from the frozen loop's (1.2e-9 of it), all four schemes."""
    grid, mmap = R._grid("cartesian")
    frozen = FrozenSolver(grid, lambda t: R._step_problem(t, {}, mmap), R.KIN, bc=R.BC,
                          device="cpu").solve(t_end=8 * R.DT, dt=R.DT, tol_step=1e-9,
                                              steady_kwargs=R.STEADY, rebalance=True,
                                              bdf_restart_times=[4 * R.DT], time_scheme=scheme)
    for driver in ("own", "shared"):
        _assert_same(frozen, _solve(driver, rebalance=True, time_scheme=scheme))


@pytest.mark.parametrize("rebalance", [None, False])
def test_moving_fuel_refreshes_the_delayed_source_every_sweep(rebalance, driver_steps):
    """Precursor drift: the delayed source follows the iterate. By default
    these steps are rebalanced, with rebalance=False they are not. The
    monolithic step eliminates the same precursors into its operator: the
    reference outside the sweep. Broken (the source of the first sweep kept
    for the step): 4.8e-3 off it."""
    results = []
    for driver in ("own", "shared"):
        solver = TransientSolver(D.GRID, D._step_problem, D.KIN2, bc=D.BC_REFLECTIVE,
                                 device="cpu", precursor_flow=D._flow())
        results.append(solver.solve(t_end=1.0, dt=0.25, tol_step=1e-9, time_scheme="bdf2",
                                    step_driver=driver, rebalance=rebalance))
    assert len(driver_steps) == 4
    _assert_same(*results)
    solver = TransientSolver(D.GRID, D._step_problem, D.KIN2, bc=D.BC_REFLECTIVE,
                             device="cpu", precursor_flow=D._flow())
    reference = solver.solve(t_end=1.0, dt=0.25, time_scheme="bdf2", step_solver="monolithic",
                             multigroup_kwargs={"rtol": 1e-12})
    assert np.abs(results[1].power / reference.power - 1.0).max() < 1e-7
    assert results[0].precursor_outlet[-1] == pytest.approx(results[1].precursor_outlet[-1],
                                                            rel=0, abs=0)


# ---- anderson_depth=1: what the driver adds ----------------------------------------
_KW = dict(diffusion=[1.4, 0.4], nu_sigma_f=[0.007, 0.135],
           sigma_s=[[0.0, 0.018], [0.0, 0.0]], chi=[1.0, 0.0])
BASE = [Material(name="fuel", sigma_a=[0.010, 0.08], **_KW)]
LESS = [Material(name="fuel", sigma_a=[0.010, 0.0792], **_KW)]
LEAKY_KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08])


def _leaky(size, h, **options):
    grid = Grid(shape=(6, 6, 6), size=(size,) * 3)
    mmap = np.zeros(grid.shape, dtype=int)
    solver = TransientSolver(grid, lambda t: (BASE if t <= 0 else LESS, mmap), LEAKY_KIN,
                             bc="vacuum", device="cpu")
    return solver.solve(t_end=8 * h, dt=h, steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10),
                        **options)


PICARD = dict(anderson_depth=1, rebalance=True, max_sweeps=400)


@pytest.mark.parametrize("size, h, acts", [(20.0, 1.25e-3, "cycle_switches"),
                                           (40.0, 1e-2, "rebalance_relaxations")])
def test_picard_safeguards_reach_diffusion(size, h, acts):
    """A leaky bare cube under rebalanced Picard. 20 cm: the rebalance
    overshoots into a 2-cycle, the own loop raises StepNotConverged on the
    first step (400 sweeps, amplitude error 0.54), the driver switches each
    step to Anderson over two pairs. 40 cm: the overshoot converges in up to
    139 sweeps a step on the own loop, relaxed in at most 20. The powers are
    the monolithic step's within the amplitude tolerance's reach. Broken
    (CYCLE_SWEEPS 1e9: both cases; REFLECT_RATIO -inf: the 40 cm one)."""
    shared = _leaky(size, h, step_driver="shared", **PICARD)
    assert shared.step_driver_counts[acts] >= 7
    assert max(shared.step_iterations) <= 25
    reference = _leaky(size, h, step_solver="monolithic", multigroup_kwargs={"rtol": 1e-11})
    np.testing.assert_allclose(shared.power, reference.power, rtol=2e-5)
    if size == 20.0:
        with pytest.raises(StepNotConverged):
            _leaky(size, h, step_driver="own", **PICARD)
    else:
        own = _leaky(size, h, step_driver="own", **PICARD)
        assert max(own.step_iterations) > 100
        np.testing.assert_allclose(shared.power, own.power, rtol=2e-6)


# ---- rebalance fallback ------------------------------------------------------------
def test_the_rebalance_is_given_up_where_it_does_not_apply():
    """Rebalance with Anderson on a prompt-supercritical step (+2.55 $, the
    core of test_review_diffusion_nonpositive_step.py, BE 5 ms): the rebalance
    factor has no meaning there, the own loop stalls on it, the driver gives
    it up for the rest of the step and counts it. Reference: the monolithic
    step. Broken (rebalance_fallback never passed): StepNotConverged."""
    import test_review_diffusion_nonpositive_step as P
    options = dict(rebalance=True, max_sweeps=400)
    with pytest.raises(StepNotConverged):
        P._strong_march(0.005, step_driver="own", **options)
    shared = P._strong_march(0.005, step_driver="shared", **options)
    reference = P._strong_march(0.005, step_solver="monolithic",
                                multigroup_kwargs={"rtol": 1e-11})
    assert shared.step_driver_counts["rebalance_fallbacks"] >= 1
    assert max(shared.step_iterations) <= 40
    np.testing.assert_allclose(shared.power, reference.power, rtol=1e-4)


# ---- FTM frequency refinement ------------------------------------------------------
@pytest.mark.parametrize("scheme", ["ftm", "ftm2", "ftm-bdf2"])
def test_frequency_refinement_is_the_monolithic_steps(scheme, driver_steps):
    """The endpoint is solved again under the refitted frequency until the
    fit holds: the same frequencies, refit counts and powers as the frozen
    loop's monolithic step at the same tol_step. Broken (no second solve; the
    operators or the delayed sources not rebuilt): all three schemes fail; the
    carried flux kept: ftm2 and ftm-bdf2."""
    options = dict(time_scheme=scheme,
                   ftm_kwargs={"frequency_iterations": 4, "frequency_tolerance": 1e-5})
    if scheme == "ftm2":                         # refused across an event on the own loop
        options["bdf_restart_times"] = []
    reference = _solve("own", step_solver="monolithic", **options)
    assert driver_steps == []
    shared = _solve("shared", **options)
    assert shared.step_frequency_refinements == reference.step_frequency_refinements
    assert sum(shared.step_frequency_refinements) >= 4
    assert len(driver_steps) == 8 + sum(shared.step_frequency_refinements)
    np.testing.assert_allclose(shared.step_frequencies, reference.step_frequencies,
                               rtol=0, atol=1e-5)
    np.testing.assert_allclose(shared.power, reference.power, rtol=1e-7)
    del options["ftm_kwargs"]
    plain = _solve("shared", **options)
    assert np.abs(plain.power / reference.power - 1.0).max() > 100 * 1e-7


# ---- checkpoints and refusals ------------------------------------------------------
def _stepper(driver, scheme):
    grid, mmap = R._grid("cartesian")
    stepper = DiffusionTransientStepper(
        TransientSolver(grid, None, R.KIN, bc=R.BC, device="cpu"), tol_step=1e-10,
        steady_kwargs=R.STEADY, step_driver=driver, time_scheme=scheme)
    stepper.set_problem(lambda t, inputs: R._step_problem(t, inputs, mmap), with_inputs=True)
    return stepper


@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson", "ftm2"])
def test_rollback_and_a_checkpoint_from_the_own_loop(scheme, driver_steps):
    """Rollback over a discarded branch on the shared driver, and an own
    loop's serialized checkpoint continued on it: the uninterrupted own march."""
    plain = R._march(_stepper("own", scheme), 4)
    assert driver_steps == []
    rolled = R._march_with_rollback(_stepper("shared", scheme))
    assert len(driver_steps) == 6
    assert R._distance(rolled, plain) == 0.0
    data = R._march(_stepper("own", scheme), 2).state_to_bytes()
    resumed = _stepper("shared", scheme)
    resumed.initialize(R.DT)
    resumed.restore_state(resumed.state_from_bytes(data))
    for _ in range(2):
        resumed.advance(R.DT)
    assert R._distance(resumed, plain) == 0.0


@pytest.mark.parametrize("options", [
    dict(step_solver="monolithic"),
    dict(time_scheme="bdf2", adaptive_bdf={"rtol": 1e-3}),
    dict(time_scheme="bdf2", step_solver="monolithic", adaptive_bdf={"rtol": 1e-3}),
    dict(time_scheme="ftm2", adaptive_ftm={"rtol": 1e-3}),
])
def test_what_has_no_fixed_point_step_is_refused(options):
    with pytest.raises(Unsupported, match="step_driver='shared'"):
        _solve("shared", **options)
    grid, _ = R._grid("cartesian")
    solver = TransientSolver(grid, None, R.KIN, bc=R.BC, device="cpu")
    with pytest.raises(Unsupported, match="step_driver='shared'"):
        solver._loop_solve(R.DT, R.DT, step_driver="shared", _march_only=True, **options)


def test_the_shared_driver_is_the_default(driver_steps):
    """Fixed-point steps run on it unasked, FTM included; monolithic steps
    (nothing to iterate) are accepted unasked and do not."""
    for scheme in ("bdf2", "ftm2"):
        driver_steps.clear()
        fixed = _solve(None, time_scheme=scheme, step_solver="fixed-point")
        assert len(driver_steps) == 8
        _assert_same(fixed, _solve("shared", time_scheme=scheme, step_solver="fixed-point"))
        driver_steps.clear()
        assert not _solve(None, time_scheme=scheme).step_driver_counts    # monolithic
        assert driver_steps == []


def test_an_unknown_driver_is_refused():
    with pytest.raises(ValueError, match="step_driver"):
        _solve("kernel")


def test_a_step_with_no_positive_solution_is_refused():
    """The driver refuses a converged non-positive source, as the own loop
    does (test_review_diffusion_nonpositive_step.py's core and step)."""
    import test_review_diffusion_nonpositive_step as P
    with pytest.raises(StepNotConverged, match="non-physical"):
        P._strong_march(0.01, step_driver="shared")
