"""Transient solver against exact references.

The cornerstone is the point-kinetics comparison: for a *uniform* reactivity
perturbation of a bare homogeneous core, the flux shape never changes, so the
space-time diffusion equations reduce *exactly* to the point-kinetics ODEs — a
rigorous, independent reference for the whole transient stack (precursor
treatment, critical adjustment, time stepping).

The perturbation is a uniform **absorption** step (not a fission step): a small
drop in Sigma_a inserts positive reactivity while leaving nu*Sigma_f fixed, so
res.power (proportional to nu*Sigma_f * phi, i.e. the neutron population) tracks
the point-kinetics amplitude n(t) *exactly*. A fission (nu*Sigma_f) step would
instead make res.power a production-rate proxy that jumps by (1+eps) the instant
the cross section changes, offsetting it from n(t) by ~eps and masking the true
agreement. With a physical neutron speed the prompt jump to beta/(beta-rho) is
resolved in-window, and the match tightens to a few 1e-4 (backward-Euler O(dt)).
"""

from functools import lru_cache

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, Grid, Kinetics, Material, Model, TransientSolver
from garnet import TimeControl
from garnet.transient import StepNotConverged, TransientSDPNSolver

D, SIGMA_A, NU_SIGMA_F = 1.3, 0.030, 0.035
BASE = Material(name="1g", diffusion=[D], sigma_a=[SIGMA_A], nu_sigma_f=[NU_SIGMA_F])
# Physical thermal-neutron speed (2200 m/s = 2.2e5 cm/s): the prompt generation
# time Lambda = 1/(v*a) ~ 1.3e-4 s is short enough that the prompt jump develops
# within the transient window.
V, BETA, LAM = 2.2e5, 0.0065, 0.08
KIN = Kinetics(velocities=[V], beta=[BETA], decay=[LAM])
GRID = Grid(shape=(12, 12, 12), size=(90.0, 90.0, 90.0))


def _core():
    return Model.from_grid(GRID, BASE, bc="zero-flux", kinetics=KIN)


@lru_cache(maxsize=1)
def _tight_steady():
    """Initial state for the BDF equilibrium tests.

    Until audit O12 the first sweep of every step returned the warm start
    untouched (one sweep, no inner iterations), so an unperturbed core held
    P = 1 exactly whatever its steady tolerance. Solved steps carry the steady
    state's own floor forward: from this state the power settles 5e-9 below
    one at tol_step 1e-10 and 1e-11 alike, and the tests allow 1e-8.
    """
    return _core().steady(device='cpu', tol_k=1e-12, tol_source=1e-11)


def absorption_step_problem(delta_sigma_a):
    """Sigma_a -> Sigma_a - delta everywhere for t > 0 (positive reactivity)."""
    m0 = [BASE]
    m1 = [Material(name="pert", diffusion=[D], sigma_a=[SIGMA_A - delta_sigma_a],
                   nu_sigma_f=[NU_SIGMA_F])]
    return lambda t: ((m0 if t <= 0 else m1), None)


def test_unperturbed_transient_stays_steady():
    core = Model.from_grid(GRID, BASE, bc="zero-flux", kinetics=KIN)
    res = core.transient(t_end=0.5, dt=0.05, device="cpu")
    assert np.allclose(res.power, 1.0, atol=1e-5), res.power


def test_diffusion_bdf_orders_preserve_equilibrium_and_report_startup_order():
    """BDF1--6 share the diffusion path and must not manufacture reactivity."""
    for order in range(1, 7):
        result = _core().transient(
            at=lambda _t: ([BASE], None), device='cpu', t_end=0.06, dt=0.01,
            initial_steady=_tight_steady(), time=TimeControl(scheme=f'bdf{order}'),
            tol_step=1e-10)
        assert result.time_scheme == ("backward-euler" if order == 1
                                      else f"bdf{order}")
        assert result.time_orders == [min(step, order)
                                      for step in range(1, 7)]
        np.testing.assert_allclose(result.power, 1.0, rtol=0, atol=1e-8)


def test_bdf3_monolithic_and_groupwise_diffusion_solve_same_equations():
    """High-order time history is independent of the in-step solver choice."""
    prob = absorption_step_problem(0.0005)
    steady = _core().steady(
        device='cpu', tol_k=1e-09, tol_source=1e-08)
    common = dict(t_end=0.008, dt=0.002, initial_steady=steady,
                  time=TimeControl(scheme="bdf3"), tol_step=1e-9)
    fixed = _core().transient(
        at=prob, device='cpu', **common)
    monolithic = _core().transient(
        at=prob, device='cpu', **common, step_solver='monolithic',
        multigroup_kwargs={'rtol': 1e-11})
    assert fixed.time_orders == monolithic.time_orders == [1, 2, 3, 3]
    np.testing.assert_allclose(monolithic.power, fixed.power,
                               rtol=3e-8, atol=2e-11)
    np.testing.assert_allclose(monolithic.flux_numpy, fixed.flux_numpy,
                               rtol=3e-8, atol=2e-11)


def test_monolithic_feedback_repeats_without_advancing_bdf_history():
    """A rejected constituent iterate re-solves, but accepts the step once."""
    steady = DiffusionEigenSolver(GRID, [BASE], device="cpu").solve(
        tol_k=1e-11, tol_source=1e-10)

    def xs_update_at(_t):
        # New identity on every request forces the intended operator rebuild;
        # the no-op value keeps an exact reference solution available.
        return lambda _fields: None

    calls = []

    def feedback_iteration(t, _flux, _power, iteration):
        calls.append((t, iteration))
        return iteration == 2

    result = TransientSolver(
        GRID, lambda _t: ([BASE], None), KIN, device="cpu",
        xs_update_at=xs_update_at,
        feedback_iteration=feedback_iteration,
    ).solve(
        t_end=0.02, dt=0.01, initial_steady=steady,
        time_scheme="bdf2", step_solver="monolithic", tol_step=1e-9,
        multigroup_kwargs={"rtol": 1e-11})

    assert calls == [(0.01, 1), (0.01, 2), (0.02, 1), (0.02, 2)]
    assert result.feedback_iterations == [2, 2]
    # If rejected iterations had pushed history, the second accepted step
    # would no longer be the sole BDF2 startup transition.
    assert result.time_orders == [1, 2]
    np.testing.assert_allclose(result.power, 1.0, rtol=0, atol=1e-8)


def test_nonuniform_bdf_schedule_preserves_diffusion_equilibrium():
    widths = [0.007, 0.011, 0.004, 0.013, 0.009, 0.016]
    result = _core().transient(
        at=lambda _t: ([BASE], None), device='cpu', t_end=sum(widths), dt=widths,
        initial_steady=_tight_steady(), time=TimeControl(scheme='bdf5'), tol_step=1e-10)
    np.testing.assert_allclose(result.times,
                               np.r_[0.0, np.cumsum(widths)], atol=2e-16)
    assert result.time_orders == [1, 2, 3, 4, 5, 5]
    np.testing.assert_allclose(result.power, 1.0, rtol=0, atol=1e-8)


def test_explicit_step_schedule_validation_is_strict():
    solver = TransientSolver(GRID, lambda _t: ([BASE], None), KIN,
                             device="cpu")
    with pytest.raises(ValueError, match="sum to t_end"):
        solver.solve(t_end=0.1, dt=[0.04, 0.04])
    with pytest.raises(ValueError, match="finite and positive"):
        solver.solve(t_end=0.1, dt=[0.05, -0.05, 0.1])
    # Crank-Nicolson takes a width list since the 12-16 review fixes (it used
    # to refuse with "BDF and FTM schemes only"): the steps land on its ends.
    result = solver.solve(t_end=0.1, dt=[0.04, 0.06],
                          time_scheme="crank-nicolson")
    np.testing.assert_allclose(result.times, [0.0, 0.04, 0.1], rtol=0, atol=1e-15)


def test_bdf_history_restart_reduces_order_without_disturbing_equilibrium():
    result = _core().transient(
        at=lambda _t: ([BASE], None), device='cpu', t_end=0.08, dt=0.01,
        initial_steady=_tight_steady(), time=TimeControl(scheme='bdf5'),
        bdf_restart_times=[0.04], tol_step=1e-10)
    # The step ending at 0.04 keeps its history; the step leaving it restarts.
    assert result.time_orders == [1, 2, 3, 4, 1, 2, 3, 4]
    np.testing.assert_allclose(result.power, 1.0, rtol=0, atol=1e-8)


def test_bdf_restart_must_be_aligned_with_the_step_schedule():
    solver = TransientSolver(GRID, lambda _t: ([BASE], None), KIN,
                             device="cpu")
    with pytest.raises(ValueError, match="coincide with a step end"):
        solver.solve(t_end=0.08, dt=0.01, time_scheme="bdf3",
                     bdf_restart_times=[0.045])


def test_adaptive_bdf_reports_the_feedback_iterations_of_rejected_steps():
    """Work accounting: every call of the feedback hook belongs to an accepted
    step (feedback_iterations) or to a rejected one
    (rejected_feedback_iterations), as in the loop before the march moved to
    garnet.time_march (garnet.reference.diffusion_loop). The hook accepts on
    its second call, so every trial costs two. Before (2026-12-11): the
    controller restored the stepper without reading the trial's count, the
    list stayed empty and 10 of 36 calls were unaccounted for."""
    from garnet.reference.diffusion_loop import TransientSolver as FrozenSolver
    cache = {}

    def ramp_problem(t):
        fraction = min(float(t) / 0.01, 1.0)
        key = round(fraction, 12)
        if key not in cache:
            cache[key] = [Material(
                diffusion=[D], sigma_a=[SIGMA_A - 0.0005 * fraction],
                nu_sigma_f=[NU_SIGMA_F])]
        return cache[key], None

    def run(cls):
        calls = []

        def feedback_iteration(_t, _flux, _power, iteration):
            calls.append(iteration)
            return iteration >= 2

        result = cls(GRID, ramp_problem, KIN, device="cpu",
                     xs_update_at=lambda _t: (lambda _fields: None),
                     feedback_iteration=feedback_iteration).solve(
            t_end=0.02, dt=0.01, time_scheme="bdf3", bdf_restart_times=[0.01],
            step_solver="monolithic",
            adaptive_bdf={"rtol": 1e-2, "min_dt": 1e-6, "max_dt": 0.01},
            tol_step=1e-9, multigroup_kwargs={"rtol": 1e-11})
        return result, len(calls)

    result, calls = run(TransientSolver)
    assert result.rejected_steps > 0
    assert list(result.rejected_feedback_iterations) == [2] * result.rejected_steps
    assert calls == sum(result.feedback_iterations) + sum(result.rejected_feedback_iterations)
    frozen, frozen_calls = run(FrozenSolver)
    assert calls == frozen_calls
    assert list(result.rejected_feedback_iterations) == list(frozen.rejected_feedback_iterations)
    assert list(result.feedback_iterations) == list(frozen.feedback_iterations)


def test_adaptive_bdf_rejects_aligns_event_and_restarts_order():
    """Accepted history advances once; a ramp corner is hit exactly."""
    cache = {}

    def ramp_problem(t):
        fraction = min(float(t) / 0.01, 1.0)
        key = round(fraction, 12)
        if key not in cache:
            cache[key] = [Material(
                diffusion=[D], sigma_a=[SIGMA_A - 0.0005 * fraction],
                nu_sigma_f=[NU_SIGMA_F])]
        return cache[key], None

    committed_times = []
    adaptive_error_calls = []

    def adaptive_error_state(t, _dt):
        adaptive_error_calls.append(t)
        marker = np.asarray([t])
        return [marker], [marker]

    result = TransientSolver(
        GRID, ramp_problem, KIN, device="cpu",
        xs_update_at=lambda _t: (lambda _fields: None),
        feedback_iteration=lambda _t, _flux, _power, _iteration: True,
        on_step=lambda t, _flux, _power: committed_times.append(t),
        adaptive_error_state=adaptive_error_state,
    ).solve(
            t_end=0.02, dt=0.01, time_scheme="bdf3",
            bdf_restart_times=[0.01], step_solver="monolithic",
            adaptive_bdf={"rtol": 1e-2, "min_dt": 1e-6,
                          "max_dt": 0.01},
            tol_step=1e-9, multigroup_kwargs={"rtol": 1e-11})

    assert result.rejected_steps > 0
    assert len(result.rejected_errors) == len(result.rejected_step_iterations)
    assert len(result.rejected_errors) == len(result.rejected_times)
    assert len(result.rejected_errors) == len(result.rejected_step_widths)
    assert len(result.rejected_errors) == len(result.rejected_time_orders)
    assert all(width > 0.0 for width in result.rejected_step_widths)
    assert len(result.step_widths) == len(result.local_errors) == len(
        result.times) - 1
    assert max(result.local_errors) <= 1.0
    assert min(result.rejected_errors) > 1.0
    assert sum(result.step_widths) == pytest.approx(0.02, abs=2e-15)
    assert result.times[-1] == pytest.approx(0.02, abs=2e-15)
    np.testing.assert_allclose(committed_times, result.times[1:], atol=2e-15)
    assert len(adaptive_error_calls) == len(result.step_widths) + result.rejected_steps
    event = int(np.flatnonzero(np.isclose(result.times, 0.01))[0])
    # time_orders indexes steps, so the first step leaving the event is event.
    assert result.time_orders[event] == 1
    # Reference 3.6339 (fixed BDF2, 640 steps). Since the startup step uses
    # an O(h**2) explicit-Euler defect, rtol=1e-2 gives 3.662 (0.8%), and
    # 1e-3 / 1e-4 give 3.6381 / 3.6347. The old constant startup predictor
    # (an O(h) defect) forced a needlessly small first step.
    assert result.power[-1] == pytest.approx(3.634, rel=1e-2)


def test_adaptive_bdf_automatic_order_selects_and_reports_candidates():
    prob = absorption_step_problem(0.00005)
    result = TransientSolver(GRID, prob, KIN, device="cpu").solve(
        t_end=0.04, dt=0.001, time_scheme="bdf4",
        step_solver="monolithic", tol_step=1e-9,
        adaptive_bdf={"rtol": 1e-2, "min_dt": 1e-6,
                      "max_dt": 0.005, "automatic_order": True},
        multigroup_kwargs={"rtol": 1e-11})
    assert len(result.next_time_orders) == len(result.step_widths)
    assert len(result.order_candidate_errors) == len(result.step_widths)
    assert set(result.time_orders) <= {1, 2, 3, 4}
    assert max(result.time_orders) > 1
    assert all(order in candidates for order, candidates in zip(
        result.time_orders, result.order_candidate_errors))


def test_adaptive_backward_euler_uses_same_accept_reject_controller():
    result = TransientSolver(
        GRID, absorption_step_problem(0.00005), KIN, device="cpu").solve(
            t_end=0.02, dt=0.001, time_scheme="bdf1",
            step_solver="monolithic", tol_step=1e-9,
            adaptive_bdf={"rtol": 1e-2, "min_dt": 1e-6,
                          "max_dt": 0.005},
            multigroup_kwargs={"rtol": 1e-11})
    assert result.time_scheme == "backward-euler"
    assert set(result.time_orders) == {1}
    assert len(result.local_errors) == len(result.step_widths)
    assert max(result.local_errors) <= 1.0


@pytest.mark.parametrize("kwargs,match", [
    ({"adaptive_bdf": {"rtol": 1e-3}, "step_solver": "fixed-point"}, "monolithic"),
    ({"adaptive_bdf": {"rtol": 1e-3}, "anderson_depth": 5}, "monolithic"),
    ({"adaptive_bdf": {"rtol": 1e-3}}, "bdf1..bdf6"),
    ({"adaptive_bdf": {"rtol": 1e-3}, "step_solver": "monolithic",
      "time_scheme": "backward-euler"}, "bdf1..bdf6"),
    ({"adaptive_bdf": {"mystery": 1}, "step_solver": "monolithic",
      "time_scheme": "bdf2"}, "unknown adaptive_bdf"),
])
def test_adaptive_bdf_rejects_unsupported_configurations(kwargs, match):
    solver = TransientSolver(GRID, lambda _t: ([BASE], None), KIN,
                             device="cpu")
    with pytest.raises(ValueError, match=match):
        solver.solve(t_end=0.02, dt=0.01, **kwargs)


def test_rejects_a_horizon_that_is_not_an_integer_number_of_steps():
    """Constant-step solvers must not silently report a different end time."""
    solver = TransientSolver(GRID, lambda t: ([BASE], None), KIN, device="cpu")
    with pytest.raises(ValueError, match="integer multiple"):
        solver.solve(t_end=1.0, dt=0.06)


def test_default_step_solver_matches_the_documented_configuration():
    """Pin the public defaults used by existing transient input decks."""
    prob = absorption_step_problem(0.001)

    def run(**kw):
        return _core().transient(at=prob, device='cpu', t_end=0.006, dt=0.002, **kw)
    default, mono = run(), run(step_solver="monolithic")
    assert default.step_method == "monolithic"
    np.testing.assert_array_equal(default.power, mono.power)
    # one setting of the fixed point selects it, with its other defaults
    fixed = run(step_solver="fixed-point")
    assert fixed.step_iterations != mono.step_iterations
    for setting in (dict(anderson_depth=5), dict(max_sweeps=200), dict(rebalance=False),
                    dict(reuse_krylov_workspaces=True), dict(step_driver="shared"),
                    dict(linsolve_kwargs={"maxiter": 5000}),
                    dict(solver_kwargs={"precond_dtype": np.float32, "precond_degree": 1})):
        r = run(**setting)
        assert r.step_method == "fixed-point", setting
        if "solver_kwargs" not in setting:
            np.testing.assert_allclose(r.power, fixed.power, rtol=0, atol=1e-12)
    np.testing.assert_allclose(default.power, fixed.power, rtol=1e-6)


def test_a_tolerance_below_rounding_ends_at_rounding(monkeypatch):
    """A residual 1e-15 of the right-hand side cannot be computed in double
    precision (random cores failed so at tol_step 1e-12, 2026-12-29).
    Broken (ROUNDING 0): out of iterations."""
    from garnet._diffusion_step import MonolithicDiffusionStep
    grid = Grid(shape=(200, 1, 1), size=(200.0, 1.0, 1.0))
    m = Material(diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.0205], sigma_s=[[0.0]],
                 chi=[1.0])
    tilted = m.replace(sigma_a=[0.01998])
    where = np.zeros(grid.shape, int)
    where[:40] = 1
    bc = (("zero-flux", "zero-flux"), "reflective", "reflective")
    solver = TransientSolver(grid, lambda t: ([m, tilted if t > 0 else m], where),
                             Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08]), bc=bc,
                             device="cpu")
    steady = DiffusionEigenSolver(grid, [m, m], where, bc=bc, device="cpu").solve(
        tol_k=1e-11, tol_source=1e-10)
    common = dict(t_end=2.0, dt=1.0, initial_steady=steady)
    below = dict(tol_step=1e-12, multigroup_kwargs={"rtol": 1e-15}, **common)
    tight = solver.solve(**below)
    usual = solver.solve(tol_step=1e-9, **common)
    assert max(tight.step_iterations) < 60
    np.testing.assert_allclose(tight.power, usual.power, rtol=1e-7)
    monkeypatch.setattr(MonolithicDiffusionStep, "ROUNDING", 0.0)
    with pytest.raises(StepNotConverged):
        solver.solve(**below)


def test_opt_in_monolithic_steps_match_fixed_point_history():
    """The direct block solve changes convergence, not transient equations."""
    prob = absorption_step_problem(0.001)
    steady = _core().steady(
        device='cpu', tol_k=1e-09, tol_source=1e-08)
    common = dict(t_end=0.006, dt=0.002, initial_steady=steady)
    fixed = _core().transient(
        at=prob, device='cpu', **common, step_solver='fixed-point', tol_step=1e-09)
    monolithic = _core().transient(
        at=prob, device='cpu', **common, step_solver='monolithic', tol_step=1e-09,
        multigroup_kwargs={'rtol': 1e-11})
    assert fixed.step_method == "fixed-point"
    assert monolithic.step_method == "monolithic"
    np.testing.assert_allclose(monolithic.power, fixed.power,
                               rtol=2e-8, atol=1e-11)
    np.testing.assert_allclose(monolithic.flux_numpy, fixed.flux_numpy,
                               rtol=2e-8, atol=1e-11)


def test_monolithic_adjoint_coarse_correction_is_opt_in_and_counted():
    prob = absorption_step_problem(0.001)
    result = _core().transient(
        at=prob, device='cpu', t_end=0.004, dt=0.002, step_solver='monolithic',
        multigroup_kwargs={'coarse_correction': True, 'rtol': 1e-10})
    assert result.step_method == "monolithic"
    assert result.adjoint_coarse_setups == 2
    assert np.all(np.isfinite(result.power))


def test_monolithic_energy_anderson_is_opt_in_and_preserves_solution():
    prob = absorption_step_problem(0.001)
    common = dict(t_end=0.004, dt=0.002, step_solver="monolithic",
                  tol_step=1e-9)
    plain = _core().transient(
        at=prob, device='cpu', **common, multigroup_kwargs={'rtol': 1e-11})
    accelerated = _core().transient(
        at=prob, device='cpu', **common,
        multigroup_kwargs={'rtol': 1e-11, 'scatter_sweeps': 3, 'energy_anderson': 1})
    reduction_free = _core().transient(
        at=prob, device='cpu', **common,
        multigroup_kwargs={'rtol': 1e-11, 'scatter_sweeps': 4, 'energy_anderson': 1, 'inner_fixed_relaxations': 1})
    np.testing.assert_allclose(
        accelerated.power, plain.power, rtol=2e-9, atol=2e-12)
    np.testing.assert_allclose(
        accelerated.flux_numpy, plain.flux_numpy, rtol=2e-9, atol=2e-12)
    np.testing.assert_allclose(
        reduction_free.power, plain.power, rtol=2e-9, atol=2e-12)


def test_monolithic_step_options_fail_fast():
    solver = TransientSolver(
        GRID, lambda t: ([BASE], None), KIN, device="cpu")
    with pytest.raises(ValueError, match="step_solver"):
        solver.solve(t_end=0.01, dt=0.01, step_solver="direct")
    with pytest.raises(ValueError, match="unknown multigroup_kwargs"):
        solver.solve(t_end=0.01, dt=0.01, step_solver="monolithic",
                     multigroup_kwargs={"mystery": 1})
    with pytest.raises(ValueError, match="coarse_adjoint shape"):
        solver.solve(t_end=0.01, dt=0.01, step_solver="monolithic",
                     multigroup_kwargs={"coarse_adjoint": np.ones((2, 3))})


def test_reused_pcg_workspaces_preserve_transient_history_and_work():
    """Persistent storage is an execution optimization, not new numerics."""
    steady = _core().steady(
        device='cpu', tol_k=1e-07, tol_source=1e-06)
    prob = absorption_step_problem(0.001)
    results = {}
    for reuse in (False, True):
        results[reuse] = _core().transient(
            at=prob, device='cpu', t_end=0.006, dt=0.002, initial_steady=steady,
            reuse_krylov_workspaces=reuse)
    old, new = results[False], results[True]
    assert new.total_inner_iterations == old.total_inner_iterations
    assert new.step_iterations == old.step_iterations
    np.testing.assert_array_equal(new.power, old.power)
    np.testing.assert_array_equal(new.flux_numpy, old.flux_numpy)


def test_fp32_preconditioner_preserves_fp64_transient_accuracy():
    steady = _core().steady(
        device='cpu', tol_k=1e-07, tol_source=1e-06)
    prob = absorption_step_problem(0.001)
    common = dict(t_end=0.006, dt=0.002, initial_steady=steady,
                  step_solver='fixed-point')
    full = _core().transient(
        at=prob, device='cpu', solver_kwargs={'precond_degree': 1}, **common)
    mixed = _core().transient(
        at=prob, device='cpu',
        solver_kwargs={'precond_degree': 1, 'precond_dtype': np.float32}, **common)
    assert mixed.mixed_precision_fallbacks == 0
    assert mixed.step_iterations == full.step_iterations
    np.testing.assert_allclose(mixed.power, full.power, rtol=5e-8, atol=0.0)
    np.testing.assert_allclose(
        mixed.flux_numpy, full.flux_numpy, rtol=5e-8, atol=1e-12)


def test_mixed_preconditioner_dtype_is_conservative():
    prob = absorption_step_problem(0.001)
    with pytest.raises(ValueError, match="only float32"):
        TransientSolver(
            GRID, prob, KIN, device="cpu", precond_dtype=np.float16)
    with pytest.raises(ValueError, match="narrower"):
        TransientSolver(
            GRID, prob, KIN, device="cpu", dtype=np.float32,
            precond_dtype=np.float32)


def test_full_fp32_transient_stays_in_fp32():
    prob = absorption_step_problem(0.001)
    result = _core().transient(
        at=prob, device='cpu', solver_kwargs={'dtype': np.float32}, t_end=0.004, dt=0.002)
    assert result.flux.dtype == np.float32
    assert result.precursors.dtype == np.float32
    assert np.all(np.isfinite(result.power))


def test_compatible_initial_steady_skips_eigen_solve_without_moving_history():
    """A coupled equilibrium hand-off is an optimization, not new physics."""
    steady = DiffusionEigenSolver(GRID, [BASE], device="cpu").solve(
        tol_k=1e-8, tol_source=1e-7)
    prob = absorption_step_problem(0.001)
    reference = TransientSolver(GRID, prob, KIN, device="cpu").solve(
        t_end=0.02, dt=0.002)

    class NoSecondEigenSolve(DiffusionEigenSolver):
        def solve(self, **_kw):  # pragma: no cover - failure path is the test
            raise AssertionError("initial eigenvalue solve was not skipped")

    reused = TransientSolver(
        GRID, prob, KIN, eig_solver=NoSecondEigenSolve,
        device="cpu").solve(t_end=0.02, dt=0.002,
                            initial_steady=steady)
    assert reused.initial_state_reused
    assert not reference.initial_state_reused
    assert reused.k0 == pytest.approx(reference.k0, abs=1e-10)
    np.testing.assert_allclose(reused.power, reference.power, rtol=0, atol=2e-10)
    np.testing.assert_allclose(reused.flux_numpy, reference.flux_numpy,
                               rtol=0, atol=2e-9)


def test_initial_steady_handoff_validates_shape_and_convergence():
    import copy

    steady = DiffusionEigenSolver(GRID, [BASE], device="cpu").solve()
    solver = TransientSolver(GRID, lambda t: ([BASE], None), KIN, device="cpu")
    bad = copy.copy(steady)
    bad.converged = False
    with pytest.raises(ValueError, match="must be converged"):
        solver.solve(t_end=0.01, dt=0.01, initial_steady=bad)
    bad = copy.copy(steady)
    bad.flux = bad.flux[:, :-1]
    with pytest.raises(ValueError, match="flux shape"):
        solver.solve(t_end=0.01, dt=0.01, initial_steady=bad)


def test_spatial_precursor_handoff_restarts_without_losing_history():
    import copy

    eps = 0.001
    perturbed = Material(
        name="perturbed", diffusion=[D],
        sigma_a=[SIGMA_A - eps * NU_SIGMA_F],
        nu_sigma_f=[NU_SIGMA_F])
    problem = lambda t: ([BASE] if t <= 0.0 else [perturbed], None)
    full = TransientSolver(GRID, problem, KIN, device="cpu").solve(
        t_end=0.02, dt=0.002)
    first = TransientSolver(GRID, problem, KIN, device="cpu").solve(
        t_end=0.01, dt=0.002)

    restart = copy.copy(first.steady)
    restart.k_eff = first.k0
    restart.flux = first.flux / first.power[-1]
    second = TransientSolver(
        GRID, lambda _t: ([perturbed], None), KIN,
        device="cpu").solve(
            t_end=0.01, dt=0.002, initial_steady=restart,
            initial_precursors=first.precursors / first.power[-1])
    joined_power = np.concatenate(
        (first.power, first.power[-1] * second.power[1:]))
    np.testing.assert_allclose(joined_power, full.power, rtol=0, atol=3e-12)
    np.testing.assert_allclose(
        first.power[-1] * second.flux_numpy, full.flux_numpy,
        rtol=0, atol=3e-11)


def test_matches_point_kinetics_for_uniform_perturbation():
    from scipy.integrate import solve_ivp

    # Get the initial eigenvalue for the exact critical adjustment (a = nuSf/k0),
    # then size the absorption drop to a +$0.50 step (well below prompt critical).
    k0 = _core().transient(
        at=lambda t: ([BASE], None), device='cpu', t_end=0.001, dt=0.001).k0
    a = NU_SIGMA_F / k0
    rho_dollars = 0.5
    d_sigma_a = rho_dollars * BETA * a

    t_end, dt = 0.5, 1e-4
    res = _core().transient(
        at=absorption_step_problem(d_sigma_a), device='cpu', t_end=t_end, dt=dt)

    # Exact point kinetics for this absorption step. With the critical
    # adjustment DB^2 + Sigma_a = a, dropping Sigma_a by d_sigma_a gives
    #   (1/v) dn/dt = (d_sigma_a - beta a) n + lam C,  dC/dt = beta a n - lam C.
    rhs = lambda t, y: [V * ((d_sigma_a - BETA * a) * y[0] + LAM * y[1]),
                        BETA * a * y[0] - LAM * y[1]]
    ref = solve_ivp(rhs, (0, t_end), [1.0, BETA * a / LAM], method="Radau",
                    t_eval=res.times, rtol=1e-11, atol=1e-13)

    err = np.max(np.abs(res.power - ref.y[0]) / ref.y[0])
    assert err < 5e-4, f"max relative deviation from point kinetics: {err:.2e}"
    # The prompt jump is real and resolved: power reaches the beta/(beta-rho)
    # plateau (= 2.0 at $0.50) well before the delayed rise carries it past.
    plateau = 1.0 / (1.0 - rho_dollars)
    i_plateau = np.searchsorted(res.times, 0.2)
    assert res.power[i_plateau] == pytest.approx(plateau, abs=0.05), res.power[i_plateau]
    assert res.power[-1] > plateau  # delayed supercritical rise continues


def test_default_step_tolerance_error_falls_when_dt_is_halved():
    """V&V review 2026-12, item 1: at the default tol_step the error must fall
    with dt, not rise.

    An accepted step keeps an amplitude error e on the warm-start side, and
    the next step inherits it as a missing source e * Fx (Fx = delayed + time
    history). Below prompt critical the power error settles near
    e * Fx / D * beta / (beta - rho); Fx / D ~ Lambda / (beta dt) is ~400 at
    dt = 50 us here. With the amplitude test at |f - 1| < tol_step, steps
    whose change fell under tol_step stopped after two Picard sweeps with
    e ~ 3e-7, and the 0.5 s power error rose from 6e-7 (dt 0.1 ms) to 2.7e-4
    (50 us). The test is now taken in units of the delayed source
    (``_amplitude_tolerance``): the maximum error halves with dt as backward
    Euler should (2.86e-4 -> 1.43e-4) and the end error stays at the default
    steady state's floor (6.6e-7) at 1.6x the sweeps of the old acceptance.

    Broken on purpose (``_amplitude_tolerance`` returning tol_step, i.e. the
    old test): error ratio 1.07 instead of 2.0, end error 2.7e-4 against the
    2e-6 bound.
    """
    from scipy.integrate import solve_ivp

    k0 = _core().transient(
        at=lambda t: ([BASE], None), device='cpu', t_end=0.001, dt=0.001).k0
    a = NU_SIGMA_F / k0
    d_sigma_a = 0.5 * BETA * a   # +0.5 $, as in the point-kinetics test above
    rhs = lambda t, y: [V * ((d_sigma_a - BETA * a) * y[0] + LAM * y[1]),
                        BETA * a * y[0] - LAM * y[1]]
    t_end = 0.5
    err_max, err_end = {}, {}
    for dt in (1e-4, 5e-5):
        res = _core().transient(
            at=absorption_step_problem(d_sigma_a), device='cpu', t_end=t_end,
            dt=dt, time=TimeControl(scheme='backward-euler'))
        ref = solve_ivp(rhs, (0, t_end), [1.0, BETA * a / LAM], method="Radau",
                        t_eval=res.times, rtol=1e-11, atol=1e-13).y[0]
        err = np.abs(np.asarray(res.power) - ref) / ref
        err_max[dt], err_end[dt] = err.max(), err[-1]
    ratio = err_max[1e-4] / err_max[5e-5]
    assert 1.8 < ratio < 2.2, (ratio, err_max)
    assert err_end[5e-5] < 2e-6, err_end


# --- transient SDP1 (simplified double-P1 kinetics) ----------------------------

def test_sdp1_unperturbed_transient_stays_steady():
    """The steady SDP1 state is an exact fixed point of the transient (the
    U-form of order 1): with no perturbation the power holds at 1, confirming
    the two-moment time terms and the block RHS are mutually consistent."""
    res = TransientSDPNSolver(GRID, lambda t: ([BASE], None), KIN, order=1,
                              device="cpu").solve(t_end=0.5, dt=0.05)
    assert np.allclose(res.power, 1.0, atol=1e-5), res.power


def test_spn_transient_order0_matches_diffusion_transient():
    """TransientSPNSolver at order 0 is SP1 = P1/diffusion kinetics through
    the U-form block machinery, so its power trace must reproduce
    TransientSolver to solver tolerance."""
    from garnet import TransientSPNSolver

    d_sigma_a = 0.3 * BETA * NU_SIGMA_F
    prob = absorption_step_problem(d_sigma_a)
    kw = dict(t_end=0.02, dt=1e-3)
    p_dif = TransientSolver(GRID, prob, KIN, device="cpu").solve(**kw).power
    p_sp1 = TransientSPNSolver(GRID, prob, KIN, order=0,
                               device="cpu").solve(**kw).power
    assert np.allclose(p_dif, p_sp1, rtol=0, atol=2e-5), \
        np.max(np.abs(p_dif - p_sp1))


def test_sdp1_transient_tracks_point_kinetics_and_diffusion():
    """For a uniform absorption step the SDP1 power tracks point kinetics (with
    k0 from the SDP1 eigenvalue) to the same backward-Euler O(dt) level as the
    diffusion kinetics (measured ~3.5e-4 at dt = 1e-4). Before the exact
    even-moment time matrix (theta * sum_m c^(m)) this sat at a few 1e-3 -- the
    incomplete row-1 time term, not a transport effect."""
    from scipy.integrate import solve_ivp

    k0 = TransientSDPNSolver(GRID, lambda t: ([BASE], None), KIN, order=1,
                             device="cpu").solve(t_end=1e-3, dt=1e-3).k0
    a = NU_SIGMA_F / k0
    rho_dollars = 0.5
    d_sigma_a = rho_dollars * BETA * a

    t_end, dt = 0.5, 1e-4
    res = TransientSDPNSolver(GRID, absorption_step_problem(d_sigma_a), KIN, order=1,
                              device="cpu").solve(t_end=t_end, dt=dt)

    rhs = lambda t, y: [V * ((d_sigma_a - BETA * a) * y[0] + LAM * y[1]),
                        BETA * a * y[0] - LAM * y[1]]
    ref = solve_ivp(rhs, (0, t_end), [1.0, BETA * a / LAM], method="Radau",
                    t_eval=res.times, rtol=1e-11, atol=1e-13)
    err = np.max(np.abs(res.power - ref.y[0]) / ref.y[0])
    assert err < 5e-4, f"max relative deviation from point kinetics: {err:.2e}"
    # Prompt jump to beta/(beta-rho) is resolved.
    plateau = 1.0 / (1.0 - rho_dollars)
    i_plateau = np.searchsorted(res.times, 0.2)
    assert res.power[i_plateau] == pytest.approx(plateau, abs=0.05)


def test_sdp3_unperturbed_transient_stays_steady():
    """The steady SDP3 state is an exact fixed point of the 4-moment transient
    block: the theta terms and their backward-Euler sources cancel exactly in
    equilibrium at every moment."""
    from garnet import TransientSDP3Solver

    res = TransientSDP3Solver(GRID, lambda t: ([BASE], None), KIN,
                              device="cpu").solve(t_end=0.5, dt=0.05)
    assert np.allclose(res.power, 1.0, atol=1e-5), res.power


def test_sdp3_transient_tracks_point_kinetics():
    """SDP3 kinetics under the uniform absorption step: the 4-moment U-form
    block with the exact time matrix tracks point kinetics to the same
    backward-Euler O(dt) level as SDP1/diffusion (measured ~3.4e-4 at
    dt = 1e-4 over the full 0.5 s window; a shorter window here keeps the test
    fast -- it still covers the prompt jump and the start of the delayed
    rise)."""
    from scipy.integrate import solve_ivp
    from garnet import TransientSDP3Solver

    k0 = TransientSDP3Solver(GRID, lambda t: ([BASE], None), KIN,
                             device="cpu").solve(t_end=1e-3, dt=1e-3).k0
    a = NU_SIGMA_F / k0
    rho_dollars = 0.5
    d_sigma_a = rho_dollars * BETA * a

    t_end, dt = 0.1, 1e-4
    res = TransientSDP3Solver(GRID, absorption_step_problem(d_sigma_a), KIN,
                              device="cpu").solve(t_end=t_end, dt=dt)

    rhs = lambda t, y: [V * ((d_sigma_a - BETA * a) * y[0] + LAM * y[1]),
                        BETA * a * y[0] - LAM * y[1]]
    ref = solve_ivp(rhs, (0, t_end), [1.0, BETA * a / LAM], method="Radau",
                    t_eval=res.times, rtol=1e-11, atol=1e-13)
    err = np.max(np.abs(res.power - ref.y[0]) / ref.y[0])
    assert err < 5e-4, f"max relative deviation from point kinetics: {err:.2e}"
    # Most of the prompt jump toward beta/(beta-rho) = 2 develops in-window
    # (the approach time constant is (beta-rho)/Lambda ~ 0.04 s).
    assert res.power[-1] > 1.8


def test_sdp3_transient_refuses_a_conflicting_order():
    """TransientSDP3Solver is fixed at order 3: order=3 is accepted and runs
    exactly the default solver, and any other order raises. Before 2026-12-27
    the order was dropped silently, so order=1 (SDP1 asked for) ran SDP3."""
    from garnet import TransientSDP3Solver

    grid = Grid(shape=(4, 4, 4), size=(30.0, 30.0, 30.0))
    for order in (1, 2, 0):
        with pytest.raises(ValueError, match="fixed at order 3"):
            TransientSDP3Solver(grid, lambda t: ([BASE], None), KIN, order=order,
                                device="cpu")
    problem = absorption_step_problem(1e-4)
    ref = TransientSDP3Solver(grid, problem, KIN, device="cpu")
    same = TransientSDP3Solver(grid, problem, KIN, order=3, device="cpu")
    assert same.order == ref.order == 3
    a = ref.solve(t_end=2e-3, dt=1e-3)
    b = same.solve(t_end=2e-3, dt=1e-3)
    assert np.array_equal(a.power, b.power)
    assert a.power[-1] > 1.0                # the step was taken (positive reactivity)
