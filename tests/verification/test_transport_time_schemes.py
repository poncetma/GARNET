"""The time schemes of the transport transients (plan T1/T2, "one set of
time-integration schemes for every method"): SP_N/SDP_N and S_N with BDF,
Crank-Nicolson and theta, variable widths, restarts at events and the graded
BDF start, marched by garnet.time_march.

References, all independent of the code under test:

* the exact infinite-medium kinetics of test_kinetics_reference.py (expm for
  steps, a tight Radau solve for the ramp). A reflective homogeneous core
  stays flat, so SP_N/SDP_N reduce to the same ODEs;
* the diffusion transient on its own loop: SP1 through the SP_N moment
  machinery is diffusion kinetics, so on the same problem and scheme the two
  drivers must agree to the step tolerance;
* self-convergence (observed order) on a heterogeneous core, where the
  higher moments and the angular flux carry history.

Measured (CPU, 2026-12-09; results/time-unify/t1_*.py):

* infinite-medium ramp, SP1 = SP3 = SDP3 = diffusion's own numbers: BDF2
  1.203e-4, 3.069e-5, 7.753e-6 (order 1.98); CN 2.576e-5, 6.441e-6,
  1.610e-6 (2.00). SP1 against the diffusion loop: 7e-13 (BDF2, BDF3, CN);
* heterogeneous SP3/SDP3 (2 groups, vacuum): BDF2 order 1.98, CN 2.07.
  Broken, the higher moments without history: CN stops converging (order
  -0.43), BDF2 drops to 1.76;
* BDF2 restart at an interior event: 3.74e-5, 8.63e-6, 2.07e-6 (2.06),
  diffusion's own numbers; broken, no restart: order 0.98;
* CN across a step event: the restart re-seeds the explicit half from the
  post-event operator, as diffusion (since 2026-12-09; before, one
  backward-Euler step): SP1 equals the diffusion loop's restarted CN to
  1.7e-13; broken, no restart: order 1.00. Heterogeneous SP3, an absorption
  jump at T/2: 3.75e-4 ... 7.29e-6, order 2.09; broken, Psi = U (no
  increment): order 1.01;
* CN on a repeated non-uniform width pattern: order 2.00; broken, the
  carried half not rescaled to the new width: order 1.00;
* adaptive BDF (T3): SP1 on garnet.time_march takes the diffusion loop's
  steps (widths to 8e-10, P(T) to 4e-12, same rejections and orders, also
  with automatic order and across an event). The startup predictor gives a
  second-order first defect (SP3 1.97, S_N 1.98); broken, order 0.97, and
  the H12 fast-neutron step fails at min_dt as before the audit fix.
"""

import os

import numpy as np
import pytest
from scipy.linalg import expm

import test_kinetics_reference as R
from garnet import (AdaptiveBDF, Grid, Kinetics, Material, Model, SN, TimeControl,
                    TransientSNSolver,
                    TransientSPNSolver, TransientSDPNSolver)
from garnet.spn_stepper import SDPNTransientStepper
from garnet.timescheme import ThetaMethod
from garnet.transient import _TransientSDP1Block as TransientSDP1Block  # the deprecated block


def _typed(**options):
    """The loose time keywords (time_scheme=, adaptive_bdf=, ...) as the
    typed time=TimeControl(...) the transport solvers take (their loose ones
    are deprecated, T7 2026-12-11); the other keywords as given."""
    from garnet.options import LOOSE_TIME_KEYWORDS, TimeControl
    loose = {k: options.pop(k) for k in LOOSE_TIME_KEYWORDS if k in options}
    return dict(options, time=TimeControl.from_solve_options(loose)) if loose else options

#: the SP_N/SDP_N and S_N runs use GARNET_TEST_DEVICE ("gpu" in a GH200 job); the
#: diffusion references stay on the CPU
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
#: a run against a second run of the same code: exact on the CPU, round-off on a GPU
SAME = dict(rtol=0, atol=0) if DEVICE == "cpu" else dict(rtol=1e-9, atol=0)
#: a transport run against the CPU diffusion loop
LOOP_ATOL = 1e-10 if DEVICE == "cpu" else 1e-8

T = R.T_END
STEADY = dict(tol_k=1e-13, tol_source=1e-12)
SOLVERS = {"sdp1": (TransientSDP1Block, {}),
           "sp1": (TransientSPNSolver, dict(order=0)),
           "sp3": (TransientSPNSolver, dict(order=1)),
           "sdp3": (TransientSDPNSolver, dict(order=3))}


def _spn(name, problem_at, kinetics=R.KIN, grid=R.GRID, bc="reflective"):
    cls, kw = SOLVERS[name]
    return cls(grid, problem_at, kinetics, bc=bc, device=DEVICE, **kw)


def _solve(name, problem_at, dt, scheme, **kw):
    return _spn(name, problem_at).solve(**_typed(t_end=T, dt=dt, tol_step=1e-12, time_scheme=scheme,
                                        steady_kwargs=STEADY, **kw))


def _order(errors):
    return float(np.log2(errors[-2] / errors[-1]))


# ------------------------------------------------- exact infinite-medium kinetics
@pytest.mark.parametrize("name", ["sdp1", "sp1", "sp3", "sdp3"])
@pytest.mark.parametrize("scheme,errors", [
    ("bdf2", (1.203e-4, 3.069e-5, 7.753e-6)),
    ("crank-nicolson", (2.576e-5, 6.441e-6, 1.610e-6))])
def test_ramp_errors_are_the_diffusion_transients(name, scheme, errors):
    got = [abs(_solve(name, R._ramp_problem(), T / n, scheme).power[-1]
               / R.RAMP_REFERENCE - 1.0) for n in (40, 80, 160)]
    np.testing.assert_allclose(got, errors, rtol=2e-3)
    assert _order(got) == pytest.approx(2.0, abs=0.05)


@pytest.mark.parametrize("scheme", ["bdf2", "bdf3", "crank-nicolson"])
def test_sp1_equals_the_diffusion_loop(scheme):
    diffusion = R._solve(R._ramp_problem(), dt=T / 80, time_scheme=scheme)
    sp1 = _solve("sp1", R._ramp_problem(), T / 80, scheme)
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=0, atol=LOOP_ATOL)


def test_two_group_bdf2_with_per_family_delayed_spectra():
    kinetics = Kinetics(velocities=[1e7, 3e5], beta=[0.0025, 0.004], decay=[0.03, 0.3],
                        chi_delayed=[[0.7, 0.3], [0.5, 0.5]])
    base, perturbed = R._two_group(), R._two_group(0.0004)
    for name in ("sp3", "sdp3"):
        result = _spn(name, R._step_problem(base, perturbed), kinetics).solve(
            **_typed(t_end=T, dt=T / 80, tol_step=1e-12, time_scheme="bdf2", steady_kwargs=STEADY))
        reference = R._step_reference(base, perturbed, kinetics, result.times)
        assert result.power[-1] == pytest.approx(reference[-1], rel=1.5e-6)   # 2.25e-7


# ------------------------------------------- heterogeneous core: moments carry history
_HET_KW = dict(diffusion=[1.4, 0.4], nu_sigma_f=[0.007, 0.135], chi=[0.97, 0.03],
               sigma_s=[[0.0, 0.018], [0.0005, 0.0]])
_HET_REFL = Material(name="refl", diffusion=[1.2, 0.2], sigma_a=[0.001, 0.02],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
_HET_KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                    chi_delayed=np.array([[0.7, 0.3], [0.5, 0.5]]))
_HET_T = 0.04


def _het_ramp():
    grid = Grid(shape=(6, 1, 6), size=(60.0, 1.0, 60.0))
    mmap = np.ones(grid.shape, dtype=np.int32)
    mmap[0:4, :, 0:4] = 0
    cache = {}

    def at(t):
        key = round(float(t), 14)
        if key not in cache:
            fuel = Material(name="fuel", sigma_a=[0.010, 0.08 - 5e-4 * max(t, 0.0) / _HET_T],
                            **_HET_KW)
            cache[key] = ([fuel, _HET_REFL], mmap)
        return cache[key]
    return grid, at


def _het_power(n, scheme):
    grid, at = _het_ramp()
    return _spn("sp3", at, _HET_KIN, grid,
                [("reflective", "vacuum"), "reflective", ("reflective", "vacuum")]).solve(
        **_typed(t_end=_HET_T, dt=_HET_T / n, tol_step=1e-12, time_scheme=scheme,
        steady_kwargs=STEADY)).power[-1]


def test_higher_moments_carry_the_time_history(monkeypatch):
    """SP3 Crank-Nicolson on a two-group fuel/reflector core with vacuum
    faces (reference BDF2 at T/640): order 2.07. Broken, the moments j >= 1
    carried at the current U (no history): the error no longer converges
    (4.4e-5, 1.4e-4, 1.8e-4). BDF2 is 1.98 against 1.76 broken."""
    reference = _het_power(640, "bdf2")
    errors = [abs(_het_power(n, "crank-nicolson") / reference - 1.0) for n in (20, 40, 80)]
    assert _order(errors) > 1.9, errors
    real = SDPNTransientStepper._step

    def no_moment_history(self, t, n, dt):
        scheme = self._scheme
        carried = scheme.carried
        scheme.carried = lambda step: [np.concatenate([c[:1], u[1:]])
                                       for c, u in zip(carried(step), self._U)]
        try:
            return real(self, t, n, dt)
        finally:
            del scheme.carried

    monkeypatch.setattr(SDPNTransientStepper, "_step", no_moment_history)
    broken = [abs(_het_power(n, "crank-nicolson") / reference - 1.0) for n in (20, 40, 80)]
    assert _order(broken) < 1.0, broken


# -------------------------------------------------------------------- restarts
def _march(problem_at, widths, scheme, restart_before=None, name="sp1"):
    st = SDPNTransientStepper(_spn(name, problem_at), tol_step=1e-12, time_scheme=scheme,
                              steady_kwargs=STEADY)
    st.initialize(widths[0])
    for i, w in enumerate(widths):
        if i == restart_before:
            st.restart()
        st.advance(float(w))
    return st.power


def _two_segment_reference(base, first, second, t_event):
    k0, x0 = R._initial_state(base, R.KIN)
    x = expm(R._kinetics_matrix(first, R.KIN, k0) * t_event) @ x0
    x = expm(R._kinetics_matrix(second, R.KIN, k0) * (T - t_event)) @ x
    return x[0] * R.NU_SIGMA_F / k0


@pytest.mark.parametrize("scheme,first", [("bdf2", R.STEP), ("crank-nicolson", 0.0)])
def test_restart_keeps_second_order_across_an_event(scheme, first):
    base = R._one_group()
    one, two = R._one_group(first), R._one_group(R.STEP if first == 0.0 else -0.0002)
    problem = R._event_problem(base, one, two, 0.5 * T)
    reference = _two_segment_reference(base, one, two, 0.5 * T)
    errors = {restart: [abs(_march(problem, [T / n] * n, scheme, n // 2 if restart else None)
                            / reference - 1.0) for n in (80, 160, 320)]
              for restart in (True, False)}
    assert _order(errors[True]) >= 1.9, errors
    assert _order(errors[False]) < 1.1, errors          # broken: no restart
    if scheme == "bdf2":                                # = the diffusion transient's
        np.testing.assert_allclose(errors[True], (3.74e-5, 8.63e-6, 2.07e-6), rtol=5e-3)
    # both restart conventions are the diffusion transient's (theta: F^n
    # re-seeded from the post-event operator)
    diffusion = R._solve(problem, dt=T / 80, time_scheme=scheme, bdf_restart_times=[0.5 * T])
    np.testing.assert_allclose(_march(problem, [T / 80] * 80, scheme, 40),
                               diffusion.power[-1], rtol=0, atol=LOOP_ATOL)


def _het_event_power(n, scheme, reseed=None, monkeypatch=None):
    """SP3 on the heterogeneous core, the fuel's thermal absorption jumping at
    T/2 (an event: restart there)."""
    grid, _ = _het_ramp()
    mmap = np.ones(grid.shape, dtype=np.int32)
    mmap[0:4, :, 0:4] = 0
    cold = Material(name="fuel", sigma_a=[0.010, 0.08], **_HET_KW)
    hot = Material(name="hot", sigma_a=[0.010, 0.0795], **_HET_KW)

    def at(t):
        return [cold if t <= 0.5 * _HET_T + 1e-12 else hot, _HET_REFL], mmap
    return _spn("sp3", at, _HET_KIN, grid,
                [("reflective", "vacuum"), "reflective", ("reflective", "vacuum")]).solve(
        **_typed(t_end=_HET_T, dt=_HET_T / n, tol_step=1e-12, time_scheme=scheme,
        steady_kwargs=STEADY, bdf_restart_times=[0.5 * _HET_T])).power[-1]


def test_theta_reseed_on_the_moment_state(monkeypatch):
    """The re-seed on a heterogeneous SP3 core (reference BDF2 at T/640):
    CN 3.10e-5, 7.29e-6 at T/80, T/160 (order 2.09). Broken, Psi = U (no
    increment): order 1.01."""
    reference = _het_event_power(640, "bdf2")
    errors = [abs(_het_event_power(n, "crank-nicolson") / reference - 1.0) for n in (80, 160)]
    assert np.log2(errors[0] / errors[1]) > 1.9, errors
    monkeypatch.setattr(SDPNTransientStepper, "_reseed_theta",
                        lambda self, dt: self._scheme.start([u.copy() for u in self._U]))
    broken = [abs(_het_event_power(n, "crank-nicolson") / reference - 1.0) for n in (80, 160)]
    assert np.log2(broken[0] / broken[1]) < 1.2, broken


def test_restart_through_bdf_restart_times_equals_the_stepper():
    base = R._one_group()
    problem = R._event_problem(base, R._one_group(R.STEP), R._one_group(-0.0002), 0.5 * T)
    solved = _solve("sp1", problem, T / 80, "bdf2", bdf_restart_times=[0.5 * T])
    np.testing.assert_allclose(solved.power[-1], _march(problem, [T / 80] * 80, "bdf2", 40),
                               **SAME)


def test_theta_rescales_its_carried_half_to_a_new_width(monkeypatch):
    pattern = np.array([1.0, 1.6, 0.7, 1.3])

    def errors():
        out = []
        for k in (2, 4, 8):
            widths = np.tile(pattern / pattern.sum() * T / (10 * k), 10 * k)
            out.append(abs(_march(R._ramp_problem(), widths, "crank-nicolson")
                           / R.RAMP_REFERENCE - 1.0))
        return out

    good = errors()
    assert _order(good) == pytest.approx(2.0, abs=0.05)

    def no_rescale(self, step, dt):                     # broken: width ignored
        self._last = None
        self._dt = float(dt)

    monkeypatch.setattr(ThetaMethod, "prepare_step", no_rescale)
    assert _order(errors()) < 1.1


# ------------------------------------------------- graded start, model API
def test_graded_bdf3_start_reaches_third_order():
    errors = [abs(_solve("sp1", R._ramp_problem(), T / n, "bdf3", bdf_startup="graded")
                  .power[-1] / R.RAMP_REFERENCE - 1.0) for n in (20, 40, 80)]
    uniform = [abs(_solve("sp1", R._ramp_problem(), T / n, "bdf3").power[-1]
                   / R.RAMP_REFERENCE - 1.0) for n in (20, 40, 80)]
    assert _order(errors) > 2.7, errors
    assert _order(uniform) < 2.3, uniform               # the fixed-step order cap


def test_model_transient_takes_schemes_events_and_widths():
    fuel = R._one_group()
    model = Model.from_grid(R.GRID, fuel, bc="reflective", kinetics=R.KIN)
    hot = R._one_group(R.STEP)
    kw = dict(materials_at=lambda t: {"1g": hot} if t > 0.05 else {}, device=DEVICE,
              tol_step=1e-12, steady_kwargs=STEADY)
    result = model.transient(0.1, 0.01, method="sp3", event_times=[0.05],
                             time=TimeControl(scheme="crank-nicolson"), **kw)
    raw = _spn("sp3", lambda t: ([hot] if t > 0.05 else [fuel], None)).solve(
        **_typed(t_end=0.1, dt=0.01, tol_step=1e-12, time_scheme="crank-nicolson",
        steady_kwargs=STEADY, bdf_restart_times=[0.05]))
    # the event splits the schedule into a list of widths (np.diff of the step ends):
    # the same steps up to the last bit of the step times. That bit moves P(T)
    # by 1.84e-12 on some x86 nodes (cn002, cn010; 0 on cn020, the old tree
    # alike: 2026-12-10), so 1e-12 held on one node type only.
    rtol = 1e-11 if DEVICE == "cpu" else 1e-9
    np.testing.assert_allclose(result.power, raw.power, rtol=rtol, atol=0)
    # broken on purpose: without the event (no restart, so Crank-Nicolson
    # carries F^n across the cross-section jump) the run misses by far more
    no_event = model.transient(0.1, 0.01, method="sp3",
                               time=TimeControl(scheme="crank-nicolson"), **kw)
    assert np.max(np.abs(np.asarray(no_event.power) / np.asarray(raw.power) - 1)) > 100 * rtol
    widths = model.transient(0.1, [0.02, 0.03, 0.05], method="sp3",
                             time=TimeControl(scheme="bdf2"), **kw)
    np.testing.assert_allclose(widths.raw.times, [0.0, 0.02, 0.05, 0.1])


# ------------------------------------------------------------------------- S_N
SLAB = Grid(shape=(20, 1, 1), size=(500.0, 1e5, 1.0))
SN_KIN = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
T_SN = 0.1


def _sn(n, scheme, widths=None, restart=None, problem=None):
    """Power at T_SN on the slab of test_sn_bdf3_runs_to_completion. tol_step
    1e-7: the S_N inner solves stall near 6e-10 here, and the time errors
    measured are 5e-6 and larger."""
    solver = TransientSNSolver(SLAB, problem or R._ramp_problem(), SN_KIN, n_polar=2, n_azi=4,
                               device=DEVICE,
                               acceleration="dsa")
    return solver.solve(**_typed(t_end=T_SN, dt=widths if widths is not None else T_SN / n,
                        time_scheme=scheme, tol_step=1e-7,
                        bdf_restart_times=restart)).power[-1]


def test_sn_crank_nicolson_with_delayed_neutrons_is_second_order():
    reference = _sn(160, "crank-nicolson")
    errors = [abs(_sn(n, "crank-nicolson") / reference - 1.0) for n in (5, 10, 20)]
    assert _order(errors) > 1.8, errors


@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson"])
def test_sn_variable_widths_keep_second_order(scheme):
    pattern = np.array([1.0, 1.6, 0.7, 1.3])
    reference = _sn(160, "crank-nicolson")
    errors = [abs(_sn(None, scheme, widths=np.tile(pattern / pattern.sum() * T_SN / k, k))
                  / reference - 1.0) for k in (4, 8, 16)]
    assert _order(errors) > 1.8, errors


def _tri_reseed_power(n, scheme):
    """The leaky tri SCB core of test_transient_tri_sn_levels (2 groups): fuel
    nu Sigma_f ramping up from t = 0 (continuous: CN stays second order
    before the event; the flux rises at it), at T/2 the absorber's Sigma_t up
    30 % (an event: restart there)."""
    import test_transient_tri_sn_levels as TS
    from garnet.tri_sn import TriSNTransportSolver
    t_end, t_event = 0.02, 0.01
    hot = TS._mat("abs2", [0.78, 3.9], [[0.45, 0.05], [0.0, 1.5]],
                  [[0.10, 0.01], [0.0, 0.2]], [0.0, 0.0], chi=(0.0, 0.0))
    cache = {}

    def problem(t):
        key = round(max(float(t), 0.0), 14)
        if key not in cache:
            fuel = TS._mat(f"fuel{key}", [0.5, 1.2], TS.FUEL_S0, TS.FUEL_S1,
                           [0.008, 0.20 * (1.0 + 0.004 * key / t_end)])
            cache[key] = ([fuel, TS.REFL, TS.ABS if key <= t_event + 1e-12 else hot],
                          TS.MMAP)
        return cache[key]
    return TransientSNSolver(TS.GRID, problem, TS.KIN, bc="vacuum",
                             engine_cls=TriSNTransportSolver, n_polar=2, n_azi=8,
                             scheme="scb", engine="levels", device=DEVICE).solve(
        t_end, t_end / n, **_typed(tol_step=1e-11, steady_kwargs=TS.STEADY, time_scheme=scheme,
        bdf_restart_times=[t_event])).power[-1]


def test_sn_theta_reseed_across_an_event(monkeypatch):
    """S_N CN re-seeded at an event from per-ordinate rates (the last step's
    identity plus the local-term jump; no streaming apply): 2.23e-3, 4.69e-4,
    1.07e-4 at T/10, T/20, T/40 (orders 2.25, 2.13; reference BDF2 at T/320).
    Broken: Psi = psi (no increment) order 1.05; the left-limit rate dropped
    (angular and scalar) the error no longer converges (-0.46, 0.70). The
    exact d(Sigma_t) psi_m against d(Sigma_t) phi is below the time error
    here (identical to 3 digits)."""
    from garnet.sn_stepper import SNTransientStepper
    reference = _tri_reseed_power(160, "bdf2")
    errors = [abs(_tri_reseed_power(n, "crank-nicolson") / reference - 1.0) for n in (10, 20, 40)]
    assert _order(errors) > 1.9, errors
    real = SNTransientStepper._reseed_theta

    def no_left_limit(self, eng, before, dt):
        saved = self._rate_end_psi, self._rate_end
        self._rate_end_psi, self._rate_end = None, [0.0] * self.G
        try:
            real(self, eng, before, dt)
        finally:
            self._rate_end_psi, self._rate_end = saved

    monkeypatch.setattr(SNTransientStepper, "_reseed_theta", no_left_limit)
    broken = [abs(_tri_reseed_power(n, "crank-nicolson") / reference - 1.0) for n in (10, 20, 40)]
    assert _order(broken) < 1.2, broken


# ------------------------------------------------------------- adaptive BDF (T3)
_ADAPTIVE_DIFFUSION = dict(dt=1e-3, step_solver="monolithic", multigroup_kwargs={"rtol": 1e-13})


def _adaptive_spn(name, problem_at, scheme, adaptive, kinetics=R.KIN, **kw):
    return _spn(name, problem_at, kinetics).solve(
        **_typed(t_end=T, dt=1e-3, tol_step=1e-12, time_scheme=scheme, adaptive_bdf=adaptive,
        steady_kwargs=STEADY, **kw))


@pytest.mark.parametrize("scheme,adaptive", [
    ("bdf2", {"rtol": 1e-4}), ("bdf3", {"rtol": 1e-4}),
    ("bdf3", {"rtol": 1e-4, "automatic_order": True})])
def test_sp1_adaptive_takes_the_diffusion_loops_steps(scheme, adaptive):
    """SP1 on garnet.time_march.adaptive_march and diffusion on its own loop:
    the same accepted steps (60 / 39 / 38), rejections (3 / 2 / 3) and
    orders; widths to 8e-10, P(T) to 4e-12."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    diffusion = R._solve(step, time_scheme=scheme, adaptive_bdf=adaptive, **_ADAPTIVE_DIFFUSION)
    sp1 = _adaptive_spn("sp1", step, scheme, adaptive)
    assert sp1.rejected_steps == diffusion.rejected_steps
    assert list(sp1.time_orders) == list(diffusion.time_orders)
    # absolute: the last step is cut to end on T and absorbs the 8e-10 the
    # step times have drifted
    np.testing.assert_allclose(sp1.step_widths, diffusion.step_widths, rtol=0, atol=2e-9)
    assert sp1.power[-1] == pytest.approx(diffusion.power[-1], abs=LOOP_ATOL)


def test_adaptive_sp3_sdp3_match_exact_kinetics():
    """Bounds of the diffusion test (adaptive BDF2 at rtol 1e-4): 9.0e-5 at
    T, 1.8e-4 over the trajectory."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    for name in ("sp3", "sdp3"):
        result = _adaptive_spn(name, step, "bdf2", {"rtol": 1e-4})
        reference = R._step_reference(R._one_group(), R._one_group(R.STEP), R.KIN, result.times)
        error = np.abs(np.asarray(result.power) / reference - 1.0)
        assert error[-1] < 2e-4 and error.max() < 4e-4, (name, error[-1], error.max())


def test_adaptive_restart_at_an_event_equals_the_diffusion_loop():
    """145 steps, the same orders, P(T) to 7e-14; a step ends on the event."""
    event = R._event_problem(R._one_group(), R._one_group(R.STEP), R._one_group(-0.0002),
                             0.5 * T)
    diffusion = R._solve(event, time_scheme="bdf2", adaptive_bdf={"rtol": 1e-4},
                         bdf_restart_times=[0.5 * T], **_ADAPTIVE_DIFFUSION)
    sp1 = _adaptive_spn("sp1", event, "bdf2", {"rtol": 1e-4}, bdf_restart_times=[0.5 * T])
    assert list(sp1.time_orders) == list(diffusion.time_orders)
    assert sp1.power[-1] == pytest.approx(diffusion.power[-1], abs=LOOP_ATOL)
    assert np.any(sp1.times == 0.5 * T)


def _zero_startup_rates(monkeypatch, cls):
    real = cls.startup_rates

    def constant_predictor(self, h):                    # broken: no startup rates
        rates, source = real(self, h)
        return [0.0 * r for r in rates], source

    monkeypatch.setattr(cls, "startup_rates", constant_predictor)


def _first_local_error(name, width):
    kw = dict(t_end=width, dt=width, time_scheme="bdf2",
              adaptive_bdf={"rtol": 1.0, "max_dt": width})
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    if name == "sn":
        return TransientSNSolver(SLAB, step, R.KIN, n_polar=2, n_azi=4, acceleration="dsa",
                                 device=DEVICE).solve(**_typed(tol_step=1e-7, **kw)).local_errors[0]
    return _spn(name, step).solve(**_typed(tol_step=1e-12, steady_kwargs=STEADY, **kw)).local_errors[0]


@pytest.mark.parametrize("name", ["sp3", "sn"])
def test_startup_defect_is_second_order(name, monkeypatch):
    """The explicit-Euler startup predictor from the right-limit rates
    (S_N: the left-limit rate plus the local terms of the material jump, no
    streaming needed): halving the first width quarters the first local
    error, 2.19e-3, 5.72e-4, 1.47e-4 (1.97; S_N 1.98). Broken, the rates
    zeroed (a constant predictor): 4.8e-2, 2.5e-2, 1.3e-2 (0.97)."""
    errors = [_first_local_error(name, w) for w in (2e-3, 1e-3, 5e-4)]
    assert _order(errors) == pytest.approx(2.0, abs=0.15), errors
    from garnet.sn_stepper import SNTransientStepper
    _zero_startup_rates(monkeypatch, SNTransientStepper if name == "sn" else SDPNTransientStepper)
    broken = [_first_local_error(name, w) for w in (2e-3, 1e-3, 5e-4)]
    assert _order(broken) < 1.2, broken


def test_fast_neutron_step_is_resolved_not_rejected_to_min_dt(monkeypatch):
    """Audit H12 for SP3: 53 steps, 13 rejections, P(T) error 3.7e-5 -- the
    diffusion transient's numbers. Broken (constant startup predictor):
    'adaptive BDF error 2.5e+01 exceeds one at min_dt=1e-07 s', the audit's
    original failure."""
    fast = Kinetics(velocities=[2.2e9], beta=R.BETA, decay=R.LAM)
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    result = _adaptive_spn("sp3", step, "bdf2", {}, kinetics=fast)
    reference = R._step_reference(R._one_group(), R._one_group(R.STEP), fast, [T])[0]
    assert result.power[-1] == pytest.approx(reference, rel=1e-3)
    assert result.step_widths[0] < 1e-6 and len(result.step_widths) < 100
    _zero_startup_rates(monkeypatch, SDPNTransientStepper)
    with pytest.raises(RuntimeError, match="min_dt"):
        _adaptive_spn("sp3", step, "bdf2", {}, kinetics=fast)


def test_sn_adaptive_bdf_follows_its_tolerance():
    """Slab, 0.54 $ step, six families, against fixed BDF2 at T/400: rtol 1e-3
    7.3e-4 (21 steps), rtol 1e-4 1.7e-4 (43 steps, 3 rejected)."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))

    def solve(**kw):
        return TransientSNSolver(SLAB, step, R.KIN, n_polar=2, n_azi=4, acceleration="dsa",
                                 device=DEVICE).solve(
            **_typed(t_end=T_SN, time_scheme="bdf2", tol_step=1e-7, **kw))

    reference = solve(dt=T_SN / 400).power[-1]
    loose = solve(dt=1e-3, adaptive_bdf={"rtol": 1e-3})
    tight = solve(dt=1e-3, adaptive_bdf={"rtol": 1e-4})
    errors = [abs(r.power[-1] / reference - 1.0) for r in (loose, tight)]
    assert errors[1] < 3e-4 and errors[0] > 2 * errors[1], errors
    assert len(tight.step_widths) > len(loose.step_widths)
    assert tight.times[-1] == T_SN


@pytest.mark.parametrize("name", ["diffusion", "sp3", "sn"])
def test_adaptive_on_step_sees_only_accepted_steps(name):
    """on_step is the accepted-step commit hook: on garnet.time_march's
    adaptive march it sees every accepted step once, in order, with its
    power, and never a trial the controller rejects (the diffusion loop's
    contract). Found by test_exponential_twigl after diffusion moved onto
    the driver (2026-12-10): 540 calls for the adaptive-BE run's accepted
    steps plus its rejected trials. The transport methods call it at t = 0
    too (diffusion does not), so only t > 0 is compared."""
    from garnet.transient import TransientSolver
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    seen = []

    def on_step(t, flux, power):
        seen.append((float(t), float(power)))

    if name == "diffusion":
        result = TransientSolver(R.GRID, step, R.KIN, bc="reflective", device=DEVICE,
                                 on_step=on_step).solve(
            t_end=T, tol_step=1e-12, time_scheme="bdf2", adaptive_bdf={"rtol": 1e-4},
            **_ADAPTIVE_DIFFUSION)
    elif name == "sp3":
        result = TransientSPNSolver(R.GRID, step, R.KIN, order=1, bc="reflective",
                                    device=DEVICE, on_step=on_step).solve(
            **_typed(t_end=T, dt=1e-3, tol_step=1e-12, time_scheme="bdf2",
            adaptive_bdf={"rtol": 1e-4}, steady_kwargs=STEADY))
    else:
        result = TransientSNSolver(SLAB, step, R.KIN, n_polar=2, n_azi=4, acceleration="dsa",
                                   device=DEVICE, on_step=on_step).solve(
            **_typed(t_end=T_SN, dt=1e-3, time_scheme="bdf2", tol_step=1e-7,
            adaptive_bdf={"rtol": 1e-4}))
    assert result.rejected_steps > 0          # the case exercises rejection
    accepted = [(t, p) for t, p in seen if t > 0.0]
    assert [t for t, _ in accepted] == [float(t) for t in result.times[1:]]
    assert [p for _, p in accepted] == [float(p) for p in result.power[1:]]


# ------------------------------------------- typed time controls (T7, 2026-12-11)
def test_typed_time_equals_the_loose_keywords_which_are_deprecated_on_transport():
    """time=TimeControl(...) on a transient solve() is the loose keywords'
    run bit for bit. On the transport solvers the loose keywords warn
    (deprecated); on the diffusion transient they stay (its reference layer).
    Both at once are refused."""
    from garnet.transient import TransientSolver
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    kw = dict(t_end=T, dt=T / 20, tol_step=1e-12, steady_kwargs=STEADY)
    typed = _spn("sp3", step).solve(time=TimeControl(scheme="bdf2"), **kw)
    with pytest.deprecated_call(match="time_scheme="):
        loose = _spn("sp3", step).solve(time_scheme="bdf2", **kw)
    np.testing.assert_array_equal(typed.power, loose.power)
    with pytest.raises(TypeError, match="not both"):
        _spn("sp3", step).solve(time=TimeControl(scheme="bdf2"), time_scheme="bdf2", **kw)
    diffusion = dict(t_end=T, dt=T / 20, tol_step=1e-12)
    a = TransientSolver(R.GRID, step, R.KIN, bc="reflective", device="cpu").solve(
        time=TimeControl(scheme="bdf2"), **diffusion)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        b = TransientSolver(R.GRID, step, R.KIN, bc="reflective", device="cpu").solve(
            time_scheme="bdf2", **diffusion)
    np.testing.assert_array_equal(a.power, b.power)


_RECORD_CASES = {
    "bdf2": (TimeControl(scheme="bdf2"), None),
    "bdf2-event": (TimeControl(scheme="bdf2"), [T / 2]),
    "adaptive-bdf2": (TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-4)), None),
}
_RECORD_METHODS = {"diffusion": {}, "sp3": {}, "sdp1": {},
                   "sn": dict(transport=SN(n_polar=2, n_azi=4))}


@pytest.mark.parametrize("method", sorted(_RECORD_METHODS))
@pytest.mark.parametrize("case", sorted(_RECORD_CASES))
def test_every_method_reports_the_same_per_step_record(method, case):
    """Every method's result carries the same record (T7, 2026-12-11): the
    scheme's name, one order, one width and one iteration count per accepted
    step, the widths summing to t_end -- through transient() and, at fixed
    steps, through a stepper's result(). Before, a transport result said
    "backward-euler" for any scheme and, from a stepper, left orders and
    widths empty."""
    time, events = _RECORD_CASES[case]
    model = (Model(size=(40.0, 40.0), cells=(8, 8)).fill(R._one_group())
             .set_boundary("reflective").set_kinetics(R.KIN))
    hot = R._one_group(R.STEP)

    def materials_at(t):
        return {hot.name: hot} if t > 0 else {}

    kw = dict(method=method, time=time, materials_at=materials_at, device="cpu",
              tol_step=1e-10, **_RECORD_METHODS[method])
    result = model.transient(T, T / 10, event_times=events, **kw).raw
    n = len(result.times) - 1
    assert result.time_scheme == "bdf2"
    assert len(result.time_orders) == len(result.step_widths) == len(result.step_iterations) == n
    assert sum(result.step_widths) == pytest.approx(T, rel=1e-12)
    if case == "bdf2":
        stepper = model.stepper(T, T / 10, **kw)
        for _ in range(10):
            stepper.advance(T / 10)
        record = stepper.result()
        assert record.time_scheme == "bdf2"
        assert len(record.time_orders) == len(record.step_widths) == 10
        assert sum(record.step_widths) == pytest.approx(T, rel=1e-12)
