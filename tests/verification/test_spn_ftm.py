"""The FTM schemes and adaptive FTM for SP_N/SDP_N (2026-12-29).

SP1 through the moment stepper is the diffusion step, so the diffusion
transient (its own implementation of the family) is the reference; SP3 and
SDP1 are checked by their order in time, across a jump of the cross sections.
Two groups, two delayed families, a reflected 2-D core.
"""

import numpy as np
import pytest

from garnet import (AdaptiveFTM, FTM, Grid, Kinetics, Material, Model, TimeControl,
                    Unsupported)
from garnet.spn_stepper import SDPNTransientStepper
from garnet.timescheme import ExponentialTheta, FrequencyTransform
from garnet.transient import TransientSDPNSolver, TransientSolver, TransientSPNSolver

FUEL = Material(name="fuel", diffusion=[1.5, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.006, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0],
                total=[1 / 4.5, 1 / 1.2])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.04], [0.0, 0.0]], chi=[1.0, 0.0],
                total=[1 / 3.9, 1 / 0.9])
HOT = FUEL.replace(sigma_a=[0.010, 0.080 * 0.998], nu_sigma_f=[0.006 * 1.002, 0.135 * 1.002])
KIN = Kinetics(velocities=[2.0e4, 5.0e3], beta=[0.0025, 0.0040], decay=[0.08, 1.2],
               chi_delayed=[1.0, 0.0])
GRID, LAYOUT = Grid((6, 5, 1), (10.0, 10.0, 1.0)), np.ones((6, 5, 1), int)
LAYOUT[:4, :3] = 0
BC = (("reflective", "vacuum"), ("reflective", "vacuum"), "reflective")
EVENT = 0.04
SCHEMES = ("ftm", "ftm2", "ftm-bdf2")
METHODS = {"diffusion": (TransientSolver, {}), "sp1": (TransientSPNSolver, dict(order=0)),
           "sp3": (TransientSPNSolver, dict(order=1)), "sdp1": (TransientSDPNSolver, dict(order=1))}
pytestmark = pytest.mark.filterwarnings("ignore:.*is deprecated; use :DeprecationWarning")


def _ramp(t):
    return [FUEL.replace(sigma_a=[0.010, 0.080 * (1 - 0.004 * np.sin(7.0 * t))]), REFL], LAYOUT


def _jump(t):
    return [FUEL if t <= EVENT * (1 + 1e-12) else HOT, REFL], LAYOUT


def _solve(method, problem, t_end, dt, step_solver="monolithic", **kw):
    cls, order = METHODS[method]
    if step_solver == "monolithic":
        kw["multigroup_kwargs"] = dict(rtol=1e-11)
    return cls(GRID, problem, KIN, bc=BC, device="cpu", **order).solve(
        t_end, dt, tol_step=1e-9, step_solver=step_solver,
        steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11), **kw)


def _apart(a, b):
    return float(np.max(np.abs(a.power / b.power - 1)))


@pytest.mark.parametrize("step_solver, tol", [("monolithic", 1e-10), ("fixed-point", 2e-9)])
@pytest.mark.parametrize("iterations", [0, 4])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_sp1_is_the_diffusion_step(scheme, iterations, step_solver, tol):
    kw = dict(time_scheme=scheme, ftm_kwargs=dict(frequency_iterations=iterations))
    a = _solve("diffusion", _ramp, 0.1, 0.01, **kw)
    b = _solve("sp1", _ramp, 0.1, 0.01, step_solver, **kw)
    assert a.power[-1] > 1.02 and np.max(np.abs(a.step_frequencies)) > 0.1
    assert _apart(b, a) < tol
    np.testing.assert_allclose(b.flux, a.flux * (b.power[-1] / a.power[-1]), rtol=50 * tol)
    np.testing.assert_allclose(b.precursors, a.precursors, rtol=tol, atol=1e-14)
    for name in ("time_orders", "step_frequency_refinements", "ftm_fallback_reasons",
                 "step_precursor_productions"):
        assert getattr(b, name) == getattr(a, name), name
    if iterations:
        assert max(b.step_frequency_refinements) > 0
    np.testing.assert_allclose(b.step_source_weights, a.step_source_weights, rtol=1e-6)


def test_broken_the_history_multiplier_and_the_population(monkeypatch):
    """The carried history at a0 in place of its own factor; the population
    without 1/v."""
    a = _solve("diffusion", _ramp, 0.1, 0.01, time_scheme="ftm")
    with monkeypatch.context() as m:
        m.setattr(FrequencyTransform, "history_factor", FrequencyTransform.a0)
        assert _apart(_solve("sp1", _ramp, 0.1, 0.01, time_scheme="ftm"), a) > 1e-5
    monkeypatch.setattr(SDPNTransientStepper, "population", lambda self: self._total_power(
        sum(self._phi0_of(u) for u in self._U)))
    b = _solve("sp1", _ramp, 0.1, 0.01, time_scheme="ftm")
    assert _apart(b, a) > 1e-9
    assert np.max(np.abs(np.subtract(a.step_frequencies, b.step_frequencies))) > 1e-6


@pytest.fixture(scope="module")
def reference():
    values = {}

    def get(method):
        if method not in values:
            a, b = (_solve(method, _jump, 0.08, 0.08 / n, time_scheme="crank-nicolson",
                           bdf_restart_times=[EVENT]).power[-1] for n in (128, 256))
            values[method] = b + (b - a) / 3
        return values[method]
    return get


@pytest.mark.parametrize("method", ["sp3", "sdp1"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_order_across_a_jump(scheme, method, reference):
    e = [abs(_solve(method, _jump, 0.08, 0.08 / n, time_scheme=scheme,
                    bdf_restart_times=[EVENT]).power[-1] / reference(method) - 1)
         for n in (16, 32)]
    print(method, scheme, e)
    if scheme == "ftm":
        assert 1.7 < e[0] / e[1] < 2.3
    else:
        assert e[0] / e[1] > 3.7 and e[1] < 1e-5


@pytest.mark.parametrize("method", ["diffusion", "sp3"])
def test_ftm2_seeds_the_right_side_of_a_jump(method, reference, monkeypatch):
    """Broken: the derivative and the production of the left side kept (the
    diffusion step's own until 2026-12-29)."""
    def error():
        return abs(_solve(method, _jump, 0.08, 0.08 / 32, time_scheme="ftm2",
                          bdf_restart_times=[EVENT]).power[-1] / reference(method) - 1)
    good = error()
    seed, count = ExponentialTheta.seed_derivative, []

    def left_side(self, derivative, beta):
        # the call after the event: the accepted state is an equilibrium, so
        # its left-side derivative is zero
        count.append(1)
        seed(self, [0.0 * d for d in derivative], beta)
    monkeypatch.setattr(ExponentialTheta, "seed_derivative", left_side)
    broken = error()
    print(method, good, broken)
    assert count and good < 2e-6 and broken > 20 * good


CONTROL = dict(rtol=2e-4, max_dt=0.02)


@pytest.mark.parametrize("scheme, estimator", [("ftm2", "step-doubling"),
                                               ("ftm-bdf2", "step-doubling"),
                                               ("ftm-bdf2", "history")])
def test_adaptive_ftm_takes_the_diffusion_steps(scheme, estimator):
    kw = dict(time_scheme=scheme, adaptive_ftm=dict(CONTROL, estimator=estimator),
              bdf_restart_times=[EVENT])
    a = _solve("diffusion", _jump, 0.2, 0.02, **kw)
    b = _solve("sp1", _jump, 0.2, 0.02, **kw)
    assert a.rejected_steps == b.rejected_steps > 0 and len(a.times) == len(b.times)
    np.testing.assert_allclose(b.times, a.times, rtol=1e-5)
    np.testing.assert_allclose(b.power, a.power, rtol=1e-7)
    assert len(b.step_frequencies) == len(b.time_orders) == len(b.times) - 1


@pytest.mark.parametrize("step_solver", ["monolithic", "fixed-point"])
def test_adaptive_ftm_converges_with_its_tolerance(step_solver, reference):
    errors = []
    for rtol in (1e-3, 1e-5):
        r = _solve("sp3", _jump, 0.08, 0.02, step_solver, time_scheme="ftm-bdf2",
                   adaptive_ftm=dict(rtol=rtol), bdf_restart_times=[EVENT])
        errors.append(abs(r.power[-1] / reference("sp3") - 1))
    print(step_solver, errors)
    assert errors[1] < 1e-5 and errors[1] < 0.2 * errors[0]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rollback_repeats_the_step_bit_for_bit(scheme):
    def stepper():
        s = SDPNTransientStepper(
            TransientSPNSolver(GRID, _jump, KIN, bc=BC, device="cpu", order=1),
            time_scheme=scheme, step_solver="monolithic", ftm_kwargs=dict(frequency_iterations=2),
            tol_step=1e-9)
        s.initialize(0.01)
        return s
    plain, rolled = stepper(), stepper()
    for i in range(8):
        for s in (plain, rolled):
            if i == 4:
                s.restart()
        if i in (3, 4, 6):
            snapshot = rolled.save_state()
            rolled.advance(0.004)
            rolled.advance(0.01)
            rolled.restore_state(snapshot)
        plain.advance(0.01)
        rolled.advance(0.01)
    assert plain.result().power.tolist() == rolled.result().power.tolist()
    assert plain.result().step_frequencies == rolled.result().step_frequencies


def _model():
    model = Model(size=(60.0, 50.0), cells=(6, 5)).fill(REFL).add_box(FUEL, x=(0, 40), y=(0, 30))
    return model.set_boundary(x=("reflective", "vacuum"),
                              y=("reflective", "vacuum")).set_kinetics(KIN)


def _heated(t):
    return {"fuel": HOT if t > EVENT * (1 + 1e-12) else FUEL}


def test_the_model_routes_the_family():
    model, times = _model(), dict(t_end=0.08, dt=0.01, event_times=[EVENT], device="cpu",
                                  materials_at=_heated)
    for time in (TimeControl(scheme="ftm2", ftm=FTM(frequency_iterations=2)),
                 TimeControl(scheme="ftm-bdf2", adaptive=AdaptiveFTM(rtol=1e-3)),
                 TimeControl(adaptive=AdaptiveFTM(rtol=1e-3))):
        a = model.transient(method="diffusion", time=time, **times).raw
        b = model.transient(method="sp1", time=time, **times).raw
        assert a.time_scheme == b.time_scheme and a.time_scheme.startswith("ftm")
        np.testing.assert_allclose(b.power[-1], a.power[-1], rtol=1e-5)
        with pytest.raises(Unsupported, match="FTM"):
            model.transient(method="sn", time=time, **times)
    # a stepper's adaptive windows end where the adaptive march stops
    st = model.stepper(t_end=0.08, dt=0.04, method="sp3", device="cpu", materials_at=_heated,
                       time=TimeControl(adaptive=AdaptiveFTM(rtol=1e-3)))
    while st.time < 0.08 * (1 - 1e-12):
        st.advance(0.04)
    whole = model.transient(method="sp3", time=TimeControl(adaptive=AdaptiveFTM(rtol=1e-3)),
                            **dict(times, dt=0.04)).raw
    np.testing.assert_allclose(st.result().power, whole.power, rtol=1e-12)


def test_refusals():
    with pytest.raises(ValueError, match="ftm2 or ftm-bdf2"):
        _solve("sp3", _ramp, 0.02, 0.01, time_scheme="ftm", adaptive_ftm={})
    with pytest.raises(ValueError, match="not both"):
        _solve("sp3", _ramp, 0.02, 0.01, time_scheme="ftm2", adaptive_ftm={}, adaptive_bdf={})
    solver = TransientSPNSolver(GRID, _ramp, KIN, bc=BC, device="cpu", order=1)
    solver.precursor_flow = object()
    with pytest.raises(Unsupported, match="FTM"):
        SDPNTransientStepper(solver, time_scheme="ftm2")


def test_cells_outside_the_core_do_not_count_in_the_adaptive_error():
    """The flux outside a core is round-off (1e-13) and changes by 15 % from
    trial to trial: counted, it gave an error of 13 for a steady state and
    adaptive FTM stopped at its narrowest step on every triangular core."""
    from garnet.spn_stepper import SDPNTransientStepper

    class Solver:
        active = np.array([[True, False], [True, True]])
        dtype = np.float64

    stepper = object.__new__(SDPNTransientStepper)
    stepper.solver, stepper.xp = Solver(), np
    stepper._vol_w = None
    np.testing.assert_array_equal(stepper.error_weights(), [[1.0, 0.0], [1.0, 1.0]])
    stepper._vol_w = np.array([[2.0, 3.0], [4.0, 5.0]])
    np.testing.assert_array_equal(stepper.error_weights(), [[2.0, 0.0], [4.0, 5.0]])
