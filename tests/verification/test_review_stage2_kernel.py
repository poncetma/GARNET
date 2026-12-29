"""Refactor Stage 2 (one transient step kernel, 2026-12-16): regression tests.

Design and golden capture: results/code-review-2026-12-15/stage2/
(DESIGN.md, golden.py). Covered here:

* ProblemState / normalize_problem (garnet/problem_state.py): the one rule
  set for what problem_at returns; at the model level a two-array at= takes
  the model's volume blend for every method (S_N and 2D/1D ran a drum core
  without its absorber before: k0 1.3 % off on the toy lattice), and a
  five-entry at= with bcf None runs.
* The SP_N/SDP_N stepper on the shared FixedPointDriver
  (garnet/_step_kernel.py) with the S_N loop's safeguards: Anderson's
  restart on a growing source change, and with anderson_depth 1 the
  rebalance relaxation (and the 2-cycle switch).
* rb-0 (2026-12-26): a step whose fixed point converges to a non-positive
  fission source (a prompt-supercritical step too wide for backward Euler)
  is refused (StepNotConverged) instead of returning a negative power.
* rb-1 (2026-12-26): the SP_N/SDP_N default (rebalance=None) rebalances
  every step, moving fuel or not, and falls back to the plain step where
  the rebalance does not apply (rebalance_fallbacks).
* Per-family delayed spectra in the S_N and 2D/1D transients (refused
  before 2026-12-16): every spectrum through the shared StepSource; the
  per-family projection keeps float32 fields float32.

Each test records the deliberate break that made it fail (CPU, 2026-12-16).
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import garnet.model as model_module
from garnet import (SN, SN2D1D, HexLattice, Kinetics, Material, Model, ProblemState,
                    Unsupported)
from garnet._step_kernel import FixedPointDriver
from garnet.problem_state import normalize_problem
from garnet.transient import StepNotConverged

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
HOT = FUEL.replace(sigma_a=[0.01, 0.0805])
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
ABSORBER = Material(name="absorber", diffusion=[1.0, 0.3], sigma_a=[0.02, 0.5],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
T_END, DT, T_EVENT = 0.01, 0.005, 0.005
TRANSPORT = {"sn": SN(n_polar=1, n_azi=4), "sn-2d1d": SN2D1D(n_polar=1, n_azi=4)}


@functools.lru_cache(maxsize=None)
def _drum_core(three_d):
    """The capability sweep's drum lattice: a 7-hex fuel disk, one drum at
    (2, -1) with an absorber arc (a per-cell volume blend)."""
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    lattice.set_drum((2, -1), REFL, ABSORBER, 2.0, 4.0, 120.0, angle_deg=0.0)
    if three_d:
        lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN)
    return lattice.build()


def _at(core, entries, bcf=None):
    """An at= returning ``entries`` entries (2: materials and map; 4: the
    core's blend; 5: the blend and ``bcf``), the fuel hot after T_EVENT."""
    geometry = core._coupling_geometry()
    base = list(core.materials)
    hot = [HOT if m.name == "fuel" else m for m in base]
    blend = (geometry["mix_material"], geometry["mix_weight"])

    def at(t):
        mats = hot if t > T_EVENT else base
        spec = (mats, geometry["material_map"])
        if entries >= 4:
            spec = spec + blend
        if entries == 5:
            spec = spec + (bcf,)
        return spec
    return at


def _run(method, entries, bcf=None):
    core = _drum_core(method == "sn-2d1d")
    return core.transient(T_END, DT, method=method, transport=TRANSPORT[method], device="cpu",
                          at=_at(core, entries, bcf))


# ---- normalize_problem ------------------------------------------------------------------
def test_normalize_problem_rules():
    """2 entries take the default blend, 4 get bcf None, 5 are kept, a
    ProblemState passes through; wrong counts, an unpaired blend, a bcf of
    the wrong shape and (transport) any bcf are refused. Broken (2 entries
    ignoring default_mix, as the S_N/2D/1D unpacking before 2026-12-16):
    the first assertion fails."""
    mats, cells, mix, weight = ["m"], np.zeros((2, 2), int), np.full((2, 2), -1), np.zeros((2, 2))
    state = normalize_problem((mats, cells), default_mix=(mix, weight))
    assert isinstance(state, ProblemState) and state.mix_material is mix
    assert state.mix_weight is weight and state.bcf is None
    assert state.arrays == (mats, cells, mix, weight) and type(state.arrays) is tuple
    assert normalize_problem((mats, cells)).mix_material is None
    four = normalize_problem((mats, cells, mix, weight))
    assert four.bcf is None and four.same(ProblemState(mats, cells, mix, weight))
    bcf = np.ones((2, 2, 2))
    five = normalize_problem((mats, cells, mix, weight, bcf), grid_shape=(2, 2))
    assert five.bcf is bcf and normalize_problem(five) is five
    a, b, c, d, e = five                                   # still the 5-tuple
    assert e is bcf
    with pytest.raises(ValueError, match="got 3 elements"):
        normalize_problem((mats, cells, mix))
    with pytest.raises(ValueError, match="together"):
        normalize_problem((mats, cells, mix, None))
    with pytest.raises(ValueError, match=r"\(G, \*grid.shape\)"):
        normalize_problem((mats, cells, None, None, np.ones((2, 3))), grid_shape=(2, 2))
    with pytest.raises(Unsupported, match="S_N transients have no boundary-condition"):
        normalize_problem(five, bcf="none", who="S_N")
    assert normalize_problem((mats, cells, mix, weight, None), bcf="none").bcf is None


# ---- the model's problem_at: every method takes the blend ------------------------------
@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_two_array_at_keeps_the_drum_blend(method):
    """A two-array at= on a drum core runs with the core's blend: the march
    equals the four-array one, bit for bit for S_N (x86-64 and aarch64) and
    for 2D/1D on x86-64; on the GH200's aarch64 CPU the 2D/1D k0 came out
    6e-15 apart (full run of 2026-12-26: 0.37963791448000184 against
    0.379637914480008), so 2D/1D is compared to rel 1e-12 (k0) and 1e-9
    (power). Before 2026-12-16 S_N and 2D/1D dropped the blend (k0 0.51800
    instead of 0.51152 for S_N, 0.38364 instead of 0.37964 for 2D/1D).
    Broken (test_broken_blend_dropped below): k0 moves by 6.5e-3 (S_N) and
    4.0e-3 (2D/1D)."""
    two, four = _run(method, 2), _run(method, 4)
    if method == "sn":
        assert float(two.k0) == float(four.k0)
        assert np.array_equal(np.asarray(two.power), np.asarray(four.power))
    else:
        assert float(two.k0) == pytest.approx(float(four.k0), rel=1e-12)
        np.testing.assert_allclose(np.asarray(two.power), np.asarray(four.power),
                                   rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_broken_blend_dropped(method, monkeypatch):
    """The break of the test above: the model's provider without the
    default blend moves k0 (S_N 0.51152 -> 0.51800)."""
    original = normalize_problem

    def no_blend(spec, **kwargs):
        kwargs.pop("default_mix", None)
        return original(spec, **kwargs)
    monkeypatch.setattr(model_module, "normalize_problem", no_blend)
    broken = _run(method, 2)
    monkeypatch.undo()
    assert abs(float(broken.k0) - float(_run(method, 4).k0)) > 1e-3


def test_five_entries_with_no_bcf_run_and_a_bcf_is_refused():
    """S_N takes (materials, map, mix, weight, None) as the four entries
    (it raised ValueError before 2026-12-16) and refuses boundary factors
    with Unsupported (a ValueError then too). Broken
    (TransientSNSolver._problem restored to its pre-Stage-2 code, 2 or 4
    entries only): the first call raises that ValueError."""
    five, four = _run("sn", 5), _run("sn", 4)
    assert np.array_equal(np.asarray(five.power), np.asarray(four.power))
    core = _drum_core(False)
    factors = np.ones((2,) + tuple(core.grid.shape))
    with pytest.raises(Unsupported, match="no boundary-condition factors"):
        _run("sn", 5, bcf=factors)


# ---- SP_N on the shared fixed-point driver ------------------------------------------------
STRONG = FUEL.replace(nu_sigma_f=[0.006, 0.1326])    # +2 % thermal production


def _box_core():
    return (Model(size=(60.0, 60.0), cells=(8, 8)).fill(REFL)
            .add_box(FUEL, x=(0, 45), y=(0, 45)).set_boundary("vacuum")).set_kinetics(KIN)


def _strong_march(method="sp3", dt=0.005, fuel=STRONG, steps=4, **kwargs):
    """The golden capture's +2 % step (+2.55 $, prompt-supercritical) on the
    8x8 Cartesian core under BE, ``steps`` steps of ``dt``, the source change
    growing on some sweeps. The golden capture took dt 10 ms, where the step
    equations have no positive solution (test below); 5 ms by default since
    2026-12-26. Returns the stepper and its result. The fixed point's own
    tests: monolithic steps, the default since 2026-12-29, have no rebalance."""
    kwargs.setdefault("step_solver", "fixed-point")
    stepper = _box_core().stepper(steps * dt, dt, device="cpu", method=method,
                                  materials_at=lambda t: {"fuel": fuel} if t > T_EVENT else {},
                                  **kwargs)
    for _ in range(steps):
        stepper.advance(dt)
    return stepper, stepper.result()


def _inject_growth(monkeypatch, step=2, call=10, size=5e-2):
    """Wrap the SP_N/SDP_N step adapter's sweep: on sweep ``call`` of the
    ``step``-th step, the returned fission source G(S) is perturbed by
    ``size`` (relative, alternating sign), so that sweep's source change
    jumps far above 1.5x the previous one. The moment state is untouched;
    the next sweep recomputes G from S, so the step recovers. Returns a
    record: the sweep kicked and the stepper's anderson_restarts just
    before it and at the next sweep (the driver decides a restart between
    the two)."""
    import garnet.spn_stepper as spn_stepper
    original = spn_stepper._SDPNStepAdapter.sweep
    seen, record = {}, {}

    def sweep(self, S, dsrc, rtol):
        order = seen.setdefault(id(self), [len(seen) + 1, 0])
        order[1] += 1
        if order[0] == step and order[1] == call + 1:
            record["after"] = self.stepper.anderson_restarts
        G_S = original(self, S, dsrc, rtol)
        if order[0] == step and order[1] == call:
            record["before"] = self.stepper.anderson_restarts
            record["sweep"] = call
            xp = self.xp
            sign = xp.where(xp.arange(G_S.size).reshape(G_S.shape) % 2 == 0, 1.0, -1.0)
            G_S = G_S * (1.0 + size * sign)
        return G_S
    monkeypatch.setattr(spn_stepper._SDPNStepAdapter, "sweep", sweep)
    return record


def test_spn_restarts_anderson_on_a_growing_change(monkeypatch):
    """A sweep whose source change exceeds 1.5x the previous one drops the
    Anderson history (TransientSolver, S_N; the SP_N loop kept it until
    2026-12-16). The plain Anderson step (rebalance off) on the strong step
    (SDP3, 5 ms: P 1, 16.79, 181.8, 1909.0, every step positive).
    Whether that march grows its change on its own is a round-off matter
    (fulltest3, 2026-12-27: 2 restarts on the workstation, iterations
    [1, 15, 31, 30]; 0 on the cluster's x86 and aarch64 nodes, [1, 16, 27,
    30], the same power): so sweep 10 of the event step is made to grow on
    purpose (_inject_growth, a 5 % kick to G(S)) and the driver must restart
    right there (anderson_restarts up by one between that sweep and the
    next), the step still converging to the plain march's power. Broken
    (restart_growth=False in SDPNTransientStepper._step, the former loop,
    2026-12-16; or _ANDERSON_RESTART_GROWTH = inf): no restart, the
    assertion on the restart count fails."""
    _, plain = _strong_march("sdp3", rebalance=False)
    record = _inject_growth(monkeypatch)
    _, result = _strong_march("sdp3", rebalance=False)
    assert record.get("sweep") == 10 and "after" in record, record
    assert record["after"] == record["before"] + 1, record
    power = np.asarray(result.power)
    assert np.allclose(power, np.asarray(plain.power), rtol=1e-5, atol=0.0)
    monkeypatch.undo()
    assert np.all(np.isfinite(power)) and np.all(power > 0.0)
    assert power[-1] > 1000.0                      # 1909: the excursion is marched
    _, tight = _strong_march("sdp3", rebalance=False, tol_step=1e-10)
    assert np.allclose(power, np.asarray(tight.power), rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_a_step_with_no_positive_solution_is_refused(method):
    """rb-0 (2026-12-26). +2.55 $ under backward Euler amplifies by
    1 / (1 - alpha dt), negative once alpha dt > 1: at dt 10 ms the first
    step's equations have the solution P = -2.70 (the same to 1e-6 at
    tol_step 1e-11 with Anderson depth 20: a converged fixed point, not an
    accepted iterate), and the plain Anderson step returned it, then 1.90,
    -3.79 and 3.25 (5 ms steps give 16.8, 182, 1906). The step now refuses a
    non-positive end-of-step source with StepNotConverged (the adaptive
    march retries it narrower), with the rebalance on or off; at 5 ms every
    step is positive. Broken (the non-positive check removed from
    FixedPointDriver.solve): the 10 ms march returns P = -2.70 and the
    pytest.raises fails."""
    for kwargs in ({"rebalance": False}, {}):
        with pytest.raises(StepNotConverged, match="non-physical fission source"):
            _strong_march(method, dt=0.01, **kwargs)
    _, result = _strong_march(method, dt=0.005, rebalance=False)
    assert np.all(np.asarray(result.power) > 0.0)


@functools.lru_cache(maxsize=None)
def _prism_core():
    """The capability sweep's prism core: a 7-hex fuel disk, 20 cm, two
    layers (where the 2D/1D rebalance overshoots, f4-C)."""
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN)
    return lattice.build()


def test_spn_relaxes_an_overshooting_rebalance():
    """SP3 on the prism core with the settings TransientSDPNSolver.solve
    recommends for upscattering libraries (rebalance=True, anderson_depth=1),
    BE at 1.25 ms after a +0.6 % thermal absorption step at t = 0: the
    clamped rebalance overshoots (W(delta)/Fx reverses with a ratio below
    -1/2 sweep after sweep) and the step raised StepNotConverged (200 sweeps,
    amplitude 1.07 vs 3.4e-7) before the SP_N loop had the relaxation
    (2026-12-16); now 9-13 sweeps a step, 11 relaxations, 5 cycle
    switches (the first steps are 2-cycles, the later ones overshoots),
    P(20 ms) 0.61569. Broken (REFLECT_RATIO -inf on SDPNTransientStepper:
    the relaxation never fires): the 2-cycle switch alone still converges,
    in 74-165 sweeps a step from step 6 on, and both assertions fail
    (relaxations 0); with CYCLE_SWEEPS 10**9 as well (neither safeguard)
    StepNotConverged at the first step, as before."""
    stepper = _prism_core().stepper(0.02, 0.00125, device="cpu", method="sp3",
                                    materials_at=lambda t: {"fuel": HOT} if t > 0 else {},
                                    rebalance=True, anderson_depth=1)
    for _ in range(16):
        stepper.advance(0.00125)
    result = stepper.result()
    assert stepper.rebalance_relaxations >= 1
    assert max(result.step_iterations) <= 30
    power = np.asarray(result.power)
    assert np.all(np.isfinite(power)) and 0.5 < power[-1] < 1.0


# ---- the SP_N/SDP_N default rebalance and its fallback (rb-1, 2026-12-26) -------------------
MILD = FUEL.replace(nu_sigma_f=[0.006, 0.1313])      # +1 % thermal production (+1.3 $)


def _driver_calls(monkeypatch):
    """(rebalancing, rebalance_fallback, rebalance_warning) of every
    FixedPointDriver.solve."""
    calls = []
    solve = FixedPointDriver.solve

    def recording(self, *args, **kwargs):
        calls.append((kwargs["rebalancing"], kwargs.get("rebalance_fallback", False),
                      kwargs.get("rebalance_warning", False)))
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(FixedPointDriver, "solve", recording)
    return calls


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_spn_rebalances_by_default_without_moving_fuel(method, monkeypatch):
    """Fixed-point steps (the default until 2026-12-29):
    rebalance=None (the default) rebalances every SP_N/SDP_N step, no
    moving fuel needed; rebalance=False not at all. Whenever the rebalance is
    on (default or rebalance=True) its fallback is armed if and only if
    anderson_depth > 1; under plain Picard (depth 1) the step warns instead
    (rb-3, maintainer rule 2026-12-26). Until 2026-12-26 the default
    rebalanced a moving field only, and the 11-group HP-MR SP3/SDP3 drum
    transients stalled at 200 sweeps (GPU review). On the 8x8 core's -0.6 %
    absorption step (BE 10 ms) the default is the rebalanced step, sweep for
    sweep (SP3 [10, 8, 8, 8], SDP3 [10, 8, 9, 8]; the plain step 54 and 52
    sweeps), and nothing triggers: no fallback, no warning. Broken (the
    former default, ``drift_now if self.rebalance is None``, restored in
    SDPNTransientStepper._step): the default's calls are (False, ...); and
    (arming by ``self.rebalance is None`` as in rb-1): the rebalance=True
    and default depth-1 calls differ from the expected; each fails the
    first assertion that checks them."""
    calls = _driver_calls(monkeypatch)
    runs = {}
    for label, kwargs in (("default", {}), ("on", {"rebalance": True}),
                          ("default-1", {"anderson_depth": 1}),
                          ("on-1", {"rebalance": True, "anderson_depth": 1}),
                          ("off", {"rebalance": False})):
        calls.clear()
        stepper = _box_core().stepper(0.04, 0.01, device="cpu", method=method,
                                      materials_at=lambda t: {"fuel": HOT} if t > 0 else {},
                                      step_solver="fixed-point", **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)     # no rebalance warning here
            for _ in range(4):
                stepper.advance(0.01)
        runs[label] = (list(calls), stepper.result(), stepper.rebalance_fallbacks)
    armed, picard = (True, True, False), (True, False, True)
    assert runs["default"][0] == [armed] * 4
    assert runs["on"][0] == [armed] * 4
    assert runs["default-1"][0] == [picard] * 4
    assert runs["on-1"][0] == [picard] * 4
    assert runs["off"][0] == [(False, False, False)] * 4
    assert all(fallbacks == 0 for _, _, fallbacks in runs.values())
    for a, b in (("default", "on"), ("default-1", "on-1")):
        assert list(runs[a][1].step_iterations) == list(runs[b][1].step_iterations)
        np.testing.assert_array_equal(np.asarray(runs[a][1].power),
                                      np.asarray(runs[b][1].power))
    assert sum(runs["default"][1].step_iterations) < sum(runs["off"][1].step_iterations)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_plain_picard_keeps_the_rebalance_and_warns(method):
    """With anderson_depth=1 the rebalance is not given up where it does not
    apply (rb-3, 2026-12-26): the step warns once, with the step time, the
    trigger and the remedy (a smaller dt or anderson_depth > 1), and keeps
    the rebalance. On the +2 % step at BE 5 ms each step whose power rises
    has its factor clamped from sweep 1 to 3 (one warning at t = 10, 15 and
    20 ms), and rebalanced Picard converges there anyway (SP3 41, 44, 52
    sweeps; P(20 ms) 1905.73, 1.4e-6 from the plain Anderson march), default
    or rebalance=True alike. (On the +1 % step at 10 ms plain Picard
    converges with no trigger at all: 31, 16, 11, 28 sweeps, no warning.)
    Broken (the fallback armed at depth 1 too): no warning, 3 fallbacks;
    pytest.warns fails."""
    _, plain = _strong_march(method, rebalance=False)
    for kwargs in ({"anderson_depth": 1}, {"anderson_depth": 1, "rebalance": True}):
        # every warning must match (pytest re-emits the others after the block)
        with pytest.warns(RuntimeWarning, match=r"s: the whole-core rebalance does not "
                          r"apply \(.*\).*smaller dt, or anderson_depth > 1") as record:
            stepper, result = _strong_march(method, **kwargs)
        times = [str(w.message).split(" s:")[0] for w in record
                 if "whole-core rebalance does not apply" in str(w.message)]
        assert times == ["SP_N/SDP_N step at t=0.01", "SP_N/SDP_N step at t=0.015",
                         "SP_N/SDP_N step at t=0.02"]          # once per step, not per sweep
        assert stepper.rebalance_fallbacks == 0
        power = np.asarray(result.power)
        assert np.all(power > 0.0)
        np.testing.assert_allclose(power, np.asarray(plain.power), rtol=1e-5)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_default_rebalance_falls_back_on_a_prompt_supercritical_step(method):
    """On a prompt-supercritical step the rebalance does not apply (Fx -
    W(delta) <= 0: the step's prompt map gains emission) and Anderson over
    the clamped, rebalanced iterates stalls: +1 % thermal nu-Sigma_f (+1.3 $)
    at BE 10 ms, without the fallback: StepNotConverged (SP3: amplitude error
    0.16 after 400 sweeps). With anderson_depth > 1 (the default 5) the
    rebalance, default or rebalance=True (rb-3), gives itself up there
    (rebalance_fallbacks) and the step converges to the plain step's march
    (SP3 [25, 11, 12, 12] against [20, 19, 21, 21], SDP3 [26, 10, 12, 12]
    against [14, 18, 18, 18]; P(40 ms) 18.99, 5e-7 apart); the later steps
    stay rebalanced. On the +2 % step at 5 ms it falls back on every step
    whose power rises. Broken (rebalance_fallback=False passed by
    SDPNTransientStepper._step): StepNotConverged at the first +1 % step."""
    stepper, result = _strong_march(method, dt=0.01, fuel=MILD)
    assert stepper.rebalance_fallbacks >= 1
    power = np.asarray(result.power)
    assert np.all(power > 0.0) and power[-1] > 15.0
    _, plain = _strong_march(method, dt=0.01, fuel=MILD, rebalance=False)
    np.testing.assert_allclose(power, np.asarray(plain.power), rtol=1e-5)
    assert sum(result.step_iterations) <= sum(plain.step_iterations)
    explicit, on = _strong_march(method, dt=0.01, fuel=MILD, rebalance=True)
    assert explicit.rebalance_fallbacks >= 1
    assert list(on.step_iterations) == list(result.step_iterations)
    stepper, result = _strong_march(method)          # +2 %, 5 ms
    assert stepper.rebalance_fallbacks >= 1
    assert np.all(np.asarray(result.power) > 0.0)


# ---- per-family chi_d in S_N and 2D/1D ------------------------------------------------------
# Two families with one decay constant: C_i stays proportional to beta_i, so
# the march equals one family with beta_1 + beta_2 and the beta-weighted
# spectrum, to round-off (an identity independent of the projection code)
FAMILIES = Kinetics(velocities=[1e7, 2e5], beta=[0.003, 0.0035], decay=[0.08, 0.08],
                    chi_delayed=[[1.0, 0.0], [0.6, 0.4]])
MERGED = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                  chi_delayed=[(0.003 + 0.0035 * 0.6) / 0.0065, 0.0035 * 0.4 / 0.0065])
CORE_OF = {"sn": False, "sn-2d1d": True}       # method -> prisms
KINETICS = {"families": FAMILIES, "merged": MERGED}


@functools.lru_cache(maxsize=None)
def _lattice(three_d, kinetics):
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    if three_d:
        lattice.extrude(20.0, 2)
    lattice.set_kinetics(KINETICS[kinetics])
    return lattice.build()


def _family_march(method, kinetics, step=True):
    """P(t) of the 7-hex lattice (prisms for 2D/1D) with ``kinetics``
    ("families" or "merged"), the fuel hot after T_EVENT if ``step``."""
    core = _lattice(CORE_OF[method], kinetics)
    at = {"materials_at": lambda t: {"fuel": HOT} if t > T_EVENT else {}} if step else {}
    return np.asarray(core.transient(T_END, DT, method=method, transport=TRANSPORT[method],
                                     device="cpu", **at).power)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_per_family_spectra_equal_the_merged_family(method):
    """Two families with one decay constant and their own spectra equal one
    family with the beta-weighted spectrum: S_N P(10 ms) 0.80888 both, max
    |dP| 0; 2D/1D 0.82288, 1.6e-15 on x86-64. On the GH200's aarch64 CPU
    the 2D/1D pair differed by more than rtol 1e-12 but agreed to the eight
    printed digits (full run of 2026-12-26), so 2D/1D is compared to rtol
    1e-7. Broken (DelayedEmission.project with family 0's spectrum for
    every family): the families march as one with spectrum (1, 0), and P
    differs by 2.3e-2 (S_N), 3.8e-2 (2D/1D, measured
    2026-12-26)."""
    families, merged = _family_march(method, "families"), _family_march(method, "merged")
    rtol = 1e-12 if method == "sn" else 1e-7
    assert np.allclose(families, merged, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_per_family_null_transient_stays_critical(method):
    """No perturbation: the critical state with equilibrium precursors stays
    at P = 1 with per-family spectra (|P - 1| <= 3e-10 measured): the
    elimination weights and the delayed source use the same spectra.
    Broken (DelayedEmission.fission_weights with family 0's spectrum, the
    decay source per family): P drifts to 1.23 (S_N), 1.34 (2D/1D) at
    10 ms."""
    power = _family_march(method, "families", step=False)
    assert np.max(np.abs(power - 1.0)) < 1e-7


def test_per_family_sn_agrees_with_sp3_as_with_a_shared_spectrum():
    """S_N and SP3 on the small Cartesian core differ by the method
    difference whatever the spectra: max |P_SN - P_SP3| 0.01254 with
    per-family spectra, 0.01313 with the shared (1, 0) one (the per-family
    spectra themselves move P(10 ms) by 1 %). Broken (the S_N stepper's
    step source with family 0's spectrum for both families, SP_N
    untouched): the gaps no longer match, the test fails."""
    def march(method, chi_delayed):
        kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.003, 0.0035], decay=[0.05, 0.5],
                            chi_delayed=chi_delayed)
        model = (Model(size=(40.0, 40.0), cells=(4, 4)).fill(REFL)
                 .add_box(FUEL, x=(0, 30), y=(0, 30)).set_boundary("vacuum"))
        model.set_kinetics(kinetics)
        extra = {"transport": TRANSPORT[method]} if method in TRANSPORT else {}
        return np.asarray(model.transient(
            T_END, DT, method=method, device="cpu",
            materials_at=lambda t: {"fuel": HOT} if t > T_EVENT else {}, **extra).power)

    def gap(chi_delayed):
        return float(np.max(np.abs(march("sn", chi_delayed) - march("sp3", chi_delayed))))
    per_family, shared = gap([[1.0, 0.0], [0.6, 0.4]]), gap([1.0, 0.0])
    assert abs(per_family - shared) < 0.1 * shared


def test_per_family_projection_keeps_float32():
    """DelayedEmission's per-family branch weighs each family with a host
    float, as the shared branch: a NumPy scalar weight promoted float32
    fields to float64 under NumPy 2 (DESIGN open question 6, fixed
    2026-12-26). Moves a float32 SP3 march with per-family spectra (its
    elimination weights were float64: P(10 ms) 0.7823843 -> 0.7823774 on the
    4x4 core); diffusion's float32 march was bit-identical (its family
    sources reach the projection already float64). Broken (the NumPy scalar
    weight restored): the dtypes are float64."""
    from garnet._kinetics import DelayedEmission
    emission = DelayedEmission(FAMILIES, 2)
    sources = [np.full(3, 1.5, dtype=np.float32), np.full(3, 2.5, dtype=np.float32)]
    chi = [np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
    projected = emission.project(sources, chi)
    weights = emission.fission_weights([0.003, 0.0035], chi)
    assert [a.dtype for a in projected + weights] == [np.dtype(np.float32)] * 4
    assert np.allclose(projected[1], 0.4 * 2.5) and np.allclose(weights[1], -0.0035 * 0.4)
