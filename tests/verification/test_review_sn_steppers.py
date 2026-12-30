"""Review 2026-12-15, wave 2 group B: the transport steppers (S_N, 2D/1D,
SP_N) and the Cartesian S_N CMFD.

* exact step ends (review 2.1): the S_N, 2D/1D and SP_N steppers take
  ``advance(h, to=t)`` (``exact_targets``), so garnet.time_march.march lands
  each step on the schedule's own end time;
* any width under every scheme (review 1.8): BDF2/BDF3/Crank-Nicolson S_N
  and 2D/1D steppers accept a width change without ``variable_dt`` (a MOOSE
  cut-back, a preCICE remainder sub-step), while a constant-width march keeps
  the exact BDF tables bit for bit;
* the on_step contract (review 2.15, section 5): private copies of the flux,
  in the grid layout, and never at t = 0;
* Cartesian S_N CMFD on optically thick cells (review section 3): no
  operator where the drift is undefined, and a stalled CMFD switched off;
* the 2D/1D Picard 2-cycle on a small leaky prism core (review section 3).

Each test records the deliberate break that made it fail (checked
2026-12-16, CPU).
"""

import numpy as np
import pytest

from garnet._eigen_driver import StallGuard
from garnet import (SN2D1D, Grid, HexLattice, Kinetics, Material, TimeControl,
                    TransientSNSolver)
from garnet.sn import SNTransportSolver
from garnet.sn_stepper import SNTransientStepper
from garnet.spn_stepper import SDPNTransientStepper
from garnet.time_march import march

# ---- a 1-group slab (S_N on a Cartesian nz = 1 grid, SP_N on the same grid) -------------
KIN1 = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
SLAB = Grid(shape=(16, 1, 1), size=(160.0, 1e5, 1.0))
BASE = Material(name="fuel", diffusion=[1.3], sigma_a=[0.030], nu_sigma_f=[0.035])
PERT = BASE.replace(nu_sigma_f=[0.0351])
SLAB_MAP = np.zeros((16, 1, 1), int)


def _slab(t):
    return [PERT if t > 0 else BASE], SLAB_MAP


def _sn_stepper(scheme="bdf2", seen=None, on_step=None, **kw):
    problem = _slab
    if seen is not None:
        def problem(t):
            seen.append(t)
            return _slab(t)
    s = TransientSNSolver(SLAB, problem, KIN1, bc="vacuum", n_polar=2, n_azi=4,
                          acceleration="dsa", on_step=on_step)
    return SNTransientStepper(s, time_scheme=scheme, tol_step=1e-10,
                              steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11), **kw)


def _spn_stepper(scheme="bdf2", seen=None, on_step=None):
    from garnet.transient import TransientSPNSolver
    problem = _slab
    if seen is not None:
        def problem(t):
            seen.append(t)
            return _slab(t)
    # vacuum ends in x; y and z reflective (the S_N engine is 2-D in x, y)
    bc = (("vacuum", "vacuum"), ("reflective", "reflective"), ("reflective", "reflective"))
    s = TransientSPNSolver(SLAB, problem, KIN1, order=1, bc=bc, device="cpu",
                           on_step=on_step)
    return SDPNTransientStepper(s, time_scheme=scheme, tol_step=1e-10,
                                steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11))


# ---- the capability sweep's prism core (HexLattice, 2 layers, 2D/1D) ---------------------
FUEL2 = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                 nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
HOT2 = FUEL2.replace(sigma_a=[0.01, 0.0805])
KIN2 = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])


def _prism_core():
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL2)
    lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN2)
    return lattice.build()


def _prism_stepper(model, dt, scheme="backward-euler", **kw):
    return model.stepper(0.02, dt, method="sn-2d1d", transport=SN2D1D(n_polar=1, n_azi=4),
                         materials_at=lambda t: {"fuel": HOT2} if t > 0 else {},
                         device="cpu", time=TimeControl(scheme=scheme), **kw)


# =============================================================== 1. exact step ends
# widths whose step ends, summed as the schedule sums them, differ from the
# stepper's own anchored clock (t_anchor + m h) in the last bit at the end
WIDTHS = [1e-3, 1e-3, 3e-3, 3e-3, 3e-3]
T_END = 0.011


@pytest.mark.parametrize("which", ["sn", "spn"])
def test_march_lands_on_the_schedule_end_times(which):
    """march() passes the schedule's step ends (``to=``) to the transport
    steppers, as to the diffusion stepper: the last step ends on t_end
    exactly and problem_at is evaluated at the step ends themselves. Broken
    (``exact_targets = False``, the stepper's own clock): the march ends at
    0.011000000000000001 and problem_at sees that time."""
    seen = []
    stepper = (_sn_stepper if which == "sn" else _spn_stepper)("bdf2", seen=seen)
    assert stepper.exact_targets is True
    result = march(stepper, T_END, list(WIDTHS))
    assert result.times[-1] == T_END                       # bit for bit
    assert stepper.time == T_END
    assert seen[-1] == T_END


def test_advance_to_sets_the_step_end_and_the_problem_time():
    """The stepper contract itself: ``advance(h, to=t)`` ends the step at t
    (its problem_at is evaluated there) and the clock reads t, not the sum
    of widths (3 x 0.1 = 0.30000000000000004). Broken (``to`` ignored):
    time 0.30000000000000004."""
    seen = []
    st = _sn_stepper("backward-euler", seen=seen)
    st.initialize(0.1)
    for k in (1, 2, 3):
        st.advance(0.1, to=[0.1, 0.2, 0.3][k - 1])
    assert st.time == 0.3 and seen[-1] == 0.3


# =============================================================== 2. variable widths
CUT = [1e-3, 1e-3, 5e-4, 5e-4, 1.3e-3, 7e-4]            # a cut-back, then a regrowth


def _powers(stepper, widths):
    stepper.initialize(widths[0])
    return np.array([stepper.advance(w).power for w in widths])


def _fixed_coefficient_powers(monkeypatch, scheme, widths):
    """The march with no width preparation (the coefficient tables and the
    theta-method's carried half kept on the new widths): what a width change
    computed before 2026-12-16 had it been accepted."""
    with monkeypatch.context() as m:
        m.setattr(SNTransientStepper, "_prepare_widths", lambda self, n, dt: None)
        m.setattr(SNTransientStepper, "_accepts_width", lambda self, dt: True)
        return _powers(_sn_stepper(scheme), widths)


@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson"])
def test_any_width_without_variable_dt_is_the_variable_step_march(scheme, monkeypatch):
    """BDF2 and Crank-Nicolson take a width change with the defaults (a host
    cut-back), and the march is the variable_dt=True one bit for bit (for
    BDF2 the variable-coefficient formula equals the table at equal widths;
    the theta-method rescales its carried half the same way), not the
    fixed-coefficient one (BDF2 3.8e-3, CN 4.4e-3 apart). Broken
    (the former rule, only backward Euler or variable_dt): ValueError
    "step width changed (0.001 -> 0.0005)"; broken (_prepare_widths a no-op):
    the fixed-coefficient march (0.0 apart)."""
    auto = _powers(_sn_stepper(scheme), CUT)
    variable = _powers(_sn_stepper(scheme, variable_dt=True), CUT)
    np.testing.assert_array_equal(auto, variable)
    fixed = _fixed_coefficient_powers(monkeypatch, scheme, CUT)
    assert np.max(np.abs(fixed / auto - 1)) > 1e-4


def test_bdf3_width_change_takes_variable_coefficients(monkeypatch):
    """BDF3 after a width change: the variable-coefficient formula, the
    variable_dt=True march to round-off (they differ only in the table
    entries at equal widths), not the fixed-coefficient one (4.8e-3
    apart). Broken (exact tables kept on the new widths, _prepare_widths
    filing the table for every step): the fixed-coefficient march (0.0
    apart)."""
    auto = _powers(_sn_stepper("bdf3"), CUT)
    variable = _powers(_sn_stepper("bdf3", variable_dt=True), CUT)
    np.testing.assert_allclose(auto, variable, rtol=1e-12, atol=0)
    fixed = _fixed_coefficient_powers(monkeypatch, "bdf3", CUT)
    assert np.max(np.abs(fixed / auto - 1)) > 1e-4


def test_constant_width_bdf3_keeps_the_exact_tables(monkeypatch):
    """At a constant width the default stepper is the former fixed-width
    path bit for bit (exact BDF3 table, no Vandermonde solve): the same march
    with no width preparation at all (the former code) gives the same powers
    and flux. Broken (the variable-coefficient formula on every step, as
    variable_dt=True): powers differ in the last bits (BDF3 table entries
    differ by 2e-16)."""
    h = 1e-3
    st = _sn_stepper("bdf3")
    new = _powers(st, [h] * 6)
    flux_new = np.array(st._phi)
    monkeypatch.setattr(SNTransientStepper, "_prepare_widths", lambda self, n, dt: None)
    st = _sn_stepper("bdf3")
    old = _powers(st, [h] * 6)
    np.testing.assert_array_equal(new, old)
    np.testing.assert_array_equal(flux_new, np.array(st._phi))


def test_model_2d1d_stepper_takes_a_cut_back_under_bdf2():
    """The review's case (1.8): a model 2D/1D stepper under BDF2 refused any
    width change. Now a cut-back runs and equals the 2D/1D transient on the
    same widths (garnet.time_march.march, variable_dt). Broken (the former
    width rule): ValueError "step width changed (0.002 -> 0.001)"."""
    widths = [2e-3, 1e-3, 1e-3, 2e-3]
    model = _prism_core()
    st = _prism_stepper(model, widths[0], "bdf2")
    powers = [st.advance(w).power for w in widths]
    ref = model.transient(sum(widths), widths, method="sn-2d1d",
                          transport=SN2D1D(n_polar=1, n_azi=4),
                          materials_at=lambda t: {"fuel": HOT2} if t > 0 else {},
                          device="cpu", time=TimeControl(scheme="bdf2"))
    np.testing.assert_allclose(powers, ref.power[1:], rtol=1e-12, atol=0)


# =============================================================== 3. on_step
def test_sn_on_step_gets_private_grid_layout_copies():
    """S_N on_step: one call per accepted step (none at t = 0), the flux in
    the grid layout ((nx, ny, 1) per group on the 2-D Cartesian engine), and
    private: a callback that zeroes it in place leaves the march as it was.
    Broken (the live arrays, as before): the zeroed BDF history makes the
    third step diverge (StepNotConverged at t = 0.003, source change 0.87);
    broken (on_step at t = 0 again): calls at [0, 1e-3, 2e-3, 3e-3]."""
    calls = []

    def vandal(t, flux, power):
        calls.append((t, [np.shape(f) for f in flux]))
        for f in flux:
            f[...] = 0.0

    plain = _powers(_sn_stepper("bdf2"), [1e-3] * 3)
    edited = _powers(_sn_stepper("bdf2", on_step=vandal), [1e-3] * 3)
    np.testing.assert_array_equal(edited, plain)
    assert [t for t, _ in calls] == pytest.approx([1e-3, 2e-3, 3e-3], rel=1e-14)
    assert all(shapes == [tuple(SLAB.shape)] for _, shapes in calls)


def test_spn_on_step_skips_the_initial_state():
    """SP_N on_step: accepted steps only, as the diffusion transient (docs:
    "never ... the initial state"). Broken (the t = 0 call restored): the
    first call is at t = 0."""
    seen = []
    st = _spn_stepper("bdf2", on_step=lambda t, flux, p: seen.append((t, p)))
    powers = _powers(st, [1e-3] * 3)
    assert [t for t, _ in seen] == pytest.approx([1e-3, 2e-3, 3e-3], rel=1e-14)
    np.testing.assert_array_equal([p for _, p in seen], powers)


def test_2d1d_on_step_skips_the_initial_state():
    """2D/1D on_step through the model: accepted steps only, grid layout.
    Broken (the t = 0 call restored): 3 calls for 2 steps, the first at 0."""
    seen = []
    model = _prism_core()
    result = model.transient(4e-3, 2e-3, method="sn-2d1d", transport=SN2D1D(n_polar=1, n_azi=4),
                             materials_at=lambda t: {"fuel": HOT2} if t > 0 else {},
                             device="cpu",
                             on_step=lambda t, flux, p: seen.append((t, np.shape(flux), p)))
    assert [t for t, _, _ in seen] == list(result.times[1:])
    assert all(shape == (2,) + tuple(model.grid.shape) for _, shape, _ in seen)
    np.testing.assert_array_equal([p for _, _, p in seen], result.power[1:])


# =============================================================== 4. Cartesian CMFD
def _thick(n, st, c, h=1.0):
    """One group, explicit total, k_inf = 1.2: n x n cells of tau = st h."""
    mat = Material(name="m", diffusion=[1 / (3 * st)], sigma_a=[(1 - c) * st],
                   nu_sigma_f=[1.2 * (1 - c) * st], sigma_s=[[c * st]], chi=[1.0], total=[st])
    return SNTransportSolver(Grid(shape=(n, n, 1), size=(n * h, n * h, 1.0)), mat,
                             n_polar=2, n_azi=8, bc="vacuum")


def test_cartesian_cmfd_converges_on_optically_thick_cells():
    """3 x 3 cells of tau = 20 (c = 0.3): the CMFD outers cycled (k between
    1.11 and 1.28 after 300 outers) where plain power iteration converges
    (k 1.19641919 in 105 outers at tol 1e-11). The stalled CMFD is now
    switched off and the outers finish with Anderson mixing: 39 outers.
    Broken (no switch): not converged in 150 outers,
    k 1.11."""
    s = _thick(3, 20.0, 0.3)
    r = s.solve(tol_k=1e-8, tol_source=1e-7, max_outer=150)
    assert r.converged and s.cmfd_switched_off is not None
    assert r.k_eff == pytest.approx(1.1964191913, abs=2e-8)


def test_cartesian_cmfd_unchanged_where_it_converges(monkeypatch):
    """An ordinary case (10 x 10 cells of tau = 2, c = 0.9) never trips the
    guards, so it is the former iteration bit for bit (12 outers). Broken
    (the drift check rejecting every iterate): 18 outers, 18 rejected CMFD
    steps. (A limit of 1 does not trip it: every outer here sets a new
    smallest change.)"""
    a = _thick(10, 2.0, 0.9)
    ra = a.solve(tol_k=1e-8, tol_source=1e-7)
    b = _thick(10, 2.0, 0.9)
    monkeypatch.setattr(StallGuard, "__call__", lambda self, error: False)
    b._cmfd_drift_defined = lambda p: True
    rb = b.solve(tol_k=1e-8, tol_source=1e-7)
    assert ra.converged and a.cmfd_switched_off is None and a.cmfd_undefined_drift == 0
    assert ra.k_eff == rb.k_eff and ra.outer_iterations == rb.outer_iterations == 12
    np.testing.assert_array_equal(ra.flux, rb.flux)


def test_cmfd_refuses_an_undefined_drift():
    """A face whose two fluxes sum to <= 0 (diamond difference in thick
    cells) has no drift reproducing its current: no operator (None), where
    the former code fitted gamma = J / 1e-30 and factorized the matrix of
    1e30 entries (an LU of it "Factor is exactly singular" when the rows
    become proportional, or a CMFD flux that throws the outer off). Broken
    (the drift check removed): a SuperLU solve is returned for this flux."""
    s = _thick(4, 50.0, 0.9)
    p = np.ones((4, 4))
    p[1, 1], p[2, 1] = 1.0, -1.0                      # x face between them sums to 0
    Jx, Jy = np.zeros((5, 4)), np.zeros((4, 5))
    Jx[2, 1] = 0.3
    assert s._cmfd_factor(0, p, Jx, Jy) is None
    assert not s._cmfd_drift_defined(p)


@pytest.mark.parametrize("fallback", [None, 3])
def test_transient_step_cmfd_without_an_operator_falls_back(monkeypatch, fallback):
    """The transient step CMFD (t_cmfd_factor) with no operator returns None
    (until 2026-12-27 a back-solve of NaN, a "negative" event), which the
    step CMFD records as an "undefined" event: the step converges
    unaccelerated to the same power. Broken (t_cmfd_factor building a factor
    regardless): a SuperLU solve of the undefined drift, events "ok" or a
    different power. With the fallback to cell blocks (CMFD_FALLBACK, the
    default) one such event, then accepted steps on 3 x 3 blocks."""
    monkeypatch.setattr(SNTransportSolver, "CMFD_FALLBACK", fallback)
    def run(undefined):
        grid = Grid(shape=(6, 6, 1), size=(30.0, 30.0, 1.0))
        mat = Material(name="m", diffusion=[1.0], sigma_a=[0.08], nu_sigma_f=[0.09])
        hot = mat.replace(nu_sigma_f=[0.0902])
        mmap = np.zeros((6, 6, 1), int)
        s = TransientSNSolver(grid, lambda t: ([hot if t > 0 else mat], mmap), KIN1,
                              bc="vacuum", n_polar=2, n_azi=4, step_acceleration="cmfd")
        st = SNTransientStepper(s, time_scheme="backward-euler", tol_step=1e-7)
        st.initialize(1e-3)
        if undefined:                 # after the steady solve, which keeps its CMFD
            patch.setattr(SNTransportSolver, "_cmfd_drift_defined",
                          staticmethod(lambda p: False))
        for _ in range(2):
            st.advance(1e-3)
        return st.power, list(s._cmfd_events)
    with monkeypatch.context() as patch:
        p_ok, ev_ok = run(False)
        p_nan, ev_nan = run(True)
    tags = [e[0] for e in ev_nan]
    assert tags and all(e[0] == "ok" for e in ev_ok)
    if fallback is None:
        assert set(tags) == {"undefined"}
    else:
        assert "ok" in tags and tags.count("undefined") <= 1
    assert p_nan == pytest.approx(p_ok, rel=1e-6)


# =============================================================== 5. 2D/1D 2-cycle
def test_2d1d_picard_two_cycle_switches_to_anderson():
    """The sweep's prism core (HexLattice, 2 layers of 10 cm, S2-like
    quadrature) at dt = 1.25 ms with the 2D/1D defaults (anderson_depth 1,
    clamped rebalance): Picard fell into a 2-cycle (200 sweeps, amplitude
    error 1.14). Each step now switches to Anderson over two pairs: 10-11
    sweeps. Broken (CYCLE_SWEEPS infinite, the former loop):
    StepNotConverged at t = 0.00125."""
    st = _prism_stepper(_prism_core(), 1.25e-3, solver_kwargs=dict(step_acceleration="none"))
    sweeps = [st.advance(1.25e-3).sweeps for _ in range(2)]
    assert max(sweeps) <= 15 and st.cycle_switches == 2
    assert 0.7 < st.power < 1.0


def test_2d1d_converging_oscillation_stays_picard(monkeypatch):
    """The 4-layer triangular test core of test_sn2d1d_transient with its
    top-half insertion (tol_step 5e-9): its Picard updates reverse but
    contract, so no step switches and the march is the former one (46, 37,
    33, 28, 23 sweeps; P(T) 1.0897227532658 on x86-64, to rel tol_step). On
    every step sweeps 2-4 reverse the update (cosine about -1) while
    contracting (change 0.007 and 0.05 of two sweeps before from t = 2 ms,
    0.16 on the first step), measured 2026-12-26 and again 2026-12-27; the
    oscillation sits at the start of each step, so the tolerance does not
    change it (the same reversals at tol_step 1e-9, 3e-9, 5e-9 and 1e-8).

    tol_step 5e-9 since le-1b (2026-12-27); it was 1e-9 (53, 44, 39, 34, 29
    sweeps, P(T) 1.0897227372669 on x86-64, 1.089722737308884 on the GH200's
    aarch64 CPU). W / Fx = 111-118 puts the driver's amplitude noise
    (garnet.transient._amplitude_noise, 1e-11 W / Fx) at 1.11e-9 to 1.18e-9,
    and the target is capped at tol_step, so 1e-9 asked for 0.85-0.90 of it.
    At 5e-9 the targets are 3.5e-9 to 3.6e-9, 3.0-3.3x the noise (checked on
    all 5 steps; at 3e-9 they would be only 1.8-2.0x).

    Broken (the switch on reversals alone: in FixedPointDriver.solve
    ``cycling = dot < -0.5 * norms``, without the contraction clause
    ``len(changes) >= 3 and change > 0.9 * changes[-3]``): the switch fires
    at sweep 4 and Anderson stalls: StepNotConverged at t = 0.002 (at 5e-9:
    200 sweeps, amplitude error 8.0e-6 against 3.6e-9, change 5.3e-6; at
    1e-9 the same step, 2.2e-6). Dropping only the 0.9 comparison keeps the
    length condition, which skips sweep 2, so the run is two reversals and
    the switch does not fire (passes at 1e-9 and 5e-9, 2026-12-27). Broken
    guard (tol_step 1e-9 again): the sweep counts fail first; with them and
    P(T) removed, the margin check fails at 0.85-0.90."""
    import garnet.transient as tr
    from garnet import TriGrid
    from garnet.sn2d1d_stepper import TransientSN2D1DSolver
    from test_sn2d1d_transient import ABSORBER, ACTIVE, FUEL, HOT, KIN, LAYERS, NZ, _typed
    tol_step = 5e-9
    margins = []
    tolerance, noise = tr._amplitude_tolerance, tr._amplitude_noise

    def recorded(tol, fixed_total, delayed_total, emission_total=0.0, dtype=np.float64):
        target = tolerance(tol, fixed_total, delayed_total, emission_total, dtype)
        margins.append(target / noise(fixed_total, emission_total, dtype))
        return target

    monkeypatch.setattr(tr, "_amplitude_tolerance", recorded)
    top = np.where((np.arange(NZ) >= NZ // 2)[None, None, None, :] & (LAYERS == 0), 2, LAYERS)
    solver = TransientSN2D1DSolver(
        TriGrid((3, 4, 2, NZ), 1.7, height=6.0),
        lambda t: ([FUEL, ABSORBER, HOT], LAYERS if t <= 0 else top), KIN, active=ACTIVE,
        axial_bc="vacuum",
                                   step_acceleration="none", n_polar=2, n_azi=8, device="cpu",
        scheme="step")             # the scheme the counts below were measured on
    stepper = solver.stepper(tol_step=tol_step,
                             steady_kwargs=dict(tol_k=1e-11, tol_source=1e-9))
    result = march(stepper, 5e-3, 1e-3)
    assert stepper.cycle_switches == 0
    assert list(result.step_iterations) == [46, 37, 33, 28, 23]
    assert result.power[-1] == pytest.approx(1.0897227532658, rel=tol_step)
    # every step asked for at least twice the driver's noise (3.0-3.3x)
    assert len(margins) == 5 and min(margins) >= 2.0, margins
