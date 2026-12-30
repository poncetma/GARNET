"""Checkpoint / rollback of the S_N transient and its coupling hosts.

garnet.sn_stepper.SNTransientStepper (the step-wise S_N transient),
garnet.rollback.RollbackController and the preCICE / MOOSE adapters of
garnet.coupling_backends. Measured 2026-12-02 (CPU;
results/sn-stepper/measure_margins.py):

* exact rollback: advance 2 steps, checkpoint, advance 2 steps with
  DIFFERENT materials, restore, advance 2 -- against 4 uninterrupted steps
  (power trace, flux, precursors). Bit-identical on the Cartesian engine
  (BDF2, engine rebuilt every step), the triangular LU engine (BDF2, shift
  baked in at construction) and the levels engine (P2, CMFD) when the
  discarded branch keeps the materials; 3.5e-14 on the levels engine when it
  changes them (its sweep tables refreshed in place differ in round-off from
  freshly built ones; see CASES). Broken on purpose: the engine compared with
  the restored step's problem instead of what it holds -> 1.9 (the stale
  engine keeps the discarded materials); the BDF history not checkpointed ->
  0.16; the engine-held P_L moments kept by reference -> 2.2e-13 instead of
  exactly 0 (they are the within-step iterate's warm start, so only exactness
  is lost);
* implicit coupling inside every step (2026-12-03,
  results/sn-stepper/coupled_margins.py): 4 steps x 4 Picard iterations,
  each iteration restored to the step's checkpoint and solved with cross
  sections from the partner's latest temperature, against a plain march (no
  checkpoint) fed the accepted iterations' inputs. Cartesian BDF2 with a
  temperature field and tri LU BDF2 with a lumped fuel temperature:
  bit-identical; tri levels P2 (materials reloaded in place at every
  iteration): 1.4e-13. The iterations matter: the first iteration's inputs
  instead -> 1.2e-2 / 0.21 / 0.19. Broken (one entry not restored): precursor
  history -> 1.6e-6 / 6.8e-3 / 6.6e-3; the time scheme's angular-flux
  history -> 0.23 (LU) or the step does not converge; clock (t, n) -> 1.2e-2
  / 0.12 / 0.12. The fission source, scalar flux and P_L moments are warm
  starts: not restoring them costs only exactness (2.9e-10..5e-10);
* serialized checkpoints (bytes, as MOOSE stores them) restore into a FRESH
  stepper and continue bit-identically. Broken (precursors zeroed in the
  bytes) -> 6.5e-2;
* variable-width BDF2 (widths imposed by a coupling host, pattern
  1 : 1.6 : 0.7 : 1.3) converges at second order against a uniform fine
  reference: error 1.4e-4 -> 3.4e-5 on halving, ratio 4.13. Broken
  (fixed-width coefficients on non-uniform widths) -> ratio 2.18, first order;
* preCICE: the adapter's participant loop against an in-process fake of a
  serial-implicit participant (constant relaxation 0.5 of the temperature,
  26-29 iterations per window) reproduces a hand-written implicit loop on
  save_state / restore_state bit for bit, window by window. Broken
  (read-checkpoint ignored) -> the solver marches to t = 0.48 s instead of
  0.008 s;
* MOOSE: moose_reference_loop (backup / restore / fixed point / dt cut-back,
  as a MOOSE parent drives a sub-app; plain Picard, 7-8 iterations per
  step) reaches the preCICE solution (temperature 2e-11, power 6e-11 apart,
  both converged to 1e-9); a step that fails and is cut back equals a clean
  run with the cut widths, bit for bit. Broken (restore a no-op) -> the
  fixed point never settles and the cut-back runs below dtmin.
"""

import numpy as np
import pytest

from garnet import Grid, Kinetics, Material, TransientSNSolver
from garnet.backend import asnumpy
from garnet.coupling_backends import (CellFieldMap, MooseExternalApp, PreciceAdapter,
                                      fission_rate_density, moose_reference_loop)
from garnet.rollback import RollbackController
from garnet.sn_stepper import SNTransientStepper
from garnet.tri import TriGrid
from garnet.tri_sn import TriSNTransportSolver

# ---- Cartesian slab (as test_transient_sn) ----------------------------------------
D, SIGMA_A, NU_SIGMA_F = 1.3, 0.030, 0.035
V, BETA, LAM = 2.2e5, 0.0065, 0.08
KIN = Kinetics(velocities=[V], beta=[BETA], decay=[LAM])
SLAB = Grid(shape=(60, 1, 1), size=(500.0, 1e5, 1.0))
QUAD = dict(n_polar=2, n_azi=4, acceleration="dsa")
ZONES = np.repeat(np.arange(4), 15).reshape(60, 1, 1)
T0 = 600.0
ALPHA = 2e-5                                    # 1/K, on nu Sigma_f
EPS = 0.3 * BETA / (1 - 0.3 * BETA)             # +0.3 $ at t > 0


def _zone_mats(t, temperature, extra=0.0):
    tz = (np.full(4, T0) if temperature is None
          else np.array([temperature.reshape(-1)[ZONES.ravel() == z].mean() for z in range(4)]))
    ins = (1.0 + EPS) if t > 0 else 1.0
    return [Material(name=f"z{z}", diffusion=[D], sigma_a=[SIGMA_A],
                     nu_sigma_f=[NU_SIGMA_F * ins * (1.0 + extra) * (1.0 - ALPHA * (tz[z] - T0))])
            for z in range(4)]


def _slab_problem(t, inputs):
    """Cross sections from the zone-mean temperature; ``inputs["wrong"]``
    perturbs them (the discarded branch of the rollback tests)."""
    extra = float(inputs["wrong"][0]) if "wrong" in inputs else 0.0
    return _zone_mats(t, inputs.get("temperature"), extra), ZONES


def _slab_stepper(scheme="bdf2", tol_step=1e-10, device="cpu", **kw):
    s = TransientSNSolver(SLAB, None, KIN, bc="vacuum", device=device, **QUAD)
    st = SNTransientStepper(s, time_scheme=scheme, tol_step=tol_step, **kw)
    st.set_problem(_slab_problem, with_inputs=True)
    return st


# ---- triangular core (as test_transient_tri_sn_levels) ------------------------------
TKIN = Kinetics(velocities=[2.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
N = 8
STEADY = dict(tol_k=1e-12, tol_source=1e-11)


def _mat(name, st, s0, s1, nsf, chi=(1.0, 0.0)):
    st, s0, s1 = np.array(st), np.array(s0), np.array(s1)
    return Material(name=name, diffusion=list(1 / (3 * st)), sigma_a=list(st - s0.sum(1)),
                    nu_sigma_f=list(nsf), sigma_s=s0.tolist(), total=list(st), chi=list(chi),
                    sigma_s_moments=np.array([s0, s1]))


FUEL_S0, FUEL_S1 = [[0.40, 0.05], [0.0, 1.05]], [[0.12, 0.01], [0.0, 0.25]]
REFL = _mat("refl", [0.6, 1.8], [[0.50, 0.09], [0.0, 1.76]], [[0.20, 0.02], [0.0, 0.50]],
            [0.0, 0.0], chi=(0.0, 0.0))
ABS = _mat("abs", [0.6, 3.0], [[0.45, 0.05], [0.0, 1.5]], [[0.10, 0.01], [0.0, 0.2]],
           [0.0, 0.0], chi=(0.0, 0.0))
BASE = [_mat("fuel", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.20]), REFL, ABS]
PERT = [_mat("fuel+", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.2008]), REFL, ABS]
WRONG = [_mat("fuel-", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.1950]), REFL, ABS]
TGRID = TriGrid(shape=(N, N, 2), side=1.5)
MMAP = np.zeros((N, N, 2), int)
MMAP[:2] = 1
MMAP[:, :2] = 1


def _tri_problem(t, inputs):
    """Cached material lists, so the engine is touched only when they change."""
    if "wrong" in inputs:
        return WRONG, MMAP
    return (BASE if t <= 0 else PERT), MMAP


def _tri_problem_same(t, inputs):
    """As _tri_problem, but the discarded branch keeps the right materials
    (it only marches ahead in time): no in-place table refresh, so the
    rollback identity is exact on the levels engine too."""
    return (BASE if t <= 0 else PERT), MMAP


def _tri_stepper(engine="levels", scheme="scb", order=2, time_scheme="backward-euler",
                 problem=_tri_problem):
    s = TransientSNSolver(TGRID, None, TKIN, bc="vacuum", engine_cls=TriSNTransportSolver,
                          n_polar=2, n_azi=8, scheme=scheme, engine=engine,
                          scattering_order=order)
    st = SNTransientStepper(s, time_scheme=time_scheme, tol_step=2e-9, steady_kwargs=STEADY)
    st.set_problem(problem, with_inputs=True)
    return st


# (stepper factory, dt, tolerance of the rollback identity). Engines rebuilt
# on a material change are bit-exact. The levels engine updates its sweep
# tables in place, and a table refreshed in place (the discarded branch went
# PERT -> WRONG -> PERT) differs in round-off from one built fresh from the
# same materials (the uninterrupted run): 4e-14..4e-13, with an identical
# discarded branch exactly 0 (results/sn-stepper/diag_tri_rollback.py). The
# in-place update is the documented 1e-10 equivalent of a rebuild; forcing a
# rebuild on every restore would cost a sweep-schedule rebuild per coupling
# iteration on the production core.
CASES = {
    "cart-bdf2": (lambda: _slab_stepper("bdf2"), 1e-3, 0.0),
    "tri-levels-p2-cmfd": (lambda: _tri_stepper(), 0.01, 1e-12),
    "tri-levels-p2-same": (lambda: _tri_stepper(problem=_tri_problem_same), 0.01, 0.0),
    "tri-lu-bdf2": (lambda: _tri_stepper(engine="lu", scheme="step", order=0,
                                         time_scheme="bdf2"), 0.01, 0.0),
}


def _march_with_rollback(make, dt, before=2, discarded=2, after=2):
    st = make()
    st.initialize(dt)
    for _ in range(before):
        st.advance(dt)
    snap = st.save_state()
    st.set_input("wrong", [0.01])
    for _ in range(discarded):
        st.advance(dt)
    st.restore_state(snap)
    for _ in range(after):
        st.advance(dt)
    return st


def _march(make, dt, n):
    st = make()
    st.initialize(dt)
    for _ in range(n):
        st.advance(dt)
    return st


def _distance(a, b):
    """Largest difference of step times, power trace, flux and precursors
    (0.0 = bit-identical)."""
    ra, rb = a.result(), b.result()
    if len(ra.power) != len(rb.power):
        return np.inf
    return max(float(np.max(np.abs(ra.times - rb.times))),
               float(np.max(np.abs(ra.power - rb.power))),
               float(np.max(np.abs(asnumpy(ra.flux) - asnumpy(rb.flux)))),
               float(np.max(np.abs(asnumpy(ra.precursors) - asnumpy(rb.precursors)))))


@pytest.mark.parametrize("case", sorted(CASES))
def test_rollback_reproduces_the_uninterrupted_march(case):
    make, dt, tol = CASES[case]
    rolled = _march_with_rollback(make, dt)
    plain = _march(make, dt, 4)
    assert rolled.time == plain.time == pytest.approx(4 * dt)
    assert _distance(rolled, plain) <= tol


def test_broken_shallow_engine_state_is_no_longer_exact(monkeypatch):
    """The P_L moments live in the engine-held state (one registry shared by
    all groups); a checkpoint that keeps it by reference sees it mutated by
    the discarded steps. They are the warm start of the within-step
    iteration, not physical state, so the converged steps move only at the
    solver tolerance (1.8e-13 here) -- but the restart is no longer exact,
    on a case where the correct rollback is exactly 0."""
    make, dt, _ = CASES["tri-levels-p2-same"]
    plain = _march(make, dt, 4)
    assert _distance(_march_with_rollback(make, dt), plain) == 0.0
    save = SNTransientStepper.save_state

    def shallow(self):
        snap = save(self)
        snap["_state"] = self._state
        return snap
    monkeypatch.setattr(SNTransientStepper, "save_state", shallow)
    assert _distance(_march_with_rollback(make, dt), plain) > 0.0


def test_broken_engine_resync_misses(monkeypatch):
    """After a restore the engine still holds the discarded step's materials.
    Comparing the next problem with the RESTORED step's problem (instead of
    the engine's) skips the reload."""
    make, dt, _ = CASES["tri-levels-p2-cmfd"]
    plain = _march(make, dt, 4)
    restore = SNTransientStepper.restore_state

    def stale(self, snap):
        restore(self, snap)
        self._eng_prob = self._problem_spec(self.time)   # "in sync" with the restored step
    monkeypatch.setattr(SNTransientStepper, "restore_state", stale)
    assert _distance(_march_with_rollback(make, dt), plain) > 0.1      # 1.9


def test_broken_scheme_history_misses(monkeypatch):
    make, dt, _ = CASES["cart-bdf2"]
    plain = _march(make, dt, 4)
    keys = tuple(k for k in SNTransientStepper._STATE_KEYS if k not in ("_sch_psi", "_sch_phi"))
    monkeypatch.setattr(SNTransientStepper, "_STATE_KEYS", keys)
    assert _distance(_march_with_rollback(make, dt), plain) > 1e-2    # 0.16


@pytest.mark.parametrize("case", ["cart-bdf2", "tri-levels-p2-cmfd"])
def test_serialized_checkpoint_restarts_a_fresh_stepper(case):
    make, dt, _ = CASES[case]
    first = _march(make, dt, 2)
    data = first.state_to_bytes()
    assert isinstance(data, bytes)
    first.advance(dt)
    first.advance(dt)
    fresh = make()
    fresh.initialize(dt)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(dt)
    fresh.advance(dt)
    assert _distance(fresh, first) == 0.0


@pytest.mark.parametrize("kept", [True, False], ids=["", "broken"])
@pytest.mark.parametrize("engine, order", [("levels", 2), ("lu", 0)])
def test_a_checkpoint_keeps_which_groups_are_solved_by_gmres(engine, order, kept, monkeypatch):
    """A group goes over to GMRES once its DSA iteration is slow and stays there
    (step scheme; the rate is lowered so that some do). Broken: a checkpoint
    without them leaves the restored march 1e-13 to 6e-13 off, not bit-identical."""
    monkeypatch.setattr(TriSNTransportSolver, "KRYLOV_RATE_CELL", 0.1)
    if not kept:
        monkeypatch.setattr(SNTransientStepper, "_STATE_KEYS", tuple(
            k for k in SNTransientStepper._STATE_KEYS if k != "_krylov_groups"))

    def make():
        return _tri_stepper(engine=engine, scheme="step", order=order)
    first = _march(make, 0.01, 2)
    assert first._krylov_groups
    data = first.state_to_bytes()
    first.advance(0.01)
    fresh = make()
    fresh.initialize(0.01)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(0.01)
    print("distance", _distance(fresh, first), first._krylov_groups)
    assert (_distance(fresh, first) == 0.0) == kept


def test_broken_serialization_without_precursors_misses():
    make, dt, _ = CASES["cart-bdf2"]
    first = _march(make, dt, 2)
    snap = first.save_state()
    snap["_C_hist"] = [[0.0 * c for c in h] for h in snap["_C_hist"]]
    data = first.state_to_bytes(snap)
    first.advance(dt)
    first.advance(dt)
    fresh = make()
    fresh.initialize(dt)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(dt)
    fresh.advance(dt)
    assert _distance(fresh, first) > 1e-3                              # 6.5e-2


# ---- variable widths -------------------------------------------------------------------
# ---- implicit coupling inside every step ---------------------------------------------
# What a thermal partner does to the S_N step: each coupling iteration of a
# step starts from the step's checkpoint and solves it with cross sections from
# the partner's latest temperature, so every iteration is a DIFFERENT time
# step solution. The accepted iteration must not remember the rejected ones:
# the coupled march has to equal a plain march (no checkpoint, no rollback)
# fed directly with the inputs of each accepted iteration.
FUEL_T0, ALPHA_F, HEAT_A, COOL_B = 900.0, 5e-5, 2e3, 5.0


def _tri_feedback_problem(t, inputs):
    """Fuel nu Sigma_f from a lumped fuel temperature (new material objects at
    every call, so the engine reloads them at every coupling iteration)."""
    tf = float(inputs["fuel_temperature"][0]) if "fuel_temperature" in inputs else FUEL_T0
    f = 1.0 - ALPHA_F * (tf - FUEL_T0)
    nsf = [0.008, 0.20] if t <= 0 else [0.008, 0.2008]
    fuel = _mat("fuel", [0.5, 1.2], FUEL_S0, FUEL_S1, [x * f for x in nsf])
    return [fuel, REFL, ABS], MMAP


def _tri_lumped_thermal(st, t_prev, dt):
    """Backward Euler of dT/dt = a (P - 1) - b (T - T0), on the whole-core power."""
    tf = (t_prev[0] / dt + HEAT_A * (st.power - 1.0) + COOL_B * FUEL_T0) / (1.0 / dt + COOL_B)
    return np.array([tf])


SLAB_MAP = CellFieldMap.from_grid(SLAB)


def _slab_thermal(st, t_prev, dt):
    return _thermal(SLAB_MAP.gather(st.fission_rate_density()), t_prev, dt)


# name: (stepper factory, dt, input name, start value, partner, scatter to the
#        solver's input layout, tolerance of the identity)
COUPLED = {
    "cart-bdf2-temperature-field": (
        lambda: _slab_stepper("bdf2"), 1e-3, "temperature", np.full(SLAB_MAP.n, T0),
        _slab_thermal, SLAB_MAP.scatter, 0.0),
    "tri-lu-bdf2-fuel-temperature": (
        lambda: _tri_stepper(engine="lu", scheme="step", order=0, time_scheme="bdf2",
                             problem=_tri_feedback_problem),
        0.01, "fuel_temperature", np.array([FUEL_T0]), _tri_lumped_thermal, lambda x: x, 0.0),
    "tri-levels-p2-fuel-temperature": (
        lambda: _tri_stepper(problem=_tri_feedback_problem),
        0.01, "fuel_temperature", np.array([FUEL_T0]), _tri_lumped_thermal, lambda x: x, 1e-12),
}


def _coupled_march(case, n_steps=4, its=4, restore=None):
    """Picard coupling inside each step: checkpoint at the step start, then
    ``its`` iterations of (restore, inputs from the partner's latest
    temperature, advance, partner update). Returns the stepper and the inputs
    of each step's accepted (last) iteration. ``restore``: replaces
    ``st.restore_state`` (negative controls)."""
    make, dt, name, x0, partner, to_input, _ = COUPLED[case]
    st = make()
    st.initialize(dt)
    restore = restore or (lambda s, snap: s.restore_state(snap))
    t_start, accepted = x0, []
    for _ in range(n_steps):
        snap = st.save_state()
        x = t_start
        for k in range(its):
            if k:
                restore(st, snap)
            used = x
            st.set_input(name, to_input(x))
            st.advance(dt)
            x = partner(st, t_start, dt)
        accepted.append(used)
        t_start = x
    return st, accepted


def _plain_march_with_inputs(case, inputs):
    make, dt, name, _, _, to_input, _ = COUPLED[case]
    st = make()
    st.initialize(dt)
    for x in inputs:
        st.set_input(name, to_input(x))
        st.advance(dt)
    return st


@pytest.mark.parametrize("case", sorted(COUPLED))
def test_implicit_coupling_in_every_step_equals_a_plain_march_with_the_accepted_inputs(case):
    tol = COUPLED[case][-1]
    coupled, accepted = _coupled_march(case)
    plain = _plain_march_with_inputs(case, accepted)
    assert _distance(coupled, plain) <= tol
    # the iterations did change the cross sections, and that changes the
    # step: the same march with the first iteration's inputs is far off
    first, _ = _coupled_march(case, its=1)
    assert _distance(first, plain) > 1e-6


def _restore_but(*keys):
    """A restore that leaves ``keys`` at the rejected iteration's values."""
    def restore(st, snap):
        kept = {k: getattr(st, k) for k in keys}
        st.restore_state(snap)
        for k, v in kept.items():
            setattr(st, k, v)
        st.scheme = st._sch_psi
    return restore


@pytest.mark.parametrize("keys", [("_C_hist",), ("_sch_psi",), ("_t", "_n")])
def test_broken_restore_of_a_solution_state_entry_misses_the_plain_march(keys):
    """The entries that define the step: precursor history, the carried
    angular-flux history of the time scheme, the clock."""
    case = "tri-lu-bdf2-fuel-temperature"
    coupled, accepted = _coupled_march(case, restore=_restore_but(*keys))
    plain = _plain_march_with_inputs(case, accepted)
    assert _distance(coupled, plain) > 1e-4


def test_broken_restore_of_the_warm_starts_loses_only_exactness():
    """Fission source, scalar flux and the engine state (P_L moments) are the
    iterations' starting points: not restoring them moves the answer only
    within the step tolerance, but the rollback is no longer bit-exact."""
    case = "cart-bdf2-temperature-field"
    coupled, accepted = _coupled_march(case, restore=_restore_but("_S", "_S_prev", "_phi"))
    d = _distance(coupled, _plain_march_with_inputs(case, accepted))
    assert 0.0 < d < 1e-8


PATTERN = np.array([1.0, 1.6, 0.7, 1.3])        # non-uniform, repeated


def _variable_final_power(h, repeats, variable_dt=True):
    st = _slab_stepper("bdf2", tol_step=1e-9, variable_dt=variable_dt)
    st.initialize()
    for _ in range(repeats):
        for w in PATTERN * h:
            st.advance(w)
    return st.time, st.power


def _bdf2_error_ratio():
    h, repeats = 1e-3, 4
    t_end = float(PATTERN.sum()) * h * repeats
    ref_st = _slab_stepper("bdf2", tol_step=1e-9)   # 1e-10 stalls at dt = 7e-5
    n_ref = 256
    ref_st.initialize(t_end / n_ref)
    for _ in range(n_ref):
        ref_st.advance(t_end / n_ref)
    ref = ref_st.power
    errs = []
    for k in (1, 2):
        t, p = _variable_final_power(h / k, repeats * k)
        assert t == pytest.approx(t_end, rel=1e-12)
        errs.append(abs(p - ref))
    return errs[0] / errs[1], errs


def test_variable_width_bdf2_converges_at_second_order():
    ratio, errs = _bdf2_error_ratio()
    assert ratio > 3.3, (ratio, errs)                                   # 4.13


def test_broken_fixed_coefficients_on_variable_widths_lose_an_order(monkeypatch):
    from garnet.timescheme import BDF
    # every keyword of the interface too (exact_uniform, since w2-F3)
    monkeypatch.setattr(BDF, "prepare_step", lambda self, step, dt, **kw: None)
    ratio, errs = _bdf2_error_ratio()
    assert ratio < 2.6, (ratio, errs)                                   # 2.18


def test_widths_change_under_every_scheme():
    # since 2026-12-16 (code review wave 2 B) a BDF2 stepper takes a width
    # change without variable_dt: it switches to the variable coefficients
    st = _slab_stepper("bdf2")                       # variable_dt off
    st.initialize(1e-3)
    st.advance(1e-3)
    st.advance(5e-4)
    assert st.time == pytest.approx(1.5e-3)
    be = _slab_stepper("backward-euler")             # BE: any width
    be.initialize(1e-3)
    be.advance(1e-3)
    be.advance(5e-4)
    assert be.time == pytest.approx(1.5e-3)


# ---- coupling hosts ------------------------------------------------------------------------
H_COND, C_HEAT, Q0 = 1.0, 2e-3, 300.0           # lumped conduction per cell


def _thermal(power_cells, t_prev, dt):
    """Backward-Euler lumped conduction per cell, C dT/dt = q - h (T - T_sink),
    q = Q0 * 60 * (cell fission rate): the partner physics."""
    q = Q0 * power_cells.size * power_cells
    t_sink = T0 - Q0 / H_COND
    return (C_HEAT / dt * t_prev + q + H_COND * t_sink) / (C_HEAT / dt + H_COND)


class FakeSerialImplicitParticipant:
    """In-process stand-in for a preCICE v3 Participant: GARNET is the first
    participant of a serial-implicit scheme, the second one is ``_thermal``.
    Temperature is relaxed with a constant factor; a window converges when
    the relative temperature change drops below ``tol``."""

    def __init__(self, window, n_windows, omega=0.5, tol=1e-9, max_its=60, dims=3):
        self.window, self.n_windows = window, n_windows
        self.omega, self.tol, self.max_its, self.dims = omega, tol, max_its, dims
        self.history = []

    def get_mesh_dimensions(self, mesh):
        return self.dims

    def set_mesh_vertices(self, mesh, coords):
        self.n = len(coords)
        self.T_read = np.full(self.n, T0)
        self.T_prev = self.T_read.copy()
        return np.arange(self.n)

    def requires_initial_data(self):
        return False

    def initialize(self):
        self.w, self.it, self.t_in = 0, 0, 0.0
        self._write_cp, self._read_cp, self._complete = True, False, False

    def is_coupling_ongoing(self):
        return self.w < self.n_windows

    def requires_writing_checkpoint(self):
        out, self._write_cp = self._write_cp, False
        return out

    def requires_reading_checkpoint(self):
        return self._read_cp

    def is_time_window_complete(self):
        return self._complete

    def get_max_time_step_size(self):
        return self.window - self.t_in

    def read_data(self, mesh, name, ids, dt):
        return self.T_read.copy()

    def write_data(self, mesh, name, ids, values):
        self.P = np.array(values, dtype=float)

    def advance(self, dt):
        self.t_in += dt
        self._read_cp = self._complete = False
        if self.t_in < self.window * (1 - 1e-12):
            return
        t_new = _thermal(self.P, self.T_prev, self.window)
        change = float(np.max(np.abs(t_new - self.T_read)) / np.max(np.abs(t_new)))
        self.it += 1
        self.t_in = 0.0
        if change < self.tol or self.it >= self.max_its:
            self.history.append((self.it, t_new.copy(), self.P.copy()))
            self.T_prev, self.T_read = t_new, t_new
            self.w, self.it = self.w + 1, 0
            self._complete, self._write_cp = True, True
        else:
            self.T_read = self.omega * t_new + (1.0 - self.omega) * self.T_read
            self._read_cp = True

    def finalize(self):
        pass


WINDOW, N_WINDOWS, SUBSTEP = 2e-3, 4, 1e-3


def _precice_run(adapter_cls=PreciceAdapter):
    st = _slab_stepper("backward-euler")
    st.initialize(SUBSTEP)
    fmap = CellFieldMap.from_grid(SLAB)
    fake = FakeSerialImplicitParticipant(WINDOW, N_WINDOWS)
    ad = adapter_cls(fake, st, "Neutronics-Mesh", fmap, reads={"Temperature": "temperature"},
                     writes={"Power": fission_rate_density}, max_step=SUBSTEP)
    windows = ad.run()
    return st, fake, windows


def _handwritten_implicit_loop():
    """The same coupling written directly on save_state / restore_state."""
    st = _slab_stepper("backward-euler")
    st.initialize(SUBSTEP)
    fmap = CellFieldMap.from_grid(SLAB)
    t_read = np.full(fmap.n, T0)
    t_prev = t_read.copy()
    out = []
    for _ in range(N_WINDOWS):
        snap = st.save_state()
        for it in range(1, 61):
            if it > 1:
                st.restore_state(snap)
            for _ in range(2):
                st.set_input("temperature", fmap.scatter(t_read))
                st.advance(SUBSTEP)
            p = fmap.gather(st.fission_rate_density())
            t_new = _thermal(p, t_prev, WINDOW)
            change = float(np.max(np.abs(t_new - t_read)) / np.max(np.abs(t_new)))
            if change < 1e-9:
                out.append((it, t_new.copy(), p.copy()))
                t_prev, t_read = t_new, t_new
                break
            t_read = 0.5 * t_new + 0.5 * t_read
    return st, out


def test_precice_adapter_reproduces_the_handwritten_implicit_loop():
    st, fake, windows = _precice_run()
    ref_st, ref = _handwritten_implicit_loop()
    assert len(fake.history) == len(ref) == len(windows) == N_WINDOWS
    for (it, t, p), (it_r, t_r, p_r), w in zip(fake.history, ref, windows):
        assert it == it_r == w.iterations > 2        # the windows were iterated
        assert np.array_equal(t, t_r) and np.array_equal(p, p_r)
    assert st.time == pytest.approx(N_WINDOWS * WINDOW, rel=1e-12)
    assert _distance(st, ref_st) == 0.0
    assert st.power > 1.02                           # the insertion bites (1.046)
    assert fake.history[-1][1].max() > T0 + 1.0      # and heats the fuel


def test_broken_read_checkpoint_ignored_marches_past_the_window():
    class Ignoring(PreciceAdapter):
        def __post_init__(self):
            super().__post_init__()
            self.controller.restore = lambda label="window": None
    st, fake, windows = _precice_run(Ignoring)
    assert st.time > N_WINDOWS * WINDOW * 1.5


def _partner(fields, state, dt):
    t_new = _thermal(fields["power"], state["T_prev"], dt)
    return {"temperature": t_new}, {"T_prev": t_new}


def _moose_app(fail_from=None, device="cpu"):
    """``fail_from``: the first solver step that starts at this time fails
    (once), after having moved the state -- as a step that diverges does."""
    st = _slab_stepper("backward-euler", device=device)
    st.initialize(SUBSTEP)
    app = MooseExternalApp(st, CellFieldMap.from_grid(SLAB),
                           fields_in={"temperature": "temperature"},
                           fields_out={"power": fission_rate_density}, max_step=SUBSTEP)
    if fail_from is not None:
        fired, advance = [False], st.advance

        def flaky(dt):
            start = st.time
            out = advance(dt)
            if not fired[0] and abs(start - fail_from) < 1e-15:
                fired[0] = True
                raise RuntimeError("injected non-convergence")
            return out
        st.advance = flaky
    return app


def _moose_run(app, dts):
    n = app.field_map.n
    start = {"fields": {"temperature": np.full(n, T0), "power": np.zeros(n)},
             "T_prev": np.full(n, T0)}
    return moose_reference_loop(app, _partner, dts, to_app={"temperature": "temperature"},
                                from_app={"power": "power"}, partner_state=start,
                                fixed_point_tol=1e-9, fixed_point_max_its=60,
                                dtmin=WINDOW / 64)


def test_moose_loop_reaches_the_precice_solution():
    app = _moose_app()
    records, fields, _ = _moose_run(app, [WINDOW] * N_WINDOWS)
    _, fake, _ = _precice_run()
    assert [r.iterations > 2 for r in records] == [True] * N_WINDOWS
    t_pc, p_pc = fake.history[-1][1], fake.history[-1][2]
    assert np.max(np.abs(fields["temperature"] - t_pc)) / t_pc.max() < 1e-9   # 2e-11
    assert np.max(np.abs(fields["power"] - p_pc)) / p_pc.max() < 1e-9         # 6e-11


def test_moose_cut_back_equals_a_clean_run_with_the_cut_widths():
    """The first solver step of window 2 fails: MOOSE restores the backup
    and retries window 2 at half width, then the other half. A clean run
    with those widths must be identical."""
    failing = _moose_app(fail_from=WINDOW)
    rec_f, fields_f, _ = _moose_run(failing, [WINDOW] * 3)
    assert [r.failures for r in rec_f] == [0, 1, 0, 0]
    clean = _moose_app()
    rec_c, fields_c, _ = _moose_run(clean, [WINDOW, WINDOW / 2, WINDOW / 2, WINDOW])
    assert [r.dt for r in rec_f] == [r.dt for r in rec_c]
    assert np.array_equal(fields_f["temperature"], fields_c["temperature"])
    assert _distance(failing.stepper, clean.stepper) == 0.0


def test_broken_restore_leaks_the_failed_attempt():
    """restore() a no-op: the failed attempt (and every repeated fixed-point
    iteration) stays in the state -- the march runs ahead in time, or the
    fixed point never settles and the cut-back hits dtmin."""
    failing = _moose_app(fail_from=WINDOW)
    failing.restore = lambda data: None
    clean = _moose_app()
    _moose_run(clean, [WINDOW, WINDOW / 2, WINDOW / 2, WINDOW])
    try:
        _moose_run(failing, [WINDOW] * 3)
    except RuntimeError:
        return                                   # cut below dtmin: detected
    assert failing.stepper.time > clean.stepper.time * 1.2


def test_controller_windows_and_protocol():
    st = _slab_stepper("backward-euler")
    st.initialize(SUBSTEP)
    ctl = RollbackController(st, max_step=SUBSTEP)
    ctl.begin_window(WINDOW)
    first = [s.power for s in ctl.advance_window()]
    with pytest.raises(RuntimeError, match="retry_window"):
        ctl.advance_window()
    ctl.retry_window()
    again = [s.power for s in ctl.advance_window()]
    assert first == again and len(first) == 2
    rec = ctl.accept_window()
    assert (rec.iterations, rec.steps) == (2, 2) and ctl.stats.restores == 1
    with pytest.raises(TypeError):
        RollbackController(object())


def test_gpu_rollback_and_serialized_restart():
    """The same identities on the GPU: device-array checkpoints (deep copies
    on the device) and host-serialized bytes restored onto the device."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")

    def make():
        s = TransientSNSolver(TGRID, None, TKIN, bc="vacuum", engine_cls=TriSNTransportSolver,
                              n_polar=2, n_azi=8, scheme="scb", engine="levels",
                              scattering_order=2, device="gpu")
        st = SNTransientStepper(s, tol_step=1e-10, steady_kwargs=STEADY)
        st.set_problem(_tri_problem_same, with_inputs=True)
        return st
    dt = 0.01
    assert _distance(_march_with_rollback(make, dt), _march(make, dt, 4)) == 0.0
    first = _march(make, dt, 2)
    data = first.state_to_bytes()
    first.advance(dt)
    fresh = make()
    fresh.initialize(dt)
    snap = fresh.state_from_bytes(data)
    assert type(snap["_phi"][0]).__module__.startswith("cupy")
    fresh.restore_state(snap)
    fresh.advance(dt)
    assert _distance(fresh, first) == 0.0


def test_gpu_moose_coupling_with_cut_back():
    """The coupled path on the GPU: host field transfers into a device solver,
    byte backups restored onto the device, a failed step cut back. The cut-back
    run must equal a clean GPU run with the cut widths, and the coupled answer
    must equal the CPU one to the fixed-point tolerance."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    failing = _moose_app(fail_from=WINDOW, device="gpu")
    rec_f, fields_f, _ = _moose_run(failing, [WINDOW] * 3)
    assert [r.failures for r in rec_f] == [0, 1, 0, 0]
    assert type(failing.stepper.flux[0]).__module__.startswith("cupy")
    clean = _moose_app(device="gpu")
    rec_c, fields_c, _ = _moose_run(clean, [WINDOW, WINDOW / 2, WINDOW / 2, WINDOW])
    assert [r.dt for r in rec_f] == [r.dt for r in rec_c]
    assert np.array_equal(fields_f["temperature"], fields_c["temperature"])
    assert _distance(failing.stepper, clean.stepper) == 0.0
    cpu = _moose_app()
    _, fields_cpu, _ = _moose_run(cpu, [WINDOW, WINDOW / 2, WINDOW / 2, WINDOW])
    for name in ("temperature", "power"):
        ref = fields_cpu[name]
        assert np.max(np.abs(fields_f[name] - ref)) / np.max(np.abs(ref)) < 1e-8
