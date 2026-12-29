"""Transient triangular S_N on prisms with the level-scheduled sweep
(``engine="levels"``, the GPU engine; here on NumPy unless
``GARNET_TEST_DEVICE=gpu``).

Two-group core of 4 x 4 x 2 triangles x 3 layers (fuel, a reflector row,
column and bottom layer), vacuum, a 2 x 4 product quadrature (8 directions;
4 x 8, 32 directions, with P2 scattering).
Checks:

* one within-group step solve (``t_solve_group``) with a fixed source, a
  fixed time source theta * psi_old (random, per ordinate and corner) and
  theta = 0.5 /cm against the LU engine's prefactored operators: the same
  discrete equations, swept independently, agree to 1e-13 (measured 7e-16 to
  1.3e-15 relative, scalar and angular flux) for step and SCB with 3 and 6
  corners. With P2 scattering (the LU engine's transient path is isotropic)
  the reference is a source iteration on the LU engine's factors written out
  here: 1e-13 (measured 1.5e-15 to 3.4e-15) for the scalar flux and the
  moments, whose P1/P2 part is 7 % of the scalar flux;
* whole transients (a thermal nu*Sigma_f step, P(0.03 s) = 1.31): the levels
  engine reproduces the LU engine, backward Euler and BDF2, step and SCB
  (three and six corners), to 1e-10 in power (measured 4e-14 to 1.4e-13, and
  1.3e-11 where one step took one sweep more) with the same sweep counts, and
  to 5e-10 with the step CMFD (measured 7e-11 to 1.2e-10): the step tolerance
  (tol_step 1e-10) is the floor, not the engines;
* the step CMFD (``t_cmfd_factor`` on ``_cmfd_matrix_3d``) reaches the same
  P(t) as the plain fixed point in fewer sweeps (5-7 per step instead of
  16-24);
* a null transient holds P = 1 to 1e-10 (measured 4.5e-13; isotropic and P2,
  step and SCB);
* an in-place material update (a moving absorber blend) equals rebuilding the
  engine every step, step and SCB, isotropic and P2 (bit for bit here);
* a checkpoint / restore on the levels engine (``SNTransientStepper``, BDF2,
  P2, materials changing every step) repeats the steps bit for bit;
* the model API: ``TriReactor`` (an extruded ``HexLattice``)
  ``.transient(method="sn", transport=SN(engine="levels"))`` equals the same
  call with ``engine="lu"`` to 5e-10 (measured 3.1e-11; 6 sweeps per step
  with the step CMFD against 12-15 for the LU engine's plain fixed point).

Broken on purpose (each fails, see the ``broken`` tests; margins measured
2026-12-26): the SCB time source spread over three corners on a six-corner
prism (the former constant) misses the LU group solve by 0.31; the time
source dropped misses it by 0.33 (step) / 0.31 (SCB); the time source
averaged over the corners of each cell misses by 3.0e-3; the P2 seed without
the anisotropic source drifts the null transient by 3.1e-3; stale sweep
tables after an in-place update miss the rebuild by 0.063 (step) / 0.059
(SCB); the step CMFD fitted to a sweep without the time source does not
converge; the carried angular-flux history left out of the checkpoint makes
the repeated step diverge. Restoring the former refusal (``_t_check``
raising on prisms) fails every test that marches the levels engine.
"""

import os

import numpy as np
import pytest

from garnet import Kinetics, Material, TimeControl, TransientSNSolver
from garnet.backend import asnumpy, get_backend
from garnet.sn_stepper import SNTransientStepper
from garnet.tri import TriGrid
from garnet.tri_sn import TriSNTransportSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
#: a levels run against a second run of the same code: exact on the CPU
SAME = dict(rtol=0, atol=0) if DEVICE == "cpu" else dict(rtol=1e-9, atol=0)
#: the levels engine against the LU engine: one group solve, and a transient
GROUP_TOL = 1e-13 if DEVICE == "cpu" else 1e-11
POWER_TOL = 1e-10 if DEVICE == "cpu" else 1e-9
CMFD_TOL = 5e-10 if DEVICE == "cpu" else 2e-9

KIN = Kinetics(velocities=[2.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
STEADY = dict(tol_k=1e-12, tol_source=1e-11)


def _mat(name, st, s0, s1, nsf, chi=(1.0, 0.0)):
    st, s0, s1 = np.array(st), np.array(s0), np.array(s1)
    return Material(name=name, diffusion=list(1 / (3 * st)), sigma_a=list(st - s0.sum(1)),
                    nu_sigma_f=list(nsf), sigma_s=s0.tolist(), total=list(st), chi=list(chi),
                    sigma_s_moments=np.array([s0, s1]))


FUEL_S0, FUEL_S1 = [[0.40, 0.05], [0.0, 1.05]], [[0.12, 0.01], [0.0, 0.25]]
FUEL = _mat("fuel", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.20])
FUEL_UP = _mat("fuel+", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.2004])
REFL = _mat("refl", [0.6, 1.8], [[0.50, 0.09], [0.0, 1.76]], [[0.20, 0.02], [0.0, 0.50]],
            [0.0, 0.0], chi=(0.0, 0.0))
ABS = _mat("abs", [0.6, 3.0], [[0.45, 0.05], [0.0, 1.5]], [[0.10, 0.01], [0.0, 0.2]],
           [0.0, 0.0], chi=(0.0, 0.0))
BASE, PERT = [FUEL, REFL, ABS], [FUEL_UP, REFL, ABS]
GRID = TriGrid(shape=(4, 4, 2, 3), side=2.0, height=6.0)
MMAP = np.zeros(GRID.shape, int)
MMAP[:1] = 1
MMAP[:, :1] = 1
MMAP[..., 0] = 1
SN = dict(n_polar=1, n_azi=4)
SN_PL = dict(n_polar=2, n_azi=8)          # integrates the P2 harmonics exactly


def _sn(order):
    return SN_PL if order else SN
#: (scheme, axial_corners): step, SCB with three and with six corners
SCHEMES = [("step", 2), ("scb", 1), ("scb", 2)]
SCHEME_IDS = ["step", "scb3", "scb6"]


def _step(t):
    return (BASE if t <= 0 else PERT, MMAP)


def _run(problem=_step, engine="levels", scheme="scb", ac=2, order=0, accel="auto",
         time_scheme="backward-euler", t_end=0.03, scb_form="cell", tol_step=1e-10, **kw):
    s = TransientSNSolver(GRID, problem, KIN, bc="vacuum", engine_cls=TriSNTransportSolver,
                          device=DEVICE if engine == "levels" else "cpu", scheme=scheme,
                          engine=engine, axial_corners=ac, scattering_order=order,
                          step_acceleration=accel, scb_form=scb_form, **_sn(order))
    return s.solve(t_end, 0.01, tol_step=tol_step, steady_kwargs=STEADY,
                   time=TimeControl(scheme=time_scheme), **kw)


# ------------------------------------------------------------------ one group solve
THETA = [0.3, 0.5]


def _engine(engine, scheme, ac, order=0):
    """With one source per cell (the corner form: test_tri_sn_corner_form.py)."""
    return TriSNTransportSolver(GRID, BASE, MMAP, bc="vacuum", scheme=scheme, engine=engine,
                                axial_corners=ac, scattering_order=order,
                                device=DEVICE if engine == "levels" else "cpu",
                                sigma_t_shift=THETA, scb_form="cell", **_sn(order))


def _inputs(eng):
    """A fixed source and a random positive psi_old in the scheme's layout."""
    rng = np.random.default_rng(7)
    q = rng.uniform(0.5, 1.5, eng.N)
    if eng.scheme == "scb":
        d = eng._scb
        psi_old = rng.uniform(0.5, 1.5, (eng.M, d["K"], d["nc"]))
    else:
        psi_old = rng.uniform(0.5, 1.5, (eng.M, eng.N))
    return q, psi_old


def _levels_group_solve(scheme, ac, order=0, g=1):
    lv = _engine("levels", scheme, ac, order)
    lv.t_setup(THETA)
    q, psi_old = _inputs(lv)
    state = lv.t_state0()[g]
    xp = get_backend(DEVICE)
    phi, psi, state = lv.t_solve_group(g, q, xp.asarray(psi_old), 1e-14, None, state)
    mom = None if not order else asnumpy(state["mom"][g])
    return asnumpy(phi).ravel(), asnumpy(psi), mom


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("scheme,ac", SCHEMES, ids=SCHEME_IDS)
def test_group_solve_matches_the_lu_engine(scheme, ac):
    lu = _engine("lu", scheme, ac)
    lu.t_setup(THETA)
    q, psi_old = _inputs(lu)
    phi_lu, psi_lu, _ = lu.t_solve_group(1, q, psi_old, 1e-14, None, None)
    phi, psi, _ = _levels_group_solve(scheme, ac)
    assert psi.shape == psi_lu.shape
    assert _rel(phi, phi_lu.ravel()) < GROUP_TOL
    assert _rel(psi, psi_lu) < GROUP_TOL


def _lu_pl_reference(scheme, ac, order=2, g=1):
    """The P_L group solve on the LU engine's factors, by plain source
    iteration: psi_m = L_m^-1 [(q + ss phi + sum_j (2l+1) R_j(O_m) c_j mom_j)
    measure + theta psi_old_m measure] per cell (step) or corner (SCB)."""
    eng = _engine("lu", scheme, ac, order)
    q, psi_old = _inputs(eng)
    eng._ensure_group(g)
    theta, ss = THETA[g], eng.ss_self[g].reshape(-1)
    selfl = [(j, eng._scat_l[l - 1][g][g]) for j, l in enumerate(eng._mom_l)
             if eng._scat_l[l - 1][g][g] is not None]
    J, M, N, meas = len(eng._mom_l), eng.M, eng.N, eng._measure
    phi, mom = np.zeros(N), np.zeros((J, N))
    for _ in range(400):
        S = np.zeros((J, N))
        for j, c in selfl:
            S[j] = c * mom[j]
        src = (q + ss * phi)[None, :] + eng._expand(S)          # (M, N)
        if scheme == "scb":
            d = eng._scb
            ac_, K, nco = d["ac"], d["K"], d["nc"]
            psi = np.stack([eng._lu(g, m)(
                (np.repeat(src[m, ac_][:, None], nco, 1) + theta * psi_old[m]).ravel()
                * (meas / nco)).reshape(K, nco) for m in range(M)])
            cell = np.zeros((M, N))
            cell[:, ac_] = psi.mean(2)
        else:
            psi = np.stack([eng._lu(g, m)(np.where(
                eng._act_flat, (src[m] + theta * psi_old[m]) * meas, 0.0)) for m in range(M)])
            cell = psi
        phi_new, mom_new = eng.w @ cell, eng._Rw @ cell
        done = np.max(np.abs(phi_new - phi)) < 1e-16 * np.max(np.abs(phi_new))
        phi, mom = phi_new, mom_new
        if done:
            break
    return phi, mom


@pytest.mark.parametrize("scheme,ac", SCHEMES, ids=SCHEME_IDS)
def test_p2_group_solve_matches_a_source_iteration_on_the_lu_factors(scheme, ac):
    phi_ref, mom_ref = _lu_pl_reference(scheme, ac)
    phi, _, mom = _levels_group_solve(scheme, ac, order=2)
    assert np.max(np.abs(mom_ref)) > 1e-2 * np.max(np.abs(phi_ref))   # P2 matters
    assert _rel(phi, phi_ref) < GROUP_TOL
    assert _rel(mom, mom_ref) < GROUP_TOL


def _broken_group_miss(monkeypatch, scheme, ac, writer):
    lu = _engine("lu", scheme, ac)
    lu.t_setup(THETA)
    q, psi_old = _inputs(lu)
    phi_lu, _, _ = lu.t_solve_group(1, q, psi_old, 1e-14, None, None)
    monkeypatch.setattr(TriSNTransportSolver, "_t_time_source", writer)
    phi, _, _ = _levels_group_solve(scheme, ac)
    return _rel(phi, phi_lu.ravel())


def test_broken_three_corner_time_source_misses_the_lu_engine(monkeypatch):
    """The former SCB constant (a cell's time source over three corners) on a
    six-corner prism."""
    def three_corners(self, g, psi_old):
        nco = self._scb["nc"]
        self._bufs["IF"][...] = (psi_old * (float(self.sigma_t_shift[g]) * self._measure
                                            / 3.0)).reshape(self.M * self._scb["K"], nco)

    assert _broken_group_miss(monkeypatch, "scb", 2, three_corners) > 1e-2   # 0.31


@pytest.mark.parametrize("scheme,ac", [("step", 2), ("scb", 2)], ids=["step", "scb6"])
def test_broken_dropped_time_source_misses_the_lu_engine(monkeypatch, scheme, ac):
    write = TriSNTransportSolver._t_time_source
    assert _broken_group_miss(monkeypatch, scheme, ac,
                              lambda self, g, p: write(self, g, 0.0 * p)) > 1e-2


def test_broken_corner_averaged_time_source_misses_the_lu_engine(monkeypatch):
    write = TriSNTransportSolver._t_time_source

    def averaged(self, g, psi_old):
        write(self, g, psi_old.mean(axis=2, keepdims=True) + 0.0 * psi_old)

    assert _broken_group_miss(monkeypatch, "scb", 2, averaged) > 1e-4      # 3.0e-3


# ------------------------------------------------------------------ whole transients
@pytest.mark.parametrize("time_scheme", ["backward-euler", "bdf2"])
@pytest.mark.parametrize("scheme,ac", SCHEMES, ids=SCHEME_IDS)
def test_levels_transient_reproduces_the_lu_engine(scheme, ac, time_scheme):
    lu = _run(engine="lu", scheme=scheme, ac=ac, time_scheme=time_scheme)
    lv = _run(scheme=scheme, ac=ac, time_scheme=time_scheme, accel="none")
    assert lv.power[-1] > 1.25                                 # the step matters
    np.testing.assert_allclose(lv.power, lu.power, rtol=0, atol=POWER_TOL)
    if scheme == "scb" and ac == 2:                           # the CMFD default too
        cm = _run(scheme=scheme, ac=ac, time_scheme=time_scheme)
        np.testing.assert_allclose(cm.power, lu.power, rtol=0, atol=CMFD_TOL)


@pytest.mark.parametrize("scheme,ac", [("step", 2), ("scb", 2)], ids=["step", "scb6"])
def test_step_cmfd_reaches_the_same_steps_in_fewer_sweeps(scheme, ac):
    plain = _run(scheme=scheme, ac=ac, accel="none")
    cmfd = _run(scheme=scheme, ac=ac, accel="cmfd")
    np.testing.assert_allclose(cmfd.power, plain.power, rtol=0, atol=CMFD_TOL)
    assert max(cmfd.step_iterations) <= 10 < min(plain.step_iterations)


def _two_level(monkeypatch, b=2, transform=None):
    """A levels transient with the two-grid step CMFD on an 8 x 8 x 2 x 3 lattice
    (a fuel block in reflector); returns the result, the engine's aggregation
    and the GMRES iterations of its coarse steps. ``transform`` edits the
    aggregation (the broken case)."""
    grid = TriGrid(shape=(8, 8, 2, 3), side=2.0, height=6.0)
    mmap = np.zeros(grid.shape, int)
    mmap[:2] = 1
    mmap[..., 0] = 1
    seen, its = {}, []
    build = TriSNTransportSolver._cmfd_aggregation
    step = TransientSNSolver._cmfd_step

    def aggregation(self, b=None):
        out = build(self, b)
        seen["agg"], seen["shape"] = out, self.grid.shape
        return out if transform is None else transform(out)

    def logged(self, *args):
        out = step(self, *args)
        its.append(self._cmfd_events[-1])
        return out

    monkeypatch.setattr(TriSNTransportSolver, "_cmfd_aggregation", aggregation)
    monkeypatch.setattr(TransientSNSolver, "_cmfd_step", logged)
    kw = {} if b is None else dict(cmfd_two_level=b)
    s = TransientSNSolver(grid, lambda t: (BASE if t <= 0 else PERT, mmap), KIN, bc="vacuum",
                          engine_cls=TriSNTransportSolver, device=DEVICE, engine="levels",
                          step_acceleration="cmfd", **SN, **kw)
    r = s.solve(0.02, 0.01, tol_step=1e-10, steady_kwargs=STEADY)
    return r, seen, its


def test_two_grid_step_cmfd_on_prisms(monkeypatch):
    """``cmfd_two_level`` on prisms (refused until 2026-12-28): b x b rhombus
    blocks of one layer each. The same coarse system as the default (per-group
    3-D LU as the preconditioner), so the same power and sweeps per step; every
    coarse solve converges."""
    with monkeypatch.context() as m:
        ref, _, _ = _two_level(m, b=None)
    with monkeypatch.context() as m:
        r, seen, its = _two_level(m)
    assert ref.power[-1] > 1.001
    np.testing.assert_allclose(r.power, ref.power, rtol=0, atol=CMFD_TOL)
    assert max(abs(np.subtract(r.step_iterations, ref.step_iterations))) <= 1
    assert its and {e[0] for e in its} == {"ok"}, its
    # 4 x 4 blocks in each of the 3 layers, 8 triangles each, none across layers
    agg = seen["agg"]["agg"].reshape(seen["shape"])
    assert seen["agg"]["NC"] == 48 and np.all(seen["agg"]["count"] == 8)
    layer = [set(agg[..., k].ravel()) for k in range(3)]
    assert not (layer[0] & layer[1] or layer[1] & layer[2] or layer[0] & layer[2])


def test_broken_two_grid_with_scrambled_blocks_needs_more_iterations(monkeypatch):
    """The blocks do the work: with the cells dealt to them at random the
    coarse correction is useless and GMRES takes at least 1.5 times the
    iterations (the answer, a Krylov solve of the same system, stays)."""
    def scramble(a):
        agg = np.random.default_rng(0).permutation(a["agg"])
        return dict(a, agg=agg)

    with monkeypatch.context() as m:
        good = _two_level(m)[2]
    with monkeypatch.context() as m:
        bad = _two_level(m, transform=scramble)[2]
    n = min(len(good), len(bad))
    assert sum(e[1] for e in bad[:n]) >= 1.5 * sum(e[1] for e in good[:n]), (good, bad)


def test_broken_cmfd_without_the_time_source_does_not_converge(monkeypatch):
    fit = TriSNTransportSolver.t_cmfd_factor
    write = TriSNTransportSolver._t_time_source

    def without_time_source(self, g, src, psi_old, state):
        monkeypatch.setattr(TriSNTransportSolver, "_t_time_source",
                            lambda self_, g_, p_: write(self_, g_, 0.0 * p_))
        try:
            return fit(self, g, src, psi_old, state)
        finally:
            monkeypatch.setattr(TriSNTransportSolver, "_t_time_source", write)

    monkeypatch.setattr(TriSNTransportSolver, "t_cmfd_factor", without_time_source)
    with pytest.raises(RuntimeError, match="did not converge"):
        _run(scheme="scb", ac=2, accel="cmfd")


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("scheme,ac", [("step", 2), ("scb", 1), ("scb", 2)],
                         ids=SCHEME_IDS)
def test_null_transient_holds(scheme, ac, order):
    r = _run(lambda t: (BASE, MMAP), scheme=scheme, ac=ac, order=order)
    np.testing.assert_allclose(r.power, 1.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("ac", [1, 2])
def test_null_transient_holds_with_corner_sources(ac, order):
    r = _run(lambda t: (BASE, MMAP), ac=ac, order=order, scb_form="corner", tol_step=2e-9)
    np.testing.assert_allclose(r.power, 1.0, rtol=0, atol=2e-9)


def test_broken_isotropic_seed_drifts(monkeypatch):
    seed = TriSNTransportSolver.t_seed_psi

    def without_anisotropic_source(self, g, src, state):
        saved = self._last_moments
        self._last_moments = [np.zeros_like(m) for m in saved]
        try:
            return seed(self, g, src, state)
        finally:
            self._last_moments = saved

    monkeypatch.setattr(TriSNTransportSolver, "t_seed_psi", without_anisotropic_source)
    r = _run(lambda t: (BASE, MMAP), scheme="scb", ac=2, order=2, accel="none")
    assert np.abs(r.power - 1.0).max() > 1e-6                  # 3.1e-3


# ------------------------------------------------------------------ material updates
MIXM = np.full(GRID.shape, -1)
MIXM[2, 1:3] = 2                                             # an absorber strip


def _moving_blend(t):
    w = np.zeros(GRID.shape)
    w[2, 1:3] = 0.1 + 4.0 * max(t, 0.0)                      # a new array every step
    return BASE, MMAP, MIXM, w


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_in_place_update_equals_rebuilding_the_engine(scheme, order):
    fast = _run(_moving_blend, scheme=scheme, order=order, update_in_place=True)
    slow = _run(_moving_blend, scheme=scheme, order=order, update_in_place=False)
    assert fast.power[-1] < 0.99                             # the absorber bites
    np.testing.assert_allclose(fast.power, slow.power, rtol=0, atol=1e-10)


def test_broken_stale_sweep_tables_miss_the_rebuild(monkeypatch):
    slow = _run(_moving_blend, update_in_place=False)
    monkeypatch.setattr(TriSNTransportSolver, "_refresh_lv_tables", lambda self: None)
    fast = _run(_moving_blend, update_in_place=True, accel="none")
    assert np.abs(fast.power - slow.power).max() > 1e-6        # 0.059


# ------------------------------------------------------------------ checkpoint / restore
def _checkpoint_roundtrip():
    def ramp(t):                                             # new materials every step
        f = 1.0 + 0.001 * max(t, 0.0) / 0.01
        fuel = _mat("fuel*", [0.5, 1.2], FUEL_S0, FUEL_S1, [0.008, 0.20 * f])
        return [fuel, REFL, ABS], MMAP

    s = TransientSNSolver(GRID, ramp, KIN, bc="vacuum", engine_cls=TriSNTransportSolver,
                          device=DEVICE, scheme="scb", engine="levels", axial_corners=2,
                          scb_form="cell", scattering_order=2, **SN_PL)
    st = SNTransientStepper(s, tol_step=1e-10, steady_kwargs=STEADY, time_scheme="bdf2")
    st.initialize(0.01)
    st.advance(0.01)
    snap = st.save_state()
    first = []
    for _ in range(2):
        st.advance(0.01)
        first.append((st.power, [asnumpy(p).copy() for p in st.flux]))
    st.restore_state(snap)
    for p_ref, flux_ref in first:
        st.advance(0.01)
        np.testing.assert_allclose(st.power, p_ref, **SAME)
        for a, b in zip(st.flux, flux_ref):
            np.testing.assert_allclose(asnumpy(a), b, **SAME)
    assert first[-1][0] > 1.2                                # the ramp moves the power (1.51)


def test_checkpoint_restore_repeats_the_steps_bit_for_bit():
    """In-place material updates every step, P2 moments held by the engine
    state, six-corner SCB, BDF2."""
    _checkpoint_roundtrip()


def test_broken_checkpoint_without_the_psi_history_does_not_repeat(monkeypatch):
    """The time scheme's carried angular flux left out of the checkpoint: the
    repeated step starts from the discarded steps' history and does not
    converge. (Leaving out ``_psi`` alone changes nothing -- the march reads
    psi_old from that history -- and the engine-held P2 moments only seed
    the iteration: 8e-15.)"""
    keys = tuple(k for k in SNTransientStepper._STATE_KEYS if k != "_sch_psi")
    monkeypatch.setattr(SNTransientStepper, "_STATE_KEYS", keys)
    with pytest.raises((AssertionError, RuntimeError)):
        _checkpoint_roundtrip()


# ------------------------------------------------------------------ model API
def test_model_transient_runs_on_the_levels_engine():
    from garnet import SN as SNOptions
    from garnet import HexLattice

    fuel = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                    nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                    chi=[1.0, 0.0])
    hot = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.0805],
                   nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                   chi=[1.0, 0.0])
    kin = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, fuel)
    lattice.extrude(20.0, 2)
    model = lattice.set_kinetics(kin).build()
    out = {}
    for engine in ("levels", "lu"):
        r = model.transient(0.02, 0.005, method="sn", device=DEVICE if engine == "levels"
                            else "cpu",
                            transport=SNOptions(n_polar=1, n_azi=4, scheme="scb",
                                                engine=engine),
                            materials_at=lambda t: {"fuel": hot} if t > 0.005 else {},
                            tol_step=1e-10, steady_kwargs=STEADY)
        out[engine] = np.asarray(r.power)
    assert 0.0 < out["levels"][-1] < 0.999                      # the step lowers the power
    np.testing.assert_allclose(out["levels"], out["lu"], rtol=0, atol=CMFD_TOL)
