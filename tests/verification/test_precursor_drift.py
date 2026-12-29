"""Moving precursors (liquid fuel): garnet.precursor_drift and the diffusion
steady state and transient that carry it (added 2026-12-11; plan:
docs/model_api_expansion_plan.md, "Future: moving precursors").

* The upwind precursor operator converges at first order to the analytic
  1-D profile with a delay-line loop (cell averages of beta S/lambda +
  (C_in - beta S/lambda) exp(-lambda x/u), the inlet closed through the loop).
* The steady drift k-loss of a flat-flux slab (one group, large D, reflective)
  matches the analytic 1 - sum_i beta_i (1 - f_i), f_i the share of family i
  decaying in the core: 204.8 pcm with six U-235 families.
* An independent dense model (block eigenproblem and backward-Euler block
  solves of flux and precursors, its own 1-D upwind and loop) matches the
  steady k to 1e-12 and the transient power and precursors to 1e-9.
* Zero velocity is today's solver bit for bit; null transients with flow and
  loop stay flat; backward Euler and BDF2 keep their orders with flow (the
  loop delay off the step grid: interpolated returns).
* Checkpoints carry the delay line (restore is exact, a drift checkpoint is
  refused by a stepper without flow); Model.stepper takes the velocity from
  coupled inputs (the MOOSE path).

Broken on purpose (results/precursor-drift): the flow direction reversed in
the operator, the loop decay dropped, the drift left out of the initial
steady state -- each fails a test here.
"""

import math

import numpy as np
import pytest
import scipy.linalg as sla

from garnet import AdaptiveBDF, Kinetics, Material, Model, TimeControl
from garnet.diffusion_stepper import DiffusionTransientStepper
from garnet.grid import Grid
from garnet.precursor_drift import DelayLine, ExternalLoop, PrecursorFlow, coupled_flow
from garnet.solver import DiffusionEigenSolver
from garnet.stencil import BC_REFLECTIVE
from garnet.transient import (TransientSDPNSolver, TransientSNSolver, TransientSPNSolver,
                              TransientSolver)

BETA6 = np.array([0.00021, 0.00141, 0.00127, 0.00255, 0.00074, 0.00027])
LAM6 = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)


def _uniform(grid, u, axis=0):
    v = np.zeros((3,) + tuple(grid.shape))
    v[axis] = u
    return v


# ------------------------------------------------------------- the operator
def _profile_error(n, reverse=False):
    L, u, lam, beta, tau = 100.0, 20.0, 0.5, 0.003, 3.0
    grid = Grid((n, 1, 1), (L, 1.0, 1.0))
    flow = PrecursorFlow(grid, _uniform(grid, -u if reverse else u),
                         loop=ExternalLoop(transit_time=tau))
    (c,), (c_out,), (c_in,) = flow.steady_precursors([beta], [lam], np.ones(n))
    a, b = math.exp(-lam * L / u), math.exp(-lam * tau)
    c_out_exact = beta / lam * (1 - a) / (1 - a * b)
    x0 = np.arange(n) * L / n
    k = lam / u
    average = beta / lam + (b * c_out_exact - beta / lam) * (
        np.exp(-k * x0) - np.exp(-k * (x0 + L / n))) / (k * L / n)
    return np.abs(c.ravel() - average).max() / average.max(), abs(c_out / c_out_exact - 1)


def test_upwind_profile_converges_to_the_analytic_loop_solution():
    errors = [_profile_error(n) for n in (50, 100, 200)]
    profile = [e for e, _ in errors]
    assert profile[-1] < 6e-3
    # first order: halving dx halves the error
    for coarse, fine in zip(profile, profile[1:]):
        assert 1.8 < coarse / fine < 2.2
    assert errors[-1][1] < 2e-3                     # the outlet the loop returns


def test_flow_graph_sweep_equals_the_lu_and_the_adjoint_is_exact():
    grid = Grid((5, 4, 3), (5.0, 4.0, 3.0))
    rng = np.random.default_rng(1)
    v = rng.normal(size=(3,) + grid.shape)
    v[0] += 3.0                                     # mostly +x, some recirculation
    with pytest.warns(UserWarning, match="divergence-free"):     # a random field
        flow = PrecursorFlow(grid, v, loop=ExternalLoop(transit_time=0.7))
    x, r = rng.random(flow.n), rng.random(flow.n)
    s, w = 0.9, 0.3
    import scipy.sparse.linalg as spla
    direct = spla.spsolve(flow._matrix(s, w), x)
    np.testing.assert_allclose(flow.solve(s, w, x), direct, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(flow.solve_transposed(s, w, x),
                               spla.spsolve(flow._matrix(s, w).T.tocsc(), x),
                               rtol=1e-12, atol=1e-14)
    c, _, _ = flow.solve_family(s, w, x, 0.0, 0.4)
    y = flow.response_weight(s, w, r, 0.4)
    assert float(r @ c) == pytest.approx(float(y @ x), rel=1e-12)
    # a uniform field has no cycle: one sweep, as many levels as cells along x
    uniform = PrecursorFlow(grid, _uniform(grid, 2.0))
    assert uniform.acyclic and len(uniform.levels) == grid.shape[0]
    assert np.abs(uniform.divergence).max() < 1e-12
    assert uniform.q_in == pytest.approx(2.0 * 4.0 * 3.0)


def test_rz_areas_and_walls():
    grid = Grid((5, 1, 8), (50.0, 1.0, 80.0), geometry="cylindrical")
    flow = PrecursorFlow(grid, _uniform(grid, 10.0, axis=2), loop=ExternalLoop(volume=1e5))
    assert flow.q_out == pytest.approx(math.pi * 50.0**2 * 10.0)
    assert np.abs(flow.divergence).max() < 1e-12
    fluid = np.ones(grid.shape, bool)
    fluid[3:] = False                               # a wall at r = 30 cm
    walled = PrecursorFlow(grid, _uniform(grid, 10.0, axis=2), fluid=fluid)
    assert walled.q_out == pytest.approx(math.pi * 30.0**2 * 10.0)
    assert not walled.moving[3:].any()
    with pytest.raises(ValueError, match="no y flow"):
        PrecursorFlow(grid, _uniform(grid, 1.0, axis=1))


def _same_operator(a, b):
    """Two flows with the same operator, loop weights and checks, bit for bit."""
    for name in ("diag", "inlet", "outlet", "divergence"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert all(np.array_equal(x, y) for x, y in zip(a.face_flows, b.face_flows))
    assert (a.offdiag != b.offdiag).nnz == 0 and a.q_out == b.q_out


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_face_flow_is_face_velocity_times_area_bit_for_bit(geometry):
    """face_flow takes conservative face fluxes as they are: Q = u A gives
    the flow of face_velocity=u bit for bit (walls included). Broken on
    purpose (vf-1): the area applied to face_flow too -> fails."""
    rng = np.random.default_rng(1)
    if geometry == "cartesian":
        grid = Grid((4, 3, 5), (8.0, 3.0, 10.0))
    else:
        grid = Grid((4, 1, 5), (8.0, 1.0, 10.0), geometry="cylindrical")
    nx, ny, nz = grid.shape
    u = [rng.normal(size=(nx + 1, ny, nz)), rng.normal(size=(nx, ny + 1, nz)),
         rng.normal(size=(nx, ny, nz + 1))]
    if geometry == "cylindrical":
        u[1][:] = 0.0
    fluid = np.ones(grid.shape, bool)
    fluid[0, 0, 0] = False
    ref = PrecursorFlow(grid, face_velocity=u, fluid=fluid)
    areas = ref._face_areas()
    flux = PrecursorFlow(grid, face_flow=[f * a for f, a in zip(u, areas)], fluid=fluid)
    _same_operator(flux, ref)


def test_face_flow_refusals():
    grid = Grid((3, 1, 2), (3.0, 1.0, 2.0), geometry="cylindrical")
    q = [np.zeros((4, 1, 2)), np.zeros((3, 2, 2)), np.zeros((3, 1, 3))]
    q[0][0, 0, 0] = 1.0                                  # through the r = 0 axis
    with pytest.raises(ValueError, match="zero area"):
        PrecursorFlow(grid, face_flow=q)
    q[0][:] = 0.0
    q[1][1, 1, 1] = 1.0
    with pytest.raises(ValueError, match="no y flow"):
        PrecursorFlow(grid, face_flow=q)
    with pytest.raises(ValueError, match="exactly one of"):
        PrecursorFlow(grid, face_velocity=q, face_flow=q)
    with pytest.raises(ValueError, match=r"face_flow\[2\] shape"):
        PrecursorFlow(grid, face_flow=[q[0], q[1], np.zeros((3, 1, 2))])


def test_delay_line_follows_the_pumped_volume():
    loop = ExternalLoop(volume=100.0)
    line = DelayLine(loop, [1.0], q_out0=10.0)       # tau = 10 s at the start
    c0, c1 = line.inlet(4.0, 10.0, [0.1])
    assert c1[0] == 0.0 and c0[0] == pytest.approx(math.exp(-1.0))
    for t in range(1, 31):                           # flow halves at t = 10 s
        q = 10.0 if t <= 10 else 5.0
        line.commit(float(t), q, [float(t)])
    # at t = 30 the fuel re-entering left when 100 cm^3 had yet to pass: 20 s ago
    c0, c1 = line.inlet(30.0, 5.0, [0.0])
    assert c0[0] == pytest.approx(10.0) and c1[0] == 0.0
    assert len(line.samples) <= 22                   # older samples were dropped


# ------------------------------------------------- steady state: analytic loss
def _flat_slab_k(n, drop_loop_decay=False):
    L, u, tau = 200.0, 20.0, 8.0
    m = Material(diffusion=[1e4], sigma_a=[0.01], nu_sigma_f=[0.0102],
                 sigma_s=[[0.0]], chi=[1.0])
    grid = Grid((n, 1, 1), (L, 1.0, 1.0))
    kin = Kinetics(velocities=[2e5], beta=BETA6, decay=LAM6, chi_delayed=[1.0])
    flow = PrecursorFlow(grid, _uniform(grid, u), loop=ExternalLoop(transit_time=tau))
    solver = TransientSolver(grid, lambda t: ([m], np.zeros(grid.shape, int)), kin,
                             bc=BC_REFLECTIVE, device="cpu", precursor_flow=flow)
    res = solver.solve(t_end=0.1, dt=0.1, steady_kwargs=TIGHT)
    tc = L / u
    a, b = np.exp(-LAM6 * tc), np.exp(-LAM6 * tau)
    in_core = 1 - (1 - b) * (1 - a) / (LAM6 * tc * (1 - a * b))
    exact = BETA6 @ (1 - in_core)
    return 1 - res.k0 / 1.02, exact, res


def test_steady_drift_k_loss_matches_the_analytic_slab():
    loss_100, exact, _ = _flat_slab_k(100)
    loss_200, _, res = _flat_slab_k(200)
    assert 1e5 * exact == pytest.approx(204.84, abs=0.01)
    assert abs(loss_200 / exact - 1) < 1e-3
    assert 1.8 < abs(loss_100 / exact - 1) / abs(loss_200 / exact - 1) < 2.2
    # the null transient from that state stays put
    assert np.abs(res.power - 1.0).max() < 1e-9


# --------------------------------------------- a dense, independent reference
N, LSLAB = 20, 100.0
D2 = np.array([1.4, 0.4]); SA = np.array([0.010, 0.080]); NSF = np.array([0.006, 0.135])
S12 = 0.018
CHI = np.array([1.0, 0.0])
BETA2, LAM2 = np.array([0.0012, 0.0024]), np.array([0.08, 1.2])
SPEED = np.array([1e7, 2e5])
U, TAU = 20.0, 3.0
GRID = Grid((N, 1, 1), (LSLAB, 1.0, 1.0))
KIN2 = Kinetics(velocities=SPEED, beta=BETA2, decay=LAM2, chi_delayed=CHI)


def _material(scale=1.0):
    sig = np.zeros((2, 2))
    sig[0, 1] = S12
    return Material(diffusion=D2, sigma_a=SA * np.array([1.0, scale]), nu_sigma_f=NSF,
                    sigma_s=sig, chi=CHI)


MATS = [_material(), _material(1.01)]
MAP0 = np.zeros((N, 1, 1), dtype=int)
MAP1 = MAP0.copy()
MAP1[: N // 2] = 1


def _step_problem(t):
    return MATS, (MAP0 if t <= 0.0 else MAP1)


def _flow(u=U):
    return PrecursorFlow(GRID, _uniform(GRID, u), loop=ExternalLoop(transit_time=TAU))


def _dense_reference(dt, steps):
    dx, G, I = LSLAB / N, 2, 2
    n = G * N + I * N

    def diffusion(sa2):
        M = np.zeros((G * N, G * N))
        for g in range(G):
            for j in range(N):
                r = g * N + j
                M[r, r] += (SA[0] + S12) if g == 0 else sa2[j]
                for nb in (j - 1, j + 1):
                    if 0 <= nb < N:
                        M[r, r] += D2[g] / dx**2
                        M[r, g * N + nb] -= D2[g] / dx**2
        M[N:, :N] -= S12 * np.eye(N)
        return M

    def upwind(s):
        A = np.eye(N) * (s + U / dx)
        A[np.arange(1, N), np.arange(N - 1)] = -U / dx
        return A

    F = np.hstack([NSF[g] * np.eye(N) for g in range(G)])
    chi_p = CHI * (1 - BETA2.sum())
    A, B = np.zeros((n, n)), np.zeros((n, n))
    A[:G * N, :G * N] = diffusion(np.full(N, SA[1]))
    for g in range(G):
        B[g * N:(g + 1) * N, :G * N] = chi_p[g] * F
    for i in range(I):
        rows = slice(G * N + i * N, G * N + (i + 1) * N)
        A[rows, rows] = upwind(LAM2[i])
        A[G * N + i * N, G * N + i * N + N - 1] -= U / dx * math.exp(-LAM2[i] * TAU)
        B[rows, :G * N] = BETA2[i] * F
        for g in range(G):
            A[g * N:(g + 1) * N, rows] -= CHI[g] * LAM2[i] * np.eye(N)
    w, V = sla.eig(A, B)
    ok = np.isfinite(w) & (np.abs(w.imag) < 1e-10) & (w.real > 0)
    j = int(np.argmin(np.where(ok, w.real, np.inf)))
    k0, x = 1.0 / w.real[j], V[:, j].real
    x = x / (F @ x[:G * N] / k0).sum()
    phi, C = x[:G * N], x[G * N:].reshape(I, N)
    M1 = diffusion(np.where(np.arange(N) < N // 2, SA[1] * 1.01, SA[1]))
    lag = int(round(TAU / dt))
    outlets, power = [C[:, -1].copy()], [1.0]
    inv = np.repeat(1.0 / (SPEED * dt), N)
    for step in range(1, steps + 1):
        Asys, rhs = np.zeros((n, n)), np.zeros(n)
        Asys[:G * N, :G * N] = M1 + np.diag(inv)
        rhs[:G * N] = inv * phi
        for g in range(G):
            Asys[g * N:(g + 1) * N, :G * N] -= chi_p[g] * F / k0
        for i in range(I):
            rows = slice(G * N + i * N, G * N + (i + 1) * N)
            Asys[rows, rows] = upwind(1.0 / dt + LAM2[i])
            Asys[rows, :G * N] -= BETA2[i] * F / k0
            for g in range(G):
                Asys[g * N:(g + 1) * N, rows] -= CHI[g] * LAM2[i] * np.eye(N)
            rhs[rows] = C[i] / dt
            rhs[G * N + i * N] += (U / dx) * outlets[max(step - lag, 0)][i] * math.exp(
                -LAM2[i] * TAU)
        y = np.linalg.solve(Asys, rhs)
        phi, C = y[:G * N], y[G * N:].reshape(I, N)
        outlets.append(C[:, -1].copy())
        power.append(float((F @ phi / k0).sum()))
    return k0, np.array(power), C


def _solve(flow, scheme="backward-euler", problem=_step_problem, dt=0.25, steps=12,
           tol_step=1e-11, **kw):
    solver = TransientSolver(GRID, problem, KIN2, bc=BC_REFLECTIVE, device="cpu",
                             precursor_flow=flow)
    return solver.solve(t_end=dt * steps, dt=dt, tol_step=tol_step, time_scheme=scheme,
                        steady_kwargs=TIGHT, **kw)


def test_monolithic_steps_match_the_dense_block_model():
    """The drift eliminated into the FGMRES operator: the exact linear step."""
    k_ref, power_ref, prec_ref = _dense_reference(0.25, 12)
    res = _solve(_flow(), step_solver="monolithic")
    np.testing.assert_allclose(res.power, power_ref, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(res.precursors).reshape(2, N), prec_ref,
                               rtol=1e-8, atol=1e-10 * prec_ref.max())
    assert max(res.step_iterations) < 40             # measured 17-19 FGMRES iterations


def test_steady_state_and_backward_euler_match_a_dense_block_model():
    k_ref, power_ref, prec_ref = _dense_reference(0.25, 12)
    res = _solve(_flow())
    assert res.k0 == pytest.approx(k_ref, rel=1e-12)
    np.testing.assert_allclose(res.power, power_ref, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(res.precursors).reshape(2, N), prec_ref,
                               rtol=1e-8, atol=1e-10 * prec_ref.max())
    np.testing.assert_allclose(res.precursor_outlet[-1], prec_ref[:, -1], rtol=1e-8)
    assert len(res.precursor_inlet) == len(res.times)
    # the drift matters here: without it k is 84 pcm higher and the power differs
    plain = _solve(None)
    assert 1e5 * (plain.k0 - res.k0) / plain.k0 == pytest.approx(83.7, abs=0.5)
    assert np.abs(plain.power - res.power).max() > 1e-3


def _coasting(speed0=20.0, rate=0.4):
    """A field slowing smoothly in time: one PrecursorFlow per time."""
    cache = {}

    def flow_at(t):
        key = round(float(t), 12)
        if key not in cache:
            cache[key] = PrecursorFlow(GRID, _uniform(GRID, speed0 * (1.0 - rate * max(t, 0.0))),
                                       loop=ExternalLoop(transit_time=0.37))
        return cache[key]
    return flow_at


def test_crank_nicolson_order_with_a_changing_field():
    """The explicit half carries the OLD field's transport: with the new one
    there (review 2026-12-11) Crank-Nicolson drops to first order whenever
    the field changes in time."""
    ends = [_solve(_coasting(), "crank-nicolson", problem=_ramp, dt=0.1 / 2**m,
                   steps=10 * 2**m, tol_step=1e-10).power[-1] for m in range(1, 4)]
    observed = math.log2(abs(ends[0] - ends[1]) / abs(ends[1] - ends[2]))
    assert observed == pytest.approx(2.0, abs=0.2)


def test_drift_rebalances_by_default_to_the_same_steps_in_fewer_sweeps():
    plain = _solve(_flow(), "bdf2", problem=_ramp, dt=0.1, steps=10, tol_step=1e-10,
                   rebalance=False)
    default = _solve(_flow(), "bdf2", problem=_ramp, dt=0.1, steps=10, tol_step=1e-10)
    np.testing.assert_allclose(default.power, plain.power, rtol=1e-8)
    # the drift's linear part is in the rebalance's emission weight: measured
    # 372 against 784 sweeps (2026-12-11)
    assert sum(default.step_iterations) < 0.7 * sum(plain.step_iterations)


def test_zero_velocity_is_the_solver_without_flow_bit_for_bit():
    plain = _solve(None, "bdf2")
    still = _solve(_flow(0.0), "bdf2")
    assert still.k0 == plain.k0
    np.testing.assert_array_equal(still.power, plain.power)
    np.testing.assert_array_equal(np.asarray(still.precursors), np.asarray(plain.precursors))


NULL_CASES = [("backward-euler", {}), ("bdf2", {}), ("crank-nicolson", {}),
              ("bdf2", dict(step_solver="monolithic"))]


@pytest.mark.parametrize("scheme,kw", NULL_CASES)
def test_null_transient_with_flow_and_loop_stays_flat(scheme, kw):
    res = _solve(_flow(), scheme, problem=lambda t: (MATS, MAP0), steps=20, **kw)
    assert np.abs(res.power - 1.0).max() < 1e-9
    assert np.abs(res.precursor_outlet[-1] / res.precursor_outlet[0] - 1).max() < 1e-9


def _ramp(t):
    """Absorption ramp, smooth in time: a new Material per time (rebuilt)."""
    return [_material(1.0 + 0.004 * min(t, 1.0))], MAP0


ORDER_CASES = [("backward-euler", 1, {}, 0), ("bdf2", 2, {}, 0),
               ("bdf2", 2, dict(step_solver="monolithic"), 0),
               # Crank-Nicolson is first order through the ramp's kink at
               # t = 0 on coarse steps (1.12 at 0.1/0.05/0.025 s): finer levels
               ("crank-nicolson", 2, {}, 1)]


@pytest.mark.parametrize("scheme,order,kw,first", ORDER_CASES)
def test_time_order_with_flow(scheme, order, kw, first):
    # Loop transit 0.37 s: the returns fall between step ends (interpolated).
    # 20 cm/s crosses a cell in 0.25 s, which the steps resolve; at 100 cm/s
    # (0.05 s) the ramp's start travels as a front the coarse steps do not,
    # and BDF2 measured 1.65 before reaching 1.9 (no flow: 1.94-1.98).
    flow = PrecursorFlow(GRID, _uniform(GRID, 20.0), loop=ExternalLoop(transit_time=0.37))
    ends = [_solve(flow, scheme, problem=_ramp, dt=0.1 / 2**m, steps=10 * 2**m,
                   tol_step=1e-10, **kw).power[-1] for m in range(first, first + 3)]
    observed = math.log2(abs(ends[0] - ends[1]) / abs(ends[1] - ends[2]))
    assert observed == pytest.approx(order, abs=0.15)


def test_adaptive_bdf_with_flow():
    flow = PrecursorFlow(GRID, _uniform(GRID, 20.0), loop=ExternalLoop(transit_time=0.37))
    solver = TransientSolver(GRID, _ramp, KIN2, bc=BC_REFLECTIVE, device="cpu",
                             precursor_flow=flow)
    adaptive = solver.solve(t_end=1.0, dt=0.01, step_solver="monolithic", time_scheme="bdf2",
                            tol_step=1e-10, adaptive_bdf=dict(rtol=1e-6),
                            steady_kwargs=TIGHT)
    fine = _solve(flow, "bdf2", problem=_ramp, dt=0.1 / 16, steps=160, tol_step=1e-10)
    # measured 1.7e-5 (219 steps, 8 rejected); the fine run is itself ~1e-5 off
    assert adaptive.power[-1] == pytest.approx(fine.power[-1], rel=1e-4)
    assert adaptive.rejected_steps < 20
    still = TransientSolver(GRID, lambda t: (MATS, MAP0), KIN2, bc=BC_REFLECTIVE, device="cpu",
                            precursor_flow=_flow()).solve(
        t_end=5.0, dt=0.01, step_solver="monolithic", time_scheme="bdf2", tol_step=1e-10,
        adaptive_bdf=dict(rtol=1e-6), steady_kwargs=TIGHT)
    assert np.abs(still.power - 1.0).max() < 1e-8
    assert len(still.times) < 40                     # an equilibrium: the steps grow
    # the start-up predictor carries the drift: at the drifting equilibrium it
    # predicts no change (measured: no rejection; without the drift term, 12)
    assert still.rejected_steps == 0


def test_pump_start_from_rest():
    moving = _flow()
    still = PrecursorFlow(GRID, np.zeros((3,) + GRID.shape), loop=ExternalLoop(TAU))
    start = _solve(lambda t: still if t <= 0.5 else moving,
                   problem=lambda t: (MATS, MAP0), steps=12)
    rest = _solve(None, problem=lambda t: (MATS, MAP0), steps=2)
    np.testing.assert_array_equal(start.power[:3], rest.power)    # at rest: today's path
    # precursors swept out of the core: power falls once the pump runs
    assert start.power[-1] < 0.99


def test_unsupported_combinations_are_refused():
    flow = _flow()
    with pytest.raises(NotImplementedError, match="FTM"):
        _solve(flow, "ftm", steps=1)
    with pytest.raises(NotImplementedError, match="FTM"):
        _solve(flow, "ftm2", steps=1)
    with pytest.raises(ValueError, match="chi_delayed"):
        TransientSolver(GRID, _step_problem, Kinetics(SPEED, BETA2, LAM2),
                        bc=BC_REFLECTIVE, device="cpu",
                        precursor_flow=flow).solve(t_end=0.25, dt=0.25)
    active = np.ones(GRID.shape, bool)
    active[-1] = False
    with pytest.raises(ValueError, match="outside the active region"):
        TransientSolver(GRID, _step_problem, KIN2, bc=BC_REFLECTIVE, device="cpu",
                        active=active, precursor_flow=flow).solve(t_end=0.25, dt=0.25)
    with pytest.raises(TypeError, match="PrecursorFlow"):
        TransientSolver(GRID, _step_problem, KIN2, precursor_flow=object())
    eig = DiffusionEigenSolver(GRID, MATS[:1], MAP0, bc=BC_REFLECTIVE, device="cpu")
    eig.delayed_drift = lambda source: [0.0, 0.0]
    with pytest.raises(NotImplementedError, match="forward power iteration"):
        eig.solve(adjoint=True)


# ----------------------------------------------------------------- checkpoints
def _stepper(flow):
    solver = TransientSolver(GRID, _step_problem, KIN2, bc=BC_REFLECTIVE, device="cpu",
                             precursor_flow=flow)
    stepper = DiffusionTransientStepper(solver, tol_step=1e-11, time_scheme="bdf2",
                                        steady_kwargs=TIGHT)
    stepper.initialize(0.25)
    return stepper


def test_adaptive_windows_restore_exactly():
    """A coupling host's adaptive BDF windows (monolithic steps), restored.
    The ramp, not the step: the adaptive start cannot pass this core's
    instantaneous -500 pcm drop, with or without flow (error 28 at min_dt)."""
    def make():
        solver = TransientSolver(GRID, _ramp, KIN2, bc=BC_REFLECTIVE, device="cpu",
                                 precursor_flow=_flow())
        stepper = DiffusionTransientStepper(solver, t_end=6.0, step_solver="monolithic",
                                            time_scheme="bdf2", tol_step=1e-10,
                                            adaptive_bdf=dict(rtol=1e-5),
                                            steady_kwargs=TIGHT)
        stepper.initialize(0.05)
        return stepper
    stepper = make()
    for _ in range(4):
        stepper.advance(1.0)               # windows past the 3 s loop delay
    data = stepper.state_to_bytes()
    stepper.advance(1.0)
    taken = stepper.result()
    fresh = make()
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(1.0)
    np.testing.assert_array_equal(fresh.result().power, taken.power)
    np.testing.assert_array_equal(np.array(fresh.result().precursor_inlet),
                                  np.array(taken.precursor_inlet))


def test_checkpoint_carries_the_delay_line():
    stepper = _stepper(_flow())
    for _ in range(14):                     # past the 3 s loop delay: returns matter
        stepper.advance(0.25)
    data = stepper.state_to_bytes()
    for _ in range(3):
        stepper.advance(0.25)
    taken = stepper.result()
    fresh = _stepper(_flow())
    fresh.restore_state(fresh.state_from_bytes(data))
    for _ in range(3):
        fresh.advance(0.25)
    again = fresh.result()
    np.testing.assert_array_equal(again.power, taken.power)
    np.testing.assert_array_equal(np.asarray(again.precursors), np.asarray(taken.precursors))
    np.testing.assert_array_equal(np.array(again.precursor_inlet),
                                  np.array(taken.precursor_inlet))
    with pytest.raises(ValueError, match="precursor_drift"):
        plain = _stepper(None)
        plain.restore_state(plain.state_from_bytes(data))


# ------------------------------------------------- Model.stepper, coupled inputs
FUEL = Material(name="salt", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.0062, 0.130], sigma_s=[[0.0, 0.018], [0.0, 0.0]],
                chi=[1.0, 0.0])
GRAPHITE = Material(name="graphite", diffusion=[1.2, 0.9], sigma_a=[0.0004, 0.002],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])


def _salt_model():
    return (Model(size=(40.0, 40.0), cells=(8, 8)).fill(GRAPHITE)
            .add_box(FUEL, x=(0, 25), y=(0, 25)).set_boundary("vacuum").set_kinetics(KIN2))


def test_model_stepper_takes_the_velocity_from_coupled_inputs():
    """The MOOSE path: moose_app(fields_in=...) sets grid fields as stepper
    inputs; coupled_flow builds the flow from them (cached while unchanged)."""
    model = _salt_model()
    channel = np.zeros(model.grid.shape, bool)
    channel[:5] = True                      # x < 25 cm, the whole height
    start = _uniform(model.grid, 30.0, axis=1)
    flow_at = coupled_flow(model.grid, (None, "salt_vy", None), fluid=channel,
                           loop=ExternalLoop(transit_time=2.0), initial=start)
    stepper = model.stepper(0.3, 0.1, device="cpu", with_inputs=True,
                            materials_at=lambda t, inputs: {},
                            precursor_flow=flow_at, tol_step=1e-11)
    plain = model.stepper(0.3, 0.1, device="cpu", tol_step=1e-11)
    assert stepper.result().k0 < plain.result().k0          # drift costs reactivity
    stepper.set_input("salt_vy", np.full(model.grid.shape, 10.0))   # pump coast-down
    for _ in range(3):
        stepper.advance(0.1)
    assert stepper.result().power[-1] > 1.0                  # fewer precursors swept out
    assert "precursor_drift" in stepper.checkpoint_fingerprint()
    # the transport steppers take it the same way
    sdp3 = model.stepper(0.3, 0.1, device="cpu", method="sdp3", with_inputs=True,
                         materials_at=lambda t, inputs: {}, precursor_flow=flow_at,
                         tol_step=1e-10)
    assert sdp3.result().k0 < model.stepper(0.3, 0.1, device="cpu", method="sdp3",
                                            tol_step=1e-10).result().k0
    assert "precursor_drift" in sdp3.checkpoint_fingerprint()


@pytest.mark.parametrize("method", ["diffusion", "sdp3"])
def test_theta_rollback_with_a_changing_coupled_velocity(method):
    """A MOOSE Picard iteration: restore, same new velocity, repeat. The
    theta-method's explicit half keeps the OLD field's transport (stored at
    acceptance, checkpointed): a repeat is bit for bit (review 2026-12-11:
    the old field had been rebuilt from the new inputs, 1.4 % off)."""
    model = _salt_model()
    channel = np.zeros(model.grid.shape, bool)
    channel[:5] = True
    flow_at = coupled_flow(model.grid, (None, "vy", None), fluid=channel,
                           loop=ExternalLoop(transit_time=2.0),
                           initial=_uniform(model.grid, 30.0, axis=1))
    stepper = model.stepper(0.3, 0.1, device="cpu", method=method, with_inputs=True,
                            precursor_flow=flow_at, tol_step=1e-10,
                            time=TimeControl(scheme="crank-nicolson"))
    stepper.advance(0.1)
    saved = stepper.save_state()
    stepper.set_input("vy", np.full(model.grid.shape, 10.0))
    stepper.advance(0.1)
    first = stepper.result().power[-1]
    stepper.restore_state(saved)
    stepper.set_input("vy", np.full(model.grid.shape, 10.0))
    stepper.advance(0.1)
    assert stepper.result().power[-1] == first


def test_pump_stop_and_restart_in_a_volume_loop():
    """Nothing enters the loop while the pump is stopped; on restart the fuel
    that left when it stopped comes back, decayed over the whole wait."""
    line = DelayLine(ExternalLoop(volume=10.0), [1.0], q_out0=10.0)
    for t in range(1, 6):
        line.commit(float(t), 10.0, [1.0])
    for t in range(6, 9):
        line.commit(float(t), 0.0, [0.0])                  # pump stopped
    c0, c1 = line.inlet(9.0, 10.0, [0.1])
    assert c0[0] == pytest.approx(math.exp(-0.1 * 4.0)) and c1[0] == 0.0


def test_an_unbalanced_field_returns_what_left():
    """A host field that is not divergence-free (inflow 18 % above outflow):
    the loop returns q_out C_out, not q_in C_out (which over-filled the
    inventory, then refused the steady state)."""
    grid = Grid((40, 1, 1), (100.0, 1.0, 1.0))
    v = np.zeros((3,) + grid.shape)
    v[0] = np.linspace(10.0, 8.5, 40)[:, None, None]
    with pytest.warns(UserWarning, match="divergence-free"):
        flow = PrecursorFlow(grid, v, loop=ExternalLoop(transit_time=1.0))
    beta, lam = 0.003, 0.0124
    (c,), (c_out,), (c_in,) = flow.steady_precursors([beta], [lam], np.ones(40))
    assert flow.q_in * c_in == pytest.approx(flow.q_out * c_out * math.exp(-lam * 1.0))
    assert c_out < 1.2 * beta / lam                       # no runaway inventory


def test_coupled_flow_caches_and_checks_its_inputs():
    grid = Grid((4, 3, 1), (4.0, 3.0, 1.0))
    flow_at = coupled_flow(grid, ("u", "v", None))
    rest = flow_at(0.0, {})
    assert not rest.has_flow and flow_at(0.1, {}) is rest
    moving = flow_at(0.2, {"u": np.ones(grid.shape), "v": np.zeros(grid.shape)})
    assert moving.has_flow and moving is not rest
    assert flow_at(0.3, {"u": np.ones(grid.shape), "v": np.zeros(grid.shape)}) is moving
    with pytest.raises(ValueError, match="missing"):
        flow_at(0.4, {"u": np.ones(grid.shape)})
    in_m = coupled_flow(grid, ("u", "v", None), scale=100.0)    # a host in m/s
    assert in_m(0.0, {"u": np.ones(grid.shape), "v": np.zeros(grid.shape)}).q_out == \
        pytest.approx(100.0 * moving.q_out)


def test_rz_core_with_upward_flow():
    """r-z: full-annulus volumes and areas, and the operator's source weight
    (cylindrical metrics) in the drift's rebalance weight."""
    from garnet import CylindricalModel
    core = (CylindricalModel(radius=50.0, height=100.0, cells=(10, 16)).fill(_material())
            .set_boundary(r="vacuum", z="vacuum").set_kinetics(KIN2))
    grid = core.grid
    velocity = _uniform(grid, 25.0, axis=2)
    flow = PrecursorFlow(grid, velocity, loop=ExternalLoop(volume=2.0e7))
    still = PrecursorFlow(grid, 0.0 * velocity, loop=ExternalLoop(volume=2.0e7))

    def run(spec, steps=10):
        return core.transient(t_end=0.5 * steps, dt=0.5, device="cpu",
                              time=TimeControl(scheme="bdf2"), tol_step=1e-11,
                              steady_kwargs=TIGHT, solver_kwargs=dict(precursor_flow=spec))
    plain, rest, moving = run(None), run(still, 2), run(flow)
    np.testing.assert_array_equal(rest.power, plain.power[:3])
    assert moving.k0 < plain.k0
    # This core's own null-transient floor is 2.8e-8 (no flow; the drift
    # starts from the eigenvector, so the default steady tolerance left
    # 5e-6); with flow and loop, measured 4.1e-8.
    floor = np.abs(plain.power - 1.0).max()
    assert floor < 1e-7
    assert np.abs(moving.power - 1.0).max() < 3.0 * floor


# ------------------------------------------------ SP_N/SDP_N and S_N steppers
def _transport(cls, flow, scheme="backward-euler", problem=_step_problem, steps=8,
               tol_step=1e-11, **kw):
    solver = cls(GRID, problem, KIN2, bc=BC_REFLECTIVE, device="cpu", precursor_flow=flow, **kw)
    return solver.solve(t_end=0.25 * steps, dt=0.25, tol_step=tol_step,
                        time=TimeControl(scheme=scheme), steady_kwargs=TIGHT)


def test_sp1_with_drift_is_the_diffusion_transient():
    """SP1 is diffusion through the moment machinery: with drift too."""
    sp1 = _transport(TransientSPNSolver, _flow(), order=0)
    diffusion = _solve(_flow(), steps=8)
    assert sp1.k0 == pytest.approx(diffusion.k0, rel=1e-12)
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=1e-9)
    np.testing.assert_allclose(sp1.precursor_outlet[-1], diffusion.precursor_outlet[-1],
                               rtol=1e-8)


def test_sdp3_with_drift():
    plain = _transport(TransientSDPNSolver, None, "bdf2", order=3)
    still = _transport(TransientSDPNSolver, _flow(0.0), "bdf2", order=3)
    assert still.k0 == plain.k0                               # at rest: bit for bit
    np.testing.assert_array_equal(still.power, plain.power)
    moving = _transport(TransientSDPNSolver, _flow(), "bdf2", order=3)
    # about the diffusion slab's 84 pcm (transport and diffusion agree here)
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 == pytest.approx(83.7, abs=1.0)
    for scheme in ("backward-euler", "crank-nicolson"):
        null = _transport(TransientSDPNSolver, _flow(), scheme,
                          problem=lambda t: (MATS, MAP0), steps=12, order=3)
        # 1.4e-9 for the fixed point and the monolithic step, at any tol_step:
        # the error of the steady start
        assert np.abs(null.power - 1.0).max() < 3e-9


def test_sdp3_adaptive_start_carries_the_drift():
    """garnet.time_march's generic start-up predictor subtracts the
    stepper's precursor transport (precursor_transport_rates)."""
    solver = TransientSDPNSolver(GRID, lambda t: (MATS, MAP0), KIN2, bc=BC_REFLECTIVE,
                                 device="cpu", precursor_flow=_flow(), order=3)
    res = solver.solve(t_end=5.0, dt=0.01, tol_step=1e-10, steady_kwargs=TIGHT,
                       time=TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-6)))
    assert np.abs(res.power - 1.0).max() < 1e-8
    assert res.rejected_steps == 0


def _sn(flow, problem=_step_problem, scheme="backward-euler", steps=2):
    solver = TransientSNSolver(GRID, problem, KIN2, bc="reflective", device="cpu",
                               precursor_flow=flow, n_polar=2, n_azi=4)
    return solver.solve(t_end=0.25 * steps, dt=0.25, tol_step=1e-8,
                        time=TimeControl(scheme=scheme),
                        steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10))


def test_sn_with_drift():
    plain, still = _sn(None), _sn(_flow(0.0))
    assert still.k0 == plain.k0                               # at rest: bit for bit,
    np.testing.assert_array_equal(still.power, plain.power)   # step CMFD included
    moving = _sn(_flow())
    # measured 83.55 pcm, the diffusion slab 83.7
    assert 1e5 * (plain.k0 - moving.k0) / plain.k0 == pytest.approx(83.7, abs=0.5)
    # the angular flux is seeded with the drift's emission: without it the
    # null transient drifted 5.8e-7 (measured 5.6e-10 with it)
    null = _sn(_flow(), problem=lambda t: (MATS, MAP0), scheme="bdf2", steps=12)
    assert np.abs(null.power - 1.0).max() < 1e-8
    with pytest.raises(NotImplementedError, match="step_acceleration"):
        TransientSNSolver(GRID, _step_problem, KIN2, bc="reflective", device="cpu",
                          precursor_flow=_flow(), step_acceleration="cmfd",
                          n_polar=2, n_azi=4).solve(t_end=0.25, dt=0.25)


# ------------------------------------------------------------------ GPU
def test_gpu_equals_cpu():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU device")
    except Exception as exc:                                # no CuPy or no runtime
        pytest.skip(f"GPU unavailable: {exc}")
    from garnet.backend import asnumpy
    runs = {}
    for device in ("cpu", "gpu"):
        solver = TransientSolver(GRID, _step_problem, KIN2, bc=BC_REFLECTIVE, device=device,
                                 precursor_flow=_flow())
        runs[device] = solver.solve(t_end=1.0, dt=0.25, tol_step=1e-11, steady_kwargs=TIGHT)
    assert runs["gpu"].k0 == pytest.approx(runs["cpu"].k0, rel=1e-10)
    np.testing.assert_allclose(runs["gpu"].power, runs["cpu"].power, rtol=1e-8)
    np.testing.assert_allclose(asnumpy(runs["gpu"].precursors), asnumpy(runs["cpu"].precursors),
                               rtol=1e-7, atol=1e-12)
