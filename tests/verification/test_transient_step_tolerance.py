"""Within-step stopping test of the transport/SPN transient solvers at small dt.

V&V review 2026-12 (vv-transient-kinetics, follow-up M1). Every transient step
stops its fission-source fixed point on |f - 1| below an amplitude target. An
accepted step keeps a relative amplitude error e, which the next step inherits
as a missing source e * Fx (Fx = delayed + time-history source). Below prompt
critical the power error settles near e * Fx / D * beta / (beta - rho), and
Fx / D ~ Lambda / (beta dt) grows as dt shrinks (~400 at 50 us here). The
diffusion step was fixed first (commit 8832b1f, regression in
test_transient_point_kinetics.py); the SDP1, SDPN and S_N steps had the same
plain ``amplitude < tol_step`` test and now share ``_amplitude_tolerance``
(target tol_step * D / Fx).

Reference: exact point kinetics (Radau) for a uniform +0.5 $ perturbation of a
homogeneous core, whose shape never changes. At 0.4 s the backward-Euler error
of the prompt jump has decayed, so the end error isolates what the stopping
test leaves behind.
"""

import numpy as np
import pytest

import garnet.transient as transient
from garnet import Grid, Kinetics, Material, TransientSDPNSolver, TransientSNSolver
from garnet import TimeControl
from garnet.transient import _TransientSDP1Block as TransientSDP1Block  # the deprecated block

D, SIGMA_A, NU_SIGMA_F = 1.3, 0.030, 0.035
BASE = Material(name="1g", diffusion=[D], sigma_a=[SIGMA_A], nu_sigma_f=[NU_SIGMA_F])
V, BETA, LAM = 2.2e5, 0.0065, 0.08
KIN = Kinetics(velocities=[V], beta=[BETA], decay=[LAM])
# Coarse 4^3 version of the point-kinetics core: the stopping-test defect does
# not depend on the mesh (Fx / D is set by Lambda / (beta dt)), and 4^3 keeps
# 8000 steps affordable.
GRID = Grid(shape=(4, 4, 4), size=(90.0, 90.0, 90.0))
DT, T_END = 5e-5, 0.4


def _absorption_step(delta_sigma_a):
    m1 = [Material(name="pert", diffusion=[D], sigma_a=[SIGMA_A - delta_sigma_a],
                   nu_sigma_f=[NU_SIGMA_F])]
    return lambda t: (([BASE] if t <= 0 else m1), None)


def _point_kinetics(times, rhs, y0):
    from scipy.integrate import solve_ivp
    return solve_ivp(rhs, (0, times[-1]), y0, method="Radau", t_eval=times,
                     rtol=1e-11, atol=1e-13).y[0]


def _end_error_spn(make):
    """End-of-window power error of an SPN-family solver at the default tol_step."""
    k0 = make(lambda t: ([BASE], None)).solve(t_end=1e-3, dt=1e-3).k0
    a = NU_SIGMA_F / k0
    d_sigma_a = 0.5 * BETA * a
    res = make(_absorption_step(d_sigma_a)).solve(t_end=T_END, dt=DT)
    rhs = lambda t, y: [V * ((d_sigma_a - BETA * a) * y[0] + LAM * y[1]),
                        BETA * a * y[0] - LAM * y[1]]
    ref = _point_kinetics(res.times, rhs, [1.0, BETA * a / LAM])
    return abs(res.power[-1] - ref[-1]) / ref[-1]


def test_sdp1_default_step_tolerance_holds_at_small_dt():
    """SDP1 at dt = 50 us, 0.4 s: end error 1.7e-6 (the same as at
    tol_step = 1e-10). With the old |f - 1| < tol_step test it was 2.6e-4
    (2.7e-4 at 0.5 s on the 12^3 core, against 1.1e-6 at dt = 0.1 ms), so the
    error rose when dt was halved. Cost 1.6x the sweeps.

    Broken on purpose (``_amplitude_tolerance`` returning tol_step): 2.6e-4,
    50x the bound.
    """
    err = _end_error_spn(lambda p: TransientSDP1Block(GRID, p, KIN, device="cpu"))
    assert err < 5e-6, err


def test_sdpn_default_step_tolerance_holds_at_small_dt():
    """Generic SDPN loop (order 2; orders 1-3 share it): end error 1.7e-6,
    2.6e-4 with the old test (SDP3 on the 12^3 core at 0.5 s: 2.7e-4 at
    dt = 50 us against 9e-7 at 0.1 ms).

    Broken on purpose (``_amplitude_tolerance`` returning tol_step): 2.6e-4.
    """
    err = _end_error_spn(
        lambda p: TransientSDPNSolver(GRID, p, KIN, order=2, device="cpu"))
    assert err < 5e-6, err


@pytest.mark.slow
def test_sn_default_step_tolerance_holds_at_small_dt():
    """Cartesian S_N, one reflective cell (an infinite medium, so point
    kinetics is exact), +0.5 $ nu*Sigma_f step, dt = 50 us, 0.4 s, plain
    fixed point: end error 1.0e-6. With the old test it was 2.5e-4 at 0.5 s
    (6e-7 against tol_step 1e-10 over the first 0.1 s, before the slow phase
    where the steps stop early). Slow: 8000 steps of reflective sweeps take
    1-5 min on one shared core.

    Broken on purpose (``_amplitude_tolerance`` returning tol_step): 2.4e-4,
    48x the bound.
    """
    quad = dict(n_polar=2, n_azi=4, acceleration="dsa")
    grid = Grid(shape=(1, 1, 1), size=(5.0, 5.0, 1.0))

    def make(problem):
        return TransientSNSolver(grid, problem, KIN, bc="reflective",
                                 step_acceleration="none", **quad)

    k0 = make(lambda t: ([BASE], None)).solve(t_end=1e-3, dt=1e-3).k0
    a = NU_SIGMA_F / k0
    eps = 0.5 * BETA / (1.0 - 0.5 * BETA)   # k -> k0 (1 + eps): +0.5 $
    m1 = [Material(name="pert", diffusion=[D], sigma_a=[SIGMA_A],
                   nu_sigma_f=[NU_SIGMA_F * (1.0 + eps)])]
    res = make(lambda t: (([BASE] if t <= 0 else m1), None)).solve(
        t_end=T_END, dt=DT)
    ap = a * (1.0 + eps)
    rhs = lambda t, y: [V * (((1.0 - BETA) * ap - a) * y[0] + LAM * y[1]),
                        BETA * ap * y[0] - LAM * y[1]]
    ref = _point_kinetics(res.times, rhs, [1.0, BETA * a / LAM])
    # res.power tracks nu*Sigma_f phi, (1 + eps) n(t) after the step.
    err = abs(res.power[-1] / (1.0 + eps) - ref[-1]) / ref[-1]
    assert err < 5e-6, err


@pytest.mark.parametrize("dt,t_end", [(5e-5, 2e-3), (5e-3, 0.25)])
def test_float32_transient_steps_converge_at_small_dt(dt, t_end):
    """Follow-up M2: transients run in float32 too (TransientSolver dtype, IQS
    correctors). The fp32 amplitude estimate stalls at 0.03-0.19 eps * W / Fx
    (W the fission emission), so the 1e-11 floor of the scaled target was out
    of reach. The target is now floored at 10 eps * max(1, W / Fx) (capped at
    tol_step), and the fp32 power stays within fp32 reach of the fp64 one.

    Broken on purpose: with the 1e-11 floor alone
    (``_AMPLITUDE_ROUNDOFF_FACTOR = 0``) both cases raise "did not converge"
    (t = 0.1 ms, amplitude 9.3e-9 vs target 2.5e-9; t = 0.165 s, 1.5e-7 vs
    1.2e-7). With a floor of eps without the W / Fx factor, the 5 ms case
    (W / Fx ~ 30) raises at t = 0.165 s.
    """
    from garnet import Model

    prob = _absorption_step(1e-4)        # about +0.3 $
    def run(dtype):
        core = Model.from_grid(GRID, BASE, bc="zero-flux", kinetics=KIN)
        return core.transient(at=prob, device="cpu", t_end=t_end, dt=dt,
                              time=TimeControl(scheme="backward-euler"),
                              solver_kwargs={"dtype": dtype})
    p32 = np.asarray(run(np.float32).power)
    p64 = np.asarray(run(np.float64).power)
    assert p64[-1] > 1.02                 # the perturbation acts
    np.testing.assert_allclose(p32, p64, rtol=1e-3)


def _bl20_absorption_step():
    """bl20 of vv/studies/transient-step-convergence: 20x20 2D
    Brantley-Larsen-style fuel-bar core with vacuum faces (the SDP3 block is
    non-symmetric, so the default inner solver is BiCGStab), fuel absorption
    -0.5 % at t = 0."""
    n, h = 20, 0.5
    fuel = Material(name="fuel", diffusion=[1.0 / 4.5], sigma_a=[0.15],
                    nu_sigma_f=[0.24], total=[1.5], chi=[1.0])
    mod = Material(name="mod", diffusion=[1.0 / 3.0], sigma_a=[0.07],
                   nu_sigma_f=[0.0], total=[1.0], chi=[1.0])
    pert = Material(name="fuel*", diffusion=fuel.diffusion,
                    sigma_a=fuel.sigma_a * 0.995, nu_sigma_f=fuel.nu_sigma_f,
                    total=fuel.total, chi=fuel.chi)
    xc = (np.arange(n) + 0.5) * h
    bar = np.zeros(n, bool)
    for lo, hi in [(1.0, 2.0), (4.0, 5.0), (7.0, 8.0)]:
        bar |= (xc > lo) & (xc < hi)
    mmap = np.where(bar[:, None] & (xc < 9.0)[None, :], 0, 1)[:, :, None].astype(int)
    grid = Grid(shape=(n, n, 1), size=(10.0, 10.0, h))
    bc = (("reflective", "vacuum"), ("reflective", "vacuum"), "reflective")
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
    return grid, (lambda t: ([fuel, mod] if t <= 0 else [pert, mod], mmap)), kin, bc


def test_sdpn_step_not_accepted_on_anderson_zero_crossing():
    """SDP3 bl20 at dt = 1 ms, tol_step 1e-8, default BiCGStab inner solver,
    20 steps, against GMRES at tol_step 1e-11 (BiCGStab at 1e-11 agrees with
    it to 1e-10). Max |P/P_ref - 1| = 4.2e-9 (GMRES at 1e-8: 6.5e-9).

    The Anderson-mixed iterates make the amplitude estimate W(delta)/Fx
    change sign within a step (+3.7e-8 then -4.2e-10 at sweep 13 of step 11,
    -1.7e-8 on the sweep after), and a sweep landing on the zero crossing
    passed both halves of the stopping test while the step was unconverged.
    Each of steps 11-20 was accepted that way, at sweep 13. The SDP1/SDPN
    steps now confirm with one clean Picard sweep, as TransientSolver does
    (vv/studies/transient-step-convergence, 2026-12-04 follow-up).
    The inner solves were not at fault: every BiCGStab exit met its rtol on
    the true residual ||b - Ax|| (worst 0.9996 rtol).

    Broken on purpose (confirmation sweep removed, a patched copy of
    garnet.transient): 2.67e-7, 13x the bound (GMRES 2.2e-8). Smaller cores
    hit the crossing less: n = 14 gives 7.2e-8, n = 10 1.1e-8, hence n = 20.
    """
    grid, prob, kin, bc = _bl20_absorption_step()
    steady = dict(tol_k=1e-10, tol_source=1e-9)

    def run(solver, tol):
        s = TransientSDPNSolver(grid, prob, kin, order=3, bc=bc, device="cpu",
                                linear_solver=solver)
        return s, s.solve(t_end=0.02, dt=1e-3, tol_step=tol, steady_kwargs=steady)

    _, ref = run("gmres", 1e-11)
    s, res = run(None, 1e-8)
    assert s._linsolve.__name__ == "bicgstab"      # the non-symmetric default
    err = np.max(np.abs(np.asarray(res.power) / np.asarray(ref.power) - 1.0))
    assert np.asarray(ref.power)[-1] > 1.3          # the perturbation acts
    assert err < 2e-8, err
    # sweep counts per step, as the other transient solvers report them
    assert len(res.step_iterations) == 20 and min(res.step_iterations) >= 3


@pytest.mark.parametrize("make", [
    lambda p: TransientSDP1Block(GRID, p, KIN, device="cpu"),
    lambda p: TransientSDPNSolver(GRID, p, KIN, order=3, device="cpu")],
    ids=["sdp1", "sdpn"])
def test_spn_family_reports_step_iterations(make):
    """step_iterations holds one fixed-point sweep count per accepted step
    (it was left empty by TransientSDP1Solver / TransientSDPNSolver)."""
    res = make(_absorption_step(1e-4)).solve(t_end=5e-3, dt=1e-3)
    assert len(res.step_iterations) == 5
    assert all(isinstance(n, int) and n >= 1 for n in res.step_iterations)


def test_sn_step_not_accepted_on_anderson_dip():
    """The S_N step loop (``TransientSNSolver``, plain Anderson fixed point,
    ``step_acceleration="none"``: the path of the tri LU engine and 3-D
    prisms) on bl20, 6 steps of 10 ms, tol_step 3e-9, against the CMFD-
    accelerated loop at tol_step 1e-11 (an independent path: no Anderson
    iterate is accepted there). Max |P/P_ref - 1| = 3.5e-9 (1.2 tol_step),
    at 136 sweeps.

    As in the SDP1/SDPN loops, an Anderson iterate can make the amplitude
    estimate W(delta)/Fx dip through or near zero while the step is
    unconverged; at tol_step 1e-8, step 4 read -1.2e-7, then -3.7e-9 against
    a target of 5e-9, and -1.1e-8 on the next clean Picard sweep. The S_N
    step now confirms an Anderson acceptance with one clean sweep, keeping
    the Anderson history (resetting it, as the SDPN loop then did, cycled for
    300+ sweeps at tol_step 1e-10 on this core; all loops keep it since
    2026-12-05, see test_failed_confirmation_keeps_anderson_history).

    Broken on purpose (confirmation removed, a patched copy of the S_N
    solve): 1.65e-8 at step 5, 3.3x the bound (5.5 tol_step), at 128 sweeps.
    """
    grid, prob, kin, bc = _bl20_absorption_step()
    steady = dict(tol_k=1e-11, tol_source=1e-10)

    def run(accel, tol):
        s = TransientSNSolver(grid, prob, kin, bc=bc, step_acceleration=accel,
                              n_polar=2, n_azi=4, acceleration="dsa")
        return s.solve(t_end=0.06, dt=1e-2, tol_step=tol, steady_kwargs=steady)

    ref = run("cmfd", 1e-11)
    res = run("none", 3e-9)
    err = np.max(np.abs(np.asarray(res.power) / np.asarray(ref.power) - 1.0))
    assert np.asarray(ref.power)[-1] > 1.3          # the perturbation acts
    assert err < 5e-9, err
    assert len(res.step_iterations) == 6


@pytest.mark.parametrize("solver", ["sn", "sdp3"])
def test_failed_confirmation_keeps_anderson_history(solver):
    """After a failed confirmation sweep every step loop keeps its Anderson
    history (the confirmation pair is appended to it) instead of restarting
    from Picard. Study of 2026-12-05 (vv/studies/transient-step-convergence,
    "Anderson history after a failed confirmation"): over
    diffusion, SP3, SDP1, SDP3 and S_N on bl20, TWIGL (ramp) and a 12^3 core,
    keeping never cost more than 1.1 % operator applies, saved up to 16 %
    (SDP3) and 2.2x the sweeps (S_N at tol_step 1e-10), at the same accuracy.

    bl20 (vacuum faces):
    - S_N (plain Anderson loop), dt 1 ms, tol_step 1e-8: step 2 takes 17
      sweeps; with the history reset at each confirmation, 39.
    - SDP3 (BiCGStab), dt 10 ms, tol_step 1e-6 (default): steps 9-20 take at
      most 8 sweeps; reset, 17 (steps 9, 10, 12, 16-18 each pay a Picard
      restart after a failed confirmation).

    Broken on purpose (history reset at the confirmation, the SDP1/SDPN/
    diffusion behaviour before 2026-12-05): S_N 39 sweeps, 1.56x the bound;
    SDP3 17, 1.42x the bound.
    """
    grid, prob, kin, bc = _bl20_absorption_step()
    steady = dict(tol_k=1e-11, tol_source=1e-10)
    if solver == "sn":
        s = TransientSNSolver(grid, prob, kin, bc=bc, step_acceleration="none",
                              n_polar=2, n_azi=4, acceleration="dsa")
        res = s.solve(t_end=2e-3, dt=1e-3, tol_step=1e-8, steady_kwargs=steady)
        worst, bound = res.step_iterations[1], 25
    else:
        s = TransientSDPNSolver(grid, prob, kin, order=3, bc=bc, device="cpu")
        res = s.solve(t_end=0.2, dt=1e-2, tol_step=1e-6, steady_kwargs=steady)
        worst, bound = max(res.step_iterations[8:]), 12
    assert worst <= bound, (worst, res.step_iterations)
