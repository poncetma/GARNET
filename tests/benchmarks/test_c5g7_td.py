"""OECD/NEA C5G7-TD (2D time-dependent C5G7) with diffusion kinetics.

Checks the case construction (bank splitting, perturbation laws, consistency
with the steady C5G7 builder at t = 0), the transient physics of the rod
exercises (prompt drop consistent with the rodded static eigenvalue,
spec-mandated worth ordering of the TD1 cases), and the TD3 moderator-density
cases. Runtime is kept down with cells_per_pin=1 and short horizons.

There is no reference power trace in the repo: no FEMFFUSION (or other code)
C5G7-TD trace is stored, in the examples or elsewhere, so nothing here is
compared against another code's transient. The quantitative checks tie each
trace to independent quantities of this model instead: the reactivity read
off the trace by inverse point kinetics against the static eigenvalue worth
of the perturbed state (eigen-solves, no time stepping), and the return
to zero reactivity once a perturbation is removed. Weighted by the adjoint
of the perturbed state, the inverse-kinetics reactivity equals the static
worth exactly up to the step error, which makes that comparison a
prediction rather than a pinned measurement (vv/verification/code-to-code/c5g7-td,
dt_ratio.py).
"""

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, TransientSolver
from garnet.benchmarks import build_c5g7_2d, build_c5g7_td
from garnet.benchmarks.c5g7_td import CASES, _rod_fraction, _water_factor


def _fission_weighted_beta(prob, flux):
    """Per-family beta of the core, weighted by the steady fission source
    (the delayed data are per fuel material)."""
    mats, mmap = prob.problem_at(0.0)
    beta = np.asarray(prob.kinetics.beta)                     # (M, families)
    nu_sigma_f = np.array([np.asarray(m.nu_sigma_f) for m in mats])
    production = np.einsum("mg,g...->m...", nu_sigma_f, np.asarray(flux))
    production = np.take_along_axis(production, mmap[None], axis=0)[0]
    return np.array([np.sum(beta[mmap, i] * production)
                     for i in range(beta.shape[1])]) / production.sum()


def _dynamic_reactivity_dollar(times, power, beta_i, decay):
    """Prompt-jump inverse point kinetics: rho(t) [$] = 1 - sum_i c_i / P with
    dc_i/dt = lambda_i (beta_i/beta P - c_i), c_i(0) = beta_i/beta P(0),
    integrated exactly for P piecewise linear between the time steps."""
    a = beta_i / beta_i.sum()
    lam = np.asarray(decay, float)
    t, p = np.asarray(times, float), np.asarray(power, float)
    c = a * p[0]
    rho = [1.0 - c.sum() / p[0]]
    for j in range(1, len(t)):
        h = t[j] - t[j - 1]
        slope = (p[j] - p[j - 1]) / h
        e = np.exp(-lam * h)
        c = c * e + a * (p[j] - slope / lam - (p[j - 1] - slope / lam) * e)
        rho.append(1.0 - c.sum() / p[j])
    return np.array(rho)


def _static_worth_dollar(prob, t, k0, beta):
    """Static worth of the state at t in the units of the transient, which
    divides nu Sigma_f by k0: the perturbed multiplication factor is k/k0, so
    rho = 1 - k0/k = (k - k0)/k. (The state-difference convention
    (k - k0)/(k k0) = 1/k0 - 1/k is smaller by the factor k0 = 1.185 here; it
    is what made the old dynamic/static ratios read 1.08 and 1.10.)"""
    mats, mmap = prob.problem_at(t)
    k = DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu"
                             ).solve(tol_k=1e-8, tol_source=1e-7).k_eff
    return (k - k0) / k / beta


def _march_with_fluxes(prob, t_end, dt, kinetics=None):
    """Transient that also keeps every accepted flux, each scaled so that its
    fission rate is res.power (the t = 0 entry is the steady flux)."""
    fluxes = []
    res = TransientSolver(
        prob.grid, prob.problem_at, kinetics or prob.kinetics, bc=prob.bc,
        device="cpu", on_step=lambda t, f, p: fluxes.append(
            np.array([np.asarray(x) for x in f]))).solve(t_end=t_end, dt=dt)
    fluxes = [np.asarray(res.steady.flux)] + fluxes
    out = []
    for t, p, f in zip(res.times, res.power, fluxes):
        mats, mmap = prob.problem_at(t)
        nsf = np.array([np.asarray(m.nu_sigma_f) for m in mats])
        fis = np.take_along_axis(np.einsum("mg,g...->m...", nsf, f), mmap[None], 0)
        out.append(f * (p / fis.sum()))
    return res, out


def _weighted_sources(prob, times, fluxes, weight):
    """Importance-weighted amplitude A(t) = <w, chi nu Sigma_f phi>, delayed
    sources q_i(t) = <w, chi_d,i beta_i nu Sigma_f phi> and neutron content
    T(t) = <w, phi/v> of each flux (per-material velocities)."""
    kin = prob.kinetics
    beta, chid = np.asarray(kin.beta), np.asarray(kin.chi_delayed)
    wchid = np.einsum("ig,g...->i...", chid, weight)
    A, q, T = [], [], []
    for t, f in zip(times, fluxes):
        mats, mmap = prob.problem_at(t)
        nsf = np.array([np.asarray(m.nu_sigma_f) for m in mats])
        chi = np.array([np.asarray(m.chi) for m in mats])
        fis = np.take_along_axis(np.einsum("mg,g...->m...", nsf, f), mmap[None], 0)[0]
        wchi = np.take_along_axis(np.einsum("mg,g...->m...", chi, weight),
                                  mmap[None], 0)[0]
        A.append(np.sum(wchi * fis))
        q.append([np.sum(wchid[i] * beta[mmap, i] * fis) for i in range(beta.shape[1])])
        inv_v = np.moveaxis(1.0 / np.asarray(kin.velocities)[mmap], -1, 0)
        T.append(np.sum(inv_v * weight * f))
    return np.array(A), np.array(q), np.array(T)


def _adjoint_weighted_reactivity(prob, times, fluxes, weight):
    """Prompt-jump inverse kinetics on the importance-weighted amplitude
    A(t) = <w, chi nu Sigma_f phi(t)> with weighted delayed sources
    q_i(t) = <w, chi_d,i beta_i nu Sigma_f phi(t)>: rho = (sum q - sum C)/A,
    dC_i/dt = lambda_i (q_i - C_i), C_i(0) = q_i(0), q piecewise linear.
    Absolute units (dk/k). With w the adjoint of the perturbed state M1, F1,
    <w, (chi F1/k0 - M1) phi> = (1 - k0/k1) <w, chi F1/k0 phi> for ANY phi, and
    the precursor balance is linear in phi, so this returns the static worth
    1 - k0/k1 exactly up to the time discretization and the neglected
    d<w, phi/v>/dt (adding it moves the TD0-1 ratio by 1.5e-3 at 0.04 s and
    1.4e-4 at 0.2 s, the TD3-4 one by 1e-4 at 1 s)."""
    A, q, _ = _weighted_sources(prob, times, fluxes, weight)
    lam = np.asarray(prob.kinetics.decay, float)
    C = q[0].copy()
    rho = [0.0]
    for j in range(1, len(times)):
        h = times[j] - times[j - 1]
        s = (q[j] - q[j - 1]) / h
        e = np.exp(-lam * h)
        C = C * e + (q[j] - s / lam) - (q[j - 1] - s / lam) * e
        rho.append((q[j].sum() - C.sum()) / A[j])
    return np.array(rho)


def _backward_euler_adjoint_reactivity(prob, times, fluxes, weight, k0):
    """The same projection on the transient's own backward-Euler equations,
    prompt term included: rho_n = (k0 (T_n - T_{n-1})/dt + sum_i q_i,n
    - sum_i lambda_i Cw_i,n) / A_n with Cw_i,n = (Cw_i,n-1 + dt q_i,n) /
    (1 + lambda_i dt), Cw_i,0 = q_i,0 / lambda_i (the transient divides
    nu Sigma_f by k0, hence the k0 on the time term). Each backward-Euler step
    solves (phi_n - phi_n-1)/(v dt) = (chi_p F/k0 - M_n) phi_n
    + sum_i lambda_i chi_d,i C_i,n with the same precursor recursion, so with w
    the adjoint of the state at t_n (eigenvalue k_n) rho_n = 1 - k0/k_n
    exactly, for any flux shape and ANY dt: it is not a convergence check but
    a discrete balance, left only with the within-step tolerance (tol_step
    1e-6). It tests the kinetics data the transient actually used (beta,
    decay, delayed spectra, velocities) against the nominal ones."""
    A, q, T = _weighted_sources(prob, times, fluxes, weight)
    lam = np.asarray(prob.kinetics.decay, float)
    Cw = q[0] / lam
    rho = [0.0]
    for j in range(1, len(times)):
        h = times[j] - times[j - 1]
        Cw = (Cw + h * q[j]) / (1.0 + lam * h)
        rho.append((k0 * (T[j] - T[j - 1]) / h + q[j].sum() - np.sum(lam * Cw)) / A[j])
    return np.array(rho)


def _perturbed_adjoint(prob, t):
    mats, mmap = prob.problem_at(t)
    r = DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu"
                             ).solve(tol_k=1e-8, tol_source=1e-7, adjoint=True)
    return r.k_eff, np.asarray(r.flux)


def test_case_table_and_perturbation_laws():
    assert len(CASES) == 17                       # 5 + 5 + 3 + 4
    # TD0: 10% step, half out at 1 s, out after 2 s.
    assert _rod_fraction(0, 0.0) == 0.0
    assert _rod_fraction(0, 0.5) == 0.10
    assert _rod_fraction(0, 1.5) == 0.05
    assert _rod_fraction(0, 2.5) == 0.0
    # TD1/TD2 ramps peak at 1%/10% at t = 1 s and vanish at 2 s.
    assert _rod_fraction(1, 1.0) == pytest.approx(0.01)
    assert _rod_fraction(2, 1.0) == pytest.approx(0.10)
    assert _rod_fraction(1, 1.5) == pytest.approx(0.005)
    assert _rod_fraction(2, 3.0) == 0.0
    # TD3 density dip hits omega at 1 s and recovers by 2 s.
    assert _water_factor(0.8, 1.0) == pytest.approx(0.8)
    assert _water_factor(0.8, 0.5) == pytest.approx(0.9)
    assert _water_factor(0.8, 2.0) == 1.0


def test_geometry_bank_split():
    prob = build_c5g7_td("TD0-5", refine=1)
    counts = np.bincount(prob.pin_map.ravel(), minlength=11)
    assert all(counts[3 + b] == 24 for b in range(1, 5))   # 24 GTs per bank
    assert counts[8] == 4                                  # fission chambers
    assert counts[:4].sum() == 4 * 264                     # fuel pins
    assert counts[9] == 0                                  # core water: hom map
    assert counts[10] == 51 * 51 - 4 * 289                 # reflector
    # rodding bank 1 must change exactly the bank-1 guide-tube material
    m0, _ = prob.problem_at(0.0)
    prob1 = build_c5g7_td("TD0-1", refine=1)
    m1, _ = prob1.problem_at(0.5)
    changed = [k for k in range(11)
               if not np.allclose(m0[k].sigma_a, m1[k].sigma_a)]
    assert changed == [4]


def test_t0_matches_steady_c5g7_builder():
    """At t=0 the TD problem is exactly the steady C5G7 problem (same XS,
    finer material split), so the eigenvalues must coincide."""
    kw = dict(tol_k=1e-8, tol_source=1e-7)
    td = build_c5g7_td("TD1-1", refine=1)
    mats, mmap = td.problem_at(0.0)
    k_td = DiffusionEigenSolver(td.grid, mats, mmap, bc=td.bc,
                                device="cpu").solve(**kw).k_eff
    st = build_c5g7_2d(refine=1)
    k_st = DiffusionEigenSolver(st.grid, st.materials, st.material_map,
                                bc=st.bc, device="cpu").solve(**kw).k_eff
    assert k_td == pytest.approx(k_st, abs=1e-9), (k_td, k_st)


def test_td0_1_prompt_drop_matches_static_worth():
    """The 10% step insertion of bank 1, backward Euler, dt = 0.02 s to 0.2 s.

    (1) Exact identity: inverse kinetics on the amplitude weighted by the
    adjoint of the rodded state returns its static worth 1 - k0/k1
    (-3505 pcm) whatever the flux shape (see _adjoint_weighted_reactivity),
    so the ratio is 1 up to the step error. Measured ratio at t = 0.2 s vs dt
    (data/dt_ratio.json in vv/verification/code-to-code/c5g7-td, 2026-12-04):
    1.0056 / 1.0027 / 1.0013 / 1.0006 / 1.0002 at dt = 0.04 / 0.02 / 0.01 /
    0.005 / 0.0025 s (first order, limit 1.000). At dt = 0.02 s the settled
    times (0.04-0.2 s) read 1.0014-1.0037; pinned at 1.0025 +- 0.0025.
    (2) The plain estimator (total power, fission-weighted beta of the t = 0
    flux) under-reads the worth: 0.911 at dt = 0.02 s, 0.9088 at 0.0025 s,
    (0.910-0.912 over the settled times), dt-converged to 0.3% at the test
    step; pinned +- 0.01. The 9% is spatial, the rod
    tilting the flux away from bank 1: weighting by the t = 0 adjoint
    over-reads by 2.6%, using the current flux in the fission-weighted beta
    moves it 0.2%. (The former pin, 1.08, compared against (k1-k0)/(k1 k0),
    i.e. this 0.911 times k0 = 1.185; the gap was not a time-step effect.)
    Broken on purpose (transient kinetics only, estimators nominal), worst
    settled ratio (1): beta x1.05 0.954, beta x0.95 1.057 (off the pin
    centre by >20x its half-width); chi_delayed = chi_UO2 for every family
    0.9960, decay x0.9 0.9954, decay x1.1 1.0098 (2.6x, 2.8x, 2.9x). Check
    (2) catches the beta breaks only (0.868 / 0.960), not decay or
    chi_delayed. Decay is caught with a clearer margin over 1 s in TD3-4.
    """
    prob = build_c5g7_td("TD0-1", refine=1)
    res, fluxes = _march_with_fluxes(prob, 0.2, 0.02)
    k1, adjoint = _perturbed_adjoint(prob, 0.5)
    beta_i = _fission_weighted_beta(prob, res.steady.flux)
    worth = _static_worth_dollar(prob, 0.5, res.k0, beta_i.sum())
    assert worth < -6.0                       # a strong (multi-$) insertion
    settled = res.times >= 0.04 - 1e-9
    rho_w = _adjoint_weighted_reactivity(prob, res.times, fluxes, adjoint)
    np.testing.assert_allclose(rho_w[settled] / (worth * beta_i.sum()), 1.0025,
                               rtol=0, atol=0.0025)
    rho = _dynamic_reactivity_dollar(res.times, res.power, beta_i,
                                     prob.kinetics.decay)
    np.testing.assert_allclose(rho[settled] / worth, 0.911, rtol=0, atol=0.01)
    assert np.all(np.diff(res.power) <= 1e-12)   # monotone decay, no bounce


def test_td1_worth_ordering_at_peak_insertion():
    """Spec Sec 2.2.2: increasing maximum inserted reactivity orders the TD1
    cases TD1-3 < TD1-2 < TD1-1 < TD1-4 < TD1-5, so the power at the 1 s peak
    orders the opposite way. Backward Euler at dt = 0.2 s (5 steps, to keep
    the module near 60 s): P(1) = 0.5484 / 0.9104 / 0.9417 / 0.5006 / 0.4752
    for TD1-1..5, within 0.002 of dt = 0.1 s (0.5504 / 0.9111 / 0.9422 /
    0.5026 / 0.4772), against a smallest gap of 0.025 (TD1-4 vs TD1-5)."""
    p_at_1s = {}
    for case in ("TD1-1", "TD1-2", "TD1-3", "TD1-4", "TD1-5"):
        prob = build_c5g7_td(case, refine=1)
        res = TransientSolver(prob.grid, prob.problem_at, prob.kinetics,
                              bc=prob.bc, device="cpu").solve(t_end=1.0, dt=0.2)
        p_at_1s[case] = res.power[-1]
    p = p_at_1s
    assert p["TD1-3"] > p["TD1-2"] > p["TD1-1"] > p["TD1-4"] > p["TD1-5"], p


def test_td3_density_dip_and_recovery():
    """TD3-4 (omega = 0.80): power dips while the moderator thins (less
    moderation -> less thermal fission), then recovers toward but below 1
    after the density is restored (delayed-precursor deficit).

    Measured at these settings (backward Euler, dt = 0.1 s, 2026-12-04):
    P(1) = 0.0875 (the minimum), P(3) = 0.772. Static worth of the
    omega = 0.8 state 1 - k0/k1 = -4753 pcm = -8.74 $.
    (1) Inverse kinetics weighted by the omega = 0.8 adjoint at 1 s, where
    the operator is that state's (exact identity, see TD0-1): ratio to the
    worth 1.0120 / 1.0056 / 1.0025 / 1.0010 at dt = 0.2 / 0.1 / 0.05 /
    0.025 s (first-order step error, limit 1); pinned at 1.0056 +- 0.004.
    (2) Plain estimator (total power, fission-weighted beta): 0.927 at
    dt = 0.1 s (0.933 / 0.927 / 0.924 / 0.923 on the ladder), pinned
    +- 0.01; the former 1.099 was this times k0 (see _static_worth_dollar).
    (3) After the density is restored (t >= 2 s) the core is the critical
    t = 0 core again, so its reactivity must return to zero. Read with the
    t = 0 adjoint on the backward-Euler equations
    (_backward_euler_adjoint_reactivity) this is exact at any dt: max |rho|
    over 2-3 s is 3.9e-6 $ at dt = 0.1 s (3.7e-6 / 3.9e-6 at 0.2 / 0.05 s),
    the within-step tolerance; bound 2e-5 $. (Until 2026-12-04 this check
    used the plain prompt-jump estimator, max |rho| < 0.012 $. That maximum
    sits just after 2 s, where the neglected d<w, phi/v>/dt is large, and
    is not dt-convergent: 0.012 / 0.008 / 0.007 / 0.011 $ at dt = 0.2 / 0.1
    / 0.05 / 0.025 s. The continuous estimator with the prompt term
    converges, 0.016 / 0.008 / 0.005 / 0.004 $, but only at first order, so
    its bound would have to sit above the dt = 0.1 s step error.)
    (4) The same discrete identity at t = 1 s with the omega = 0.8 adjoint:
    rho / (1 - k0/k1) - 1 = -3.8e-7 at dt = 0.1 s (|.| < 1e-6 at 0.2 and
    0.05 s); bound 1e-4.
    Broken on purpose (transient kinetics only, estimators nominal; dt =
    0.1 s), value of (1) / (2) / (3) / (4)-1:
      decay x1.1        1.0246 / 0.945 / 2.1e-2 $ / +1.9e-2
      decay x0.9        0.9862 / 0.909 / 2.2e-2 $ / -1.9e-2
      decay x1.01       -      / -     / 2.2e-3 $ / +1.9e-3
      beta x1.05        0.958  / 0.883 / 5.5e-4 $ / -4.8e-2
      chi_d = chi_UO2   1.0024 / 0.922 / 6.0e-5 $ / -3.2e-3
      velocities x1.05  -      / -     / 5.6e-4 $ / +2.5e-5
    (1) misses its window by 4.7x / 4.9x its half-width for the decay
    breaks and >10x for beta; (2) by 1.8x for decay. (3) misses by 1000x for
    decay x1.1, 27x for beta x1.05 and 3x for chi_delayed = chi_UO2 (every
    family on the UO2 prompt spectrum), which (1) and (2) let pass; (4)
    catches chi_d by 32x its bound and decay x1.01 by 19x, but not the
    velocities (they enter only through the time term, small at 1 s; (3)
    catches them by 28x).
    """
    prob = build_c5g7_td("TD3-4", refine=1)
    res, fluxes = _march_with_fluxes(prob, 3.0, 0.1)
    p_at = lambda t: res.power[np.searchsorted(res.times, t)]
    assert p_at(1.0) < 0.2                    # deep dip at peak (measured 0.0875)
    assert p_at(1.0) == res.power.min() or p_at(1.1) == res.power.min()
    assert p_at(3.0) > p_at(1.0) + 0.5        # recovery after 2 s (to 0.772)
    assert p_at(3.0) < 1.0

    beta_i = _fission_weighted_beta(prob, res.steady.flux)
    worth = _static_worth_dollar(prob, 1.0, res.k0, beta_i.sum())
    i1 = int(np.argmin(np.abs(res.times - 1.0)))
    k1, adjoint = _perturbed_adjoint(prob, 1.0)
    rho_w = _adjoint_weighted_reactivity(prob, res.times, fluxes, adjoint)
    assert rho_w[i1] / (worth * beta_i.sum()) == pytest.approx(1.0056, abs=0.004)
    rho = _dynamic_reactivity_dollar(res.times, res.power, beta_i,
                                     prob.kinetics.decay)
    assert rho[i1] / worth == pytest.approx(0.927, abs=0.01)
    rho_be = _backward_euler_adjoint_reactivity(prob, res.times, fluxes,
                                                adjoint, res.k0)
    assert abs(rho_be[i1] / (1.0 - res.k0 / k1) - 1.0) < 1e-4, rho_be[i1]
    _, adjoint0 = _perturbed_adjoint(prob, 0.0)     # the restored core's adjoint
    rho0 = _backward_euler_adjoint_reactivity(prob, res.times, fluxes,
                                              adjoint0, res.k0) / beta_i.sum()
    restored = res.times >= 2.0 - 1e-9
    assert np.max(np.abs(rho0[restored])) < 2e-5, rho0[restored]
