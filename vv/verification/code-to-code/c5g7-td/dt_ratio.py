"""Time-step ladder of the TD0-1 / TD3-4 dynamic-to-static reactivity ratio.

    OMP_NUM_THREADS=2 PYTHONPATH=../../../.. python dt_ratio.py [td0] [td3] [bdf2] [breaks]

Pin-cell homogenized, 1 cell per pin (the test's setup), backward Euler
(bdf2: the same ladders with BDF2; breaks: transient-only kinetics defects at
the test's dt). For each dt the reactivity is read off the trace by
prompt-jump inverse point kinetics with four estimators (all in absolute
units, dk/k), and the two weighted ones also with the prompt term
d<w, phi/v>/dt added ("+dT"):

  test   : total power, fission-weighted beta of the t=0 flux (the
           estimator of tests/benchmarks/test_c5g7_td.py)
  w1     : total power, fission-weighted beta of the current flux
  adj0   : amplitude and delayed sources weighted by the initial adjoint
  adj1   : weighted by the adjoint of the perturbed (rodded/voided) state
  adj0BE, adj1BE : the adj0/adj1 weights on the transient's own backward-Euler
           equations (be_ipk; exact at any dt for the matching state)

and compared with two static worths: the test's (k1-k0)/(k1 k0) and the
worth consistent with the critical-adjusted transient (nu Sigma_f / k0),
1 - k0/k1 = (k1-k0)/k1. With the perturbed-state adjoint as weight,
<phi1*, (chi F/k0 - M1) phi> = (1 - k0/k1) <phi1*, chi F/k0 phi> for ANY
flux phi, and the weighted precursor balance is linear, so adj1 must return
1 - k0/k1 up to the time discretization (and the neglected d<phi1*,phi/v>/dt
term): its deviation from 1 measures the step error of the transient.
Writes data/dt_ratio.json.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver, Kinetics, TransientSolver  # noqa: E402
from garnet.benchmarks import build_c5g7_td  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-10, tol_source=1e-9)
STUDIES = set(sys.argv[1:]) or {"td0", "td3", "bdf2", "breaks"}


def eig(prob, t, adjoint=False):
    mats, mmap = prob.problem_at(t)
    r = DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu"
                             ).solve(adjoint=adjoint, **TOL)
    assert r.converged
    return r.k_eff, np.asarray(r.flux)


def sources(prob, t, flux, weight):
    """Weighted total production A and per-family delayed production q_i."""
    mats, mmap = prob.problem_at(t)
    kin = prob.kinetics
    nsf = np.array([np.asarray(m.nu_sigma_f) for m in mats])       # (M, G)
    chi = np.array([np.asarray(m.chi) for m in mats])               # (M, G)
    beta = np.asarray(kin.beta)                                     # (M, I)
    chid = np.asarray(kin.chi_delayed)                              # (I, G)
    fis = np.einsum("mg,g...->m...", nsf, flux)
    fis = np.take_along_axis(fis, mmap[None], axis=0)[0]            # F(r)
    if weight is None:                                              # w = 1
        wchi, wchid = np.ones(mmap.shape), np.ones((chid.shape[0],) + mmap.shape)
    else:
        wchi = np.einsum("mg,g...->m...", chi, weight)
        wchi = np.take_along_axis(wchi, mmap[None], axis=0)[0]
        wchid = np.einsum("ig,g...->i...", chid, weight)
    A = float(np.sum(wchi * fis))
    inv_v = 1.0 / np.asarray(kin.velocities)[mmap]                  # (*grid, G)
    w = np.ones_like(flux) if weight is None else weight
    T = float(np.sum(np.moveaxis(inv_v, -1, 0) * w * flux))         # <w, phi/v>
    q = np.array([np.sum(wchid[i] * beta[mmap, i] * fis) for i in range(beta.shape[1])])
    return A, q, T


def ipk(times, A, q, decay):
    """Prompt-jump inverse kinetics, rho = (sum q - sum C)/A with
    dC_i/dt = lambda_i (q_i - C_i), C_i(0) = q_i(0), q piecewise linear."""
    lam = np.asarray(decay, float)
    C = q[0].copy()
    rho = [(q[0].sum() - C.sum()) / A[0]]
    for j in range(1, len(times)):
        h = times[j] - times[j - 1]
        s = (q[j] - q[j - 1]) / h
        e = np.exp(-lam * h)
        C = C * e + (q[j] - s / lam) - (q[j - 1] - s / lam) * e
        rho.append((q[j].sum() - C.sum()) / A[j])
    return np.array(rho)


def be_ipk(times, A, q, T, decay, k0):
    """The same projection on the transient's backward-Euler equations, prompt
    term included: rho_n = (k0 (T_n - T_{n-1})/dt + sum q_n - sum lam Cw_n)/A_n,
    Cw_n = (Cw_{n-1} + dt q_n)/(1 + lam dt), Cw_0 = q_0/lam. With w the adjoint
    of the state at t_n this is 1 - k0/k_n exactly at ANY dt (a discrete
    balance, not a convergence check); see test_c5g7_td.py."""
    lam = np.asarray(decay, float)
    Cw = q[0] / lam
    rho = [0.0]
    for j in range(1, len(times)):
        h = times[j] - times[j - 1]
        Cw = (Cw + h * q[j]) / (1.0 + lam * h)
        rho.append((k0 * (T[j] - T[j - 1]) / h + q[j].sum() - np.sum(lam * Cw)) / A[j])
    return np.array(rho)


def ladder(case, t_pert, t_end, dts, t_report, t_restored=None, kinetics=None,
           scheme="backward-euler"):
    """kinetics: optional transient-only kinetics (negative controls); the
    estimators always use the nominal prob.kinetics."""
    prob = build_c5g7_td(case, refine=1)
    k0, phi0 = eig(prob, 0.0)
    _, adj0 = eig(prob, 0.0, adjoint=True)
    k1, _ = eig(prob, t_pert)
    _, adj1 = eig(prob, t_pert, adjoint=True)
    static_test = (k1 - k0) / (k1 * k0)
    static = (k1 - k0) / k1
    A0f, q0f, _ = sources(prob, 0.0, phi0, None)
    beta_f0 = q0f / A0f                     # fission-weighted, t = 0 flux
    print(f"{case}: k0={k0:.7f} k1={k1:.7f} static (k1-k0)/(k1 k0)={1e5*static_test:.1f} pcm"
          f"  (k1-k0)/k1={1e5*static:.1f} pcm  beta_f0={beta_f0.sum():.6f}", flush=True)
    runs = []
    for dt in dts:
        fluxes = {}
        solver = TransientSolver(prob.grid, prob.problem_at, kinetics or prob.kinetics, bc=prob.bc,
                                 device="cpu",
                                 on_step=lambda t, f, p: fluxes.__setitem__(
                                     round(t, 10), np.array([np.asarray(x) for x in f])))
        with vv.Timer() as tm:
            res = solver.solve(t_end=t_end, dt=dt, time_scheme=scheme)
        times = np.asarray(res.times)
        flist = [fluxes[round(t, 10)] for t in times[1:]]
        # the transient renormalizes the steady flux: rescale it so that its
        # total fission rate reproduces res.power at the first step
        f0 = np.asarray(res.steady.flux)
        f0 = f0 * (sources(prob, times[1], flist[0], None)[0] / res.power[1]
                   / sources(prob, 0.0, f0, None)[0])
        flist = [f0] + flist
        est = {}
        P = np.asarray(res.power)
        est["test"] = ipk(times, P, np.outer(P, beta_f0), prob.kinetics.decay)
        for name, w in (("w1", None), ("adj0", adj0), ("adj1", adj1)):
            Aq = [sources(prob, t, f, w) for t, f in zip(times, flist)]
            A = np.array([a for a, _, _ in Aq])
            q = np.array([b for _, b, _ in Aq])
            T = np.array([c for _, _, c in Aq])
            est[name] = ipk(times, A / A[0], q / A[0], prob.kinetics.decay)
            # with the prompt term d<w, phi/v>/dt (second-order differences)
            # (the transient's production is nu Sigma_f / k0, hence the k0)
            est[name + "+dT"] = est[name] + res.k0 * np.gradient(T, times, edge_order=2) / A
            if name != "w1":      # "BE": the discrete identity (exact for w = adjoint of t_n)
                est[name + "BE"] = be_ipk(times, A / A[0], q / A[0], T / A[0],
                                          prob.kinetics.decay, res.k0)
        row = dict(dt=dt, scheme=scheme, seconds=tm.s, inners=int(res.total_inner_iterations),
                   times=times.tolist(), power=P.tolist())
        for tr in t_report:
            j = int(np.argmin(np.abs(times - tr)))
            assert abs(times[j] - tr) < 1e-9, (tr, times[j])
            row[f"t={tr}"] = dict(
                P=float(P[j]),
                test_vs_test_static=float(est["test"][j] / static_test),
                **{f"{n}_ratio": float(est[n][j] / static) for n in est})
        if t_restored is not None:   # perturbation removed: rho must return to 0
            m = times >= t_restored - 1e-9
            row["restored_max_abs_dollar"] = {
                n: float(np.max(np.abs(est[n][m]))) / beta_f0.sum() for n in est}
        if os.environ.get("DUMP_RHO"):
            for j in range(len(times)):
                print(f"    t={times[j]:.4f} P={P[j]:.5f} " + " ".join(
                    f"{n}={est[n][j] / beta_f0.sum():+.5f}" for n in ("test", "adj0", "adj0+dT", "adj1+dT")))
        runs.append(row)
        print(f"  dt={dt:<7g} {tm.s:6.1f}s inners={row['inners']:7d}  " + "  ".join(
            f"t={tr}: P={row[f't={tr}']['P']:.5f} as-test={row[f't={tr}']['test_vs_test_static']:.4f} "
            f"[vs 1-k0/k1: test={row[f't={tr}']['test_ratio']:.4f}"
            f" w1={row[f't={tr}']['w1_ratio']:.4f} adj0={row[f't={tr}']['adj0_ratio']:.4f}"
            f" adj1={row[f't={tr}']['adj1_ratio']:.5f} adj1+dT={row[f't={tr}']['adj1+dT_ratio']:.5f}]" for tr in t_report), flush=True)
        if t_restored is not None:
            print("    restored max|rho| [$]: " + "  ".join(
                f"{n}={v:.5f}" for n, v in row["restored_max_abs_dollar"].items()), flush=True)
    return dict(case=case, k0=k0, k1=k1, static_test_pcm=1e5 * static_test,
                static_pcm=1e5 * static, beta_f0=beta_f0.tolist(), runs=runs)


def broken(prob, beta=1.0, decay=1.0, chi_delayed=None):
    k = prob.kinetics
    return Kinetics(velocities=k.velocities, beta=np.asarray(k.beta) * beta,
                    decay=np.asarray(k.decay) * decay,
                    chi_delayed=k.chi_delayed if chi_delayed is None else chi_delayed)


try:                                    # partial reruns keep the other studies
    out = R.load_json("dt_ratio.json")
except FileNotFoundError:
    out = {}
out["provenance"] = vv.provenance()
if "td0" in STUDIES:
    out["TD0-1"] = ladder("TD0-1", 0.5, 0.2, (0.04, 0.02, 0.01, 0.005, 0.0025), (0.04, 0.2))
if "td3" in STUDIES:
    out["TD3-4"] = ladder("TD3-4", 1.0, 3.0, (0.2, 0.1, 0.05, 0.025), (1.0,), t_restored=2.0)
if "bdf2" in STUDIES:
    out["TD0-1 bdf2"] = ladder("TD0-1", 0.5, 0.2, (0.04, 0.02, 0.01), (0.04, 0.2),
                               scheme="bdf2")
    out["TD3-4 bdf2"] = ladder("TD3-4", 1.0, 3.0, (0.2, 0.1, 0.05), (1.0,), t_restored=2.0,
                               scheme="bdf2")
if "breaks" in STUDIES:   # negative controls at the test settings
    out["breaks"] = {}
    for case, tp, te, dt, tr, trs in (("TD0-1", 0.5, 0.2, 0.02, (0.04, 0.2), None),
                                      ("TD3-4", 1.0, 3.0, 0.1, (1.0,), 2.0)):
        p = build_c5g7_td(case, refine=1)
        chi_uo2 = np.asarray(p.problem_at(0.0)[0][0].chi)
        for label, kw in (("beta x1.05", dict(beta=1.05)), ("beta x0.95", dict(beta=0.95)),
                          ("decay x1.1", dict(decay=1.1)), ("decay x0.9", dict(decay=0.9)),
                          ("chi_delayed = chi_UO2", dict(chi_delayed=np.tile(
                              chi_uo2, (len(p.kinetics.decay), 1))))):
            print(f"BREAK {case} {label}", flush=True)
            out["breaks"][f"{case} {label}"] = ladder(case, tp, te, (dt,), tr, trs,
                                                      kinetics=broken(p, **kw))
R.save_json("dt_ratio.json", out)
print("done")
