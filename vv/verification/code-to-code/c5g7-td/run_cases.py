"""C5G7-TD (2D) diffusion-kinetics exercises behind tests/benchmarks/test_c5g7_td.py.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [static] [transient] [dt] [checks]

Pin-cell homogenized, 1 cell per pin (51 x 51 x 7 groups), CPU. Writes
data/static.json (rodded/voided static worths of all 17 cases),
data/transient.json (selected traces), data/dt.json (time-step sensitivity),
data/checks.json (the unit-test acceptance checks with their measured values,
computed with the helpers of tests/benchmarks/test_c5g7_td.py). The
time-step ladder of the reactivity ratios is a separate driver, dt_ratio.py
(data/dt_ratio.json, about 10 min).
No published C5G7-TD diffusion trace is stored in the repository, so these
runs are behavioural and self-convergence evidence only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver, TransientSolver  # noqa: E402
from garnet.benchmarks import build_c5g7_2d, build_c5g7_td  # noqa: E402
from garnet.benchmarks.c5g7_td import CASES  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-9, tol_source=1e-8)
STUDIES = set(sys.argv[1:]) or {"static", "transient", "dt", "checks"}
# Time of the maximum perturbation of each exercise (TD0: the 10% step).
T_PEAK = {0: 0.5, 1: 1.0, 2: 1.0, 3: 1.0}


def k_at(prob, t):
    mats, mmap = prob.problem_at(t)
    return DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu").solve(**TOL).k_eff


def march(case, t_end, dt):
    prob = build_c5g7_td(case, refine=1)
    with vv.Timer() as t:
        r = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc,
                            device="cpu").solve(t_end=t_end, dt=dt)
    return r, t.s


if "static" in STUDIES:
    rows, k0 = [], None
    for case, (ex, _) in CASES.items():
        prob = build_c5g7_td(case, refine=1)
        with vv.Timer() as t:
            if k0 is None:
                k0 = k_at(prob, 0.0)
            k1 = k_at(prob, T_PEAK[ex])
        rho = (k1 - k0) / (k1 * k0)
        rows.append(dict(case=case, exercise=ex, t=T_PEAK[ex], k=k1, rho_pcm=rho * 1e5, seconds=t.s))
        print(f"{case} k={k1:.6f} rho={rho * 1e5:+.1f} pcm {t.s:.1f}s", flush=True)
    st = build_c5g7_2d(refine=1)
    k_st = DiffusionEigenSolver(st.grid, st.materials, st.material_map, bc=st.bc,
                                device="cpu").solve(**TOL).k_eff
    R.save_json("static.json", dict(provenance=vv.provenance(), k0=k0, k_steady_builder=k_st, rows=rows))

if "transient" in STUDIES:
    runs = []
    for case in ("TD0-1", "TD1-1", "TD1-5", "TD2-1", "TD3-4"):
        r, s = march(case, 4.0, 0.1)
        runs.append(dict(case=case, dt=0.1, k0=float(r.k0), times=r.times.tolist(), power=r.power.tolist(),
                         inners=int(r.total_inner_iterations), seconds=s))
        print(f"{case} P(1)={np.interp(1.0, r.times, r.power):.4f} P(4)={r.power[-1]:.4f} {s:.0f}s",
              flush=True)
        R.save_json("transient.json", dict(provenance=vv.provenance(), runs=runs))

if "dt" in STUDIES:
    runs = []
    for dt in (0.2, 0.1, 0.05):
        r, s = march("TD1-1", 2.0, dt)
        runs.append(dict(case="TD1-1", dt=dt, times=r.times.tolist(), power=r.power.tolist(),
                         inners=int(r.total_inner_iterations), seconds=s))
        print(f"dt={dt} P(1)={np.interp(1.0, r.times, r.power):.5f} {s:.0f}s", flush=True)
    R.save_json("dt.json", dict(provenance=vv.provenance(), runs=runs))

if "checks" in STUDIES:
    # The acceptance checks of tests/benchmarks/test_c5g7_td.py, computed with
    # the test module's own helpers and settings, so the table shows what the
    # test asserts (2026-12-04: adjoint-weighted reactivity identities).
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "validation"))
    import test_c5g7_td as T  # noqa: E402

    out = {}
    # TD0-1 (test_td0_1_prompt_drop_matches_static_worth): dt = 0.02 s to 0.2 s
    prob = build_c5g7_td("TD0-1", refine=1)
    with vv.Timer() as tm:
        res, fluxes = T._march_with_fluxes(prob, 0.2, 0.02)
        k1, adj1 = T._perturbed_adjoint(prob, 0.5)
        beta_i = T._fission_weighted_beta(prob, res.steady.flux)
        worth = T._static_worth_dollar(prob, 0.5, res.k0, beta_i.sum())
        settled = res.times >= 0.04 - 1e-9
        r_adj = T._adjoint_weighted_reactivity(prob, res.times, fluxes, adj1)[settled] / (
            worth * beta_i.sum())
        r_plain = T._dynamic_reactivity_dollar(res.times, res.power, beta_i,
                                               prob.kinetics.decay)[settled] / worth
    out["td0"] = dict(worth_dollar=worth, worth_pcm=1e5 * worth * beta_i.sum(), k0=res.k0, k1=k1,
                      beta=beta_i.sum(), adj_ratio=[float(r_adj.min()), float(r_adj.max())],
                      plain_ratio=[float(r_plain.min()), float(r_plain.max())],
                      p_end=float(res.power[-1]),
                      monotone=bool(np.all(np.diff(res.power) <= 1e-12)), seconds=tm.s)
    print("td0", out["td0"], flush=True)
    # TD1 worth ordering at 1 s (test_td1_worth_ordering_at_peak_insertion, dt = 0.2 s)
    p1 = {}
    for case in ("TD1-1", "TD1-2", "TD1-3", "TD1-4", "TD1-5"):
        r, s = march(case, 1.0, 0.2)
        p1[case] = float(r.power[-1])
    out["td1_order"] = p1
    # TD3-4 dip, identities and recovery (test_td3_density_dip_and_recovery, dt = 0.1 s)
    prob = build_c5g7_td("TD3-4", refine=1)
    with vv.Timer() as tm:
        res, fluxes = T._march_with_fluxes(prob, 3.0, 0.1)
        tt, pp = res.times, res.power
        pa = lambda t: float(pp[np.searchsorted(tt, t)])  # noqa: E731
        beta_i = T._fission_weighted_beta(prob, res.steady.flux)
        worth = T._static_worth_dollar(prob, 1.0, res.k0, beta_i.sum())
        i1 = int(np.argmin(np.abs(tt - 1.0)))
        k1, adj1 = T._perturbed_adjoint(prob, 1.0)
        _, adj0 = T._perturbed_adjoint(prob, 0.0)
        r_adj = T._adjoint_weighted_reactivity(prob, tt, fluxes, adj1)[i1] / (worth * beta_i.sum())
        rho_plain = T._dynamic_reactivity_dollar(tt, pp, beta_i, prob.kinetics.decay)
        be1 = T._backward_euler_adjoint_reactivity(prob, tt, fluxes, adj1, res.k0)[i1] / (
            1.0 - res.k0 / k1) - 1.0
        be0 = T._backward_euler_adjoint_reactivity(prob, tt, fluxes, adj0, res.k0) / beta_i.sum()
        restored = tt >= 2.0 - 1e-9
    out["td3"] = dict(p1=pa(1.0), p3=pa(3.0), pmin=float(pp.min()), tmin=float(tt[np.argmin(pp)]),
                      worth_dollar=worth, worth_pcm=1e5 * worth * beta_i.sum(), adj_ratio=float(r_adj),
                      plain_ratio=float(rho_plain[i1] / worth), be_identity_minus_1=float(be1),
                      restored_be_max_dollar=float(np.max(np.abs(be0[restored]))),
                      restored_plain_max_dollar=float(np.max(np.abs(rho_plain[restored]))),
                      seconds=tm.s)
    print("td3", out["td3"], flush=True)
    R.save_json("checks.json", dict(provenance=vv.provenance(), **out))
print("done")
