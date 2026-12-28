"""Anderson history after a failed confirmation sweep (2026-12-05).

    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python anderson_history_policy.py run <shard> <nshard> <out.jsonl> [set]
    python anderson_history_policy.py collect <out.jsonl>... -> data/anderson-history-policy-2026-12-05.json

Every transient step loop (TransientSolver, the SDP1 block transient (removed
2026-12-16), TransientSDPNSolver and its SPN subclass, TransientSNSolver with
step_acceleration="none") confirms an Anderson-accelerated acceptance with one
clean Picard sweep. The question is what the loop does with its Anderson
history when that confirmation fails:

    reset  the history is emptied (one Picard step, then Anderson restarts)
    keep   the history is kept and the confirmation pair is appended
    drop1  keep minus the newest pair
    reset2 keep on the first failed confirmation of a step, reset from the 2nd

The policy is selected through ``garnet.transient._CONFIRM_HISTORY_POLICY``,
a study switch that is NOT in the committed code (keep was made the only
behaviour): apply ``anderson_history_policy.patch`` first
(``patch -p1 < vv/studies/transient-step-convergence/anderson_history_policy.patch``
from the repo root; it also adds the confirmation counters), and revert it after.
Sets: main, sn-floor, sn-long, refs (GMRES SDP3 and CMFD S_N references),
small-dt; ``table`` prints the README table from the data JSON. Every row records max_t
|P/P_ref - 1| against the same solver on the same case and dt at a tight
tol_step (named in the row), operator applies (inners), fixed-point sweeps,
confirmations attempted / failed, wall time, and a RuntimeError if the step
hit max_sweeps (default 200).
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "tests" / "verification"))
import garnet.transient as gt  # noqa: E402
from garnet import (Grid, Kinetics, Material,  # noqa: E402
                    TransientSDPNSolver, TransientSNSolver, TransientSolver,
                    TransientSPNSolver)

POLICIES = ("reset", "keep", "drop1", "reset2")
TOLS = (1e-6, 1e-8, 1e-10, 1e-12)
STEADY = dict(tol_k=1e-11, tol_source=1e-10)


# ---------------------------------------------------------------- cases
def bl20():
    from test_transient_step_tolerance import _bl20_absorption_step
    grid, prob, kin, bc = _bl20_absorption_step()
    return dict(grid=grid, problem=prob, kin=kin, bc=bc, extra={})


def hom12():
    """12^3 homogeneous 1-group core, +0.5 $ absorption step, zero-flux faces
    (test_transient_step_tolerance.py at 12^3)."""
    from test_transient_step_tolerance import BETA, KIN, NU_SIGMA_F, D, SIGMA_A
    grid = Grid(shape=(12, 12, 12), size=(90.0, 90.0, 90.0))
    d_sa = 0.5 * BETA * NU_SIGMA_F       # about +0.5 $ (k0 = 1.007 in diffusion)
    pert = Material(name="pert", diffusion=[D], sigma_a=[SIGMA_A - d_sa],
                    nu_sigma_f=[NU_SIGMA_F], total=[1.0 / (3 * D)], chi=[1.0])
    base = Material(name="1g", diffusion=[D], sigma_a=[SIGMA_A], nu_sigma_f=[NU_SIGMA_F],
                    total=[1.0 / (3 * D)], chi=[1.0])
    return dict(grid=grid, problem=lambda t: ([base] if t <= 0 else [pert], None),
                kin=KIN, bc="zero-flux", extra={})


def twigl_ramp():
    """TWIGL 2-group quarter core (20 x 20), ramp of the perturbed seed's
    thermal absorption over 0.2 s (a time-dependent cross section every step)."""
    from garnet.benchmarks.twigl import build_twigl
    p = build_twigl("ramp", refine=2)
    return dict(grid=p.grid, problem=p.problem_at, kin=p.kinetics, bc=p.bc, extra={})


CASES = {"bl20": bl20, "hom12": hom12, "twigl-ramp": twigl_ramp}


def make(solver, c):
    a = (c["grid"], c["problem"], c["kin"])
    kw = dict(bc=c["bc"], **c["extra"])
    if solver == "diffusion":
        return TransientSolver(*a, device="cpu", **kw), dict(time_scheme="backward-euler")
    if solver == "sp3":
        return TransientSPNSolver(*a, order=1, device="cpu", **kw), {}
    if solver == "sdp1":
        return TransientSDPNSolver(*a, order=1, device="cpu", **kw), {}
    if solver == "sdp3":
        return TransientSDPNSolver(*a, order=3, device="cpu", **kw), {}
    if solver == "sdp3-gmres":         # independent reference for the BiCGStab SDP3
        return TransientSDPNSolver(*a, order=3, device="cpu", linear_solver="gmres",
                                   **kw), {}
    if solver in ("sn", "sn-cmfd"):     # sn-cmfd: independent reference (no Anderson)
        return TransientSNSolver(*a, step_acceleration=("cmfd" if solver == "sn-cmfd"
                                                        else "none"),
                                 n_polar=2, n_azi=4, acceleration="dsa", **kw), {}
    raise KeyError(solver)


# (case, solver, dt, n_steps)
SETS = {
    "main": [(case, solver, dt, 20)
             for case in ("bl20", "twigl-ramp")
             for solver in ("diffusion", "sp3", "sdp1", "sdp3")
             for dt in (1e-2, 1e-3)]
            + [("hom12", s, dt, 20) for s in ("diffusion", "sp3", "sdp1", "sdp3")
               for dt in (1e-2, 1e-3)]
            + [("bl20", "sn", dt, 10) for dt in (1e-2, 1e-3)],
    "small-dt": [("bl20", s, 5e-5, 40) for s in ("diffusion", "sp3", "sdp1", "sdp3", "sn")],
    # SDP3 (BiCGStab) stalls at tol_step 1e-12 on bl20 10 ms for every policy
    # (amplitude 2.8e-10 at t = 0.07 s, a non-Anderson floor): GMRES reference.
    "refs": [(c, "sdp3-gmres", dt, 20) for c in ("bl20", "twigl-ramp", "hom12")
             for dt in (1e-2, 1e-3)]
            + [("bl20", "sn-cmfd", dt, 10) for dt in (1e-2, 1e-3)]
            + [("bl20", "sn-cmfd", 5e-5, 40)],
    # S_N bl20 floors near tol_step 1e-10 for every policy: the band above it
    "sn-floor": [("bl20", "sn", dt, 10) for dt in (1e-2, 1e-3)],
    # ... and whether the 1e-10 steps converge at all with a larger budget
    "sn-long": [("bl20", "sn", dt, 10) for dt in (1e-2, 1e-3)],
}
# sets with their own (tols, policies, max_sweeps); default (TOLS, POLICIES, 200)
REF_SETS = {"refs": ((1e-11, 1e-12), ("keep", "reset"), 400),
            "sn-floor": ((1e-9, 3e-10), POLICIES, 200),
            "sn-long": ((1e-10,), ("keep", "reset"), 1000)}
# reference solver per benchmarked solver (default: itself)
REF_SOLVER = {"sdp3": "sdp3-gmres", "sn": "sn-cmfd"}


def run_one(case, solver, dt, n_steps, tol, policy, max_sweeps=200):
    c = CASES[case]()
    gt._CONFIRM_HISTORY_POLICY = policy
    s, kw = make(solver, c)
    s._confirm_count = s._confirm_ok = 0
    t0 = time.perf_counter()
    row = dict(case=case, solver=solver, dt=dt, n_steps=n_steps, tol_step=tol,
               policy=policy, max_sweeps=max_sweeps)
    try:
        r = s.solve(t_end=dt * n_steps, dt=dt, tol_step=tol, steady_kwargs=STEADY,
                    max_sweeps=max_sweeps, **kw)
        row.update(ok=True, k0=float(r.k0), power=[float(p) for p in r.power],
                   inners=int(r.total_inner_iterations),
                   sweeps=int(sum(r.step_iterations)),
                   max_step_sweeps=int(max(r.step_iterations)))
    except RuntimeError as e:
        row.update(ok=False, error=str(e))
    row.update(seconds=time.perf_counter() - t0, confirmations=s._confirm_count,
               failed_confirmations=s._confirm_count - s._confirm_ok)
    gt._CONFIRM_HISTORY_POLICY = None
    return row


def jobs(set_name):
    out = []
    tols, pols, ms = REF_SETS.get(set_name, (TOLS, POLICIES, 200))
    for case, solver, dt, n in SETS[set_name]:
        for tol in tols:
            for pol in pols:
                out.append((case, solver, dt, n, tol, pol, ms))
    return out


def key(j):
    return "|".join(map(str, j))


def cmd_run(shard, nshard, out, set_name="main"):
    out = Path(out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            d = json.loads(line)
            done.add(key((d["case"], d["solver"], d["dt"], d["n_steps"], d["tol_step"],
                          d["policy"], d["max_sweeps"])))
    for i, j in enumerate(jobs(set_name)):
        if i % nshard != shard or key(j) in done:
            continue
        try:
            row = run_one(*j)
        except Exception:                                  # noqa: BLE001
            row = dict(zip(("case", "solver", "dt", "n_steps", "tol_step", "policy"), j),
                       ok=False, error=traceback.format_exc(limit=3))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{j[0]:10s} {j[1]:9s} dt={j[2]:.0e} tol={j[4]:.0e} {j[5]:6s} "
              f"{'ok' if row['ok'] else 'RAISE':5s} sweeps={row.get('sweeps')} "
              f"inners={row.get('inners')} conf={row.get('confirmations')}/"
              f"fail={row.get('failed_confirmations')} {row.get('seconds', 0):.1f}s"
              + ("" if row["ok"] else " " + row["error"].splitlines()[-1][:110]), flush=True)
    print("SHARD DONE", flush=True)


def cmd_collect(paths):
    rows = []
    for p in paths:
        rows += [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["solver"], r["dt"]), []).append(r)
    summary = []
    for (case, solver, dt), rs in sorted(by.items()):
        # Reference: the tightest converged run of the reference solver (1e-12
        # unless every policy raised there); prefer 'keep', then 'reset'. Their
        # mutual agreement is stored as reference_spread.
        ref_solver = REF_SOLVER.get(solver, solver)
        ref_rows = by.get((case, ref_solver, dt), rs)
        conv = [r["tol_step"] for r in ref_rows if r["ok"]]
        if not conv:
            print(f"no reference for {case} {solver} {dt}")
            continue
        ref_tol = min(conv)
        tight = [r for r in ref_rows if r["ok"] and r["tol_step"] == ref_tol]
        order = {p: i for i, p in enumerate(("keep", "reset", "drop1", "reset2"))}
        tight.sort(key=lambda r: order[r["policy"]])
        ref = tight[0]
        pref = np.asarray(ref["power"])
        spread = max((float(np.max(np.abs(np.asarray(r["power"]) / pref - 1.0)))
                      for r in tight[1:]), default=None)
        for r in sorted(rs, key=lambda r: (-r["tol_step"], order[r["policy"]])):
            err = (float(np.max(np.abs(np.asarray(r["power"]) / pref - 1.0)))
                   if r["ok"] else None)
            summary.append(dict({k: v for k, v in r.items() if k != "power"},
                                reference=f"{ref_solver} {ref['policy']} tol_step {ref_tol:g}",
                                reference_spread=spread, max_rel_power_error=err,
                                p_end=(r["power"][-1] if r["ok"] else None)))
    date = datetime.date.today().isoformat()
    rec = dict(environment=dict(date=date, host=platform.node(),
                                python=platform.python_version(), numpy=np.__version__,
                                threads="OMP_NUM_THREADS=1, one process per core, 3 cores "
                                        "(taskset), nice 10; 1 run per row (inners are "
                                        "deterministic, seconds are single-shot)"),
               setup=dict(driver="anderson_history_policy.py", steady=STEADY,
                          policies=POLICIES, tols=TOLS,
                          error="max over all steps of |P/P_ref - 1|",
                          reference="same solver/case/dt (SDP3: GMRES SDP3) at the "
                                    "tightest converged tol_step (1e-12 unless it raised), "
                                    "policy keep, else reset; reference_spread = max "
                                    "difference to the other policies there"),
               rows=summary)
    out = HERE / "data" / f"anderson-history-policy-{date}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {out} ({len(summary)} rows)")


def cmd_table(path=None):
    """Markdown: one line per (case, solver, dt, tol_step, max_sweeps) where the
    policies differ, keep vs reset (drop1 / reset2 in the last column), plus a
    count of the identical ones."""
    path = path or sorted((HERE / "data").glob("anderson-history-policy-*.json"))[-1]
    rows = json.loads(Path(path).read_text())["rows"]
    grp = {}
    for r in rows:
        if r["solver"] in REF_SOLVER.values():
            continue
        grp.setdefault((r["case"], r["solver"], r["dt"], r["tol_step"], r["max_sweeps"]),
                       {})[r["policy"]] = r

    def cell(r):
        if r is None:
            return "--"
        if not r["ok"]:
            t = r["error"].split(" s did")[0].replace("time step at t=", "")
            return f"RAISE t={t} s ({r['failed_confirmations']} f)"
        return (f"{r['max_rel_power_error']:.1e} / {r['inners']} / {r['sweeps']} "
                f"({r['failed_confirmations']} f)")

    same, lines = 0, []
    for k in sorted(grp, key=lambda k: (k[1], k[0], -k[2], -k[3])):
        g = grp[k]
        sig = {(r["ok"], r.get("inners"), r.get("sweeps"), r.get("error"))
               for r in g.values()}
        if len(sig) == 1:
            same += 1
            continue
        ke, re_ = g.get("keep"), g.get("reset")
        ratio = (f"{re_['inners'] / ke['inners']:.3f}" if ke and re_ and ke["ok"] and re_["ok"]
                 else "--")
        lines.append(f"| {k[1]} | {k[0]} | {k[2]:g} | {k[3]:.0e}"
                     + (f" (max {k[4]})" if k[4] != 200 else "")
                     + f" | {cell(re_)} | {cell(ke)} | {ratio} | "
                     f"{cell(g.get('drop1'))}; {cell(g.get('reset2'))} | "
                     f"{ke['reference'] if ke else ''} |")
    print("| solver | case | dt [s] | tol_step | reset: err / inners / sweeps (failed conf.) "
          "| keep: same | inners reset/keep | drop1; reset2 | reference |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(lines))
    print(f"\n{same} further (case, solver, dt, tol_step) groups: all policies identical "
          "(no failed confirmation, or none that changed the iterates).")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], *sys.argv[5:6])
    elif sys.argv[1] == "table":
        cmd_table(*sys.argv[2:3])
    elif sys.argv[1] == "collect":
        cmd_collect(sys.argv[2:])
    elif sys.argv[1] == "one":           # one ad-hoc row: case solver dt n tol policy
        a = sys.argv[2:]
        r = run_one(a[0], a[1], float(a[2]), int(a[3]), float(a[4]), a[5])
        print({k: v for k, v in r.items() if k != "power"})
        if r["ok"]:
            print("P(end)", r["power"][-1])
