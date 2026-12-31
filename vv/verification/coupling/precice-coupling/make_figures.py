"""Tables and figures of the preCICE report, from data/records.json (S_N records,
stored suite runs) and data/hpmr-20261231/ (HP-MR in its published geometry: junit,
pytest log, participant traces).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = R.load_json("records.json")
esc = vv.tex_escape

# test inventory: what each preCICE test asserts (from the test sources)
INV = [
    ("test\\_coupled\\_precice", "mapping across preCICE is exact", "HP-MR 2D, 2 groups, refine 3",
     "power written = power read, every iteration", "string equality"),
    ("", "both participants see the same iteration count", "", "iteration lists equal", "exact"),
    ("", "lockstep with the internal driver", "", "$k$ per iteration, constant relaxation 0.5",
     "$\\max|\\Delta k| < 10^{-10}$"),
    ("", "energy balance in the external coupling", "", "balance every iteration; source = rated power",
     "$10^{-10}$; rel. $10^{-9}$"),
    ("", "quasi-Newton reaches the same fixed point", "", "IQN-ILS vs Anderson(5): $k$, peak $T$; fewer iterations",
     "$2\\times10^{-8}$; $10^{-4}$~K"),
    ("", "lockstep on the extruded core (slow)", "HP-MR 3D, refine 2, $n_z=10$", "$k$ per iteration; mapping exact",
     "$10^{-10}$"),
    ("test\\_precice\\_sn\\_steady$^\\dagger$", "one implicit window = explicit windows", "S$_N$ thermal toy",
     "22 iterations, 21 rollbacks; every iterate bit-identical", "exact"),
    ("", "relaxed implicit coupling, same fixed point", "", "final $T$, $k$ vs 40 explicit windows; 2nd iterate differs",
     "$10^{-7}$~K, $10^{-8}$; $>1$~K"),
    ("test\\_precice\\_sn\\_transient$^\\dagger$", "explicit windows = in-process explicit", "S$_N$ toy transient",
     "power trace, window 0.04", "$10^{-12}$"),
    ("", "implicit windows = in-process implicit", "", "power trace; $\\ge 2$ iterations per window", "$10^{-8}$"),
    ("", "explicit gap halves with the window", "", "gap ratio for windows 0.04, 0.02, 0.01", "1.6--2.5"),
]
R.table("inventory.tex", "|l|p{0.24\\textwidth}|p{0.15\\textwidth}|p{0.27\\textwidth}|l|",
        ["module", "test", "problem", "compared", "limit"], [list(r) for r in INV], size="\\small")

rows = []
for run in D["sn_runs"]:
    lg = run["log"]
    setup = {d["test"]: d["seconds"] for d in lg["durations"] if d["phase"] == "setup"}
    rows.append([run["label"], lg["host"], lg["job"], lg["precice_version"] or "", f"{lg['passed']}",
                 f"{setup.get('test_one_implicit_window_equals_the_explicit_windows_iterate_by_iterate', 0):.0f}",
                 f"{setup.get('test_explicit_windows_are_the_in_process_explicit_coupling', 0):.0f}",
                 f"{lg['total_s']:.0f}"])
R.table("sn_runs.tex", "|l|l|r|l|r|r|r|r|",
        ["platform", "node", "job", "preCICE", "passed", "steady (s)", "transient (s)", "total (s)"], rows)

rows = []
for r in D["hpmr_suite"]:
    st = ", ".join(sorted({c["status"] for c in r["cases"]})) or "not collected"
    rows.append([esc(r["file"]), r["host"], r["timestamp"][:16].replace("T", " "), st])
rows.append(["data/hpmr-20261231/junit.xml (job 12803188)", "cn042 (merlin7 CPU)", "2026-12-31 20:11",
             "passed (6/6)"])
rows.append(["data/hpmr-gh200-20261231/junit.xml (job 1550759)", "GH200 (gmerlin7)", "2026-12-31 20:13",
             "passed (6/6)"])
R.table("hpmr_suite.tex", "|l|l|l|l|", ["record", "node", "date", "test\\_coupled\\_precice"], rows)

a = D["archived_sn_steady"]
rows = [["implicit window, no acceleration", f"{a['implicit_iterations']} iterations, {a['rollbacks']} rollbacks; bit-identical to explicit windows"],
        ["constant relaxation 0.5, rel. conv. $10^{-12}$", f"{a['relaxed_iterations']} iterations; final $T$ within {vv.e(a['relaxed_vs_explicit_T_K'], 1)}~K, $k$ within {vv.e(a['relaxed_vs_explicit_k'], 0)} of {a['explicit_windows']} explicit windows"],
        ["same, second iterate", f"differs by {a['relaxed_second_iterate_gap_K']:.1f}~K (a different path)"],
        ["real preCICE vs in-process stand-in", f"{vv.e(a['real_vs_inprocess_K'], 0)}~K (different NumPy/SciPy builds)"]]
R.table("archived_sn.tex", "|l|p{0.55\\textwidth}|", ["S$_N$ steady case (2026-12-03, CPU)", "archived value"], rows,
        size="\\small")

# ------------------------------------------------------------------ HP-MR record of 2026-12-31
# From request 0304 (merlin7 cn042, job 12803188, envs/precice, preCICE 3.5.0):
# junit.xml, the pytest log and the per-test participant traces of the pytest basetemp.
HP = R.data / "hpmr-20261231"
RUNS = [  # (key, label, pytest tmp dir, colour, linestyle)
    ("c2", "2-D, constant relaxation 0.5", "precice_const0", vv.C["blue"], "-"),
    ("q2", "2-D, IQN-ILS", "test_quasi_newton_reaches_the_0", vv.C["red"], "-"),
    ("c3", "3-D ($n_z=10$), constant relaxation 0.5", "test_lockstep_on_the_extruded_0", vv.C["green"], "--"),
]


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def read_conv(p):
    """preCICE <participant>-convergence.log: iteration, ResRel(Temperature), ResRel(Power)."""
    rows = [ln.split() for ln in p.read_text().splitlines()[1:] if ln.strip()]
    return np.array([[float(x) for x in r[1:4]] for r in rows])


hj = R.data.joinpath("hpmr-20261231", "junit.xml").read_text()
suite = dict(re.findall(r'(\w+)="([^"]*)"', re.search(r"<testsuite ([^>]*)>", hj).group(1)))
cases = [dict(name=n, seconds=float(t), status="passed" if body in ("/>", "") else
              ("skipped" if "<skipped" in body else "failed"))
         for n, t, body in re.findall(r'<testcase classname="[^"]*" name="([^"]+)" time="([^"]+)"\s*(/>|>.*?</testcase>)',
                                      hj, re.S)]
hlog = (HP / "pytest-12803188.log").read_text()
hsetup = {c.split("::")[-1]: float(s) for s, c in re.findall(r"([\d.]+)s setup\s+(\S+)", hlog)}
hcall = {c.split("::")[-1]: float(s) for s, c in re.findall(r"([\d.]+)s call\s+(\S+)", hlog)}
assert len(cases) == 6 and all(c["status"] == "passed" for c in cases), cases

T = {}
for key, label, d, *_ in RUNS:
    n, t = read_csv(HP / d / "neutronics.csv"), read_csv(HP / d / "thermal.csv")
    it_log = (HP / d / "precice-Thermal-iterations.log").read_text().split("\n")[1].split()
    T[key] = dict(n=n, t=t, conv=read_conv(HP / d / "precice-Thermal-convergence.log"),
                  precice_iters=int(it_log[2]),
                  k=np.array([float(r["k_eff"]) for r in n]),
                  tmax=np.array([float(r["T_max"]) for r in t]),
                  pmax=np.array([float(r["power_max"]) for r in n]),
                  exact=sum(a["power_max"] == b["power_max"] for a, b in zip(n, t)),
                  same_iters=[r["iteration"] for r in n] == [r["iteration"] for r in t],
                  balance=max(float(r["balance"]) for r in t),
                  source=float(t[-1]["source_watts"]),
                  outer=sorted({int(r["outer_iterations"]) for r in n}),
                  cg=sorted({int(r["cg_iterations"]) for r in t}),
                  step_s=float(np.median([float(r["seconds"]) for r in n])))
nc, nq, n3 = (len(T[k]["n"]) for k in ("c2", "q2", "c3"))
dk_cq = abs(T["c2"]["k"][-1] - T["q2"]["k"][-1])
dT_cq = abs(T["c2"]["tmax"][-1] - T["q2"]["tmax"][-1])

# what each test does, its junit time and what the record shows
WHAT = {
    "test_the_mapping_across_precice_is_exact":
        ("2-D, constant", f"power\\_max written = read as strings: {T['c2']['exact']}/{nc} iterations"),
    "test_both_participants_see_the_same_iteration_count":
        ("2-D, constant", f"iteration lists equal ({nc} = {len(T['c2']['t'])})"),
    "test_lockstep_with_the_internal_driver":
        ("2-D, constant vs internal", f"$\\max|\\Delta k|<10^{{-10}}$ over {nc} iterations (asserted)"),
    "test_the_energy_balance_holds_in_the_external_coupling":
        ("2-D, constant", f"max balance {vv.e(T['c2']['balance'], 1)}; source {T['c2']['source']:.0f}~W"),
    "test_quasi_newton_reaches_the_same_fixed_point":
        ("2-D, IQN-ILS vs internal", f"{nq} iterations; $k$, $T_{{\\max}}$ vs Anderson(5) within $2\\times10^{{-8}}$, $10^{{-4}}$~K"),
    "test_lockstep_on_the_extruded_core":
        ("3-D, constant vs internal", f"$\\max|\\Delta k|<10^{{-10}}$ over {n3} iterations; mapping exact {T['c3']['exact']}/{n3}"),
}
rows = []
for c in cases:
    prob, shows = WHAT[c["name"]]
    nm = c["name"].removeprefix("test_").replace("_", " ").replace("precice", "preCICE").replace("quasi newton", "quasi-Newton")
    fx = hsetup.get(c["name"], 0.0)
    rows.append([nm, prob, f"{c['seconds']:.1f}", f"{fx:.1f}" if fx > 0.05 else "--", "\\pass", shows])
rows.append(["\\textbf{total} (pytest)", "", f"{float(suite['time']):.1f}", "", f"{len(cases)}/{len(cases)}", ""])
R.table("hpmr_pass.tex", "|p{0.25\\textwidth}|p{0.15\\textwidth}|r|r|l|p{0.33\\textwidth}|",
        ["test", "participants", "junit (s)", "fixture (s)", "", "what the record shows"], rows, size="\\small")

cols = [T[k] for k, *_ in RUNS]
rows = [["coupling iterations (neutronics / thermal / preCICE)"] + [f"{len(r['n'])} / {len(r['t'])} / {r['precice_iters']}" for r in cols],
        ["final preCICE rel. residual, $T$"] + [vv.e(r["conv"][-1, 1], 1) for r in cols],
        ["final preCICE rel. residual, $q$"] + [vv.e(r["conv"][-1, 2], 1) for r in cols],
        ["final $k_{\\rm eff}$"] + [f"{r['k'][-1]:.12f}" for r in cols],
        ["final $T_{\\max}$ (K, thermal side)"] + [f"{r['tmax'][-1]:.9f}" for r in cols],
        ["power written = read (strings)"] + [f"{r['exact']}/{len(r['n'])} iterations" for r in cols],
        ["max energy-balance residual"] + [vv.e(r["balance"], 1) for r in cols],
        ["thermal source, \\code{source\\_watts} (W)"] + [f"{r['source']:.0f}" for r in cols],
        ["eigen outer its / CG its per step"] + [f"{r['outer'][0]} / {r['cg'][0]}" for r in cols],
        ["neutronics step (s, median)"] + [f"{r['step_s']:.2f}" for r in cols]]
R.table("hpmr_runs.tex", "|l|r|r|r|",
        ["", "2-D, constant 0.5", "2-D, IQN-ILS", "3-D ($n_z=10$), constant 0.5"], rows, size="\\small")

R.number("hpmrPassed", f"{sum(c['status'] == 'passed' for c in cases)}/{len(cases)}")
R.number("hpmrTotal", f"{float(suite['time']):.0f}")
R.number("hpmrHost", suite["hostname"])
R.number("hpmrConst", nc)
R.number("hpmrIqn", nq)
R.number("hpmrThreeD", n3)
R.number("hpmrBalance", vv.e(max(T[k]["balance"] for k in T), 1))
R.number("hpmrDkCQ", "0" if dk_cq == 0 else vv.e(dk_cq, 1))
R.number("hpmrDTCQ", "0" if dT_cq == 0 else vv.e(dT_cq, 1))
R.number("hpmrThreeDs", f"{next(c['seconds'] for c in cases if 'extruded' in c['name']):.0f}")
R.number("hpmrFixtures", f"{hsetup['test_the_mapping_across_precice_is_exact']:.0f}")

# convergence histories: distance to the converged state, per coupling iteration
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True)
ref = {"c2": "q2", "q2": "q2", "c3": "c3"}   # 2-D: IQN-ILS end point (res. 1e-16); 3-D: its own last iterate
for key, label, _, col, ls in RUNS:
    r, rr = T[key], T[ref[key]]
    it = np.arange(1, len(r["k"]) + 1)
    for ax, y in ((axs[0, 0], np.abs(r["k"] - rr["k"][-1])),
                  (axs[0, 1], np.abs(r["tmax"] - rr["tmax"][-1])),
                  (axs[1, 0], np.abs(r["pmax"] - rr["pmax"][-1]) / rr["pmax"][-1])):
        m = y > 0
        ax.semilogy(it[m], y[m], ls, color=col, marker="o", ms=2.5, lw=1.1, label=label)
    axs[1, 1].semilogy(r["conv"][:, 0], r["conv"][:, 1], ls, color=col, marker="o", ms=2.5, lw=1.1, label=label)
axs[1, 1].axhline(1e-10, color=vv.C["grey"], lw=0.8, ls=":")
axs[1, 1].text(1, 2.5e-10, "convergence limit $10^{-10}$", fontsize=7, color=vv.C["grey"])
axs[0, 0].set(ylabel="$|k_i-k_\\infty|$", title="$k_{\\rm eff}$ (neutronics)")
axs[0, 1].set(ylabel="error (K)", title="peak temperature $T_{\\max}$ (thermal)")
axs[1, 0].set(ylabel="relative error", xlabel="coupling iteration", title="peak power density (exchanged)")
axs[1, 1].set(ylabel="relative residual", xlabel="coupling iteration", title="preCICE residual of $T$")
axs[0, 0].axhline(1e-12, color=vv.C["grey"], lw=0.8, ls=":")
axs[0, 0].text(1, 1.6e-12, "CSV precision", fontsize=7, color=vv.C["grey"])
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.03, 1, 1))
R.save_fig(fig, "hpmr_convergence")

# ------------------------------------------------------------------ HP-MR on a GH200 (2026-12-31)
# From request 0304 (gmerlin7, job 1550759, envs/precice-aarch64,
# preCICE 3.5.0 from source, CuPy 13.6; participants and internal driver on device "auto").
HG = R.data / "hpmr-gh200-20261231"
gj = HG.joinpath("junit.xml").read_text()
gsuite = dict(re.findall(r'(\w+)="([^"]*)"', re.search(r"<testsuite ([^>]*)>", gj).group(1)))
gcases = [dict(name=n, seconds=float(t), status="passed" if body in ("/>", "") else
               ("skipped" if "<skipped" in body else "failed"))
          for n, t, body in re.findall(r'<testcase classname="[^"]*" name="([^"]+)" time="([^"]+)"\s*(/>|>.*?</testcase>)',
                                       gj, re.S)]
assert len(gcases) == 6 and all(c["status"] == "passed" for c in gcases), gcases
cprops = dict(re.findall(r'<property name="([^"]+)" value="([^"]*)"', hj))
gprops = dict(re.findall(r'<property name="([^"]+)" value="([^"]*)"', gj))
G = {}
for key, label, d, *_ in RUNS:
    n, t = read_csv(HG / d / "neutronics.csv"), read_csv(HG / d / "thermal.csv")
    G[key] = dict(n=n, k=np.array([float(r["k_eff"]) for r in n]),
                  tmax=np.array([float(r["T_max"]) for r in t]),
                  step_s=float(np.median([float(r["seconds"]) for r in n])))
rows = [["record", "data/hpmr-20261231 (job 12803188)", "data/hpmr-gh200-20261231 (job 1550759)"],
        ["node", f"{suite['hostname']} (merlin7 CPU)", f"{gsuite['hostname']} (GH200)"],
        ["tests passed / pytest time (s)", f"{len(cases)}/{len(cases)} / {float(suite['time']):.0f}",
         f"{len(gcases)}/{len(gcases)} / {float(gsuite['time']):.0f}"]]
for key, label, *_ in RUNS:
    t_, g_ = T[key], G[key]
    rows.append([f"{label}: iterations", f"{len(t_['k'])}", f"{len(g_['k'])}"])
    rows.append([f"{label}: final $k$, $|k_{{\\rm GH200}}-k_{{\\rm CPU}}|$", f"{t_['k'][-1]:.12f}",
                 f"{g_['k'][-1]:.12f} ({vv.e(abs(g_['k'][-1] - t_['k'][-1]), 1) if g_['k'][-1] != t_['k'][-1] else '0'})"])
    rows.append([f"{label}: neutronics step (s, median)", f"{t_['step_s']:.3f}", f"{g_['step_s']:.3f}"])
rows.append(["lockstep 2-D / 3-D: max $|\\Delta k|$ preCICE vs internal",
             f"{cprops['lockstep_2d_max_dk']} / {cprops['lockstep_3d_max_dk']}", f"{gprops['lockstep_2d_max_dk']} / {gprops['lockstep_3d_max_dk']}"])
rows.append(["lockstep 2-D / 3-D: max $|\\Delta T_{\\max}|$ (K, in)", f"{cprops['lockstep_2d_max_dTmax_in_K']} / {cprops['lockstep_3d_max_dTmax_in_K']}",
             f"{gprops['lockstep_2d_max_dTmax_in_K']} / {gprops['lockstep_3d_max_dTmax_in_K']}"])
R.table("hpmr_gh200.tex", "|p{0.42\\textwidth}|r|r|", ["", "merlin7 CPU", "GH200"], rows, size="\\small")
R.number("cpuLockDk", f"{max(float(cprops['lockstep_2d_max_dk']), float(cprops['lockstep_3d_max_dk'])):.1e}")
R.number("ghPassed", f"{sum(c['status'] == 'passed' for c in gcases)}/{len(gcases)}")
R.number("ghTotal", f"{float(gsuite['time']):.0f}")
R.number("ghHost", gsuite["hostname"])
R.number("ghDkCpu", vv.e(max(abs(G[k]["k"][-1] - T[k]["k"][-1]) for k in G) or 1e-16, 1))
R.number("ghLockDk", f"{max(float(gprops['lockstep_2d_max_dk']), float(gprops['lockstep_3d_max_dk'])):.1e}")

R.number("nSnPassed", D["sn_runs"][0]["log"]["passed"])
R.number("runDate", D["provenance"]["date"][:10])
R.write_numbers()

fig, ax = plt.subplots(figsize=(6.2, 2.8))
labels = [r["label"] for r in D["sn_runs"]]
steady, trans, other = [], [], []
for run in D["sn_runs"]:
    lg = run["log"]
    s = sum(d["seconds"] for d in lg["durations"] if "steady" in d["test"] or "implicit_window" in d["test"]
            or "relaxed" in d["test"])
    t = sum(d["seconds"] for d in lg["durations"]) - s
    steady.append(s)
    trans.append(t)
    other.append(max(lg["total_s"] - s - t, 0))
y = np.arange(len(labels))
ax.barh(y, steady, color=vv.C["blue"], label="steady test (3 couplings)")
ax.barh(y, trans, left=steady, color=vv.C["red"], label="transient test (6 couplings)")
ax.barh(y, other, left=np.array(steady) + np.array(trans), color="0.7", label="other")
ax.set_yticks(y, labels)
ax.set(xlabel="wall time (s)", title="S$_N$ preCICE tests: wall time per platform")
ax.legend(fontsize=7)
R.save_fig(fig, "timing")
print("tables written")
