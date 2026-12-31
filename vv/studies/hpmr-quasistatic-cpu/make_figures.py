"""Figures, tables and number macros of the 2D HP-MR quasi-static CPU report.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only the stored records; nothing is recomputed: summary-, histories-,
metadata- and provenance-DATE of the current run (published HP-MR geometry)
and, for the comparison, summary- and metadata- of 4 December 2026 (former
geometry). The records of 11 August 2026 (no date in their names) are kept and
described in the README.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
ROOT = R.root
NEW, FORMER = "2026-12-31", "2026-12-04"
SUM = list(csv.DictReader(open(ROOT / f"summary-{NEW}.csv")))
HIST = list(csv.DictReader(open(ROOT / f"histories-{NEW}.csv")))
META = json.loads((ROOT / f"metadata-{NEW}.json").read_text())
PROV = json.loads((ROOT / f"provenance-{NEW}.json").read_text())
OLD = list(csv.DictReader(open(ROOT / f"summary-{FORMER}.csv")))
OLD_META = json.loads((ROOT / f"metadata-{FORMER}.json").read_text())
CASES = [c["name"] for c in META["cases"]]
LAB = {c["name"]: c["label"] for c in META["cases"]}
MODES = ("full", "adiabatic", "iqs", "guarded_iqs")
MLAB = {"full": "Full diffusion", "adiabatic": "Adiabatic QS", "iqs": "Time-dependent IQS",
        "guarded_iqs": "Guarded IQS"}
MCOL = {"full": "k", "adiabatic": vv.C["blue"], "iqs": vv.C["orange"], "guarded_iqs": vv.C["red"]}


def row(case, mode, rows=None):
    return next(r for r in (rows or SUM) if r["scenario"] == case and r["mode"] == mode)


def num(r, k):
    return float(r[k])


# ------------------------------------------------------------------ tables
OLD_CASE = {c["name"]: c for c in OLD_META["cases"]}
SHORT = {"slow_symmetric": "Slow", "fast_symmetric": "Fast", "asymmetric": "Asymmetric"}
rows = []
for c in META["cases"]:
    rows.append([c["label"], f"{c['static_worth_pcm']:.1f} (\\${c['static_worth_dollars']:.3f})",
                 f"{OLD_CASE[c['name']]['static_worth_pcm']:.1f}", f"{c['k_from']:.5f} / {OLD_CASE[c['name']]['k_from']:.5f}",
                 f"{c['t_start']:g}--{c['t_start'] + c['t_ramp']:g} s; end {c['t_end']:g} s",
                 f"{c['dt']:g} / {c['dt_thermal']:g} / {c['shape_dt']:g}", f"{c['n_frames']}",
                 f"{c['active_cells']}"])
R.table("cases.tex", "|l|r|r|r|l|r|r|r|",
        ["case", "worth, pcm (\\$)", "4 Dec.\\ worth", "$k_0$ now / 4 Dec.", "drum ramp", "fine / thermal / shape $\\Delta t$ (s)",
         "frames", "cells"], rows)

rows = []
for case in CASES:
    for m in MODES:
        r = row(case, m)
        rows.append([LAB[case] if m == "full" else "", MLAB[m], f"{num(r, 'dynamic_seconds'):.2f}",
                     f"{num(r, 'dynamic_speedup_vs_full'):.2f}$\\times$", r["shape_updates"],
                     r["adjoint_solves"], r["fallback_intervals"],
                     r["neutron_inner_iterations"] if m == "full" else r["iqs_inner_iterations"]])
R.table("performance.tex", "|l|l|r|r|r|r|r|r|",
        ["case", "method", "dynamic (s)", "speedup", "shape upd.", "adjoints", "fallbacks",
         "inner its."], rows, size="\\small")

rows = []
for case in CASES:
    for m in MODES[1:]:
        r = row(case, m)
        rows.append([LAB[case] if m == "adiabatic" else "", MLAB[m],
                     f"{100 * num(r, 'max_relative_power_error'):.2f}",
                     vv.sf(100 * num(r, "peak_power_bias"), 2),
                     f"{num(r, 'max_mean_temperature_error_K'):.3f}",
                     vv.e(num(r, "final_flux_shape_l2_error"), 2),
                     f"{100 * num(r, 'max_iqs_predictor_error'):.1f}" if m != "adiabatic" else "--"])
R.table("accuracy.tex", "|l|l|r|r|r|r|r|",
        ["case", "method", "max $|P$ err.$|$ (\\%)", "peak bias (\\%)", "max $\\bar T$ err. (K)",
         "final shape $L_2$", "predictor disagr. (\\%)"], rows, size="\\small")

g = META["guarded_iqs"]
R.table("guard.tex", "|l|r|", ["guarded-IQS control", "value"],
        [["soft shape-residual threshold", f"{g['residual_tol']:g}"],
         ["hard fallback residual", f"{g['fallback_residual']:g}"],
         ["amplitude-predictor tolerance", f"{g['predictor_tol']:g}"],
         ["adjoint maximum age (corrections)", f"{g['adjoint_every']}"],
         ["adjoint early-refresh residual", f"{g['adjoint_residual_tol']:g}"]])

# former against published geometry, same script and options
rows = []
for case in CASES:
    for m in MODES:
        o, n = row(case, m, OLD), row(case, m)
        inner = "neutron_inner_iterations" if m == "full" else "iqs_inner_iterations"
        err = (lambda r: f"{100 * num(r, 'max_relative_power_error'):.2f}") if m != "full" else (lambda r: "--")
        rows.append([SHORT[case] if m == "full" else "", MLAB[m],
                     f"{num(o, 'dynamic_seconds'):.2f} / {num(n, 'dynamic_seconds'):.2f}",
                     f"{num(o, 'dynamic_speedup_vs_full'):.2f} / {num(n, 'dynamic_speedup_vs_full'):.2f}",
                     f"{err(o)} / {err(n)}" if m != "full" else "--",
                     f"{num(o, 'peak_power'):.4f} / {num(n, 'peak_power'):.4f}",
                     f"{o['shape_updates']} / {n['shape_updates']}", f"{o[inner]} / {n[inner]}"])
R.table("compare.tex", "|l|l|r|r|r|r|r|r|",
        ["case", "method", "dynamic (s)", "speedup", "max $|P|$ err.\\ (\\%)", "peak $P/P_0$",
         "shape upd.", "inner its."], rows, size="\\footnotesize")

# ---------------------------------------------------------------- numbers
sp = {case: {m: num(row(case, m), "dynamic_speedup_vs_full") for m in MODES} for case in CASES}
spo = {case: {m: num(row(case, m, OLD), "dynamic_speedup_vs_full") for m in MODES} for case in CASES}
ero = {case: {m: 100 * num(row(case, m, OLD), "max_relative_power_error") for m in MODES} for case in CASES}
er = {case: {m: 100 * num(row(case, m), "max_relative_power_error") for m in MODES} for case in CASES}
R.number("adiaMin", f"{min(sp[c]['adiabatic'] for c in CASES):.1f}")
R.number("adiaMax", f"{max(sp[c]['adiabatic'] for c in CASES):.1f}")
R.number("iqsMin", f"{min(sp[c]['iqs'] for c in CASES):.1f}")
R.number("iqsMax", f"{max(sp[c]['iqs'] for c in CASES):.1f}")
R.number("guardErrs", " / ".join(f"{er[c]['guarded_iqs']:.1f}" for c in CASES))
R.number("guardSp", " / ".join(f"{sp[c]['guarded_iqs']:.2f}" for c in CASES))
shape_ratio = [num(row(c, "adiabatic"), "final_flux_shape_l2_error")
               / num(row(c, "iqs"), "final_flux_shape_l2_error") for c in CASES]
R.number("shapeRatioMin", f"{min(shape_ratio):.0f}")
R.number("shapeRatioMax", f"{max(shape_ratio):.0f}")
R.number("totalSeconds", f"{META['total_benchmark_seconds']:.1f}")
R.number("runDate", META["timestamp"][:10])
R.number("runCommit", PROV["commit"])
R.number("oldTotalSeconds", f"{OLD_META['total_benchmark_seconds']:.1f}")
nz = [(c, m) for c in CASES for m in MODES[1:]]
R.number("oldSpMin", f"{min(spo[c][m] for c, m in nz):.2f}")
R.number("oldSpMax", f"{max(spo[c][m] for c, m in nz):.2f}")
R.number("newSpMin", f"{min(sp[c][m] for c, m in nz):.2f}")
R.number("newSpMax", f"{max(sp[c][m] for c, m in nz):.2f}")
R.number("oldErrMin", f"{min(ero[c][m] for c, m in nz):.2f}")
R.number("oldErrMax", f"{max(ero[c][m] for c, m in nz):.2f}")
R.number("newErrMin", f"{min(er[c][m] for c, m in nz):.2f}")
R.number("newErrMax", f"{max(er[c][m] for c, m in nz):.2f}")
R.number("iqsErrs", " / ".join(f"{er[c]['iqs']:.2f}" for c in CASES))
R.number("iqsErrsOld", " / ".join(f"{ero[c]['iqs']:.2f}" for c in CASES))
R.number("adiaErrs", " / ".join(f"{er[c]['adiabatic']:.2f}" for c in CASES))
R.number("guardErrsOld", " / ".join(f"{ero[c]['guarded_iqs']:.1f}" for c in CASES))
R.number("guardSpOld", " / ".join(f"{spo[c]['guarded_iqs']:.2f}" for c in CASES))
fullt = {c: (num(row(c, "full", OLD), "dynamic_seconds"), num(row(c, "full"), "dynamic_seconds")) for c in CASES}
R.number("fullTimes", " / ".join(f"{fullt[c][0]:.1f} $\\to$ {fullt[c][1]:.1f}" for c in CASES))
fulli = {c: (int(row(c, "full", OLD)["neutron_inner_iterations"]), int(row(c, "full")["neutron_inner_iterations"]))
         for c in CASES}
R.number("fullInnerRatio", " / ".join(f"{fulli[c][1] / fulli[c][0]:.1f}" for c in CASES))
R.number("worthNew", f"{META['cases'][0]['static_worth_pcm']:.1f}")
R.number("worthOld", f"{OLD_META['cases'][0]['static_worth_pcm']:.1f}")
R.number("worthAsyNew", f"{META['cases'][2]['static_worth_pcm']:.1f}")
R.number("worthAsyOld", f"{OLD_META['cases'][2]['static_worth_pcm']:.1f}")
R.number("kNew", f"{META['cases'][0]['k_from']:.5f}")
R.number("kOld", f"{OLD_META['cases'][0]['k_from']:.5f}")
R.write_numbers()

# ---------------------------------------------------------------- figures
H = {}
for r in HIST:
    H.setdefault((r["scenario"], r["mode"]), []).append(
        (float(r["time_s"]), float(r["power_ratio"]), float(r["mean_temperature_K"])))
H = {k: np.array(sorted(v)) for k, v in H.items()}

fig, axs = plt.subplots(2, 3, figsize=(10.0, 5.4), sharex="col")
for j, c in enumerate(META["cases"]):
    case = c["name"]
    ref = H[(case, "full")]
    for m in MODES:
        h = H[(case, m)]
        axs[0, j].plot(h[:, 0], h[:, 1], color=MCOL[m], lw=1.0 if m != "full" else 1.6,
                       ls="-" if m != "full" else "--", label=MLAB[m])
        if m != "full":
            axs[1, j].plot(h[:, 0], 100 * (h[:, 1] / ref[:, 1] - 1), color=MCOL[m], lw=1.0)
    for ax in axs[:, j]:
        ax.axvspan(c["t_start"], c["t_start"] + c["t_ramp"], color="0.9", zorder=0)
    axs[0, j].set(title=c["label"], ylabel="$P/P_0$" if j == 0 else None)
    axs[1, j].set(xlabel="time (s)", ylabel="power error vs full (%)" if j == 0 else None)
axs[0, 0].legend(fontsize=7)
R.save_fig(fig, "histories")

fig, ax = plt.subplots(figsize=(5.4, 3.6))
mk = {"slow_symmetric": "o", "fast_symmetric": "s", "asymmetric": "^"}
for case in CASES:
    for m in MODES[1:]:
        ax.plot(sp[case][m], er[case][m], mk[case], color=MCOL[m], ms=7)
        ax.plot(spo[case][m], ero[case][m], mk[case], color=MCOL[m], ms=7, mfc="none", alpha=0.6)
        ax.annotate("", (sp[case][m], er[case][m]), (spo[case][m], ero[case][m]),
                    arrowprops=dict(arrowstyle="->", color=MCOL[m], lw=0.6, alpha=0.5))
ax.plot([], [], "o", color="0.4", label="now (filled)")
ax.plot([], [], "o", color="0.4", mfc="none", label="4 Dec. (hollow)")
for m in MODES[1:]:
    ax.plot([], [], "o", color=MCOL[m], label=MLAB[m])
for case in CASES:
    ax.plot([], [], mk[case], color="0.4", label=LAB[case])
ax.axvline(1.0, color="k", lw=0.6, ls=":")
ax.set(xlabel="dynamic speedup vs full diffusion", ylabel="max power-history error (%)",
       ylim=(0, None), title="Speed and accuracy, 4 and 31 December 2026 (CPU, 2 groups)")
ax.legend(fontsize=6.5, ncol=2)
R.save_fig(fig, "tradeoffs")
print("figures and tables written")
