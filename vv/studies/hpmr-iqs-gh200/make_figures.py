"""Figures, tables and numbers of the guarded-IQS GH200 record.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only the stored records; nothing is recomputed:
- rerun-20261231/: the current record, on the published HP-MR geometry:
  reference, guarded-0.02, fixed and the halved-dt reference-dt0.025;
- rerun-20261204/: the same four cases on the former geometry;
- recheck-20261029/: the superseded 2026-10-29 re-check (its reference
  predates O12);
- adaptive-fallback-r4-nz20.json: the August 2026 calibration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
RC = R.root / "recheck-20261029"
JOBS = {"reference": "241674-reference", "guarded-0.005": "241675-guarded-0.005",
        "guarded-0.01": "241676-guarded-0.01", "guarded-0.02": "241677-guarded-0.02",
        "fixed": "241678-fixed"}
REC = {k: json.loads((RC / v / "record.json").read_text()) for k, v in JOBS.items()}
S1 = json.loads((RC / "summary-1s.json").read_text())
S10 = json.loads((RC / "summary-10s.json").read_text())
AUG = json.loads((R.root / "adaptive-fallback-r4-nz20.json").read_text())
STALLS = S1["reference_stalls"]
LAB = {"guarded-0.005": "guarded 0.005", "guarded-0.01": "guarded 0.01", "guarded-0.02": "guarded 0.02",
       "fixed": "fixed cadence", "reference": "full diffusion"}
COL = {"guarded-0.02": vv.C["red"], "fixed": vv.C["blue"], "reference": "k",
       "guarded-0.005": vv.C["orange"], "guarded-0.01": vv.C["purple"]}


def stall_windows():
    """Merge consecutive 1 s stall windows."""
    out = []
    for s in sorted(STALLS, key=lambda s: s["t_from"]):
        if out and abs(out[-1][1] - s["t_from"]) < 1e-9:
            out[-1][1] = s["t_to"]
            out[-1][2] += s["stalled"]
            out[-1][3] = max(out[-1][3], s["largest_jump"])
        else:
            out.append([s["t_from"], s["t_to"], s["stalled"], s["largest_jump"]])
    return out


WIN = stall_windows()

# ----------------------------------------------------------------- tables
rows = []
cases = ("guarded-0.005", "guarded-0.01", "guarded-0.02", "fixed", "reference")
c1, c10 = S1["cases"], S10["cases"]
fields = [
    ("transient wall time (s)", lambda k: f"{c1[k]['transient_seconds']:,.0f}".replace(",", "{,}")),
    ("shape updates", lambda k: str(c1[k]["shape_updates"] or "--")),
    ("IQS shape solves", lambda k: str(c1[k]["iqs_shape_solves"] or "--")),
    ("adjoint solves", lambda k: str(c1[k]["adjoint_solves"] or "--")),
    ("full-diffusion fallbacks", lambda k: "--" if k == "reference" else str(c1[k]["fallbacks"])),
    ("predictor interval rejections", lambda k: "--" if k in ("reference", "fixed")
     else str(c1[k]["interval_rejections"])),
    ("largest predictor disagreement (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c1[k]['max_predictor_disagreement']:.2f}"),
    ("peak $P/P_0$ (time)", lambda k: f"{c1[k]['peak_power']:.4f} ({c1[k]['peak_time']:.0f} s)"),
    ("final $P/P_0$ (200 s)", lambda k: f"{c1[k]['final_power']:.4f}"),
    ("max error, 10 s samples (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c10[k]['max_abs_relative_error']:.3f}"),
    ("max error, every step outside stalls (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c1[k]['max_abs_relative_error_unstalled']:.3f}"),
]
for name, fn in fields:
    rows.append([name] + [fn(k) for k in cases])
R.table("recheck.tex", "|l|r|r|r|r|r|", ["quantity"] + [LAB[k] for k in cases], rows, size="\\small")

rows = [[f"{w[0]:g}--{w[1]:g} s", f"{w[2]}", vv.e(w[3], 1)] for w in WIN]
R.table("stalls.tex", "|l|r|r|", ["reference stall window", "stalled steps", "largest catch-up jump"],
        rows)

ref = REC["reference"]
t_ref, p_ref = np.array(ref["times"]), np.array(ref["power"])
rows = []
for t in (1, 3, 5, 10, 20, 40, 60, 110, 160, 200):
    i = int(np.argmin(np.abs(t_ref - t)))
    g, f = REC["guarded-0.02"]["power"][i], REC["fixed"]["power"][i]
    stalled = any(w[0] <= t <= w[1] for w in WIN)
    rows.append([f"{t}{'$^*$' if stalled else ''}", f"{p_ref[i]:.5f}", f"{g:.5f}",
                 vv.sf(100 * (g / p_ref[i] - 1), 3), f"{f:.5f}", vv.sf(100 * (f / p_ref[i] - 1), 3)])
R.table("samples.tex", "|r|r|r|r|r|r|", ["$t$ (s)", "full diffusion", "guarded 0.02", "error (\\%)",
                                         "fixed", "error (\\%)"], rows)

A = AUG
g, fx = A["guarded_iqs"], A["fixed_cadence_iqs_baseline"]
rows = [["Slurm job", f"{g['job_id']}", f"{fx['job_id']}"],
        ["transient (s)", f"{g['transient_s']}", f"{fx['transient_s']}"],
        ["shape updates", f"{g['shape_updates']}", f"{fx['shape_updates']}"],
        ["IQS shape solves", f"{g['iqs_shape_solves']}", f"{fx['iqs_shape_solves']}"],
        ["adjoint solves", f"{g['adjoint_solves']}", f"{fx['adjoint_solves']}"],
        ["full-diffusion fallbacks", f"{g['full_diffusion_fallbacks']}", f"{fx['full_diffusion_fallbacks']}"],
        ["peak $P/P_0$ (time)", f"{g['peak_power']} ({g['peak_power_time_s']:.0f} s)",
         f"{fx['peak_power']} ({fx['peak_power_time_s']:.0f} s)"],
        ["final $P/P_0$", f"{g['final_power']}", f"{fx['final_power']}"],
        ["max sampled error through 110 s (\\%)",
         f"{100 * A['comparison']['maximum_sampled_guarded_power_error_fraction_through_110s']:.3f}",
         f"{100 * A['comparison']['maximum_sampled_fixed_power_error_fraction_through_110s']:.3f}"]]
R.table("august.tex", "|l|r|r|", ["August 2026 calibration", "guarded IQS", "fixed-cadence IQS"], rows)

rows = [[f"{h['time_s']:.0f}", f"{h['full']:.5f}", f"{h['guarded']:.5f}", vv.sf(h["guarded_error_percent"], 3),
         f"{h['fixed']:.5f}", vv.sf(h["fixed_error_percent"], 3)] for h in A["comparison"]["power_history"]]
R.table("august_samples.tex", "|r|r|r|r|r|r|", ["$t$ (s)", "full diffusion", "guarded", "error (\\%)",
                                                "fixed", "error (\\%)"], rows, size="\\small")

# --------------------------------------------------------------- numbers
R.number("guardMax", f"{100 * c1['guarded-0.02']['max_abs_relative_error_unstalled']:.3f}")
R.number("fixedMax", f"{100 * c1['fixed']['max_abs_relative_error_unstalled']:.2f}")
R.number("costRatio", f"{c1['guarded-0.02']['transient_seconds'] / c1['fixed']['transient_seconds']:.2f}")
R.number("refRatio", f"{c1['reference']['transient_seconds'] / c1['guarded-0.02']['transient_seconds']:.1f}")
R.number("augGuard", f"{100 * A['comparison']['maximum_sampled_guarded_power_error_fraction_through_110s']:.3f}")
R.number("augFixed", f"{100 * A['comparison']['maximum_sampled_fixed_power_error_fraction_through_110s']:.2f}")
R.number("nStallSteps", sum(w[2] for w in WIN))

# --------------------------------------------------------------- figures
fig, axs = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True,
                        gridspec_kw=dict(height_ratios=[1.1, 1]))
for k in ("reference", "fixed", "guarded-0.02"):
    r = REC[k]
    axs[0].plot(r["times"], r["power"], color=COL[k], lw=1.6 if k == "reference" else 1.0,
                ls="--" if k == "reference" else "-", label=LAB[k])
for k in ("fixed", "guarded-0.02"):
    p = np.array(REC[k]["power"])
    axs[1].plot(t_ref, 100 * (p / p_ref - 1), color=COL[k], lw=0.9, label=LAB[k])
fb = REC["guarded-0.02"]["fallback_times"]
axs[1].plot(fb, np.zeros(len(fb)), "kx", ms=5, label="guarded fallbacks")
for ax in axs:
    for i, w in enumerate(WIN):
        ax.axvspan(w[0], w[1], color="0.85", zorder=0, label="reference stalls" if i == 0 else None)
    ax.set_xscale("symlog", linthresh=10)
axs[0].set(ylabel="$P/P_0$", title="3D HP-MR, r4/nz20, 11 groups, +0.309 \\$ drum ramp (1-5 s), GH200"
           .replace("\\$", "$"))
axs[0].title.set_text("3D HP-MR, r4/nz20, 11 groups, +0.309 dollar drum ramp (1-5 s), GH200")
axs[1].set(xlabel="time (s), linear to 10 s then log", ylabel="error vs full diffusion (%)", ylim=(-9, 5))
axs[0].legend(fontsize=7)
axs[1].legend(fontsize=7, loc="lower right")
R.save_fig(fig, "history")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2))
for k in ("guarded-0.005", "guarded-0.02", "fixed"):
    r = REC[k]
    axs[0].plot(r["predictor_disagreement_times"], 100 * np.array(r["predictor_disagreement"]), ".",
                ms=3, color=COL[k], label=LAB[k])
axs[0].axhline(2.0, color=vv.C["red"], lw=0.6, ls=":", label="tol 0.02")
axs[0].axhline(0.5, color=vv.C["orange"], lw=0.6, ls=":", label="tol 0.005")
axs[0].set(xscale="symlog", xlim=(0, 210), xlabel="time (s), linear to 10 s then log", ylabel="predictor disagreement (%)",
           title="Amplitude-predictor disagreement")
axs[0].legend(fontsize=6.5)
for ax in axs:
    ax.set_xscale("symlog", linthresh=10)
r = REC["guarded-0.02"]
axs[1].semilogy(r["residual_times"], np.maximum(r["shape_residual"], 1e-8), ".", ms=2.5,
                color=vv.C["grey"], label="shape residual")
for reason, mk, c in (("residual", "o", vv.C["red"]), ("full_diffusion_fallback", "x", "k"),
                      ("maximum_interval", "|", vv.C["blue"])):
    ts = [t for t, rr in zip(r["shape_update_times"], r["shape_update_reasons"]) if rr == reason]
    axs[1].plot(ts, np.full(len(ts), 3e-2), mk, ms=4, color=c, mfc="none",
                label=f"{reason.replace('_', ' ')} ({len(ts)})")
axs[1].axhline(0.002, color=vv.C["red"], lw=0.6, ls=":")
axs[1].axhline(0.01, color="k", lw=0.6, ls=":")
axs[1].set(xscale="symlog", xlim=(0, 210), xlabel="time (s), linear to 10 s then log", ylabel="projected shape residual",
           title="Guarded 0.02: residual and shape-update reasons")
axs[1].legend(fontsize=6, loc="lower right")
axs[1].set_xscale("symlog", linthresh=10)
axs[1].set_xlim(0, 210)
R.save_fig(fig, "guard_activity")
# ============================================ 2026-12-04 rerun (former geometry)
RR = R.root / "rerun-20261204"
RJOBS = {"reference": "531653-reference", "guarded-0.02": "531654-guarded-0.02",
         "fixed": "531655-fixed", "reference-dt0.025": "531656-reference-dt0.025"}
RREC = {k: json.loads((RR / v / "record.json").read_text()) for k, v in RJOBS.items()}
RS1 = json.loads((RR / "summary-1s.json").read_text())
RS10 = json.loads((RR / "summary-10s.json").read_text())
r1, r10 = RS1["cases"], RS10["cases"]
DT_THERMAL = RREC["reference"]["args"]["dt_thermal"]
LAB["reference-dt0.025"] = "full diffusion, dt 0.025 s"
COL["reference-dt0.025"] = vv.C["green"]
rt, rp = np.array(RREC["reference"]["times"]), np.array(RREC["reference"]["power"])


def history(rec):
    return np.array(rec["times"]), np.array(rec["power"])


def error_on_grid(k):
    """Error of case k against the dt 0.05 s reference at the step times both
    histories share (no interpolation: across a drum-frame prompt jump a
    linear interpolation of the 0.05 s history is not a reference value)."""
    t, p = history(RREC[k])
    j = np.clip(np.searchsorted(rt, t - 1e-9), 0, len(rt) - 1)
    ok = (np.abs(rt[j] - t) < 1e-9) & (t > 0)
    return t[ok], p[ok] / rp[j[ok]] - 1.0


def worst(t, e, lo=0.0, hi=np.inf):
    m = (t > lo) & (t <= hi)
    i = int(np.argmax(np.abs(e[m])))
    return float(abs(e[m][i])), float(t[m][i])


def stall_evidence(rec, tol):
    """What the stall heuristic flags in one full-diffusion history, and what
    the flagged steps look like (exact zeros = steps accepted unchanged, O12)."""
    t, p = history(rec)
    dt = rec["args"]["dt"]
    c = np.diff(p) / p[1:]
    tt = t[1:]
    flag = np.abs(c) < tol
    flag[:np.flatnonzero(~flag)[0]] = False
    run = longest = 0
    for f in flag:
        run = run + 1 if f else 0
        longest = max(longest, run)
    phase = (tt - dt) / DT_THERMAL
    first_after_exchange = np.abs(phase - np.round(phase)) < 1e-6
    return dict(flagged=int(flag.sum()), zero=int(np.sum(flag & (c == 0.0))),
                tiny=int(np.sum(flag & (np.abs(c) < 1e-6))), longest=longest,
                at_exchange=int(np.sum(flag & first_after_exchange)),
                smallest=float(np.abs(c[flag]).min()))


def merged(windows):
    out = []
    for s in sorted(windows, key=lambda s: s["t_from"]):
        if out and abs(out[-1][1] - s["t_from"]) < 1e-9:
            out[-1][1] = s["t_to"]
        else:
            out.append([s["t_from"], s["t_to"]])
    return ", ".join(f"{a:g}--{b:g}" for a, b in out) + " s"


ERR = {k: error_on_grid(k) for k in ("guarded-0.02", "fixed", "reference-dt0.025")}
WORST = {k: worst(*ERR[k]) for k in ERR}
DT_LATE = worst(*ERR["reference-dt0.025"], lo=5.0)
for k in ("guarded-0.02", "fixed"):   # same grid: the tool's every-step number is this one
    assert abs(WORST[k][0] - r1[k]["max_abs_relative_error_unstalled"]) < 1e-12, k

rcases = ("guarded-0.02", "fixed", "reference", "reference-dt0.025")
iqs = ("guarded-0.02", "fixed")


def ival(k, key, fmt=str):
    return fmt(r1[k][key]) if k in iqs and r1[k][key] is not None else "--"


fields = [
    ("Slurm job (all on gpu002)", lambda k: r1[k]["job"]),
    ("time step, end time", lambda k: f"{RREC[k]['args']['dt']:g} s, {RREC[k]['args']['t_end']:g} s"),
    ("diffusion step \\code{tol\\_step}", lambda k: vv.e(r1[k]["tol_step"], 0)
     + ("" if k.startswith("reference") else " (default)")),
    ("transient wall time (s)", lambda k: f"{r1[k]['transient_seconds']:,.0f}".replace(",", "{,}")),
    ("shape updates", lambda k: ival(k, "shape_updates")),
    ("IQS shape solves", lambda k: ival(k, "iqs_shape_solves")),
    ("adjoint solves", lambda k: ival(k, "adjoint_solves")),
    ("full-diffusion fallbacks", lambda k: ival(k, "fallbacks")),
    ("predictor interval rejections", lambda k: "--" if k != "guarded-0.02"
     else str(r1[k]["interval_rejections"])),
    ("largest predictor disagreement (\\%)", lambda k: ival(
        k, "max_predictor_disagreement", lambda x: f"{100 * x:.2f}")),
    ("peak $P/P_0$ (time)", lambda k: f"{r1[k]['peak_power']:.4f} ({r1[k]['peak_time']:.0f} s)"),
    ("$P/P_0$ at the end", lambda k: f"{r1[k]['final_power']:.4f}"),
    ("max error, every step (\\%, time)", lambda k: "--" if k == "reference" else
     f"{100 * WORST[k][0]:.3f} ({WORST[k][1]:.2f} s){'$^\\dagger$' if k == 'reference-dt0.025' else ''}"),
    ("max error, 10 s samples (\\%, time)", lambda k: "--" if k == "reference" else
     f"{100 * r10[k]['max_abs_relative_error']:.3f} ({r10[k]['max_error_time']:.0f} s)"),
    ("2026-10-29 record, every step outside stalls (\\%)", lambda k: f"{100 * c1[k]['max_abs_relative_error_unstalled']:.3f}"
     if k in iqs else "--"),
]
R.table("rerun.tex", "|l|r|r|r|r|", ["quantity"] + ["guarded 0.02", "fixed cadence", "full diffusion",
                                                    "full diffusion"],
        [[name] + [fn(k) for k in rcases] for name, fn in fields], size="\\small")

td, pd = history(RREC["reference-dt0.025"])
rows = []
for t in (1, 3, 5, 10, 20, 40, 60, 110, 160, 200):
    i = int(np.argmin(np.abs(rt - t)))
    g, f = RREC["guarded-0.02"]["power"][i], RREC["fixed"]["power"][i]
    row = [f"{t}", f"{rp[i]:.5f}", f"{g:.5f}", vv.sf(100 * (g / rp[i] - 1), 3),
           f"{f:.5f}", vv.sf(100 * (f / rp[i] - 1), 3)]
    if t <= td[-1] + 1e-9:
        j = int(np.argmin(np.abs(td - t)))
        row += [f"{pd[j]:.5f}", vv.sf(100 * (pd[j] / rp[i] - 1), 3)]
    else:
        row += ["--", "--"]
    rows.append(row)
R.table("rerun_samples.tex", "|r|r|r|r|r|r|r|r|",
        ["$t$ (s)", "full diffusion", "guarded 0.02", "error (\\%)", "fixed", "error (\\%)",
         "dt 0.025 s", "error (\\%)"], rows, size="\\small")

tol = RS1["stall_tol"]
EVID = {"old": stall_evidence(REC["reference"], tol), "ref": stall_evidence(RREC["reference"], tol),
        "half": stall_evidence(RREC["reference-dt0.025"], tol)}
assert EVID["ref"]["flagged"] == sum(w["stalled"] for w in RS1["reference_stalls"])
assert EVID["half"]["flagged"] == sum(w["stalled"] for w in r1["reference-dt0.025"]["stalls"])
assert EVID["old"]["flagged"] == sum(w["stalled"] for w in STALLS)
rows = []
for key, name, wins in (("old", "2026-10-29, dt 0.05 s, \\code{tol\\_step} $10^{-6}$", STALLS),
                        ("ref", "2026-12-04, dt 0.05 s, \\code{tol\\_step} $10^{-8}$", RS1["reference_stalls"]),
                        ("half", "2026-12-04, dt 0.025 s (to 60 s)", r1["reference-dt0.025"]["stalls"])):
    ev = EVID[key]
    rows.append([name, merged(wins), str(ev["flagged"]), str(ev["zero"]), str(ev["tiny"]),
                 str(ev["longest"]), str(ev["at_exchange"]), vv.e(ev["smallest"], 1)])
R.table("rerun_stalls.tex", "|l|l|r|r|r|r|r|r|",
        ["full-diffusion history", "flagged 1 s windows", "flagged", "$=0$", "$<10^{-6}$",
         "longest run", "after exchange", "smallest $|\\Delta P/P|$"], rows)

# Size of the per-exchange prompt jump near the peak (first step after each feedback update).
cc = np.diff(rp) / rp[1:]
ph = (rt[1:] - RREC["reference"]["args"]["dt"]) / DT_THERMAL
jump = cc[(np.abs(ph - np.round(ph)) < 1e-6) & (rt[1:] > 40) & (rt[1:] <= 45)]

g1, fx1 = r1["guarded-0.02"], r1["fixed"]
R.number("rrGuardMax", f"{100 * WORST['guarded-0.02'][0]:.3f}")
R.number("rrGuardMaxT", f"{WORST['guarded-0.02'][1]:.2f}")
R.number("rrFixedMax", f"{100 * WORST['fixed'][0]:.2f}")
R.number("rrFixedMaxT", f"{WORST['fixed'][1]:.2f}")
R.number("rrGuardTen", f"{100 * r10['guarded-0.02']['max_abs_relative_error']:.3f}")
R.number("rrFixedTen", f"{100 * r10['fixed']['max_abs_relative_error']:.2f}")
R.number("rrRefWall", f"{r1['reference']['transient_seconds']:,.0f}".replace(",", "{,}"))
R.number("rrGuardWall", f"{g1['transient_seconds']:.0f}")
R.number("rrFixedWall", f"{fx1['transient_seconds']:.0f}")
R.number("rrCostRatio", f"{g1['transient_seconds'] / fx1['transient_seconds']:.2f}")
R.number("rrRefRatio", f"{r1['reference']['transient_seconds'] / g1['transient_seconds']:.1f}")
R.number("rrDtGrid", f"{100 * WORST['reference-dt0.025'][0]:.2f}")
R.number("rrDtGridT", f"{WORST['reference-dt0.025'][1]:.2f}")
R.number("rrDtTool", f"{100 * r1['reference-dt0.025']['max_abs_relative_error_unstalled']:.1f}")
R.number("rrDtToolT", f"{r1['reference-dt0.025']['max_error_time_unstalled']:.3f}")
R.number("rrDtLate", f"{100 * DT_LATE[0]:.2f}")
R.number("rrDtLateT", f"{DT_LATE[1]:.2f}")
R.number("rrDtTen", f"{100 * r10['reference-dt0.025']['max_abs_relative_error']:.2f}")
R.number("rrStallRef", EVID["ref"]["flagged"])
R.number("rrStallHalf", EVID["half"]["flagged"])
R.number("rrStallOld", EVID["old"]["flagged"])
R.number("rrJump", vv.e(abs(jump).mean(), 1))

# ============================================ 2026-12-31, published geometry (current record)
CR = R.root / "rerun-20261231"
CREC = {k: json.loads((CR / v / "record.json").read_text()) for k, v in {
    "reference": "1543306-reference", "guarded-0.02": "1552465-guarded-0.02", "fixed": "1552466-fixed",
    "reference-dt0.025": "1543309-reference-dt0.025"}.items()}
C1 = json.loads((CR / "summary-1s.json").read_text())["cases"]
ct, cp = history(CREC["reference"])


def current_error(k, base="reference"):
    """Error of case k against ``base`` at the step times both share."""
    t, p = history(CREC[k])
    t0, p0 = history(CREC[base])
    j = np.clip(np.searchsorted(t0, t - 1e-9), 0, len(t0) - 1)
    ok = (np.abs(t0[j] - t) < 1e-9) & (t > 0)
    return t[ok], p[ok] / p0[j[ok]] - 1.0


CERR = {k: current_error(k) for k in ("guarded-0.02", "fixed")}
CERR["reference-dt0.025"] = current_error("reference", "reference-dt0.025")     # of the 0.05 s reference
for k in ("guarded-0.02", "fixed"):
    assert abs(worst(*CERR[k])[0] - C1[k]["max_abs_relative_error_unstalled"]) < 1e-9, k
late = {k: worst(*CERR[k], lo=5.0) for k in CERR}
hot = {k: float(np.abs(np.array(CREC[k]["peak_temperature"]) - np.array(CREC["reference"]["peak_temperature"])).max())
       for k in ("guarded-0.02", "fixed")}


def comma(x):
    return f"{x:,.0f}".replace(",", "{,}")


order = ("reference", "guarded-0.02", "fixed", "reference-dt0.025")
work = lambda k, name: str(CREC[k]["counters"].get(name, 0)) if k in iqs else "--"    # noqa: E731
R.table("current.tex", "|l|r|r|r|r|",
        ["quantity", "full diffusion", "guarded", "fixed cadence", "full diffusion, half step"],
        [["time step, end time"] + [f"{CREC[k]['args']['dt']:g} s, {CREC[k]['args']['t_end']:g} s" for k in order],
         ["largest power error, every step (\\%)"] + ["reference"] + [f"{100 * worst(*CERR[k])[0]:.3f}" for k in iqs]
         + ["--"],
         ["same, after the ramp ($t > 5$ s) (\\%)"] + ["reference"] + [f"{100 * late[k][0]:.3f}" for k in iqs] + ["--"],
         ["largest error of the peak temperature (K)"] + ["reference"] + [f"{hot[k]:.3f}" for k in iqs] + ["--"],
         ["peak $P/P_0$"] + [f"{max(CREC[k]['power']):.4f}" for k in order],
         ["$P/P_0$ at the end"] + [f"{CREC[k]['power'][-1]:.4f}" for k in order],
         ["shape solves"] + [work(k, "iqs_shape_solves") for k in order],
         ["adjoint solves"] + [work(k, "adjoint_eigen_solves") for k in order],
         ["full-diffusion fallbacks"] + [work(k, "full_diffusion_fallbacks") for k in order],
         ["transient time (s)"] + [comma(CREC[k]["transient_seconds"]) for k in order]], size="\\small")
sec = {k: CREC[k]["transient_seconds"] for k in order}
inner = lambda rec: rec["counters"]["neutron_inner_iterations"]                      # noqa: E731
R.number("cuGuard", f"{100 * worst(*CERR['guarded-0.02'])[0]:.3f}")
R.number("cuGuardK", f"{hot['guarded-0.02']:.3f}")
R.number("cuFixed", f"{100 * worst(*CERR['fixed'])[0]:.1f}")
R.number("cuFixedT", f"{worst(*CERR['fixed'])[1]:.2f}")
R.number("cuDt", f"{100 * worst(*CERR['reference-dt0.025'])[0]:.1f}")
R.number("cuDtLate", f"{100 * late['reference-dt0.025'][0]:.2f}")
R.number("cuRefWall", comma(sec["reference"]))
R.number("cuGuardWall", comma(sec["guarded-0.02"]))
R.number("cuFixedWall", comma(sec["fixed"]))
R.number("cuSpeed", f"{sec['reference'] / sec['guarded-0.02']:.0f}")
R.number("cuPeak", f"{cp.max():.2f}")
R.number("cuPeakT", f"{ct[cp.argmax()]:.1f}")
R.number("cuInner", f"{inner(CREC['reference']) / inner(RREC['reference']):.1f}")
R.write_numbers()

fig, axs = plt.subplots(3, 1, figsize=(8.6, 7.0), sharex=True)
for k in ("reference", "fixed", "guarded-0.02"):
    axs[0].plot(*history(CREC[k]), color=COL[k], lw=1.6 if k == "reference" else 1.0,
                ls="--" if k == "reference" else "-", label=LAB[k].replace(" 0.02", ""))
for ax in axs[1:]:
    for k, name in (("reference-dt0.025", "time-step error of full diffusion"), ("fixed", "fixed cadence"),
                    ("guarded-0.02", "guarded")):
        ax.plot(CERR[k][0], 100 * CERR[k][1], color=COL[k], lw=1.0, label=name)
    ax.axhline(0, color="k", lw=0.5)
axs[1].set(ylim=(-9, 2), ylabel="power error (%)")
axs[2].set(ylim=(-0.25, 0.25), ylabel="same, zoom (%)", xlabel="time (s), linear to 10 s, then logarithmic")
for ax in axs:
    ax.axvspan(1, 5, color="0.9", zorder=0, label="drums turn" if ax is axs[0] else None)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, 200)
axs[0].set(ylabel="$P/P_0$")
axs[0].legend(fontsize=8)
axs[1].legend(fontsize=8, loc="lower right")
R.save_fig(fig, "current_history")

# ------------------------------------------------------------- rerun figures
fig, axs = plt.subplots(3, 1, figsize=(8.6, 7.4), sharex=True,
                        gridspec_kw=dict(height_ratios=[1.1, 1, 1]))
for k in ("reference", "reference-dt0.025", "fixed", "guarded-0.02"):
    t, p = history(RREC[k])
    axs[0].plot(t, p, color=COL[k], lw=1.6 if k == "reference" else 1.0,
                ls="--" if k == "reference" else "-", label=LAB[k] + (" (to 60 s)" if k.endswith("025") else ""))
for ax, ylim in ((axs[1], (-9, 2)), (axs[2], (-0.35, 0.15))):
    for k in ("reference-dt0.025", "fixed", "guarded-0.02"):
        t, e = ERR[k]
        ax.plot(t, 100 * e, color=COL[k], lw=0.9, label=LAB[k])
    ax.set_ylim(*ylim)
    ax.axhline(0, color="k", lw=0.5)
fb = RREC["guarded-0.02"]["fallback_times"]
axs[1].plot(fb, np.zeros(len(fb)), "kx", ms=5, label="guarded fallbacks")
for ax in axs:
    ax.axvspan(1, 5, color="0.9", zorder=0, label="drum ramp" if ax is axs[0] else None)
    ax.set_xscale("symlog", linthresh=10)
axs[0].set(ylabel="$P/P_0$")
axs[0].set_title("2026-12-04 rerun: 3D HP-MR r4/nz20, 11 groups, +0.309 dollar ramp (1-5 s), GH200")
axs[1].set(ylabel="error vs full diffusion\ndt 0.05 s (%)")
axs[2].set(ylabel="same, zoom (%)", xlabel="time (s), linear to 10 s then log")
axs[0].legend(fontsize=7)
axs[1].legend(fontsize=7, loc="lower right")
R.save_fig(fig, "rerun_history")

old_t, old_p = history(REC["reference"])
fig, axs = plt.subplots(2, 2, figsize=(9.2, 5.4), sharex="col")
for col, (lo, hi) in enumerate(((41.9, 43.6), (164.9, 166.6))):
    for name, (t, p), c, mk in (("2026-10-29 reference (dt 0.05 s)", (old_t, old_p), vv.C["grey"], "s"),
                                ("2026-12-04 reference (dt 0.05 s)", (rt, rp), "k", "o"),
                                ("2026-12-04 reference (dt 0.025 s)", history(RREC["reference-dt0.025"]),
                                 COL["reference-dt0.025"], ".")):
        m = (t >= lo) & (t <= hi)
        if not m.any():
            continue
        axs[0, col].plot(t[m], p[m], marker=mk, ms=3, lw=0.8, color=c, label=name, mfc="none")
        c_ = np.diff(p) / p[1:]
        tt = t[1:]
        mm = (tt >= lo) & (tt <= hi)
        a = np.abs(c_[mm])
        axs[1, col].semilogy(tt[mm], np.maximum(a, 1e-9), marker=mk, ms=3, lw=0.6, color=c, mfc="none")
        z = a == 0
        if z.any():
            axs[1, col].plot(tt[mm][z], np.full(z.sum(), 1e-9), "v", ms=4, color=vv.C["red"],
                             label="exactly 0 (accepted unchanged)")
    for ax in axs[:, col]:
        for x in np.arange(np.ceil(lo / DT_THERMAL) * DT_THERMAL, hi, DT_THERMAL):
            ax.axvline(x, color=vv.C["blue"], lw=0.6, ls=":")
    axs[1, col].axhline(tol, color=vv.C["red"], lw=0.8, ls="--", label=f"stall test {tol:g}")
    axs[1, col].set(ylim=(5e-10, 2e-2), xlabel="time (s); dotted: feedback exchanges every 0.5 s")
    axs[1, col].set_xticks(np.arange(np.ceil(lo / DT_THERMAL) * DT_THERMAL, hi, DT_THERMAL))
axs[0, 0].set(ylabel="$P/P_0$", title="Near the peak (flagged 42-44 s)")
axs[0, 1].set(title="Tail (flagged 165-171 s)")
axs[1, 0].set(ylabel="$|\\Delta P/P|$ per accepted step")
axs[0, 0].legend(fontsize=6.5)
axs[1, 1].legend(*axs[1, 0].get_legend_handles_labels(), fontsize=6.5, loc="lower right")
R.save_fig(fig, "rerun_staircase")
print("figures and tables written")
