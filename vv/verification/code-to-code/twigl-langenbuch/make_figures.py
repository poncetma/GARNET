"""Figures, tables and number macros of the TWIGL / Langenbuch report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from garnet.benchmarks.langenbuch import (POWER_REFERENCE_QUANDRY_CUSP,  # noqa: E402
                                          POWER_REFERENCE_SMITH)

R = vv.Report(__file__)
TW = R.load_json("twigl.json")
LM = R.load_json("langenbuch.json")
FINE = "fine-mesh-20261204"   # GH200 runs of run_fine_mesh.py (refine 2, 4, 8)
FM = {(r, dt): R.load_json(f"{FINE}/lmw-r{r}-dt{dt:g}.json") for r in (2, 4, 8) for dt in (0.25, 0.1)}
PIN = R.load_json("test-pin-20261204.json")
SM = R.load_json("smith1979-composition-20261207.json")   # top-reflector composition study
PREF = {k: {float(t): v for t, v in d.items()} for k, d in TW["p_ref"].items()}
KREF = TW["k_ref"]

# --------------------------------------------------------------- TWIGL tables
st = TW["static"]
rows = []
for i, r in enumerate(st):
    ratio = vv.f(st[i - 1]["err_pcm"] / r["err_pcm"], 2) if i else ""
    rows.append([f"{r['c']}", f"{r['h']:g}", f"{r['k']:.6f}", vv.f(r["err_pcm"], 2), ratio,
                 f"{r['seconds']:.2f}"])
R.table("twigl_static.tex", "|r|r|r|r|r|r|",
        ["cells / 8 cm", "$h$ (cm)", "$k_0$", "$k_0-0.91321$ (pcm)", "error ratio (4 = 2nd order)", "CPU (s)"],
        rows)

rows = []
for pert in ("step", "ramp"):
    for r in [m for m in TW["mesh"] if m["perturbation"] == pert]:
        rows.append([pert if r["c"] == 1 else "", f"{r['c']}", f"{r['k0']:.5f}",
                     f"{r['P01']:.4f}", vv.sf(r["P01"] - PREF[pert][0.1], 4),
                     f"{r['P05']:.4f}", vv.sf(r["P05"] - PREF[pert][0.5], 4),
                     f"{r['inners']}", f"{r['seconds']:.1f}"])
    rows.append(["", "ref.", f"{KREF}", f"{PREF[pert][0.1]:.2f}", "", f"{PREF[pert][0.5]:.2f}", "", "", ""])
R.table("twigl_mesh.tex", "|l|r|r|r|r|r|r|r|r|",
        ["case", "cells / 8 cm", "$k_0$", "$P(0.1)$", "$-P_{\\rm ref}$", "$P(0.5)$", "$-P_{\\rm ref}$",
         "inners", "CPU (s)"], rows, size="\\small")

rows = []
for a in TW["model_api"]:
    rows.append([a["perturbation"], f"{a['P01']:.4f}", vv.sf(a["P01"] - PREF[a["perturbation"]][0.1], 4),
                 f"{a['P05']:.4f}", vv.sf(a["P05"] - PREF[a["perturbation"]][0.5], 4),
                 vv.pf(abs(a["P01"] - PREF[a["perturbation"]][0.1]) <= 0.005
                       and abs(a["P05"] - PREF[a["perturbation"]][0.5]) <= 0.005), f"{a['seconds']:.1f}"])
R.table("twigl_api.tex", "|l|r|r|r|r|c|r|",
        ["case", "$P(0.1)$", "$-P_{\\rm ref}$", "$P(0.5)$", "$-P_{\\rm ref}$", "$\\pm0.005$", "CPU (s)"],
        rows)

rows = []
dl = TW["dt_ladder"]
for pert in ("step", "ramp"):
    for scheme, lab in (("backward-euler", "BE"), ("bdf2", "BDF2")):
        rs = [d for d in dl if d["perturbation"] == pert and d["scheme"] == scheme]
        od = [""] + [vv.f(p, 2) for p in vv.observed_order([d["dt"] for d in rs],
                                                           [d["max_rel_err"] for d in rs])]
        for d, o in zip(rs, od):
            rows.append([f"{pert}, {lab}" if d is rs[0] else "", f"{d['dt'] * 1e3:g}",
                         vv.e(d["max_rel_err"], 2), o, f"{d['P05']:.4f}", f"{d['seconds']:.1f}"])
R.table("twigl_dt.tex", "|l|r|r|r|r|r|",
        ["case", "$\\Delta t$ (ms)", "max $|P/P_{\\rm fine}-1|$", "order", "$P(0.5)$", "CPU (s)"], rows,
        size="\\small")

# ---------------------------------------------------------- Langenbuch tables
fem = LM["femffusion"]
rows = []
for r in LM["static"]:
    rows.append([f"{r['refine']}", f"{r['h']:g}", f"{r['k']:.6f}", vv.f(r["err_pcm"], 1),
                 f"{r['seconds']:.1f}"])
rows.append(["FEMFFUSION FE3", "limit", f"{fem['k']:.6f}", f"$\\pm${fem['uncertainty_pcm']:.1f}", ""])
R.table("lmw_static.tex", "|l|r|r|r|r|", ["refine", "$h$ (cm)", "$k_0$", "$k_0-k_{\\rm FE3}$ (pcm)",
                                         "CPU (s)"], rows)
pk = LM["peak_reference"]
rows = []
for r in LM["transient"]:
    rows.append([f"{r['refine']}", f"{20 / r['refine']:g}", f"{r['dt']:g}", "CPU",
                 f"{r['k0']:.5f}", f"{r['p_peak']:.4f}", f"{r['t_peak']:.2f}", f"{r['p_end']:.4f}",
                 f"{r['steps']}", f"{r['seconds']:.0f}"])
for (rf, dt), r in sorted(FM.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
    rows.append([f"{rf}", f"{r['h_cm']:g}", f"{dt:g}", "GH200", f"{r['k0']:.5f}", f"{r['p_peak']:.4f}",
                 f"{r['t_peak']:.2f}", f"{r['p_end']:.4f}", f"{r['steps']}", f"{r['seconds']:.0f}"])
rows.append(["literature", "", "", "", "", f"$\\approx${pk['p']}", f"$\\approx${pk['t']:g}", "", "", ""])
R.table("lmw_transient.tex", "|r|r|r|l|r|r|r|r|r|r|",
        ["refine", "$h$ (cm)", "$\\Delta t$ (s)", "device", "$k_0$", "$P_{\\max}$", "$t_{\\max}$ (s)",
         "$P(60)$", "steps", "wall (s)"], rows, size="\\small")

# ------------------------------------------- Langenbuch mesh ladder, Richardson
QT = [float(t) for t in FM[(2, 0.1)]["quandry"]]          # 0, 5, ..., 60 s
QP = {float(t): v[1] for t, v in FM[(2, 0.1)]["quandry"].items()}
LADDER_DT = 0.1                                           # finest step on every mesh
r1 = {r["dt"]: r for r in LM["transient"] if r["refine"] == 1}
HS = [20.0, 10.0, 5.0, 2.5]
TR = [r1[LADDER_DT]] + [FM[(rf, LADDER_DT)] for rf in (2, 4, 8)]


def p_at(rec, tq):
    t = np.asarray(rec["times"])
    return float(np.asarray(rec["power"])[np.argmin(np.abs(t - tq))])


def richardson(v):
    """Observed order and limit from the 10/5/2.5 cm values v[1:], ratio 2.

    Extrapolated only where the increments are monotone with an observed order
    in [1, 3] (asymptotic range); otherwise the finest value is kept. The
    uncertainty is |P(2.5) - P(5)|, raised to |P(5) - P(10)|/4 (the next
    increment at second order) where the observed order is not asymptotic.
    """
    d1, d2 = v[2] - v[1], v[3] - v[2]
    order = float(np.log2(d1 / d2)) if d1 * d2 > 0 else float("nan")
    ok = 1.0 <= order <= 3.0
    lim = v[3] + d2 / (2.0 ** order - 1.0) if ok else v[3]
    u = abs(d2) if ok else max(abs(d2), abs(d1) / 4.0)
    return dict(values=v, order=order, asymptotic=ok, limit=lim, u=u)


RICH = {"peak": richardson([r["p_peak"] for r in TR])}
for tq in QT[1:]:
    RICH[f"{tq:g}"] = richardson([p_at(r, tq) for r in TR])
for k, v in RICH.items():
    if k != "peak":
        tk = float(k)
        v.update(quandry=QP[tk], gap=v["limit"] / QP[tk] - 1.0,
                 smith=POWER_REFERENCE_SMITH[tk], gap_smith=v["limit"] / POWER_REFERENCE_SMITH[tk] - 1.0,
                 quandry_cusp=POWER_REFERENCE_QUANDRY_CUSP[tk],
                 gap_cusp=v["limit"] / POWER_REFERENCE_QUANDRY_CUSP[tk] - 1.0)
dt_effect = max(abs(p_at(FM[(rf, 0.1)], tq) - p_at(FM[(rf, 0.25)], tq))
                for rf in (2, 4, 8) for tq in QT)
R.save_json(f"{FINE}/richardson.json", dict(
    note="Richardson extrapolation (refinement ratio 2) of the LMW peak and of P(t) at the reference "
         "times from the 10/5/2.5 cm BDF2 dt=0.1 s traces, against Smith 1979 Table 6-13 (smith: "
         "Richardson CUBBOX; quandry_cusp: QUANDRY with cusping adjustment) and Table 6-10 (quandry: "
         "QUANDRY without it); written by make_figures.py",
    h_cm=HS, dt=LADDER_DT, max_dt_effect_0p25_vs_0p1=dt_effect, results=RICH))

rows = []
for k, v in RICH.items():
    lab = "$P_{\\max}$" if k == "peak" else f"$P({k}\\,{{\\rm s}})$"
    vals = [f"{x:.4f}" for x in v["values"]]
    order = vv.f(v["order"], 2) if np.isfinite(v["order"]) else "--"
    lim = f"{v['limit']:.4f}" + ("" if v["asymptotic"] else "$^*$")
    q = "" if k == "peak" else f"{v['smith']:.4f}"
    gaps_ = ["", "", ""] if k == "peak" else [vv.sf(100 * v[g], 1) for g in ("gap_smith", "gap_cusp", "gap")]
    rows.append([lab, *vals, order, f"{lim} $\\pm$ {v['u']:.4f}", q, *gaps_])
R.table("lmw_fine.tex", "|l|r|r|r|r|r|r|r|r|r|r|",
        ["", "20 cm", "10 cm", "5 cm", "2.5 cm", "order", "limit", "Smith ref.", "vs ref. (\\%)",
         "vs Q, cusp (\\%)", "vs Q, 6-10 (\\%)"], rows, size="\\footnotesize")

tol = PIN["tolerance"]["P_rel"]
pin = PIN["pinned"]


def pin_row(name, d):
    devs = [abs(d["p_peak"] / pin["p_peak"] - 1)] + [abs(d["P"][k] / pin["P"][k] - 1) for k in pin["P"]]
    ok = (abs(d["t_peak"] - pin["t_peak"]) <= 1e-6 and max(devs) <= tol)
    return [name, f"{d['p_peak']:.6f}", f"{d['t_peak']:.2f}", *[f"{d['P'][k]:.6f}" for k in pin["P"]],
            f"{max(devs) / tol:.0f}" if not ok else f"{max(devs) / tol:.2f}", vv.pf(ok)]


rows = [["pinned", f"{pin['p_peak']:.6f}", f"{pin['t_peak']:.2f}", *[f"{pin['P'][k]:.6f}" for k in pin["P"]],
         "", ""]]
rp = PIN["reproducibility"]
rows.append(pin_row("this test (2026-12-04)", rp["model_path"]))
for b in PIN["breaks"]:
    rows.append(pin_row(b["break"].split(" (")[0].replace(" x ", " $\\times$ ").replace("beta", "$\\beta$"), b))
R.table("lmw_pin.tex", "|l|r|r|r|r|r|r|r|c|",
        ["run", "$P_{\\max}$", "$t_{\\max}$", "$P(10)$", "$P(20)$", "$P(30)$", "$P(60)$",
         "max dev./tol.", ""], rows, size="\\small")

# ------------------------------------------------------------------- numbers
fine = {m["perturbation"]: m for m in TW["mesh"] if m["c"] == 8}
R.number("twRatios", ", ".join(f"{st[i - 1]['err_pcm'] / st[i]['err_pcm']:.1f}" for i in range(2, len(st))))
R.number("twStaticFine", vv.f(st[-1]["err_pcm"], 1))
R.number("twMaxDev", f"{max(abs(fine[p]['P' + s] - PREF[p][t]) for p in fine for s, t in (('01', .1), ('05', .5))):.4f}")
R.number("lmwFine", vv.f(LM["static"][-1]["err_pcm"], 1))
c1 = {m["perturbation"]: m for m in TW["mesh"] if m["c"] == 1}
R.number("twCoarseDev", f"{max(abs(c1[p]['P' + s] - PREF[p][t]) for p in c1 for s, t in (('01', .1), ('05', .5))):.3f}")
pkR = RICH["peak"]
R.number("lmwPeakOne", f"{pkR['values'][0]:.4f}")
R.number("lmwPeakTwo", f"{pkR['values'][1]:.4f}")
R.number("lmwPeakEight", f"{pkR['values'][3]:.4f}")
R.number("lmwPeakFour", f"{pkR['values'][2]:.4f}")
R.number("lmwPeakExt", f"{pkR['limit']:.4f}")
R.number("lmwPeakU", f"{pkR['u']:.4f}")
R.number("lmwPeakOrder", f"{pkR['order']:.1f}")
R.number("lmwTwentyBelow", f"{100 * (1 - pkR['values'][0] / pkR['limit']):.0f}")
R.number("lmwDtEffect", vv.e(dt_effect, 0))
gaps = {k: 100 * v["gap"] for k, v in RICH.items() if k != "peak"}
R.number("lmwGapTwenty", vv.sf(gaps["20"], 1))
R.number("lmwGapThirty", vv.sf(gaps["30"], 1))
R.number("lmwGapLateMin", f"{min(gaps[k] for k in ('40', '50', '60')):.1f}")
R.number("lmwGapLateMax", f"{max(gaps[k] for k in ('40', '50', '60')):.1f}")
R.number("lmwGapEarly", f"{gaps['5']:.1f}")
R.number("lmwTwentyLimit", f"{RICH['20']['limit']:.4f}")
gs = {k: 100 * v["gap_smith"] for k, v in RICH.items() if k != "peak"}
gc = {k: 100 * v["gap_cusp"] for k, v in RICH.items() if k != "peak"}
R.number("lmwRefGapMin", vv.sf(min(gs.values()), 1))
R.number("lmwRefGapMax", vv.sf(max(gs.values()), 1))
R.number("lmwRefGapTwenty", vv.sf(gs["20"], 1))
R.number("lmwRefGapThirty", vv.sf(gs["30"], 1))
R.number("lmwCuspGapMin", vv.sf(min(gc.values()), 1))
R.number("lmwCuspGapMax", vv.sf(max(gc.values()), 1))
R.number("lmwSmithTwenty", f"{POWER_REFERENCE_SMITH[20.0]:.4f}")
smst = SM["static"]
R.number("lmwStaticRepoEight", f"{smst['repo-r8']:.6f}")
R.number("lmwStaticFuelEight", f"{smst['smith-r8']:.6f}")
R.number("lmwStaticCompDiff", vv.sf(1e5 * (smst['smith-r8'] - smst['repo-r8']), 1))
R.number("lmwStaticCorner", f"{1e5 * abs(smst['repo-excised-r8'] - smst['repo-r8']):.1f}")
smtr = SM["transient"]
R.number("lmwCompTransTwenty", vv.sf(100 * (smtr['smith-r2']['power']['20'] / smtr['repo-r2']['power']['20'] - 1), 2))
R.number("lmwCompTransThirty", vv.sf(100 * (smtr['smith-r2']['power']['30'] / smtr['repo-r2']['power']['30'] - 1), 2))
R.number("lmwTwentyU", f"{RICH['20']['u']:.4f}")
r2c = next(r for r in LM["transient"] if r["refine"] == 2)
R.number("lmwGpuCpu", vv.e(abs(FM[(2, 0.25)]["p_peak"] / r2c["p_peak"] - 1), 0))
R.number("lmwPathRepro", vv.e(abs(rp["model_path_p_peak"] / rp["stored_cpu_p_peak"] - 1), 0))
R.number("lmwFineCommit", FM[(8, 0.1)]["provenance"]["staging"].split("HEAD: ")[1][:7])
R.number("lmwFineGpu", FM[(8, 0.1)]["provenance"]["gpu"].replace("NVIDIA ", ""))
R.number("lmwFineSeconds", f"{FM[(8, 0.1)]['seconds']:.0f}")
R.number("runDate", TW["provenance"]["date"][:10])
R.number("runCommit", TW["provenance"]["commit"])
R.write_numbers()

# ------------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
for ax, pert in zip(axs, ("step", "ramp")):
    for m in [m for m in TW["mesh"] if m["perturbation"] == pert]:
        ax.plot(m["times"], m["power"], lw=1.1, label=f"{m['c']} cells / 8 cm")
    ax.plot(list(PREF[pert]), list(PREF[pert].values()), "ks", ms=6, mfc="none",
            label="Hageman \\& Yasinsky".replace("\\&", "&"))
    ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title=f"TWIGL {pert} (BDF2, $\\Delta t$ = 2 ms)")
    ax.legend(fontsize=7, loc="lower right")
R.save_fig(fig, "twigl_history")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
ax = axs[0]
ax.semilogy([r["h"] for r in st], [abs(r["err_pcm"]) for r in st], "o-", color=vv.C["blue"],
            label="$|k_0 - 0.91321|$")
ax.semilogy([r["h"] for r in st[:-1]], [abs(r["k"] - st[-1]["k"]) * 1e5 for r in st[:-1]], "s--",
            color=vv.C["red"], mfc="white", label="$|k_0 - k_0(h=0.5)|$")
ax.set(xscale="log", xlabel="$h$ (cm)", ylabel="pcm", title="TWIGL static eigenvalue")
ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
ax.minorticks_off()
ax.legend(fontsize=7)
ax = axs[1]
for pert, mk in (("step", "o"), ("ramp", "s")):
    for scheme, c, lab in (("backward-euler", vv.C["orange"], "BE"), ("bdf2", vv.C["purple"], "BDF2")):
        rs = [d for d in dl if d["perturbation"] == pert and d["scheme"] == scheme]
        ax.loglog([d["dt"] * 1e3 for d in rs], [d["max_rel_err"] for d in rs], mk + "-", color=c,
                  mfc="white" if pert == "ramp" else c, label=f"{pert}, {lab}")
hh = np.array([1.25, 20])
ax.loglog(hh, 2e-3 * hh / 20, "k:", lw=0.8, label="slopes 1, 2")
ax.loglog(hh, 2e-4 * (hh / 20) ** 2, "k:", lw=0.8)
ax.set(xlabel="$\\Delta t$ (ms)", ylabel="max $|P/P_{\\rm fine} - 1|$", title="TWIGL time-step convergence")
ax.set_xticks([1.25, 2.5, 5, 10, 20], ["1.25", "2.5", "5", "10", "20"])
ax.minorticks_off()
ax.legend(fontsize=6.5)
R.save_fig(fig, "twigl_convergence")

MESH_C = [vv.C["grey"], vv.C["blue"], vv.C["green"], vv.C["red"]]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]
for h, r, c in zip(HS, TR, MESH_C):
    ax.plot(r["times"], r["power"], lw=1.2, color=c, label=f"$h$ = {h:g} cm")
ax.plot(QT, [POWER_REFERENCE_SMITH[t] for t in QT], "ko", ms=4.5, label="Smith ref. (Richardson CUBBOX)")
ax.plot(QT, [QP[t] for t in QT], "ks", ms=5, mfc="none", label="QUANDRY, no cusping adj. (Tab. 6-10)")
for t0, lab in ((7.5, "bank 2 starts"), (26.7, "bank 1 out"), (47.5, "bank 2 in")):
    ax.axvline(t0, color="0.6", lw=0.6, ls="--")
    ax.text(t0 + 0.5, 0.03, lab, fontsize=6.5, rotation=90, color="0.4", va="bottom",
            transform=ax.get_xaxis_transform())
ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title=f"Langenbuch / LMW 3D (BDF2, $\\Delta t$ = {LADDER_DT:g} s)")
ax.legend(fontsize=7, loc="upper right")
ax = axs[1]
tq = np.array(QT[1:])
SR = {t: POWER_REFERENCE_SMITH[t] for t in tq}
for j, (h, r, c) in enumerate(zip(HS, TR, MESH_C)):
    ax.plot(tq, [100 * (p_at(r, t) / SR[t] - 1) for t in tq], "o-", ms=4, lw=1.0, color=c,
            label=f"$h$ = {h:g} cm")
lim = np.array([RICH[f"{t:g}"]["limit"] for t in tq])
u = np.array([RICH[f"{t:g}"]["u"] for t in tq])
sv = np.array([SR[t] for t in tq])
ax.axhspan(-1, 1, color="0.85", lw=0, label="$\\pm$1 % (Smith's accuracy estimate)")
ax.errorbar(tq, 100 * (lim / sv - 1), yerr=100 * u / sv, fmt="D", ms=4, color="k", mfc="white",
            capsize=2.5, lw=0.9, label="mesh limit (Richardson)")
ax.plot(tq, [100 * (POWER_REFERENCE_QUANDRY_CUSP[t] / SR[t] - 1) for t in tq], "^", ms=5, color=vv.C["purple"],
        mfc="none", label="QUANDRY, cusping adj.")
ax.plot(tq, [100 * (QP[t] / SR[t] - 1) for t in tq], "ks", ms=4.5, mfc="none", label="QUANDRY, Tab. 6-10")
ax.axhline(0, color="0.3", lw=0.7)
ax.set(xlabel="$t$ (s)", ylabel="$P / P_{\\rm ref} - 1$ (%)", title="Deviation from Smith's reference")
ax.legend(fontsize=6.5, loc="upper left")
R.save_fig(fig, "lmw_history")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
ax = axs[0]
hh = np.array(HS)
ax.plot(hh, pkR["values"], "o-", color=vv.C["blue"], label="$P_{\\max}$")
ax.plot(hh, RICH["20"]["values"], "s--", color=vv.C["orange"], mfc="white", label="$P(20\\,$s$)$")
ax.axhspan(pkR["limit"] - pkR["u"], pkR["limit"] + pkR["u"], color=vv.C["blue"], alpha=0.12, lw=0)
ax.axhline(pkR["limit"], color=vv.C["blue"], lw=0.8, ls=":",
           label=f"$P_{{\\max}}$ limit {pkR['limit']:.4f} $\\pm$ {pkR['u']:.4f}")
ax.errorbar([0.6], [pkR["limit"]], yerr=[pkR["u"]], fmt="D", ms=5, color=vv.C["blue"], mfc="white",
            capsize=2.5, lw=0.9, clip_on=False)
ax.plot([0.6], [POWER_REFERENCE_SMITH[20.0]], "ko", ms=5, clip_on=False, label="Smith ref. $P(20\\,$s$)$")
ax.plot([0.6], [QP[20.0]], "ks", ms=6, mfc="none", clip_on=False, label="QUANDRY (Tab. 6-10) $P(20\\,$s$)$")
ax.set(xscale="log", xlabel="$h$ (cm)", ylabel="$P/P_0$", title="LMW peak power vs mesh")
ax.set_xticks([0.6, 2.5, 5, 10, 20], ["$h\\to0$", "2.5", "5", "10", "20"])
ax.minorticks_off()
ax.legend(fontsize=6.5, loc="lower left")
ax = axs[1]
inc_h = hh[:-1]  # increment between h and h/2, plotted at h
for key, lab, mk, c in (("peak", "$P_{\\max}$", "o", vv.C["blue"]), ("10", "$P(10\\,$s$)$", "^", vv.C["purple"]),
                        ("20", "$P(20\\,$s$)$", "s", vv.C["orange"]), ("30", "$P(30\\,$s$)$", "v", vv.C["brown"]),
                        ("60", "$P(60\\,$s$)$", "D", vv.C["cyan"])):
    v = RICH[key]["values"]
    ax.loglog(inc_h, [abs(v[i + 1] - v[i]) for i in range(3)], mk + "-", color=c, ms=4, lw=1.0, label=lab)
g = np.array([5.0, 20.0])
ax.loglog(g, 0.09 * (g / 20) ** 2, "k:", lw=0.8, label="slope 2")
ax.set(xlabel="coarser cell size $h$ (cm)", ylabel="$|P(h/2) - P(h)|$", title="Mesh increments")
ax.set_xticks([5, 10, 20], ["5", "10", "20"])
ax.minorticks_off()
ax.legend(fontsize=6.5, loc="lower right")
R.save_fig(fig, "lmw_convergence")
print("figures and tables written")

# flux and power distributions, from data/fields* (make_fields.py solves the case)
import make_fields  # noqa: E402

make_fields.draw()
