"""Figures, tables and number macros of the VVER-440 report, from data/vver440.json."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

from garnet.benchmarks.vver440 import K_FE3_R0, K_REFERENCE  # noqa: E402

R = vv.Report(__file__)
D = R.load_json("vver440.json")
FF = R.load_json("femffusion_ladder.json")
rows, PROV = D["rows"], D["provenance"]
# Errors against the current reference, whatever reference the run stored
# (data computed before 2026-12-04 stored the former 1.00349).
KREF, KOLD = K_REFERENCE, K_FE3_R0
for r in rows:
    r["err_pcm"] = (r["k"] - KREF) * 1e5
    r["err_old_pcm"] = (r["k"] - KOLD) * 1e5
SITES = [tuple(s) for s in D["sites"]]
MATS = D["materials"]
fine = np.array(rows[-1]["assembly_power"], float)
fuel = np.isfinite(fine)
for r in rows:
    a = np.array(r["assembly_power"], float)
    rel = np.abs(a[fuel] - fine[fuel]) / fine[fuel]
    r["_max"], r["_rms"] = float(rel.max()), float(np.sqrt(np.mean(rel ** 2)))

h = [14.7 / (math.sqrt(3) * r["refine"]) for r in rows]
R.table("ladder.tex", "|r|r|r|r|r|r|r|r|r|r|",
        ["refine", "triangle side (cm)", "cells", "$k$", "$k-k_{\\rm ref}$ (pcm)",
         "$k-k_{\\rm FE3,r0}$ (pcm)", "max $|\\Delta P|$",
         "RMS $\\Delta P$", "outers / inners", "CPU (s)"],
        [[r["refine"], f"{hh:.3f}", f"{r['cells']:,}".replace(",", "\\,"), f"{r['k']:.7f}",
          vv.f(r["err_pcm"], 2), vv.f(r["err_old_pcm"], 2),
          "--" if r is rows[-1] else f"{100 * r['_max']:.2f}\\%",
          "--" if r is rows[-1] else f"{100 * r['_rms']:.2f}\\%",
          f"{r['outers']} / {r['inners']}", f"{r['seconds']:.1f}"] for r, hh in zip(rows, h)])

ffr = FF["rows"]
R.table("femffusion.tex", "|l|r|r|r|r|r|r|r|",
        ["run", "FE degree", "refinements", "cells", "DoFs", "$k$", "$k-k_{\\rm ref}$ (pcm)", "wall (s)"],
        [["as shipped (EPS $5\\cdot10^{-4}$)" if f["tag"].endswith("asis") else f["tag"].replace("vver440-", ""),
          f["fe_degree"], f["refinements"], f"{f['cells']:,}".replace(",", "\\,"),
          f"{f['dofs']:,}".replace(",", "\\,"), f"{f['k']:.6f}", vv.f((f["k"] - KREF) * 1e5, 1),
          f"{f['wall_s']:.0f}"] for f in ffr])
conv = [f for f in ffr if abs(f["k"] - KREF) < 5e-8]
R.number("ffConverged", len(conv))
R.number("ffCommit", FF["femffusion_commit"][:7])
R.number("kRef", f"{KREF:.6f}")
R.number("kOld", f"{KOLD:.5f}")
R.number("kShift", vv.f((KOLD - KREF) * 1e5, 1))
R.number("kAsis", f"{ffr[0]['k']:.6f}")

tr = D["transient"]
G = D["gmsh"]
checks = [
    ["active triangles at refine 1 $= 421\\times6$", rows[0]["cells"], 421 * 6,
     vv.pf(rows[0]["cells"] == 2526)],
    ["assembly map invariant under 60$^\\circ$ rotation (8 $\\to$ 5)", "yes" if D["symmetry_60"] else "no",
     "yes", vv.pf(D["symmetry_60"])],
    ["refine 1 $|k - k_{\\rm ref}|$ (test: $<150$ pcm)", vv.f(abs(rows[0]["err_pcm"]), 1), "$<150$",
     vv.pf(abs(rows[0]["err_pcm"]) < 150)],
    ["refine 1$\\to$2$\\to$4 error monotone from below; refine 4 $|k-k_{\\rm ref}|$ (test: $<40$ pcm)",
     vv.f(abs(rows[2]["err_pcm"]), 1), "$<40$",
     vv.pf(rows[0]["err_pcm"] < rows[1]["err_pcm"] < rows[2]["err_pcm"] < 0 and abs(rows[2]["err_pcm"]) < 40)],
    ["bulk $+0.1\\$$ step: $P(1\\,{\\rm s})$ (test: 1.08--1.20, monotone)", f"{tr['P'][-1]:.4f}",
     "1.08--1.20", vv.pf(1.08 < tr["P"][-1] < 1.20 and abs(tr["P"][-1] - max(tr["P"])) < 1e-6 * max(tr["P"]))],
]
if G:
    checks.append([f"Gmsh mesh ({G['cells']} cells): $k-k_{{\\rm ref}}$ (pcm, test $<100$)",
                   vv.f(G["err_pcm"], 1), "$<100$", vv.pf(abs(G["err_pcm"]) < 100)])
# ------------------------------------------- original Chao & Shatilla data (Fayez)
CS = R.load_json("chao_shatilla.json") if (R.data / "chao_shatilla.json").exists() else None
if CS:
    CR = {r["refine"]: r for r in CS["rows"]}
    rows_cs = [[f"{r['refine']}", f"{r['cells']}", f"{r['k']:.6f}", vv.sf(r["dk_ref_pcm"], 1),
                f"{100 * r['vs_ref']['max']:.3f}", f"{100 * r['vs_ref']['rms']:.3f}",
                f"{100 * r['vs_fayez']['max']:.3f}", f"{100 * r['vs_fayez']['rms']:.3f}",
                f"{r['seconds']:.1f}"] for r in CS["rows"]]
    R.table("chao_shatilla.tex", "|r|r|r|r|r|r|r|r|r|",
            ["refine", "cells", "$k$", "$k - 1.00970$ (pcm)", "max, ref.", "RMS, ref.",
             "max, Fayez", "RMS, Fayez", "CPU (s)"], rows_cs, size="\\small")
    lab = {"nu_weighting": "power weighted by $\\nu\\Sigma_f$ instead of $\\Sigma_f$",
           "control_in_mean": "control positions counted in the normalization",
           "read_one_site_outward": "figure read one site outward"}
    brk = [[lab[k]] + [f"{100 * CR[rf]['broken'][k]['max']:.3f} / {100 * CR[rf]['broken'][k]['rms']:.3f}"
                       for rf in (8, 16) if rf in CR] for k in lab]
    brk.insert(0, ["correct (Sigma_f, fissile mean)".replace("Sigma_f", "$\\Sigma_f$")] +
               [f"{100 * CR[rf]['vs_ref']['max']:.3f} / {100 * CR[rf]['vs_ref']['rms']:.3f}"
                for rf in (8, 16) if rf in CR])
    R.table("chao_shatilla_broken.tex", "|l|" + "r|" * (len(brk[0]) - 1),
            ["assembly powers vs reference, max / RMS (\\%)"] + [f"refine {rf}" for rf in (8, 16) if rf in CR],
            brk, size="\\small")
    r8 = CR.get(8)
    if r8:
        checks.append(["Chao \\& Shatilla data, refine 8: $|k-1.00970|$ (pcm, test $<9$)",
                       vv.f(abs(r8["dk_ref_pcm"]), 1), "$<9$", vv.pf(abs(r8["dk_ref_pcm"]) < 9)])
        checks.append(["Chao \\& Shatilla, refine 8: assembly power max / RMS (\\%, test 0.50 / 0.25)",
                       f"{100 * r8['vs_ref']['max']:.3f} / {100 * r8['vs_ref']['rms']:.3f}", "0.50 / 0.25",
                       vv.pf(r8["vs_ref"]["max"] < 0.005 and r8["vs_ref"]["rms"] < 0.0025)])
    r16 = CR.get(16)
    if r16:
        checks.append(["Chao \\& Shatilla, refine 16 (slow): max / RMS (\\%, test 0.08 / 0.045)",
                       f"{100 * r16['vs_ref']['max']:.3f} / {100 * r16['vs_ref']['rms']:.3f}", "0.08 / 0.045",
                       vv.pf(r16["vs_ref"]["max"] < 0.0008 and r16["vs_ref"]["rms"] < 0.00045)])
    last = CS["rows"][-1]
    R.number("csRefLast", last["refine"])
    R.number("csDkLast", vv.sf(last["dk_ref_pcm"], 1))
    R.number("csMaxLast", f"{100 * last['vs_ref']['max']:.3f}")
    R.number("csRmsLast", f"{100 * last['vs_ref']['rms']:.3f}")
    R.number("csFayezMaxLast", f"{100 * last['vs_fayez']['max']:.2f}")
    R.number("csNuFayezMaxLast", f"{100 * last['broken']['nu_weighting_vs_fayez']['max']:.3f}")
else:
    for key in ("csRefLast", "csDkLast", "csMaxLast", "csRmsLast", "csFayezMaxLast", "csNuFayezMaxLast"):
        R.number(key, "--")
R.table("checks.tex", "|l|r|r|c|", ["check", "value", "expected", ""], checks)

R.number("kFirst", vv.f(rows[0]["err_pcm"], 0))
R.number("kFour", vv.f(rows[2]["err_pcm"], 1))
R.number("kLastOld", vv.f(rows[-1]["err_old_pcm"], 1))
R.number("kLast", vv.f(rows[-1]["err_pcm"], 1))
R.number("refLast", rows[-1]["refine"])
R.number("powPrev", f"{100 * rows[-2]['_max']:.2f}")
R.number("refPrev", rows[-2]["refine"])
R.number("PEnd", f"{tr['P'][-1]:.4f}")
R.number("gmshNote", "the FEMFFUSION Gmsh mesh is solved in Table~\\ref{tab:checks}" if G else
         "the FEMFFUSION Gmsh-mesh tests were \\textbf{skipped}: no FEMFFUSION checkout was found "
         "(\\code{tests/\\_femffusion.py})")
e = [r["err_pcm"] for r in rows[-3:]]
ratio = (e[1] - e[0]) / (e[2] - e[1])
R.number("pObs", vv.f(math.log2(ratio), 2))
R.number("kLimit", vv.sf(e[2] + (e[2] - e[1]) / (ratio - 1.0), 1))
R.number("kLimitOld", vv.sf(e[2] + (e[2] - e[1]) / (ratio - 1.0) + (KREF - KOLD) * 1e5, 1))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.5))
ax = axs[0]
ax.plot([r["refine"] for r in rows], [r["err_pcm"] for r in rows], "o-", color=vv.C["blue"],
        label="GARNET triangles")
ax.axhline(0, color="k", lw=0.6)
ax.axhline((KOLD - KREF) * 1e5, color="0.45", lw=0.9, ls="--")
ax.text(1.05, (KOLD - KREF) * 1e5 + 2.0, f"former reference {KOLD:.5f} (FE3, no refinement)",
        fontsize=7.5, color="0.3", va="bottom")
ax.set_ylim(min(r["err_pcm"] for r in rows) - 10, 20)
ax.set(xscale="log", xlabel="refine (triangles per assembly $= 6r^2$)", ylabel="$k - k_{\\rm ref}$ (pcm)",
       title=f"GARNET vs converged FEMFFUSION ($k_{{\\rm ref}}={KREF:.6f}$)")
ax.set_xticks([r["refine"] for r in rows], [str(r["refine"]) for r in rows])
ax.minorticks_off()
ax = axs[1]
for deg, col in ((3, vv.C["blue"]), (4, vv.C["red"]), (5, vv.C["green"])):
    pts = [f for f in ffr if f["fe_degree"] == deg and not f["tag"].endswith("asis")]
    ax.plot([f["dofs"] for f in pts], [(f["k"] - KREF) * 1e5 for f in pts], "o-", color=col,
            label=f"FE degree {deg}")
    for f in pts:
        ax.annotate(f"r{f['refinements']}", (f["dofs"], (f["k"] - KREF) * 1e5), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, color="0.3")
ax.axhline(0, color="k", lw=0.6)
ax.set(xscale="log", xlabel="FEMFFUSION DoFs (2 groups)", ylabel="$k - k_{\\rm ref}$ (pcm)",
       title="FEMFFUSION ladder (VVER440.msh, EPS $10^{-8}$)")
ax.legend(fontsize=8)
ax = axs[2]
ax.plot(tr["t"], tr["P"], "-", color=vv.C["red"])
ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title="Bulk $+0.1\\$$ step (refine 1, $\\Delta t = 0.02$ s)")
R.save_fig(fig, "k_transient")


def hexmap(ax, val, title, cmap, vmin, vmax, fmt=None):
    pitch = 1.0
    xy = np.array([(pitch * (C + Rr / 2.0), pitch * math.sqrt(3) / 2 * Rr) for Rr, C in SITES])
    xy -= xy.mean(axis=0)
    patches, vals = [], []
    for (x, y), v, m in zip(xy, val, MATS):
        patches.append(RegularPolygon((x, y), 6, radius=pitch / math.sqrt(3), orientation=0))
        vals.append(v if np.isfinite(v) else np.nan)
    pc = PatchCollection(patches, cmap=cmap, edgecolor="0.6", linewidth=0.2)
    va = np.array(vals)
    pc.set_array(np.ma.masked_invalid(va))
    pc.set_clim(vmin, vmax)
    pc.cmap.set_bad("0.85")
    ax.add_collection(pc)
    ax.set(xlim=(xy[:, 0].min() - 1, xy[:, 0].max() + 1), ylim=(xy[:, 1].min() - 1, xy[:, 1].max() + 1),
           aspect="equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=8.5)
    plt.colorbar(pc, ax=ax, shrink=0.75)


fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.6))
hexmap(axs[0], fine, f"assembly power, refine {rows[-1]['refine']}", "YlOrRd", np.nanmin(fine), np.nanmax(fine))
for ax, r in ((axs[1], rows[0]), (axs[2], rows[-2])):
    err = 100 * (np.array(r["assembly_power"], float) - fine) / fine
    lim = np.nanmax(np.abs(err))
    hexmap(ax, err, f"error (%), refine {r['refine']} vs {rows[-1]['refine']}", "RdBu_r", -lim, lim)
R.save_fig(fig, "maps")
print("ok")

# flux and power distributions, from data/fields* (make_fields.py solves the case)
import make_fields  # noqa: E402

make_fields.draw()
