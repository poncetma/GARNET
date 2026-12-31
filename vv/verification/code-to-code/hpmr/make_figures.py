"""Figures, tables and number macros of the HP-MR report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
J = {n: R.load_json(f"{n}.json") for n in ("absorber", "ladder2d", "worth", "symmetry", "threed",
                                           "unstructured3d", "localrefine", "assembly", "powermap",
                                           "pinref", "orient", "kumar", "kumarasym")
     if (R.data / f"{n}.json").exists()}
COL = {"raster": vv.C["blue"], "polar": vv.C["red"], "smeared": vv.C["green"]}

# ---------------------------------------------------------------- absorber
A = J["absorber"]["rows"]
rows = []
for refine in sorted({r["refine"] for r in A}):
    rr = [r for r in A if r["refine"] == refine]
    rows.append([f"{refine}"] + [vv.sf(100 * (r["raster"] / r["exact"] - 1), 2) for r in rr]
                + [vv.e(max(abs(r["polar"] / r["exact"] - 1) for r in rr), 0)])
angles = [f"{r['angle']:g}$^\\circ$" for r in A if r["refine"] == A[0]["refine"]]
R.table("absorber.tex", "|r|r|r|r|r|", ["refine"] + [f"raster, {a} (\\%)" for a in angles]
        + ["polar, max $|$rel.$|$"], rows)
R.number("absExact", f"{A[0]['exact']:.2f}")
R.number("rasterAreaMax", vv.f(100 * max(abs(r["raster"] / r["exact"] - 1) for r in A), 0))

# ---------------------------------------------------------------- 2-D ladder
L = J["ladder2d"]["rows"]
rows = []
for r in L:
    rows.append([r["absorber"], f"{r['refine']}", f"{r['cells']}", f"{r['k_out']:.6f}", f"{r['k_in']:.6f}",
                 f"{r['worth_pcm']:.0f}", f"{r['seconds']:.1f}"])
R.table("ladder2d.tex", "|l|r|r|r|r|r|r|", ["absorber", "refine", "cells", "$k$ drums out", "$k$ drums in",
                                           "worth (pcm)", "CPU (s)"], rows, size="\\small")
pol = [r for r in L if r["absorber"] == "polar"]
fin = pol[-1]
R.number("polFinestRefine", fin["refine"])
R.number("polFinestWorth", f"{fin['worth_pcm']:.0f}")
R.number("polFinestKout", f"{fin['k_out']:.5f}")
R.number("polPrevRefine", pol[-2]["refine"])
R.number("polPrevWorth", f"{pol[-2]['worth_pcm']:.0f}")
top = max(pol, key=lambda r: r["worth_pcm"])
R.number("polTopRefine", top["refine"])
R.number("polTopWorth", f"{top['worth_pcm']:.0f}")
R.number("polMaxDev", f"{max(abs(r['worth_pcm'] - fin['worth_pcm']) for r in pol if r['refine'] >= 4):.0f}")
R.number("polKoutStep", f"{(pol[-2]['k_out'] - fin['k_out']) * 1e5:.0f}")
ras = [r for r in L if r["absorber"] == "raster"]
R.number("rasterDeficit", f"{fin['worth_pcm'] - ras[0]['worth_pcm']:.0f}")
R.number("rasterPolarDiff", f"{max(abs(r['worth_pcm'] - p['worth_pcm']) for r in ras for p in pol if r['refine'] == p['refine'] >= 6):.0f}")
R.number("rasterCoarseWorth", f"{ras[0]['worth_pcm']:.0f}")
R.number("polCoarseWorth", f"{[r for r in pol if r['refine'] == 4][0]['worth_pcm']:.0f}")
R.number("koutSpread", f"{(max(r['k_out'] for r in L if r['absorber'] != 'smeared' and r['refine'] >= 4) - min(r['k_out'] for r in L if r['absorber'] != 'smeared' and r['refine'] >= 4)) * 1e5:.0f}")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
for ab in ("raster", "polar", "smeared"):
    rr = [r for r in L if r["absorber"] == ab]
    side = [26.752 / (np.sqrt(3) * r["refine"]) for r in rr]
    axs[0].plot(side, [(r["k_out"] - rr[-1]["k_out"]) * 1e5 for r in rr], "o-", color=COL[ab],
                label=f"{ab} (vs its refine {rr[-1]['refine']})")
    if ab != "smeared":
        axs[1].plot(side, [r["worth_pcm"] for r in rr], "o-", color=COL[ab], label=ab)
axs[0].set(xlabel="triangle side (cm)", ylabel="$k_{out} - k_{out}$(finest) (pcm)",
           title="Drums-out eigenvalue, self-convergence", xscale="log")
axs[1].set(xlabel="triangle side (cm)", ylabel="all-drum worth (pcm)", title="Drum worth (0$^\\circ$ vs 180$^\\circ$)",
           xscale="log")
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
for ax in axs:
    ax.legend()
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.5, 1, 2, 4, 8])
R.save_fig(fig, "ladder2d")

# ---------------------------------------------------------------- worth curves
W = J["worth"]["curves"]
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
steps = []
for c, ls in zip(W, ("o-", "o-", "s--", "s--", "^:")):
    k = np.array(c["k"])
    rho = (1 / k[0] - 1 / k) * 1e5
    lab = f"{c['absorber']}, refine {c['refine']}"
    axs[0].plot(c["angles"], rho, ls, ms=3, color=COL[c["absorber"]], alpha=1 if c["refine"] != 4 else 0.55,
                label=lab)
    d = np.abs(np.diff(rho))
    axs[1].plot(np.array(c["angles"][1:]) - 5, d, ls, ms=3, color=COL[c["absorber"]],
                alpha=1 if c["refine"] != 4 else 0.55, label=lab)
    steps.append([c["absorber"], f"{c['refine']}", f"{rho[-1]:.0f}", f"{d.max():.0f}", f"{d.min():.1f}",
                  f"{np.abs(np.diff(d, 2)).mean():.0f}", f"{c['seconds']:.0f}"])
axs[0].set(xlabel="drum angle (deg; 0 = inserted)", ylabel="$\\rho - \\rho(0^\\circ)$ (pcm)",
           title="Integral worth curve, 12 drums")
axs[1].set(xlabel="drum angle (deg)", ylabel="worth per 10$^\\circ$ step (pcm)", title="Differential worth")
axs[0].legend(fontsize=6.5)
R.save_fig(fig, "worth_curve")
R.table("worth.tex", "|l|r|r|r|r|r|r|", ["absorber", "refine", "total (pcm)", "max step", "min step",
                                        "roughness", "CPU (s)"], steps)

# ---------------------------------------------------------------- symmetry
S = J["symmetry"]["cases"]
rows = []
for key, c in S.items():
    ks = np.array(c["k_single"])
    w = (1 / c["k_all_in"] - 1 / ks) * 1e5
    # drum sites 0-5 sit on the hex corners of the ring, 6-11 between them
    a, b = ks[:6], ks[6:]
    rows.append([c["absorber"], f"{c['refine']}", f"{w[:6].mean():.1f}", f"{w[6:].mean():.1f}",
                 vv.e(max(np.ptp(a), np.ptp(b)), 1) if max(np.ptp(a), np.ptp(b)) else "0",
                 vv.e(abs(ks[0] - ks[3]), 1) if ks[0] != ks[3] else "0",
                 vv.e(c["broadcast_diff"], 1) if c["broadcast_diff"] else "0"])
R.table("symmetry.tex", "|l|r|r|r|r|r|r|", ["absorber", "refine", "worth, drums 1--6 (pcm)",
                                           "worth, drums 7--12 (pcm)", "max $k$ spread within a class",
                                           "drum 1 vs 4", "scalar vs vector angle"], rows)

# ---------------------------------------------------------------- 3-D
T = J["threed"]
rows = []
for r in T["rows"]:
    rows.append([r["absorber"], f"{r['refine']}", f"{r['nz']}", f"{r['cells']}", f"{r['k_out']:.6f}",
                 f"{r['k_in']:.6f}", f"{r['worth_pcm']:.0f}", f"{(r['k_out'] - r['k2d_out']) * 1e5:.0f}",
                 vv.e(r["axial_asym"], 0), f"{r['seconds']:.0f}"])
R.table("threed.tex", "|l|r|r|r|r|r|r|r|r|r|", ["absorber", "refine", "$n_z$", "cells", "$k$ out", "$k$ in",
                                               "worth", "$k_{3D}-k_{2D}$", "axial asym.", "CPU (s)"], rows,
        size="\\small")
R.number("threeWorth", f"{T['rows'][-1]['worth_pcm']:.0f}")
R.number("threeRefine", T["rows"][-1]["refine"])
R.number("twoWorthSame", f"{next(r for r in pol if r['refine'] == T['rows'][-1]['refine'])['worth_pcm']:.0f}")
if T.get("profile"):
    P = T["profile"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    z = np.array(P["z"])
    for key, c in (("fast", vv.C["blue"]), ("thermal", vv.C["red"])):
        v = np.array(P[key])
        ax.plot(z, v / v.max(), "o-", ms=3, color=c, label=f"{key} flux, fuel cells")
    for zz in (20, 180):
        ax.axvline(zz, color="0.5", lw=0.6, ls=":")
    ax.set(xlabel="$z$ (cm)", ylabel="relative", title="3-D, drums out (polar, refine 6, $n_z$=20)")
    ax.legend(fontsize=7)
    R.save_fig(fig, "axial_profile")

if "unstructured3d" in J:
    U = J["unstructured3d"]
    R.number("uDiff", vv.e(abs(U["k_unstructured"] - U["k_structured"]), 1))
    R.number("uCells", U["cells_unstructured"])
    R.number("uSecU", f"{U['seconds_unstructured']:.0f}")
    R.number("uSecS", f"{U['seconds_structured']:.0f}")
    R.number("uKs", f"{U['k_structured']:.6f}")
    R.number("uKu", f"{U['k_unstructured']:.6f}")

# ---------------------------------------------------------------- local refinement
LR = J["localrefine"]
rows = [["reflective $k = k_\\infty$, uniform", f"{LR['conservation'][0]['cells']}",
         vv.e(abs(LR["conservation"][0]["k"] - LR["conservation"][0]["kinf"]), 1)],
        ["reflective $k = k_\\infty$, drum bands refined", f"{LR['conservation'][1]['cells']}",
         vv.e(abs(LR["conservation"][1]["k"] - LR["conservation"][1]["kinf"]), 1)]]
for a in LR["polar_area"]:
    rows.append([f"polar arc area, refine {a['refine']}, {a['levels']} level(s), {a['angle']:g}$^\\circ$",
                 f"{a['cells']}", vv.e(abs(a["area"] / a["exact"] - 1), 1) + " (rel.)"])
R.table("lr_exact.tex", "|l|r|r|", ["exact check", "cells", "$|\\Delta|$"], rows)
rows = []
for r in LR["hanging"]:
    rows.append([f"{r['refine']}", "yes" if r["refined"] else "no", f"{r['cells']}", vv.f(r["err_pcm"], 2),
                 f"{r['seconds']:.1f}"])
R.table("lr_hanging.tex", "|r|c|r|r|r|", ["refine", "bands refined", "cells",
                                         "$k - k_{\\rm uniform\\,8}$ (pcm)", "CPU (s)"], rows, size="\\small")
rows = []
for r in LR["worth"]:
    rows.append([f"{r['refine']}", "yes" if r["refined"] else "no", f"{r['cells']}", f"{r['k_out']:.6f}",
                 f"{r['k_in']:.6f}", f"{r['worth_pcm']:.0f}"])
R.table("lr_worth.tex", "|r|c|r|r|r|r|", ["refine", "bands refined", "cells", "$k$ out", "$k$ in",
                                         "worth (pcm)"], rows)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for rd, c in ((False, vv.C["blue"]), (True, vv.C["red"])):
    rr = [r for r in LR["hanging"] if r["refined"] == rd]
    ax.loglog([r["refine"] for r in rr], [abs(r["err_pcm"]) for r in rr], "o-", color=c,
              label="drum bands refined (2:1 hanging nodes)" if rd else "uniform")
x = np.array([2, 6.0])
ax.loglog(x, abs(LR["hanging"][0]["err_pcm"]) * (x / 2) ** -2, "k:", lw=0.8, label="slope $-2$")
ax.set(xlabel="refine", ylabel="$|k - k_{\\rm ref}|$ (pcm)", title="Homogeneous core, vacuum boundary")
ax.legend(fontsize=7)
R.save_fig(fig, "hanging")

# ---------------------------------------------------------------- assembly
AS = J["assembly"]
names = list(AS["documented"])
rows = []
for n in names:
    row = [vv.tex_escape(n), f"{AS['documented'][n]:.4f}", f"{AS['analytic'][n]:.5f}"]
    for m in AS["meshed"]:
        row.append(vv.sf(1e4 * (m["volume_fractions"][n] - AS["analytic"][n]), 1))
    rows.append(row)
R.table("assembly.tex", "|l|r|r|" + "r|" * len(AS["meshed"]),
        ["constituent", "documented", "analytic (deck)"]
        + [f"refine {m['refine']} ($10^{{-4}}$)" for m in AS["meshed"]], rows)
R.number("pinMinDist", f"{AS['min_pin_distance']:.4f}")
R.number("pinMinAllowed", f"{AS['min_allowed']:.3f}")
R.number("pinNfuel", AS["n_pins"]["fuel"])
R.number("pinNmod", AS["n_pins"]["mod"])
R.number("pinNhp", AS["n_pins"]["hp"])
R.number("docMaxDiff", vv.e(max(abs(AS["documented"][n] - AS["analytic"][n]) for n in names), 1))
R.number("cellMeanMaxDiff", vv.e(max(abs(AS["meshed"][-1]["cell_fraction_means"][n] - AS["analytic"][n])
                                     for n in names), 0))

# ---------------------------------------------------------------- power maps
PM = J["powermap"]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
vmax = max(max(PM["cells"][a]["power"]) for a in ("180", "0"))
for ax, a, title in zip(axs, ("180", "0"), ("drums out (180$^\\circ$)", "drums in (0$^\\circ$)")):
    m = PM["cells"][a]
    pw = np.array(m["power"])
    verts = np.array(m["verts"])
    fuelc = pw > 0
    pc = PolyCollection(verts[fuelc], array=pw[fuelc], cmap="inferno", edgecolors="none")
    pc.set_clim(0, vmax)
    ax.add_collection(pc)
    ax.add_collection(PolyCollection(verts[~fuelc], facecolors="0.85", edgecolors="none"))
    ax.set(xlim=(verts[..., 0].min() - 2, verts[..., 0].max() + 2),
           ylim=(verts[..., 1].min() - 2, verts[..., 1].max() + 2), aspect="equal",
           title=f"{title}, $k$ = {m['k']:.5f}")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(pc, ax=axs, shrink=0.8, label="fission rate / core mean")
R.save_fig(fig, "power_cells")

P = PM["pins"]
xy = np.array(P["xy"])
fig, ax = plt.subplots(figsize=(5.4, 4.6))
sc = ax.scatter(xy[:, 0], xy[:, 1], c=P["power"], s=3.0, cmap="inferno", marker="o", linewidths=0)
fig.colorbar(sc, ax=ax, shrink=0.85, label="pin power / core mean")
ax.set(aspect="equal", title=f"Reconstructed fuel-pin powers, {P['groups']} groups, drums out",
       xlabel="$x$ (cm)", ylabel="$y$ (cm)")
ax.grid(False)
R.save_fig(fig, "power_pins")
pw = np.array(P["power"])
R.number("pinPeak", f"{pw.max():.3f}")
R.number("pinMin", f"{pw.min():.3f}")
R.number("pinTiltMax", f"{100 * max(P['tilt']):.1f}")
R.number("pinK", f"{P['k']:.5f}")
R.number("cellKout", f"{PM['cells']['180']['k']:.5f}")

# ---------------------------------------------------------------- pin powers vs S_N
if "pinref" in J:
    PR = J["pinref"]
    labels = dict(bare_unity="bare fuel compact as fuel, unity form",
                  flat_unity="flat-mix fuel, unity form",
                  flat_lattice="flat-mix fuel, S$_N$ lattice form (\\textbf{tested})",
                  flat_ownership="flat-mix fuel, \\code{pin\\_powers} form")
    rows = []
    for key, lab in labels.items():
        row = [lab]
        for a in ("180", "0"):
            m = PR["angles"][a]["models"][key]
            row += [f"{100 * m['rms']:.1f}", f"{100 * m['max']:.0f}", f"{100 * m['peak']:.1f}",
                    f"{100 * m['assembly']:.1f}"]
        rows.append(row)
    brow = ["test bound"]
    for a in ("180", "0"):
        b = PR["bounds"][a]
        brow += [f"{100 * b['rms']:.1f}", f"{100 * b['max']:.0f}", f"{100 * b['peak']:.1f}",
                 f"{100 * b['assembly']:.1f}"]
    rows.append(brow)
    R.table("pinref.tex", "|l|r|r|r|r|r|r|r|r|",
            ["model (refine 4, diffusion, no SPH)", "RMS", "max", "peak", "asm.",
             "RMS", "max", "peak", "asm."], rows, size="\\footnotesize")
    R.number("prWorth", f"{1e5 * (1 / PR['angles']['0']['k_ref'] - 1 / PR['angles']['180']['k_ref']):.0f}")
    for a, tag in (("180", "Out"), ("0", "In")):
        A = PR["angles"][a]
        m = A["models"]["flat_lattice"]
        R.number(f"pr{tag}Rms", f"{100 * m['rms']:.1f}")
        R.number(f"pr{tag}Max", f"{100 * m['max']:.0f}")
        R.number(f"pr{tag}Peak", vv.sf(100 * (A["garnet"][A["peak_pin"]] / A["ref"][A["peak_pin"]] - 1), 1))
        R.number(f"pr{tag}Asm", f"{100 * m['assembly']:.1f}")
        R.number(f"pr{tag}Kref", f"{A['k_ref']:.5f}")
        R.number(f"pr{tag}Kflat", f"{A['k_flat']:.5f}")
        R.number(f"pr{tag}RefPeak", f"{max(A['ref']):.3f}")
        R.number(f"pr{tag}RefMin", f"{min(A['ref']):.3f}")
        bu = A["models"]["bare_unity"]
        R.number(f"pr{tag}BareRms", f"{100 * bu['rms']:.1f}")
        R.number(f"pr{tag}BareAsm", f"{100 * bu['assembly']:.0f}")
        R.number(f"pr{tag}UnityRms", f"{100 * A['models']['flat_unity']['rms']:.2f}")
        R.number(f"pr{tag}UnityPeak", f"{100 * A['models']['flat_unity']['peak']:.1f}")
        R.number(f"pr{tag}OwnRms", f"{100 * A['models']['flat_ownership']['rms']:.1f}")
    form = np.array(PR["form"])
    R.number("prFormMin", f"{form.min():.3f}")
    R.number("prFormMax", f"{form.max():.3f}")
    own = np.array(PR["ownership"])
    R.number("prOwnMin", f"{own.min():.2f}")
    R.number("prOwnMax", f"{own.max():.2f}")

    fig, axs = plt.subplots(2, 2, figsize=(8.6, 7.6))
    for row, (a, title, lim) in enumerate((("180", "drums out (180$^\\circ$)", 15.0),
                                           ("0", "drums in (0$^\\circ$)", 60.0))):
        A = PR["angles"][a]
        xy = np.array(A["xy"])
        ref = np.array(A["ref"])
        err = 100 * (np.array(A["garnet"]) / ref - 1)
        sc = axs[row, 0].scatter(xy[:, 0], xy[:, 1], c=ref, s=5.0, cmap="Purples", vmin=0,
                                 linewidths=0)
        fig.colorbar(sc, ax=axs[row, 0], shrink=0.8, label="S$_N$ pin power / mean")
        axs[row, 0].set_title(f"S$_N$ reference, {title}, $k$ = {A['k_ref']:.5f}", fontsize=8.5)
        sc = axs[row, 1].scatter(xy[:, 0], xy[:, 1], c=err, s=5.0, cmap="RdBu_r", vmin=-lim, vmax=lim,
                                 linewidths=0)
        fig.colorbar(sc, ax=axs[row, 1], shrink=0.8, extend="both",
                     label="GARNET / S$_N$ $-$ 1 (%)")
        pk = A["peak_pin"]
        axs[row, 1].plot(*xy[pk], "o", mfc="none", mec="k", ms=7, mew=0.8)
        axs[row, 1].set_title(f"reconstruction error, {title}: RMS {np.sqrt((err ** 2).mean()):.1f}%",
                              fontsize=8.5)
        for ax in axs[row]:
            ax.set(aspect="equal", xticks=[], yticks=[])
            ax.grid(False)
    R.save_fig(fig, "pinref_maps")

# ---------------------------------------------------------------- orientation (asym1)
if "orient" in J:
    O = J["orient"]
    labels = {"model": "reconstruction (tested)", "mirrored sampling": "sampled at $(-x, y)$",
              "pin vector reversed": "pin vector reversed",
              "pins reversed within assemblies": "pins reversed in each assembly",
              "form pin order reversed": "form function's pin order reversed",
              "other drum state": "core flux of the all-out state"}
    b = O["bounds"]
    rows = []
    for key, lab in labels.items():
        row = [lab]
        for st, rn in (("180", "sn"), ("0", "sn"), ("asym1", "sn"), ("asym1", "diffusion")):
            m = O["states"][st]["models"].get(f"{rn}:{key}")
            row += [f"{100 * m['rms']:.1f}", f"{100 * m['max']:.0f}"] if m else ["--", "--"]
        m = O["states"]["asym1"]["models"].get(f"sn:{key}")
        row.append(f"{max(m[n] / b[n] for n in b):.2f}" if m else "--")
        rows.append(row)
    rows.append(["test bound (asym1, S$_N$)", "", "", "", "", f"{100 * b['rms']:.1f}", f"{100 * b['max']:.0f}",
                 "", "", "1"])
    R.table("orient.tex", "|l|r|r|r|r|r|r|r|r|r|",
            ["pin map", "RMS", "max", "RMS", "max", "RMS", "max", "RMS", "max", "/bound"], rows,
            size="\\footnotesize")
    for st, tag in (("180", "Out"), ("0", "In"), ("asym1", "Asym")):
        m = O["states"][st]["diffusion_vs_sn"]
        R.number(f"or{tag}DiffRms", f"{100 * m['rms']:.1f}")
        R.number(f"or{tag}DiffMax", f"{100 * m['max']:.0f}")
    m = O["states"]["asym1"]["models"]["sn:model"]
    R.number("orAsymRms", f"{100 * m['rms']:.2f}")
    R.number("orAsymMax", f"{100 * m['max']:.0f}")
    R.number("orAsymAsm", f"{100 * m['assembly']:.1f}")
    m = O["states"]["asym1"]["models"]["diffusion:model"]
    R.number("orAsymDiffModelRms", f"{100 * m['rms']:.2f}")
    R.number("orAsymDiffModelMax", f"{100 * m['max']:.1f}")
    R.number("orAsymK", f"{O['states']['asym1']['k_sn_ref']:.5f}")
    R.number("orAsymKDiff", f"{O['states']['asym1']['k_diffusion_ref']:.5f}")

# ---------------------------------------------------------------- Kumar form functions + SPH
if "kumar" in J:
    K = J["kumar"]
    rows = []
    for a, lab in (("180", "drums out"), ("0", "drums in")):
        A = K["angles"][a]
        hb, ub = K["holdout_bounds"][a], K["unity_bounds"][a]
        rows.append([lab, vv.e(abs(A["dk"]), 0),
                     f"{100 * A['floor'][0]:.2f} / {100 * A['floor'][1]:.2f}",
                     f"{100 * A['holdout'][0]:.2f} / {100 * A['holdout'][1]:.2f}",
                     f"{100 * hb[0]:.2f} / {100 * hb[1]:.2f}",
                     f"{100 * A['unity'][0]:.1f} / {100 * A['unity'][1]:.0f} / {100 * A['unity'][2]:.2f}",
                     f"{100 * ub[0]:.1f} / {100 * ub[1]:.0f} / {100 * ub[2]:.2f}"])
    R.table("kumar.tex", "|l|r|r|r|r|r|r|",
            ["state", "$|\\Delta k|$", "ref. asym.", "hold-out", "bound", "$f=1$", "bound"],
            rows, size="\\footnotesize")
    for a, tag in (("180", "Out"), ("0", "In")):
        R.number(f"ku{tag}HoldRms", f"{100 * K['angles'][a]['holdout'][0]:.2f}")
    rows = []
    for b in next(iter(K["angles"].values()))["broken"]:
        rows.append([b] + [f"{K['angles'][a]['broken'][b][0]:.1f}" for a in ("180", "0")])
    R.table("kumar_broken.tex", "|l|r|r|", ["defect", "worst ratio, out", "worst ratio, in"],
            rows, size="\\footnotesize")

# ---------------------------------------------------------------- Kumar path on asym1
if "kumarasym" in J:
    KA = J["kumarasym"]
    b = KA["bounds"]
    labs = {"model": "180$^\\circ$ form functions on the asym1 node (tested)",
            "mirrored at application": "footprints at $(-x, y)$ when applying",
            "mirrored at generation and application": "footprints at $(-x, y)$ in both steps",
            "mirrored at generation only": "footprints at $(-x, y)$ when generating only",
            "node flux of the all-out state": "node flux of the all-out state"}
    rows = [[lab, f"{100 * KA['cases'][k]['rms']:.2f}", f"{100 * KA['cases'][k]['max']:.0f}",
             f"{100 * KA['cases'][k]['assembly']:.1f}",
             f"{max(KA['cases'][k][n] / b[n] for n in b):.2f}"] for k, lab in labs.items()]
    rows.append(["test bound", f"{100 * b['rms']:.2f}", f"{100 * b['max']:.0f}",
                 f"{100 * b['assembly']:.1f}", "1"])
    R.table("kumar_asym.tex", "|l|r|r|r|r|", ["pin map", "pin RMS (\\%)", "pin max (\\%)",
                                             "assembly max (\\%)", "/bound"], rows,
            size="\\footnotesize")
    R.number("kaRms", f"{100 * KA['cases']['model']['rms']:.2f}")
    R.number("kaK", f"{KA['k_ref']:.5f}")

# ---------------------------------------------------------------- flux and power of the 3-D core
# from data/fields* (make_fields.py reduces finished solutions)
import make_fields  # noqa: E402

make_fields.draw(R)

prov = J["ladder2d"]["provenance"]
R.number("runDate", prov["date"][:10])
R.number("runCommit", prov["commit"])
R.write_numbers()
print("figures and tables written")
