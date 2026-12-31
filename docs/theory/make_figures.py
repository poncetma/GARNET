"""Tables, figures and inline numbers for docs/theory/report.tex from data/*.json.

data/*.json are written by run_cases.py; the HP-MR geometry figure is drawn
from garnet.benchmarks.hpmr directly.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# categorical palette (dataviz reference, light), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
                     "lines.markersize": 5, "legend.frameon": False,
                     "pdf.fonttype": 42})


def load(name):
    return json.loads((HERE / "data" / f"{name}.json").read_text())


def order(errs, ratio=2.0):
    """Observed orders between successive meshes (|err| ratios)."""
    return [math.log(abs(a) / abs(b)) / math.log(ratio) for a, b in zip(errs, errs[1:])]


def fmt_order(p):
    return "--" if p is None else f"{p:.2f}"


def tex_table(path, head, rows, align):
    with open(TAB / path, "w") as f:
        f.write(f"\\begin{{tabular}}{{{align}}}\n\\hline\n" + " & ".join(head) + "\\\\\n\\hline\n")
        for r in rows:
            f.write(r if isinstance(r, str) else " & ".join(r) + "\\\\\n")
        f.write("\\hline\n\\end{tabular}\n")


def cost(r):
    o = r.get("outers")
    return [str(o) if o is not None else "--", f"{r['inners']:,}" if "inners" in r else "--",
            f"{r['seconds']:.2f}" if r["seconds"] < 10 else f"{r['seconds']:.1f}"]


num = {}
env = load("environment")

# ---- verification: eigenvalue convergence ---------------------------------------
box, cyl, prism, skew = load("box"), load("cylinder"), load("prism"), load("skewed")
refl = load("reflective")
vrows, series = [], []


def add_study(title, ref, rows, key, label_fmt):
    errs = [r["err_pcm"] for r in rows]
    ps = [None] + order(errs)
    vrows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}, reference $k = {ref:.7f}$}}\\\\\n")
    for r, p in zip(rows, ps):
        vrows.append([label_fmt(r), f"{r['k']:.7f}", f"{r['err_pcm']:+.3f}", fmt_order(p)] + cost(r))
    return errs, ps


e, p = add_study("Cartesian diffusion, bare cube", box["diffusion"]["k_ref"],
                 box["diffusion"]["rows"], "n", lambda r: f"${r['n']}^3$")
series.append(("Cartesian diffusion", [r["h"] for r in box["diffusion"]["rows"]], e))
num["boxOrder"] = p[-1]
e, p = add_study("Cartesian SP$_3$, bare cube", box["sp3"]["k_ref"], box["sp3"]["rows"], "n",
                 lambda r: f"${r['n']}^3$")
series.append(("Cartesian SP$_3$", [r["h"] for r in box["sp3"]["rows"]], e))
num["spOrder"] = p[-1]
e, p = add_study("r--z diffusion, bare cylinder", cyl["k_ref"], cyl["rows"], "n",
                 lambda r: f"${r['n']}\\times{2 * r['n']}$")
series.append(("r--z cylinder", [r["h"] for r in cyl["rows"]], e))
num["cylOrder"] = p[-1]
e, p = add_study("triangular prisms, slab in $z$", prism["k_ref"], prism["rows"], "nz",
                 lambda r: f"$n_z = {r['nz']}$")
series.append(("triangular prisms ($\\Delta z$)", [r["dz"] for r in prism["rows"]], e))
num["prismOrder"] = p[-1]
e, p = add_study("unstructured triangles (diagonal cut), non-orthogonal correction",
                 skew["k_ref"], skew["corrected"], "n", lambda r: f"{r['cells']:,} cells")
num["skewOrder"] = p[-1]
e2, _ = add_study("same meshes, two-point flux only", skew["k_ref"], skew["two-point only"], "n",
                  lambda r: f"{r['cells']:,} cells")
num["skewUncorrected"] = e2[-1]
tex_table("verification.tex", ["mesh", "$k$", "error (pcm)", "order", "outers", "inners",
                               "time (s)"], vrows, "lrrrrrr")

tex_table("reflective.tex", ["lattice", "$k$", "$k - k_\\infty$ (pcm)", "outers", "inners",
                             "time (s)"],
          [[r["case"], f"{r['k']:.10f}", f"{r['err_pcm']:+.1e}"] + cost(r) for r in refl["rows"]],
          "lrrrrr")
num["kinf"] = refl["k_ref"]
num["reflMax"] = max(abs(r["err_pcm"]) for r in refl["rows"])

fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
ax = axs[0]
for (lab, hs, es), c in zip(series, C):
    hs = np.array(hs) / hs[0]
    ax.loglog(hs, np.abs(es), "o-", color=c, label=lab, mew=0)
hh = np.array([1, 1 / 16])
ax.loglog(hh, 3000 * hh ** 2, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(0.09, 3000 * 0.09 ** 2 * 2.2, "$\\propto h^2$", color=INK2, fontsize=8)
ax.set_xlabel("mesh spacing / coarsest")
ax.set_ylabel("$|k - k_\\mathrm{exact}|$ (pcm)")
ax.invert_xaxis()
ax.legend(fontsize=7, loc="lower left")
ax = axs[1]
n = [r["n"] for r in skew["corrected"]]
ax.semilogx(n, [r["err_pcm"] for r in skew["corrected"]], "o-", color=C[0], mew=0,
            label="non-orthogonal correction")
ax.semilogx(n, [r["err_pcm"] for r in skew["two-point only"]], "^-", color=C[1], mew=0,
            label="two-point flux only")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(n)
ax.set_xticklabels([str(x) for x in n])
ax.minorticks_off()
ax.set_xlabel("squares per side (2 triangles each)")
ax.set_ylabel("$k - k_\\mathrm{exact}$ (pcm)")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "convergence.pdf")
plt.close(fig)

# ---- verification: kinetics ------------------------------------------------------
kin = load("kinetics")
num["Pref"] = kin["P_ref"]
krows = []
fig, ax = plt.subplots(figsize=(4.4, 3.0))
nominal = {"backward Euler": 1, "Crank-Nicolson": 2, "BDF2": 2, "BDF3 (graded start)": 3,
           "BDF4 (graded start)": 4}
for (name, rows), c in zip(kin["schemes"].items(), C):
    errs = [r["rel_err"] for r in rows]
    ps = order(errs)
    krows.append([name, str(nominal[name])] + [f"{abs(x):.2e}" for x in errs]
                 + [f"{ps[-1]:.2f}"])
    ax.loglog([r["dt"] * 1e3 for r in rows], np.abs(errs), "o-", color=c, mew=0, label=name)
ax.set_xlabel("time step (ms)")
ax.set_ylabel("$|P(0.2\\,\\mathrm{s})/P_\\mathrm{ref} - 1|$")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "kinetics.pdf")
plt.close(fig)
steps = [r["steps"] for r in next(iter(kin["schemes"].values()))]
tex_table("kinetics.tex", ["scheme", "nominal"] + [f"{s} steps" for s in steps] + ["order"],
          krows, "lr" + "r" * (len(steps) + 1))

# ---- validation ------------------------------------------------------------------
bib, iaea, vver, tw = load("biblis"), load("iaea"), load("vver"), load("twigl")
bff = load("biblis_femffusion")
num["biblisRef"] = bib["k_ref"]
num["biblisRefUnc"] = bff["uncertainty_pcm"]
vrows = []
vser = []
for title, d, lab, key in (
        ("BIBLIS-2D (Cartesian, vacuum, FEMFFUSION data), FEMFFUSION FE3 limit", bib, "cells/assembly",
         "cells_per_assembly"),
        ("IAEA-3D (Cartesian, albedo), FEMFFUSION FE3 limit", iaea, "cells/node",
         "cells_per_node"),
        ("VVER-440 2-D (triangles), FEMFFUSION diffusion"
         + (" (FE3 r0; converged 1.003441)" if abs(vver["k_ref"] - 1.00349) < 1e-9 else ""),
         vver, "refine", "refine"),
        ("TWIGL static (Cartesian), Hageman \\& Yasinsky", dict(k_ref=tw["k_ref"],
                                                               rows=tw["static"]),
         "cells/8 cm", "cells_per_8cm")):
    vrows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}: $k = {d['k_ref']:.7g}$}}\\\\\n")
    for r in d["rows"]:
        cells = f"{r['cells']:,}" if "cells" in r else "--"
        vrows.append([f"{r[key]}", cells, f"{r['k']:.6f}", f"{r['err_pcm']:+.1f}"] + cost(r))
    vser.append((title.split(" (")[0], [r[key] for r in d["rows"]],
                 [r["err_pcm"] for r in d["rows"]]))
tex_table("validation.tex", ["mesh", "active cells", "$k$", "$\\Delta k$ (pcm)", "outers",
                             "inners", "time (s)"], vrows, "rrrrrrr")
num["biblisFine"] = bib["rows"][-1]["err_pcm"]
num["biblisTwo"] = bib["rows"][1]["k"]
num["iaeaFine"] = iaea["rows"][-1]["err_pcm"]
num["vverFine"] = vver["rows"][-1]["err_pcm"]
num["twiglFine"] = tw["static"][-1]["err_pcm"]

trows = []
for r in tw["transient"]:
    trows.append([r["perturbation"], str(r["cells_per_8cm"]), f"{r['dt'] * 1e3:g}",
                  f"{r['P01']:.3f}", f"{r['P05']:.3f}", f"{r['inners']:,}",
                  f"{r['seconds']:.1f}"])
ref = {p: (r["ref01"], r["ref05"]) for r in tw["transient"] for p in [r["perturbation"]]}
for p, (a, b) in ref.items():
    trows.append([f"{p}, reference", "", "", f"{a:.2f}", f"{b:.2f}", "", ""])
tex_table("twigl.tex", ["perturbation", "cells/8 cm", "$\\Delta t$ (ms)", "$P(0.1\\,$s$)$",
                        "$P(0.5\\,$s$)$", "inners", "time (s)"], trows, "lrrrrrr")

fig, ax = plt.subplots(figsize=(4.4, 3.0))
for (lab, x, e), c in zip(vser, C):
    x = np.array(x, float)
    ax.loglog(x / x[0], np.abs(e), "o-", color=c, mew=0, label=lab)
ax.set_xlabel("refinement (cells per assembly side, relative)")
ax.set_ylabel("$|k - k_\\mathrm{ref}|$ (pcm)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "validation.pdf")
plt.close(fig)

# ---- HP-MR -------------------------------------------------------------------------
# rows by curve: standard mesh "4", "8", "16"; drums meshed along the arc: "arc" (diffusion), "arc-sn"
hp = load("hpmr")["rows"]
CURVES = [("4", "standard, $r=4$"), ("8", "standard, $r=8$"), ("16", "standard, $r=16$"),
          ("arc", "along the arc"), ("arc-sn", "along the arc, S$_N$")]
angles = [r["angle"] for r in hp["arc"]]


def worth(rows):
    """Reactivity (pcm) relative to the withdrawn state (180 deg)."""
    k180 = next(r["k"] for r in rows if r["angle"] == 180)
    return [1e5 * (1 / k180 - 1 / r["k"]) for r in rows]


w = {c: worth(hp[c]) for c, _ in CURVES}
tex_table("hpmr.tex", ["angle"] + [label for _, label in CURVES],
          [[str(a)] + [f"{w[c][i]:+,.0f}" for c, _ in CURVES] for i, a in enumerate(angles)]
          + [["$k$, 180$^\\circ$"] + [f"{hp[c][-1]['k']:.5f}" for c, _ in CURVES]], "r" + "r" * len(CURVES))
mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
tex_table("hpmr_cost.tex", ["mesh", "method", "cells", "outers", "inners or sweeps", "time (s)"],
          [[label.replace(", S$_N$", ""), "S$_N$" if c == "arc-sn" else "diffusion", f"{hp[c][0]['cells']:,}",
            f"{mean(hp[c], 'outers'):.0f}", f"{mean(hp[c], 'inners'):,.0f}", f"{mean(hp[c], 'seconds'):.1f}"]
           for c, label in CURVES], "llrrrr")

extra, noabs = load("hpmr_series"), load("hpmr_noabs")
na = {r["refine"]: r["k"] for r in noabs["rows"]}


def pair(select):
    k = {r["angle"]: r["k"] for r in extra["rows"] if select(r)}
    return k[0], k[180]


is_arc = lambda refine, rings: lambda r: (r["refine"] == refine and r["mesh"].get("absorber_rings") == rings)
ends = {("standard", rf): (hp[str(rf)][0]["k"], hp[str(rf)][-1]["k"]) for rf in (4, 8, 16)}
ends["standard", 32] = pair(lambda r: not r["mesh"])
ends["arc", 4, 2], ends["arc", 4, 3] = pair(is_arc(4, 2)), (hp["arc"][0]["k"], hp["arc"][-1]["k"])
ends["arc", 4, 8], ends["arc", 8, 3] = pair(is_arc(4, 8)), pair(is_arc(8, 3))
total = {key: 1e5 * (1 / a - 1 / b) for key, (a, b) in ends.items()}
rows = []
for key, (a, b) in ends.items():
    name = f"standard, $r={key[1]}$" if key[0] == "standard" else f"along the arc, $r={key[1]}$, {key[2]} rings"
    rows.append([name, f"{a:.5f}", f"{b:.5f}", f"{total[key]:,.0f}",
                 f"{na[key[1]]:.6f}" if key[0] == "standard" else "--"])
rows.append(["along the arc, $r=4$, 3 rings, S$_N$", f"{hp['arc-sn'][0]['k']:.5f}", f"{hp['arc-sn'][-1]['k']:.5f}",
             f"{-w['arc-sn'][0]:,.0f}", "--"])
tex_table("hpmr_series.tex", ["mesh", "$k$, 0$^\\circ$", "$k$, 180$^\\circ$", "worth (pcm)", "$k$, no B$_4$C"], rows,
          "lrrrr")
num["noabsSpread"] = 1e5 * (max(na.values()) - min(na.values()))
for name, key in (("Four", ("standard", 4)), ("Eight", ("standard", 8)), ("Sixteen", ("standard", 16)),
                  ("ThirtyTwo", ("standard", 32)), ("Arc", ("arc", 4, 3))):
    num["hpmrWorth" + name] = total[key]
num["hpmrWorthSn"] = -w["arc-sn"][0]
arcs = [v for key, v in total.items() if key[0] == "arc"]
num["hpmrArcLow"], num["hpmrArcHigh"] = min(arcs), max(arcs)


def steps(name):
    """Drum angle, reactivity from 90 degrees and its distance from the best parabola."""
    k = {r["angle"]: r["k"] for r in extra["steps"][name]}
    x = np.array(sorted(k))
    rho = np.array([1e5 * (1 / k[90] - 1 / k[a]) for a in x])
    return x, rho, rho - np.polyval(np.polyfit(x - 91, rho, 2), x - 91)


num["hpmrRippleStandard"] = float(np.abs(steps("8")[2]).max())
num["hpmrRippleArc"] = float(np.abs(steps("arc")[2]).max())
x, rho, _ = steps("arc")
num["hpmrSlope"] = float(rho[list(x).index(91)])
num["hpmrSlopeStandard"] = float(steps("8")[1][list(x).index(91)])

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
STYLE = {"4": (C[0], "o"), "16": (C[1], "s"), "arc": (C[2], "^"), "arc-sn": (C[3], "D")}
for c, label in CURVES:
    if c in STYLE:                        # refine 8 lies between 4 and 16: table only
        col, mark = STYLE[c]
        axs[0].plot(angles, [v - w[c][0] for v in w[c]], marker=mark, color=col, mew=0, label=label)
axs[0].set_xticks(angles)
axs[0].set_xlabel("drum angle (deg; 0 = arcs toward the core)")
axs[0].set_ylabel("reactivity vs 0$^\\circ$ (pcm)")
axs[0].legend(fontsize=7, loc="upper left")
for name, label, col, mark in (("8", "standard, $r=8$", C[1], "s"), ("arc", "along the arc", C[2], "^")):
    x, rho, _ = steps(name)
    axs[1].plot(x, rho, marker=mark, color=col, mew=0, label=label)
axs[1].set_xlabel("drum angle (deg)")
axs[1].set_ylabel("reactivity vs 90$^\\circ$ (pcm)")
axs[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "hpmr_worth.pdf")
plt.close(fig)

# geometry: the raster as the solver sees it, with the exact absorber arcs; one drum on both meshes
from garnet.benchmarks import hpmr as H, hpmr_problem  # noqa: E402

ANGLE, AIR, BODY, ARC = 90.0, "#eceae4", "#b3b2ab", "#e34948"
ras = H.hpmr_raster(6, np.full(12, ANGLE), paint_absorber=False)
mm = ras.material_map
colour = {H.FUEL: C[0], H.CENTRAL: C[3], H.BE_REFLECTOR: C[2], H.DRUM_BE: AIR}
tri = [(ras.cell_vertices(a, b, t), int(mm[a, b, t])) for a in range(mm.shape[0]) for b in range(mm.shape[1])
       for t in range(2) if mm[a, b, t]]
drum_xy, arc_az = H._drum_geometry(np.full(12, ANGLE))


def drums(ax, chosen, z):
    for (x, y), az in chosen:
        deg = math.degrees(az)
        ax.add_patch(plt.Circle((x, y), H.DRUM_RADIUS, facecolor=BODY, edgecolor="none", zorder=z))
        ax.add_patch(Wedge((x, y), H.DRUM_RADIUS, deg - H.DRUM_ARC_HALF_DEG, deg + H.DRUM_ARC_HALF_DEG,
                           width=H.DRUM_RADIUS - H.DRUM_ABSORBER_INNER, facecolor=ARC, edgecolor="none", zorder=z))


fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
axs[0].add_collection(PolyCollection([v for v, _ in tri], facecolors=[colour[m] for _, m in tri],
                                     edgecolors="white", linewidths=0.1))
drums(axs[0], zip(drum_xy, arc_az), 2)
axs[0].autoscale_view()
x0, y0 = drum_xy[0]
mesh = hpmr_problem(4, drums=ANGLE, mesh="conforming", sectors=48, absorber_rings=2, data="placeholder")
near = lambda v: math.hypot(np.mean(v, axis=0)[0] - x0, np.mean(v, axis=0)[1] - y0) < 21.0
coarse = H.hpmr_raster(4, np.full(12, ANGLE), paint_absorber=False)
cm = coarse.material_map
standard = [(coarse.cell_vertices(a, b, t), int(cm[a, b, t])) for a in range(cm.shape[0])
            for b in range(cm.shape[1]) for t in range(2) if cm[a, b, t]]
axs[1].add_collection(PolyCollection([v for v, _ in standard if near(v)], facecolors=[colour[m] for v, m in standard if near(v)],
                                     edgecolors="none"))
drums(axs[1], [(drum_xy[0], arc_az[0])], 2)
axs[1].add_collection(PolyCollection([v for v, _ in standard if near(v)], facecolors="none", edgecolors=INK2,
                                     linewidths=0.35, zorder=3))
colour[H.DRUM_BE], colour[H.DRUM_ABSORBER] = BODY, ARC
slot = mesh.material_slot[mesh.cell_material]
cells = [(mesh.mesh.coords[list(c)], int(m)) for c, m in zip(mesh.mesh.cells, slot)]
cells = [(v, AIR if m == H.CENTRAL else colour[m]) for v, m in cells if near(v)]
axs[2].add_collection(PolyCollection([v for v, _ in cells], facecolors=[c for _, c in cells], edgecolors=INK2, linewidths=0.35))
for ax, title in zip(axs, ("core", "standard mesh, $r=4$", "along the arc, $r=4$")):
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)
for ax in axs[1:]:
    ax.set_xlim(x0 - 16.5, x0 + 16.5)
    ax.set_ylim(y0 - 16.5, y0 + 16.5)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C[0], C[3], C[2], BODY, ARC, AIR)]
fig.legend(handles, ["fuel assembly", "central channel", "Be reflector", "drum body (Be)", "B$_4$C arc", "air around the drums"],
           fontsize=7, loc="lower center", ncol=6)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / "hpmr_geometry.pdf")
plt.close(fig)

# ---- inline numbers ----------------------------------------------------------------
with open(TAB / "numbers.tex", "w") as f:
    def cmd(name, val):
        f.write(f"\\newcommand{{\\{name}}}{{{val}}}\n")
    cmd("boxOrder", f"{num['boxOrder']:.2f}")
    cmd("spOrder", f"{num['spOrder']:.2f}")
    cmd("cylOrder", f"{num['cylOrder']:.2f}")
    cmd("prismOrder", f"{num['prismOrder']:.2f}")
    cmd("skewOrder", f"{num['skewOrder']:.2f}")
    cmd("skewUncorrected", f"{num['skewUncorrected']:+.0f}")
    cmd("reflMax", f"{num['reflMax']:.0e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}")
    cmd("Pref", f"{num['Pref']:.10f}")
    cmd("kinfval", f"{num['kinf']:.7f}")
    cmd("biblisRef", f"{num['biblisRef']:.6f}")
    cmd("biblisRefUnc", f"{num['biblisRefUnc']:.1f}")
    cmd("biblisFine", f"{num['biblisFine']:+.1f}")
    cmd("biblisTwo", f"{num['biblisTwo']:.5f}")
    cmd("iaeaFine", f"{num['iaeaFine']:+.1f}")
    cmd("vverFine", f"{num['vverFine']:+.1f}")
    cmd("twiglFine", f"{num['twiglFine']:+.1f}")
    for name in ("Four", "Eight", "Sixteen", "ThirtyTwo", "Arc", "Sn"):
        cmd("hpmrWorth" + name, f"{num['hpmrWorth' + name]:,.0f}")
    for name in ("hpmrArcLow", "hpmrArcHigh"):
        cmd(name, f"{num[name]:,.0f}")
    for name in ("hpmrRippleStandard", "hpmrRippleArc", "hpmrSlope", "hpmrSlopeStandard"):
        cmd(name, f"{num[name]:.0f}")
    cmd("noabsSpread", f"{num['noabsSpread']:,.0f}")
    cmd("runHost", env["host"].split(".")[0])
    cmd("runDate", env["date"])
    cmd("runNumpy", env["numpy"])
    cmd("runPython", env["python"])
print({k: v for k, v in num.items()})
