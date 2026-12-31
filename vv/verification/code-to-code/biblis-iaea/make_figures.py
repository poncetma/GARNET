"""Figures, tables and number macros of the BIBLIS / IAEA report.

Inputs: data/biblis.json, data/iaea.json, data/checks.json (run_cases.py) and
the stored GH200 IAEA ladder of ../garnet-vs-femffusion/data/perf/
(GARNET r = 1..28, same node-power layout and FEMFFUSION reference; run with
FEMFFUSION's top-reflector rod at (4, 11), as the "rows" of data/iaea.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
B = R.load_json("biblis.json")
I = R.load_json("iaea.json")
CHK = R.load_json("checks.json")["checks"]
PROV = B["provenance"]
REF_NODE = np.array(I["femffusion_node_power"], float)
FUEL3 = REF_NODE > 1e-5
K_FF = I["k_femffusion"]

PERF = Path(__file__).resolve().parents[1] / "garnet-vs-femffusion" / "data" / "perf"
GPU = {}
for d in ("244314-20261103T110507-gpu-steady", "246226-20261106T092935-gpu-iaea-fine"):
    for f in sorted((PERF / d).glob("gpu-iaea-r*.json")):
        j = json.loads(f.read_text())
        GPU[j["args"]["mesh"]] = j
GPU = dict(sorted(GPU.items()))


def arr(x):
    return np.array([[[np.nan if v is None else v for v in r] for r in pl] for pl in x], float)


def score(node):
    rel = np.abs(node[FUEL3] - REF_NODE[FUEL3]) / REF_NODE[FUEL3]
    return float(rel.max()), float(np.sqrt(np.mean(rel ** 2)))


for r, j in GPU.items():
    j["_node"] = arr(j["node_power"])
    j["_max"], j["_rms"] = score(j["_node"])

# ------------------------------------------------------------------ BIBLIS
brows = B["rows"]
bpub = np.array(B["assembly_power_published"], float)    # published PANIC map
bfuel = np.isfinite(bpub)
bfine = np.array(brows[-1]["assembly_power"], float)
for r in brows:
    r["_max"], r["_rms"] = r["power_max_rel_pub"], r["power_rms_rel_pub"]
ordk = vv.observed_order([1.0 / r["r"] for r in brows], [r["err_pcm"] for r in brows])
R.table("biblis.tex", "|r|r|r|r|r|r|r|r|r|",
        ["cells/assy.", "$h$ (cm)", "cells", "$k$", "$\\Delta k$ (pcm)", "order",
         "max $|\\Delta P|$", "RMS $\\Delta P$", "CPU (s)"],
        [[r["r"], f"{23.1226 / r['r']:.2f}", f"{r['cells']:,}".replace(",", "\\,"), f"{r['k']:.6f}",
          vv.f(r["err_pcm"], 2), "" if i == 0 else vv.f(ordk[i - 1], 2),
          f"{100 * r['_max']:.3f}\\%", f"{100 * r['_rms']:.3f}\\%", f"{r['seconds']:.1f}"]
         for i, r in enumerate(brows)])
FFR = B["femffusion_data_rows"]
R.table("biblis_ff.tex", "|r|r|r|r|r|r|",
        ["cells/assy.", "$k$", "shift (pcm)", "vs 1.025258 (pcm)", "max $|\\Delta P|$",
         "RMS $\\Delta P$"],
        [[r["r"], f"{r['k']:.6f}", vv.f(r["dk_vs_published_data_pcm"], 2),
          vv.f(r["err_pcm_vs_femffusion"], 2), f"{100 * r['power_max_rel_pub']:.3f}\\%",
          f"{100 * r['power_rms_rel_pub']:.3f}\\%"] for r in FFR])

# -------------------------------------------------------------------- IAEA
irows = I["rows"]
R.table("iaea_cpu.tex", "|r|r|r|r|r|r|r|r|r|",
        ["cells/node", "cells", "$k$", "$\\Delta k$ vs FEMFFUSION", "$\\Delta k$ vs 1.02903",
         "max $|\\Delta P|$", "RMS $\\Delta P$", "outers", "CPU (s)"],
        [[r["r"], f"{r['cells']:,}".replace(",", "\\,"), f"{r['k']:.7f}", vv.f(r["err_pcm_ff"], 2),
          vv.f(r["err_pcm_pub"], 2), f"{100 * r['power_max_rel']:.2f}\\%",
          f"{100 * r['power_rms_rel']:.2f}\\%", r["outers"], f"{r['seconds']:.1f}"] for r in irows])
# Default layout since 2026-12-16 (top-reflector rod at (4, 12)): k against
# the published benchmark value and the FE3 limit, and the shift from
# FEMFFUSION's layout (same mesh).
srows = I.get("spec_rows", [])
R.table("iaea_spec.tex", "|r|r|r|r|r|r|r|r|",
        ["cells/node", "$k$", "$\\Delta k$ vs 1.02903", "$\\Delta k$ vs FEMFFUSION",
         "rod shift $\\Delta k$ (pcm)", "max node shift", "max $|\\Delta P|$", "RMS $\\Delta P$"],
        [[r["r"], f"{r['k']:.7f}", vv.f(r["err_pcm_pub"], 2), vv.f(r["err_pcm_ff"], 2),
          vv.f(r["dk_layout_pcm"], 3), f"{100 * r['node_shift_max_rel']:.2f}\\%",
          f"{100 * r['power_max_rel']:.2f}\\%", f"{100 * r['power_rms_rel']:.2f}\\%"]
         for r in srows])
R.table("iaea_gpu.tex", "|r|r|r|r|r|r|r|",
        ["cells/node", "unknowns", "$k$", "$\\Delta k$ (pcm)", "max $|\\Delta P|$", "RMS $\\Delta P$",
         "GH200 solve (s)"],
        [[r, f"{j['mesh']['unknowns'] / 1e6:.2f}\\,M", f"{j['k']:.7f}", vv.f((j['k'] - K_FF) * 1e5, 2),
          f"{100 * j['_max']:.2f}\\%", f"{100 * j['_rms']:.2f}\\%", f"{j['timings']['solve']:.2f}"]
         for r, j in GPU.items()], size="\\small")

# CPU vs stored GH200 at the same mesh (reproducibility)
rep = [[r["r"], f"{r['k']:.7f}", f"{GPU[r['r']]['k']:.7f}", vv.e(abs(r["k"] - GPU[r["r"]]["k"]), 1)]
       for r in irows if r["r"] in GPU]
R.table("iaea_repro.tex", "|r|r|r|r|", ["cells/node", "$k$ CPU (this run, tol $10^{-9}$)",
                                       "$k$ GH200 (stored, tol $10^{-7}$)", "$|\\Delta k|$"], rep)

R.table("checks.tex", "|l|r|r|c|", ["check", "value", "expected", ""],
        [[c["name"], c["value"], c["ref"], vv.pf(c["ok"])] for c in CHK])

# ---------------------------------------------------------------- numbers
fin = list(GPU)[-1]
R.number("bFinestR", brows[-1]["r"])
R.number("bFinestErr", vv.f(brows[-1]["err_pcm"], 1))
R.number("bEightErr", vv.f(next(r for r in brows if r["r"] == 8)["err_pcm"], 1))
R.number("bOrder", vv.f(ordk[-2], 2))
R.number("bOrderLast", vv.f(ordk[-1], 2))
R.number("bPowEight", f"{100 * next(r for r in brows if r['r'] == 8)['_max']:.2f}")
R.number("bPowFinestMax", f"{100 * brows[-1]['_max']:.3f}")
R.number("bPowFinestRms", f"{100 * brows[-1]['_rms']:.3f}")
R.number("bDataShift", vv.f(np.mean([r["dk_vs_published_data_pcm"] for r in FFR]), 1))
R.number("bFFSixteenErr", vv.f(next(r for r in FFR if r["r"] == 16)["err_pcm_vs_femffusion"], 1))
R.number("iFinestR", fin)
R.number("iFinestErr", vv.f((GPU[fin]["k"] - K_FF) * 1e5, 2))
R.number("iFinestMax", f"{100 * GPU[fin]['_max']:.2f}")
R.number("iFinestRms", f"{100 * GPU[fin]['_rms']:.2f}")
R.number("iCpuMaxR", irows[-1]["r"])
R.number("iCpuMaxErr", vv.f(irows[-1]["err_pcm_ff"], 1))
R.number("iCpuMaxPow", f"{100 * irows[-1]['power_max_rel']:.1f}")
R.number("iFF", f"{K_FF:.7f}")
R.number("iPub", f"{I['k_published']:.5f}")
if srows:
    R.number("iRodShiftK", f"{max(abs(r['dk_layout_pcm']) for r in srows):.2f}")
    R.number("iRodShiftNode", f"{100 * srows[-1]['node_shift_max_rel']:.1f}")
    R.number("iRodShiftR", srows[-1]["r"])
    R.number("iSpecPubErr", vv.f(srows[-1]["err_pcm_pub"], 1))
R.number("nChecks", len(CHK))
R.number("nChecksPass", sum(c["ok"] for c in CHK))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.5))
ax = axs[0]
ax.loglog([r["r"] for r in brows], [abs(r["err_pcm"]) for r in brows], "o-", color=vv.C["blue"],
          label="BIBLIS-2D (vs published 1.02511)")
gr = list(GPU)
ax.loglog(gr, [abs(GPU[r]["k"] - K_FF) * 1e5 for r in gr], "s-", color=vv.C["red"], mfc="white",
          label="IAEA-3D, GH200 (stored)")
ax.loglog([r["r"] for r in irows], [abs(r["err_pcm_ff"]) for r in irows], "x", color="k", ms=7,
          label="IAEA-3D, CPU (this run)")
x = np.array([4, 32])
ax.loglog(x, 2 * abs(brows[-1]["err_pcm"]) * (x / 32.0) ** -2, "k:", lw=0.8, label="slope $-2$")
ax.set(xlabel="cells per assembly / node side", ylabel="$|k - k_{\\rm ref}|$ (pcm)", title="Eigenvalue")
ax.legend(fontsize=7)
ax = axs[1]
ax.loglog([r["r"] for r in brows], [100 * r["_max"] for r in brows], "o-", color=vv.C["blue"],
          label="BIBLIS max (vs published)")
ax.loglog([r["r"] for r in brows], [100 * r["_rms"] for r in brows], "o--", color=vv.C["blue"],
          mfc="white", label="BIBLIS RMS")
ax.loglog(gr, [100 * GPU[r]["_max"] for r in gr], "s-", color=vv.C["red"], label="IAEA max (vs FEMFFUSION)")
ax.loglog(gr, [100 * GPU[r]["_rms"] for r in gr], "s--", color=vv.C["red"], mfc="white", label="IAEA RMS")
ax.axhline(1.0, color="0.5", lw=0.8, ls=":")
ax.set(xlabel="cells per assembly / node side", ylabel="assembly / node power error (%)",
       title="Power distribution")
ax.legend(fontsize=7)
R.save_fig(fig, "convergence")


def quarter_map(ax, val, title, cmap, fmt, vmin=None, vmax=None, fuel=None):
    q = val[8:, 8:]
    im = ax.imshow(q, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            if np.isfinite(q[i, j]):
                ax.text(j, i, fmt(q[i, j]), ha="center", va="center", fontsize=5.0)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title, fontsize=8.5)
    ax.grid(False)
    return im


fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.0))
quarter_map(axs[0], bpub, "BIBLIS assembly power, published (PANIC)", "YlOrRd", lambda v: f"{v:.3f}")
b8 = np.array(next(r for r in brows if r["r"] == 8)["assembly_power"], float)
for ax, a, lab in ((axs[1], b8, "8"), (axs[2], bfine, str(brows[-1]["r"]))):
    err = 100 * (a - bpub) / bpub
    lim = np.nanmax(np.abs(err))
    im = quarter_map(ax, err, f"error (%), GARNET $r={lab}$ vs published", "RdBu_r",
                     lambda v: f"{v:+.2f}", -lim, lim)
R.save_fig(fig, "biblis_maps")

# IAEA: axially integrated radial node power, reference and errors
def radial(node):
    n = np.where(FUEL3, node, 0.0).sum(axis=0)
    m = FUEL3.any(axis=0)
    out = np.where(m, n, np.nan)
    return out / np.nanmean(out)


ref_rad = radial(REF_NODE)
fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.0))
quarter_map(axs[0], ref_rad, "IAEA radial power, FEMFFUSION FE3", "YlOrRd", lambda v: f"{v:.3f}")
for ax, r in ((axs[1], 8), (axs[2], fin)):
    err = 100 * (radial(GPU[r]["_node"]) - ref_rad) / ref_rad
    lim = max(np.nanmax(np.abs(err)), 1e-3)
    quarter_map(ax, err, f"error (%), GARNET $r={r}$", "RdBu_r", lambda v: f"{v:+.2f}", -lim, lim)
R.save_fig(fig, "iaea_maps")

# IAEA axial profile of the max-error column
fig, ax = plt.subplots(figsize=(4.8, 3.2))
z = (np.arange(19) + 0.5) * 20
core_ax = np.where(FUEL3, REF_NODE, 0).sum(axis=(1, 2))
for r, c in ((2, vv.C["orange"]), (8, vv.C["blue"]), (fin, vv.C["red"])):
    g = np.where(FUEL3, GPU[r]["_node"], 0).sum(axis=(1, 2))
    k = core_ax > 0
    ax.plot(z[k], 100 * (g[k] / g.sum() - core_ax[k] / core_ax.sum()) / (core_ax[k] / core_ax.sum()),
            "o-", ms=3, color=c, label=f"$r={r}$")
ax.axhline(0, color="k", lw=0.6)
ax.set(xlabel="$z$ (cm)", ylabel="plane power error (%)", title="IAEA-3D: axial power vs FEMFFUSION",
       xlim=(10, 370))
ax.legend(fontsize=7)
R.save_fig(fig, "iaea_axial")
print("ok")

# flux and power distributions, from data/fields* (make_fields.py solves the case)
import make_fields  # noqa: E402

make_fields.draw()
