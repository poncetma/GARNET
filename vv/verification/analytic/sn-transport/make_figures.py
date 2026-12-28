"""Figures, tables and number macros of the S_N transport report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
SPH = R.load_json("sphere.json")
AX = R.load_json("axial_scb.json")
INP = R.load_json("inplane.json")
INV = R.load_json("invariants.json")["invariants"]
PHY = R.load_json("physics.json")
ACC = R.load_json("acceleration.json")["runs"]
ADJ = R.load_json("adjoint.json")
PROV = SPH["provenance"]
pcm = 1e5
SCAT = {0: "isotropic", 1: "P$_1$", 2: "P$_2$"}

# ------------------------------------------------------------- sphere
rows = []
for p in SPH["problems"]:
    k = {int(n): v for n, v in p["k"].items()}
    sec = {int(n): v for n, v in p["seconds"].items()}
    rows.append([f"{p['number']}", f"{p['groups']}", SCAT[p["order"]], f"{p['rc']:.6g}",
                 vv.sf((k[32] - 1) * pcm, 2), vv.sf((k[64] - 1) * pcm, 2), vv.sf((k[128] - 1) * pcm, 2),
                 vv.sf((p["extrapolated"] - 1) * pcm, 2), f"{sec[128]:.1f}"])
R.table("sphere.tex", "|r|r|l|r|r|r|r|r|r|",
        ["problem", "groups", "scattering", "$r_c$ (cm)", "S$_{32}$", "S$_{64}$", "S$_{128}$",
         "extrap.", "CPU (s)"], rows)
rows = [[c["label"], vv.sf((c["k"] - 1) * pcm, 0)] for c in SPH["controls"]]
R.table("sphere_controls.tex", "|l|r|", ["broken on purpose (400 shells)", "$k-1$ (pcm)"],
        [[c["label"], vv.sf((c["k"] - 1) * pcm, 1)] for c in SPH["controls"]])
fl = SPH["flux14"]
rows = [[f"{x:g}", f"{r:.6f}", f"{g:.6f}", vv.sf((g - r) * 1e4, 2)]
        for x, r, g in zip(fl["positions"], fl["reference"], fl["garnet"])]
R.table("sphere_flux.tex", "|r|r|r|r|", ["$r/r_c$", "LA-13511", "\\garnet{} S$_{128}$, 800 shells",
                                        "diff. ($10^{-4}$)"], rows)
sl = SPH["shell_ladder"]
rows = []
for i, s in enumerate(sl):
    o = "" if i == 0 else vv.f(np.log2((sl[i - 1]["k"] - sl[-1]["k"]) / (s["k"] - sl[-1]["k"])), 2) \
        if i < len(sl) - 1 else ""
    rows.append([f"{s['shells']}", vv.sf((s["k"] - 1) * pcm, 3), f"{s['seconds']:.2f}"])

# ------------------------------------------------------- axial SCB
rows = []
lad = {d["axial_corners"]: d["rows"] for d in AX["ladders"]}
for i in range(len(lad[2])):
    a, b = lad[2][i], lad[1][i]
    ra = "" if i < 2 else vv.f((lad[2][i - 2]["k"] - lad[2][i - 1]["k"]) / (lad[2][i - 1]["k"] - a["k"]), 2)
    rb = "" if i < 2 else vv.f((lad[1][i - 2]["k"] - lad[1][i - 1]["k"]) / (lad[1][i - 1]["k"] - b["k"]), 2)
    rows.append([f"{a['nz']}", f"{a['dz']:.4f}", vv.sf((a["k"] - 1) * pcm, 2), ra, f"{a['seconds']:.0f}",
                 vv.sf((b["k"] - 1) * pcm, 2), rb, f"{b['seconds']:.0f}"])
R.table("axial.tex", "|r|r|r|r|r|r|r|r|",
        ["layers", "$\\Delta z$ (cm)", "6 corners: $k-1$", "ratio", "CPU (s)", "3 corners: $k-1$", "ratio",
         "CPU (s)"], rows)

# ------------------------------------------------------- in-plane
kref = INP["reference"]["k"]
rows = []
by = {s: [r for r in INP["rows"] if r["scheme"] == s] for s in ("step", "scb")}
for i in range(len(by["step"])):
    a, b = by["step"][i], by["scb"][i]
    ea, eb = (a["k"] - kref) * pcm, (b["k"] - kref) * pcm
    oa = "" if i == 0 else vv.f(np.log2(((by["step"][i - 1]["k"] - kref)) / (a["k"] - kref)) /
                                np.log2(by["step"][i - 1]["h"] / a["h"]) * 1, 2)
    ob = "" if i == 0 else vv.f(np.log2(((by["scb"][i - 1]["k"] - kref)) / (b["k"] - kref)) /
                                np.log2(by["scb"][i - 1]["h"] / b["h"]) * 1, 2)
    rows.append([f"{a['nrc']}", f"{a['h']:.3f}", vv.sf(ea, 2), oa, vv.sf(eb, 2), ob,
                 f"{a['seconds']:.1f} / {b['seconds']:.1f}"])
R.table("inplane.tex", "|r|r|r|r|r|r|r|",
        ["rows", "side (cm)", "step: $k-k_{\\rm ref}$", "order", "SCB: $k-k_{\\rm ref}$", "order",
         "CPU step / SCB (s)"], rows)

# ------------------------------------------------------- invariants
rows = [[i["name"], vv.e(i["diff"], 1) if i["diff"] > 0 else "0", vv.e(i["tol"], 0), vv.pf(i["diff"] <= i["tol"])]
        for i in INV]
R.table("invariants.tex", "|l|r|r|c|", ["exact identity", "$|\\Delta|$", "test tolerance", ""], rows,
        size="\\small")

# ------------------------------------------------------- physics
dl = PHY["diffusion_limit"]
ab = PHY["absorber_block"]
gap = ab["SN 4x16"] - ab["diffusion"]
rows = [["thick box, $c=0.8$, 4 mfp cells", f"{dl['k_diffusion']:.6f}", "--", f"{dl['k_sn']:.6f} (3$\\times$12)",
         vv.sf((dl["k_sn"] - dl["k_diffusion"]) * pcm, 1), "--"],
        ["fuel + absorber block, $40^2$", f"{ab['diffusion']:.6f}", f"{ab['SP3']:.6f}",
         f"{ab['SN 2x8']:.6f} / {ab['SN 4x16']:.6f}", vv.sf(gap * pcm, 0),
         f"{(ab['SP3'] - ab['diffusion']) / gap * 100:.0f}\\%"]]
R.table("physics.tex", "|l|r|r|r|r|r|",
        ["problem", "diffusion", "SP$_3$", "S$_N$ (2$\\times$8 / 4$\\times$16)", "S$_N-$diff. (pcm)",
         "gap closed by SP$_3$"], rows, size="\\small")
td = PHY["tri_drum"]
cd = PHY["cartesian_drum"]
c3 = next(d for d in cd if abs(d["sigma_a"] - 0.3) < 1e-12)
rows = []
for lab, d in (("Cartesian, drum $\\Sigma_a=0.3$", c3), ("triangular, drum $\\Sigma_a=0.5$", td)):
    g_ = d["k_sn"] - d["k_diffusion"]
    rows.append([lab, f"{d['k_diffusion']:.6f}", f"{d['k_hybrid']:.6f}", f"{d['k_sn']:.6f}", vv.sf(g_ * pcm, 0),
                 f"{(d['k_hybrid'] - d['k_diffusion']) / g_ * 100:.1f}\\%"])
R.table("hybrid.tex", "|l|r|r|r|r|r|", ["problem", "diffusion", "hybrid", "S$_N$", "S$_N-$diff. (pcm)",
                                       "gap closed by hybrid"], rows)
lo, hi = cd[0], cd[-1]


def worth(a, b, key):
    return (1 / a[key] - 1 / b[key]) * pcm


wd, ws, wh = worth(lo, hi, "k_diffusion"), worth(lo, hi, "k_sn"), worth(lo, hi, "k_hybrid")

# ------------------------------------------------------- acceleration
rows = []
last = None
for r in ACC:
    grp = r["group"] if r["group"] != last else ""
    last = r["group"]
    rows.append([grp, r["label"], vv.e(r["dk"], 0) if r["dk"] > 0 else "ref.", f"{r['outers']}",
                 f"{r['sweeps']}", f"{r['seconds']:.1f}"])
R.table("accel.tex", "|l|l|r|r|r|r|", ["problem", "method", "$|k-k_{\\rm ref}|$", "outers", "sweeps",
                                      "CPU (s)"], rows, size="\\small")

# ------------------------------------------------------- adjoint
rows = [[e["scheme"], f"P$_{e['order']}$", f"{e['k_forward']:.10f}", vv.e(abs(e["k_adjoint"] - e["k_forward"]), 1)
         if e["k_adjoint"] != e["k_forward"] else "0", vv.f(e["flux_shape_diff"], 2),
         f"{e['outers_forward']} / {e['outers_adjoint']}", f"{e['seconds_forward']:.1f} / {e['seconds_adjoint']:.1f}"]
        for e in ADJ["eigen"]]
R.table("adjoint.tex", "|l|l|r|r|r|r|r|",
        ["scheme", "scatt.", "$k$ forward", "$|k^\\dagger-k|$", "max shape diff.", "outers fwd/adj",
         "CPU fwd/adj (s)"], rows)
rows = [[s["scheme"], s["engine"], f"P$_{s['order']}$", vv.e(s["dk"], 1) if s["dk"] > 0 else "0",
         vv.e(s["flux_rel"], 1)] for s in ADJ["self_adjoint"]]
R.table("selfadjoint.tex", "|l|l|l|r|r|", ["scheme", "engine", "scatt.", "$|k^\\dagger-k|$",
                                          "max $|\\phi^\\dagger/\\phi-1|$"], rows)
rows = [[b["kind"], vv.sf(b["dk_pcm"], 0)] for b in ADJ["broken"]]
R.table("adj_broken.tex", "|l|r|", ["adjoint broken on purpose", "$k^\\dagger-k$ (pcm)"], rows)
kin = ADJ["kinetics"]
rows = [["$\\Lambda$ from angular fluxes", f"{kin['Lambda_angular']:.5e}", 
         "$" + vv.e(abs(kin["Lambda_angular"] / kin["Lambda_direct"] - 1) * 100, 0).strip("$") + "$\\%"],
        ["$\\Lambda$ from scalar flux only (P$_0$)", f"{kin['Lambda_P0']:.5e}",
         vv.sf((kin["Lambda_P0"] / kin["Lambda_direct"] - 1) * 100, 2) + "\\%"],
        ["$\\Lambda$ direct ($1/v$ insertion, central diff.)", f"{kin['Lambda_direct']:.5e}", "ref."],
        ["$\\beta_{\\rm eff}$ (vs $\\beta = " + f"{kin['beta']:.4f}" + "$)", f"{kin['beta_eff']:.5f}", "--"]]
R.table("kinetics.tex", "|l|r|r|", ["point-kinetics parameter", "value", "vs direct"], rows)
pert = ADJ["perturbation"]
cases = list(dict.fromkeys(p["case"] for p in pert))
rows = []
for c in cases:
    ps = [p for p in pert if p["case"] == c]
    rows.append([c] + [vv.e(p["rel_err"], 2) for p in ps] +
                [vv.f(ps[-2]["rel_err"] / ps[-1]["rel_err"], 2)])
R.table("perturbation.tex", "|l|r|r|r|r|", ["perturbed term", "$\\epsilon=10^{-2}$", "$10^{-3}$", "$10^{-4}$",
                                           "ratio $10^{-3}/10^{-4}$"], rows)

# ---------------------------------------------------------------- numbers
pr = {p["number"]: p for p in SPH["problems"]}
R.number("sphMaxExt", vv.f(max(abs(p["extrapolated"] - 1) * pcm for p in SPH["problems"]), 2))
R.number("sphFourteenSixtyFour", vv.sf((pr[14]["k"]["64"] - 1) * pcm, 1))
R.number("fluxMax", vv.f(max(abs(g - r) for g, r in zip(fl["garnet"], fl["reference"])) * 1e4, 1))
R.number("axSixFinest", vv.sf((lad[2][-1]["k"] - 1) * pcm, 1))
R.number("axThreeFinest", vv.sf((lad[1][-1]["k"] - 1) * pcm, 0))
R.number("nInv", len(INV))
R.number("nInvPass", sum(i["diff"] <= i["tol"] for i in INV))
dsa = [r for r in ACC if r["group"].startswith("Cartesian $c=0.97$")]
R.number("dsaFactor", f"{dsa[1]['sweeps'] / dsa[0]['sweeps']:.0f}")
cm = [r for r in ACC if r["group"].startswith("Cartesian absorber $48")]
R.number("cmfdFactor", f"{cm[0]['outers'] / cm[1]['outers']:.0f}")
R.number("maxAccDk", vv.e(max(r["dk"] for r in ACC), 0))
R.number("adjMaxDk", vv.e(max(abs(e["k_adjoint"] - e["k_forward"]) for e in ADJ["eigen"]), 0))
R.number("worthDiff", vv.f(wd, 0))
R.number("worthSN", vv.f(ws, 0))
R.number("worthHyb", vv.f(wh, 0))
R.number("brokenMin", vv.f(min(abs(b["dk_pcm"]) for b in ADJ["broken"]), 0))
R.number("brokenMax", f"{max(abs(b['dk_pcm']) for b in ADJ['broken']):,.0f}".replace(",", "\\,"))
R.number("spOvershoot", vv.f((ab["SP3"] - ab["SN 4x16"]) * pcm, 0))
R.number("snAngDiff", vv.f((ab["SN 4x16"] - ab["SN 2x8"]) * pcm, 0))
R.number("scbOrdFinest", vv.f(np.log2((by["scb"][-2]["k"] - kref) / (by["scb"][-1]["k"] - kref)) / np.log2(by["scb"][-2]["h"] / by["scb"][-1]["h"]), 2))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for p in SPH["problems"]:
    ns = [32, 64, 128]
    axs[0].loglog(ns, [abs(p["k"][str(n)] - 1) * pcm for n in ns], "o-", ms=4, label=f"problem {p['number']}")
nn = np.array([32, 128])
axs[0].loglog(nn, 17 * (nn / 32.0) ** -2, "k:", lw=0.8, label="$N^{-2}$")
axs[0].set(xlabel="Gauss--Legendre order $N$", ylabel="$|k-1|$ (pcm)", title="Sphere: angular convergence")
axs[0].legend(fontsize=6)
h = np.array([s["h"] for s in sl])
e_ = np.array([abs(s["k"] - sl[-1]["k"]) * pcm for s in sl[:-1]])
axs[1].loglog(h[:-1], e_, "o-", color=vv.C["blue"], label="problem 14, S$_{128}$")
axs[1].loglog(h[:3], e_[0] * (h[:3] / h[0]) ** 2, "k:", lw=0.8, label="slope 2")
axs[1].set(xlabel="shell width (cm)", ylabel="$|k-k_{800}|$ (pcm)", title="Sphere: radial convergence")
axs[1].legend(fontsize=7)
axs[2].plot(fl["profile_r"], fl["profile"], "-", color=vv.C["blue"], lw=1, label="\\garnet{} S$_{128}$".replace("\\garnet{}", "GARNET"))
axs[2].plot(np.array(fl["positions"]) * pr[14]["rc"], fl["reference"], "ko", ms=4, mfc="none", label="LA-13511")
axs[2].set(xlabel="$r$ (cm)", ylabel="$\\phi(r)/\\phi(0)$", title="Problem 14: scalar flux")
axs[2].legend(fontsize=7)
R.save_fig(fig, "sphere")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
for c, col, lab in ((2, vv.C["red"], "6 corners (SCB in $z$)"), (1, vv.C["blue"], "3 corners (upwind caps)")):
    d = lad[c]
    axs[0].loglog([r["dz"] for r in d], [abs(r["k"] - 1) * pcm for r in d], "o-", color=col, label=lab)
dz = np.array([lad[2][0]["dz"], lad[2][-1]["dz"]])
axs[0].loglog(dz, 600 * (dz / dz[0]) ** 1, "k--", lw=0.7, label="slope 1")
axs[0].loglog(dz, 50 * (dz / dz[0]) ** 2, "k:", lw=0.8, label="slope 2")
axs[0].axhline(9, color="0.5", lw=0.6)
axs[0].text(dz[1] * 1.05, 10, "S$_{64}$ floor ~9 pcm", fontsize=6.5, color="0.4")
axs[0].set(xlabel="layer thickness $\\Delta z$ (cm)", ylabel="$|k-1|$ (pcm)", title="LA-13511 slab 2 along $z$")
axs[0].legend(fontsize=6.5)
for s, col in (("step", vv.C["blue"]), ("scb", vv.C["red"])):
    d = by[s]
    axs[1].loglog([r["h"] for r in d], [abs(r["k"] - kref) * pcm for r in d], "o-", color=col, label=s.upper()
                  if s == "scb" else s)
hh = np.array([by["scb"][-1]["h"], by["scb"][0]["h"]])
axs[1].loglog(hh, abs(by["scb"][-1]["k"] - kref) * pcm * (hh / hh[0]) ** 2, "k:", lw=0.8, label="slope 2")
axs[1].loglog(hh, abs(by["step"][-1]["k"] - kref) * pcm * (hh / hh[0]), "k--", lw=0.7, label="slope 1")
axs[1].set(xlabel="triangle side (cm)", ylabel="$|k-k_{\\rm ref}|$ (pcm)",
           title="In-plane: 12 cm vacuum tile (ref. SCB, 96 rows)")
axs[1].legend(fontsize=6.5)
R.save_fig(fig, "spatial")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
for grp, ax in (("Cartesian absorber $48^2$, outer", axs[0]), ("Cartesian $c=0.97$, power outers", axs[1])):
    for r in [r for r in ACC if r["group"] == grp]:
        kh = np.array(r["k_history"])
        if len(kh):
            ax.semilogy(np.arange(1, len(kh) + 1), np.maximum(np.abs(kh - r["k"]) * pcm, 1e-6), "-",
                        label=f"{r['label']} ({r['outers']} outers, {r['sweeps']} sweeps)")
    ax.set(xlabel="outer iteration", ylabel="$|k_n - k_{\\rm final}|$ (pcm)", title=grp.replace("$48^2$", "48$^2$"))
    ax.legend(fontsize=6.5)
R.save_fig(fig, "accel_history")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
sa = [d["sigma_a"] for d in cd]
for key, col, lab in (("k_diffusion", vv.C["blue"], "diffusion"), ("k_hybrid", vv.C["green"], "hybrid S$_N$/diffusion"),
                      ("k_sn", vv.C["red"], "S$_N$")):
    ax.plot(sa, [(1 / cd[0][key] - 1 / d[key]) * pcm for d in cd], "o-", color=col, label=lab)
ax.set(xlabel="drum $\\Sigma_a$ (cm$^{-1}$)", ylabel="worth vs $\\Sigma_a=0.05$ (pcm)",
       title="Cartesian drum worth")
ax.legend(fontsize=7)
R.save_fig(fig, "drum_worth")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
for c in cases:
    ps = [p for p in pert if p["case"] == c]
    ax.loglog([p["eps"] for p in ps], [p["rel_err"] for p in ps], "o-", label=c)
ee = np.array([1e-4, 1e-2])
ax.loglog(ee, 3 * ee, "k:", lw=0.8, label="slope 1")
ax.set(xlabel="perturbation size $\\epsilon$", ylabel="relative error of 1st-order $\\Delta(1/k)$",
       title="Adjoint-weighted perturbation, tri S$_N$")
ax.legend(fontsize=6.5)
R.save_fig(fig, "perturbation")
print("figures and tables written")
