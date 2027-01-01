"""Tables, numbers and the figure of the study of the HP-MR's central channel, from data/*.json.

    python make_figures.py

steady.json    one row per steady solve (method, mesh, drum angle): k, times, iterations, power by assembly and layer
currents.json  S_N partial currents on the channel's surface by group and layer, per 1000 fission neutrons
moments.json   SP_N and SDP_N, air and free flight: k, times, iterations
transients.json, arc.json   transients and the core meshed along its drums
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "common"), str(HERE.parents[2])]
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

from garnet.benchmarks import hpmr_problem  # noqa: E402

R = vv.Report(__file__)
steady = {(r["method"], r["refine"], r["angle"]): r for r in json.loads((HERE / "data/steady.json").read_text())}
currents = json.loads((HERE / "data/currents.json").read_text())
NAME = {"air": "air, limited $D$", "streaming": "free flight", "closed": "closed", "sn": "S$_N$"}
PUBLISHED = (("Serpent (published)", 0.935949, 1.041300), ("Griffin, DFEM-S$_N$ (published)", 0.940171, 1.044869))


def comma(x):
    return f"{x:,.0f}".replace(",", "{,}")


def worth(m, refine):
    return 1e5 * (1 / steady[m, refine, 0.0]["k"] - 1 / steady[m, refine, 180.0]["k"])


def current(refine, layers, angle, directions="2x12"):
    return next(c for c in currents if (c["refine"], c["layers"], c["angle"], c["directions"]) == (refine, layers, angle, directions))


# ------------------------------------------------------------------ accuracy at refine 8
sn_loss = {a: np.subtract(current(*where)["jout"], current(*where)["jin"]).sum()
           for a, where in {(8, 0.0): (8, 40, 0.0), (4, 0.0): (4, 20, 0.0), (4, 90.0): (4, 20, 90.0), (4, 180.0): (4, 20, 180.0)}.items()}
rows = []
for m in ("sn", "air", "streaming", "closed"):
    cells = [NAME[m]]
    for a in (0.0, 180.0):
        d, s = steady[m, 8, a], steady["sn", 8, a]
        cells.append(f"{d['k']:.5f}" if m == "sn" else vv.sf(1e5 * (d["k"] - s["k"]), 0))
    cells.append(comma(worth(m, 8)))
    for a in (0.0, 180.0):
        e = 100 * (np.array(steady[m, 8, a]["assembly"]) / steady["sn", 8, a]["assembly"] - 1)
        cells.append("--" if m == "sn" else f"{np.abs(e).max():.1f}")
    cells.append(f"{sn_loss[8, 0.0]:.1f}" if m == "sn" else f"{sum(steady[m, 8, 0.0]['loss']):.1f}")
    rows.append(cells)
for name, k0, k180 in PUBLISHED:
    rows.append([name, f"{k0:.5f}", f"{k180:.5f}", comma(1e5 * (1 / k0 - 1 / k180)), "--", "--", "--"])
R.table("accuracy.tex", "|l|r|r|r|r|r|r|",
        ["channel", "$k$, drums in", "$k$, drums out", "worth (pcm)", "assembly, in (\\%)", "assembly, out (\\%)", "loss, in"], rows)

rows = []
for a in (0.0, 90.0, 180.0):
    rows.append([f"{a:g}", f"{sn_loss[4, a]:.2f}"] + [f"{sum(steady[m, 4, a]['loss']):.2f}" for m in ("air", "streaming")]
                + [f"{steady['sn', 4, a]['k']:.5f}"] + [vv.sf(1e5 * (steady[m, 4, a]["k"] - steady["sn", 4, a]["k"]), 0) for m in ("air", "streaming")])
R.table("angles.tex", "|r|r|r|r|r|r|r|", ["angle (deg)", "loss, S$_N$", "air", "free flight", "$k$, S$_N$", "air (pcm)", "free flight (pcm)"], rows)

# ------------------------------------------------------------------ speed
rows, gains = [], []
for refine, layers in ((4, 20), (8, 40), (12, 60)):
    a, s = steady["air", refine, 0.0], steady["streaming", refine, 0.0]
    gains.append(np.mean(a["seconds"]) / np.mean(s["seconds"]))
    rows.append([refine, layers, f"{np.mean(a['seconds']):.1f}", f"{np.mean(s['seconds']):.1f}", f"{gains[-1]:.1f}",
                 comma(a["inners"]), comma(s["inners"])])
R.table("speed.tex", "|r|r|r|r|r|r|r|",
        ["refine", "layers", "air (s)", "free flight (s)", "faster by", "inners, air", "inners, free flight"], rows)

# ------------------------------------------------------------------ the S_N albedo and what free flight predicts
rows = []
for c in currents:
    o, i = np.array(c["jout"]), np.array(c["jin"])
    rows.append([c["refine"], c["layers"], f"{c['angle']:g}", c["directions"].replace("x", r"$\times$"), f"{i.sum() / o.sum():.4f}",
                 f"{(i / o).max():.2f}", f"{(i / o).min():.2f}"])
R.table("albedo.tex", "|r|r|r|r|r|r|r|", ["refine", "layers", "angle (deg)", "directions", "$J^-/J^+$, total", "largest", "smallest"], rows)

base = current(4, 20, 0.0)
o, i = np.array(base["jout"]), np.array(base["jin"])
cavity = hpmr_problem(4, 20, 0.0, central="streaming").cavity
edges = len(cavity.ends)
predicted = np.array([(cavity.exchange(g) @ np.tile(o[g] / edges, edges)).reshape(edges, -1).sum(0) for g in range(len(o))])
z = (np.arange(20) + 0.5) * 10.0
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharex=True, layout="constrained")
for ax, g in zip(axes, (0, 5, 10)):
    ax.plot(z, i[g] / o[g], "o", ms=5, color="#008a17", label="S$_N$")
    ax.plot(z, predicted[g] / o[g], "-", lw=1.5, color="#2a78d6", label="view factors, absorption")
    ax.axhline(1.0, color="0.6", lw=0.7)
    ax.set(title=f"group {g + 1}" + {0: " (fast)", 10: " (thermal)"}.get(g, ""), xlabel="height (cm)")
axes[0].set_ylabel("$J^-/J^+$ at the wall")
axes[0].legend(fontsize=8)
R.save_fig(fig, "albedo")

middle = slice(3, 17)
R.number("gainLow", f"{min(gains):.1f}")
R.number("gainHigh", f"{max(gains):.1f}")
R.number("innersShare", f"{100 * steady['streaming', 8, 0.0]['inners'] / steady['air', 8, 0.0]['inners']:.0f}")
R.number("albedoSn", f"{i.sum() / o.sum():.4f}")
R.number("albedoView", f"{predicted.sum() / o.sum():.4f}")
R.number("albedoMiddle", f"{100 * np.abs(predicted / i - 1)[:, middle].max():.1f}")
R.number("albedoEnds", f"{100 * np.abs(predicted / i - 1).max():.0f}")
R.number("albedoLargest", f"{(i / o).max():.1f}")

# ------------------------------------------------------------------ transients and the arc mesh, once they are there
rows, path = [], HERE / "data/transients.json"
if path.exists():
    for t in json.loads(path.read_text()):
        rows.append([t["case"], *(comma(t[c]["seconds"]) for c in ("air", "streaming")),
                     f"{t['air']['seconds'] / t['streaming']['seconds']:.1f}", *(comma(t[c]["inners"]) for c in ("air", "streaming")),
                     f"{t['difference']:.2f}"])
R.table("transients.tex", "|l|r|r|r|r|r|r|",
        ["transient", "air (s)", "free flight (s)", "faster by", "inners, air", "inners, free flight", "power (\\%)"],
        rows or [["runs not finished", *["--"] * 6]])
rows, path = [], HERE / "data/arc.json"
if path.exists():
    d = json.loads(path.read_text())
    for case, label in (("steady 0", "steady, drums in"), ("steady 90", "steady, 90$^\\circ$"), ("transient", "transient, 1.5 s")):
        a, s = d["air"][case], d["streaming"][case]
        sec = [float(np.mean(x["seconds"])) for x in (a, s)]
        off = (vv.sf(1e5 * (s["k"] - a["k"]), 0) + " pcm" if "k" in a else
               f"{100 * np.abs(np.array(s['power']) / a['power'] - 1).max():.2f} \\%")
        rows.append([label, *(f"{x:.1f}" for x in sec), f"{sec[0] / sec[1]:.1f}", comma(a["inners"]), comma(s["inners"]), off])
R.table("arc.tex", "|l|r|r|r|r|r|r|",
        ["case", "air (s)", "free flight (s)", "faster by", "inners, air", "inners, free flight", "difference"],
        rows or [["runs not finished", *["--"] * 6]])
for name, table in (("transient", "transients.json"), ("arc", "arc.json")):
    if (HERE / "data" / table).exists():
        d = json.loads((HERE / "data" / table).read_text())
        pairs = ([(t["air"]["seconds"], t["streaming"]["seconds"]) for t in d] if name == "transient" else
                 [tuple(np.mean(d[c][case]["seconds"]) for c in ("air", "streaming")) for case in ("steady 0", "steady 90", "transient")])
        factor = [x / y for x, y in pairs]
        R.number(name + "Low", f"{min(factor):.1f}")
        R.number(name + "High", f"{max(factor):.1f}")
# ------------------------------------------------------------------ SP_N and SDP_N
moments = {(r["method"], r["refine"], r["central"], r["angle"]): r
           for r in json.loads((HERE / "data/moments.json").read_text())}
assert all(r["converged"] for r in moments.values())
rows, gains = [], []
for m, label in (("sp3", "SP3"), ("sp5", "SP5"), ("sdp1", "SDP1"), ("sdp2", "SDP2")):
    for refine in (4, 8):
        a, s = (moments[m, refine, c, 0.0] for c in ("air", "streaming"))
        gains.append(np.mean(a["seconds"]) / np.mean(s["seconds"]))
        row = [label, refine, f"{np.mean(a['seconds']):.1f}", f"{np.mean(s['seconds']):.1f}", f"{gains[-1]:.1f}"]
        for angle in (0.0, 180.0):
            row.append(" / ".join(vv.sf(1e5 * (moments[m, refine, c, angle]["k"] - steady["sn", refine, angle]["k"]), 0)
                                  for c in ("air", "streaming")))
        row.append(" / ".join(comma(1e5 * (1 / moments[m, refine, c, 0.0]["k"] - 1 / moments[m, refine, c, 180.0]["k"]))
                              for c in ("air", "streaming")))
        rows.append(row)
R.table("moments.tex", "|l|r|r|r|r|r|r|r|",
        ["method", "refine", "air (s)", "free flight (s)", "faster by", "$k$, drums in (pcm)", "$k$, drums out (pcm)",
         "worth (pcm)"], rows)
R.number("momentsLow", f"{min(gains):.1f}")
R.number("momentsHigh", f"{max(gains):.1f}")
R.write_numbers()
print("tables, numbers and figure written")
