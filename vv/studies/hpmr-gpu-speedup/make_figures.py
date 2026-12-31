"""Tables and figures of the HP-MR GPU study, from data/runs/*.json.

    python make_figures.py [--runs DIR]

Times are means over the solves of a case, in one file or in several (DIR is
searched with its subfolders). Stops when a CPU/GPU pair in float64 differs in k
by more than the solves' tolerance of 1e-7, or when a run did not converge.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import vvtools as vv  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from vvtools import plt  # noqa: E402

K_LIMIT = 1e-7            # tol_k of the solves
# method: label, colour, marker (colours: a checked colour-blind-safe order)
METHODS = {
    "diffusion": ("diffusion", "#257de0", "o"), "sp3": (r"SP$_3$", "#f47230", "s"),
    "sp5": (r"SP$_5$", "#00b894", "^"), "sdp1": (r"SDP$_1$", "#f2a600", "D"),
    "sdp2": (r"SDP$_2$", "#ee7fac", "v"), "sn": (r"S$_N$", "#008a17", "P"),
    "2d1d": ("2D/1D", "#6a4ce2", "X")}


def load(folder):
    """({(method, refine, nz, device, dtype): row}, repeated solves joined,
    ``seconds`` their mean;
    [the rows with another number of polar angles],
    [2D/1D rows with another axial limit than the core's own])."""
    rows, polar, limited = {}, [], []
    for path in sorted(Path(folder).rglob("*.json")):
        d = json.loads(path.read_text())
        if not d["converged"]:
            raise SystemExit(f"{path.name}: not converged")
        d["seconds"] = float(np.mean(d["seconds_all"]))
        if d["axial_limit"] not in (None, "core"):
            limited.append(d)
            continue
        if d["polar"] not in (0, 2):
            polar.append(d)
            continue
        key = tuple(d[k] for k in ("method", "refine", "nz", "device", "dtype"))
        if key in rows:
            if d["engine"] != rows[key]["engine"]:
                raise SystemExit(f"{path.name}: another engine than the case's other runs")
            d["seconds_all"] = rows[key]["seconds_all"] + d["seconds_all"]
            d["seconds"] = float(np.mean(d["seconds_all"]))
        rows[key] = d
    return rows, polar, limited


def meshes(rows):
    """(method, refine, nz) in the order of METHODS, coarse to fine."""
    order = list(METHODS)
    return sorted({k[:3] for k in rows}, key=lambda c: (order.index(c[0]), c[1], c[2]))


def pairs(rows):
    """[(case, cpu row, gpu row)] in float64, k checked."""
    out = []
    for case in meshes(rows):
        cpu, gpu = (rows.get((*case, device, "float64")) for device in ("cpu", "gpu"))
        if cpu and gpu:
            if abs(cpu["k"] - gpu["k"]) > K_LIMIT:
                raise SystemExit(f"{case}: k differs by {gpu['k'] - cpu['k']:.1e} between CPU and GPU")
            out.append((case, cpu, gpu))
    return out


def main_mesh(case):
    """The meshes refined in all directions together (5 layers per refine);
    the others refine the layers alone."""
    return case[2] == 5 * case[1]


def seconds(row):
    """Mean solve time; a dagger marks fewer than three solves."""
    t = row["seconds"]
    text = f"{t:.0f}" if t >= 100 else f"{t:.1f}"
    return text + (r"$^\dagger$" if len(row["seconds_all"]) < 3 else "")


def lines(ax, series, ylabel):
    """One labelled line per method against the number of cells."""
    for method, points in series.items():
        label, colour, marker = METHODS[method]
        ax.plot(*zip(*sorted(points)), color=colour, marker=marker, ms=6, lw=1.5, label=label,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.set(xscale="log", yscale="log", xlabel="prisms", ylabel=ylabel)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--runs", type=Path, default=HERE / "data" / "runs")
    a.add_argument("--power", type=Path, default=HERE / "data" / "power")
    o = a.parse_args()
    rows, polar, limited = load(o.runs)
    R = vv.Report(__file__)
    both = pairs(rows)

    def by_method(items):
        out = {}
        for method, x, y in items:
            out.setdefault(method, []).append((x, y))
        return {m: out[m] for m in METHODS if m in out}

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), sharex=True, sharey=True, layout="constrained")
    for ax, device, title in zip(axes, ("cpu", "gpu"), ("one CPU core", "GH200")):
        lines(ax, by_method([(k[0], r["cells"], r["seconds"]) for k, r in rows.items()
                             if k[3] == device and k[4] == "float64" and main_mesh(k)]), "solve time (s)")
        ax.set_title(title)
    axes[1].set_ylabel("")
    handles = {h.get_label(): h for ax in axes for h in ax.get_lines()}
    names = [m[0] for m in METHODS.values() if m[0] in handles]
    fig.legend([handles[n] for n in names], names, loc="outside lower center", ncols=len(names))
    R.save_fig(fig, "solve_time")

    fig, ax = plt.subplots(figsize=(4.4, 3.2), layout="constrained")
    lines(ax, by_method([(c[0], cpu["cells"], cpu["seconds"] / gpu["seconds"])
                         for c, cpu, gpu in both if main_mesh(c)]), "CPU time / GPU time")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:.0f}")
    ax.yaxis.set_minor_formatter(NullFormatter())
    fig.legend(loc="outside right center")
    R.save_fig(fig, "speedup")

    table = []
    for case, cpu, gpu in both:
        table.append([METHODS[case[0]][0], case[1], case[2], f"{cpu['cells']:,}", f"{gpu['k']:.7f}",
                      vv.sf(1e5 * (gpu["k"] - cpu["k"]), 4), gpu["outers"],
                      f"{gpu['inners'] or gpu['sweeps']:,}", seconds(cpu), seconds(gpu),
                      f"{cpu['seconds'] / gpu['seconds']:.0f}"])
    R.table("speedup.tex", "|l|r|r|r|r|r|r|r|r|r|r|",
            ["method", "refine", "layers", "prisms", "$k$", "GPU $-$ CPU (pcm)", "outers",
             "inners or sweeps", "CPU (s)", "GPU (s)", "speed-up"], table)

    table = []
    for case in meshes(rows):
        d = rows.get((*case, "gpu", "float64"))
        if d and main_mesh(case):
            finest = [c for c in meshes(rows) if c[0] == case[0] and main_mesh(c)
                      and (*c, "gpu", "float64") in rows][-1]
            own = 1e5 * (d["k"] - rows[(*finest, "gpu", "float64")]["k"])
            sn = rows.get(("sn", *case[1:], "gpu", "float64"))
            to_sn = "reference" if case[0] == "sn" else vv.sf(1e5 * (d["k"] - sn["k"]), 0) if sn else "--"
            table.append([METHODS[case[0]][0], case[1], case[2], f"{d['cells']:,}", f"{d['k']:.5f}", to_sn,
                          "finest" if case == finest else vv.sf(own, 0), seconds(d), f"{d['gpu_gb']:.1f}"])
    R.table("accuracy.tex", "|l|r|r|r|r|r|r|r|r|",
            ["method", "refine", "layers", "prisms", "$k$", "$-$ S$_N$ (pcm)",
             "$-$ own finest (pcm)", "GPU (s)", "GPU memory (GB)"], table)

    gains32, shifts32 = [], []
    table = []
    for case in meshes(rows):
        single, double = (rows.get((*case, "gpu", t)) for t in ("float32", "float64"))
        if single and double:
            table.append([METHODS[case[0]][0], case[1], case[2],
                          vv.sf(1e5 * (single["k"] - double["k"]), 2),
                          f"{single['outers']} / {double['outers']}",
                          f"{single['inners']:,} / {double['inners']:,}", seconds(single),
                          seconds(double), f"{double['seconds'] / single['seconds']:.2f}",
                          f"{single['gpu_gb']:.1f} / {double['gpu_gb']:.1f}"])
            gains32.append(double["seconds"] / single["seconds"])
            shifts32.append(abs(1e5 * (single["k"] - double["k"])))
    if gains32:
        R.number("floatGain", f"{max(gains32):.1f}")
        R.number("floatShift", f"{max(shifts32):.0f}")
    R.table("float32.tex", "|l|r|r|r|r|r|r|r|r|r|",
            ["method", "refine", "layers", "float32 $-$ float64 (pcm)", "outers", "inners",
             "float32 (s)", "float64 (s)", "gain", "GPU memory (GB)"], table)

    # cost per iteration on shared nodes against one case per node (data/own_node.json)
    def cost(d):
        return d["seconds"] / (d["inners"] or d["sweeps"])
    table, slower = [], []
    for d in json.loads((HERE / "data" / "own_node.json").read_text()):
        shared = rows.get((d["method"], d["refine"], d["nz"], "cpu", "float64"))
        if shared and shared["seconds"] != d["seconds"]:
            slower.append(cost(shared) / cost(d))
            table.append([METHODS[d["method"]][0], d["refine"], seconds(shared), f"{1e3 * cost(shared):.1f}",
                          f"{1e3 * cost(d):.1f}", f"{slower[-1]:.2f}"])
    table.sort(key=lambda r: ([m[0] for m in METHODS.values()].index(r[0]), r[1]))
    R.table("own_node.tex", "|l|r|r|r|r|r|",
            ["method", "refine", "CPU (s)", "ms per iteration", "own node", "ratio"], table)
    if slower:
        R.number("sharedSlower", f"{np.mean(slower):.1f}")

    # more polar angles
    table = []
    for d in sorted(polar, key=lambda d: (d["method"], d["refine"], d["nz"], d["polar"])):
        two = rows.get((d["method"], d["refine"], d["nz"], d["device"], d["dtype"]))
        if two:
            table.append([METHODS[d["method"]][0], d["refine"], d["nz"], d["polar"], f"{d['k']:.5f}",
                          vv.sf(1e5 * (d["k"] - two["k"]), 0), seconds(d)])
    R.table("polar.tex", "|l|r|r|r|r|r|r|",
            ["method", "refine", "layers", "polar angles", "$k$", "$-$ two angles (pcm)", "GPU (s)"],
            table)

    # k against the mesh with and without the axial limit (one-off runs, data/convergence.json)
    k = json.loads((HERE / "data" / "convergence.json").read_text())["k"]
    refines = (4, 8, 12, 16, 20)
    R.table("convergence.tex", "|l|" + "r|" * len(refines), ["$k$", *(f"refine {r}" for r in refines)],
            [[label, *(f"{k[name][str(r)]:.4f}" if str(r) in k[name] else "--" for r in refines)]
             for label, name in ((r"S$_N$ (20 layers)", "sn none 20"),
                                 ("diffusion, with the limit", "diffusion core 40"),
                                 ("diffusion, no limit", "diffusion none 40"),
                                 (r"SP$_3$, with the limit", "sp3 core 40"),
                                 (r"SP$_3$, no limit", "sp3 none 40"))])

    # 2D/1D with other limits of the axial diffusion coefficient
    table = []
    for d in sorted(limited, key=lambda d: (d["refine"], d["nz"], d["axial_limit"] != "none",
                                            d["axial_limit"] == "none" or -float(d["axial_limit"]))):
        case = (d["refine"], d["nz"], d["device"], d["dtype"])
        sn, own = (rows.get((method, *case)) for method in ("sn", "2d1d"))
        if sn and own:
            table.append([d["refine"], d["nz"], d["axial_limit"], vv.sf(1e5 * (d["k"] - sn["k"]), 0),
                          vv.sf(1e5 * (own["k"] - sn["k"]), 0), seconds(d)])
    R.table("limit.tex", "|r|r|r|r|r|r|",
            ["refine", "layers", "limit everywhere (cm)", "2D/1D $-$ S$_N$ (pcm)",
             "with the core's limits (pcm)", "GPU (s)"], table)

    # fission power of 2D/1D against S_N (compare_power.py)
    table = []
    label = {"none": "none", "core": "central cell, gaps", "9 cm": "9 cm everywhere"}
    cases = [json.loads(p.read_text()) for p in o.power.glob("*.json")]
    for d in sorted(cases, key=lambda d: (d["refine"], d["nz"])):
        for name, r in d["rows"].items():
            table.append([d["refine"], d["nz"], label[name], vv.sf(r["k_pcm"], 0),
                          *(vv.f(r[key], 2) for key in ("assembly_max", "triangle_rms", "triangle_max",
                                                        "layer_max"))])
    R.table("power.tex", "|r|r|l|r|r|r|r|r|",
            ["refine", "layers", "axial limit", "$k$ (pcm)", r"assembly, max (\%)",
             r"triangle, RMS (\%)", r"triangle, max (\%)", r"layer, max (\%)"], table)

    # layers alone refined, at one in-plane mesh
    table = []
    for method in METHODS:
        for refine in sorted({c[1] for c in meshes(rows) if c[0] == method}):
            column = [(c[2], rows[(*c, "gpu", "float64")]) for c in meshes(rows)
                      if c[:2] == (method, refine) and (*c, "gpu", "float64") in rows]
            for i, (nz, d) in enumerate(column if len(column) > 1 else ()):
                step = "" if i == 0 else vv.sf(1e5 * (d["k"] - column[i - 1][1]["k"]), 0)
                table.append([METHODS[method][0], refine, nz, vv.f(d["layer_cm"], 1),
                              f"{d['k']:.5f}", step, seconds(d)])
    R.table("layers.tex", "|l|r|r|r|r|r|r|",
            ["method", "refine", "layers", "thickness (cm)", "$k$", "change (pcm)", "GPU (s)"], table)

    if both:
        gains = {c: cpu["seconds"] / gpu["seconds"] for c, cpu, gpu in both}
        low, high = min(gains, key=gains.get), max(gains, key=gains.get)
        R.number("gainLow", f"{gains[low]:.0f}")
        R.number("gainLowMethod", METHODS[low[0]][0])
        R.number("gainHigh", f"{gains[high]:.0f}")
        R.number("gainHighMethod", METHODS[high[0]][0])
        R.number("largestKDifference", vv.e(max(abs(g["k"] - c["k"]) for _, c, g in both)))
        for name, i in (("cpuSpread", 1), ("gpuSpread", 2)):
            spread = [np.ptp(p[i]["seconds_all"]) / p[i]["seconds"] for p in both
                      if len(p[i]["seconds_all"]) > 1]
            R.number(name, f"{100 * max(spread, default=0.0):.0f}")
    days = sorted(r["provenance"]["date"][:10] for r in rows.values())
    R.number("runDates", f"Run {days[0]} to {days[-1]}" if days[0] != days[-1] else f"Run {days[0]}")
    R.write_numbers()


if __name__ == "__main__":
    main()
