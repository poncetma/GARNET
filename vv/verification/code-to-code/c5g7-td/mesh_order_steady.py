"""Why is the C5G7-TD spatial order below 2? Steady eigenvalue mesh ladder.

The TD0-2 transient converged at observed order 1.61-1.66 in power (1.81 for k0)
over s = 1, 2, 4 cells per pin (mesh_order.py). Two hypotheses:
  (a) pre-asymptotic: cells (1.26 / 0.63 / 0.315 cm) not small against the
      thermal diffusion length near rodded guide tubes; the order should then
      climb towards 2 on finer meshes;
  (b) corner singularities: every pin cell is a square of constant material,
      and where D jumps across a square's corner the exact flux is only
      H^(1+alpha), alpha < 1, which caps the order below 2 on any mesh.
Absorption/fission jumps alone do not cause (b).

Steady k-eigenvalue solves of the TD0-2 core (pin-cell homogenized, 7-group
diffusion, as in the transients), at s = 1, 2, 4, 8, 16:
  state "unrodded" (t = 0) and "rodded" (t = 1 s: bank 3 guide tubes at the
  TD0 rod share f = 0.10),
  variant "base" (benchmark data) and "uniformD" (every material's D_g replaced
  by the UO2 pin cell's D_g; removes every D jump, keeps all other data).
If the uniform-D ladder converges at order 2 while the base ladder does not,
the D-jump corners (b) are the cause; if both behave alike, (a).

Usage: python mesh_order_steady.py <variant> <s> [<s> ...]
       python mesh_order_steady.py analyze
Writes data/mesh_order_steady/<variant>_s<s>.json (k, outers, inners, time,
pin-level fission-rate map for both states).
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[2] / "common"))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver  # noqa: E402
from garnet.benchmarks import build_c5g7_td  # noqa: E402

CASE = "TD0-2"
STATES = {"unrodded": 0.0, "rodded": 1.0}
TOL = dict(tol_k=1e-11, tol_source=1e-9)
UO2 = 0  # material index of the UO2 pin cell


def materials(prob, t, variant):
    mats, mmap = prob.problem_at(t)
    if variant == "uniformD":
        d_ref = np.asarray(mats[UO2].diffusion).copy()
        mats = [dataclasses.replace(m, diffusion=d_ref.copy()) for m in mats]
    elif variant != "base":
        raise ValueError(variant)
    return mats, mmap


def pin_rates(prob, flux, mmap, mats):
    """Fission rate summed per pin cell (51 x 51), normalized to mean 1 over fuel pins."""
    phi = np.asarray(flux)[:, :, :, 0]                       # (G, nx, ny)
    nsf = np.stack([np.asarray(m.nu_sigma_f) for m in mats])  # (M, G)
    rate = np.einsum("gxy,xyg->xy", phi, nsf[mmap[:, :, 0]])
    s = prob.cells_per_pin
    n = rate.shape[0] // s
    pins = rate.reshape(n, s, n, s).sum(axis=(1, 3))
    fuel = pins > 0
    return pins / pins[fuel].mean()


def main():
    variant = sys.argv[1]
    out_dir = HERE / "data" / "mesh_order_steady"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in map(int, sys.argv[2:]):
        prob = build_c5g7_td(CASE, refine=s)
        rec = dict(provenance=vv.provenance(), case=CASE, variant=variant, cells_per_pin=s,
                   shape=list(prob.grid.shape), tol=TOL, states={})
        for name, t in STATES.items():
            mats, mmap = materials(prob, t, variant)
            t0 = time.perf_counter()
            res = DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu").solve(**TOL)
            sec = time.perf_counter() - t0
            pins = pin_rates(prob, res.flux, mmap, mats)
            rec["states"][name] = dict(k=float(res.k_eff), converged=bool(res.converged),
                                       outers=int(res.outer_iterations),
                                       inners=int(res.inner_iterations), seconds=sec,
                                       pins=pins.tolist())
            print(f"{variant:8s} s={s:2d} {name:8s} k={res.k_eff:.9f} outers={res.outer_iterations} "
                  f"inners={res.inner_iterations} {sec:.1f}s conv={res.converged}", flush=True)
        (out_dir / f"{variant}_s{s}.json").write_text(json.dumps(rec))



def analyze():
    """Observed orders from data/mesh_order_steady/*.json -> table + JSON summary."""
    d = HERE / "data" / "mesh_order_steady"
    summary = {}
    for variant in ("base", "uniformD"):
        recs = {}
        for f in d.glob(f"{variant}_s*.json"):
            r = json.loads(f.read_text())
            recs[r["cells_per_pin"]] = r
        S = sorted(recs)
        q = {}
        for s in S:
            st = recs[s]["states"]
            ku, kr = st["unrodded"]["k"], st["rodded"]["k"]
            q[s] = dict(k_unrodded=ku, k_rodded=kr, worth_pcm=1e5 * (1 / ku - 1 / kr),
                        pins_u=np.array(st["unrodded"]["pins"]), pins_r=np.array(st["rodded"]["pins"]))
        rows = []
        for a, b, c in zip(S, S[1:], S[2:]):
            row = dict(s=[a, b, c])
            for key in ("k_unrodded", "k_rodded", "worth_pcm"):
                d1, d2 = q[b][key] - q[a][key], q[c][key] - q[b][key]
                row[key] = dict(p=float(np.log2(d1 / d2)) if d1 * d2 > 0 else None,
                                diff1=float(d1), diff2=float(d2))
            for key in ("pins_u", "pins_r"):
                fuel = q[a][key] > 0
                d1 = np.abs(q[b][key] - q[a][key])[fuel].max()
                d2 = np.abs(q[c][key] - q[b][key])[fuel].max()
                row[key + "_max"] = dict(p=float(np.log2(d1 / d2)), diff1=float(d1), diff2=float(d2))
            rows.append(row)
        summary[variant] = dict(
            meshes=S, values={str(s): {k: v for k, v in q[s].items() if not k.startswith("pins")} for s in S},
            cost={str(s): {n: dict(seconds=recs[s]["states"][n]["seconds"], outers=recs[s]["states"][n]["outers"],
                                   inners=recs[s]["states"][n]["inners"]) for n in STATES} for s in S},
            orders=rows)
    (HERE / "data" / "mesh_order_steady_summary.json").write_text(json.dumps(summary, indent=1))
    # LaTeX table: per variant and mesh triple, observed orders; then the k / worth ladder.
    L = [r"\begin{tabular}{llrrrrr}", r"\hline",
         r"$D_g$ & $s$ triple & $k$ unrodded & $k$ rodded & worth & pins unrodded & pins rodded \\", r"\hline"]
    for v, lab in (("base", "benchmark"), ("uniformD", "uniform")):
        for r in summary[v]["orders"]:
            f = lambda x: "--" if x is None else f"{x:.2f}"
            L.append(f"{lab} & {'-'.join(map(str, r['s']))} & {f(r['k_unrodded']['p'])} & {f(r['k_rodded']['p'])} & "
                     f"{f(r['worth_pcm']['p'])} & {r['pins_u_max']['p']:.2f} & {r['pins_r_max']['p']:.2f} \\\\")
    L += [r"\hline", r"\end{tabular}"]
    (HERE / "tables" / "mesh_order_steady.tex").write_text("\n".join(L) + "\n")
    B = summary["base"]
    L = [r"\begin{tabular}{rrrrrr}", r"\hline",
         r"$s$ & cells & $k$ unrodded & $k$ rodded & worth (pcm) & time (s) \\", r"\hline"]
    for sm in B["meshes"]:
        x, c = B["values"][str(sm)], B["cost"][str(sm)]
        L.append(f"{sm} & ${51 * sm}^2$ & {x['k_unrodded']:.8f} & {x['k_rodded']:.8f} & {x['worth_pcm']:.2f} & "
                 f"{c['unrodded']['seconds'] + c['rodded']['seconds']:.0f} \\\\")
    L += [r"\hline", r"\end{tabular}"]
    (HERE / "tables" / "mesh_order_steady_ladder.tex").write_text("\n".join(L) + "\n")
    o = {v: summary[v]["orders"] for v in summary}
    mac = dict(mosPkFirst=f"{o['base'][0]['k_unrodded']['p']:.2f}", mosPkLast=f"{o['base'][-1]['k_unrodded']['p']:.2f}",
               mosPwFirst=f"{o['base'][0]['worth_pcm']['p']:.2f}", mosPwLast=f"{o['base'][-1]['worth_pcm']['p']:.2f}",
               mosPkUniLast=f"{o['uniformD'][-1]['k_unrodded']['p']:.2f}",
               mosHours=f"{sum(c[n]['seconds'] for v in summary for c in summary[v]['cost'].values() for n in STATES) / 3600:.1f}")
    (HERE / "tables" / "mesh_order_steady_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    for v, sm in summary.items():
        print(f"== {v}")
        for s in sm["meshes"]:
            x = sm["values"][str(s)]
            print(f"  s={s:2d} k_u={x['k_unrodded']:.8f} k_r={x['k_rodded']:.8f} worth={x['worth_pcm']:.3f} pcm")
        for r in sm["orders"]:
            print("  s=%s p: k_u %s k_r %s worth %s pins_u %.2f pins_r %.2f" % (
                r["s"], *[("%.2f" % r[k]["p"]) if r[k]["p"] is not None else "n/a"
                          for k in ("k_unrodded", "k_rodded", "worth_pcm")],
                r["pins_u_max"]["p"], r["pins_r_max"]["p"]))
    return summary


if __name__ == "__main__":
    analyze() if sys.argv[1] == "analyze" else main()
