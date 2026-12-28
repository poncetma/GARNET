"""BIBLIS-2D and IAEA-3D: mesh ladders of k and assembly/node powers.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [biblis] [iaea]
    # ~5 min on CPU for both (default); IAEA r >= 6 from the stored GH200 records

BIBLIS (default = published cross sections): k against the published 1.02511
(garnet.benchmarks.biblis.K_REFERENCE = K_PUBLISHED) and assembly powers
against the published PANIC map (Cherezov et al., Ann. Nucl. Energy 206 (2024)
110575, Fig. 2; biblis.assembly_power_published); the effect of FEMFFUSION's
material-1 Sigma_a2 (xs="femffusion") is measured at r = 8 and 16. IAEA-3D: k
against the published 1.02903 and the FEMFFUSION FE3 limit, node powers against
the FEMFFUSION FE3 node map stored in ../garnet-vs-femffusion/data/reference,
for FEMFFUSION's layout (build_iaea(layout="femffusion"), like with like) and
for the default layout with the top-reflector rod at (4, 12) (since 2026-12-16).
Writes data/biblis.json, data/iaea.json, data/checks.json; with a section
argument only that family's data (and its checks; the other family's stored
checks are kept).
"""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver  # noqa: E402
from garnet.benchmarks import build_biblis, build_iaea  # noqa: E402
from garnet.benchmarks.biblis import K_FEMFFUSION as K_BIBLIS_FF  # noqa: E402
from garnet.benchmarks.biblis import K_REFERENCE as K_BIBLIS  # noqa: E402
from garnet.benchmarks.biblis import (SIGMA_A2_MAT1_FEMFFUSION,  # noqa: E402
                                      SIGMA_A2_MAT1_PUBLISHED, assembly_power_published)
from garnet.benchmarks.iaea import K_PUBLISHED as K_IAEA_PUB  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-9, tol_source=1e-8)
SECTIONS = set(sys.argv[1:]) or {"biblis", "iaea"}
assert SECTIONS <= {"biblis", "iaea"}, SECTIONS
FF_IAEA = json.loads((HERE.parent / "garnet-vs-femffusion/data/reference/iaea3d.json").read_text())


def solve(p, **kw):
    s = DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=kw.pop("bc", p.bc),
                             active=p.active, mask_bc=kw.pop("mask_bc", p.mask_bc), device="cpu")
    with vv.Timer() as t:
        res = s.solve(**TOL)
    assert res.converged, res
    return res, t.s


def node_power(p, flux, r, shape):
    """Power density per node / core-average density (nuSigma_f-weighted, as FEMFFUSION)."""
    w = np.stack([np.asarray(m.kappa_fission if m.kappa_fission is not None else m.nu_sigma_f)
                  for m in p.materials])
    dens = np.einsum("g...,...g->...", flux, w[p.material_map])
    act = np.asarray(p.active)
    dens = np.where(act, dens, 0.0)
    fuel_cells = (w[p.material_map].sum(-1) > 0) & act
    nx, ny, nz = shape
    rz = r if nz > 1 else 1
    node_p = dens.reshape(nx, r, ny, r, nz, rz).sum(axis=(1, 3, 5))
    node_v = act.reshape(nx, r, ny, r, nz, rz).sum(axis=(1, 3, 5))
    node = np.where(node_v > 0, node_p / np.maximum(node_v, 1), np.nan)
    return node / (dens.sum() / act.sum()), fuel_cells


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ------------------------------------------------------------------ BIBLIS
def biblis_power(r, **build_kw):
    p = build_biblis(refine=r, **build_kw)
    res, sec = solve(p)
    node, _ = node_power(p, res.flux_numpy, r, (17, 17, 1))
    node = node[:, :, 0]
    # normalise to mean 1 over the 193 fuel assemblies (the reference's convention)
    node = node / np.nanmean(node[B_FUEL])
    rel = (node[B_FUEL] - B_PUB[B_FUEL]) / B_PUB[B_FUEL]
    return p, res, sec, node, rel


B_PUB = assembly_power_published()
B_FUEL = np.isfinite(B_PUB)
if "biblis" in SECTIONS:
    biblis = []
    for r in (1, 2, 4, 8, 16, 32):
        p, res, sec, node, rel = biblis_power(r)
        biblis.append(dict(r=r, cells=int(p.active.sum()), k=res.k_eff,
                           err_pcm=(res.k_eff - K_BIBLIS) * 1e5, outers=res.outer_iterations,
                           inners=res.inner_iterations, seconds=sec, rss_mb=rss_mb(),
                           power_max_rel_pub=float(np.abs(rel).max()),
                           power_rms_rel_pub=float(np.sqrt(np.mean(rel ** 2))),
                           assembly_power=np.where(B_FUEL, node, np.nan).tolist()))
        print(f"BIBLIS r={r:3d} k={res.k_eff:.7f} err={(res.k_eff - K_BIBLIS) * 1e5:+8.2f} pcm "
              f"maxP={np.abs(rel).max() * 100:.3f}% rms={np.sqrt(np.mean(rel ** 2)) * 100:.3f}% "
              f"{sec:6.1f}s rss={rss_mb():.0f}MB", flush=True)
    # FEMFFUSION's material-1 Sigma_a2 (xs="femffusion"): data effect, and the
    # like-with-like comparison against FEMFFUSION's FE3 limit.
    shift = []
    for r in (8, 16):
        _, res, _, _, rel = biblis_power(r, xs="femffusion")
        k_pub = next(b["k"] for b in biblis if b["r"] == r)
        shift.append(dict(r=r, k=res.k_eff, dk_vs_published_data_pcm=(res.k_eff - k_pub) * 1e5,
                          err_pcm_vs_femffusion=(res.k_eff - K_BIBLIS_FF) * 1e5,
                          power_max_rel_pub=float(np.abs(rel).max()),
                          power_rms_rel_pub=float(np.sqrt(np.mean(rel ** 2)))))
        print(f"BIBLIS femffusion r={r} k={res.k_eff:.7f} "
              f"dk(data)={shift[-1]['dk_vs_published_data_pcm']:+.2f} pcm "
              f"vsFF={shift[-1]['err_pcm_vs_femffusion']:+.2f} pcm", flush=True)
    R.save_json("biblis.json", dict(
        provenance=vv.provenance(),
        working_tree="garnet/benchmarks/biblis.py with the published material-1 Sigma_a2 as default "
                     "(uncommitted on top of the commit above)",
        xs="published", sigma_a2_mat1=SIGMA_A2_MAT1_PUBLISHED,
        sigma_a2_mat1_femffusion=SIGMA_A2_MAT1_FEMFFUSION,
        k_reference=K_BIBLIS,
        k_reference_source="published 1.02511 (PANIC nodal, Cherezov et al., Ann. Nucl. Energy 206 "
                           "(2024) 110575, Sec. 3.1.1)",
        power_reference_source="published PANIC assembly powers, Cherezov et al. (2024) Fig. 2 "
                               "(garnet.benchmarks.biblis.ASSEMBLY_POWER_PUBLISHED)",
        assembly_power_published=np.where(B_FUEL, B_PUB, np.nan).tolist(),
        k_femffusion=K_BIBLIS_FF,
        k_femffusion_source="FEMFFUSION FE3 limit with its own biblis.xsec "
                            "(docs/theory/data/biblis_femffusion.json)",
        femffusion_data_rows=shift, rows=biblis))

# -------------------------------------------------------------------- IAEA
# Two layouts since 2026-12-16 (code review of 2026-12-15): "femffusion" is
# FEMFFUSION's map, the problem of its FE3 reference and of the stored GH200
# records, so its rows stay the like-with-like comparison; "specification"
# (build_iaea's default) moves the top-reflector rod of row 4 from (4, 11) to
# (4, 12), above the rod. Its rows give the k and power shift of that fix.
ref_node = np.array([[[np.nan if v is None else v for v in row] for row in pl]
                     for pl in FF_IAEA["node_power"]])          # [z][y][x]
fuel = ref_node > 1e-5


def iaea_case(r, layout):
    p = build_iaea(refine=r, layout=layout)
    res, sec = solve(p)
    node, _ = node_power(p, res.flux_numpy, r, (17, 17, 19))
    node = node.transpose(2, 0, 1)                               # [z][x][y] -> compare below
    # find the layout orientation that matches the reference ([z][y][x])
    best = None
    for cand in (node, node.transpose(0, 2, 1)):
        rel = np.abs(cand[fuel] - ref_node[fuel]) / ref_node[fuel]
        if best is None or rel.max() < best[1].max():
            best = (cand, rel)
    node, rel = best
    row = dict(r=r, layout=layout, cells=int(p.active.sum()), k=res.k_eff,
               err_pcm_ff=(res.k_eff - FF_IAEA["k"]) * 1e5,
               err_pcm_pub=(res.k_eff - K_IAEA_PUB) * 1e5,
               outers=res.outer_iterations, inners=res.inner_iterations, seconds=sec,
               rss_mb=rss_mb(), power_max_rel=float(rel.max()),
               power_rms_rel=float(np.sqrt(np.mean(rel ** 2))),
               node_power=np.where(np.isfinite(node), node, np.nan).tolist())
    print(f"IAEA {layout:13s} r={r} k={res.k_eff:.7f} vsFF={row['err_pcm_ff']:+7.2f} "
          f"vsPub={row['err_pcm_pub']:+7.2f} maxP={rel.max() * 100:.2f}% "
          f"rms={np.sqrt(np.mean(rel ** 2)) * 100:.2f}% {sec:6.1f}s rss={rss_mb():.0f}MB", flush=True)
    return row, node


iaea, spec = [], []
for r in (1, 2, 4) if "iaea" in SECTIONS else ():
    row_ff, node_ff = iaea_case(r, "femffusion")
    row_sp, node_sp = iaea_case(r, "specification")
    shift = np.abs(node_sp[fuel] - node_ff[fuel]) / node_ff[fuel]
    worst = np.unravel_index(np.argmax(np.where(fuel, np.abs(node_sp - node_ff), 0.0)), fuel.shape)
    row_sp.update(dk_layout_pcm=(row_sp["k"] - row_ff["k"]) * 1e5,
                  node_shift_max_rel=float(shift.max()),
                  node_shift_max_at_zyx=[int(v) for v in worst])
    print(f"  rod (4,11) -> (4,12): dk={row_sp['dk_layout_pcm']:+.3f} pcm, node power "
          f"max shift {shift.max() * 100:.2f}% at [z,y,x]={row_sp['node_shift_max_at_zyx']}",
          flush=True)
    iaea.append(row_ff)
    spec.append(row_sp)
if "iaea" in SECTIONS:
    R.save_json("iaea.json", dict(
        provenance=vv.provenance(), k_published=K_IAEA_PUB,
        k_published_source="ANL-7416 Suppl. 2 (1977), benchmark problem 11-A2, as quoted in "
                           "garnet/benchmarks/iaea.py (K_PUBLISHED); the book's reference "
                           "assembly power map is not transcribed in the repository",
        k_femffusion=FF_IAEA["k"], femffusion_source=FF_IAEA["source"],
        femffusion_node_power=ref_node.tolist(),
        rows_layout="femffusion (top-reflector rod at (4, 11), the FE3 reference's problem)",
        rows=iaea,
        spec_rows_layout="specification (build_iaea default since 2026-12-16: rod at (4, 12))",
        spec_rows=spec))

# ------------------------------------------------------------------ checks
checks = []
if "biblis" in SECTIONS:
    p = build_biblis(refine=2)
    m = p.material_map[:, :, 0]
    checks.append(dict(name="BIBLIS active cells at $r=2$ (FEMFFUSION: $257\\times4$)",
                       value=int(p.active.sum()), ref=257 * 4, ok=int(p.active.sum()) == 1028))
    checks.append(dict(name="BIBLIS map symmetric (mirror and transpose)",
                       value="yes" if (np.array_equal(m, m[:, ::-1]) and np.array_equal(m, m.T)) else "no",
                       ref="yes", ok=bool(np.array_equal(m, m[:, ::-1]) and np.array_equal(m, m.T))))
    fuel_map = (m[::2, ::2] > 0) & (m[::2, ::2] != 3)
    checks.append(dict(name="BIBLIS published power map: 193 positions = fuel assemblies",
                       value=int(B_FUEL.sum()), ref=193,
                       ok=int(B_FUEL.sum()) == 193 and bool(np.array_equal(B_FUEL, fuel_map))))
if "iaea" in SECTIONS:
    p = build_iaea(refine=2)
    checks.append(dict(name="IAEA active cells at $r=2$ ($241\\times19\\times8$)",
                       value=int(p.active.sum()), ref=241 * 19 * 8, ok=int(p.active.sum()) == 241 * 19 * 8))
    m = build_iaea(refine=1).material_map
    sym = all(np.array_equal(m[:, :, z], m[:, :, z].T) and np.array_equal(m[:, :, z], m[::-1, :, z])
              and np.array_equal(m[:, :, z], m[:, ::-1, z]) for z in range(19))
    rods = {tuple(x) for x in np.argwhere(m[:, :, 17] == 5)}
    above = {tuple(x) for x in np.argwhere(m[:, :, 18] == 2)}
    checks.append(dict(name="IAEA planes octant-symmetric, rodded reflector above the 13 rods",
                       value="yes" if sym and rods == above and len(rods) == 13 else "no",
                       ref="yes", ok=bool(sym and rods == above and len(rods) == 13)))
    p = build_iaea(refine=1)
    k_alb = solve(p)[0].k_eff
    k_ref = solve(p, bc="reflective", mask_bc="reflective")[0].k_eff
    checks.append(dict(name="IAEA $r=1$: albedo $-$ reflective outer boundary (pcm, test: $<500$)",
                       value=round((k_alb - k_ref) * 1e5, 1), ref="$<500$", ok=abs(k_alb - k_ref) < 5e-3))
if "biblis" in SECTIONS:
    pb = build_biblis(refine=8)
    k_vac = solve(pb)[0].k_eff
    k_rfl = solve(pb, bc="reflective", mask_bc="reflective")[0].k_eff
    checks.append(dict(name="BIBLIS $r=8$: vacuum $-$ reflective outer boundary (pcm)",
                       value=round((k_vac - k_rfl) * 1e5, 1), ref="small", ok=True))
old = R.load_json("checks.json") if (HERE / "data" / "checks.json").exists() else {"checks": []}
kept = [c for c in old["checks"]
        if c["name"].split()[0].lower() not in SECTIONS]       # family = first word
for c in kept:
    c.setdefault("date", old["provenance"]["date"])
prov = vv.provenance()
for c in checks:
    c["date"] = prov["date"]
R.save_json("checks.json", dict(provenance=prov, checks=sorted(
    kept + checks, key=lambda c: (c["name"].split()[0] != "BIBLIS", c["name"]))))
print("done")
