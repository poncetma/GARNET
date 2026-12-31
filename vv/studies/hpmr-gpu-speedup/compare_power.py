"""Fission power of 2D/1D against 3-D S_N on the steady HP-MR.

    compare_power.py REFINE LAYERS DEVICE [--engine levels] [--only core] [--out DIR]

Three 2D/1D solves (no axial diffusion limit, the core's own limits, and 9 cm
everywhere) against one S_N solve on the same mesh. Limits of acceptance, set
before the first run (2D/1D matched S_N to 0.41 % RMS and 1.5 % at most on the
former core, which has no air):

    k                                       200 pcm
    power per triangle, summed over z       0.5 % RMS, 1.5 % at most
    power per assembly                      1.0 % at most
    power per layer                         1.5 % at most

Writes data/power/rREFINE-zLAYERS.json. The exit code is that of the solves,
not of the comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import run_cases as rc
from garnet import TriSN2D1DSolver, TriSNTransportSolver
from garnet.backend import asnumpy
from garnet.benchmarks.hpmr import PITCH, hpmr_axial_diffusion_limit
from garnet.hexraster import cell_sites
from garnet.power import power_density

LIMITS = dict(k_pcm=200.0, triangle_rms=0.5, triangle_max=1.5, assembly_max=1.0, layer_max=1.5)


def shapes(p, flux):
    """Power by triangle (summed over z), assembly and layer, each of mean 1
    over the entries with power."""
    q = power_density(asnumpy(flux).reshape(-1, *p.grid.shape), p.materials, p.material_map,
                      total_power=1.0, cell_volume=1.0, mix_material=p.mix_material,
                      mix_weight=p.mix_weight, active=p.active)
    R, C = cell_sites(p.raster, PITCH)
    plane = q.sum(axis=-1)
    fuel = plane > 0
    _, site = np.unique(np.stack([R[fuel], C[fuel]]), axis=1, return_inverse=True)
    out = dict(triangle=plane[fuel], assembly=np.bincount(site.ravel(), plane[fuel]),
               layer=q.reshape(-1, q.shape[-1]).sum(axis=0))
    return {name: x[x > 0] / x[x > 0].mean() for name, x in out.items()}


def compare(a, b):
    """Differences of the shapes ``a`` from ``b`` in %."""
    out = {}
    for name in b:
        d = 100.0 * (a[name] / b[name] - 1.0)
        out[f"{name}_rms"], out[f"{name}_max"] = float(np.sqrt((d ** 2).mean())), float(abs(d).max())
    out["layer_shape"] = (100.0 * (a["layer"] / b["layer"] - 1.0)).tolist()
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("refine", type=int)
    a.add_argument("nz", type=int)
    a.add_argument("device", choices=("cpu", "gpu"))
    a.add_argument("--engine")
    a.add_argument("--only", choices=("none", "core", "9 cm"), help="this 2D/1D solve alone")
    a.add_argument("--azi", type=int, default=rc.ANGLES["n_azi"])
    a.add_argument("--out", type=Path, default=rc.HERE / "data" / "power")
    o = a.parse_args()
    p, _ = rc.build("diffusion", o.refine, o.nz, "cpu")
    core = (p.grid, p.materials, p.material_map)
    kw = dict(rc.ANGLES, n_azi=o.azi, active=p.active, mix_material=p.mix_material,
              mix_weight=p.mix_weight, device=o.device, engine=o.engine)
    sn = TriSNTransportSolver(*core, **kw).solve(verbose=True, **rc.TOL)
    print("S_N", sn, flush=True)
    reference = shapes(p, sn.flux)
    rows, converged = {}, sn.converged
    for name, limit in (("none", None), ("core", hpmr_axial_diffusion_limit(p)), ("9 cm", 9.0)):
        if o.only not in (None, name):
            continue
        r = TriSN2D1DSolver(*core, axial_solver="sp3", axial_discretization="nodal",
                            axial_diffusion_limit=limit, **kw).solve(verbose=True, **rc.TOL)
        row = dict(k=float(r.k_eff), k_pcm=1e5 * float(r.k_eff - sn.k_eff),
                   **compare(shapes(p, r.flux), reference))
        row["accepted"] = all(abs(row[key]) <= limit for key, limit in LIMITS.items())
        rows[name], converged = row, converged and r.converged
        print(name, {k: v if isinstance(v, bool) else round(v, 3) for k, v in row.items()
                     if k != "layer_shape"}, flush=True)
    o.out.mkdir(parents=True, exist_ok=True)
    (o.out / f"r{o.refine}-z{o.nz}.json").write_text(json.dumps(
        dict(refine=o.refine, nz=o.nz, n_azi=o.azi, k_sn=float(sn.k_eff), limits=LIMITS, rows=rows,
             converged=bool(converged), provenance=rc.vv.provenance()), indent=1) + "\n")
    return 0 if converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
