"""C5G7 3D extension, volume-homogenized pin cells, with GARNET's Cartesian 2D/1D.

    python tools/bench_c5g7_3d.py [key=value ...]

Keys (defaults): config=unrodded (unrodded, rodded-A, rodded-B) cpp=2 dz=3.57
axial=sp3 disc=nodal npol=4 naz=64 coarse=max(cpp,2) device=gpu tol_k=1e-7
tol_source=1e-6 max_outer=200 extra= out=bench_c5g7_out.

The problem is :func:`garnet.benchmarks.c5g7.build_c5g7_3d` (full core,
unfolded from the quarter: the Cartesian planes have vacuum sides only),
solved by :class:`garnet.cart_2d1d.CartSN2D1DSolver` (diamond-difference S_N
planes, isotropic axial leakage, nodal diffusion or SP3 axially, Wielandt
CMFD on ``coarse`` x ``coarse`` cell blocks -- one pin cell by default, as
MPACT's CMFD, and 2 x 2 pins at cpp=1). ``cpp`` cells per pin side, ``dz`` layer height (MPACT's
axial mesh is 3.57 cm), ``npol`` polar angles per half-space and ``naz``
azimuths over 2 pi (4 x 64 = MPACT's 4 polar, 16 azimuths per octant).
``extra``: comma-separated ``key:value`` solver keywords.

Writes ``<tag>.json`` (k, dk against the Shift reference of the homogenized
problem and MPACT's published dk for the same closure, Stimpson et al., NSE
185(2) (2017), Tables VIII-X; outers, inners, component times, peak memory)
and ``<tag>.npz`` (the 34 x 34 x 3 quarter-core pin fission rates).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

#: MPACT (Stimpson et al. 2017), homogenized pins: dk (pcm) vs Shift,
#: RMS / max pin-power error (%), outers, minutes on 648 Titan processors.
MPACT_HOM = {
    "unrodded": {"NEM": (-127, 0.22, 0.63, 8, 5.39), "NEM-SP3": (-66, 0.20, 0.82, 7, 4.93),
                 "SN ISO": (-63, 0.22, 0.93, 13, 7.82), "SN MOM-2": (4, 0.04, 0.14, 13, 14.17)},
    "rodded-A": {"NEM": (-148, 0.48, 1.92, 7, 4.99), "NEM-SP3": (-80, 0.29, 1.29, 6, 4.49),
                 "SN ISO": (-80, 0.30, 1.44, 6, 4.57), "SN MOM-2": (2, 0.09, 0.41, 12, 13.21)},
    "rodded-B": {"NEM": (-227, 1.34, 6.25, 7, 5.03), "NEM-SP3": (-108, 0.47, 2.24, 8, 5.45),
                 "SN ISO": (-108, 0.49, 2.37, 7, 4.89), "SN MOM-2": (-4, 0.15, 0.72, 10, 11.26)},
}


def _opts(argv):
    o = dict(config="unrodded", cpp="2", dz="3.57", axial="sp3", disc="nodal", npol="4",
             naz="64", coarse="", device="gpu", tol_k="1e-7", tol_source="1e-6",
             max_outer="200", extra="", out="bench_c5g7_out")
    for a in argv:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown key {k!r}")
        o[k] = v
    return o


def _kv(text):
    out = {}
    for item in filter(None, text.split(",")):
        k, v = item.split(":", 1)
        for conv in (int, float):
            try:
                v = conv(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


def _peak_mb(device):
    if device == "cpu":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    import cupy
    return cupy.get_default_memory_pool().total_bytes() / 2**20


def main(argv):
    from garnet.benchmarks.c5g7 import build_c5g7_3d, c5g7_3d_pin_powers
    from garnet.cart_2d1d import CartSN2D1DSolver
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    o = _opts(argv)
    cpp, dz = int(o["cpp"]), float(o["dz"])
    # one pin cell, but never the transport cells themselves: at cpp=1 the
    # negative diamond-difference fluxes in the vacuum corners make the
    # fine-cell CMFD drift unbounded (BiCGStab diverged, job 465154)
    coarse = int(o["coarse"]) if o["coarse"] else max(cpp, 2)
    tag = (f"c5g7_{o['config']}_cpp{cpp}_dz{dz:g}_p{o['npol']}a{o['naz']}_{o['axial']}"
           f"_{o['disc']}_b{coarse}"
           + ("_" + o["extra"].replace(":", "").replace(",", "_") if o["extra"] else "")
           + f"_{o['device']}")
    t0 = time.perf_counter()
    p = build_c5g7_3d(o["config"], refine=cpp, dz=dz, full_core=True)
    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    solver = CartSN2D1DSolver(p.grid, p.materials, p.material_map,
                              axial_bc=("reflective", "vacuum"), n_polar=int(o["npol"]),
                              n_azi=int(o["naz"]), device=o["device"],
                              cmfd_solver="mg" if o["device"] != "cpu" else "lu",
                              axial_solver=o["axial"], axial_discretization=o["disc"],
                              cmfd_coarsening=coarse, **_kv(o["extra"]))
    t_setup = time.perf_counter() - t1
    r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                     max_outer=int(o["max_outer"]), verbose=True)
    t_solve = time.perf_counter() - t1 - t_setup
    flux = np.asarray(r.flux)
    pins = c5g7_3d_pin_powers(p, flux)
    closure = {"diffusion": "NEM", "sp3": "NEM-SP3"}.get(o["axial"])
    rec = dict(tag=tag, **o, coarse_used=coarse, k=float(r.k_eff), k_ref=p.k_reference,
               dk_pcm=(float(r.k_eff) - p.k_reference) * 1e5, converged=bool(r.converged),
               outers=int(r.outer_iterations), inner_iterations=int(solver.inner_iterations),
               cells=int(np.prod(p.grid.shape)),
               cmfd_cells=(solver._coarse.Nc if getattr(solver, "_coarse", None) is not None
                           else int(np.prod(p.grid.shape))),
               build_s=t_build, setup_s=t_setup, solve_s=t_solve, timings=r.timings,
               transport_residual=r.transport_residual,
               drift_relaxation_switches=solver.drift_relaxation_switches,
               pin_max=float(pins.max()), slice_power=[float(x) for x in pins.sum(axis=(1, 2))
                                                       / pins.sum()],
               mpact=(dict(zip(("dk_pcm", "rms_pct", "max_pct", "outers", "minutes"),
                               MPACT_HOM[o["config"]][closure])) if closure else None),
               peak_mb=_peak_mb(o["device"]))
    out = Path(o["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    np.savez_compressed(out / f"{tag}.npz", pins=pins)
    print(json.dumps({k: rec[k] for k in ("tag", "k", "dk_pcm", "converged", "outers",
                                          "solve_s")}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
