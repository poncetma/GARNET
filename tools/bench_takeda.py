"""Takeda Model 1 with GARNET 2D/1D (diffusion or SP3 axially) or 3D S_N.

    python tools/bench_takeda.py run METHOD [key=value ...]

METHOD: ``2d1d`` (:class:`garnet.sn_2d1d.TriSN2D1DSolver`), ``3d``
(:class:`garnet.tri_sn.TriSNTransportSolver` on the same prisms) or ``cart``
(:class:`garnet.cart_2d1d.CartSN2D1DSolver`: 2D/1D on the exact Cartesian
mesh, ``n`` cells per 5 cm, diamond differencing; ``scheme`` and ``sweep``
ignored).
Keys (defaults): case=2 n=5 dz=5 axial=diffusion disc=fd scheme=scb npol=4
naz=64 device=gpu tol_k=1e-7 tol_source=1e-6 sweep=fused out=bench_takeda_out.
``disc``: axial discretization of the 2D/1D solver, ``fd`` (finite
difference) or ``nodal`` (NEM, :mod:`garnet.axial_nodal`). ``shift``: CMFD
Wielandt shift (default 0.03); ``cmfd``: comma-separated ``key:value``
CMFD options (e.g. ``restart:60,maxiter:400``); ``extra``: comma-separated
``key:value`` solver keywords (e.g. ``nodal_updates:2``).

``n`` is the number of triangle rows per 5 cm (side = 10/(n sqrt 3) cm);
``npol``/``naz`` the polar levels per hemisphere and the azimuth count, in the
planes and in the 3D solve (same absolute cosines), as in ``bench_2d1d_hpmr``. npol=4, naz=64 is MPACT's Takeda quadrature (Stimpson
et al. 2017: 16 azimuths and 4 polar angles per octant).

Writes ``<tag>.json``: k, dk against the benchmark reference (pcm), region-
averaged fluxes and, for case 2, their errors against Stimpson's reference
table, outer/inner iterations, component times and peak device memory.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np


def _opts(argv):
    o = dict(case="2", n="5", dz="5", axial="diffusion", disc="fd", shift="0.03",
             cmfd="", extra="", scheme="scb", npol="4", naz="64",
             device="gpu", tol_k="1e-7", tol_source="1e-6", sweep="fused",
             out="bench_takeda_out", max_outer="300")
    for a in argv:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown key {k!r}")
        o[k] = v
    return o


def _kv(text):
    """'a:1,b:x' -> {'a': 1, 'b': 'x'} (int, float, bool or str values)."""
    out = {}
    for item in filter(None, text.split(",")):
        k, v = item.split(":", 1)
        for conv in (int, float):
            try:
                v = conv(v)
                break
            except ValueError:
                pass
        else:
            v = {"true": True, "false": False}.get(v.lower(), v)
        out[k] = v
    return out


def _peak_mb(device):
    if device == "cpu":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    import cupy
    return cupy.get_default_memory_pool().total_bytes() / 2**20


def run(method, o):
    from garnet.benchmarks.takeda import (REFERENCE_FLUX_CASE2, REFERENCE_K, build_takeda1)

    warnings.filterwarnings("ignore")
    case, n, dz = int(o["case"]), int(o["n"]), float(o["dz"])
    npol, naz = int(o["npol"]), int(o["naz"])
    tag = (f"{method}_c{case}_n{n}_dz{dz:g}_{o['scheme']}_p{npol}a{naz}"
           + (f"_s{o['shift']}" if o["shift"] != "0.03" else "")
           + ("_" + o["cmfd"].replace(":", "").replace(",", "_") if o["cmfd"] else "")
           + ("_" + o["extra"].replace(":", "").replace(",", "_") if o["extra"] else "")
           + (f"_{o['axial']}" + ("_nodal" if o["disc"] == "nodal" else "")
              if method in ("2d1d", "cart") else "") + f"_{o['device']}")
    t0 = time.perf_counter()
    if method == "cart":
        from garnet.benchmarks.takeda import build_takeda1_cartesian
        p = build_takeda1_cartesian(case=case, refine=n, dz=dz)
    else:
        p = build_takeda1(case=case, refine=n, dz=dz)
    t_build = time.perf_counter() - t0
    common = dict(scheme=o["scheme"], device=o["device"], n_azi=naz,
                  engine="levels" if o["device"] != "cpu" else None,
                  cmfd_solver="mg" if o["device"] != "cpu" else "lu")
    # the form of SCB of the stored records; extra=scb_form=corner for the default form
    extra_kw = dict({"scb_form": "cell"}, **_kv(o["extra"]))
    t1 = time.perf_counter()
    if method == "2d1d":
        from garnet.sn_2d1d import TriSN2D1DSolver
        solver = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                                 axial_bc="vacuum", n_polar=npol, axial_solver=o["axial"],
                                 sweep=o["sweep"], axial_discretization=o["disc"],
                                 cmfd_shift=float(o["shift"]),
                                 cmfd_options=_kv(o["cmfd"]), **extra_kw, **common)
        t_setup = time.perf_counter() - t1
        r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                         max_outer=int(o["max_outer"]), verbose=True)
        extra = dict(timings=r.timings, inner_iterations=solver.inner_iterations,
                     cmfd_retries=solver.cmfd_retries, cmfd_fallbacks=solver.cmfd_fallbacks,
                     drift_relaxation_switches=solver.drift_relaxation_switches,
                     cmfd_switches=solver.cmfd_group_solve_switches,
                     cmfd_detail=(solver._coarse.cmfd.iterations
                                  if getattr(solver, "_coarse", None) is not None
                                  else solver._stacked_cmfd.iterations
                                  if solver._stacked_cmfd is not None else None),
                     cmfd_cells=(solver._coarse.Nc if getattr(solver, "_coarse", None)
                                 is not None else int(solver.planar._act_flat.sum())),
                     transport_residual=r.transport_residual,
                     negative_source_cells=r.negative_source_cells,
                     cmfd_failures=r.cmfd_failures, directions=solver.planar.M)
    elif method == "cart":
        from garnet.cart_2d1d import CartSN2D1DSolver
        solver = CartSN2D1DSolver(p.grid, p.materials, p.material_map, axial_bc="vacuum",
                                  n_polar=npol, n_azi=naz, device=o["device"],
                                  cmfd_solver=common["cmfd_solver"], axial_solver=o["axial"],
                                  axial_discretization=o["disc"], cmfd_shift=float(o["shift"]),
                                  cmfd_options=_kv(o["cmfd"]), **_kv(o["extra"]))
        t_setup = time.perf_counter() - t1
        r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                         max_outer=int(o["max_outer"]), verbose=True)
        extra = dict(timings=r.timings, inner_iterations=solver.inner_iterations,
                     cmfd_retries=solver.cmfd_retries, cmfd_fallbacks=solver.cmfd_fallbacks,
                     drift_relaxation_switches=solver.drift_relaxation_switches,
                     cmfd_switches=solver.cmfd_group_solve_switches,
                     cmfd_detail=(solver._coarse.cmfd.iterations
                                  if getattr(solver, "_coarse", None) is not None
                                  else solver._stacked_cmfd.iterations
                                  if solver._stacked_cmfd is not None else None),
                     cmfd_cells=(solver._coarse.Nc if getattr(solver, "_coarse", None)
                                 is not None else int(solver.planar._act_flat.sum())),
                     transport_residual=r.transport_residual,
                     negative_source_cells=r.negative_source_cells,
                     cmfd_failures=r.cmfd_failures, directions=solver.planar.M)
    elif method == "3d":
        from garnet.tri_sn import TriSNTransportSolver
        active = np.broadcast_to(p.active[..., None], p.grid.shape).copy()
        solver = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=active,
                                      bc="vacuum", n_polar=npol, level_cache="group",
                                      axial_corners=2, sweep=o["sweep"],
                                      cmfd_eigen="wielandt", **extra_kw, **common)
        t_setup = time.perf_counter() - t1
        r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                         max_outer=int(o["max_outer"]), verbose=True)
        coarse = solver._ccmfd
        extra = dict(t_groups=solver.t_groups, t_cmfd=solver.t_cmfd, t_power=solver.t_power,
                     cmfd_retries=solver.cmfd_retries, directions=solver.M,
                     timings=dict(planes=solver.t_groups,
                                  current_sweeps=solver.t_cmfd - solver.t_power,
                                  cmfd_power=solver.t_power),
                     cmfd_cells=(coarse.Nc if coarse is not None
                                 else int(np.asarray(solver._act_flat).sum())),
                     cmfd_detail=(coarse.cmfd.iterations if coarse is not None
                                  else solver._wl_cmfd.iterations
                                  if solver._wl_cmfd is not None else None))
    else:
        raise SystemExit("method must be 2d1d, 3d or cart")
    t_solve = time.perf_counter() - t1 - t_setup
    flux = np.asarray(r.flux)
    regions = p.region_flux(flux)
    k_ref = REFERENCE_K[case]
    rec = dict(method=method, tag=tag, **o, k=float(r.k_eff), converged=bool(r.converged),
               dk_pcm=(float(r.k_eff) - k_ref) * 1e5, k_ref=k_ref,
               outers=int(r.outer_iterations), region_flux=regions,
               active_prisms=(int(np.prod(p.grid.shape)) if method == "cart"
                              else int(p.active.sum()) * p.grid.nz),
               build_s=t_build, setup_s=t_setup, solve_s=t_solve,
               peak_mb=_peak_mb(o["device"]), **extra)
    if case == 2:
        rec["region_flux_error_pct"] = {
            reg: [100.0 * (regions[reg][g] / REFERENCE_FLUX_CASE2[reg][g] - 1.0)
                  for g in range(2)] for reg in REFERENCE_FLUX_CASE2}
    out = Path(o["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec[k] for k in ("tag", "k", "dk_pcm", "converged", "outers",
                                          "solve_s", "peak_mb")}, default=float), flush=True)
    if case == 2:
        print("region flux errors %:", json.dumps(rec["region_flux_error_pct"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "run":
        raise SystemExit(__doc__)
    run(sys.argv[2], _opts(sys.argv[3:]))
