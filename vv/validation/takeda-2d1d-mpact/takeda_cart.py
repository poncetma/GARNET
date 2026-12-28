"""Takeda model 1, Cartesian 2D/1D (CartSN2D1DSolver), one recorded
time-to-accuracy configuration: full core or the benchmark's quarter-core
domain (build_takeda1_cartesian(quarter=True): x, y, z in (0, 25),
reflective x = 0, y = 0, z = 0).

The solver call is that of the documented Cartesian runs
(docs/sn_2d1d_solver.md "GARNET against MPACT on equal terms": the
``tools/bench_takeda.py run cart`` path, 2026-12-02): n_polar=4, n_azi=64
(MPACT's 4 polar x 16 azimuths per octant), diamond difference (the only
Cartesian scheme), axial_discretization="nodal", axial_solver diffusion or
sp3, cmfd_solver="mg", cmfd_shift=0.03 (Wielandt CMFD, default options),
cmfd_coarsening 1, device="gpu"; solve(tol_k=1e-7, tol_source=1e-6,
max_outer=300). Differences from that path: verbose=False, a warm-up, and the
quarter core's reflective faces. ``--set KEY=VALUE`` adds/overrides a solver
keyword.

One untimed warm-up solve (CuPy compilation, AMG and LU caches), then
``--repeat`` timed solves, each on a fresh solver (setup timed apart from the
solve). Records per run: setup_s, solve_s (wall around solve(), k read back
to the host), k, pcm against the benchmark reference, outers, sweeps, the
solver's component timings, region fluxes (case 2: errors against the
Takeda reference table); per process: wall from start, build, peak CuPy pool
bytes, host max RSS, nvidia-smi before and after, versions, host, job ids,
commit (GARNET_SOURCE_COMMIT, PROVENANCE.txt of the node copy).

    python takeda_cart.py --label L --case 2 --cells 4 --axial sp3 [--quarter] --out F.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import warnings

T_START = time.perf_counter()


def _value(text):
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    try:
        return float(x) if not isinstance(x, (int, bool, str, type(None))) else x
    except (TypeError, ValueError):
        return repr(x)


def _nvidia_smi():
    out = {}
    for key, args in (("table", ["nvidia-smi"]),
                      ("query", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,"
                                 "memory.used,utilization.gpu,clocks.sm,power.draw",
                                 "--format=csv"])):
        try:
            out[key] = subprocess.run(args, capture_output=True, text=True,
                                      timeout=60).stdout
        except Exception as error:             # no GPU / no nvidia-smi
            out[key] = f"unavailable ({type(error).__name__}: {error})"
    return out


def _versions():
    out = dict(python=platform.python_version(), machine=platform.machine(),
               host=socket.gethostname())
    for mod in ("numpy", "scipy", "cupy", "pyamg"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as error:
            out[mod] = f"unavailable ({type(error).__name__})"
    try:
        import cupy
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        out["gpu"] = name.decode() if isinstance(name, bytes) else name
        out["cuda_runtime"] = cupy.cuda.runtime.runtimeGetVersion()
    except Exception as error:
        out["gpu"] = f"unavailable ({type(error).__name__}: {error})"
    return out


def _pool_bytes():
    try:
        import cupy
        pool = cupy.get_default_memory_pool()
        return dict(total_bytes=int(pool.total_bytes()), used_bytes=int(pool.used_bytes()))
    except Exception:
        return None


def _one(p, a, kwargs, k_ref):
    from garnet.benchmarks.takeda import REFERENCE_FLUX_CASE2
    from garnet.cart_2d1d import CartSN2D1DSolver
    import numpy as np
    t0 = time.perf_counter()
    solver = CartSN2D1DSolver(p.grid, p.materials, p.material_map, radial_bc=p.radial_bc,
                              axial_bc=p.axial_bc, **kwargs)
    t_setup = time.perf_counter() - t0
    t1 = time.perf_counter()
    r = solver.solve(tol_k=a.tol_k, tol_source=a.tol_source, max_outer=a.max_outer)
    k = float(r.k_eff)                       # host value: the device work is done
    t_solve = time.perf_counter() - t1
    regions = p.region_flux(np.asarray(r.flux))
    rec = dict(
        k=k, dk_pcm=1e5 * (k - k_ref), converged=bool(r.converged),
        outers=int(r.outer_iterations), sweeps=int(getattr(r, "n_sweeps", -1)),
        setup_s=t_setup, solve_s=t_solve,
        solver_solve_s=float(getattr(r, "solve_seconds", float("nan"))),
        timings=_jsonable(getattr(r, "timings", None)),
        inner_iterations=_jsonable(getattr(solver, "inner_iterations", None)),
        cmfd_iterations=_jsonable(getattr(solver, "cmfd_iterations", None)),
        cmfd_detail=_jsonable(getattr(getattr(solver, "_stacked_cmfd", None),
                                      "iterations", None)),
        cmfd_retries=_jsonable(getattr(solver, "cmfd_retries", None)),
        cmfd_fallbacks=_jsonable(getattr(solver, "cmfd_fallbacks", None)),
        drift_relaxation_switches=_jsonable(getattr(solver, "drift_relaxation_switches", None)),
        sweep_engine=solver.planar._wavefront_engine(),
        directions=int(solver.planar.M), region_flux=regions,
        pool=_pool_bytes())
    if p.case == 2:
        rec["region_flux_error_pct"] = {
            reg: [100.0 * (regions[reg][g] / REFERENCE_FLUX_CASE2[reg][g] - 1.0)
                  for g in range(2)] for reg in REFERENCE_FLUX_CASE2}
    del solver, r
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--case", type=int, default=2)
    ap.add_argument("--cells", type=int, required=True, help="radial cells per 5 cm")
    ap.add_argument("--dz", type=float, default=5.0)
    ap.add_argument("--axial", default="sp3", choices=("diffusion", "sp3"))
    ap.add_argument("--quarter", action="store_true")
    ap.add_argument("--tol-k", type=float, default=1e-7)
    ap.add_argument("--tol-source", type=float, default=1e-6)
    ap.add_argument("--max-outer", type=int, default=300)
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--budget", type=float, default=1500.0,
                    help="no new timed solve once this many seconds have passed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    smi_before = _nvidia_smi()
    from garnet.benchmarks.takeda import REFERENCE_K, build_takeda1_cartesian

    kwargs = dict(n_polar=4, n_azi=64, device=a.device,
                  cmfd_solver="mg" if a.device == "gpu" else "lu",
                  axial_solver=a.axial, axial_discretization="nodal", cmfd_shift=0.03,
                  cmfd_options={})
    for item in a.set:
        key, val = item.split("=", 1)
        kwargs[key] = _value(val)
    rec = dict(label=a.label, case=a.case, cells_per_5cm=a.cells, h_cm=5.0 / a.cells,
               dz=a.dz, axial=a.axial, quarter=a.quarter, tol_k=a.tol_k,
               tol_source=a.tol_source, max_outer=a.max_outer, solver_kwargs=kwargs,
               env={k: os.environ.get(k) for k in (
                   "GARNET_FUSED", "GARNET_SOURCE_COMMIT", "GARNET_SOURCE_TREE",
                   "OMP_NUM_THREADS", "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
                   "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION", "CUDA_VISIBLE_DEVICES")},
               versions=_versions(), nvidia_smi_before=smi_before,
               started=time.strftime("%Y-%m-%dT%H:%M:%S"), argv=sys.argv, runs=[],
               status="running")
    try:
        with open("PROVENANCE.txt") as fh:             # the node copy's record
            rec["provenance"] = fh.read()
    except OSError:
        rec["provenance"] = None
    import garnet
    rec["garnet_file"] = garnet.__file__
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def write():
        rec["wall_s"] = time.perf_counter() - T_START
        rec["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open(out, "w") as fh:
            json.dump(rec, fh, indent=1, default=str)

    t0 = time.perf_counter()
    p = build_takeda1_cartesian(case=a.case, refine=a.cells, dz=a.dz,
                                quarter=a.quarter)
    rec["build_s"] = time.perf_counter() - t0
    rec["grid_shape"] = list(p.grid.shape)
    rec["cells"] = int(p.grid.shape[0] * p.grid.shape[1] * p.grid.shape[2])
    rec["radial_bc"], rec["axial_bc"] = p.radial_bc, p.axial_bc
    k_ref = REFERENCE_K[a.case]
    rec["k_ref"] = k_ref
    write()
    if not a.no_warm:
        w = _one(p, a, kwargs, k_ref)
        w["warm"] = True
        rec["runs"].append(w)
        write()
        print(json.dumps({x: w[x] for x in ("k", "dk_pcm", "outers", "sweeps", "setup_s",
                                            "solve_s")}), flush=True)
    t_timed = time.perf_counter()
    for i in range(a.repeat):
        if i and time.perf_counter() - t_timed > a.budget:
            rec["budget_stop"] = i
            break
        r = _one(p, a, kwargs, k_ref)
        r["warm"] = False
        rec["runs"].append(r)
        write()
        print(json.dumps({x: r[x] for x in ("k", "dk_pcm", "outers", "sweeps", "setup_s",
                                            "solve_s", "timings")}), flush=True)
    timed = [r for r in rec["runs"] if not r["warm"]] or rec["runs"]
    solves = sorted(r["solve_s"] for r in timed)
    best = min(timed, key=lambda r: r["solve_s"])
    rec.update(status="ok" if all(r["converged"] for r in timed) else "not_converged",
               k=best["k"], dk_pcm=best["dk_pcm"], outers=best["outers"],
               sweeps=best["sweeps"], solve_min_s=solves[0],
               solve_median_s=solves[len(solves) // 2] if len(solves) % 2 else
               0.5 * (solves[len(solves) // 2 - 1] + solves[len(solves) // 2]),
               setup_median_s=sorted(r["setup_s"] for r in timed)[len(timed) // 2],
               k_spread=max(r["k"] for r in timed) - min(r["k"] for r in timed),
               pool_end=_pool_bytes(), nvidia_smi_after=_nvidia_smi()["query"],
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write()
    print(f"{a.label}: k={best['k']:.7f} dk={rec['dk_pcm']:.1f} pcm outers={best['outers']} "
          f"sweeps={best['sweeps']} solve min/median={rec['solve_min_s']:.2f}/"
          f"{rec['solve_median_s']:.2f} s wall={rec['wall_s']:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
