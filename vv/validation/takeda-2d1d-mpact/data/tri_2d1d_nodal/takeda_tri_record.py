"""Takeda model 1, 2D/1D on GH200, triangle re-record (le-3, 2026-12-27):
takeda/takeda_ab.py (job 1395263's driver) plus, per solve, the region
fluxes and their errors against REFERENCE_FLUX_CASE2 (case 2), the CuPy pool
bytes after the solve, and the process max RSS. Replaces the December
triangle rows of docs/sn_2d1d_solver.md that have no stored record.

Base: takeda_ab.py, the profile case "takeda2d1d" of
gpu-review/profile_cases.py, as a standalone A/B driver that runs on any
commit from abf10d0 (2026-12-02, the first with the nodal axial solver) on.

Same call as run_takeda2d1d: TriSN2D1DSolver directly (not the model API) on
build_takeda1(case, refine=n, dz=dz), n_polar=4, n_azi=64, scheme="scb",
scb_form="cell", axial_solver="sp3", axial_discretization="nodal", sweep="fused",
engine="levels", cmfd_solver="mg", device="gpu"; solve(tol_k=1e-7,
tol_source=1e-6, max_outer=300). ``--set KEY=VALUE`` adds/overrides a solver
keyword (e.g. cmfd_coarsening=4), ``--cmfd KEY=VALUE`` a cmfd_options entry
(e.g. group_solve=bicgstab). Only attributes present since abf10d0 are read,
each through getattr.

One untimed warm-up solve (CuPy kernel compilation, AMG build cache), then
``--repeat`` timed solves on a fresh solver each, stopped early once the
elapsed time passes ``--budget`` seconds. Writes one JSON (--out).

    python takeda_ab.py --label L --case 1 [--set k=v ...] [--cmfd k=v ...] --out F
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
import warnings


def _value(text):
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def _pairs(items):
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        out[k] = _value(v)
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    try:
        return float(x) if not isinstance(x, (int, bool, str, type(None))) else x
    except (TypeError, ValueError):
        return repr(x)


def _versions():
    out = dict(python=platform.python_version(), machine=platform.machine(),
               host=socket.gethostname())
    for mod in ("numpy", "scipy", "cupy", "pyamg"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as error:            # missing pyamg -> cmfd_precond "lu"
            out[mod] = f"unavailable ({type(error).__name__})"
    try:
        import cupy
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        out["gpu"] = name.decode() if isinstance(name, bytes) else name
    except Exception as error:
        out["gpu"] = f"unavailable ({type(error).__name__}: {error})"
    return out


def _pool_bytes():
    try:
        import cupy
        pool = cupy.get_default_memory_pool()
        return dict(total_bytes=int(pool.total_bytes()), used_bytes=int(pool.used_bytes()))
    except Exception as error:
        return dict(error=f"{type(error).__name__}: {error}")


def _region(p, r, case):
    from garnet.benchmarks.takeda import REFERENCE_FLUX_CASE2
    flux = r.flux
    flux = flux.get() if hasattr(flux, "get") else flux      # CuPy -> host
    rf = p.region_flux(flux)
    err = None
    if case == 2:
        err = {k: [100.0 * (rf[k][g] / REFERENCE_FLUX_CASE2[k][g] - 1.0) for g in (0, 1)]
               for k in REFERENCE_FLUX_CASE2}
    return _jsonable(rf), _jsonable(err)


def _one(p, a, kwargs):
    import resource
    from garnet.sn_2d1d import TriSN2D1DSolver
    t0 = time.perf_counter()
    solver = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active, **kwargs)
    t_setup = time.perf_counter() - t0
    t1 = time.perf_counter()
    r = solver.solve(tol_k=a.tol_k, tol_source=a.tol_source, max_outer=a.max_outer)
    k = float(r.k_eff)                       # host value: the device work is done
    t_solve = time.perf_counter() - t1
    coarse = getattr(solver, "_coarse", None)
    stacked = getattr(solver, "_stacked_cmfd", None)
    cmfd = (coarse.cmfd.iterations if coarse is not None
            else stacked.iterations if stacked is not None else None)
    pool = _pool_bytes()
    try:
        rf, rf_err = _region(p, r, a.case)
    except Exception as error:                 # never lose the timing over a flux readout
        rf, rf_err = f"failed: {type(error).__name__}: {error}", None
    return dict(
        region_flux=rf, region_flux_error_pct=rf_err, pool_after_solve=pool,
        max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        transport_residual=float(getattr(r, "transport_residual", float("nan"))),
        k=k, converged=bool(r.converged), outers=int(r.outer_iterations),
        sweeps=int(getattr(r, "n_sweeps", -1)), setup_s=t_setup, solve_s=t_solve,
        solver_solve_s=float(getattr(r, "solve_seconds", float("nan"))),
        timings=_jsonable(getattr(r, "timings", None)),
        cmfd_precond=getattr(solver, "cmfd_precond", None),
        inner_iterations=_jsonable(getattr(solver, "inner_iterations", None)),
        cmfd_iterations=_jsonable(getattr(solver, "cmfd_iterations", None)),
        cmfd_detail=_jsonable(cmfd),
        cmfd_retries=_jsonable(getattr(solver, "cmfd_retries", None)),
        cmfd_fallbacks=_jsonable(getattr(solver, "cmfd_fallbacks", None)),
        cmfd_group_solve_switches=_jsonable(getattr(solver, "cmfd_group_solve_switches", None)),
        drift_relaxation_switches=_jsonable(getattr(solver, "drift_relaxation_switches", None)),
        cmfd_cells=(int(coarse.Nc) if coarse is not None and hasattr(coarse, "Nc") else None))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--case", type=int, default=1)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--dz", type=float, default=5.0)
    ap.add_argument("--tol-k", type=float, default=1e-7)
    ap.add_argument("--tol-source", type=float, default=1e-6)
    ap.add_argument("--max-outer", type=int, default=300)
    ap.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--cmfd", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--budget", type=float, default=900.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    from garnet.benchmarks.takeda import REFERENCE_K, build_takeda1

    kwargs = dict(axial_bc="vacuum", n_polar=4, n_azi=64, scheme="scb",
                  scb_form="cell",          # the record's; fused has no corner form
                  axial_solver="sp3",
                  axial_discretization="nodal", sweep="fused", engine="levels",
                  cmfd_solver="mg", device=a.device)
    kwargs.update(_pairs(a.set))
    if a.cmfd:
        kwargs["cmfd_options"] = _pairs(a.cmfd)
    rec = dict(label=a.label, case=a.case, n=a.n, dz=a.dz, tol_k=a.tol_k,
               tol_source=a.tol_source, max_outer=a.max_outer, solver_kwargs=kwargs,
               env={k: os.environ.get(k) for k in (
                   "GARNET_FUSED", "GARNET_SOURCE_COMMIT", "OMP_NUM_THREADS", "SLURM_JOB_ID",
                   "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "CUDA_VISIBLE_DEVICES")},
               versions=_versions(), started=time.strftime("%Y-%m-%dT%H:%M:%S"),
               argv=sys.argv, runs=[], status="running")
    try:
        with open("PROVENANCE.txt") as fh:             # the git-archive copy's record
            rec["provenance"] = fh.read()
    except OSError:
        rec["provenance"] = None
    import garnet
    rec["garnet_file"] = garnet.__file__
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def write():
        with open(out, "w") as fh:
            json.dump(rec, fh, indent=1, default=str)

    t0 = time.perf_counter()
    p = build_takeda1(case=a.case, refine=a.n, dz=a.dz)
    rec["build_s"] = time.perf_counter() - t0
    k_ref = REFERENCE_K[a.case]
    rec["k_ref"] = k_ref
    write()
    if not a.no_warm:
        w = _one(p, a, kwargs)
        w["warm"] = True
        rec["runs"].append(w)
        write()
        print(json.dumps({x: w[x] for x in ("k", "outers", "sweeps", "solve_s")}), flush=True)
    t_start = time.perf_counter()
    for i in range(a.repeat):
        if i and time.perf_counter() - t_start > a.budget:
            break
        r = _one(p, a, kwargs)
        r["warm"] = False
        rec["runs"].append(r)
        write()
        print(json.dumps({x: r[x] for x in ("k", "outers", "sweeps", "solve_s", "timings")}),
              flush=True)
    timed = [r for r in rec["runs"] if not r["warm"]] or rec["runs"]
    best = min(timed, key=lambda r: r["solve_s"])
    rec.update(status="ok", k=best["k"], dk_pcm=1e5 * (best["k"] - k_ref),
               outers=best["outers"], sweeps=best["sweeps"], solve_best_s=best["solve_s"],
               timings_best=best["timings"], cmfd_detail_best=best["cmfd_detail"],
               solve_median_s=sorted(r["solve_s"] for r in timed)[len(timed) // 2],
               solve_range_s=[min(r["solve_s"] for r in timed), max(r["solve_s"] for r in timed)],
               k_spread=max(r["k"] for r in timed) - min(r["k"] for r in timed),
               region_flux_error_pct_best=best["region_flux_error_pct"],
               pool_max_total_bytes=max(r["pool_after_solve"].get("total_bytes", 0)
                                        for r in rec["runs"]),
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write()
    print(f"{a.label}: k={best['k']:.7f} dk={rec['dk_pcm']:.1f} pcm outers={best['outers']} "
          f"sweeps={best['sweeps']} solve={best['solve_s']:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
