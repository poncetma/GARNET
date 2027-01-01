"""GPU against CPU on steady 3-D HP-MR k solves: one case per call.

    run_cases.py METHOD REFINE NZ DEVICE [--dtype float32] [--repeats 3] [--verbose] [--polar 2] [--axial-limit core|none|CM]
                                  [--out DIR]

METHOD: diffusion sp3 sp5 sdp1 sdp2 sn 2d1d. Published core, homogenized
assemblies, 11 groups, drums in, vacuum. Every method takes the same cross
sections (isotropic scattering corrected for out-scatter), so that their
differences are those of the angular approximation. Writes
data/runs/METHOD-rREFINE-zNZ-DEVICE-DTYPE.json.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import vvtools as vv  # noqa: E402

from garnet import (TriDiffusionEigenSolver, TriSDP1UEigenSolver, TriSDP2EigenSolver,  # noqa: E402
                    TriSN2D1DSolver, TriSNTransportSolver, TriSP3UEigenSolver, TriSP5EigenSolver)
from garnet.backend import device_name, get_backend, synchronize  # noqa: E402
from garnet.benchmarks import hpmr_problem  # noqa: E402
from garnet.benchmarks.hpmr import hpmr_axial_diffusion_limit  # noqa: E402
from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin  # noqa: E402

MOMENT = dict(diffusion=TriDiffusionEigenSolver, sp3=TriSP3UEigenSolver, sp5=TriSP5EigenSolver,
              sdp1=TriSDP1UEigenSolver, sdp2=TriSDP2EigenSolver)
METHODS = (*MOMENT, "sn", "2d1d")
TOL = dict(tol_k=1e-7, tol_source=1e-6)
# Thermal upscatter: the plain power iteration of the moment methods is still at
# 1e-5 in k after 61 outers (refine 2, 10 layers); with the shift 9 converge
SHIFT = dict(wielandt_shift=0.05)
ANGLES = dict(n_polar=2, n_azi=12)              # per hemisphere x full circle


def build(method, refine, nz, device, dtype="float64", engine=None, polar=2, limit="core"):
    """The problem and its solver."""
    p = hpmr_problem(refine, nz, drums=0.0, data="endfb8", central="air")
    common = dict(active=p.active, mix_material=p.mix_material, mix_weight=p.mix_weight,
                  device=device)
    core = (p.grid, p.materials, p.material_map)
    limit = (hpmr_axial_diffusion_limit(p) if limit == "core" else
             None if limit == "none" else float(limit))
    if method in MOMENT:
        return p, MOMENT[method](*core, mask_bc=p.mask_bc, bc=p.bc, dtype=np.dtype(dtype).type,
                                 axial_diffusion_limit=limit, **common)
    angles = dict(ANGLES, n_polar=polar)
    if dtype != "float64":
        raise SystemExit(f"{method} has no float32")
    if method == "sn":
        return p, TriSNTransportSolver(*core, engine=engine, **angles, **common)
    return p, TriSN2D1DSolver(*core, engine=engine, axial_solver="sp3",
                              axial_discretization="nodal", axial_diffusion_limit=limit,
                              **angles, **common)


def parts(method, solver, result):
    """Where the solve time went (S_N and 2D/1D keep it), s."""
    if method == "sn":
        return dict(groups=solver.t_groups, cmfd=solver.t_cmfd, cmfd_power=solver.t_power)
    return {k: float(v) for k, v in (getattr(result, "timings", None) or {}).items()}


def run(method, refine, nz, device, dtype="float64", repeats=3, engine=None, verbose=False,
        polar=2, limit="core"):
    xp = get_backend(device)
    t0 = time.perf_counter()
    p, solver = build(method, refine, nz, device, dtype, engine, polar, limit)
    synchronize(xp)
    setup = time.perf_counter() - t0
    seconds, ks = [], []
    options = dict(TOL, **(SHIFT if method in MOMENT else {}))
    print(f"{method} refine {refine}, {nz} layers, {device} {dtype}: setup {setup:.1f} s", flush=True)
    for _ in range(repeats):
        synchronize(xp)
        t0 = time.perf_counter()
        r = solver.solve(verbose=verbose, **options)
        synchronize(xp)
        seconds.append(time.perf_counter() - t0)
        ks.append(float(r.k_eff))
        print(f"  solve {seconds[-1]:.3f} s, k {ks[-1]:.10f}, outers {r.outer_iterations}, "
              f"converged {bool(r.converged)}", flush=True)
        if not r.converged:
            break
    cells = int(p.active.sum())
    row = dict(method=method, refine=refine, nz=nz, device=device, dtype=dtype, engine=engine,
               polar=polar if method not in MOMENT else 0, 
               axial_limit=None if method == "sn" else limit,
               cells=cells, groups=p.materials[0].n_groups, layer_cm=200.0 / nz,
               k=ks[-1], k_all=ks, converged=bool(r.converged),
               outers=int(r.outer_iterations),
               inners=int(getattr(r, "inner_iterations", 0) or 0),
               sweeps=int(getattr(r, "n_sweeps", 0) or 0),
               seconds=min(seconds), seconds_all=seconds, setup_seconds=setup,
               parts=parts(method, solver, r),
               host_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
               processor=device_name(xp), job=os.environ.get("SLURM_JOB_ID", ""),
               **options, provenance=vv.provenance())
    if device == "gpu":
        row["gpu_gb"] = xp.get_default_memory_pool().total_bytes() / 2**30
    return row


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("method", choices=METHODS)
    a.add_argument("refine", type=int)
    a.add_argument("nz", type=int)
    a.add_argument("device", choices=("cpu", "gpu"))
    a.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--verbose", action="store_true")
    a.add_argument("--polar", type=int, default=2, help="polar angles per hemisphere (sn, 2d1d)")
    a.add_argument("--axial-limit", default="core",
                   help="largest axial D (all but sn): the core's own, none, or a number in cm")
    a.add_argument("--engine", choices=("lu", "levels"))
    a.add_argument("--out", type=Path, default=HERE / "data" / "runs")
    o = a.parse_args()
    row = run(o.method, o.refine, o.nz, o.device, o.dtype, o.repeats, o.engine, o.verbose,
              o.polar, o.axial_limit)
    o.out.mkdir(parents=True, exist_ok=True)
    tail = (f"-{o.engine}" if o.engine else "") + (f"-p{o.polar}" if o.polar != 2 else "")
    tail += f"-d{o.axial_limit}" if o.axial_limit != "core" else ""
    name = f"{o.method}-r{o.refine}-z{o.nz}-{o.device}-{o.dtype}{tail}.json"
    (o.out / name).write_text(json.dumps(row, indent=1) + "\n")
    print("RESULT", json.dumps({k: row[k] for k in ("method", "cells", "k", "converged", "outers",
                                                    "inners", "sweeps", "seconds")}), flush=True)
    return 0 if row["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
