"""Neumann polynomial preconditioner: Jacobi vs degree 0-3, timed on GPU or CPU.

    # GH200 (the Monday job, slurm/drafts/neumann_precond_gpu_sweep.sh):
    PYTHONPATH=../../.. python run_sweep.py --device gpu --preset gpu --output sweep-gpu.json
    # local CPU smoke test (seconds):
    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_sweep.py --device cpu --preset smoke
    # table + verdict from a stored record:
    python run_sweep.py --summarize sweep-gpu.json

Question: does the Neumann polynomial preconditioner (garnet.linalg.
neumann_preconditioner, ``precond_degree=`` on the eigensolvers) buy wall time
on a GPU? On CPU degree 3 cuts CG iterations but costs ~2x Jacobi wall time
(vv/OPEN.md, test_preconditioner.py row); the tests and the solver
docstring motivate it as a GPU option (E et al., NED 320 (2017)), and no GPU
number for degree 3 exists.

Two sections, both timed best-of-N with explicit device synchronization:

``cold``  one within-group fixed-source CG solve from a zero guess at
          rtol 1e-10 on the 2-group PWR operator of the test
          (tests/verification/test_preconditioner.py::
          test_polyn_cuts_cold_cg_iterations), on n^3 cubes. Rows: plain
          Jacobi (precond=None, the test's baseline) and Neumann degree 0-3.
          Accuracy: max relative difference to the Jacobi solution and the
          true relative residual.
``eigen`` the production regime: a full k-eigenvalue solve (warm-started,
          loose-then-tight inner CG inside Anderson power iteration).
          IAEA-3D (Cartesian, 2 groups, build_iaea(r)) and the 3-D HP-MR
          (triangular, 11 groups with upscatter, build_hpmr3d as in
          tools/assess_garnet_vs_femffusion.py). Accuracy: k and
          dk = 1e5 (k - k_ref) pcm against the SAME MESH solved with plain
          Jacobi (degree 0) at a 10x tighter tolerance ("jacobi-tight"), plus
          IAEA's published 1.02903 for context (that one is a discretization
          error, not a preconditioner effect). A preconditioner must not move
          k: rows with |dk| > --k-agree (2e-8, benchmark skill) are flagged.

Cost per row: best and all solve seconds (device-synchronized), outer and
inner (CG iteration) counts, and operator applies = inners * (1 + degree)
(each Neumann degree adds one stencil apply per CG iteration; the one-off
~12-apply Lanczos damping estimate is inside the timed solve but not in that
count). Configurations are interleaved within each repeat so that clock or
thermal drift hits every degree alike; one warm-up solve per degree runs
first (CuPy kernel compilation).

``--break-degree D`` is the on-purpose failure check (benchmark /
verification-tests skills): degree D is solved with a 1e4x looser tolerance,
and its row must come out flagged (|dk| above --k-agree).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from garnet import PWR_TWO_GROUP, DiffusionEigenSolver, Grid  # noqa: E402
from garnet.backend import asnumpy, get_backend, synchronize  # noqa: E402
from garnet.linalg import neumann_preconditioner, pcg  # noqa: E402
from garnet.solver import Fields  # noqa: E402
from garnet.stencil import GroupOperator  # noqa: E402

PRESETS = {
    # GH200: 3 cold sizes (3.3e4 ../.. 7.1e6 cells), IAEA 4.4e4 ../.. 9.5e6 grid
    # cells, HP-MR 2.6e5 and 2.1e6 cells x 11 groups. ~15 min, see README.
    "gpu": dict(cold=[32, 96, 192], iaea=[2, 4, 8, 12], hpmr=[(4, 50), (8, 100)]),
    # local CPU validation: seconds.
    "smoke": dict(cold=[16], iaea=[1], hpmr=[(1, 10)]),
}


# --- provenance --------------------------------------------------------------

def provenance():
    info = dict(python=platform.python_version(), machine=platform.machine(),
                node=platform.node(), numpy=np.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    try:
        git = ["git", "-c", f"safe.directory={REPO}"]   # read-only; the mount's uid differs
        head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=REPO, timeout=60)
        if head.returncode == 0:
            status = subprocess.run(git + ["status", "--short", "--untracked-files=no"],
                                    capture_output=True, text=True, cwd=REPO, timeout=300)
            info.update(git_head=head.stdout.strip(),
                        git_dirty_files=status.stdout.split("\n")[:40] if status.stdout else [])
    except (OSError, subprocess.SubprocessError):
        pass
    # The cluster stage (slurm/stage_repo.sh) has no .git but a PROVENANCE.txt.
    prov = REPO / "PROVENANCE.txt"
    if prov.exists():
        info["stage_provenance"] = prov.read_text().splitlines()[:6]
    return info


def device_info(xp):
    if xp is np:
        return dict(device="cpu (numpy)")
    import cupy
    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
    name = props["name"]
    return dict(device=f"cuda (cupy): {name.decode() if isinstance(name, bytes) else name}",
                cupy=cupy.__version__, cuda_driver=cupy.cuda.runtime.driverGetVersion(),
                cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(),
                device_memory_total=int(props["totalGlobalMem"]))


def pool_bytes(xp):
    if xp is np:
        return None
    return int(xp.get_default_memory_pool().total_bytes())


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- cold single solve -------------------------------------------------------

def cold_section(xp, sizes, degrees, repeats, rtol):
    rows = []
    for n in sizes:
        grid = Grid(shape=(n, n, n), size=(120.0, 120.0, 120.0))
        f = Fields(xp, grid, PWR_TWO_GROUP, None, np.float64)
        op = GroupOperator(xp, grid, f.diffusion[0], f.removal[0])
        b = xp.ones(grid.shape)
        x0 = xp.zeros(grid.shape)
        configs = [("jacobi", None)] + [(f"neumann-d{d}", d) for d in degrees]

        def solve(degree):
            M = None if degree is None else neumann_preconditioner(op.apply, op.inv_diag, degree)
            synchronize(xp)
            t0 = time.perf_counter()
            x, it = pcg(op.apply, b, x0, op.inv_diag, xp, rtol=rtol, maxiter=50000,
                        precond=M, raise_on_fail=False)
            synchronize(xp)
            return x, int(it), time.perf_counter() - t0

        for _, degree in configs:            # warm-up (kernel compilation)
            solve(degree)
        x_ref = None
        times = {label: [] for label, _ in configs}
        out = {}
        for _ in range(repeats):
            for label, degree in configs:
                x, it, sec = solve(degree)
                times[label].append(sec)
                out[label] = (x, it)
        x_ref = out["jacobi"][0]
        scale = float(xp.max(xp.abs(x_ref)))
        bnorm = float(xp.linalg.norm(b))
        for label, degree in configs:
            x, it = out[label]
            d = 0 if degree is None else degree
            row = dict(section="cold", case=f"cube-n{n}", cells=grid.n_cells, groups=1,
                       label=label, degree=degree, rtol=rtol, iterations=it,
                       applies=it * (1 + d),
                       rel_diff_vs_jacobi=float(xp.max(xp.abs(x - x_ref))) / scale,
                       rel_residual=float(xp.linalg.norm(b - op.apply(x))) / bnorm,
                       t=min(times[label]), t_all=times[label])
            row["converged"] = row["rel_residual"] <= 10 * rtol
            rows.append(row)
            log(f"cold n={n:4d} {label:12s} its={it:6d} applies={row['applies']:7d} "
                f"diff={row['rel_diff_vs_jacobi']:.1e} res={row['rel_residual']:.1e} "
                f"t={row['t']:8.4f}s")
        del op, f, b, x0, out, x_ref
    return rows


# --- eigenvalue solves -------------------------------------------------------

def build_problem(case, mesh, nz=None):
    if case == "iaea3d":
        from garnet.benchmarks.iaea import K_PUBLISHED, build_iaea
        p = build_iaea(mesh)
        prob = dict(grid=p.grid, materials=p.materials, material_map=p.material_map,
                    active=p.active, bc=p.bc, mask_bc=p.mask_bc, cls=DiffusionEigenSolver)
        return prob, dict(name=f"iaea3d-r{mesh}", k_published=K_PUBLISHED,
                          active_cells=int(np.count_nonzero(p.active)))
    if case == "hpmr3d":
        import export_femffusion as ff
        from garnet.tri import TriDiffusionEigenSolver
        p = ff.hpmr_core(mesh, nz, geometry="former")   # that of the stored runs
        prob = dict(grid=p.grid, materials=p.materials, material_map=p.material_map,
                    active=p.active, bc=p.bc, mask_bc=p.mask_bc, cls=TriDiffusionEigenSolver)
        act = None if p.active is None else int(np.count_nonzero(np.asarray(p.active)))
        return prob, dict(name=f"hpmr3d-r{mesh}z{nz}", k_published=None, active_cells=act)
    raise ValueError(case)


def make_solver(prob, device, degree):
    s = prob["cls"](prob["grid"], prob["materials"], prob["material_map"], bc=prob["bc"],
                    device=device, active=prob["active"], mask_bc=prob["mask_bc"],
                    precond_degree=degree)
    synchronize(s.xp)
    return s


def timed_solve(prob, device, degree, **tol):
    s = make_solver(prob, device, degree)
    t0 = time.perf_counter()
    r = s.solve(**tol)
    synchronize(s.xp)
    wall = time.perf_counter() - t0
    flux = asnumpy(r.flux)
    return r, wall, flux / flux.sum(), pool_bytes(s.xp)


def eigen_case(prob, meta, device, degrees, repeats, tol, tol_ref, k_agree, break_degree):
    name = meta["name"]
    # Reference: plain Jacobi on the same mesh at a 10x tighter tolerance.
    t0 = time.perf_counter()
    ref, _, flux_ref, _ = timed_solve(prob, device, 0, **tol_ref)
    log(f"{name}: jacobi-tight k={ref.k_eff:.9f} converged={ref.converged} "
        f"outers={ref.outer_iterations} inners={ref.inner_iterations} "
        f"({time.perf_counter() - t0:.1f}s)")
    if not ref.converged:
        raise RuntimeError(f"{name}: reference not converged: {ref}")
    for d in degrees:                       # warm-up: kernel compilation per degree
        make_solver(prob, device, d).solve(max_outer=2, tol_k=0.0, tol_source=0.0)
    best, times, walls = {}, {d: [] for d in degrees}, {d: [] for d in degrees}
    for rep in range(repeats):
        for d in degrees:
            kw = dict(tol)
            if d == break_degree:
                kw = dict(tol_k=tol["tol_k"] * 1e4, tol_source=tol["tol_source"] * 1e4)
            r, wall, flux, pool = timed_solve(prob, device, d, **kw)
            times[d].append(r.solve_seconds)
            walls[d].append(wall)
            if d not in best or r.solve_seconds < best[d][0].solve_seconds:
                best[d] = (r, flux, pool)
            log(f"{name} rep {rep + 1}/{repeats} d{d}: k={r.k_eff:.9f} "
                f"outers={r.outer_iterations} inners={r.inner_iterations} "
                f"t={r.solve_seconds:.3f}s")
    # Matched-accuracy pass: every degree once more at the reference tolerance.
    # A degree can stop early at the timing tolerance (on the CPU smoke run,
    # HP-MR degree 3 stopped 70 outers early, 2.4e-7 off in k, and reaches the
    # reference to 1e-10 at the tight tolerance), which flatters its time; this
    # column separates stopping noise from a real k shift and gives a speed-up
    # at the tolerance of test_polyn_eigenvalue_unchanged_fewer_inners.
    tight = {}
    for d in degrees:
        if d == break_degree:
            continue
        r, _, _, _ = timed_solve(prob, device, d, **tol_ref)
        tight[d] = r
        log(f"{name} tight d{d}: k={r.k_eff:.9f} outers={r.outer_iterations} "
            f"inners={r.inner_iterations} t={r.solve_seconds:.3f}s")
    rows = []
    for d in degrees:
        r, flux, pool = best[d]
        dk = r.k_eff - ref.k_eff
        row = dict(section="eigen", case=name, cells=prob["grid"].n_cells,
                   active_cells=meta["active_cells"], groups=int(flux_ref.shape[0]),
                   label=f"neumann-d{d}" + (" (BROKEN on purpose)" if d == break_degree else ""),
                   degree=d, device=r.device, converged=bool(r.converged),
                   k_eff=float(r.k_eff), k_ref=float(ref.k_eff), ref="jacobi-tight (same mesh)",
                   dk_pcm=1e5 * dk, k_agrees=abs(dk) <= k_agree,
                   flux_max_rel_diff=float(np.max(np.abs(flux - flux_ref))
                                           / np.max(np.abs(flux_ref))),
                   outers=int(r.outer_iterations), inners=int(r.inner_iterations),
                   applies=int(r.inner_iterations) * (1 + d),
                   t=min(times[d]), t_all=times[d], t_wall_all=walls[d], pool_bytes=pool,
                   tol=tol if d != break_degree else "1e4 x tol")
        if meta["k_published"] is not None:
            row["dk_pcm_vs_published"] = 1e5 * (r.k_eff - meta["k_published"])
        if d in tight:
            rt = tight[d]
            row.update(tight=dict(tol=tol_ref, k_eff=float(rt.k_eff),
                                  dk_pcm=1e5 * (rt.k_eff - ref.k_eff),
                                  k_agrees=abs(rt.k_eff - ref.k_eff) <= k_agree,
                                  converged=bool(rt.converged),
                                  outers=int(rt.outer_iterations),
                                  inners=int(rt.inner_iterations),
                                  applies=int(rt.inner_iterations) * (1 + d),
                                  t=float(rt.solve_seconds)))
        rows.append(row)
    return rows, dict(case=name, k=float(ref.k_eff), outers=int(ref.outer_iterations),
                      inners=int(ref.inner_iterations), tol=tol_ref,
                      seconds=float(ref.solve_seconds))


# --- reporting ----------------------------------------------------------------

def print_table(result):
    rows = result["rows"]
    print(f"\n# device: {result['device']['device']}   tolerances: {result['tolerances']}")
    for section in ("cold", "eigen"):
        sec = [r for r in rows if r["section"] == section]
        if not sec:
            continue
        print(f"\n## {section}")
        for case in dict.fromkeys(r["case"] for r in sec):
            crow = [r for r in sec if r["case"] == case]
            base = next(r for r in crow if r["label"] in ("jacobi", "neumann-d0"))
            best = min(crow, key=lambda r: r["t"])
            print(f"\n{case} (cells={crow[0]['cells']}); speed-up = t({base['label']}) / t")
            for r in crow:
                spd = base["t"] / r["t"]
                if section == "cold":
                    acc = (f"diff={r['rel_diff_vs_jacobi']:.1e} res={r['rel_residual']:.1e}"
                           + ("" if r["converged"] else " NOT CONVERGED"))
                    cnt = f"its={r['iterations']:6d}"
                else:
                    flag = "" if r["k_agrees"] else "  <-- k MOVED"
                    pub = (f" ({r['dk_pcm_vs_published']:+7.1f} pcm vs published)"
                           if "dk_pcm_vs_published" in r else "")
                    acc = (f"k={r['k_eff']:.7f} dk={r['dk_pcm']:+8.4f} pcm vs jacobi-tight{pub}"
                           + ("" if r["converged"] else " NOT CONVERGED") + flag)
                    cnt = f"outers={r['outers']:4d} inners={r['inners']:6d}"
                print(f"  {r['label']:14s} | {acc} | {cnt} applies={r['applies']:7d} | "
                      f"t={r['t']:9.4f}s  x{spd:5.2f}" + ("  *fastest" if r is best else ""))
                rt, bt = r.get("tight"), base.get("tight")
                if rt and bt:
                    print(f"  {'  @ref tol':14s} | dk={rt['dk_pcm']:+8.4f} pcm"
                          + ("" if rt["k_agrees"] else "  <-- k MOVED")
                          + ("" if rt["converged"] else " NOT CONVERGED")
                          + f" | outers={rt['outers']:4d} inners={rt['inners']:6d} "
                          f"applies={rt['applies']:7d} | t={rt['t']:9.4f}s  "
                          f"x{bt['t'] / rt['t']:5.2f} (single run)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--preset", choices=list(PRESETS), default="gpu")
    ap.add_argument("--sections", nargs="+", choices=["cold", "eigen"],
                    default=["cold", "eigen"])
    ap.add_argument("--cold-sizes", nargs="*", type=int)
    ap.add_argument("--iaea-meshes", nargs="*", type=int)
    ap.add_argument("--hpmr-meshes", nargs="*", help="REFINE:NZ, e.g. 4:50 8:100")
    ap.add_argument("--degrees", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tol-k", type=float, default=1e-8)
    ap.add_argument("--tol-source", type=float, default=1e-7)
    ap.add_argument("--cold-rtol", type=float, default=1e-10)
    ap.add_argument("--k-agree", type=float, default=2e-8)
    ap.add_argument("--break-degree", type=int, default=None,
                    help="solve this degree 1e4x looser on purpose (must be flagged)")
    ap.add_argument("--output", help="write JSON here (rewritten after every case)")
    ap.add_argument("--summarize", metavar="JSON", help="print the table of a stored record")
    args = ap.parse_args()

    if args.summarize:
        print_table(json.loads(Path(args.summarize).read_text()))
        return

    preset = PRESETS[args.preset]
    cold = preset["cold"] if args.cold_sizes is None else args.cold_sizes
    iaea = preset["iaea"] if args.iaea_meshes is None else args.iaea_meshes
    hpmr = (preset["hpmr"] if args.hpmr_meshes is None
            else [tuple(int(v) for v in s.split(":")) for s in args.hpmr_meshes])
    tol = dict(tol_k=args.tol_k, tol_source=args.tol_source)
    tol_ref = dict(tol_k=args.tol_k / 10, tol_source=args.tol_source / 10)
    xp = get_backend(args.device)
    result = dict(script=str(Path(__file__).relative_to(REPO)), argv=sys.argv[1:],
                  provenance=provenance(), device=device_info(xp),
                  tolerances=dict(eigen=tol, eigen_reference=tol_ref, cold_rtol=args.cold_rtol,
                                  k_agree=args.k_agree),
                  repeats=args.repeats, degrees=args.degrees, rows=[], references=[])
    log(f"device {result['device']['device']}; provenance "
        f"{result['provenance'].get('git_head') or result['provenance'].get('stage_provenance')}")

    def save():
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=1) + "\n")

    t_start = time.perf_counter()
    if "cold" in args.sections and cold:
        result["rows"] += cold_section(xp, cold, args.degrees, args.repeats, args.cold_rtol)
        save()
    if "eigen" in args.sections:
        cases = [("iaea3d", r, None) for r in iaea] + [("hpmr3d", r, nz) for r, nz in hpmr]
        for case, mesh, nz in cases:
            t0 = time.perf_counter()
            prob, meta = build_problem(case, mesh, nz)
            log(f"{meta['name']}: built {prob['grid'].n_cells} cells "
                f"in {time.perf_counter() - t0:.1f}s")
            rows, ref = eigen_case(prob, meta, args.device, args.degrees, args.repeats,
                                   tol, tol_ref, args.k_agree, args.break_degree)
            result["rows"] += rows
            result["references"].append(ref)
            result["elapsed_seconds"] = time.perf_counter() - t_start
            save()
            del prob
            if xp is not np:
                xp.get_default_memory_pool().free_all_blocks()
    result["elapsed_seconds"] = time.perf_counter() - t_start
    save()
    print_table(result)
    moved = [r["case"] + " " + r["label"] for r in result["rows"]
             if r["section"] == "eigen" and not r["k_agrees"]]
    log(f"done in {result['elapsed_seconds']:.1f}s; k moved in: {moved or 'none'}")


if __name__ == "__main__":
    main()
