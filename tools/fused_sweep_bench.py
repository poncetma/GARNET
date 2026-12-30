"""GPU time per transport sweep: the levels engine against the fused sweep.

    python -m tools.fused_sweep_bench [case ...] [repeat=N] [out=FILE] [form=cell|corner]

Cases (default all): ``r32`` -- the 2-D pin-resolved HP-MR at refine 32 of the
drum-rotation references (SCB, P2, n_polar 4, n_azi 16; 670k triangles),
``3d`` -- the 3-D pin-resolved core at refine 8, nz = 20 (SCB six corners,
P2, 3D n_polar 2, n_azi 16), ``planes`` -- the 20 stacked 2D/1D planes of
tools/moc_vs_sn_sweep_bench.py (refine 8, n_polar 2, n_azi 16; step and SCB,
P0). Each sweep is one group with the anisotropic source path where P2
applies (``_sweep_aniso_dev``), else ``_sweep_dev``; the fused angular flux is
checked against the levels one before timing. Mean of ``repeat`` sweeps after
a warm-up, synchronized. ``form``: the SCB form (default corner, the solver's); the
corner form sweeps P0, with a source per corner.
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np


def _time(fn, cp, repeat):
    fn()
    cp.cuda.Stream.null.synchronize()
    t = time.perf_counter()
    for _ in range(repeat):
        fn()
    cp.cuda.Stream.null.synchronize()
    return (time.perf_counter() - t) / repeat


def _pair(make, cp, repeat, label, aniso):
    rows = []
    out = {}
    for sweep in ("levels", "fused"):
        s = make(sweep)
        rng = np.random.default_rng(0)
        src = cp.asarray(rng.uniform(0.1, 1.0, s.N) * s._act_flat)
        g = s.G - 1
        if s._corner:
            q = cp.asarray(rng.uniform(0.1, 1.0, s._scb["K"] * s._nco))
            fn = (lambda s=s, q=q, g=g: s._corner_sweep(g, q))
        elif aniso:
            ang = cp.asarray(rng.normal(scale=0.02, size=(s.M, s.N)))
            fn = (lambda s=s, src=src, ang=ang, g=g: s._sweep_aniso_dev(g, src, ang))
        else:
            fn = (lambda s=s, src=src, g=g: s._sweep_dev(g, src))
        t_first = time.perf_counter()
        fn()
        cp.cuda.Stream.null.synchronize()
        t_first = time.perf_counter() - t_first
        out[sweep] = cp.asnumpy(s._bufs["psi"]).copy()
        dt = _time(fn, cp, repeat)
        cells = int(s._act_flat.sum())
        pool = cp.get_default_memory_pool().total_bytes() / 2**30
        rows.append(dict(case=label, form=s.scb_form, sweep=sweep, ms_per_sweep=1e3 * dt,
                         ns_per_update=1e9 * dt / (cells * s.M), cells=cells,
                         directions=int(s.M), first_sweep_s=t_first, pool_GB=pool))
        del s
        cp.get_default_memory_pool().free_all_blocks()
    err = float(np.abs(out["fused"] - out["levels"]).max() / np.abs(out["levels"]).max())
    for r in rows:
        r["max_rel_diff_psi"] = err
        r["speedup"] = rows[0]["ms_per_sweep"] / r["ms_per_sweep"]
        print(json.dumps(r), flush=True)
    if err > 1e-10:
        raise RuntimeError(f"{label}: fused sweep differs from levels by {err:.2e}")
    return rows


def main(argv):
    import cupy as cp
    from garnet.tri_sn import TriSNTransportSolver
    warnings.filterwarnings("ignore")
    opts = dict(form="corner", repeat="10", out="fused_sweep_bench.json")
    cases = []
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        else:
            cases.append(a)
    cases = cases or ["planes", "3d", "r32"]
    repeat = int(opts["repeat"])
    rows = []
    for case in cases:
        if case == "r32":
            from garnet.benchmarks.hpmr_core_pins import build_hpmr2d_pins
            p, _ = build_hpmr2d_pins(refine=32, drum_angle_deg=0.0)

            def make(sweep, p=p):
                return TriSNTransportSolver(
                    p.grid, p.materials, p.material_map, active=p.active,
                    mix_material=p.mix_material, mix_weight=p.mix_weight, n_polar=4,
                    n_azi=16, bc="vacuum", scheme="scb", scb_form=opts["form"], device="gpu", engine="levels",
                    scattering_order=2, sweep=sweep, lu_cache="group")
            rows += _pair(make, cp, repeat, "r32-2d-scb-P2", True)
        elif case == "3d":
            from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins
            p, _ = build_hpmr3d_pins(refine=8, nz=20)

            def make(sweep, p=p):
                return TriSNTransportSolver(
                    p.grid, p.materials, p.material_map, active=p.active,
                    mix_material=p.mix_material, mix_weight=p.mix_weight, n_polar=2,
                    n_azi=16, bc="vacuum", scheme="scb", scb_form=opts["form"], device="gpu", engine="levels",
                    scattering_order=2, sweep=sweep, level_cache="group",
                    lu_cache="group")
            rows += _pair(make, cp, repeat, "r8-nz20-3d-scb6-P2", True)
        elif case == "planes":
            from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins
            from garnet.sn_2d1d import TriSN2D1DSolver
            p, _ = build_hpmr3d_pins(refine=8, nz=20)
            for scheme in ("step", "scb"):
                def make(sweep, p=p, scheme=scheme):
                    return TriSN2D1DSolver(
                        p.grid, p.materials, p.material_map, active=p.active,
                        mix_material=p.mix_material, mix_weight=p.mix_weight,
                        n_polar=2, n_azi=16, scheme=scheme, scb_form=opts["form"] if scheme == "scb" else None, device="gpu",
                        axial_bc="vacuum", sweep=sweep).planar
                rows += _pair(make, cp, repeat, f"planes20-{scheme}-P0", False)
        else:
            raise SystemExit(f"unknown case {case!r}")
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    with open(opts["out"], "w") as f:
        json.dump(dict(device=dev, rows=rows), f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
