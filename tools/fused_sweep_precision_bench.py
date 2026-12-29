"""Fused S_N sweep (garnet._fused_sweep) in double against single precision.

    python -m tools.fused_sweep_precision_bench CASE [CASE ...] [repeat=20]

CASE: ``takeda:N`` (Takeda model 1, N triangle rows per 5 cm, 5 cm planes,
SCB, 4 polar x 64 azimuths) or ``hpmr:R:SCHEME`` (pin-resolved HP-MR, refine
R, 20 planes, SCHEME scb|step, 2 polar x 16 azimuths, P2 scattering).

The 2D/1D solver's planar solver is built as in tools/bench_takeda.py /
tools/bench_2d1d_hpmr.py, one sweep runs through the normal path (so the
levels engine owns its buffers), then the fused kernel alone is timed with
CUDA events on those buffers:

* ``fp64``: the production kernel, as is;
* ``fp32``: the same source text compiled with every ``double`` as ``float``
  (float literals, float scalar arguments), on float32 copies of psi, the
  source and the geometry tables -- an upper bound on what single-precision
  sweeps can gain, since the surrounding reductions are left out.

Reported per case and precision: ms per sweep (best of ``repeat``), the
effective bandwidth of the angular-flux write + source read + one upwind read
per face (GB/s), registers per thread and the device's copy bandwidth for
scale, plus the fp32 error against fp64 (max relative psi error, max relative
scalar-flux error). Also the parallelism the kernel sees: thread blocks
(directions x independent planes), levels per block, mean cells per level.

Throwaway measurement tool; no solver code depends on it.
"""

from __future__ import annotations

import json
import re
import sys
import warnings

import numpy as np


def _solver(case):
    from garnet.sn_2d1d import TriSN2D1DSolver
    warnings.filterwarnings("ignore")
    kind, *a = case.split(":")
    if kind == "takeda":
        from garnet.benchmarks.takeda import build_takeda1
        p = build_takeda1(case=2, refine=int(a[0]), dz=5.0)
        return TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                               axial_bc="vacuum", n_polar=4, n_azi=64, scheme="scb", scb_form="cell",
                               engine="levels", device="gpu", sweep="fused",
                               cmfd_solver="mg")
    if kind == "hpmr":
        from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins
        p, _ = build_hpmr3d_pins(refine=int(a[0]), nz=20, drum_angle_deg=0.0)
        return TriSN2D1DSolver(p.grid, p.materials, p.material_map, axial_bc="vacuum",
                               active=p.active, mix_material=p.mix_material,
                               mix_weight=p.mix_weight, n_polar=2, n_azi=16,
                               scheme=a[1], scb_form="cell", engine="levels", device="gpu",
                               sweep="fused", scattering_order=2, cmfd_solver="mg",
                               quadrature_check="warn")
    raise SystemExit(f"unknown case {case!r}")


def _float_source(code):
    code = code.replace("double", "float")
    code = re.sub(r"(?<![\w.])(\d+\.\d*)(?![\w.])", r"\1f", code)   # 0.0 -> 0.0f
    return code.replace("fabs(", "fabsf(")


def _time(cp, fn, repeat):
    fn()
    cp.cuda.Stream.null.synchronize()
    best = np.inf
    for _ in range(repeat):
        t0, t1 = cp.cuda.Event(), cp.cuda.Event()
        t0.record()
        fn()
        t1.record()
        t1.synchronize()
        best = min(best, cp.cuda.get_elapsed_time(t0, t1) * 1e-3)
    return best


def bench(case, repeat):
    import cupy as cp
    from garnet import _fused_sweep as fsm
    s = _solver(case)
    p = s.planar
    xp = p.xp
    g = p.G - 1                                      # thermal group: largest Sigma_t
    src0 = xp.asarray(np.where(p._act_flat, 1.0, 0.0) * p.st[g].reshape(-1))
    if p._aniso:
        ang = p._expand(xp.zeros((len(p._mom_l), p.N)))
        p._sweep_aniso_dev(g, src0, ang)
    else:
        p._sweep_dev(g, src0)
    f = p._fused
    per_dir = bool(p._aniso or (p.scheme == "step" and p._ang_src))
    bufs = p._bufs
    src = bufs["rhs_ang"] if per_dir else bufs["rhs"]
    psi = bufs["psi"]
    n = p._scb["K"] if f.scb else p.N
    nco = f.nco if f.scb else 1
    stride = n if per_dir else 0
    # ---- fp64: the production launcher -------------------------------------
    t64 = _time(cp, lambda: f.run(g, psi, src, per_dir), repeat)
    psi64 = psi.copy()
    k64 = f._kernel
    # ---- fp32: same source, float everywhere -------------------------------
    if f.scb:
        code = (fsm._SCB_KERNEL.replace("__NCO__", str(f.nco))
                .replace("__NAX__", str(f.geo["nax"]))
                .replace("__AXI__", "1" if f.geo["axi"] else "0"))
        k32 = cp.RawModule(code=_float_source(code)).get_function("scb_sweep")
    else:
        code = fsm._STEP_KERNEL.replace("__NF__", str(f.F))
        k32 = cp.RawModule(code=_float_source(code)).get_function("step_sweep")
    f32 = np.float32
    psi32 = cp.zeros(psi.size, cp.float32)
    src32 = src.astype(cp.float32)
    st32 = f._sigma_t(g).astype(cp.float32)
    dirs32, nrm32 = f.dirs.astype(cp.float32), f.nrm.astype(cp.float32)
    gm = f.geo
    if f.scb:
        args = (f.order, f.ptr, f.nlev, np.int32(f.lstride), np.int32(n), dirs32, f.ctype,
                f.ext_nbr, f.ax_nbr, nrm32, f.wloc, f.axs.astype(cp.float32), st32,
                src32, np.int64(stride), psi32, f32(gm["h2"]), f32(gm["hi"]),
                f32(gm["Acap"]), f32(gm["Vc"]))
    else:
        args = (f.order, f.ptr, f.nlev, np.int32(f.lstride), np.int32(p.N),
                np.int32(gm["nz"]), dirs32, f.nbr, nrm32, st32, src32, np.int64(stride),
                psi32, f32(gm["alat"]), f32(gm["aax"]), f32(gm["measure"]),
                np.int32(f.nact))
    args = args + (np.int32(f.nparts),)
    blocks = {}
    for kern, name in ((k64, "fp64"), (k32, "fp32")):
        limit = int(getattr(kern, "max_threads_per_block", f.block))
        blocks[name] = max(32, min(f.block, limit) // 32 * 32)
    t32 = _time(cp, lambda: k32((f.M * f.nparts,), (blocks["fp32"],), args), repeat)
    # ---- accuracy: psi and the scalar flux (direction weights) -------------
    P64 = psi64.reshape(f.M, -1)
    P32 = psi32.reshape(f.M, -1).astype(cp.float64)
    w = xp.asarray(np.asarray(p.w, float))[:, None]
    phi64, phi32 = (w * P64).sum(0), (w * P32).sum(0)
    scale = float(cp.abs(P64).max())
    err_psi = float(cp.abs(P32 - P64).max()) / scale
    big = cp.abs(phi64) > 1e-6 * float(cp.abs(phi64).max())
    err_phi = float((cp.abs(phi32 - phi64)[big] / cp.abs(phi64)[big]).max())
    # ---- bandwidth ------------------------------------------------------------
    updates = f.M * f.nact * nco                     # angular-flux values written
    faces = 3                                        # upwind reads, upper estimate
    bytes_per = {"fp64": 8, "fp32": 4}
    src_reads = (f.M * n) if per_dir else n
    out = dict(case=case, directions=int(f.M), cells=int(f.nact), corners=int(nco),
               blocks=int(f.M * f.nparts), planes=int(f.nparts),
               levels_per_block=float(np.mean(f.h_nlev)),
               cells_per_level=float(f.nact / f.nparts / np.mean(f.h_nlev)),
               per_direction_source=per_dir)
    copy = cp.empty_like(psi)
    tcopy = _time(cp, lambda: cp.copyto(copy, psi), repeat)
    out["copy_GBps"] = 2 * psi.nbytes / tcopy / 1e9
    for name, t, kern in (("fp64", t64, k64), ("fp32", t32, k32)):
        b = bytes_per[name]
        traffic = b * (updates * (1 + faces) + src_reads)
        out[name] = dict(ms=t * 1e3, GBps=traffic / t / 1e9,
                         ns_per_update=t / updates * 1e9,
                         regs=int(getattr(kern, "num_regs", -1)), block=blocks[name])
    out["speedup_fp32"] = t64 / t32
    out["fp32_err_psi"], out["fp32_err_phi"] = err_psi, err_phi
    return out


def main(argv):
    repeat = 20
    cases = []
    for a in argv:
        if a.startswith("repeat="):
            repeat = int(a.split("=", 1)[1])
        else:
            cases.append(a)
    for c in cases:
        r = bench(c, repeat)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
