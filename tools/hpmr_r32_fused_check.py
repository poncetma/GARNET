"""Rerun a refine-32 drum-rotation reference (2-D pin-resolved HP-MR, S_N
P2 (4,16), SCB) with a chosen sweep and CMFD, and compare with the cache.

    python -m tools.hpmr_r32_fused_check ANGLE SWEEP CMFD [OUT_DIR] [REFINE]

SWEEP: levels | fused; CMFD: power | wielandt. The problem, quadrature and
tolerances (tol_k 1e-7, tol_source 1e-6) are those of
tools/hpmr_pin_reference.py, whose cached result
(garnet-sph-ref-net/sn-p2416_r<REFINE>_a<ANGLE>.npz) is the comparison:
k difference, and the per-cell fission rate nu Sigma_f phi summed over
groups, both normalized to unit total (RMS and maximum relative difference
over cells above 1e-3 of the peak). Writes OUT_DIR/r<REFINE>_a<ANGLE>_<SWEEP>_<CMFD>.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CACHE = "/data/scratch/shared/poncet_m/garnet-sph-ref-net"


def main(argv):
    from garnet.backend import asnumpy
    from garnet.benchmarks.hpmr_core_pins import build_hpmr2d_pins
    from garnet.tri_sn import TriSNTransportSolver

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    angle, sweep, cmfd = float(argv[0]), argv[1], argv[2]
    out = argv[3] if len(argv) > 3 else "r32_check"
    refine = int(argv[4]) if len(argv) > 4 else 32
    ref = np.load(os.path.join(CACHE, f"sn-p2416_r{refine}_a{angle:g}.npz"))
    p, _ = build_hpmr2d_pins(refine=refine, drum_angle_deg=angle)
    t0 = time.perf_counter()
    s = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=p.active,
                             mix_material=p.mix_material, mix_weight=p.mix_weight,
                             n_polar=4, n_azi=16, bc="vacuum", scheme="scb", scb_form="cell",
                             device="gpu", engine="levels", scattering_order=2,
                             sweep=sweep, cmfd_eigen=cmfd)
    t_setup = time.perf_counter() - t0
    r = s.solve(verbose=True, tol_k=1e-7, tol_source=1e-6)
    flux = asnumpy(r.flux)
    nsf = np.asarray(s.nsf)

    def fission(f):
        x = np.sum(nsf * f, axis=0)
        return x / x.sum()

    a, b = fission(flux), fission(ref["flux"])
    m = b > 1e-3 * b.max()
    rel = a[m] / b[m] - 1.0
    rec = dict(refine=refine, angle=angle, sweep=sweep, cmfd=cmfd, k=float(r.k_eff),
               k_ref=float(ref["k"]), dk_pcm=1e5 * (float(r.k_eff) - float(ref["k"])),
               converged=bool(r.converged), outers=int(r.outer_iterations),
               sweeps=int(r.n_sweeps), setup_s=t_setup, solve_s=float(r.solve_seconds),
               ref_seconds=float(ref["seconds"]), ref_outers=int(ref["outers"]),
               t_groups=s.t_groups, t_cmfd=s.t_cmfd, t_power=s.t_power,
               cmfd_retries=s.cmfd_retries,
               cmfd_detail=(s._wl_cmfd.iterations if s._wl_cmfd is not None else None),
               fission_rms_pct=100 * float(np.sqrt(np.mean(rel ** 2))),
               fission_max_pct=100 * float(np.abs(rel).max()))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"r{refine}_a{angle:g}_{sweep}_{cmfd}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
