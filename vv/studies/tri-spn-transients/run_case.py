"""SP_N/SDP_N transients on triangular lattices, on two V&V transients.

    PYTHONPATH=. python vv/studies/tri-spn-transients/run_case.py CASE OUT_DIR

Every case goes through the model API (``TriReactor.transient(method=...)``)
and writes OUT_DIR/CASE.json: k0, the power history, step sweeps, inner
iterations and timings, with the code's provenance.

* ``hpmr-<method>[-iqs|-abdf]``: the +0.5 $ HP-MR insertion of the GARNET vs
  FEMFFUSION study (tools/assess_garnet_vs_femffusion.py, case
  hpmr3d-transient): the hex-homogenized 3-D HP-MR, 11 groups, drums
  withdrawn, every fissile nu*Sigma_f scaled by 1 + eps(t), eps rising
  linearly to rho/(1 - rho) over 2 s, rho = 0.5 beta. Mesh r2 z30, BDF2,
  dt 0.025 s, tol_step 1e-7, steady tol_k 1e-7 / tol_source 1e-6, on the GPU:
  the settings of the stored GH200 diffusion record
  (vv/verification/code-to-code/garnet-vs-femffusion/data/perf/
  244330-20261103T112612-gpu-transient/gputr-r2z30-bdf2-dt0.025.json). Every
  method takes the rebalanced step of that record (rebalance, Anderson depth
  1, 6 scatter passes, 4000 sweeps). ``P_kappa`` is the power as that record
  and FEMFFUSION define it (kappa*Sigma_f-weighted), ``P`` GARNET's own
  (nu*Sigma_f-weighted source). ``-iqs``: quasi-static, shape every 0.1 s;
  ``-abdf``: adaptive BDF2, rtol 1e-4.
* ``hpmr-small-<method>-<device>[-iqs]``: the same insertion at r1 z10,
  dt 0.1 s, tol_step 1e-8: the GPU against the CPU.
* ``vver-r<refine>-<method>[-iqs]``: the VVER-440 "Ramp_hex" transient of
  FEMFFUSION (garnet.benchmarks.vver440, perturbation "ramp_hex"): the thermal
  absorption of two control-assembly positions ramps 0.118870 -> 0.016917 over
  [0, 1] s and back over [1, 2] s. 2-D, 2 groups, BDF2, dt 0.02 s to 3 s,
  tol_step 1e-7, the default Anderson step with 4000 sweeps, on the CPU.
  ``-iqs``: quasi-static, shape every 0.1 s (``-iqs0.05``: every 0.05 s).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

# the node-local copy a cluster job runs in (slurm/run_with_done.sh sets it),
# else the checkout this script sits in
REPO = os.environ.get("GARNET_REPO") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "tools")]

from garnet import AdaptiveBDF, QuasiStatic, TimeControl  # noqa: E402

HPMR_STEP = dict(rebalance=True, anderson_depth=1, max_sweeps=4000, scatter_subsweeps=6)


def _provenance():
    info = dict(node=platform.node(), machine=platform.machine(),
                python=platform.python_version(), when=time.strftime("%Y-%m-%dT%H:%M:%S"))
    prov = os.path.join(REPO, "PROVENANCE.txt")
    if os.path.isfile(prov):
        info["provenance"] = open(prov).read()
    else:
        try:
            info["commit"] = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                                            capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    try:
        import cupy
        info["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:          # no CuPy or no GPU
        pass
    return info


def _hpmr(refine, nz):
    import export_femffusion as ff
    from assess_garnet_vs_femffusion import _KappaPower
    from garnet.model import TriReactor
    p = ff.hpmr_core(refine, nz, geometry="former")     # that of the stored runs
    mats, kin = p.materials, ff.hpmr_benchmark_kinetics()
    # p.bc gives the z faces only; in-plane, every exposed face takes mask_bc
    z_bc = p.bc[2] if isinstance(p.bc, (tuple, list)) else p.bc
    core = TriReactor(p.grid, mats, p.material_map, active=p.active,
                      bc=(p.mask_bc, p.mask_bc, z_bc), mask_bc=p.mask_bc,
                      kinetics=kin, name="HP-MR")
    eps, ramp = ff.insertion_epsilon(0.5, kin), 2.0
    cache = {}

    def materials_at(t):
        factor = 1.0 + eps * min(max(t, 0.0) / ramp, 1.0)
        if factor not in cache:
            cache[factor] = ff.scale_production(mats, factor)
        return cache[factor]

    recorder = _KappaPower(dict(materials=mats, material_map=p.material_map, active=p.active))
    factor = lambda t: 1.0 + eps * np.minimum(np.maximum(t, 0.0) / ramp, 1.0)
    return core, materials_at, recorder, factor, dict(epsilon=eps, ramp=ramp, dollars=0.5)


def run(case):
    parts = case.split("-")
    rec = dict(case=case)
    if parts[0] == "hpmr":
        small = parts[1] == "small"
        if small:
            method, device = parts[2], parts[3]
            variant = parts[4] if len(parts) > 4 else None
            refine, nz, dt, tol_step = 1, 10, 0.1, 1e-8
            steady = dict(tol_k=1e-10, tol_source=1e-9)
        else:
            method, variant = parts[1], (parts[2] if len(parts) > 2 else None)
            device, refine, nz, dt, tol_step = "gpu", 2, 30, 0.025, 1e-7
            steady = dict(tol_k=1e-7, tol_source=1e-6)
        core, materials_at, recorder, factor, insertion = _hpmr(refine, nz)
        kw = dict(method=method, materials_at=materials_at, device=device,
                  steady_kwargs=steady)
        if method == "diffusion" and variant != "iqs":
            kw["precond_degree"] = 1          # as the stored record
        time_control = dict(scheme="bdf2")
        if variant == "iqs":                  # (no on_step: a full-transient setting)
            time_control["quasistatic"] = QuasiStatic(shape_dt=0.1)
            kw["iqs_kwargs"] = dict(HPMR_STEP, tol_step=tol_step)
            recorder = None
        else:
            kw.update(HPMR_STEP, tol_step=tol_step, on_step=recorder)
            if variant == "abdf":
                time_control["adaptive"] = AdaptiveBDF(rtol=1e-4)
        rec.update(benchmark="hpmr3d-transient", mesh=dict(refine=refine, nz=nz),
                   insertion=insertion, dt=dt, tol_step=tol_step, steady_kwargs=steady)
        t_end = 2.0
    elif parts[0] == "vver":
        from garnet.benchmarks import build_vver440
        refine, method = int(parts[1][1:]), parts[2]
        variant = parts[3] if len(parts) > 3 else None
        device, dt, tol_step = "cpu", 0.02, 1e-7
        steady = dict(tol_k=1e-10, tol_source=1e-9)
        p = build_vver440(refine=refine, perturbation="ramp_hex")
        core = p.to_model()
        kw = dict(method=method, at=p.problem_at, device=device, steady_kwargs=steady)
        time_control = dict(scheme="bdf2")
        step = dict(max_sweeps=4000, tol_step=tol_step)
        if variant is not None and variant.startswith("iqs"):
            # "iqs": a shape every 0.1 s; "iqs0.05": every 0.05 s
            shape_dt = float(variant[3:]) if len(variant) > 3 else 0.1
            time_control["quasistatic"] = QuasiStatic(shape_dt=shape_dt)
            kw["iqs_kwargs"] = step
            rec["shape_dt"] = shape_dt
        else:
            kw.update(step)
        recorder = None
        rec.update(benchmark="vver440-ramp_hex", mesh=dict(refine=refine), dt=dt,
                   tol_step=tol_step, steady_kwargs=steady)
        t_end = 3.0
    else:
        raise SystemExit(f"unknown case {case}")
    rec.update(method=method, variant=variant, device=device, t_end=t_end)
    t0 = time.perf_counter()
    res = core.transient(t_end, dt, time=TimeControl(**time_control), **kw)
    wall = time.perf_counter() - t0
    times, power = np.asarray(res.times, float), np.asarray(res.power, float)
    rec.update(k0=float(res.k0), t=times.tolist(), P=power.tolist(), wall=wall,
               solve_seconds=float(getattr(res, "solve_seconds", float("nan"))),
               steps=int(len(times) - 1),
               sweeps=[int(s) for s in (getattr(res, "step_iterations", None) or [])],
               inners=int(getattr(res, "total_inner_iterations", 0) or 0),
               rejected=int(getattr(res, "rejected_steps", 0) or 0))
    if recorder is not None and recorder.times:
        # P_kappa = P_nu / (1 + eps(t)) * R(t) / R(0), R the kappa/nu ratio of
        # the scalar flux (tools/assess_garnet_vs_femffusion.run_transient)
        r0 = recorder.ratio(res.steady.flux)
        ratio = np.interp(times[1:], recorder.times, recorder.ratios)
        rec["P_kappa"] = [1.0] + (power[1:] / factor(times[1:]) * ratio / r0).tolist()
    return rec


def main():
    case, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rec = run(case)
    rec["environment"] = _provenance()
    with open(os.path.join(out, case + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    P = rec["P"]
    print(f"{case}: k0 {rec['k0']:.8f}, P(end) {P[-1]:.6f}, max {max(P):.6f}, "
          f"{rec['steps']} steps, {sum(rec['sweeps'])} sweeps, {rec['wall']:.1f} s")


if __name__ == "__main__":
    main()
