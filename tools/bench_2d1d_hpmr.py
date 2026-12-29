"""2D/1D (planar S_N + axial diffusion) against full 3D S_N on the pin-resolved HP-MR.

One solve per call; the comparison is ``compare``:

    python -m tools.bench_2d1d_hpmr run METHOD [key=value ...]
    python -m tools.bench_2d1d_hpmr compare OUT_DIR

METHOD is ``2d1d`` (:class:`garnet.sn_2d1d.TriSN2D1DSolver`) or ``3d``
(:class:`garnet.tri_sn.TriSNTransportSolver` on the prisms). Keys (defaults):
refine=8 nz=20 angle=0 scheme=step npol=2 naz=16 order=2 device=gpu
cmfd=mg tol_k=1e-7 tol_source=1e-6 coupling=implicit relax=1 corners=2 axd=auto ceig=wielandt shift=0.03 cprec=auto gsolve=vcycle gsweeps=1 sweep=levels
ceig3=power axial=diffusion disc=fd restart= maxiter= coarse=1 cback=auto
out=bench_2d1d_out (corners: SCB axial corners of the 3D solve; 2 is corner
balance in z, 1 is step in z; axd: the 2D/1D ``axial_diffusion`` rule;
sweep: levels or fused (both methods); ceig3: the 3D solver's CMFD, power or
wielandt); axial: the 2D/1D axial solver (diffusion, sp3, sp5, sdp1, sdp2);
disc: its discretization, fd or nodal; restart, maxiter: the Wielandt CMFD's
FGMRES restart and cap (empty: the solver defaults, 60 / 400 since
2026-12-01; 20 / 200 before)).

``npol`` is the number of polar levels per hemisphere, in the planes and in the
3D solve (which sweeps both hemispheres): the same absolute polar cosines, and
the same azimuths. Data: the 11-group ENDF/B-8 pin
constants with P0-P5 moments (``build_hpmr3d_pins``), solved with P``order``
scattering and the true total; 2D/1D uses the out-scatter axial D.

Each run writes ``<tag>.json`` (k, iterations, component times, peak device
memory) and ``<tag>.npz`` (per-prism fission rate nu Sigma_f phi summed over
groups, the active mask and cell volumes).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np


def _opts(argv):
    o = dict(refine="8", nz="20", angle="0", scheme="step", npol="2", naz="16",
             order="2", device="gpu", cmfd="mg", tol_k="1e-7", tol_source="1e-6",
             coupling="implicit", relax="1", out="bench_2d1d_out", max_outer="300",
             corners="2", axd="auto", ceig="wielandt", shift="0.03", cprec="auto",
             gsolve="vcycle", gsweeps="", sweep="levels", ceig3="power",
             axial="diffusion", disc="fd", restart="", maxiter="", coarse="1",
             cback="auto", inner="auto", isweeps="1")
    for a in argv:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown key {k!r}")
        o[k] = v
    return o


def _tag(method, o):
    tag = (f"{method}_r{o['refine']}_nz{o['nz']}_a{float(o['angle']):g}_{o['scheme']}"
           f"_p{o['npol']}a{o['naz']}_P{o['order']}_{o['device']}")
    if method == "2d1d" and o["coupling"] != "implicit":
        tag += f"_{o['coupling']}{o['relax']}"
    if method == "2d1d" and o["axd"] != "auto":
        tag += f"_D{o['axd']}"
    if method == "2d1d" and o["axial"] != "diffusion":
        tag += f"_{o['axial']}"
    if method == "2d1d" and o["coarse"] != "1":
        tag += f"_cc{o['coarse']}" + (f"{o['cback']}" if o["cback"] != "auto" else "")
    if method == "2d1d" and o["disc"] != "fd":
        tag += f"_{o['disc']}"
    if method == "2d1d" and (o["restart"] or o["maxiter"]):
        tag += f"_rs{o['restart']}mi{o['maxiter']}"
    if method == "2d1d" and o["inner"] == "sweep":
        tag += f"_isw{o['isweeps']}"
    if method == "2d1d":
        tag += (f"_{o['ceig']}" + (f"{o['shift']}" if o["ceig"] == "wielandt" else "")
                + (f"_{o['cprec']}" if o["cprec"] != "auto" else "")
                + (f"_{o['gsolve']}" if o["gsolve"] != "vcycle" else "")
                + (f"_sw{o['gsweeps']}" if o["gsweeps"] else ""))
    if method == "3d" and o["scheme"] == "scb" and o["corners"] != "2":
        tag += f"_c{o['corners']}"
    if method == "3d" and o["ceig3"] != "power":
        tag += f"_{o['ceig3']}{o['shift']}"
    if o["sweep"] != "levels":
        tag += f"_{o['sweep']}"
    return tag


def _peak_mb(device):
    if device == "cpu":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    import cupy
    return cupy.get_default_memory_pool().total_bytes() / 2**20


def run(method, o):
    from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    refine, nz, angle = int(o["refine"]), int(o["nz"]), float(o["angle"])
    npol, naz, order = int(o["npol"]), int(o["naz"]), int(o["order"])
    t0 = time.perf_counter()
    p, _ = build_hpmr3d_pins(refine=refine, nz=nz, drum_angle_deg=angle)
    t_build = time.perf_counter() - t0
    common = dict(active=p.active, mix_material=p.mix_material, mix_weight=p.mix_weight,
                  scheme=o["scheme"], engine="levels" if o["device"] != "cpu" else None,
                  device=o["device"], scattering_order=order, cmfd_solver=o["cmfd"],
                  n_azi=naz, scb_form="cell")          # fused: cell form only
    t1 = time.perf_counter()
    if method == "2d1d":
        from garnet.sn_2d1d import TriSN2D1DSolver
        solver = TriSN2D1DSolver(p.grid, p.materials, p.material_map, axial_bc="vacuum",
                                 n_polar=npol, axial_coupling=o["coupling"],
                                 axial_diffusion=o["axd"], cmfd_eigen=o["ceig"],
                                 sweep=o["sweep"], axial_solver=o["axial"],
                                 cmfd_shift=float(o["shift"]), cmfd_precond=o["cprec"],
                                 axial_discretization=o["disc"],
                                 cmfd_coarsening=int(o["coarse"]),
                                 cmfd_coarse_backend=o["cback"],
                                 inner=o["inner"], inner_sweeps=int(o["isweeps"]),
                                 cmfd_options=dict(group_solve=o["gsolve"],
                                                   sweeps=int(o["gsweeps"]) if o["gsweeps"] else 1,
                                                   **({"restart": int(o["restart"])} if o["restart"] else {}),
                                                   **({"maxiter": int(o["maxiter"])} if o["maxiter"] else {})),
                                 **common)
        t_setup = time.perf_counter() - t1
        kw = {} if o["coupling"] == "implicit" else {"relaxation": float(o["relax"])}
        r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                         max_outer=int(o["max_outer"]), verbose=True, **kw)
        nsf = solver.from_stacked(solver.planar.nsf.reshape(solver.G, -1))
        extra = dict(timings=r.timings, inner_iterations=solver.inner_iterations,
                     cmfd_iterations=solver.cmfd_iterations,
                     drift_relaxation_switches=solver.drift_relaxation_switches,
                     k_history=list(r.k_history),
                     cmfd_detail=(solver._coarse.cmfd.iterations
                                  if getattr(solver, "_coarse", None) is not None
                                  else solver._stacked_cmfd.iterations
                                  if solver._stacked_cmfd is not None else None),
                     cmfd_cells=(solver._coarse.Nc if getattr(solver, "_coarse", None)
                                 is not None else int(solver.planar._act_flat.sum())),
                     cmfd_precond=solver.cmfd_precond,
                     cmfd_retries=solver.cmfd_retries,
                     cmfd_fallbacks=solver.cmfd_fallbacks,
                     transport_residual=r.transport_residual,
                     negative_source_cells=r.negative_source_cells,
                     cmfd_failures=r.cmfd_failures, axial_diffusion=solver.axial_diffusion)
        directions = solver.planar.M
    elif method == "3d":
        from garnet.tri_sn import TriSNTransportSolver
        solver = TriSNTransportSolver(p.grid, p.materials, p.material_map, bc="vacuum",
                                      n_polar=npol, level_cache="group",
                                      axial_corners=int(o["corners"]),
                                      sweep=o["sweep"], cmfd_eigen=o["ceig3"],
                                      cmfd_shift=float(o["shift"]),
                                      **common)
        t_setup = time.perf_counter() - t1
        r = solver.solve(tol_k=float(o["tol_k"]), tol_source=float(o["tol_source"]),
                         max_outer=int(o["max_outer"]), verbose=True)
        nsf = solver.nsf
        extra = dict(t_groups=solver.t_groups, t_cmfd=solver.t_cmfd, t_power=solver.t_power,
                     t_cmfd_parts=getattr(solver, "t_cmfd_parts", None),
                     cmfd_retries=solver.cmfd_retries,
                     cmfd_detail=(solver._wl_cmfd.iterations
                                  if solver._wl_cmfd is not None else None))
        directions = solver.M
    else:
        raise SystemExit("method must be 2d1d or 3d")
    flux = np.asarray(r.flux)
    fission = np.sum(np.asarray(nsf) * flux, axis=0)
    rec = dict(method=method, **{k: o[k] for k in ("refine", "nz", "angle", "scheme",
                                                   "npol", "naz", "order", "device",
                                                   "cmfd", "coupling", "relax",
                                                   "corners", "axd", "ceig", "shift",
                                                   "cprec", "gsolve", "gsweeps", "sweep",
                                                   "ceig3", "axial", "disc", "restart",
                                                   "maxiter", "coarse", "inner", "isweeps")},
               k=float(r.k_eff), converged=bool(r.converged), outers=int(r.outer_iterations),
               sweeps=int(r.n_sweeps), directions=int(directions),
               active_prisms=int(p.active.sum()), build_s=t_build, setup_s=t_setup,
               solve_s=float(r.solve_seconds), peak_mb=_peak_mb(o["device"]), **extra)
    out = Path(o["out"])
    out.mkdir(parents=True, exist_ok=True)
    tag = _tag(method, o)
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float))
    np.savez_compressed(out / f"{tag}.npz", fission=fission.astype(np.float64),
                        active=p.active, dz=p.grid.dz)
    print(json.dumps(rec, default=float), flush=True)


def compare(out_dir):
    """Pair every 2d1d record with the 3d record of the same mesh, angle and
    quadrature: k difference, drum worth, axial (layer) and radial
    (z-integrated, per cell) fission-rate shapes, and time."""
    out = Path(out_dir)
    recs = {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}

    def key(r):
        return tuple(r[k] for k in ("refine", "nz", "scheme", "npol", "naz", "order"))

    def shapes(stem):
        d = np.load(out / f"{stem}.npz")
        f, a = d["fission"], d["active"]
        f = np.where(a, f, 0.0)
        f = f / f.sum()
        axial = f.sum(axis=(0, 1, 2))
        radial = f.sum(axis=3)
        return f, axial, radial

    rows = []
    for stem, r in sorted(recs.items()):
        if r["method"] != "2d1d":
            continue
        ref = [s for s, q in recs.items() if q["method"] == "3d" and key(q) == key(r)
               and q["angle"] == r["angle"]]
        if not ref:
            continue
        q = recs[ref[0]]
        f, ax, rad = shapes(stem)
        f3, ax3, rad3 = shapes(ref[0])
        fuel = rad3 > 1e-3 * rad3.max()
        rel = (rad[fuel] - rad3[fuel]) / rad3[fuel]
        relz = (ax - ax3) / np.where(ax3 > 0, ax3, 1.0)
        rows.append(dict(case=stem, k_2d1d=r["k"], k_3d=q["k"],
                         dk_pcm=1e5 * (1 / q["k"] - 1 / r["k"]),
                         axial_max_pct=100 * float(np.max(np.abs(relz))),
                         radial_rms_pct=100 * float(np.sqrt(np.mean(rel**2))),
                         radial_max_pct=100 * float(np.max(np.abs(rel))),
                         t_2d1d=r["solve_s"], t_3d=q["solve_s"],
                         speedup=q["solve_s"] / r["solve_s"],
                         mb_2d1d=r["peak_mb"], mb_3d=q["peak_mb"]))
    for row in rows:
        print(json.dumps(row))
    worth = {}
    for r in recs.values():
        worth.setdefault((r["method"],) + key(r), {})[float(r["angle"])] = r["k"]
    for k_, ks in sorted(worth.items()):
        if 0.0 in ks and 180.0 in ks:
            print(f"worth {k_}: {1e5 * (1 / ks[0.0] - 1 / ks[180.0]):.1f} pcm")
    (out / "comparison.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "run":
        run(sys.argv[2], _opts(sys.argv[3:]))
    elif sys.argv[1] == "compare":
        compare(sys.argv[2])
    else:
        raise SystemExit(__doc__)
