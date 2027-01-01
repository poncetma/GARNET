"""Coupled neutronics/thermal transient of the HP-MR: a control-drum manoeuvre.

    python examples/hpmr_coupled_transient.py [--refine 6] [--groups 11]
        [--t-end 120] [--dt 0.05] [--dt-thermal 0.5] [--device auto] [--nz 0]
        [--quasistatic-shape-dt 2.0] [--shape-method iqs]
        [--adjoint-every 5]

Starts from the converged coupled steady state at rated power, withdraws the
control drums a few degrees over a few seconds, and marches both physics
together: the neutronics on the prompt/delayed clock, the temperature on its
own much slower one.

**What the answer looks like, and why.** The fuel's thermal time constant is
rho*cp/h ~ 268 s, while the drum manoeuvre takes seconds. So the power runs up
on the delayed-neutron clock long before the fuel has warmed enough for Doppler
to answer, and the excursion is arrested slowly over minutes rather than
promptly. That separation of time scales is the whole reason the coupling is
worth doing -- and the reason ``--dt-thermal`` can be several neutronics steps
without changing the answer (backward Euler on the conduction side is
unconditionally stable, so the thermal step is chosen by accuracy, not by
stability).

This is also the script to time on a GPU: it reports wall time per neutronics
step, which is the number that decides whether a realistic transient is minutes
or hours. See ``notebooks/colab_hpmr_coupled_transient.ipynb``.

With ``--quasistatic-shape-dt``, amplitude and precursors still advance at
``--dt`` but the expensive spatial diffusion shape is corrected only at the
requested cadence. IQS retains the time derivative and spatial precursor
history. Guarded adaptive IQS is the preferred HP-MR production method: by
default a projected shape defect forces an early correction or, above the hard
threshold, a full-diffusion fine-step fallback. Use ``--unguarded-iqs`` only
for fixed-cadence benchmark comparisons. ``--shape-method adiabatic`` selects
instantaneous eigen shapes.
Omit the quasi-static option to retain the full transient-diffusion reference.
``--tol-step`` tightens the diffusion step's fixed point (a reference run);
the ``--json`` record carries a ``provenance`` block (commit, host, dates,
versions, effective ``tol_step``).
"""

import argparse
import inspect
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from garnet import TransientSolver
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import HPMR_KINETICS
from garnet.benchmarks.hpmr_thermal import (RATED_POWER_W,
                                           hpmr_angle_for_dollars,
                                           build_hpmr_coupling,
                                           hpmr_drum_ramp, hpmr_endfb8_builtin,
                                           sink_coefficient)
from garnet import quasistatic_coupled_transient
from garnet.coupling import coupled_transient

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--refine", type=int, default=4)
ap.add_argument("--nz", type=int, default=0, help="0 = the 2D radial core")
ap.add_argument("--groups", choices=("2", "11"), default="11")
ap.add_argument("--t-end", type=float, default=60.0, help="seconds")
ap.add_argument("--dt", type=float, default=0.05, help="neutronics step, s")
ap.add_argument("--dt-thermal", type=float, default=0.5, help="thermal step, s")
ap.add_argument("--drum-from", type=float, default=90.0,
                help="starting drum angle (0 deg = arc inserted)")
ap.add_argument("--dollars", type=float, default=0.25,
                help="reactivity to insert, in dollars. The end angle is found "
                     "by measuring the worth curve, because degrees are not a "
                     "fixed reactivity: the drum has almost no worth left above "
                     "~150 deg, so the old 150->153 deg default was 0.05 $ and "
                     "moved the fuel by hundredths of a kelvin.")
ap.add_argument("--drum-to", type=float, default=None,
                help="override the end angle and ignore --dollars")
ap.add_argument("--t-start", type=float, default=1.0, help="manoeuvre start, s")
ap.add_argument("--t-ramp", type=float, default=4.0, help="manoeuvre duration, s")
ap.add_argument("--n-angles", type=int, default=13)
ap.add_argument("--device", default="auto")
ap.add_argument("--profile", action="store_true",
                help="collect CUDA-event/CPU phase timings and counters")
ap.add_argument("--quasistatic-shape-dt", type=float, default=None,
                help="use adiabatic quasi-static treatment and update the "
                     "spatial shape at this cadence in seconds")
ap.add_argument("--adjoint-every", type=int, default=1,
                help="quasi-static adjoint refresh cadence in shape updates")
ap.add_argument("--shape-method", choices=("iqs", "adiabatic"), default="iqs",
                help="time-dependent IQS (default) or instantaneous eigen shape")
ap.add_argument("--residual-tol", type=float, default=None,
                help="force an early shape update above this projected defect "
                     "(guarded IQS default: 0.002)")
ap.add_argument("--fallback-residual", type=float, default=None,
                help="use full diffusion for an interval above this defect "
                     "(guarded IQS default: 0.01)")
ap.add_argument("--iqs-predictor-tol", type=float, default=None,
                help="reject and halve an IQS shape interval when the corrector "
                     "disagrees with the amplitude march by this relative amount "
                     "(guarded IQS default: 0.02; re-checked on the GH200 under the "
                     "predictor-corrector IQS, where 0.01 and 0.02 never bind; see "
                     "vv/studies/hpmr-iqs-gh200)")
ap.add_argument("--unguarded-iqs", action="store_true",
                help="disable the preferred HP-MR IQS residual, fallback, and "
                     "predictor guards for fixed-cadence benchmark comparisons")
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--central", choices=("air", "streaming"), default="streaming",
                help="the empty central cell of the 3D core: free flight between its "
                     "walls (garnet.cavity), or meshed as air, as the records until "
                     "31 December 2026 (vv/studies/hpmr-iqs-gh200)")
ap.add_argument("--json", default=None,
                help="write the run record (arguments, power/temperature "
                     "histories, counters and IQS shape/fallback events) here")
ap.add_argument("--progress", default=None,
                help="full diffusion only: append 't P/P0' after every accepted "
                     "step, so a reference cut off by a time limit keeps its history")
ap.add_argument("--tol-step", type=float, default=None,
                help="within-step fixed-point tolerance of the diffusion step "
                     "(TransientSolver.solve tol_step). Full diffusion: every "
                     "step. IQS: the shape solves and full-diffusion fallbacks. "
                     "Default: the library default, as production runs use it")
args = ap.parse_args()
started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
if args.progress is not None and args.quasistatic_shape_dt is not None:
    ap.error("--progress applies to the full-diffusion reference only")

guarded_iqs = (args.quasistatic_shape_dt is not None
               and args.shape_method == "iqs" and not args.unguarded_iqs)
if guarded_iqs:
    if args.residual_tol is None:
        args.residual_tol = 2e-3
    if args.fallback_residual is None:
        args.fallback_residual = 1e-2
    if args.iqs_predictor_tol is None:
        args.iqs_predictor_tol = 2e-2
elif args.unguarded_iqs and any(value is not None for value in (
        args.residual_tol, args.fallback_residual, args.iqs_predictor_tol)):
    ap.error("--unguarded-iqs cannot be combined with explicit IQS guards")

three_d = args.nz > 0
mats = hpmr_endfb8_builtin(three_d=three_d) if args.groups == "11" else None
build = ((lambda a: hpmr_problem(args.refine, args.nz, drums=a, data=mats or "placeholder",
                                 central=args.central))
         if three_d else
         (lambda a: hpmr_problem(args.refine, drums=a, data=mats or "placeholder")))

t_build = time.perf_counter()
if args.drum_to is None:
    args.drum_to, achieved_pcm = hpmr_angle_for_dollars(
        args.drum_from, args.dollars, refine=args.refine, nz=args.nz,
        materials=mats, device=args.device, with_worth=True,
        central=args.central if three_d else None)
    args.dollars = achieved_pcm / 1e5 / float(HPMR_KINETICS.beta.sum())
    insertion = f"{args.dollars:+.3f} $ actually inserted"
else:
    insertion = "angle override; reactivity not measured"
problem = build(args.drum_from)
ctx = build_hpmr_coupling(problem, device=args.device)
problem_at = hpmr_drum_ramp(problem, angle_from=args.drum_from,
                            angle_to=args.drum_to, t_start=args.t_start,
                            t_ramp=args.t_ramp, n_angles=args.n_angles,
                            refine=args.refine, nz=args.nz, materials=mats)
t_build = time.perf_counter() - t_build

n_cells = int(np.count_nonzero(problem.active))
n_steps = int(round(args.t_end / args.dt))
tau = ctx.thermal_materials[1].heat_capacity / sink_coefficient()

print(f"HP-MR coupled transient — {'3D' if three_d else '2D'}, refine {args.refine}"
      f"{f', nz {args.nz}' if three_d else ''}, "
      f"{ctx.materials[1].n_groups} groups, {n_cells:,} active cells")
print(f"  drums {args.drum_from:g}° → {args.drum_to:.2f}° over {args.t_ramp:g} s "
      f"starting at t = {args.t_start:g} s   "
      f"({insertion})   "
      f"({RATED_POWER_W/1e6:g} MWt rated)")
print(f"  {args.t_end:g} s at dt = {args.dt:g} s → {n_steps:,} neutronics steps; "
      f"thermal step {args.dt_thermal:g} s")
print(f"  fuel thermal time constant rho*cp/h = {tau:.0f} s "
      f"({tau/args.t_end:.1f}x the run length)\n")

step_options = {} if args.tol_step is None else {"tol_step": args.tol_step}
tol_step = (args.tol_step if args.tol_step is not None else
            inspect.signature(TransientSolver.solve).parameters["tol_step"].default)
print(f"  diffusion step tol_step {tol_step:g}"
      f"{'' if args.tol_step is not None else ' (library default)'}\n")

t0 = time.perf_counter()
if args.quasistatic_shape_dt is None:
    on_step = None
    if args.progress is not None:
        progress = open(args.progress, "a", buffering=1)

        def on_step(t, _flux, power, _temperature):
            progress.write(f"{t:.6f} {float(power):.12e}\n")
    res = coupled_transient(
        ctx, t_end=args.t_end, dt=args.dt,
        dt_thermal=args.dt_thermal, problem_at=problem_at,
        verbose=not args.quiet, profile=args.profile, on_step=on_step,
        transient_kwargs=step_options or None)
    mode = "full diffusion"
else:
    res = quasistatic_coupled_transient(
        ctx, t_end=args.t_end, dt=args.dt,
        dt_thermal=args.dt_thermal, problem_at=problem_at,
        shape_dt=args.quasistatic_shape_dt,
        adjoint_every=args.adjoint_every, shape_method=args.shape_method,
        residual_tol=args.residual_tol,
        fallback_residual=args.fallback_residual,
        iqs_predictor_tol=args.iqs_predictor_tol,
        iqs_kwargs=step_options or None,
        profile=args.profile, verbose=not args.quiet)
    guard_label = "guarded adaptive, " if guarded_iqs else ""
    mode = (f"{guard_label}{args.shape_method} quasi-static, shape dt "
            f"{args.quasistatic_shape_dt:g} s")
wall = time.perf_counter() - t0

print(f"\n  {'steady state (before t=0)':<32}: {res.steady.iterations} coupling "
      f"iterations, {res.steady.seconds:.1f} s")
print(f"  {'k_eff at the initial state':<32}: {res.k0:.6f}")
print(f"  {'transient treatment':<32}: {mode}")
print(f"  {'peak P/P0':<32}: {res.power.max():.4f} at t = "
      f"{res.times[int(np.argmax(res.power))]:.2f} s")
print(f"  {'final P/P0':<32}: {res.power[-1]:.4f}")
print(f"  {'fuel temperature rise':<32}: "
      f"{res.mean_temperature[-1] - res.mean_temperature[0]:+.2f} K mean, "
      f"{res.peak_temperature[-1] - res.peak_temperature[0]:+.2f} K peak")
print(f"  {'peak fuel temperature':<32}: {res.peak_temperature.max():.1f} K")

print(f"\n  {'problem build + drum frames':<32}: {t_build:.1f} s")
print(f"  {'transient':<32}: {wall:.1f} s  ({res.steps:,} steps, "
      f"{1000 * wall / max(res.steps, 1):.1f} ms/step)")
print(f"  {'device':<32}: {res.device}")
if args.quasistatic_shape_dt is not None:
    shape_solves = res.counters["iqs_shape_solves" if args.shape_method == "iqs"
                               else "forward_shape_solves"]
    print(f"  {'shape / adjoint solves':<32}: "
          f"{shape_solves} / "
          f"{res.counters['adjoint_eigen_solves']}")
    if res.predictor_disagreement.size:
        i = int(np.argmax(res.predictor_disagreement))
        print(f"  {'max IQS predictor disagreement':<32}: "
              f"{100 * res.predictor_disagreement[i]:.1f}% at "
              f"t = {res.predictor_disagreement_times[i]:.2f} s")
if res.phase_seconds:
    print("\n  transient phase timings (overlap-free CUDA events on GPU):")
    for name, value in sorted(res.phase_seconds.items()):
        print(f"    {name:<28} {value:9.3f} s")
    print("  counters:")
    for name, value in sorted(res.counters.items()):
        print(f"    {name:<28} {value:,}")

# A compact trace, so a headless run still shows the shape.
print()
lo, hi = res.power.min(), res.power.max()
span = (hi - lo) or 1.0
for j in np.linspace(0, len(res.times) - 1, min(21, len(res.times))).astype(int):
    bar = "#" * int(round(46 * (res.power[j] - lo) / span))
    print(f"  t = {res.times[j]:7.2f} s   P/P0 = {res.power[j]:7.4f}   "
          f"T_fuel = {res.mean_temperature[j]:7.2f} K  {bar}")

if args.groups != "11":
    print("\n(placeholder 2-group cross sections: illustrative, not predictive)")


def provenance():
    """Which code, where and when: enough to tie a record to its source state.

    A staged snapshot has no .git; slurm/stage_and_submit_hpmr_iqs_gh.sh writes
    the commit and the uncommitted changes to PROVENANCE.txt at its root.
    """
    repo = Path(__file__).resolve().parents[1]
    out = dict(started=started, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               host=platform.node(), argv=sys.argv, repo=str(repo),
               slurm_job_id=os.environ.get("SLURM_JOB_ID"),
               slurm_partition=os.environ.get("SLURM_JOB_PARTITION"),
               python=platform.python_version(), numpy=np.__version__,
               tol_step=tol_step)
    staged = repo / "PROVENANCE.txt"
    if staged.exists():
        text = staged.read_text()
        out["provenance_txt"] = text
        out["commit"] = next((line.split()[1] for line in text.splitlines()
                              if line.startswith("commit:")), None)
    else:
        try:
            out["commit"] = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                text=True, timeout=30).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            out["commit"] = None
    try:
        import scipy
        out["scipy"] = scipy.__version__
        import cupy
        out["cupy"] = cupy.__version__
    except ImportError:
        pass
    return out


if args.json is not None:
    import json

    record = dict(args=vars(args), provenance=provenance(),
                  mode=mode, insertion=insertion, k0=res.k0,
                  device=res.device, steps=res.steps, build_seconds=t_build,
                  transient_seconds=wall, times=res.times, power=res.power,
                  mean_temperature=res.mean_temperature,
                  peak_temperature=res.peak_temperature,
                  counters=res.counters, phase_seconds=res.phase_seconds)
    for name in ("shape_update_times", "shape_update_reasons", "fallback_times",
                 "predictor_disagreement_times", "predictor_disagreement",
                 "residual_times", "shape_residual"):
        if hasattr(res, name):
            record[name] = getattr(res, name)
    with open(args.json, "w") as f:
        json.dump(record, f, indent=1,
                  default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
