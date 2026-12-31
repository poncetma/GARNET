> **Rendered report:** [transient-acceleration.pdf](transient-acceleration.pdf) (tables and plots from the stored records; `make` rebuilds it, there is no `make data`: the records are not recomputed).

# Transient acceleration reports

This directory records each independently benchmarked optimization from the
[transient performance implementation plan](../../../docs/transient_performance_plan.md).
Rejected experiments are retained here so that their numerical behavior and
cost are not rediscovered later.

The consolidated, rendered LRA verification/performance document is
[Adaptive, Variable-Order BDF for Coupled Reactor Transients](../../verification/code-to-code/lra2d-adaptive-bdf/lra2d-adaptive-bdf.pdf).

| Step | Experiment | Decision |
|---|---|---|
| 01 | [Raw-flux chronological initial guess](step-01-chronological-initial-guess.md) | Rejected |
| 02 | [Guard-aware adjoint reuse](step-02-adjoint-residual-reuse.md) | Accepted on CPU |
| 03a | [Persistent PCG workspaces](step-03a-persistent-pcg-workspaces.md) | CPU prerequisite accepted; GPU gate pending |
| 03b | [Fixed-block CUDA-graph PCG](step-03b-cuda-graph-pcg.md) | Implemented; CPU fallback verified, GPU gate pending |
| 04a | [FP32 polynomial preconditioning](step-04a-mixed-precision-preconditioning.md) | Accuracy accepted; revised GPU gate pending |
| 05a | [Monolithic multigroup transient solve](step-05a-monolithic-multigroup.md) | CPU prototype accepted; GPU gate pending |
| 07a | [BDF1--6 history, nonuniform steps, and event restart](step-07a-bdf-foundation.md) | CPU foundation accepted opt-in; adaptive controller pending |
| 07d | [Adaptive BDF width acceptance](step-07d-adaptive-bdf-cpu.md) | CPU checkpoint; fixed maximum order |
| 07e | [Full-state LRA defect and comparison contract](step-07e-lra-full-state-benchmark.md) | CPU accepted; automatic order and spatial gate pending |
| 07f | [LRA reflector erratum and control-worth resolution](step-07f-lra-control-discrepancy.md) | Discrepancy closed; corrected benchmark in reference envelope |
| 07g | [Automatic BDF order and matched-error backward Euler](step-07g-automatic-order-matched-be.md) | CPU accepted; 5.18x matched-error speedup |
| 07h | [Error-scaled rejected-step policy](step-07h-rejection-overhead.md) | Opt-in accepted; 5.6% practical-tolerance work reduction |
| 07i | [Adaptive BDF on moving HP-MR drums](step-07i-hpmr-adaptive-bdf.md) | Gate passed; rerun 2026-12-31 on the published core: 3.6--5.3x fewer inner iterations than 64-step BE, orders up to q=4 (Aug: q = 1--2) |
| 07j | [HP-MR speedup diagnosis and adaptive thermal coupling](step-07j-hpmr-speedup-and-coupling.md) | Coupled gates rerun 2026-12-31 on the published core: both pass; at matched power error BE needs 1.3x BDF5's inner work with 11 groups (Aug: BDF 5--6% slower); no BDF gain on temperature |
| 08a | [Adaptive/monolithic GPU readiness](step-08a-adaptive-bdf-gpu-readiness.md) | T4 quick gate complete; larger production gate pending |
| 09a | [Conservative Galerkin/CMFD prototype](step-09a-galerkin-cmfd-prototype.md) | Algebra accepted; spatial HP-MR path rejected |
| 10a | [Dynamic energy-mode acceleration](step-10a-energy-sweep-anderson.md) | CPU 1.51--1.60x; T4 polynomial 1.101x vs plain accepted opt-in |

## Published HP-MR geometry (2026-12-31)

`data/` and the PDF now hold the 07i cases and both 07j coupled gates on the
published core (commit `c37b725`; `run_cases.py <case> --rtols 1e-3 1e-4`,
`run_coupled.py <gate> --ref-steps 512`). The conclusions of 4 December stand:

- automatic BDF5 at rtol 1e-3 takes 14/2, 11/1 and 8/0 steps, with max power errors of
  3.2e-4, 3.1e-4 and 1.9e-4 (slow / fast / asymmetric), and 3.6 to 5.3 times fewer inner
  iterations than 64 backward-Euler steps;
- at matched power error adaptive BE needs 1.1 to 1.4 times the inner iterations of BDF5
  (rtol 1e-3, interpolated), 1.3 in the coupled 11-group gate;
- no BDF advantage in fuel temperature.

The two sections below describe the runs of 4 December on the former geometry; their
records are in the git history.

## 07i/07j rerun on current code (2026-12-04)

`run_cases.py <case>` reruns the 07i HP-MR problem (refine 2, 11 groups,
same trajectory and candidate settings, through the functions of
`examples/hpmr_bdf_cpu_benchmark.py`) on commit `409c1e3` (includes audit
O11/O12/O15 and the 4 December transient follow-ups, committed as `eac961a`)
and adds a tight time reference: fixed BDF2, 256 steps, `tol_step=1e-10`
(the 128-step run differs by ≤ 1.5e-5 in the first steps, ≤ 1.2e-6 at the
end). Records: `data/hpmr-bdf-{slow-symmetric,fast-symmetric,fast-asymmetric}.json`
(provenance, work counts, orders, power histories, errors).

| case | method, rtol | acc./rej. | orders 1/2/3/4 | inner its. | CPU s | max P err. vs ref |
|---|---|---:|---|---:|---:|---:|
| slow | fixed BE, 64 steps | 64/0 | 64 | 124,919 | 23.4 | 7.5e-5 |
| slow | adaptive BE, 1e-3 | 14/2 | 14 | 32,608 | 5.9 | 4.6e-4 |
| slow | automatic BDF5, 1e-3 | 14/3 | 7/4/3 | 34,666 | 9.1 | 2.2e-4 |
| slow | adaptive BE, 1e-4 | 33/3 | 33 | 71,398 | 21.8 | 1.7e-4 |
| slow | automatic BDF5, 1e-4 | 31/8 | 7/20/4 | 76,172 | 18.4 | 4.4e-5 |
| fast | fixed BE, 64 steps | 64/0 | 64 | 97,981 | 19.0 | 8.2e-5 |
| fast | adaptive BE, 1e-3 | 11/1 | 11 | 23,510 | 4.6 | 3.8e-4 |
| fast | automatic BDF5, 1e-3 | 11/1 | 4/4/2/1 | 23,118 | 4.5 | 2.7e-4 |
| fast | adaptive BE, 1e-4 | 30/2 | 30 | 56,357 | 12.4 | 1.3e-4 |
| fast | automatic BDF5, 1e-4 | 23/4 | 5/12/6 | 47,510 | 10.4 | 4.6e-5 |
| asym. | fixed BE, 64 steps | 64/0 | 64 | 115,685 | 27.5 | 2.4e-5 |
| asym. | adaptive BE, 1e-3 | 8/0 | 8 | 25,467 | 6.3 | 1.9e-4 |
| asym. | automatic BDF5, 1e-3 | 8/0 | 4/4 | 24,719 | 5.5 | 1.8e-4 |
| asym. | adaptive BE, 1e-4 | 19/2 | 19 | 52,967 | 11.9 | 7.7e-5 |
| asym. | automatic BDF5, 1e-4 | 17/4 | 5/7/3/2 | 53,334 | 15.2 | 4.0e-5 |

What changed against August (07i/07j): automatic BDF5 at rtol 1e-3 now takes
14/3, 11/1, 8/0 steps (Aug 29/9, 24/11, 17/4) and 35k/23k/25k inner
iterations (Aug 71k/61k/52k); against the 64-step BE run its max power error
is 2.0e-4/2.6e-4/2.0e-4 (Aug 2.1e-4/5.4e-4/3.2e-4) and its CPU speedup
2.6/4.2/5.0x (Aug 1.51/1.49/2.00x). Orders up to q = 4 are now used, so
"automatic order picks q = 1–2" no longer holds. The 64-step BE run used as
the August reference is itself off by 7.5e-5/8.2e-5/2.4e-5, a third to an
eighth of the candidate errors. At equal rtol BDF5 and adaptive BE do about
the same work and BDF5 is 1.1–3.8x more accurate; at matched error adaptive
BE needs 1.1–1.7x BDF5's inner iterations at BDF5's rtol-1e-3 error
(interpolated) and an estimated 1.7–2.7x at its rtol-1e-4 error
(extrapolated). The 07j conclusion "no BDF-over-BE win on mild motion" is
therefore revised to "a modest win, growing with accuracy". Coupled-feedback
gates of 07j were not rerun in that pass (see the next section). Single CPU
runs on a shared laptop; inner iterations are the portable work measure.

## 07j coupled-feedback gates rerun (2026-12-04)

`run_coupled.py <gate> --ref-steps 512` reruns both 07j coupled gates through
`examples/hpmr_adaptive_coupled_benchmark.py`'s own `_run` (HP-MR 2D, refine 2,
slow-symmetric 0.8 s drum move, 4 control intervals, thermal exchange every
0.2 s = at the knots, Lie splitting, monolithic steps, `tol_step` 1e-8), all
runs from one shared converged coupled steady state, on commit `409c1e3`
(other agents' uncommitted edits present, listed in the JSON provenance:
`garnet/benchmarks/` files and, from 22:42 on, i.e. for the physical gate,
`garnet/transient.py` changes confined to `TransientSDP1Solver` /
`TransientSDPNSolver`; none is on this diffusion `TransientSolver` path), `OMP_NUM_THREADS=2`, `nice`, cores 0-5.
Reference: fixed BDF2, 512 steps, `tol_step` 1e-10, multigroup rtol 1e-11,
restart at the knots; the 256-step check differs by ≤ 6.4e-6 in power and
≤ 3.3e-4 K in mean fuel temperature (the temperature converges at first order
in the neutron step: the thermal source is the endpoint power averaged over
each window). A 256-step reference was tried first and rejected for the
stress gate (its 128-step check differed by 1.1e-5, as large as the candidate
errors). Temperatures are compared at the five exchange times; the
Lie-splitting error in the 0.2 s exchange interval is common to all runs and
not measured. Records: `data/hpmr-coupled-{stress-2g,physical-11g}.json`
(provenance, setup, per-run work counts, orders, power and temperature
histories, errors); wall 44 s and 7.0 min.

| gate | method, rtol | acc./rej. | orders 1/2/3/4 | inner its. | CPU s | max P err. | max mean-T err. (K) |
|---|---|---:|---|---:|---:|---:|---:|
| stress 2g (mass ×0.005) | fixed BE, 64 steps | 64/0 | 64 | 17,120 | 2.8 | 3.1e-5 | 2.4e-3 |
| stress 2g | adaptive BE, 1e-3 | 7/1 | 7 | 2,318 | 0.4 | 4.1e-5 | 3.9e-2 |
| stress 2g | automatic BDF5, 1e-3 | 10/1 | 5/5 | 3,119 | 0.5 | 2.5e-5 | 2.6e-2 |
| stress 2g | adaptive BE, 1e-4 | 23/6 | 23 | 7,994 | 1.3 | 2.4e-5 | 8.9e-3 |
| stress 2g | automatic BDF5, 1e-4 | 22/7 | 9/7/5/1 | 7,984 | 1.3 | 1.4e-5 | 1.0e-2 |
| physical 11g | fixed BE, 64 steps | 64/0 | 64 | 124,947 | 34.9 | 7.5e-5 | 4.9e-5 |
| physical 11g | adaptive BE, 1e-3 | 15/3 | 15 | 36,305 | 11.6 | 4.6e-4 | 3.3e-4 |
| physical 11g | automatic BDF5, 1e-3 | 15/4 | 8/4/3 | 38,292 | 9.4 | 2.3e-4 | 3.0e-4 |
| physical 11g | adaptive BE, 1e-4 | 35/4 | 35 | 75,147 | 18.9 | 1.7e-4 | 1.2e-4 |
| physical 11g | automatic BDF5, 1e-4 | 31/8 | 9/18/4 | 74,123 | 17.9 | 3.8e-5 | 1.5e-4 |

August (rtol 1e-3, errors vs the 64-step BE run) → now: stress gate BE 17/4 →
7/1 steps, BDF5 18/4 → 10/1; physical gate BE 29/8 → 15/3, BDF5 29/9 → 15/4,
inner iterations 69,171/70,951 → 36,305/38,292. Mean temperature rises
0.161 K in the stress gate and moves −0.0026 K in the physical gate (Aug:
"0.004 K"), so the physical gate still tests coupling mechanics, not feedback.

Decisions of 07j, rechecked:

- **Coupled gate passes: holds.** All adaptive runs stable and positive,
  power within 4.6e-4 and mean/peak temperature within 0.05 K of the tight
  reference; every thermal exchange is hit exactly.
- **"BDF5 5–6% slower than adaptive BE, no high-order advantage": revised for
  power.** At equal rtol both do about the same work and BDF5 is 1.6–2.0×
  more accurate in power; at matched power error BE needs 1.6× (physical) and
  2.2× (stress) BDF5's inner iterations (interpolated), ≈ 3× at the
  rtol-1e-4 error (extrapolated). Automatic order now reaches q = 3–4 (Aug:
  q ≤ 2).
- **Temperature: no BDF advantage.** At matched mean-temperature error BE/BDF5
  work is 0.83–1.03: the thermal source integrates the step-endpoint power
  (first order in the neutron step) whatever the BDF order. At rtol 1e-3 the
  stress-gate mean-temperature error is 16–24% of its 0.16 K rise (5–6% at
  1e-4), an error the adaptive controller does not see.
- **Keep automatic order; quote speedups only at matched error: holds.**

Wall times are single samples on a shared laptop; counts are deterministic.
Rendered in the PDF (section 5: tables, error-vs-work figure, old-vs-new and
matched-error tables).
