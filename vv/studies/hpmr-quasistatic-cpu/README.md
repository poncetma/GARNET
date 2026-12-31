> **Rendered report:** [hpmr-quasistatic-cpu.pdf](hpmr-quasistatic-cpu.pdf) (tables and plots from the stored records below; `make` rebuilds it, there is no `make data` — the records are not recomputed).

# 2D HP-MR quasi-static CPU benchmark

## Published geometry, 31 December 2026

Same script and options (`--refine 3`, 2 groups) on commit `c37b725`, where the
HP-MR has its published geometry (air in the central cell and around the
drums). Whole matrix 76.7 s. Records: files with `-2026-12-31`. The PDF shows this run
and compares it with that of 4 December.

| Case | Method | Dynamic [s] | Speedup | Max power error | Shape updates | Fallbacks |
|---|---|---:|---:|---:|---:|---:|
| Slow | Full diffusion | 9.49 | 1.00x | – | 0 | 0 |
|  | Adiabatic QS | 3.02 | 3.14x | 1.23% | 12 | 0 |
|  | Time-dependent IQS | 3.22 | 2.95x | 0.41% | 12 | 0 |
|  | Guarded IQS | 3.06 | 3.10x | 0.57% | 13 | 0 |
| Fast | Full diffusion | 9.46 | 1.00x | – | 0 | 0 |
|  | Adiabatic QS | 3.05 | 3.10x | 6.68% | 12 | 0 |
|  | Time-dependent IQS | 2.62 | 3.61x | 2.56% | 12 | 0 |
|  | Guarded IQS | 3.07 | 3.08x | 0.74% | 16 | 0 |
| Asymmetric | Full diffusion | 15.99 | 1.00x | – | 0 | 0 |
|  | Adiabatic QS | 4.37 | 3.66x | 4.09% | 12 | 0 |
|  | Time-dependent IQS | 4.07 | 3.93x | 1.71% | 12 | 0 |
|  | Guarded IQS | 5.96 | 2.68x | 0.98% | 18 | 0 |

The ranking in accuracy is that of 4 December. Plain IQS now costs about as much as
adiabatic QS, and no case needs a full-diffusion fallback (largest residual
0.0196, limit 0.020).

## Rerun in the former geometry, 4 December 2026

Same script and options (`--refine 3`, 2 groups), run on commit `97b1fa6`
plus the uncommitted transient follow-ups in `garnet/transient.py`
(amplitude target scaled to the delayed source; dtype-aware floor) and the
other uncommitted `garnet/` changes of that moment, all committed minutes
later as `eac961a`../..`409c1e3` (so the code equals `409c1e3`), same CPU
model as in August (i5-1145G7, WSL2, capped to 3 cores, one process,
`OMP_NUM_THREADS=1`). Whole matrix 151.6 s (August 92.6 s). Records:
`summary-2026-12-04.csv`, `histories-2026-12-04.csv`,
`metadata-2026-12-04.json`, `provenance-2026-12-04.json`,
`run-2026-12-04.log`, `histories-2026-12-04.png`, `tradeoffs-2026-12-04.png`.
The August files below are kept unchanged.

| Case | Method | Dynamic [s] | Speedup | Max power error | Peak bias | Final shape L2 | Shape updates | Fallbacks | Adjoints | Predictor disagr. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Slow | Full diffusion | 13.93 | 1.00x | – | – | – | 0 | 0 | 0 | – |
|  | Adiabatic QS | 2.76 | 5.05x | 1.16% | -0.16% | 2.94e-4 | 12 | 0 | 7 | – |
|  | Time-dependent IQS | 4.56 | 3.06x | 0.40% | +0.03% | 1.05e-5 | 12 | 0 | 7 | 0.22% |
|  | Guarded IQS | 4.86 | 2.87x | 0.56% | +0.04% | 1.07e-5 | 13 | 0 | 6 | 0.37% |
| Fast | Full diffusion | 15.11 | 1.00x | – | – | – | 0 | 0 | 0 | – |
|  | Adiabatic QS | 3.87 | 3.90x | 6.23% | -0.09% | 4.43e-4 | 12 | 0 | 7 | – |
|  | Time-dependent IQS | 4.67 | 3.23x | 2.43% | +0.03% | 4.98e-6 | 12 | 0 | 7 | 0.10% |
|  | Guarded IQS | 5.82 | 2.59x | 0.90% | +0.01% | 1.96e-6 | 16 | 0 | 5 | 0.34% |
| Asymmetric | Full diffusion | 47.31 | 1.00x | – | – | – | 0 | 0 | 0 | – |
|  | Adiabatic QS | 5.96 | 7.94x | 5.17% | -0.25% | 4.61e-3 | 12 | 0 | 7 | – |
|  | Time-dependent IQS | 12.53 | 3.77x | 2.33% | +0.02% | 5.67e-5 | 12 | 0 | 7 | 0.18% |
|  | Guarded IQS | 18.12 | 2.61x | 0.63% | +0.02% | 1.10e-5 | 18 | 1 | 9 | 0.20% |

**What changed against the August record** (the cost changes in 2 not separated by bisection):

1. *The problem.* The 2-group HP-MR cold state and drum worth moved:
   k0 1.01563 → 1.01604, symmetric worth 204.7 → 164.6 pcm (+0.315 → +0.253 $),
   asymmetric 145.7 → 127.7 pcm; slow-ramp peak power 1.866 → 1.627.
   **Cause: commit `aa266f7` (2026-10-29, code-audit fixes), and within it
   `garnet/benchmarks/hpmr.py` alone.** The polar drum's absorber area
   fractions were estimated by barycentric sub-sampling (`samples=10`, 66
   points per cell), which biased the absorber area by −17% to +4%; they are
   now computed exactly by triangle/annular-sector intersection
   (`garnet.model.annular_sector_fraction`; audit
   [code_audit_2026-10-28.md](../../../docs/qa/code_audit_2026-10-28.md), row
   "Drum absorber area fractions were biased"). Checked 2026-12-04 by
   solving the benchmark's cold frames (refine 3, polar, all drums at 90° and
   95°, `solve_static` settings) with the `garnet/` (or `ndgpu/`) tree of
   each commit, extracted with `git archive`:

   | commit | date | k0 (90°) | k (95°) | symmetric worth |
   |---|---|---:|---:|---:|
   | `6905c0c` (August benchmark) | 2026-08-11 | 1.015632 | 1.017748 | 204.7 pcm |
   | `e09eeba` (rename) | 2026-10-23 | 1.015632 | 1.017748 | 204.7 pcm |
   | `fad793a` | 2026-10-23 | 1.015632 | 1.017748 | 204.7 pcm |
   | `aa266f7` (audit fixes) | 2026-10-29 | 1.016040 | 1.017742 | 164.6 pcm |
   | `aa266f7` with `fad793a`'s `hpmr.py` | — | 1.015632 | 1.017748 | 204.7 pcm |
   | `dd03736` | 2026-11-04 | 1.016040 | 1.017742 | 164.6 pcm |
   | `3f056c5` (SPH audit fixes) | 2026-11-16 | 1.016040 | 1.017742 | 164.6 pcm |
   | today's rerun (`409c1e3` code) | 2026-12-04 | 1.01604 | — | 164.6 pcm |

   The other changes in `aa266f7` (solver fixes) and the later SPH/drum
   commits do not move these values. Old and new are not the same transient,
   so only method-relative metrics are (loosely) comparable.
2. *Full-diffusion reference cost.* Dynamic time 9.1 → 13.9, 8.5 → 15.1,
   13.3 → 47.3 s; inner iterations ×2.2 / ×2.1 / ×3.3. Consistent with audit
   O12 (fixed-point step no longer stops early) and possibly today's
   amplitude-target scaling; not separated. The rerun process got 96% of a
   core (153 s user / 159 s wall), so this is work, not contention. Most of
   the higher speedups come from this costlier, tighter reference; IQS and guarded-IQS inner
   iterations also rose 1.5–1.8×.
3. *IQS predictor–corrector* (October audit): predictor disagreement
   2.5–12.9% → 0.1–0.4%; plain-IQS max power error down 2–9×
   (3.46/11.53/5.18% → 0.40/2.43/2.33%).

**Old conclusions that no longer hold:** plain IQS ≈ adiabatic QS in max power
error (now 2–3× smaller than adiabatic); asymmetric guarded IQS no faster than
full diffusion (now 2.61×, same single hard fallback, because the reference
is 3.6× costlier); guarded IQS more accurate than plain IQS on the slow ramp
(now 0.56% vs 0.40%). **Still holding:** adiabatic QS is the fastest; IQS
final shape 28–89× better than adiabatic (August 21–133×); guarded IQS most
accurate on the fast and asymmetric ramps. Single run per configuration on a
shared laptop: times are indicative.

## Original record, 11 August 2026 (kept for comparison; pre-audit code)

Run on 11 August 2026 after the adjoint-weighted amplitude, conservative
precursor-shape, predictor-cadence, and adjoint-residual corrections, using an
Intel Core i5-1145G7 (4 cores / 8 threads), Python 3.13.5, NumPy 2.1.3, and the
CPU backend. The complete benchmark took 92.6 seconds.

## Executive result

IQS now separates the adjoint-weighted neutron-population amplitude from
physical fission power, retains the corrector's spatial precursor distribution
after matching every family's accepted adjoint projection, and never adopts
the corrector's independent coarse-amplitude inventory. Plain IQS consequently
agrees closely with adiabatic QS in global power while resolving the final
spatial shape 21–133x more accurately.

Adiabatic QS remains the fastest approximation at 2.1–3.2x dynamic speedup.
Plain IQS provides 1.5–2.6x and nearly the same maximum power-history error.
Both have peak-power bias below 0.4%; their larger in-ramp errors occur between
scheduled shape updates and are corrected at the next macro boundary.

Guarded IQS combines a 0.012 soft residual threshold, a 0.020 hard fallback,
and a 2% amplitude-predictor tolerance that halves subsequent shape intervals.
Adjoints have a six-correction maximum age and refresh early at a 0.005
transposed-eigenproblem residual; hard fallback still forces refresh. The guard
lowers maximum power error to 3.0%, 2.6%, and 2.0% for the slow, fast, and
asymmetric cases. It is about 2.1x faster for the symmetric ramps; the
asymmetric run is within 4% of full diffusion despite invoking one hard
fallback. Fallback remains a safety mechanism rather than a guaranteed
acceleration.

![Power and temperature histories](histories.png)

![Performance and accuracy trade-off](tradeoffs.png)

## Cases

All cases use the real 55-site 2D HP-MR geometry, polar area-fraction control
drums, 2,970 active triangular cells, delayed-neutron kinetics, conduction, and
Doppler feedback. Each has 120 fine neutron steps and 12 scheduled shape macro
intervals.

| Case | Drum motion | Static worth | Timing | Fine / thermal / shape dt |
|---|---|---:|---|---|
| Slow symmetric | all 12, 90° → 95° | +204.7 pcm (+0.315 $) | ramp 1–9 s; end 12 s | 0.10 / 0.50 / 1.00 s |
| Fast symmetric | all 12, 90° → 95° | +204.7 pcm (+0.315 $) | ramp 0.25–0.75 s; end 3 s | 0.025 / 0.25 / 0.25 s |
| Asymmetric | four adjacent +x drums, 90° → 110° | +145.7 pcm (+0.224 $) | ramp 0.5–2.5 s; end 6 s | 0.05 / 0.50 / 0.50 s |

The slow ramp uses 17 cached geometry frames; the other two use 11. The same
frame objects are reused between control changes, so operator rebuild identity
semantics match the intended coupled application.

## Performance

“Dynamic” time excludes the coupled steady-state solve but includes IQS
initialization and adjoint work. It is the fairest end-to-end comparison after
the common equilibrium calculation.

| Case | Method | Dynamic time [s] | Speedup | Shape updates | Fallbacks |
|---|---|---:|---:|---:|---:|
| Slow | Full diffusion | 9.13 | 1.00x | 0 | 0 |
|  | Adiabatic QS | 3.70 | 2.47x | 12 | 0 |
|  | Time-dependent IQS | 4.02 | 2.27x | 12 | 0 |
|  | Guarded IQS | 4.23 | 2.16x | 16 | 0 |
| Fast | Full diffusion | 8.52 | 1.00x | 0 | 0 |
|  | Adiabatic QS | 2.69 | 3.17x | 12 | 0 |
|  | Time-dependent IQS | 3.26 | 2.61x | 12 | 0 |
|  | Guarded IQS | 4.15 | 2.05x | 18 | 0 |
| Asymmetric | Full diffusion | 13.25 | 1.00x | 0 | 0 |
|  | Adiabatic QS | 6.37 | 2.08x | 12 | 0 |
|  | Time-dependent IQS | 9.11 | 1.45x | 12 | 0 |
|  | Guarded IQS | 13.77 | 0.96x | 18 | 1 |

The asymmetric full solve costs about twice the symmetric solve despite the
same mesh and step count, because the tilted spatial source needs substantially
more fixed-point/Krylov work. This is exactly the kind of workload where
shape acceleration should eventually pay off.

## Accuracy against full transient diffusion

The power metric is the maximum pointwise relative error over the entire
history. Peak bias compares the maximum power reached. Shape error is the L2
difference between final multigroup fluxes after unit-L2 normalization over
active cells.

| Case | Method | Max power error | Peak bias | Max mean-T error [K] | Final flux-shape L2 error |
|---|---|---:|---:|---:|---:|
| Slow | Adiabatic QS | 3.45% | -0.38% | 0.018 | 3.42e-4 |
|  | Time-dependent IQS | 3.46% | -0.39% | 0.018 | 1.63e-5 |
|  | Guarded IQS | 2.98% | -0.09% | 0.004 | 2.03e-5 |
| Fast | Adiabatic QS | 11.51% | -0.17% | 0.006 | 5.14e-4 |
|  | Time-dependent IQS | 11.53% | -0.18% | 0.006 | 6.85e-6 |
|  | Guarded IQS | 2.62% | -0.02% | 0.001 | 6.25e-6 |
| Asymmetric | Adiabatic QS | 5.10% | -0.32% | 0.011 | 4.93e-3 |
|  | Time-dependent IQS | 5.18% | -0.30% | 0.011 | 3.70e-5 |
|  | Guarded IQS | 1.97% | -0.03% | 0.001 | 6.75e-6 |

Adiabatic QS and plain IQS peak agreement is much better than their maximum
history error because they catch up at scheduled shape updates. IQS has the
more faithful spatial state at those boundaries. The corrector's independent
amplitude-predictor disagreement reaches 3.7%, 12.9%, and 5.7%, closely marking
the cases with large between-update error. In guarded IQS the earlier updates
reduce that disagreement to 4.0%, 2.7%, and 2.5%, respectively.

The adjoint residual was evaluated 16–18 times for only milliseconds of total
cost. It triggered three early refreshes in each symmetric case and four in the
asymmetric case, while the six-update maximum age and hard fallback limited
reuse. The guarded runs used 6, 7, and 9 total adjoint solves respectively,
instead of the previous every-second-update policy's 9, 10, and 11.

Temperature differences are small because these 3–12 s runs are much shorter
than the approximately 268 s fuel thermal time constant. They validate the
coupling path but do not replace a minute-scale feedback benchmark.

## Recommended next implementation work

1. Calibrate residual and predictor thresholds on the one-minute 3-D 11-group
   case rather than treating these 2-D values as universal defaults.
2. Develop a cheaper adjoint solve or multi-mode importance update. Residual-
   controlled reuse has brought the asymmetric guard near full-diffusion parity,
   but adjoint and IQS solves still dominate its profile.
3. Fuse the extra adjoint-weighted reductions on GPU and keep their scalar
   telemetry asynchronous where possible.
4. Repeat macro-step convergence sweeps on GPU. `iqs_substeps` now traverses
   actual cached control frames, but 2–4 CPU substeps cost much more than the
   small accuracy change justified.
5. Repeat first with 11 groups on GPU, then with the one-minute 3-D case.

## Reproduction and raw data

From the repository root:

```bash
PYTHONPATH=. python examples/hpmr_quasistatic_benchmark.py \
  --refine 3 --output-dir vv/studies/hpmr-quasistatic-cpu
```

- [`summary.csv`](summary.csv): one row per case and method, including timings,
  errors, solver work, residuals, and fallback counts.
- [`histories.csv`](histories.csv): power and temperature histories.
- [`metadata.json`](metadata.json): machine-independent case definitions and
  measured cold-static worths.
- [`histories.png`](histories.png) and [`tradeoffs.png`](tradeoffs.png): figures
  used above.

The benchmark uses the repository's illustrative two-group HP-MR material set.
It is suitable for algorithm comparison but not for predictive reactor-safety
claims. The 11-group ENDF/B-VIII-derived set is available through `--groups 11`
but was deliberately not used for this CPU matrix.
