> **Rendered report:** [hpmr-iqs-gh200.pdf](hpmr-iqs-gh200.pdf) (tables and plots from the stored records; `make` rebuilds it, there is no `make data`: the records are not recomputed).

# Guarded adaptive IQS on GH200

Decision date: 2026-08-20. Re-checked 2026-10-29/30 under the
predictor–corrector IQS (audit item O3), and rerun on 2026-12-04 after the
O12 and step-target fixes, with a converged reference (V&V review item 6).
Repeated on 2026-12-31 on the published HP-MR geometry. The decision is unchanged.

Decision: **guarded adaptive IQS is the preferred method for production HP-MR
coupled transients**, with the `0.002/0.01/0.02` guard profile.
Fixed-cadence IQS remains a benchmark/reference mode, and full diffusion
remains the accuracy reference.

## Published geometry (2026-12-31): the current record

Drums 90° → 90.257° (+0.308 $) over 1–5 s, otherwise the settings of the
2026-12-04 rerun below. Errors at every step, against full diffusion at the same
time step:

| | full diffusion | guarded | fixed cadence |
|---|---:|---:|---:|
| largest power error | reference | **0.002 %** | 7.5 % (4.95 s) |
| largest error of the peak temperature | reference | 0.002 K | 0.19 K |
| shape solves / fallbacks | – | 131 / 12 | 100 / 0 |
| transient time | 19,651 s | 1,790 s | 1,321 s |

- Halving the time step changes full diffusion by up to 1.0 % while the drums turn
  and by at most 0.14 % afterwards (to 60 s).
- The runs took 2 to 3 times as long as on 2026-12-04, at the same time per inner
  iteration. The geometry is the reason, not the code: with the same code the first
  5 s took 568 s on the published core and 135 s on the former one, which had no air.
- The drums are volume-mixed on the standard mesh. Its error at small angles is the
  same in all runs: this record compares time integration, not the drum worth. That
  error is large: in 2-D static diffusion 90° → 90.26° inserts 178 pcm on this mesh and
  33 pcm on the mesh along the arc, so the power history is not the reactor's.
- The central channel is meshed as air (`--central air`). With free flight, the default
  since 2027-01-01, the guarded run took 837 s, with a power up to 2.3 % lower
  ([hpmr-central-channel](../hpmr-central-channel/README.md)).

Data: [rerun-20261231/](rerun-20261231/), code c37b725 with the pending changes of
that day. The two IQS runs were given the reference's end angle (`--drum-to`).

## Former geometry: rerun with a converged reference (2026-12-04, V&V item 6)

The 2026-10-29 re-check below predates the O12 fix: its full-diffusion
reference stalled in three windows (498 flagged steps), and the IQS runs
used the same unfixed step. This rerun repeats the guarded 0.02 and
fixed-cadence cases and the full-diffusion reference on code that has both
fixes, and adds a reference at half the time step to measure the
reference's own time-step error.

**Settings.** One staged snapshot of `main` at `97b1fa6`, which contains
O12 and `8832b1f`. `8832b1f` scales the step's amplitude target to the
delayed source. The only tracked change in the snapshot was
`vv/OPEN.md`
([PROVENANCE.txt](rerun-20261204/PROVENANCE.txt)). Four jobs ran on gh-daily
with `slurm/stage_and_submit_hpmr_iqs_gh.sh`, all on gpu002 and partly at the
same time. All four exited with status 0. The workload is the October one: r4/nz20, 11
groups, drums 90° → 90.345° (+0.309 $) over 1–5 s on 13 tabulated angles,
`dt 0.05 s`, `dt_thermal 0.5 s`, maximum shape interval 2 s, adjoint every
5, and 200 s. The references use backward Euler with `--tol-step 1e-8`; the
IQS cases use the library default of 1e-6 (each record's
`provenance.tol_step`). `reference-dt0.025` is the same reference at
`--dt 0.025` to 60 s. The records, `progress.txt` files, logs, `*.done`
statuses and the two summaries from `tools/assess_hpmr_iqs_guards.py` are in
[rerun-20261204/](rerun-20261204/). They total 1.5 MB, so nothing was left
out.

| quantity | guarded 0.02 | fixed cadence | full diffusion | full diffusion |
|---|---:|---:|---:|---:|
| Slurm job (gpu002) | 531654 | 531655 | 531653 | 531656 |
| time step, end | 0.05 s, 200 s | 0.05 s, 200 s | 0.05 s, 200 s | 0.025 s, 60 s |
| `tol_step` | 1e-6 (default) | 1e-6 (default) | 1e-8 | 1e-8 |
| transient wall time | 801 s | 410 s | 6,968 s | 4,058 s |
| shape updates / IQS shape solves | 175 / 163 | 100 / 100 | — | — |
| adjoint solves | 46 | 21 | — | — |
| full-diffusion fallbacks | 12 | 0 | — | — |
| predictor interval rejections | 0 | not guarded | — | — |
| largest predictor disagreement | 0.66% (34 s) | 6.6% (6 s) | — | — |
| peak P/P0 | 7.3762 at 37 s | 7.3742 at 37 s | 7.3798 at 37 s | 7.3805 at 37 s |
| P/P0 at the end | 1.3203 | 1.3210 | 1.3217 | 5.5837 (60 s) |
| **max error, every step** vs the dt 0.05 reference | **0.103%** (199.55 s) | **8.190%** (4.95 s) | — | 0.88% (4.85 s)† |
| max error, 10 s samples | 0.103% (200 s) | 1.134% (10 s) | — | 0.126% (10 s) |
| 2026-10-29 record, every step outside stalls | 0.181% | 8.155% | — | — |

† The dt 0.025 history is compared with the dt 0.05 reference only at the
step times the two share. The assess tool reports 2.0% at 3.825 s (its
`max_abs_relative_error_unstalled`). That value is an interpolation
artefact. The tool interpolates the dt 0.05 history linearly between 3.80 s
and 3.85 s, which straddles the drum-frame switch at 3.833 s. At 3.825 s
the dt 0.025 run has not yet seen that switch, so the interpolated value
already holds half of the switch's prompt jump.

Representative values (every one is an accepted step of both runs):

| time | full diffusion | guarded IQS | error | fixed IQS | error | dt 0.025 s | error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 s | 1.12605 | 1.12603 | −0.001% | 1.17612 | +4.447% | 1.12569 | −0.032% |
| 5 s | 1.74609 | 1.74606 | −0.002% | 1.60473 | −8.096% | 1.74377 | −0.133% |
| 10 s | 2.81548 | 2.81537 | −0.004% | 2.78355 | −1.134% | 2.81193 | −0.126% |
| 20 s | 5.22596 | 5.22507 | −0.017% | 5.19134 | −0.662% | 5.22063 | −0.102% |
| 40 s | 7.31808 | 7.31414 | −0.054% | 7.31719 | −0.012% | 7.31983 | +0.024% |
| 60 s | 5.58063 | 5.57635 | −0.077% | 5.58900 | +0.150% | 5.58371 | +0.055% |
| 110 s | 2.57976 | 2.57731 | −0.095% | 2.58160 | +0.071% | — | — |
| 200 s | 1.32166 | 1.32029 | −0.103% | 1.32099 | −0.050% | — | — |

### Findings

- **The decision holds against a converged reference.** At every one of the
  4,000 steps, guarded IQS stays within 0.103% of full diffusion. It is within
  0.003% through the drum ramp and 0.036% to 30 s. After that it drifts
  slowly and monotonically to −0.103% at 200 s. Fixed cadence is 8.19% low at
  the end of the ramp (4.95 s), still 1.1% low at 10 s, and +0.15% at 63.5 s.
  October gave 0.181% and 8.155%.
- **The change since October is in the reference.** The IQS histories barely
  moved: guarded by at most 2.0e-4 relative (4.85 s, inside the ramp, where
  the fallbacks run full-diffusion steps), fixed by 1.7e-6. The reference
  moved by up to 0.21% (at 199.85 s). The October post-peak "drift" of
  guarded to −0.18% was mostly the stalled reference: at 72 s, the guarded
  error is now −0.084%, against −0.181% in October.
- **The comparison is like for like, not absolute.** Guarded, fixed and the
  reference all run backward Euler at dt 0.05 s with the same 0.5 s feedback
  splitting, so the errors above are the IQS method error at equal dt. The
  reference has its own time-step error. Against the dt 0.025 run it reaches
  0.88% on the first step after a drum-frame switch during the ramp (0.82%
  at 3.85 s, 0.88% at 4.85 s) and decays within a few steps. It is then
  0.10–0.15% from 5 to 20 s (0.15% at 14.05 s; 0.126% on the 10 s samples),
  passes through zero near 35 s, and is +0.05% at 60 s. That is the same
  size as the guarded method error, so the 0.103% says that guarded IQS
  reproduces the dt 0.05 full-diffusion answer. It is not a bound on the
  error against the exact solution. Fixed cadence's 8.2% is far above both.
- **Cost.** Guarded took 1.95× the fixed-cadence transient time (October:
  1.98×). Full diffusion at `tol_step` 1e-8 took 8.7× the guarded time. All
  three ran on gpu002 at overlapping times, so the ratios carry node
  contention. Every run is 4.4–6.5× faster than in October: the reference
  took 6,968 s against 45,638 s, with 78,542 fixed-point sweeps against
  713,805 and a 100× tighter `tol_step`. Guarded took 3,017 IQS sweeps
  against 45,568. Most of this speed-up is the O12 step fix. Shape solves,
  adjoints and fallbacks are unchanged (163/46/12, at the same 12 ramp
  times).
- **The predictor still does not bind:** its largest disagreement is 0.66%
  against the 2% tolerance, and nothing was rejected.

### Stall analysis: the flags are false positives

`assess_hpmr_iqs_guards.py` still flags 24 steps of the dt 0.05 reference
(1 s windows 19–20, 32–33, 40–44 and 165–171 s) and 43 of the dt 0.025 one
(23–24, 32–34 and 38–44 s). The tool flags any step with |ΔP/P| < 2e-5. These
steps are genuine plateaus in a staircase history, not unconverged steps:

- **Where the 0.5 s staircase comes from.** It is the thermal feedback, not
  the drums. `coupled_transient` uses Lie splitting: the cross sections are
  re-evaluated at each thermal exchange, every `dt_thermal` = 0.5 s (400
  feedback updates), and held fixed in between. The drums advance in steps
  too: `hpmr_drum_ramp` returns the nearest of 13 tabulated frames, so the
  frame changes every 1/3 s. But that happens only during the 1–5 s ramp, and
  the drums are fixed after 5 s, where every flag sits. Near the peak each
  feedback update makes a prompt drop of |ΔP/P| ≈ 3.4e-3 on the first
  step after the exchange (2.8e-3 at dt 0.025). Then the delayed-neutron
  response decays smoothly, and its per-step change crosses zero
  (−1.5e-4, −1.6e-5, +1.8e-5, +3.2e-5 at 42.15–42.30 s).
- **Same pattern at both time steps.** At dt 0.025 the per-step change is
  about half as large, so more steps fall under the fixed 2e-5 threshold. That
  is why the halved-dt run has more flags (43) and a longer run of them (14
  steps). In the tail (165–171 s) the flagged step is always the first step
  after an exchange. There the positive feedback jump of a cooling core
  almost cancels the −3.6e-4 per-step decline.
- **Unlike the October stalls.** Those were runs of steps accepted
  unchanged, the O12 defect: 79 of the 498 flagged steps had exactly zero
  change and 451 were below 1e-6. Of the rerun's flagged steps none is zero,
  and 1 of 24 (dt 0.05) and 2 of 43 (dt 0.025) are below 1e-6. Those few are
  the smooth zero crossings. The zero-change steps of the October reference
  also sit right after the feedback prompt jumps (figure `rerun_staircase`).
  So the tool's test was not changed to ignore plateaus after a jump, because
  that would also hide real O12 stalls. Its docstring now records the
  false-positive mode instead, and its output is unchanged.

| full-diffusion history | flagged | exactly 0 | < 1e-6 | longest run | first step after exchange | smallest \|ΔP/P\| |
|---|---:|---:|---:|---:|---:|---:|
| 2026-10-29, dt 0.05 s, `tol_step` 1e-6 | 498 | 79 | 451 | 8 | 42 | 0 |
| 2026-12-04, dt 0.05 s, `tol_step` 1e-8 | 24 | 0 | 1 | 5 | 12 | 2.2e-7 |
| 2026-12-04, dt 0.025 s (to 60 s) | 43 | 0 | 2 | 14 | 0 | 4.9e-7 |

The tool leaves its flagged 1 s windows out of the "unstalled" error. Here
that changes nothing: the every-step maxima above include those windows and
equal the tool's values.

### Decision (kept)

Guarded adaptive IQS with `0.002/0.01/0.02` stays the production HP-MR
method, and `iqs_predictor_tol = 0.02` stays. Against a converged reference
at equal dt its maximum error is 0.103%, against 8.19% for fixed cadence, at
1.95× the fixed-cadence cost. The guarded error is now the same size as
the reference's own time-step error after the ramp (0.10–0.15%, measured to
60 s).

### Reproduce

```bash
bash slurm/stage_and_submit_hpmr_iqs_gh.sh   # reference, guarded-0.02, fixed, reference-dt0.025
python tools/assess_hpmr_iqs_guards.py \
    vv/studies/hpmr-iqs-gh200/rerun-20261204 --sample 1   # or --sample 10
```

## Re-check under predictor–corrector IQS (2026-10-29, audit O3) — superseded

*Superseded by the 2026-12-04 rerun above: this reference and these IQS runs
predate the O12 fix. Kept as the record of that date.*

The 2026-10-29 audit made IQS a predictor–corrector: each shape interval is
replayed, and `iqs_predictor_tol` now rejects the current interval instead of
shortening the next one. The guard settings below were calibrated before that
change, so the calibration was repeated on the GH200 with the same command
(see [Workload](#workload)). It used three predictor tolerances, the
fixed-cadence control and a new full-diffusion reference, this time run to
200 s.

All five jobs ran one staged snapshot of commit `20967d3` plus that day's
uncommitted audit work ([PROVENANCE.txt](recheck-20261029/PROVENANCE.txt)).
They were submitted with `slurm/stage_and_submit_hpmr_iqs_gh.sh` to gh-daily.
Each `recheck-20261029/<job>-<case>/record.json` is the `--json` record of
`examples/hpmr_coupled_transient.py`, and the job logs are in
[recheck-20261029/logs](recheck-20261029/logs/). The comparison is
[summary-1s.json](recheck-20261029/summary-1s.json) and
[summary-10s.json](recheck-20261029/summary-10s.json), from
`tools/assess_hpmr_iqs_guards.py`.

The same `--dollars 0.3077` request now ends the drums at 90.345° and measures
**+0.309 $** inserted. In August it ended at 90.50° and +0.248 $. The likely
cause is the audit's exact drum absorber areas, which removed a −17% to +4%
bias in the cells the arc edge crosses and so changed the worth curve the
end-angle search uses. The transient is therefore stronger than in August
(peak P/P0 7.37 against 5.22), and the two calibrations are not comparable
number for number.

| quantity | guarded 0.005 | guarded 0.01 | guarded 0.02 | fixed cadence | full diffusion |
|---|---:|---:|---:|---:|---:|
| Slurm job, node | 241675, gpu001 | 241676, gpu001 | 241677, gpu002 | 241678, gpu002 | 241674, gpu002 |
| transient wall time | 4,564 s | 4,664 s | 3,602 s | 1,822 s | 45,638 s |
| IQS shape solves | 186 | 163 | 163 | 100 | — |
| adjoint solves | 50 | 46 | 46 | 21 | — |
| full-diffusion fallbacks | 12 | 12 | 12 | 0 | — |
| predictor interval rejections | 1 | 0 | 0 | not guarded | — |
| largest predictor disagreement | 0.47% | 0.64% | 0.64% | 6.7% (at 6 s) | — |
| peak P/P0 | 7.3762 at 37 s | 7.3762 at 37 s | 7.3762 at 37 s | 7.3742 at 37 s | 7.3746 at 37 s |
| final P/P0 (200 s) | 1.3203 | 1.3203 | 1.3203 | 1.3210 | 1.3241 |
| max error, 10 s samples | 0.288% (200 s) | 0.288% (200 s) | 0.288% (200 s) | 1.057% (10 s) | — |
| max error, every step outside reference stalls | 0.181% (71 s) | 0.181% (72 s) | 0.181% (72 s) | **8.155%** (4.95 s) | — |

The last row compares every accepted step, leaving out the 1 s windows where
the reference stalls (see [Reference reliability](#reference-reliability)).
Those windows are 1–2 s, 31–50 s and 165–200 s.

Representative values (guarded 0.02; the 0.005 and 0.01 runs agree with it to
5.3e-6):

| time | full diffusion | guarded IQS | guarded error | fixed IQS | fixed error |
|---:|---:|---:|---:|---:|---:|
| 1 s* | 1.00000 | 1.00000 | 0.000% | 1.01142 | +1.142% |
| 3 s | 1.12574 | 1.12605 | +0.028% | 1.17612 | +4.475% |
| 5 s | 1.74538 | 1.74613 | +0.043% | 1.60473 | −8.059% |
| 10 s | 2.81328 | 2.81544 | +0.077% | 2.78354 | −1.057% |
| 20 s | 5.22037 | 5.22513 | +0.091% | 5.19134 | −0.556% |
| 40 s* | 7.31198 | 7.31413 | +0.029% | 7.31720 | +0.071% |
| 60 s | 5.58607 | 5.57632 | −0.174% | 5.58900 | +0.052% |
| 110 s | 2.58163 | 2.57731 | −0.168% | 2.58160 | −0.001% |
| 160 s | 1.61852 | 1.61605 | −0.152% | 1.61767 | −0.053% |
| 200 s* | 1.32411 | 1.32029 | −0.288% | 1.32099 | −0.235% |

\* Inside a window where the October reference stalls (1–2 s, 31–50 s,
165–200 s; see [Reference reliability](#reference-reliability)): 1 s, 40 s
and 200 s. The 2026-12-04 rerun above has no such stalls (its remaining
flags are false positives, see its stall analysis) and replaces these rows.

### Findings

- **The predictor tolerance does not bind.** At 0.01 and 0.02 the largest
  disagreement was 0.64%, nothing was rejected, and the two runs are bitwise
  identical. At 0.005 one interval was rejected. That run took 20 more
  residual-triggered updates, 23 more shape solves (+14%) and 4 more adjoint
  solves, and changed the power by at most 5.3e-6 relative. The guard is a
  working detector: on the unguarded schedule the disagreement reached 5.3%
  at 4 s and 6.7% at 6 s, where the fixed-cadence error is largest.
- **The residual guard drives the adaptivity, as in August.** All 12 fallbacks
  fall inside the drum ramp (t = 1.2, 1.5, 1.85, 2.2, 2.55, 2.85, 3.2, 3.5,
  3.85, 4.2, 4.55, 4.85 s), against 2 for the weaker August insertion. There
  were 63 residual-triggered shape updates. From about 32 s the residual crosses
  0.002 about 1.05 s after each scheduled update, so the shape cadence is in
  effect 1 s.
- **Guarded IQS is accurate through the ramp, where fixed cadence fails.**
  Guarded stays within 0.093% through 30 s. Fixed cadence is 1.1% high at 1 s,
  before the drum moves, because its first 2 s shape interval spans the ramp
  start. It is 8.2% low at the end of the ramp and still 1.1% low at 10 s.
- **After the peak, fixed cadence is closer.** Over 50–160 s, where the
  reference does not stall, fixed cadence stays within 0.054% at every step.
  Guarded moves away from the fixed-cadence history from 38 s, by −0.18% at
  50 s, and is at its furthest from the reference (−0.181%) at 72 s. It
  recovers slowly, to −0.15% at 160 s, despite twice the shape updates. The
  drift does not depend on `iqs_predictor_tol`. Its cause was not
  investigated; it stays within the August acceptance level.
- **Cost.** The fair wall-time comparison is gpu002, where guarded 0.02, fixed
  cadence and the reference ran at the same time. There, guarded took
  **1.98×** the fixed-cadence transient time; August measured 1.26× for the
  weaker insertion. The extra time is 63 more shape solves (18.3 s each against
  15.5 s), 25 more adjoint solves (9.1 s against 8.6 s) and 98 s of fallbacks.
  The 0.005 and 0.01 runs shared gpu001 and ran about 25% slower per solve.
  Their computations are identical to, or within 5.3e-6 of, the 0.02 run, so
  the wall-time spread between nodes is contention, not method. Full diffusion
  took 12.7× the guarded time.

### Reference reliability

This reference predates the fix for audit item O12: in three windows its power
stays flat between the 0.5 s feedback updates and catches up in jumps.
`tools/assess_hpmr_iqs_guards.py` reports them as `reference_stalls`:

| window | stalled steps | largest catch-up jump |
|---|---:|---:|
| 1–2 s (ramp start) | 6 | 1.1e-2 |
| 31–50 s (around the peak) | 165 | 4.1e-3 |
| 165–200 s (tail) | 327 | 9.2e-4 |

Inside them the reference is good only to about its jumps (0.4% near the peak,
0.1% in the tail). They are excluded from the comparison, and the 0.288%
maximum at the 200 s sample is not used for the decision.

### Decision

- Keep the `0.002/0.01/0.02` profile as the guarded HP-MR default. Where the
  reference is reliable, its maximum error is 0.181% under the
  predictor–corrector IQS, against 0.173% in August. Fixed cadence reaches
  8.2%. The cost is 2.0× fixed cadence on this transient, and full diffusion
  costs 12.7× more again.
- Keep `iqs_predictor_tol = 0.02`. A tighter value made no measurable
  difference here and cost 14% more shape solves at 0.005.

### Reproduce

```bash
bash slurm/stage_and_submit_hpmr_iqs_gh.sh          # 5 jobs on gh-daily
python tools/assess_hpmr_iqs_guards.py \
    /data/scratch/shared/poncet_m/garnet-hpmr-iqs/results --sample 1
# or, from the stored records:
python tools/assess_hpmr_iqs_guards.py \
    vv/studies/hpmr-iqs-gh200/recheck-20261029 --sample 1
```

## Original calibration (2026-08-20)

Everything below is the August record, made with the explicit-shape IQS that
preceded the audit. The machine-readable record is
[`adaptive-fallback-r4-nz20.json`](adaptive-fallback-r4-nz20.json).

### Workload

The calibration used the serious 3-D HP-MR drum transient:

- 105,600 active cells at radial refinement 4 and 20 axial layers;
- the given 11-group ENDF/B-VIII cross sections and kinetics;
- all 12 drums moving from 90 to 90.50 degrees;
- measured insertion of +0.248 dollar;
- 4 s ramp starting at 1 s, followed through 200 s;
- `dt=0.05 s`, `dt_thermal=0.5 s`, and maximum `shape_dt=2 s`;
- one NVIDIA GH200 120GB GPU and one CPU task.

Guard settings:

```text
residual_tol       = 0.002
fallback_residual  = 0.01
iqs_predictor_tol  = 0.02
adjoint_every      = 5
```

The submitted command was equivalent to:

```bash
python -u examples/hpmr_coupled_transient.py \
  --refine 4 --nz 20 --groups 11 --central air \
  --t-end 200 --dt 0.05 --dt-thermal 0.5 \
  --drum-from 90 --dollars 0.3076923076923077 \
  --t-start 1 --t-ramp 4 --n-angles 13 \
  --device gpu --profile \
  --quasistatic-shape-dt 2 --shape-method iqs --adjoint-every 5 \
  --residual-tol 0.002 --fallback-residual 0.01 \
  --iqs-predictor-tol 0.02
```

### Result

| quantity | guarded IQS | fixed-cadence IQS |
|---|---:|---:|
| Slurm job | 196799 | 196460 |
| transient | 3,343.2 s | 2,663.3 s |
| shape updates | 131 | 100 |
| IQS shape solves | 129 | 100 |
| adjoint solves | 29 | 21 |
| full-diffusion fallbacks | 2 | 0 |
| peak P/P0 | 5.2228 at 45 s | 5.2235 at 46 s |
| final P/P0 | 1.3580 | 1.3635 |

The guard added 29 IQS shape solves and two hard full-diffusion fallback steps.
Fallback work itself was only 16.4 s; most of the 25.5% transient overhead came
from the extra shape and adjoint solves. The independent predictor disagreement
never exceeded 0.59%, so the 2% predictor guard did not reduce the scheduled
interval. The adaptive behavior in this run was driven by the projected shape
residual.

### Accuracy decision

The full-diffusion reference job 196622 was preserved through physical time
110 s before cancellation. At 10 s sampling intervals through that point:

- guarded IQS maximum relative power error was **0.173%**;
- fixed-cadence IQS maximum relative power error was **5.708%**;
- guarded IQS stayed within 0.11% through the drum ramp and within 0.18%
  afterward;
- fixed-cadence IQS started 5.7% low and settled near 1% high late in the
  available reference.

Representative values:

| time | full diffusion | guarded IQS | guarded error | fixed IQS | fixed error |
|---:|---:|---:|---:|---:|---:|
| 10 s | 2.16912 | 2.17041 | +0.059% | 2.04530 | -5.708% |
| 20 s | 3.44761 | 3.45098 | +0.098% | 3.32260 | -3.626% |
| 60 s | 4.81154 | 4.80323 | -0.173% | 4.84990 | +0.797% |
| 110 s | 2.64905 | 2.64666 | -0.090% | 2.67650 | +1.036% |

This accuracy improvement is large enough to justify the 25.5% transient cost
increase. For this calibrated HP-MR problem, unguarded IQS should no longer be
used as the production answer merely because it is faster.

## Going-forward policy

- Use guarded adaptive IQS for production HP-MR coupled transients.
- Use the calibrated `0.002/0.01/0.02` guard profile as the starting point for
  comparable r4, 11-group drum maneuvers.
- Keep full diffusion as a shorter-window reference whenever the mesh,
  cross-section set, feedback model, or maneuver severity changes materially.
- Report guard settings, shape updates, fallbacks, adjoints, wall time, and the
  maximum error against the available reference.
- Use `--unguarded-iqs` only for fixed-cadence method studies and regression
  comparisons.
- Do not make these HP-MR-calibrated thresholds global low-level API defaults
  for unrelated reactor models.

## Limitations

Each configuration was run once, on shared nodes, so wall times carry about
25% node-to-node spread (see the cost finding above); solve counts are exact.
The August record did not serialize fallback or shape-update times. The
re-check records do (`fallback_times`, `shape_update_times`,
`shape_update_reasons`, `predictor_disagreement`, `shape_residual`).
