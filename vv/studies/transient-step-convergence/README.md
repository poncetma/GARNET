> **Rendered report:** [transient-step-convergence.pdf](transient-step-convergence.pdf) (tables and plots from the stored records; `make` rebuilds it, there is no `make data`: the records are not recomputed).

# Transient step convergence (audit items O12, O13)

> **HP-MR geometry:** the HP-MR runs here used the geometry before 30 December 2026 (graphite and beryllium where the published core has air). They compare variants on the same problem and were not repeated; absolute k values are not those of today's core.

Stored records of the fixed-point transient-step fix: `hpmr2d-ladder-{before,after}.json`, `hpmr2d-monolithic-reference.json` (driver `hpmr2d_ladder.py`), `transport-before-after.json` (driver `transport_slow_step.py`), `homogeneous_slow_step.py`, and `data/anderson-history-policy-2026-12-05.json` (driver `anderson_history_policy.py`, study patch `anderson_history_policy.patch`). See items O12 and O13 in [docs/qa/code_audit_2026-10-28.md](../../../docs/qa/code_audit_2026-10-28.md).

## BiCGStab one-step excursion: diagnosis and fix (2026-12-04, follow-up)

The bl20-1ms BiCGStab error at `tol_step` 1e-8 (2.7e-7, section below) was
**not an inner-solver defect** but a step accepted unconverged by the
within-step stopping test, in code shared by `TransientSDP1Solver` and
`TransientSDPNSolver`.

- **Inner solves are fine.** Every BiCGStab exit of the run was checked
  against the true residual ||b − Ax||/||b|| (BiCGStab stops on its
  recursive residual): it met its rtol in every call, worst 0.9996 rtol;
  no breakdown restart or stagnation occurred on the steps in question.
- **Where the error enters.** The error against the reference jumps at step
  11 (t = 0.011 s, −6.3e-9 → −7.6e-8) and keeps growing over the following
  steps (−2.7e-7 at 0.019 s): it is not one bad step but steps 11–20, each
  accepted at sweep 13 (steps 8–10 took 21 sweeps).
- **Mechanism.** The Anderson-mixed iterates make the amplitude estimate
  W(δ)/Fx oscillate in sign: on step 11 it read +3.7e-8 at sweep 12,
  **−4.2e-10** at sweep 13 (target 1.0e-9) and −1.7e-8 on the sweep after
  (forced). Sweep 13 landed on the zero crossing, and the source change was
  also just below `tol_step`, so both halves of the test passed on an
  unconverged iterate. Steps 8–10 had the same dip (5.8e-10, 5.2e-10,
  4.7e-10 at sweep 13) but failed the change test there. GMRES runs the same
  Anderson loop with slightly different iterates; its 1.2e-5 excursion on
  bl20 at 1e-6 and its 10 ms 1e-8 error had the same cause (both vanish
  with the fix, below).
- **Fix** (garnet/transient.py): the diffusion `TransientSolver` already
  confirms an Anderson-accelerated acceptance with one clean Picard sweep;
  the SDP1/SDPN loops lacked it and now have it. `TransientSDP1Solver` and
  `TransientSDPNSolver` also fill `step_iterations` (sweeps per step, the
  confirmation sweep included). The S_N step loop (`TransientSNSolver`)
  has the same unconfirmed acceptance; it was fixed in a second follow-up
  (next section).
- **Regression test:**
  `tests/verification/test_transient_step_tolerance.py::test_sdpn_step_not_accepted_on_anderson_zero_crossing`
  (bl20, 20 steps of 1 ms, BiCGStab at 1e-8 vs GMRES 1e-11: 4.2e-9, bound
  2e-8; with the confirmation removed 2.67e-7, 13× the bound; 11 s).

Rerun with the fix: `RECHECK_TAG=confirm python inner_solver_recheck.py 3
bl20-1ms bl20 biblis2` → `data/inner-solver-recheck-2026-12-04-confirm.json`
(same setup and references as below; references unchanged to 1e-9 in
P(end)). Wall times of this rerun are 1.5–1.9× those of the first run for
*every* row, including rows whose applies did not change, so the host was
more loaded (other agents' jobs): compare the applies, not the seconds.

| case (dt) | solver | `tol_step` | err before | err after | inners before | inners after | sweeps after |
|---|---|---|---|---|---|---|---|
| bl20-1ms (1 ms) | BiCGStab | 1e-6 | 1.1e-6 | 1.1e-6 | 19426 | 20209 | 478 |
| bl20-1ms (1 ms) | GMRES | 1e-6 | 6.6e-7 | 6.4e-7 | 16485 | 16950 | 541 |
| bl20-1ms (1 ms) | BiCGStab | 1e-8 | **2.7e-7** | **2.3e-8** | 32511 | 39856 | 932 |
| bl20-1ms (1 ms) | GMRES | 1e-8 | 2.6e-8 | 2.4e-8 | 26174 | 27043 | 777 |
| bl20 (10 ms) | BiCGStab | 1e-6 | 9.8e-7 | 1.4e-6 | 17613 | 21110 | 512 |
| bl20 (10 ms) | GMRES | 1e-6 | **1.2e-5** | **8.5e-7** | 13626 | 17977 | 573 |
| bl20 (10 ms) | BiCGStab | 1e-8 | 7.2e-9 | 7.2e-9 | 38938 | 39436 | 886 |
| bl20 (10 ms) | GMRES | 1e-8 | **5.4e-8** | **7.4e-9** | 30533 | 31198 | 876 |
| biblis2 (10 ms) | BiCGStab | 1e-6 | 8.2e-7 | 9.6e-7 | 8457 | 8572 | 358 |
| biblis2 (10 ms) | GMRES | 1e-6 | 8.4e-7 | 8.2e-7 | 11226 | 11338 | 587 |
| biblis2 (10 ms) | BiCGStab | 1e-8 | 7.8e-9 | 7.7e-9 | 19834 | 20073 | 798 |
| biblis2 (10 ms) | GMRES | 1e-8 | 9.0e-9 | 9.0e-9 | 24188 | 24288 | 1192 |

Every row is now within 1.4× `tol_step` of the reference, and the two
solvers agree to within 1.7× of each other. Cost: +0–4 % applies in most
rows, +23 % for the bl20-1ms BiCGStab 1e-8 row (the steps that had been
accepted early now take their full sweeps) and +32 % for bl20 GMRES 1e-6
(same). BiCGStab still needs fewer applies than GMRES on biblis2 and more on
bl20, as before; with the excursions gone, the accuracy argument for either
solver at 1 ms no longer differs.

## S_N step loop: the same premature Anderson acceptance (2026-12-05)

`TransientSNSolver` was instrumented (a patched copy of its `solve`: signed
W(δ)/Fx, source change and the kind of iterate on every sweep) on the
point-kinetics S_N core of `test_transient_step_tolerance.py`, bl20 in S_N
(20×20 Cartesian, S2×4 + DSA; absorption step and a 20 ms ramp), the
two-group P2 tri core of `test_transient_tri_sn_levels.py`, and a small
HP-MR drum insertion (pin-resolved refine 2, 3042 cells, P2, 2×8, drums
90°→80° over 10 ms, dt 1 ms).

- **Which paths can be affected.** Only an Anderson-mixed iterate can be
  accepted prematurely. The CMFD path (the default on the Cartesian
  wavefront and the 2-D level-scheduled tri engine, hence every HP-MR 2-D
  run) never used Anderson on any case: the amplitude decays 8–18× per
  sweep, alternating in sign by CMFD overshoot, not by stagnation. The
  `rebalance=True, anderson_depth=1` mode of `tools/hpmr_sn_transient.py`
  never mixes. The plain Anderson loop (`step_acceleration="none"`, and the
  tri LU engine / 3-D prisms, where CMFD is unavailable) is affected. On
  HP-MR it does not converge at all (600 sweeps on the first step).
- **Evidence.** bl20, dt 10 ms, `tol_step` 1e-8, step 4: W(δ)/Fx −1.2e-7,
  then **−3.7e-9** (target 5.0e-9; change 8e-10), and −1.1e-8 on the next
  clean Picard sweep; the power error jumps from 8.6e-9 to 3.7e-8. At
  `tol_step` 1e-10 the Anderson iterates land on the crossing itself
  (+2.0e-12, +1.4e-12, +1.5e-12 between neighbours of −1e-10). The
  stagnation is milder than SDP3's: the error reaches 5.5× `tol_step`
  (3.7× at 1e-8), against 27× there.
- **Fix** (garnet/transient.py, `TransientSNSolver.solve`): an Anderson
  acceptance is confirmed by one clean Picard sweep, as in the diffusion
  and SDPN loops, but the Anderson history is kept across a failed
  confirmation. Resetting it, as those loops do, gave the same accuracy at
  1e-8 but cycled at `tol_step` 1e-10 on bl20 10 ms (step 4: 324 sweeps;
  RuntimeError at the default 200). Keeping it converged in 38. (Over all 10 steps keep also raises, at
  step 8: that `tol_step` is the S_N floor; see the 2026-12-05 policy study
  below, after which every loop keeps the history.) At 1e-11
  both variants raise there (amplitude floor about 3e-11 against a target
  of 1e-11), where the unconfirmed loop "converged" by accepting crossings.
  `step_iterations` was already filled (the confirmation sweep is counted).
- **Regression test:**
  `tests/verification/test_transient_step_tolerance.py::test_sn_step_not_accepted_on_anderson_dip`
  (bl20, 6 steps of 10 ms, `tol_step` 3e-9, against the CMFD loop at 1e-11:
  3.5e-9, bound 5e-9. With the confirmation removed: 1.65e-8, 3.3× the
  bound. Runtime 27 s.)

Before (confirmation removed) / after, reference CMFD at 1e-11 (PK core:
Anderson at 1e-11). The table gives the max |P/P_ref − 1| over the window
and the transport sweeps (all groups):

| case | `tol_step` | err before | err after | transport sweeps before → after | fixed-point sweeps |
|---|---|---|---|---|---|
| bl20 step, 10 ms ×20 | 3e-9 | **1.65e-8** | **3.6e-9** | 16134 → 16325 (+1.2 %) | 323 → 345 |
| bl20 step, 10 ms ×20 | 1e-8 | **3.7e-8** | **1.8e-8** | 14773 → 14973 (+1.4 %) | 311 → 333 |
| bl20 step, 10 ms ×20 | 1e-6 | 8.5e-7 | 9.7e-7 | 8221 → 8294 (+0.9 %) | 182 → 200 |
| bl20 step, 1 ms ×20 | 1e-8 | 1.4e-8 | 6.3e-9 | 13389 → 13683 (+2.2 %) | 286 → 312 |
| bl20 step, 1 ms ×20 | 1e-6 | 1.35e-6 | 1.31e-6 | 7913 → 8135 (+2.8 %) | 185 → 205 |
| bl20 step, 50 µs ×40 | 1e-8 | 7.5e-10 | 3.7e-10 | 14146 → 14398 (+1.8 %) | 373 → 415 |
| bl20 ramp, 1 ms ×20 | 1e-8 | 8.5e-9 | 8.3e-9 | 13102 → 13215 (+0.9 %) | 293 → 313 |
| tri P2 core, 1 ms ×20 | 1e-8 | 5.5e-9 | 5.4e-9 | 3557 → 3756 (+5.6 %) | 204 → 224 |
| tri P2 core, 50 µs ×40 | 1e-8 | 2.0e-9 | 1.6e-9 | 6030 → 6363 (+5.5 %) | 428 → 478 |
| PK 1 cell, 50 µs ×400 | 1e-8 | 1.6e-14 | 1.5e-10 | 66671 → 68271 (+2.4 %) | 2000 → 2400 |
| PK 1 cell, 50 µs ×400 | 1e-6 | 1.6e-7 | 4.4e-8 | 52093 → 53835 (+3.3 %) | 2000 → 2400 |

The CMFD rows (bl20 1 and 10 ms, tri P2 core, HP-MR refine 2 with
`anderson_depth` 5 and 1) are bit-identical before and after: Anderson is
never used there. Every Anderson row is now within 1.8× `tol_step`.

## Anderson history after a failed confirmation (2026-12-05)

Every step loop confirms an Anderson-accelerated acceptance with one clean
Picard sweep (sections above). Until this study the S_N loop **kept** its
Anderson history when that confirmation failed, while `TransientSolver`
(diffusion), `TransientSDP1Solver` and `TransientSDPNSolver` (hence
`TransientSPNSolver` / SP_N, a subclass sharing its loop) **reset** it. Four
policies were measured on identical code through a temporary switch
(`anderson_history_policy.patch`): `reset` (empty history: one Picard step,
then Anderson rebuilds), `keep` (the confirmation pair is appended to the
history), `drop1` (keep minus the newest pair), `reset2` (keep on the first
failed confirmation of a step, reset from the second).

Driver `anderson_history_policy.py` → `data/anderson-history-policy-2026-12-05.json`
(552 rows). Local WSL host, CPU, one process per core on 3 cores
(`taskset`, `OMP_NUM_THREADS=1`, nice 10), single-shot wall times (inners and
sweeps are deterministic; read the cost from them). Backward Euler, steady
start at `tol_k` 1e-11 / `tol_source` 1e-10. Cases: **bl20** (20×20 2-D
fuel-bar core, vacuum faces, fuel Σa −0.5 % step; `_bl20_absorption_step` of
`test_transient_step_tolerance.py`), **twigl-ramp** (TWIGL 2-group, 20×20,
the 0.2 s absorption ramp: new cross sections every step), **hom12** (12³
homogeneous 1-group core, ≈ +0.5 $ absorption step, 3-D). Solvers:
diffusion, SP3 (`TransientSPNSolver` order 1), SDP1, SDP3 (BiCGStab inner,
the non-symmetric default), S_N (S2×4 + DSA, `step_acceleration="none"`, the
plain Anderson loop; bl20 only). 20 steps of 10 ms and of 1 ms (S_N: 10
steps), plus 40 steps of 50 µs on bl20 for all five solvers; `tol_step` 1e-6
(default), 1e-8, 1e-10, 1e-12 (S_N also 1e-9 and 3e-10). Default
`max_sweeps` 200; S_N at 1e-10 also with 1000. Error = max over the window
of |P/P_ref − 1|. **References** (independent where the benchmarked loop has
a floor): the same solver at `tol_step` 1e-12 with `keep` (the other policies
there agree with it to ≤ 8e-11, `reset` to ≤ 1e-12); SDP3 → GMRES SDP3 at 1e-12 (BiCGStab SDP3 stalls at 1e-12
on bl20 10 ms for *every* policy: amplitude 2.8e-10 at t = 0.07 s, a
non-Anderson floor); S_N → the CMFD-accelerated S_N loop at 1e-11 (no
Anderson there; it raises at 1e-12).

Selected rows (err / inners / fixed-point sweeps (failed confirmations) /
wall s; inners = operator applies, transport sweeps for S_N). The full
table of the 45 (solver, case, dt, `tol_step`) groups where the policies
differ at all is printed by `python anderson_history_policy.py table`; in
the other 85 groups all four policies are bit-identical (no failed
confirmation; this includes every 50 µs row except S_N at 1e-8, where
inners differ by 0.1 %).

| solver | case, dt | `tol_step` | reset | keep | drop1 | reset2 | reference |
|---|---|---|---|---|---|---|---|
| diffusion | bl20, 10 ms | 1e-8 | 9.8e-9 / 10781 / 324 (1) 0.5 s | 9.7e-9 / 10646 / 316 (1) 0.5 s | 1.1e-8 / 10648 / 316 (1) | = keep | diffusion keep 1e-12 |
| diffusion | twigl-ramp, 10 ms | 1e-8 | 1.3e-8 / 23640 / 740 (5) 2.6 s | 1.3e-8 / 23426 / 725 (6) 2.6 s | 1.3e-8 / 23142 / 708 (5) | 1.3e-8 / 23497 / 730 (6) | diffusion keep 1e-12 |
| diffusion | bl20, 1 ms | 1e-10 | 3.1e-11 / 14454 / 602 (1) 0.8 s | 3.6e-11 / 14361 / 580 (1) 0.7 s | 4.5e-11 / 14379 / 585 (1) | = keep | diffusion keep 1e-12 |
| SP3 | bl20, 10 ms | 1e-10 | 1.8e-10 / **15573** / 588 (1) 2.1 s | 1.8e-10 / 15739 / 593 (1) 2.0 s | 1.5e-10 / 15858 / 605 (1) | = keep | SP3 keep 1e-12 |
| SP3 | twigl-ramp, 10 ms | 1e-10 | 9.9e-11 / 29575 / 999 (9) 6.2 s | 9.9e-11 / 29139 / 910 (6) 5.6 s | 9.9e-11 / 29014 / 898 (5) | 9.9e-11 / 29127 / 913 (6) | SP3 keep 1e-12 |
| SDP1 | hom12, 10 ms | 1e-8 | 2.4e-8 / 3186 / 357 (7) 1.4 s | 2.1e-8 / 3015 / 329 (7) 1.4 s | 2.3e-8 / 3050 / 332 (5) | = keep | SDP1 keep 1e-12 |
| SDP1 | twigl-ramp, 10 ms | 1e-10 | **3.7e-10** / 28429 / 965 (5) 6.2 s | 1.1e-10 / 28372 / 881 (5) 6.2 s | 1.1e-10 / 28349 / 881 (5) | = keep | SDP1 keep 1e-12 |
| SDP3 | bl20, 10 ms | 1e-6 | 1.3e-6 / **9663** / 232 (6) 4.6 s | 1.3e-6 / 8314 / 186 (2) 4.1 s | 1.0e-6 / 8465 / 191 (3) | = keep | GMRES SDP3 1e-12 |
| SDP3 | bl20, 1 ms | 1e-8 | 4.2e-9 / 17803 / 411 (11) 6.0 s | 4.8e-9 / 16396 / 380 (11) 5.2 s | 5.2e-9 / 16534 / 381 (11) | = keep | GMRES SDP3 1e-12 |
| SDP3 | bl20, 10 ms | 1e-10 | 3.2e-10 / 22776 / 670 (7) 10.9 s | 4.3e-10 / 22739 / 659 (3) 11.0 s | 3.7e-10 / 23394 / 701 (6) | = keep | GMRES SDP3 1e-12 |
| SDP3 | hom12, 10 ms | 1e-6 | 5.6e-7 / **2221** / 200 (3) 2.6 s | 5.6e-7 / 2244 / 201 (4) 3.2 s | 5.6e-7 / 2297 / 208 (7) | 5.6e-7 / 2219 / 198 (3) | GMRES SDP3 1e-12 |
| S_N | bl20, 1 ms | 1e-8 | 6.2e-9 / 7530 / 192 (3) 32.0 s | 6.3e-9 / 7184 / 162 (3) 30.5 s | 8.1e-9 / 7190 / 162 (3) | = keep | CMFD S_N 1e-11 |
| S_N | bl20, 1 ms | 3e-10 | 2.4e-10 / 9065 / 342 (21) 38.0 s | 2.4e-10 / 8617 / 258 (15) 35.0 s | 4.1e-10 / 8636 / 264 (20) | 2.4e-10 / 8999 / 341 (24) | CMFD S_N 1e-11 |
| S_N | bl20, 1 ms | 1e-12 | 9.9e-11 / 12069 / 1070 (104) 47.9 s | 9.8e-11 / 11483 / 920 (59) 46.7 s | 9.7e-11 / 11397 / 899 (63) | 9.9e-11 / 11970 / 1047 (95) | CMFD S_N 1e-11 |
| S_N | bl20, 10 ms | 1e-10 | RAISE at t = 0.04 s (26) | RAISE at t = 0.08 s (47) | RAISE at 0.03 s | RAISE at 0.07 s | CMFD S_N 1e-11 |
| S_N | bl20, 10 ms | 1e-10, `max_sweeps` 1000 | 3.4e-10 / 15369 / **1237** (150) 62.4 s | 3.6e-10 / 12312 / 558 (48) 49.0 s | -- | -- | CMFD S_N 1e-11 |

Reading:

- **Cost: keep is equal or cheaper in every row but five**, where reset
  saves 0.1–1.1 % applies (SP3 bl20 10 ms 1e-10: 1.1 %; SDP3 hom12 10 ms
  1e-6: 1.0 %; SDP3 hom12 1 ms 1e-8: 0.3 %; SDP1 twigl 1 ms 1e-10: 0.1 %; S_N
  bl20 10 ms 3e-10: 0.3 %) -- the scatter of a chaotic iteration count. Keep
  saves up to 16 % applies / 25 % sweeps (SDP3 bl20 10 ms 1e-6, default
  tolerance), 8.6 % on SDP3 bl20 1 ms 1e-8, 5–7 % on S_N at 1 ms, and on S_N
  at the floor (10 ms, 1e-10) 2.2× fewer sweeps. The per-step effect is
  larger than the totals: S_N bl20 1 ms 1e-8 step 2 takes 17 sweeps (keep)
  vs 39 (reset); SDP3 bl20 10 ms 1e-6 steps 9–20 at most 8 vs 17; TWIGL SP3
  10 ms 1e-10 steps 6–8: 45 vs 84/69/81.
- **Accuracy is policy-neutral** within the stopping test (both ≤ 2× `tol_step`
  wherever the loop converges) with one exception in favour of keep: SDP1
  TWIGL 10 ms 1e-10, reset 3.7e-10 (3.7 `tol_step`) vs keep 1.1e-10. The
  SDP3 bl20 1e-10 rows (3–4e-10 both) and 1 ms 1e-12 (1.2e-10 both) sit on the
  BiCGStab SDP3 floor, not on the policy.
- **Non-convergence is not a policy question.** S_N bl20 at 10 ms and
  `tol_step` 1e-10 raises at `max_sweeps` 200 under *every* policy (keep
  lasts longest: step 8 vs step 4); its amplitude floor is ~1e-11–1.6e-10, at
  the target. The 2026-12-05 S_N claim "keeping converged in 38 sweeps"
  held for that step only. With 1000 sweeps both converge, keep in 558 vs
  1237. Every 1e-12 raise (S_N, BiCGStab SDP3 at 10 ms) is identical across
  policies. Before tightening `tol_step` below ~1e-9 on the plain S_N loop,
  find its floor (benchmark skill, item 4).
- **Alternatives.** `reset2` equals keep where a step fails at most one
  confirmation and degrades to reset where several fail (S_N 1 ms 3e-10: 341
  vs 258 sweeps); `drop1` is mixed (cheaper in a few rows, up to 1.7× the
  error of keep in others: S_N 1 ms 3e-10 4.1e-10 vs 2.4e-10, diffusion
  TWIGL 1 ms 1e-8 9.5e-9 vs 6.0e-9). Neither beats keep.

**Decision (applied):** every step loop now keeps its Anderson history
after a failed confirmation (`TransientSolver`, `TransientSDP1Solver`,
`TransientSDPNSolver` / `TransientSPNSolver`, as `TransientSNSolver` already
did). The study switch was removed. The diffusion loop's
restart-on-growth safeguard (`_ANDERSON_RESTART_GROWTH`) still applies to the
confirmation sweep. Regression test
`tests/verification/test_transient_step_tolerance.py::test_failed_confirmation_keeps_anderson_history`
(bl20; S_N 1 ms `tol_step` 1e-8, 2 steps: step 2 ≤ 25 sweeps, keep 17;
SDP3 10 ms default `tol_step`, 20 steps: steps 9–20 ≤ 12 sweeps, keep 8;
7.5 s + 3.4 s). **Broken on purpose** (history reset at the confirmation,
the former diffusion/SDPN behaviour): S_N 39 sweeps, 1.56× its bound; SDP3
17, 1.42× its bound. No diffusion case separates the policies by more than
~1.4× per step (bl20 10 ms 1e-8 step 3: 21 vs 29), so the diffusion loop is
covered by sharing the code, not by its own case.

## SDP3 inner solver after the amplitude-target scaling (2026-12-04)

`inner_solver_recheck.py` → `data/inner-solver-recheck-2026-12-04.json`.
Rerun of the O7/O13 BiCGStab-vs-GMRES comparison (same `bl20` and `biblis2`
setups as `transport_slow_step.py`, SDP3 on the non-symmetric path, steady
start at 1e-10/1e-9) at HEAD 409c1e3 plus an uncommitted working tree (no
solver changes in it), i.e. after commits 8832b1f / eac961a. Local WSL host
`PC15901`, CPU, `OMP_NUM_THREADS=2`, 6 cores shared with another job; best
of 3 in one process, one configuration at a time. Reference: GMRES at
`tol_step` 1e-11 on the same case; BiCGStab at 1e-11 agrees with it to
4.2e-10 / 1.5e-10 / 2.0e-10, so the reference does not depend on the
solver. `amp` is the smallest amplitude target seen over the run divided by
`tol_step` (1 = scaling inactive). New: `bl20-1ms`, the BL20 case at
dt = 1 ms to 0.05 s, where the scaling binds.

| case (dt) | solver | `tol_step` | max \|P/P_ref − 1\| | inners | t [s] | amp |
|---|---|---|---|---|---|---|
| bl20 (10 ms) | BiCGStab | 1e-6 | 9.8e-7 | 17613 | 2.84 | 0.49 |
| bl20 (10 ms) | GMRES | 1e-6 | 1.2e-5 | 13626 | 3.50 | 0.49 |
| bl20 (10 ms) | BiCGStab | 1e-8 | 7.2e-9 | 38938 | 6.20 | 0.49 |
| bl20 (10 ms) | GMRES | 1e-8 | 5.4e-8 | 30533 | 7.66 | 0.49 |
| biblis2 (10 ms) | BiCGStab | 1e-6 | 8.2e-7 | 8457 | 2.48 | 0.63 |
| biblis2 (10 ms) | GMRES | 1e-6 | 8.4e-7 | 11226 | 4.17 | 0.63 |
| biblis2 (10 ms) | BiCGStab | 1e-8 | 7.8e-9 | 19834 | 5.61 | 0.63 |
| biblis2 (10 ms) | GMRES | 1e-8 | 9.0e-9 | 24188 | 8.82 | 0.63 |
| bl20-1ms (1 ms) | BiCGStab | 1e-6 | 1.1e-6 | 19426 | 3.11 | 0.088 |
| bl20-1ms (1 ms) | GMRES | 1e-6 | 6.6e-7 | 16485 | 4.24 | 0.088 |
| bl20-1ms (1 ms) | BiCGStab | 1e-8 | **2.7e-7** | 32511 | 5.19 | 0.088 |
| bl20-1ms (1 ms) | GMRES | 1e-8 | 2.6e-8 | 26174 | 6.67 | 0.088 |

References: k0 0.8205146 (bl20) and 1.0293765 (biblis2, FEMFFUSION data),
both as in `transport-before-after.json` (2026-11-02; the 2026-10-29 O7
tables show 0.8199421 for bl20, cause not checked); P(end) 1.693487653 / 1.113187539 / 1.651375370.
Per-step fixed-point sweep counts are not recorded: `TransientSDPNSolver`
left `step_iterations` empty (filled since the follow-up above).

Reading:

- The amplitude-target scaling **is active at dt = 0.01 s** (target down to
  0.49× / 0.63× `tol_step`) and strongly at 1 ms (0.088×).
- **BiCGStab is 19–41 % faster in every row** (bl20 19 %, biblis2 36–41 %,
  bl20-1ms 22–27 %), although it needs 17–28 % more applies on bl20 (fewer
  on biblis2): GMRES costs more per apply on CPU.
- **Accuracy at dt = 0.01 s: as accurate as GMRES or better**, as in the
  2026-11-02 record (bl20 12× and 7× better; biblis2 equal).
- **At dt = 1 ms BiCGStab is less accurate** at `tol_step` 1e-8: 2.7e-7
  against 2.6e-8 for GMRES (1.1e-6 vs 6.6e-7 at 1e-6). The BiCGStab error is
  a single excursion near t = 0.02 s (−2.7e-7, decaying to −5e-8 by 0.05 s),
  like GMRES's −1.2e-5 excursion on bl20 at 1e-6; so the per-step stopping
  test does not bound every step at ~`tol_step` for either solver. Not
  diagnosed further.
- **Negative control** (`_amplitude_tolerance` patched to return `tol_step`,
  the pre-8832b1f target; not stored): bl20 at 10 ms reproduces the
  2026-11-02 after-O13 numbers exactly (BiCGStab 1.57e-6 / 2.92e-8, GMRES
  2.06e-5 / 5.37e-8 at 1e-6 / 1e-8), so the scaling is what moved the
  10 ms rows. At 1 ms the unscaled target gives 4.7e-6 / 2.9e-7 (BiCGStab)
  and 3.5e-6 / 2.35e-7 (GMRES): the scaling cuts GMRES's 1e-8 error 9× but
  leaves BiCGStab's at 2.7e-7, so that excursion has another cause
  (presumably BiCGStab's inner accuracy on that step; unverified --
  **superseded**: it was the step acceptance, see the follow-up above). The "as accurate, faster" conclusion holds at the O7
  step (10 ms) only; at 1 ms and tight `tol_step` GMRES was 10× more accurate
  in this one case.
