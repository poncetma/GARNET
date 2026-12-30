# Time integration

Every neutron transient in GARNET marches on one set of time schemes
(`garnet.timescheme`) and one driver (`garnet.time_march`). The driver owns
the schedule, the events, the graded start, the adaptive BDF controller and
quasi-static marching. Each method (diffusion, SP_N/SDP_N, S_N, 2D/1D)
supplies only its step. One typed argument, `time=TimeControl(...)`, selects
all of it, and it means the same for every method:

```python
from garnet import AdaptiveBDF, QuasiStatic, TimeControl

TimeControl(scheme="bdf2")                                    # fixed steps
TimeControl(scheme="bdf3", adaptive=AdaptiveBDF(rtol=1e-3))   # error-controlled
TimeControl(scheme="bdf2", quasistatic=QuasiStatic(shape_dt=0.02))
```

This page covers schemes, step widths and events, adaptive control, the FTM
family, results, steppers and checkpoints, and quasi-static marching. The
[transient guide](transient_api.md) covers the model workflow (materials over
time, r-z models, thermal coupling). The [model API](model_api.md) covers the
methods' discretizations.

## Methods and capabilities

`transient(method=...)` selects the method: `"diffusion"` (the default),
`"sp1"`–`"sp7"`, `"sdp1"`–`"sdp3"`, `"sn"` (a 2-D Cartesian `Model`, a
`TriReactor` in 2-D or on prisms) or `"sn-2d1d"` (a 3-D `Model`, an extruded
`TriReactor`); `"hybrid-sn"` is steady only. Which feature runs with which
method on which model is recorded in the capability registry
(`garnet/capabilities.py`), which generates the
[capability tables](_generated/capabilities.md), one per model kind:
[`Model` 2-D](_generated/capabilities.md#model-2d),
[`Model` 3-D](_generated/capabilities.md#model-3d),
[`CylindricalModel`](_generated/capabilities.md#cylindricalmodel),
[`TriReactor` 2-D](_generated/capabilities.md#trireactor-2d),
[`TriReactor` 3-D](_generated/capabilities.md#trireactor-3d) and
[`MeshModel`](_generated/capabilities.md#meshmodel). In short, on the models
each method runs on:

- Every method takes backward Euler, BDF2–BDF6, Crank–Nicolson and the
  theta-method, lists of step widths, `event_times`, the graded BDF3/BDF4
  start (graded again after each event) and adaptive BDF with automatic
  order. `stepper()` takes fixed steps, width changes from the host, adaptive
  BDF windows, `restart()` and checkpoints.
- The FTM schemes and adaptive FTM run for diffusion and SP_N/SDP_N.
  Per-material kinetics and thermal coupling (`coupled_transient`, full or
  quasi-static) are diffusion only.
- Quasi-static marching (neutron only) takes diffusion, SP_N/SDP_N (`sdp1`
  included) and S_N shapes, not `sn-2d1d`.
- Volume mixing (drum cores) runs in the transients of diffusion and
  SP_N/SDP_N on every model, of S_N on triangular grids (Cartesian S_N has
  none) and of 2D/1D on both of its grids.
- Every transient method takes one shared `chi_delayed` or a spectrum per
  precursor family (S_N and 2D/1D since 2026-12-16; they refused it before).
- `MeshModel` runs `transient()` with diffusion and every time control, the
  FTM family included, and with SP_N/SDP_N as the other models do. It has no `stepper()`, quasi-static march, thermal
  coupling, `state_at`, `initial_steady` or precursor drift.
- A graded start combines neither with adaptive control, which chooses the
  widths itself, nor with `stepper()`, whose host chooses them (call
  `stepper.restart()` at an event).
- Prism (3-D triangular) S_N transients run on both engines: the CPU `lu`
  engine (isotropic scattering) and the `levels` engine (the GPU default,
  `SN(engine="levels")` on the CPU; step and SCB with three or six corners,
  P_L scattering, the step CMFD and in-place material updates), which agree
  to the step tolerance
  (`tests/verification/test_tri_sn_prism_levels_transient.py`). The coarse
  step CMFD (`cmfd_coarsening`, see below) runs on prisms too since
  2026-12-27, and so does the two-grid preconditioner `cmfd_two_level` since
  2026-12-28 (b x b rhombus blocks of each layer; the plane is coarsened, the
  layers are not).

A combination the registry marks "no" raises `garnet.Unsupported` (a
`NotImplementedError`) with the registry's reason; nothing is silently
ignored. The models each method runs on are listed under
[transient methods](model_api.md#transient-methods-and-mesh-kinetics).

A diffusion, SP_N or SDP_N step is solved as one linear system by GMRES
(`step_solver="monolithic"`, the default since 2026-12-29). Giving any setting
of the fixed point below selects the fixed point instead, as does
`step_solver="fixed-point"`. Diffusion also falls back to it with
`precond_dtype` or `symmetric_operator=False`, which monolithic steps do not
take, and in single precision.

The diffusion and SP_N/SDP_N steps share their fixed-point settings:
`tol_step`, `max_sweeps`, `anderson_depth`, `scatter_subsweeps` (Gauss-Seidel
passes over the groups per sweep; 6 by default when the library has
upscatter, else 1) and `rebalance` (whole-core rebalance; diffusion by
default only for the steps of a moving precursor field, SP_N/SDP_N on every
step by default since 2026-12-26). On a strongly upscattering library
(the 11-group HP-MR) take `rebalance=True, anderson_depth=1,
max_sweeps=4000`: the plain Anderson step needs about 35 times the sweeps
there, for diffusion and SP_N alike, and the diffusion rebalance does not
combine with Anderson mixing (the SP_N/SDP_N default rebalances under
Anderson depth 5: the HP-MR drum transients converge in 25-54 sweeps a step
on the GPU, and the fallback below covers the steps where Anderson over the
rebalance stalls).

The S_N and 2D/1D steps take `tol_step`, `max_sweeps`, `anderson_depth` and
`rebalance` as well. S_N defaults to Anderson depth 5 without the rebalance
(the steps of a moving precursor field are rebalanced, even with
`rebalance=False`); 2D/1D to plain Picard (`anderson_depth=1`) with the
rebalance on. All of them have a step CMFD, on by default.

The S_N step CMFD (`step_acceleration="auto"` or `"cmfd"`, Cartesian
wavefront sweep and triangular `levels` engine) solves the drift-corrected
diffusion form of the step after every sweep and hands back the fission
source and the coarse scalar flux. On both engines the coupled multigroup
coarse step is one GMRES solve (fission and upscatter inside the Krylov
solve, a downscatter LU preconditioner). Until 2026-12-27 the Cartesian
engine took a fixed point on the fission source instead, which stalls near
criticality: on a 7-group core with upscatter every coarse step stalled and
the step ran as with `step_acceleration="none"` (C5G7 UO2 in water, 2 ms
step: 6 sweeps now, 103 then, 352 without CMFD). Once the change test passes
and the amplitude error stops falling, the step finishes on the transport
flux (the coarse source alone): the coarse flux reproduces the transport
balance only to the round-off of the drift fit, and as the iterate that bias
reaches the amplitude test magnified by W / Fx; the coarse source is held to
the coarse whole-core balance for the same reason.

The 2D/1D step has the same CMFD since 2026-12-28
([its section](sn_2d1d_solver.md#the-within-step-fixed-point)), on the
transport cells whatever `cmfd_coarsening` is (that concerns its steady solve).

A step with a CMFD is not accepted while the last coarse correction is above
5 `tol_step` and still falling (S_N and 2D/1D, since 2026-12-28): the change
of the plain sweep alone understates the error. On small cores with W / Fx
near 100 the S_N steps ended 4 to 13 `tol_step` off in power (worst on prisms),
now 1 to 2.4, for at most one more sweep on most steps.

`cmfd_coarsening = b` (an engine option, `SN(...)` / the solver keywords)
runs the CMFD on blocks of b x b cells (Cartesian) or b x b rhombi
(triangles; on prisms also `cmfd_coarsening_z` layers), for the steady
outers and for the step: flux-weighted restriction, area-averaged face
currents with a fitted drift, one coupled multigroup LU per coarse step,
flux-ratio prolongation (`garnet._coarse_cmfd.CoarseMeshCMFD.transient_step`,
shared by both engines). The coarsening changes the convergence rate only,
never the converged answer. The blocks also average out the negative
diamond-difference fluxes that leave the per-cell drift undefined: on
C5G7-TD at one cell per pin, S2x4, the fast-group fluxes of the reflector
corner are negative, every per-cell step CMFD is rejected and the 50 ms step
does not converge in 400 sweeps; with b = 4 it takes 11 sweeps (b = 2 is not
enough there: some 2 x 2 blocks are negative on average). Since 2026-12-28 the
Cartesian engine does this by itself with b = 1: at the first undefined drift
the steady solve or the step goes on with 3 x 3 blocks, doubled as long as
they do not average the negative fluxes out (`CMFD_FALLBACK`; the step above
takes 8 sweeps, C5G7 2-D with 1 or 3 cells per pin 11 and 8 outers instead of
51 and 44). The triangular
`cmfd_aggregate` is deprecated: it keeps its old meaning, the transient
step's blocks alone, while `cmfd_coarsening` also coarsens the steady CMFD.

The steady outers accepted from the coarse CMFD are Anderson-mixed on the
group fluxes (`garnet._coarse_cmfd.CoarseOuterMixer`, since 2026-12-28; the
per-cell CMFD's outers are not). The coarse CMFD scales the flux block by
block, so error shapes inside a block are left to the transport outers, which
hardly damp them in optically thick blocks. Outers without / with the mixing,
same k (CPU):

| case | b | without | with | per-cell CMFD |
|---|---|---|---|---|
| 10 x 10 cells, tau 10, c 0.9, one group | 4 | > 300 | 74 | 100 |
| HP-MR 2-D, refine 4, 11 groups | 2 | 19 | 13 | 11 |
| HP-MR 2-D, refine 4, 11 groups | 4 | 29 | 16 | 11 |
| HP-MR prisms, refine 2, 10 layers | 2 (and z) | 24 | 16 | 10 |
| C5G7 2-D, one cell per pin, S2x4 | 8 | 26 | 16 | rejected |

The 2D/1D solvers have their
own outer iteration and are not mixed. Very thick cells stay slow at any b:
on 6 x 6 cells of tau 20, c 0.3 (the first two modes 0.12 % apart in k) the
CMFD stalls, is switched off, and the mixed outers need 213 (b = 1) or 259
(b = 4) to reach the same k.

The default `cmfd_coarsening="auto"` (triangles, prisms and both 2D/1D
solvers, since 2026-12-28; the Cartesian S_N keeps 1) coarsens the steady CMFD
only: b = 1 up to 5000 cells, above that the smallest b = 2, 4, 8, 16 that
leaves at most 5000 blocks and at least 100 per layer, and 1 when there is
none. Steady solves, GH200, `tol_k` 1e-7, wall time (outers); k agrees
within 0.003 pcm:

| case | b = 1 | auto |
|---|---|---|
| HP-MR 2-D S_N, refine 8 | 30 s (9) | 10 s (11), b = 2 |
| 2D/1D HP-MR, refine 2, 10 layers | 93-97 s (20) | 22 s (26), b = 2 |
| 2D/1D HP-MR, refine 4, 10 layers | 124 s (20) | 33 s (30), b = 4 |
| 2D/1D Takeda 1, triangles | 12 s (10) | 4.0 s (12), b = 4 |
| 2D/1D Takeda 1, Cartesian | 5.2 s (10) | 2.4 s (11), b = 4 |
| 2D/1D HP-MR, refine 2, 40 layers | 50 s (17) | b = 1 (b = 2: 255 s, 39) |

`cmfd_two_level = b` (triangular `levels` engine; "auto", the default since
2026-12-28: off in 2-D and up to 5000 prisms, else the smallest b whose
blocks x groups are at most 5000) solves the
per-triangle step CMFD by GMRES with a two-grid cycle in place of the
per-group sparse LU. Its coarse system couples all groups in one LU, so small
blocks do not pay. HP-MR prisms, 10 layers, 11 groups, factorization + solve
over the 3 coarse steps of one 10 ms step (one CPU core, single runs, several
at a time):

| prisms | LU | b = 2 | b = 4 | b = 8 |
|---|---|---|---|---|
| 13,200 | 35 s | 63 s | 18 s | |
| 29,700 | 100 s | | 55 s | 51 s |

On the GH200, steady solve + two 10 ms steps at `tol_step` 1e-8, both options
"auto" against `cmfd_coarsening=1, cmfd_two_level=0` (one run each at 52,800
prisms; power within 4e-8):

| prisms | former solves | auto | sweeps per step, former / auto |
|---|---|---|---|
| 13,200 | 110 s | 28 s (b = 8) | 8, 7 / 8, 7 |
| 52,800 | 2131 s | 67 s (b = 16; b = 8: 79 s) | 8, 22 / 8, 8 |

SP_N/SDP_N rebalance every step
when `rebalance` is left at None, with or without a moving field, and never
with `rebalance=False`. Until 2026-12-26 they rebalanced a moving field only,
as diffusion: the 11-group HP-MR SP3/SDP3 drum transients and the coupled SP3
stepper then stopped at 200 sweeps a step (dt 10 ms, amplitude error 5e-5 and
2e-4 against a target of about 3.8e-7), and converge in 25-54 sweeps a step
rebalanced. On small 2- and 3-group absorption steps without drift the
default takes 1.5-4.5 times fewer sweeps than the plain Anderson step, at a
smaller error, and about as many on a 2-layer prism core at 1.25 ms
(SP3 126 against 112 over 16 steps, SDP3 119 against 126).
Sometimes the SP_N/SDP_N rebalance does not apply. That is the case after
a sweep with `Fx - W(delta) <= 0` (the step's prompt map gains emission: a
prompt-supercritical step), or after `FALLBACK_CLAMPS` (3) sweeps in a row
with the factor at its clamp (0.5 or 2). What happens then depends on
`anderson_depth`, whether the rebalance is on by default or by
`rebalance=True`:

- With `anderson_depth > 1` (the default 5), the step falls back. It turns
  the rebalance off for the rest of that step and restarts Anderson, and
  `rebalance_fallbacks` counts these steps. Without the fallback, Anderson
  over the clamped iterates stalled on a +1.3 $ step at backward Euler
  10 ms (amplitude error 0.16 after 400 sweeps); with it the step converges
  to the plain step's answer.
- With `anderson_depth=1` (plain Picard, the HP-MR settings), the rebalance
  stays on, because it is what converges those steps. The step issues one
  `RuntimeWarning`, which names the step time, the trigger and the remedy
  (a smaller `dt`, or `anderson_depth > 1`).

The S_N and 2D/1D steppers have no such fallback.

The SP_N/SDP_N, S_N and 2D/1D steps share one within-step fixed point
(`garnet._step_kernel.FixedPointDriver`, since 2026-12-16; diffusion keeps
its own, with the same restart). Anderson's history restarts when a sweep's
source change exceeds 1.5 times the previous one (mixing pairs that no
longer describe the map diverged on C5G7's water). Under plain Picard the
step also watches for two failure modes. A fission-source update that
reverses the previous one, without contracting, three sweeps in a row is a
Picard 2-cycle: the step switches to Anderson over two pairs. With the
rebalance on, an amplitude error that flips sign every sweep while
contracting means the rebalance overshoots: the step lowers the rebalance
weight. Steps that show neither run plain Picard throughout. The constants
and counters (`CYCLE_SWEEPS`, `REFLECT_RATIO`, `cycle_switches`,
`rebalance_relaxations`, `anderson_restarts`, and the SP_N/SDP_N fallback's
`FALLBACK_CLAMPS`, `rebalance_fallbacks`) are on every transport
stepper. A step whose fixed point converges to a non-positive total fission
source raises `StepNotConverged` (since 2026-12-26): the step equations have
no positive solution at that width. A prompt-supercritical step with growth
rate alpha amplifies by 1 / (1 - alpha dt) under backward Euler, which is
negative once alpha dt > 1 (+2.55 $ on a small 2-group core at 10 ms gave
P = -2.70, then 1.90, -3.79). The adaptive march retries such a step at a
narrower width; a fixed-width march stops. The diffusion transient refuses
such a step too, with its fixed point and with `step_solver="monolithic"`.
The monolithic solve gives the same -2.71, so the negative power is the BE
system's own solution, not an unconverged iterate. With the HP-MR settings above, SP3 on a small leaky prism core at
backward Euler 1.25 ms takes 9-13 sweeps a step, where the SP_N step raised
`StepNotConverged` before it had these safeguards; SP1 there at 2.5 ms
takes 89 sweeps over eight steps instead of 322. The
[2D/1D solver](sn_2d1d_solver.md#transients) has the tests, the constants
and the measurements.

## Schemes

`TimeControl(scheme=...)` is `"backward-euler"` (the default),
`"bdf1"`–`"bdf6"`, `"crank-nicolson"`, `"theta"` (with `weight=`), or one of
the FTM schemes `"ftm"`, `"ftm2"`, `"ftm-bdf2"` (diffusion and SP_N/SDP_N). `"theta"`
needs its weight, `TimeControl(scheme="theta", weight=w)` with w in (0, 1]:
w = 1/2 is Crank–Nicolson and w = 1 backward Euler. With an adaptive
controller and no scheme, adaptive BDF uses BDF1 and adaptive FTM uses
`ftm-bdf2`.

**Formal order.** Fixed-step BDF3–BDF6 converge only at second order,
although with a smaller error constant than BDF2. Their BDF1/BDF2 startup
steps, at t = 0 and after each restart, run at the full width, and the
startup error persists. Higher order needs startup widths that shrink faster
than `dt`, and the adaptive controller selects such widths. With a fixed
scalar step, BDF3 and BDF4 accept `TimeControl(startup="graded")`. The march
then starts at t = 0, and after each event, from `dt*(dt/t_end)**((q-1)/2)`,
and grows the width by 1.5 up to `dt`. The measured orders are 2.97 and 4.19,
against 2.09 and 2.00, for 8–17 extra steps. Every other scheme refuses it:
BDF1 and BDF2 keep their order at a constant width, BDF5 and BDF6 diverge on
such growing steps, and the other schemes have no BDF start-up. The graded
steps are ordinary steps in `result.times` and `on_step`. A driver with its
own schedule, such as `run_lra2d_cpu`, takes
`garnet.graded_bdf_widths(t_end, dt, order)` as its `dt`.

**Crank–Nicolson** is second order for data that are continuous at t = 0. It
stays second order across restarts, which re-seed its explicit half from the
post-event state. For a perturbation applied at t = 0 it is first order,
because its first explicit half uses the t = 0 steady state. Each method
re-seeds its own way. SP_N/SDP_N applies the post-event operator to the moment
state. S_N (2D/1D included) does it per ordinate, from the last step's rate
plus the jump of the local terms, without a streaming apply. SP1 equals the
diffusion transient's restarted CN to 1.7e-13. S_N and 2D/1D stay second order
across the event.

## Step widths and events

`dt` is a scalar fixed width, an explicit list of widths summing to `t_end`,
or the first width of an adaptive march. Every scheme takes any widths. BDF
takes the variable-step formula across a width change, and the theta-method
and Crank–Nicolson rescale the explicit half they carry to the new width
(Crank–Nicolson measured order 2.01 on alternating 0.6h/1.4h widths). An
explicit or graded schedule ends exactly on `t_end`: the last step end is set
to it, and the widths stay as given.

`event_times` must lie strictly inside `(0, t_end)`. With fixed steps every
event becomes a step end. Events on the grid `k*dt` of a scalar `dt` (with
`t_end` a multiple of `dt`) keep the constant width. Otherwise the step
containing an event is split there, and a grid endpoint within `1e-3` of the
local step width of an event is moved onto the event instead, so no sliver
step is created (`t_end` itself is never moved). With `startup="graded"` the
graded schedule ends a step on each event and grades again after it.

The step meant to end on an event ends on it exactly. A sum of widths misses
an event by the last bit (3 × 0.1 > 0.3), so the schedule sets that step's end
time to the event, and the stepper receives it as `advance(dt, to=t)`. A
stepper without `to=` is checked after the step and raises if it missed. The
adaptive march hits the same times exactly. A control jump is therefore never
crossed by a long step, nor read by the step that ends on it.

The event endpoint belongs to the old smooth segment. The callback's value at
`t_e` must be the pre-event state, as its value at t = 0 is. Write
`t > event` when the new state begins there. History is discarded before the
step *leaving* the event, which restarts at order one. This holds for fixed
and adaptive steps, for every method, and for the low-level
`bdf_restart_times`.

The low-level diffusion `TransientSolver.solve(step_alignment_times=...)` adds
stops that steps end on exactly without a restart. A coupled driver uses them
for thermal exchange times. A fixed schedule must already end steps there;
they are checked, and those step ends are set to them exactly. They do not
combine with a graded start.

## Adaptive BDF

```python
from garnet import AdaptiveBDF, TimeControl

run = core.transient(
    t_end=0.1, dt=0.005, device="auto",
    time=TimeControl(scheme="bdf3",
                     adaptive=AdaptiveBDF(rtol=1e-3, min_dt=1e-7, max_dt=0.01,
                                          automatic_order=True)),
    materials_at=lambda t: {"fuel": poisoned} if t > 0.035 else {},
    event_times=[0.035],
)
```

The controller is the same for every method. It takes the predictor–corrector
defect of the scalar flux and precursors, with one RMS error per field
(`error_norm="blockwise"`, the default;
`error_norm="concatenated"` keeps the original joined-state norm). A
rejected step is undone by restoring the saved state, and with
`automatic_order` it also selects the order. Steps end exactly on the event
times and on `t_end`. `on_step` sees each accepted step once and never a
rejected trial. Supplying `AdaptiveBDF` selects monolithic stepping for
diffusion unless `step_solver` was given. Controller tolerances govern a
local defect estimate, so assess time convergence for the observable and
transient of interest.

A trial step whose within-step fixed point, or implicit feedback loop, runs
out of iterations raises `garnet.transient.StepNotConverged` (a
`RuntimeError`). The controller restores the saved state as for a rejection
and retries at half the width, where the time term damps the fixed point
more. The trial is listed with the rejected ones, with an infinite error in
`rejected_errors`. Later widths are capped at the retried width, and the cap
grows by 2^(1/8) per accepted step, so a wider step is tried again after a
few steps. The run stops with a `RuntimeError` when the step fails at
`min_dt`, or after `max_rejections` consecutive rejections. A fixed-step
march raises the first `StepNotConverged`.

With no history (t = 0, a restart) the defect is taken against an
explicit-Euler predictor from the right-limit rates: the materials just after
the start. This gives an O(h²) defect like later steps, so a fast prompt jump
is resolved rather than rejected down to `min_dt`. For S_N the rates come
without a streaming apply, since across a material jump only the local terms
change. With per-material kinetics (diffusion), the diffusion step supplies
this prediction itself, with its per-material β and λ.

A coupled driver can put its own state in the error test through the
diffusion solver's hooks. `adaptive_error_state(t, dt) -> (corrected,
predicted)` is appended to the norm. `adaptive_order_error_state(t, dt,
order)` gives the candidate-order defects of the same state.
`adaptive_order_callback(order)` is called after an accepted step selects the
next order. A constant startup prediction there is still an O(h) defect.

Every adaptive BDF run is on this shared controller, diffusion with
per-material kinetics, the coupled-driver hooks and `step_alignment_times`
included. The diffusion loop that had its own controller and schedule is
kept frozen, bit for bit, as `garnet.reference.diffusion_loop`, the
reference the shared controllers are checked against
(`tests/verification/test_reference_diffusion_loop.py`).

`startup="graded"` with an adaptive controller raises `garnet.Unsupported`:
the controller chooses the start-up widths itself.

## The FTM family (diffusion and SP_N/SDP_N)

The experimental schemes `"ftm2"` and `"ftm-bdf2"` take fixed or explicit
widths. The latter supplies a damped, full-state transformed BDF2 recurrence.
Both refuse `AdaptiveBDF`. See the
[damping checkpoint](../vv/studies/exponential-second-order/CHUNK3.md) for
safeguards, precursor differences and the measured limits.

Neutron/precursor adaptation uses a separate opt-in controller
(`garnet.time_march.AdaptiveDoublingMarch`):

```python
from garnet import AdaptiveFTM

transformed = core.transient(
    t_end=0.1, dt=0.005, device="cpu",
    time=TimeControl(scheme="ftm-bdf2",
                     adaptive=AdaptiveFTM(rtol=1e-4, output_rtol=1e-4,
                                          min_dt=1e-10, max_dt=0.01)),
    materials_at=lambda t: {"fuel": poisoned} if t > 0.035 else {},
    event_times=[0.035],
)
```

`AdaptiveFTM` supports `ftm2` and `ftm-bdf2`. Omitting the scheme selects
`ftm-bdf2`. Omitting the spatial solver selects `monolithic` for diffusion,
as SP_N/SDP_N do by default; those take either. It compares
a full step with two half steps in physical flux and precursor fields, then
commits the two-half-step state once per macro endpoint. Rejections restore
the physical state, frequency samples and recurrence histories. Callbacks and
reported times include only committed macro endpoints. Events follow the BDF
convention: use `t > event`.

Each group/family has a separate active-volume weighted RMS error, and the
maximum controls acceptance. Scaling uses
`atol + rtol * max(abs(start), abs(fine))`, with scalar `atol=0` by default.
The raw full/fine difference has no Richardson divisor. The width controller
defaults to `max_factor=1.2` and `rejection_strategy="error"`. Its other width
controls match `AdaptiveBDF`, without automatic order selection. `min_dt` and
`max_dt` bound macro widths; internal half widths are half that.

`local_error_blocks` and `rejected_error_blocks` list flux-group errors, then
precursor-family errors. `ftm_trial_diagnostics` and
`rejected_ftm_trial_diagnostics` keep each full/half trial's width, order,
frequency, fallback and correction counts. An early invalid-population retry
can stop after the first half. Solve and iteration counters include discarded
full steps, both halves, refinements and rejected attempts. `time_orders` uses
the minimum active trial order. `step_frequencies`,
`step_frequency_log_defects` and `ftm_fallback_reasons` describe the final
half. `step_frequency_refinements` totals every trial of an accepted attempt,
including any discarded work when an estimator fallback replays the attempt.
The backward-Euler startup counts internal accepted half steps.

Set `output_rtol` to also restrict widths for linear output. The controller
compares the physical first-half-step state with the average of the starting
and final states. Each group and precursor family has a separate
active-volume weighted RMS chord defect, scaled by
`output_atol + output_rtol * abs(midpoint)`. A separate scalar check applies
the same scale to the midpoint relative power, including changing fission
coefficients. `output_atol` defaults to zero and requires `output_rtol`. It is
an absolute floor in each field's units, and in P/P0 for power. Initially zero
fields follow the same zero-scale rules as the state defect. This check uses
the existing first half step and adds no spatial solve. The state and output
checks each propose a width, and the smaller proposal wins. The chord defect
uses square-root scaling because it is O(h²).

With this option, `local_errors` and `rejected_errors` contain the maximum of
the state and output defects. `local_error_blocks` and `rejected_error_blocks`
keep the full/fine physical state defects. `output_error_blocks` and
`rejected_output_error_blocks` contain the chord defects in flux-group,
precursor-family, then scalar-power order. The output arrays stay empty when
the option is omitted or `output_rtol=None`. Macro times, callbacks and the
linear `power_at` formula keep their meaning.

An experimental `AdaptiveFTM(estimator=...)` selects the state check:

| Value | State check and solve cost |
|---|---|
| `"step-doubling"` (default) | Full step versus two half steps; three endpoint solves before frequency refinements. |
| `"history"` | Quadratic physical-history prediction versus the two-half-step endpoint; normally two endpoint solves. Uses step doubling when history is unavailable or unsafe. |
| `"history-audit"` | Records both estimates on the same eligible trials, keeping the step-doubling decisions and its three-solve trajectory. |

The history prediction uses the previous accepted midpoint, the macro start
and the current midpoint, with their actual widths. It stores physical flux
and precursor fields, so a changed frequency does not mix exponential frames.
The raw prediction/correction defect uses the same per-field norm and has no
Richardson divisor or universal error constant. It can be more restrictive on
a nearly exact exponential tail, because it still sees physical curvature.
`output_rtol` remains an independent midpoint/chord check in all modes.

Startup, explicit events, backward-Euler safeguards and half-width ratios
outside `[0.25, 2]` use step doubling. If a provisional half step
unexpectedly enters a backward-Euler safeguard, the controller rolls back and
replays that macro attempt with step doubling. Its discarded half solves and
frequency refinements stay charged, so an attempt can exceed three solves.
The error order uses the replayed trajectory; the work diagnostics keep all
discarded trials.

`ftm_estimator_diagnostics` and `rejected_ftm_estimator_diagnostics` contain
`method`, `reason` and `history_error_blocks` for each macro attempt in the
two opt-in modes; the default mode leaves them empty. A `None` history defect
means there was not enough safe second-order history. In `"history"` mode,
`local_error_blocks` contains the selected history or fallback full/fine
defects. In audit mode it always contains the full/fine reference defects.
The [estimator checkpoint](../vv/studies/exponential-second-order/CHUNK6.md)
records same-trial calibration and matched physical error/work comparisons.

The [TWIGL assessment](../vv/studies/exponential-second-order/CHUNK7.md) also
checks spatial fields and region powers. Its ramp shows that a smaller
`AdaptiveBDF(max_dt=...)` can meet the linear-output budget with less work
than tightening `rtol` at a larger cap. Choose output resolution
independently of the state tolerance for every scheme, and keep mesh error
separate from temporal error. This study does not establish an FTM
performance gain.

The FTM controller excludes implicit feedback, external error state and
thermal coupling. Local midpoint checks do not certify every interior point
or the accumulated integration error, so keep physical output budgets
separate from either local tolerance. A jump in the recorded power itself
needs two-sided event output, which this continuous chord does not provide.
The [adaptive checkpoint](../vv/studies/exponential-second-order/CHUNK4.md)
records the original rapid-growth interpolation limit. The
[output checkpoint](../vv/studies/exponential-second-order/CHUNK5.md) records
its resolution and the remaining cost comparison.

## Results: one record for every method

Every method's `TransientResult`, and every stepper's `result()`, carries the
same per-step record:

| Field | Meaning |
|---|---|
| `time_scheme` | The scheme's name, e.g. `"bdf2"` |
| `times`, `power` | Accepted times (t = 0 included) and `P/P0` |
| `step_widths` | Width of each accepted step; they sum to `t_end` |
| `time_orders` | Order each accepted step used (1 at t = 0 and after a restart) |
| `step_iterations` | Iterations of each accepted step |
| `local_errors`, `next_time_orders`, `order_candidate_errors` | Adaptive: the accepted steps' defects and order selection |
| `rejected_steps`, `rejected_times`, `rejected_step_widths`, `rejected_time_orders`, `rejected_step_iterations`, `rejected_errors` | Adaptive: each rejected trial (`inf` error for a trial that did not converge) |

The model's `TransientModelResult` forwards these fields from `raw`. A
quasi-static result carries `time_scheme`, `time_orders`, `step_iterations`
and `step_widths` of its amplitude march, for every method.

`on_step(t, flux, power)` is called after each accepted step, never at t = 0
and never for a rejected trial. `flux` is a private copy of the scalar flux,
one array per group with the grid's shape (also for 2-D Cartesian S_N and for
2D/1D, whose marches run in their own layouts), so editing it does not touch
the march.

## Steppers and checkpoints

`model.stepper(t_end, dt, method=..., time=TimeControl(...))` returns the
same transient as a step-wise solver for a coupling host. `initialize(dt)`
solves the t = 0 state. `advance(width)` takes one step, or with adaptive BDF
one coupling window in which the controller chooses the steps and lands on
the window's end. The adaptive history restarts at each window start, since
partner fields held per window make the cross sections jump there.
`restart()` restarts the history before the next step, as an event does.

The host may change the width between steps under every scheme (a
cut-back, a rollback retry, a remainder sub-step). BDF takes the
variable-step formula on the steps whose history holds another width, and the
theta-method rescales its carried explicit half. The S_N and 2D/1D steppers
keep the exact constant-width coefficient tables while the widths are equal
and take the formula only after a change (`BDF.width_history`,
`BDF.prepare_uniform`, `BDF.prepare_step(..., exact_uniform=True)`); the
diffusion and SP_N/SDP_N steppers take the formula on every step, which
equals the tables to round-off at equal widths. `variable_dt=True` makes the
S_N steppers take the formula on every step too. An S_N
checkpoint without a step-width history (an older format) continues only at
its own width. A graded start is refused here: the host chooses the widths.

`save_state()` / `restore_state()` roll back bit for bit, the controller's
state included. `state_to_bytes()` / `state_from_bytes()` write and read a
checkpoint with a format number and the problem's fingerprint (method, order,
grid, groups, families, scheme, adaptive, backend). They refuse a checkpoint
of another problem, naming the field, and refuse CPU↔GPU restores. A
checkpoint carries `k0` and the rest of the t = 0 state, so it restores onto a
fresh stepper of the same problem initialized from other inputs. See
[coupling](coupling.md) for the hosts (MOOSE, preCICE).

## Quasi-static marching

Quasi-static marching is a property of the march:

```python
from garnet import QuasiStatic, TimeControl

qs = core.transient(
    t_end=0.1, dt=0.005, method="sp3",
    time=TimeControl(scheme="bdf2", quasistatic=QuasiStatic(shape_dt=0.02)),
    materials_at=lambda t: {"fuel": poisoned} if t > 0.035 else {},
)
```

Point kinetics advances the adjoint-weighted amplitude and the precursors on
the fine step `dt`. The flux shape is corrected every `shape_dt`, by default
`4 * dt` for `transient()` and 2.0 s (a thermal time scale) for
`coupled_transient()`. `QuasiStatic(method="iqs")` (the default) corrects it
with a time-dependent shape march over the interval: improved quasi-static,
predictor–corrector. `method="adiabatic"` uses instantaneous eigen shapes.
With `shape_dt == dt` IQS reproduces the method's full transient. The shapes
come from diffusion, `sp1`–`sp7`, `sdp1`–`sdp3` or `sn` (neutron only;
`coupled_transient` is diffusion only, and `sn-2d1d` has no quasi-static
march). The march takes one fixed `dt`: a list of widths and `event_times`
are refused, and so is `initial_steady` for the transport shapes, which solve
their own initial state.

The S_N march weights reactivity, generation time and β_eff alike with the
angular adjoint ψ†(Ω) (the scalar adjoint until 28 December 2026). A frozen
shape then gives ρ to second order for changes of Σt and of the P_L
scattering too, and the power error at coarse shape steps is lower: 1.7e-3
against 3.0e-3 (tri SCB) and 4.0e-3 (P2) at `shape_dt = 2 dt` on a two-group
fission step. An angular Λ next to a scalar-weighted ρ would lose the
`shape_dt == dt` identity (2e-3). The march keeps the adjoint angular flux,
and the per-ordinate time derivative at each shape, in memory. The ordinate
set must contain the reverse of every direction, as all built-in sets do.

The same `TimeControl`'s `scheme` and `startup` set the IQS corrector's march
and the amplitude/precursor march. Both take backward Euler or BDF, restarted
at each shape interval. Adaptive control, theta and the FTM schemes are
refused, since the corrector restarts every interval from a non-stationary
state. Against a fine full transient with `shape_dt = 4 dt` and 4 corrector
substeps, BDF2 lowers the maximum power error from 2.52e-3 (backward Euler)
to 1.68e-3.

The IQS predictor–corrector replays each shape interval from its start, with
the end-shape correction to ρ, Λ and β interpolated in time, until the end
power changes by at most `iqs_iteration_tol` (default `1e-4`). After
`iqs_max_iterations` replays (default 4) the interval is rejected and retried
at half width. It is also rejected when the corrector's own end power differs
from the accepted power by more than `iqs_predictor_tol`. The HP-MR guard
profile is checked under this rule
([record](../vv/studies/hpmr-iqs-gh200/README.md)). `result.counters` reports:
- `iqs_corrector_iterations` (replays) and `iqs_max_iteration_change_ppm`;
- `iqs_interval_rejections`, split into `iqs_predictor_interval_reductions`
  and `iqs_unconverged_rejections`;
- `iqs_predictor_interval_recoveries`;
- `iqs_unconverged_accepts` and `iqs_predictor_tol_accepts`, which count
  one-fine-step intervals that cannot be halved further;
- `thermal_redos`, the thermal windows re-stepped after a power correction.

See the
[quasi-static plan](quasistatic_acceleration_plan.md#predictor-corrector-iqs-2026-10-29-audit-fix)
for the algorithm and measured accuracy.

## Moving precursors (liquid fuel)

With `precursor_flow` (diffusion, SP_N/SDP_N, S_N and 2D/1D, on Cartesian,
r-z and triangular grids), the precursors
are advected by a velocity field and returned through an external loop
([precursor_drift.md](precursor_drift.md)). Unstructured meshes have no
drift: a `PrecursorFlow` on a `Mesh` or `MeshGrid` raises
`garnet.Unsupported`.
- **Time schemes:** backward Euler, BDF and the theta-method, with fixed,
  variable or adaptive BDF steps. The FTM family is refused.
- **Fixed-point steps:** the precursor transport is solved inside the
  fission-source sweep, and the steps whose field moves are rebalanced by
  default (`rebalance=None`; SP_N/SDP_N rebalance every step by default).
- **Monolithic steps:** the drift's linear part is eliminated into the FGMRES
  operator.

## Low-level solvers and deprecated spellings

The model API takes the time settings only through `time=TimeControl(...)`.
The low-level transport solvers' `solve()` (`TransientSPNSolver`,
`TransientSDPNSolver`, `TransientSNSolver`,
`garnet.sn2d1d_stepper.TransientSN2D1DSolver`) take `time=` as well; the SP3
and SDP1 transients are `TransientSPNSolver(order=1)` and
`TransientSDPNSolver(order=1)`. The diffusion
`TransientSolver.solve()` takes `time=` and keeps the loose keywords as its
documented internal layer, with `bdf_restart_times`, `step_alignment_times`
and the coupled-driver hooks.

| Deprecated (warns) | Use |
|---|---|
| transport `solve(time_scheme=, time_weight=, bdf_startup=, adaptive_bdf=)` | `solve(time=TimeControl(scheme=, weight=, startup=, adaptive=AdaptiveBDF(...)))` |
| `transient(quasistatic=True, shape_dt=, shape_method=)` | `transient(time=TimeControl(quasistatic=QuasiStatic(shape_dt=, method=)))` |
| `coupled_transient(quasistatic=True, shape_dt=, shape_method=)` | `coupled_transient(time=TimeControl(quasistatic=QuasiStatic(...)))` |
| `TriSNTransportSolver(cmfd_aggregate=b)` | `cmfd_coarsening=b` (also coarsens the steady CMFD; the deprecated name still coarsens the transient step alone) |

The model's loose keywords (`transient(time_scheme=...)`) raise. The
deprecated spellings above run the same march and will be removed in turn.
