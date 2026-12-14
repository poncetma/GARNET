# Moving precursors (liquid fuel)

In a liquid-fuelled reactor (molten salt, aqueous) the delayed-neutron
precursors move with the fuel: some decay outside the core, and those that
come back have been carried downstream. GARNET's diffusion steady state and
transient model this as

    dC_i/dt + div(u C_i) = beta_i S - lambda_i C_i,    i = 1..I,

with a velocity field `u` given by the user or a coupled flow code (MOOSE),
and an external loop that returns the fuel to the core inlet after a delay.
It is available for diffusion, SP_N/SDP_N, S_N (2-D Cartesian and
triangular, 2-D or prisms) and 2D/1D transients and their steppers, on
Cartesian, r-z and triangular (hex-lattice) grids.

- **Code:** `garnet/precursor_drift.py`.
- **Plan:** [model_api_expansion_plan.md](model_api_expansion_plan.md),
  "Future: moving precursors for liquid-fuelled reactors". Status is at the
  end of this page.
- **Tests:** `tests/verification/test_precursor_drift.py`; triangular grids
  and 2D/1D: `tests/verification/test_precursor_drift_tri_2d1d.py`.

## Use

```python
import numpy as np
from garnet import ExternalLoop, PrecursorFlow, TransientSolver

velocity = np.zeros((3,) + grid.shape)   # cell-centred, cm/s: x, y, z components
velocity[2][fuel_channels] = 20.0
flow = PrecursorFlow(grid, velocity, fluid=fuel_channels,
                     loop=ExternalLoop(transit_time=16.0))   # or volume=... cm^3

solver = TransientSolver(grid, problem_at, kinetics, precursor_flow=flow)
result = solver.solve(t_end=10.0, dt=0.05, time_scheme="bdf2")
result.k0                  # includes the reactivity lost to the drift
result.precursor_outlet    # per step: flow-weighted outlet concentration per family
result.precursor_inlet     # per step: what the loop returned at the inlet
```

`kinetics` must have `chi_delayed`. Precursors carried out of the fuel emit
with that spectrum, not with the chi of the material they reach, which is
zero in a reflector.

- **A time-dependent field:** `precursor_flow` may be a callable
  `t -> PrecursorFlow` instead, giving the field at the end of each step (a
  pump start or coast-down). Return the same object while the field does not
  change, because the operator's sweep order and the factorizations are
  cached on it.
- **Velocities:**
  - `velocity` gives cell-centred values. A face takes the mean of its two
    cells, and a domain-boundary face takes its cell's value.
  - `face_velocity=(ux, uy, uz)` gives the normal velocities on the faces
    instead, shapes `(nx+1, ny, nz)` and so on. A field that is discretely
    divergence-free stays so this way.
- **Walls:** `fluid` marks the cells the fuel occupies. A face between a fluid
  and a non-fluid cell carries no flow.
- **Inlet and outlet:** domain-boundary faces with inflow form the inlet, and
  those with outflow form the outlet.
- **r-z grids:** the x axis is r and the y velocity must be zero. Volumes and
  areas are full annuli.
- **Triangular lattices:** `PrecursorFlow(tri_grid, velocity)` builds a
  `TriPrecursorFlow` on the `TriGrid` of a `TriReactor` (2-D or prisms),
  `velocity` of shape `(3, *grid.shape)`. x and y are in the rasterizer's
  frame (`garnet.hexraster.TriRaster`; `garnet.coupling.cell_centroids(grid,
  raster)` gives the cell centroids to evaluate a field at), z along the
  extrusion; a 2-D lattice takes no z flow. `face_velocity=(u_hyp, u_v, u_h[,
  u_z])` gives the normal velocities per face family instead, along
  `garnet.precursor_drift.TRI_FACE_NORMALS`. The lattice edges and the z ends
  are the inlet and outlet: the flow does not wrap around a periodic
  lattice.

### Coupled to MOOSE

A flow code supplies the velocity as coupled input fields. `coupled_flow`
turns three named inputs into the `flow_at(t, inputs)` that
`Model.stepper(..., with_inputs=True)` takes:

```python
from garnet import ExternalLoop, coupled_flow

flow_at = coupled_flow(model.grid, ("velocity_x", "velocity_y", "velocity_z"),
                       fluid=fuel, loop=ExternalLoop(volume=loop_volume),
                       initial=steady_velocity)   # the field of the t = 0 state
stepper = model.stepper(t_end, dt, materials_at=materials, with_inputs=True,
                        precursor_flow=flow_at, tol_step=1e-8)
app = model.moose_app(stepper, fields_in={"vel_x": "velocity_x",
                                          "vel_y": "velocity_y",
                                          "vel_z": "velocity_z"})
```

- **The t = 0 velocity:** `stepper()` computes the t = 0 steady state before
  any transfer, with the `initial` velocity, or with fuel at rest when
  `initial` is None. Give the velocity of the flow code's own steady state
  there.
- **Checkpoints:** `backup()` / `restore()` bytes include the loop's delay
  line, so MOOSE's restore-and-retry is exact. A drift checkpoint is refused
  by a stepper without flow, with the reason named.
- **Changing velocity:** a new velocity input takes effect from the next step,
  as the cross sections do. The theta-method's explicit half uses the field of
  the previous accepted step, stored with the march, so restoring and
  repeating a step with the same inputs is bit for bit.
- **Units and velocity-only coupling:** `coupled_flow(..., scale=100.0)` takes
  a host's velocities in m/s. With `with_inputs=True` and only a coupled
  `precursor_flow`, `materials_at` may be omitted.

## Method

**Precursor transport.**
- **Discretization:** conservative first-order upwind finite volumes on the
  face flows `Q_f = u_f A_f`. Per unit volume `U C = (sum_out Q C_cell -
  sum_in Q C_upwind) / V`, so `s I + w U` is an M-matrix for any field, even
  one that is not divergence-free (`flow.divergence` reports the net outflow
  per volume).
- **Sweep or LU:** without recirculation, the cells are ordered once into
  dependency levels, and a family is solved in one sweep, level by level. A
  field with a cycle uses a sparse LU per (s, w) instead.
- **Accuracy:** upwinding is first order in space. The analytic profile test
  halves its error with each mesh doubling. Resolve the flow direction
  accordingly.

**External loop.** The outlet concentration is the flow-weighted mean over
the outlet faces. The loop is plug flow, and fuel entering at t left the
outlet at t' and has decayed by `exp(-lambda (t - t'))`:
- `ExternalLoop(transit_time=)` gives `t' = t - tau`;
- `ExternalLoop(volume=)` places t' where the pumped volume since t' equals
  the loop volume, so a coast-down lengthens the delay.

The outlet history is kept at accepted times and interpolated linearly
(second order). Before t = 0 the loop is at the initial steady state. When
the delay is shorter than a step, the share of the current outlet that
returns within the step is solved implicitly.

**Loop closure.** Every precursor solve is affine in the inlet value, so the
loop closes exactly with two sweeps (one cached) and a scalar equation per
family, with no iteration.

**Steady state.** The eigenproblem emits
`chi_d lambda (lambda + U)^-1 beta nuSigma_f phi / k` with the loop closed.
Power iteration keeps its symmetric positive definite group solves, with the
drift term added to the fission emission at each outer. The initial
precursors are the drifting equilibrium, not `beta S / lambda`.

**Default steady tolerance.** Without drift, any converged flux gives an exact
local equilibrium. With drift the equilibrium is the eigenvector's, so a
loosely converged eigenvector starts the transient off balance: on an r-z
core, the default `tol_source=1e-7` left a 5e-6 power drift in a null
transient. When the field moves at t = 0 and no `steady_kwargs` is given, the
eigen solve therefore uses `tol_k=1e-10, tol_source=1e-9`
(`garnet.precursor_drift.DRIFT_STEADY_TOLERANCE`).

**Transient step.** With the BDF form, `(a0 + lambda dt + dt U) C^{n+1} = H +
dt beta S + dt b_in C_in`. The theta-method weights the transport the same way
as decay and production: `(1 + w lambda dt + w dt U) C^{n+1} = C^n - (1-w) dt
(lambda + U) C^n + (1-w) dt (beta S^n + b_in C_in^n) + w dt (beta S + b_in
C_in)`. The group operator stays symmetric positive definite, as the plan
asks:
- the local part `(beta - bcoef) S` (bcoef = `beta a0 / (a0 + lambda dt)`) stays
  implicit in the fission emission weights, as without flow;
- the rest of the delayed emission, `D(S) = lambda C(S) - (beta - bcoef) S`,
  is the delayed source, solved at every sweep of the fission-source fixed
  point. Anderson acceleration keeps working on that map.

**Monolithic steps** (`step_solver="monolithic"`, which adaptive BDF and
implicit feedback need) keep the precursors eliminated. The FGMRES operator
subtracts the drift's emission linear in S, `D(S) - D(0)`, one precursor solve
per family per product. The right-hand side carries `D(0)`, and the diffusion
blocks stay the preconditioner. The step is then the exact linear endpoint,
with no outer iteration: 17-19 FGMRES iterations per step on the 1-D slab.

**Adaptive BDF.** The start-up predictor (after t = 0 and every restart)
includes the drift's share of dC/dt, `-(U C - b_in C_in)`. That is the
diffusion step's own predictor, and for the transport steppers it comes
through `garnet.time_march`'s `precursor_transport_rates` hook. At a drifting
equilibrium it predicts no change. Without that term, the first step was
rejected 12 times.

**Transport.**
- **SP_N/SDP_N:** coupled through the scalar fission source with the same
  `DriftCoupling`. SP1 with drift equals the diffusion transient with drift,
  to 1e-12 in k.
- **The S_N t = 0 eigenproblem:** with a moving field it runs as plain power
  iteration, because its CMFD outer acceleration solves a coarse problem
  without the drift. The angular flux is seeded from the steady source
  including the drift's emission.
- **The S_N step CMFD:** with `step_acceleration="auto"` it is used only on
  steps whose field is at rest; an explicit `"cmfd"` is refused.
- **Triangular S_N:** the same as the Cartesian engine: the t = 0
  eigenproblem by power iteration (Anderson-accelerated) with the drift's
  emission in each group source; there is no step CMFD on triangles.
- **2D/1D:** the t = 0 eigenproblem keeps its CMFD, which carries the axial
  coupling. The drift's emission rides in a per-cell fission spectrum,
  `chi_eff = chi + D(F) / F`, refreshed from every outer's fission source F
  and seen by the planar sweeps, the CMFD (fine, coarse or device) and the
  nodal closure alike; at the fixed point `chi_eff F = chi F + D(F)`
  exactly. It needs F > 0 wherever precursors go (fuel cells): a flow into
  non-fissile cells is refused. The nodal closure's per-step refit takes the
  t = 0 `chi_eff` too, so at equilibrium it is the steady nodal problem
  (with the material chi the drift's emission took the transverse leakage's
  shape, and a null transient drifted 7e-3). The march is the S_N
  stepper's, in the engine's stacked-plane layout (`DriftCoupling` maps it
  to the grid's cells).
- **Rebalancing:** the transport steppers rebalance the steps that move.

**Rebalance.** The part of D linear in S is added to the rebalance's emission
weight through one adjoint precursor solve per family, so the whole-core
rebalance stays consistent. With `rebalance=None` (the default), rebalancing
is on for the steps whose field moves: the drift's lagged transport slows the
amplitude mode, and rebalancing halved the sweeps (372 against 784 on the
slab of the tests). Without it, one step at `tol_step=1e-10` stalled at the
inner-solve noise floor. Pass `rebalance=False` to turn it off.

**Zero velocity.** A field that moves nothing takes the solver's own path, so
`u = 0` gives today's results bit for bit, steady state included. A pump
start from rest matches the solver without flow until the pump starts.

## Supported and not yet

| | |
|---|---|
| Methods | diffusion (`TransientSolver`), SP_N/SDP_N (`TransientSPNSolver`, `TransientSDPNSolver`, `TransientSDP1Solver`, `TransientSP3Solver`), S_N (`TransientSNSolver`: the 2-D Cartesian engine, the triangular engine in 2-D and on prisms), 2D/1D (`TransientSN2D1DSolver`, FD, SP3 and nodal axial closures); their steppers; `Model.stepper(precursor_flow=)` (`TriReactor` included) and `Model.transient(solver_kwargs=dict(precursor_flow=...))` |
| Grids | structured `Grid`: Cartesian and r-z (S_N: nz = 1; 3-D through 2D/1D); `TriGrid` (diffusion, SP_N/SDP_N, S_N, 2D/1D) |
| Time schemes | backward Euler, BDF2-BDF6, the theta-method / Crank-Nicolson; fixed or variable steps, graded BDF start, restarts, alignment times, adaptive BDF (diffusion: monolithic steps) |
| Step solvers | diffusion: fixed point and monolithic, implicit feedback included |
| Devices | CPU and GPU (the precursor solve runs on the host; fields move each sweep or product) |
| Refused, with the reason | the FTM family; the adjoint, Wielandt shift and CMFD in the eigenproblem with drift (the S_N transients switch their t = 0 solve to power iteration; 2D/1D keeps its CMFD through chi_eff); the S_N step CMFD on moving steps (explicit `"cmfd"`); flow into inactive cells; 2D/1D: precursors reaching non-fissile cells; `initial_steady` with a moving field (S_N, 2D/1D); missing `chi_delayed` |
| Not yet | unstructured meshes (`MeshModel`), IQS, beta_eff and perturbation theory with drift |

## Verification

All in `tests/verification/test_precursor_drift.py`:

- **Analytic 1-D profile with a loop:** the precursor profile converges at
  first order, and the outlet matches to 2e-3 at 200 cells.
- **Analytic drift k-loss:** a flat-flux slab with six U-235 families,
  20 cm/s and an 8 s loop loses 204.84 pcm, against
  `1 - sum_i beta_i (1 - f_i)` to 1e-3. The error halves with the mesh, and
  this is the scale of the MSRE's ~200 pcm.
- **Independent dense model:** a block eigenproblem and backward-Euler block
  solves of flux and precursors, with its own upwind and loop. It matches k to
  1e-12 and the power and precursors to 1e-9. The drift costs that slab
  84 pcm.
- **Zero velocity and pump start:** zero velocity equals the solver without
  flow bit for bit, and so does a pump start until the pump runs.
- **Null transients and orders:** with flow and loop the power stays at 1 to
  1e-9 (BE, BDF2, Crank-Nicolson, monolithic BDF2). The observed orders with
  flow and interpolated loop returns:
  - backward Euler 0.96;
  - BDF2 1.97, fixed-point or monolithic;
  - Crank-Nicolson 1.94, first order through a kink at t = 0 on coarse steps,
    as without flow.
- **Monolithic steps:** match the dense model to 2e-11.
- **Adaptive BDF:** agrees with a fine fixed-step run to 1.7e-5 at
  rtol 1e-6. A null transient takes 6 steps with no rejection, and coupling
  windows restore exactly.
- **Transport:**
  - SP1 equals diffusion with drift;
  - SDP3 and S_N lose 83.5-83.7 pcm on the slab, as diffusion does;
  - zero velocity is bit for bit for both, the S_N step CMFD included;
  - null transients stay flat (S_N 5.6e-10; 5.8e-7 before its seeding carried
    the drift).
- **Checkpoints and Model:** checkpoint round trips are exact (delay line
  included). `Model.stepper` takes the velocity from coupled inputs.
- **Broken on purpose:** each of these fails tests:
  - the flow reversed in the operator;
  - the loop decay dropped, in the steady state or in the delay line;
  - the drift left out of the initial eigenproblem, or out of the initial
    precursors;
  - the drift term left out of the monolithic operator;
  - the old-time transport left out of the theta-method;
  - the drift left out of either start-up predictor;
  - the S_N eigen hook or its seeding dropped;
  - the SDP_N per-sweep delayed source dropped.

## Code-to-code: the CNRS MSFR cavity benchmark

This is Tiberga et al., Ann. Nucl. Energy 142 (2020) 107428, step 1.1: a
2 m x 2 m molten-salt cavity whose lid-driven flow (0.5 m/s, Re = 40) carries
the precursors. There is no fluid solver: a stream function copies the
flow. It is calibrated on every published flow observable, the step 0.1
velocity centerlines and the step 0.3 temperatures (whose energy equation is
a precursor family for the drift operator). The drift reactivity, not used in
the calibration, is predicted:

| | drho (pcm), 200 x 200 |
|---|---|
| GARNET diffusion | -63.3 |
| GARNET SP3 | -62.9 |
| GARNET S_N | -63.0 |
| benchmark codes | -60.7 to -63.0 |
| Moltres | -62.7 |

- **Delayed-source profiles:** they agree with the participants to about 1 %,
  every code alike (the codes agree among themselves to 0.14-0.67 %).
- **beta_eff (adjoint-weighted):** circulation lowers it from 680 to 616.5 pcm,
  while the unweighted fraction is unchanged in the closed cavity.
- **Copies matching the velocity centerlines alone** give -71.6 to -47.5 pcm.
  The drift is set by the flow under the lid away from the centerline, which
  the centerlines do not constrain.

Case: `garnet.benchmarks.msfr_cavity`; tests: `tests/benchmarks/test_msfr_cavity.py`; report: [vv/verification/code-to-code/msfr-cavity-drift](../vv/verification/code-to-code/msfr-cavity-drift/msfr-cavity-drift.pdf).

**Triangular grids and 2D/1D** (`test_precursor_drift_tri_2d1d.py`):

- **The lattice operator:** a uniform in-plane field is divergence-free to
  1e-15 at any angle (per face or per cell alike); axial flow on prisms is
  the Cartesian column to 1e-14; flow along the rows converges at first
  order to the analytic once-through profile (0.153, 0.083, 0.043 at 8, 16,
  32 rhombi a side); the level sweep and its adjoint are the LU solves; a
  vortex (cycles) goes to the sparse LU.
- **Triangular diffusion:** a radial torus of prisms with axial flow is the
  Cartesian column with drift (k to 4e-12); the analytic 204.84 pcm loss to
  1.5e-3 and 7.6e-4 at 100 and 200 layers.
- **Triangular SP_N/SDP_N** (`test_tri_spn_transient.py`): a radial torus
  of prisms with axial flow is the Cartesian column for SP3 (block and
  U-form), SDP1, SDP3 and SP5 (k to 4e-12, 74.22 pcm), null transients flat
  to 1e-10; a `TriReactor` stepper with drift (SP3, SDP3).
- **Triangular S_N:** the same analytic loss in an optically thin periodic
  medium, to 3.0e-3 and 1.5e-3 at 50 and 100 layers; null transient 3e-12;
  bit for bit at rest; the drift costs a fuel band 236 pcm.
- **2D/1D:** identical layers with reflective ends and the same in-plane
  flow are the 2-D S_N engine with drift, Cartesian and triangular, FD and
  nodal: k to 3e-12 and 1e-13, a step-insertion transient's power to 9e-11
  and 6e-11. Axial flow (130-137 pcm): null transients flat to their step
  tolerance (FD 1e-9, nodal 5e-9 and 1.4e-8, as without flow), bit for bit
  at rest. Checkpoint rollback and a fresh stepper restored from the bytes
  continue the march to 1e-12.
- **Broken on purpose:** a lattice face normal flipped; the drift's emission
  left out of the triangular S_N eigenproblem; chi_eff kept out of the 2D/1D
  CMFD; the nodal refit with the material chi; the stacked-layout index
  ignored -- each fails tests.

## Limits

- **Numerical diffusion:** first-order upwinding smears sharp concentration
  fronts over a few cells. A higher-order (limited) scheme is a later option.
- **Host-side solve:** the precursor solve runs in NumPy. On a GPU each sweep
  (or FGMRES product, for monolithic steps) copies one field per family to the
  host and back, which is small next to the group solves for few families,
  but not free.
- **Slower S_N start:** the S_N t = 0 eigenproblem with a moving field runs
  without CMFD outer acceleration, so the steady solve is slower (not
  2D/1D, whose CMFD carries the drift).
- **Adaptive start through a step:** the adaptive BDF start cannot get through
  an instantaneous large perturbation at t = 0 on the test slab
  (-500 pcm in one step: error 28 at min_dt), with or without flow. That is
  the adaptive start's own limit, not the drift's; ramps work.
- **Interpolated velocities:** a cell-centred field interpolated to faces is
  not discretely divergence-free, and its divergence acts as a spurious
  source or sink of concentration. Pass `face_velocity` when the host code has
  conservative face fluxes.
- **Unbalanced boundary flows:** when the inflow and outflow differ
  (`flow.imbalance`), the loop returns what left, `q_in C_in = q_out C_out`
  decayed (`flow.return_ratio`), and a warning is issued above 0.1 %. An
  unscaled return over-filled the inventory, and at 18 % imbalance the steady
  state was refused.
- **The loop model:** the loop is one plug-flow delay line with a mixed
  outlet, with no mixing volumes or parallel paths.
- **A stopped pump:** nothing enters a stopped loop, so no outlet samples are
  kept while the outlet does not flow. In a volume loop, the fuel that left
  when the pump stopped returns first on restart, decayed over the whole wait.
  A fixed-transit-time loop does not model a stop. The end-of-step flow is
  assumed over each step.
