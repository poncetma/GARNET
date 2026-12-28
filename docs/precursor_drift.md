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
Cartesian, r-z and triangular (hex-lattice) grids: the `precursor_flow` row
of each [capability table](_generated/capabilities.md). Unstructured meshes
have none: a `PrecursorFlow` on a `Mesh` or `MeshGrid` raises
`garnet.Unsupported`.

- **Code:** `garnet/precursor_drift.py`.
- **Plan:** [model_api_expansion_plan.md](model_api_expansion_plan.md),
  "Future: moving precursors for liquid-fuelled reactors". Status is at the
  end of this page.
- **Tests:** `tests/verification/test_precursor_drift.py`; triangular grids
  and 2D/1D: `tests/verification/test_precursor_drift_tri_2d1d.py`; coupled
  input on an identical mesh: `tests/verification/test_coupled_velocity.py`
  and `tests/benchmarks/test_precice_face_velocity.py` (real preCICE).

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
  - `face_flow=(qx, qy, qz)` gives the signed face flows in cm^3/s instead
    (a finite-volume code's volumetric fluxes), same shapes, used as they
    are: `face_flow=u * A` is `face_velocity=u` bit for bit. The r = 0 axis
    of an r-z grid has zero area and must carry no flow.
- **Walls:** `fluid` marks the cells the fuel occupies. A face between a fluid
  and a non-fluid cell carries no flow.
- **Inlet and outlet:** domain-boundary faces with inflow form the inlet, and
  those with outflow form the outlet, whatever the neutron boundary condition
  there (a reflective slab with fuel flowing through it is the analytic test
  below).
- **Symmetry planes:** `symmetry=("x_lo", "y_lo")` (domain faces among
  `x_lo`, `x_hi`, `y_lo`, `y_hi`, `z_lo`, `z_hi`) declares mirror planes of
  the field, on a symmetry part of a core.
  - A cell-centred `velocity` is mirrored there: the face takes the mean of
    the cell and its image, so it carries zero normal flow, as the full
    core's interior face does.
  - A `face_velocity` or `face_flow` must carry none there. More than
    `SYMMETRY_RTOL` (1e-9) of its largest face value is refused.
  - Without `symmetry`, a symmetric cell field gets an inlet or outlet on the
    plane (the boundary cell's own normal velocity). With a loop, that inlet
    re-injects precursors: in a half model, k was 152 pcm off the full
    model's (2D/1D and diffusion alike).
  - Refused (`ValueError` naming the face): a flow with a normal component
    through a reflective x or y face of a Cartesian `Model`, for every method
    (`transient`, `stepper`, a fixed flow or each new flow of a callable or
    of `coupled_flow`). The model API presents those faces as symmetry
    halves and quarters. The Cartesian 2D/1D solver refuses it on its own as
    well, because its reflective radial sides (`radial_bc`, at most one per
    axis) are symmetry planes by construction.
  - Still open to the flow: reflective z faces (a 2-D model's are an
    infinite-height idealization; axial flow through a reflective end is
    tested), `CylindricalModel` and `TriReactor` faces, and the solver
    classes called directly with `bc=` (`TransientSolver`,
    `TransientSPNSolver`, `TransientSNSolver`). There a reflective face is a
    neutron mirror with the fuel passing through, the idealization of the
    analytic slab tests.
  - `coupled_flow(..., symmetry=...)` passes it on. A triangular lattice
    takes none (`Unsupported`).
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
- **Input layout:** each velocity input is a cell field of exactly the
  grid's shape (what `CellFieldMap.scatter` and `match_cells` give) or the
  flat vector of its cells in C order (the order of
  `garnet.coupling.cell_centroids`). Any other shape is refused, including a
  transposed field of the same size, which was reshaped silently before
  2026-12-27. The same rule applies to the face path's flat face vector.
- **Units and velocity-only coupling:** `coupled_flow(..., scale=100.0)` takes
  a host's velocities in m/s. With `with_inputs=True` and only a coupled
  `precursor_flow`, `materials_at` may be omitted.

### Coupled to a flow code on the same mesh

When the flow code runs on GARNET's own mesh, its velocity or face flux is
taken by index: no interpolation, and a discretely divergence-free field
stays divergence-free (a cell-centred field averaged to faces does not).

1. **GARNET's faces.** `garnet.coupling.face_geometry(grid, raster)` (or
   `model.face_geometry()`) lists the faces in the order of one flat face
   vector: the families of the `face_velocity` layout, each C-raveled,
   concatenated. It gives their centroids (in the frame of
   `cell_centroids`), unit normals, areas and the `minus`/`plus` cell of
   each face (the normal points from minus to plus; -1 outside):

   | Grid | Families (shapes) | Normals | Areas |
   |---|---|---|---|
   | Cartesian | x `(nx+1,ny,nz)`, y `(nx,ny+1,nz)`, z `(nx,ny,nz+1)` | +x, +y, +z | `dy dz`, `dx dz`, `dx dy` |
   | r-z, frame (r, z) | x `(nx+1,1,nz)`, z `(nx,1,nz+1)` (no y) | +r, +z | `2 pi r dz`, `pi (r1^2 - r0^2)` |
   | triangular, frame of the raster | hyp `(nr,nc[,nz])`, v `(nr+1,nc[,nz])`, h `(nr,nc+1[,nz])` | `TRI_FACE_NORMALS` | `h dz` |
   | prisms | + z `(nr,nc,2,nz+1)` | +z | `sqrt(3)/4 h^2` |

   The low-side domain faces point into the domain, unlike a finite-volume
   code's outward boundary normals: the sign hand-shake below covers it.
2. **The hand-shake, once.** `garnet.coupling.match_faces(grid, host_centres,
   host_normals, raster=..., length_scale=0.01, shift=..., host_areas=...)`
   matches the host's face centres (its order, its units: cm =
   `length_scale * x + shift`) to GARNET's within `tol` (default 1e-6 of the
   smallest spacing) and returns a `FaceFieldMap`: GARNET's index and the
   sign of the host's orientation per host face. It refuses a host face off
   every GARNET face, two host faces on one GARNET face (a face written by
   two ranks), a count mismatch unless `partial=True` (a host mesh covering
   part of GARNET's, e.g. the fuel; uncovered faces carry no flow), normals
   not parallel to GARNET's, and areas off by more than 1e-6. Without host
   normals, `orientation="garnet"` declares GARNET's orientation, or the map
   takes vectors only. `match_cells` does the same for cells (a
   `CellFieldMap` in the host's order, `fill` off the host's cells).
3. **Every transfer.** `fmap.scatter(values)` gives GARNET's flat face
   vector: scalars times the sign, or `(n, dim)` vectors (a face velocity,
   or a flux times the host's unit normal) projected on GARNET's normals
   (exact on Cartesian and r-z faces). `scatter(..., signed=False)` copies a
   property without direction (a face density). The stepper input is that
   vector, always in GARNET's order.
4. **The flow.** `coupled_flow(grid, "face_flow", location="face",
   quantity=...)` builds the field from that one input:

   ```python
   from garnet.coupling import match_faces
   from garnet.precursor_drift import coupled_flow

   fmap = match_faces(model.grid, host_centres, host_normals, length_scale=0.01)
   flow_at = coupled_flow(model.grid, "phi", location="face", quantity="flux",
                          scale=1e6, fluid=fuel, loop=ExternalLoop(volume=v),
                          initial=fmap.scatter(phi_steady) * 1e6)
   stepper = model.stepper(t_end, dt, with_inputs=True, precursor_flow=flow_at)
   stepper.set_input("phi", fmap.scatter(phi_now))          # each transfer
   ```

   - `quantity="velocity"`: normal velocities (cm/s after `scale`).
   - `quantity="flux"`: volumetric face fluxes (cm^3/s after `scale`, e.g.
     OpenFOAM's `phi` in m^3/s with `scale=1e6`), taken as the face flows.
   - `quantity="mass_flux"`: mass fluxes over `density` (a positive float, a
     flat face array, or the name of a face input), then `scale` (kg/s over
     kg/m^3: `1e6`). Faces without flow need no density.
   - `initial`: the face vector of the t = 0 state (cm/s or cm^3/s, not
     scaled), or None for fuel at rest.
   - **Fluxes are GARNET's faces' flows:** full annuli on r-z (a wedge of
     angle theta carries theta / 2 pi: `scale = 2 pi / theta`), and per
     GARNET's slab thickness on a 2-D grid. `host_areas` catches both.
   - **Walls:** a nonzero host flow on a face the `fluid` mask makes a wall
     is refused. The inlet and outlet of a `PrecursorFlow` are
     domain-boundary faces; an inlet inside GARNET's domain is not
     supported.
   - The input must be the flat face vector exactly (size, one dimension,
     finite). The flow is cached while it is unchanged; checkpoints hold
     the inputs, so a restore rebuilds the same flow.
5. **Backends.** preCICE: `model.precice_participant(..., face_reads={"Phi":
   "phi"}, face_mesh="GARNET-Faces", host_face_mesh="Fluid-Faces")`. GARNET
   provides its face centres as a mesh and the configuration maps the flow
   code's face mesh onto it nearest-neighbour, a copy at coincident points.
   The flow code's mesh, also received with `api-access="true"`, is checked
   to coincide with GARNET's after `initialize` (refused otherwise). Send
   vector data: face normals do not cross preCICE. preCICE 3.5's
   just-in-time mapping (`map_and_read_data`) is experimental API, so GARNET
   does not use it. MOOSE: `model.moose_app(..., maps={"mdot": fmap, "T":
   cmap}, unsigned=("rho",))` takes host-ordered face and cell variables.
   MOOSE transfers carry no face data, so face fields need the C++ wrapper to
   pass the face geometry once and a flat face vector per step.

The cell path (`location="cell"`, the default) takes cell fields: see
"Input layout" above.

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
- **The S_N and 2D/1D step CMFD:** with `step_acceleration="auto"` it is used only on
  steps whose field is at rest; an explicit `"cmfd"` is refused.
- **Triangular S_N:** the same as the Cartesian engine: the t = 0
  eigenproblem by power iteration (Anderson-accelerated) with the drift's
  emission in each group source.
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
- **Rebalancing:** the transport steppers rebalance the steps that move:
  S_N and 2D/1D always (even with `rebalance=False`), SP_N/SDP_N unless
  `rebalance=False` is passed (each method keeps its default; SP_N/SDP_N
  rebalance the steps at rest too by default since 2026-12-26; with
  `anderson_depth > 1` they give the rebalance up on a step where it does
  not apply, and with `anderson_depth=1` they warn instead, see
  [time integration](time_integration.md)).
- **One step kernel:** since 2026-12-16 the SP_N/SDP_N, S_N and 2D/1D
  steppers take the drift's step set-up, its per-sweep refresh of `D(S)`
  and its end-of-step update from one shared step source, and run the same
  within-step fixed point (`garnet._step_kernel`); the drift's arithmetic is
  unchanged (the per-method source weight, SP_N's r-z metric, stays).

**Rebalance.** The part of D linear in S is added to the rebalance's emission
weight through one adjoint precursor solve per family, so the whole-core
rebalance stays consistent. With `rebalance=None` (the default), rebalancing
is on for the steps whose field moves (SP_N/SDP_N: on every step, moving or
not, since 2026-12-26): the drift's lagged transport slows the
amplitude mode, and rebalancing halved the sweeps (372 against 784 on the
slab of the tests). Without it, one step at `tol_step=1e-10` stalled at the
inner-solve noise floor. Pass `rebalance=False` to turn it off.

**Zero velocity.** A field that moves nothing takes the solver's own path, so
`u = 0` gives today's results bit for bit, steady state included. A pump
start from rest matches the solver without flow until the pump starts.

## Supported and not yet

| | |
|---|---|
| Methods | diffusion (`TransientSolver`), SP_N/SDP_N (`TransientSPNSolver`, `TransientSDPNSolver`; SP3 and SDP1 are their `order=1`), S_N (`TransientSNSolver`: the 2-D Cartesian engine, the triangular engine in 2-D and on prisms), 2D/1D (`TransientSN2D1DSolver`, FD, SP3 and nodal axial closures); their steppers; `Model.stepper(precursor_flow=)` (`TriReactor` included) and `Model.transient(solver_kwargs=dict(precursor_flow=...))` |
| Grids | structured `Grid`: Cartesian and r-z (S_N: nz = 1; 3-D through 2D/1D); `TriGrid` (diffusion, SP_N/SDP_N, S_N, 2D/1D) |
| Time schemes | backward Euler, BDF2-BDF6, the theta-method / Crank-Nicolson; fixed or variable steps, graded BDF3/BDF4 start, restarts, alignment times, adaptive BDF (diffusion: monolithic steps) |
| Step solvers | diffusion: fixed point and monolithic, implicit feedback included |
| Devices | CPU and GPU (the precursor solve runs on the host; fields move each sweep or product) |
| Refused (`garnet.Unsupported`, with the reason) | the FTM family; the adjoint, Wielandt shift and CMFD in the eigenproblem with drift (the S_N transients switch their t = 0 solve to power iteration; 2D/1D keeps its CMFD through chi_eff); the S_N step CMFD on moving steps (explicit `"cmfd"`); `initial_steady` with a moving field (S_N, 2D/1D); a `PrecursorFlow` on an unstructured mesh |
| Input errors (`ValueError`) | flow into inactive cells; 2D/1D: precursors reaching non-fissile cells; flow through a reflective x/y face of a Cartesian `Model` or a reflective radial side of the 2D/1D solver (symmetry planes); a face input through a declared `symmetry` face; missing `chi_delayed`; coupled cell input not of the grid's shape or its flat C-ordered vector; coupled face input: a face vector of the wrong shape, host flow on fluid-mask walls, a host mesh that does not match (off by more than `tol`, duplicates, counts, skewed normals, areas) |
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

Input checks (`tests/verification/test_precursor_flow_input_checks.py`):

- **Coupled cell inputs:** inputs of the grid's shape and flat C-ordered
  inputs give the same flow. A transposed field, a split one and a short one
  are refused.
- **Symmetry planes:** a mirrored cell field on a half grid is the full
  field's faces bit for bit.
- **Symmetry parts:**
  - A 2D/1D quarter with axial flow and a loop marches the full model's
    transient: k0 to 7e-12 and power to 1.2e-9 (drift 348 pcm).
  - A half with fuel entering through both x faces and leaving at the top,
    with `symmetry="x_lo"`, matches the full model: 2D/1D to 1e-12 (k0) and
    1.2e-10 (power), diffusion to 1.8e-11 and 2.7e-9. Without `symmetry`
    that half was 152 pcm off, and it is now refused.
- **Refusals:** flow through a reflective x_lo or y_lo face, by the model
  (diffusion, SP3, 2D/1D; a fixed flow and a callable), by the 2D/1D solver
  directly, and as a coupled host field arriving through `set_input`. A
  reflective z end still takes axial flow.
- **Broken on purpose:** each of these fails tests:
  - the old reshape restored in the cell path;
  - the model's symmetry faces dropped;
  - the 2D/1D solver's symmetry faces dropped, or ignored by the drift
    coupling;
  - the mirror or the face-input check of `symmetry` removed.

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
  of prisms with axial flow is the Cartesian column for SP3, SDP1, SDP3 and
  SP5 (k to 4e-12, 74.22 pcm), null transients flat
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
  source or sink of concentration. Pass `face_velocity` or `face_flow` (or
  `coupled_flow(location="face", quantity="flux")` from a flow code on the
  same mesh) when the host code has conservative face fluxes.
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
