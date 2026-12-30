# Coupled neutronics / thermal calculations

`garnet` solves the neutronics of a reactor core. This document covers the
thermal side added alongside it — a conduction solver with a volumetric
heat-pipe sink — and the two ways the two physics are coupled: **internally**,
by a fixed-point driver inside the package, and **externally**, as two separate
processes exchanging fields through [preCICE](https://precice.org).

The external coupling exists to be checked against the internal one. They run
the *same* two half-steps, so anything they disagree about is coupling
machinery rather than physics.

---

## Model-level entry points

There are two routes to a neutronics/thermal calculation, and which one
applies depends on the neutron method:

| Route | Neutron methods | Entry points | Sections |
|---|---|---|---|
| One-call internal coupling | diffusion only | `configure_thermal` + `coupled_steady` / `coupled_transient` (full or quasi-static) | 1-4 and 7; 5-6 check it against the same iteration through preCICE |
| Steppers under a coupling host | every transient method: diffusion, SP_N/SDP_N, S_N, 2D/1D | `stepper(method=..., with_inputs=True)` with a conduction stepper, driven by preCICE, MOOSE or a rollback loop | 8 |

The one-call route runs the diffusion eigen and transient solvers only:
`coupled_steady` and `coupled_transient` take `method=` (default
`"diffusion"`), and any other method raises `garnet.Unsupported` with the
capability registry's reason ([capability
tables](_generated/capabilities.md), features `coupled_steady`,
`coupled_transient`, `coupled_quasistatic`;
[refusals](model_api.md#refusals-garnetunsupported)). An SP_N/SDP_N, S_N or 2D/1D
transient gets thermal feedback through the second route: its stepper reads
a temperature input through `materials_at(t, inputs)`, and
`ConductionTransientStepper` (transient) or `ConductionStepper` (steady,
with `EigenStepper` on the neutron side) solves the conduction, both under
the same `PreciceAdapter`, `MooseExternalApp` or `RollbackController`
(section 8). `MeshModel` has neither route: its `stepper`,
`configure_thermal` and `coupled_*` methods raise `garnet.Unsupported`.

`Model`, `CylindricalModel` and `TriReactor` (and so a built `HexLattice`)
expose the internal coupling directly:

- `configure_thermal(thermal_materials, *, total_power, feedback=None, ...)`
  attaches the conduction and feedback data. It takes named
  `{material_name: ThermalMaterial}` and `{material_name: FeedbackSpec}`
  mappings (or an existing feedback object such as a `TabulatedFeedback`)
  and returns the model.
- `coupled_steady(device="auto", context_kwargs=None, method="diffusion",
  **solve_kwargs)` solves the self-consistent steady state (section 4).
- `coupled_transient(t_end, dt, ..., method="diffusion")` runs the coupled
  transient, and
  `coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(shape_dt=...)))`
  its quasi-static form (section 7); the former `quasistatic_transient()` was
  removed.
- `coupling_context(**overrides)` returns the low-level `CouplingContext`
  that these methods build.

A model corrected by SPH-DF (`out.model` of `sph()`) carries its boundary
factors into every coupled solve: the context's eigen solver and the
transient steps apply them.

The [model API](model_api.md#thermal-coupling) shows the full calls, and
`examples/diffusion_workflow.py` and `examples/custom_tri_reactor.py` run them.
The rest of this document uses `CouplingContext` directly.

For external coupling (section 8) the same models give the time-rollback
pieces without hand-built solvers:

- `stepper(t_end, dt, materials_at=..., method="diffusion" | "sp3" | ... |
  "sn" | "sn-2d1d", time=TimeControl(...), with_inputs=False,
  **solve_options)` returns the checkpointable stepper of `transient()`
  (`DiffusionTransientStepper`, `SDPNTransientStepper`, `SNTransientStepper`
  or `SN2D1DTransientStepper`; a transport stepper under adaptive BDF comes
  wrapped in `AdaptiveWindowStepper`), initialized at t = 0:
  `advance(width)`, `save_state()` / `restore_state()`, `state_to_bytes()` /
  `state_from_bytes()`, `result()`. Stepping it with fixed widths gives
  `transient()`'s result bit for bit. With `with_inputs=True` the callback is
  `materials_at(t, inputs)`, `inputs` being the fields the adapters set
  (`set_input`). A graded start is refused: the host chooses the widths.
- `transient(on_step=...)`: `on_step(t, flux, power)` runs after each
  accepted step, never at t = 0, with private copies of the flux in the
  grid layout (a callback may keep or modify them without touching the
  march; Cartesian S_N passes `(nx, ny, 1)` per group). The steppers call
  the observer their solver carries under the same contract.
  `coupled_transient`'s `on_step(t, flux, power, temperature)` differs: it
  passes the device arrays without copying, read-only.
- `precice_participant(participant, stepper, mesh=..., reads=..., writes=...)`
  and `moose_app(stepper, fields_in=..., fields_out=...)` wrap the stepper in
  `PreciceAdapter` / `MooseExternalApp` on the model's active cells
  (`field_map()`, the vertex set of `coupling_vertices`).
- `CouplingContext.warm_state()` / `restore_warm_state(snapshot)` keep or
  reset the warm-start guess of a participant's steady solves
  (`examples/precice/neutronics.py`).
- `HexLattice.configure_thermal(...)` holds a thermal set-up that every
  `build()` applies, so `HexLattice.critical_angle(coupled=True)` finds the
  drum angle of the self-consistent critical state (the question
  `criticality_search` answers with a hand-written `rebuild`).

The two entry points do not share all their defaults:

| Setting | `CouplingContext` | `configure_thermal` |
|---|---|---|
| `thermal_bc` | `"adiabatic"` | `"adiabatic"` |
| `thermal_mask_bc` (core edge) | `1e-3` W/(cm² K) | `"adiabatic"` |
| `ambient_temperature` | 400 K | 300 K |
| `eigen_kwargs` | `tol_k=1e-10`, `tol_source=1e-9` | `tol_k=1e-9`, `tol_source=1e-8` |
| `warm_start` | `True` | `True` |
| `device` | `"cpu"` | `"auto"` (in `coupled_steady`/`coupled_transient`) |

The same problem can therefore give different results through the two paths
unless these settings are passed explicitly. Unifying them to one
default set is planned.

---

## 1. The thermal model

```
-div(k(r) grad T)  +  h(r) (T - T_sink(r))  =  q'''(r)
```

with a Robin surface law `-k dT/dn = alpha (T_s - T_inf)`.

A heat-pipe microreactor has no coolant. Each fuel assembly is pierced by
alkali-metal heat pipes whose evaporator sits at a nearly uniform temperature
and which draw power in proportion to the local solid-to-pipe temperature
difference. Homogenized over the assembly, that is the volumetric conductance
`h` to a fixed `T_sink`, nonzero only in the fuel. Everything else — reflector,
drum bodies, absorber — merely conducts, losing a little heat to the vessel
through a weak surface coefficient.

The sink is also what makes the problem well posed. With an adiabatic outer
boundary and no sink, a steady state with an internal source does not exist;
`ConductionSolver` detects that case and says so rather than handing a singular
system to CG.

### Input rules

`ThermalMaterial(conductivity, sink_coeff=0.0, sink_temperature=0.0,
heat_capacity=0.0)` keeps defaults that are wrong for some uses, so the
coupling refuses them where they matter:

- `sink_temperature` must be given wherever `sink_coeff > 0`: a
  `CouplingContext` (and so `configure_thermal` followed by any coupled
  call) refuses `sink_coeff > 0` with `sink_temperature <= 0`, which would pull
  those cells toward 0 K.
- `heat_capacity` must be positive in every power-producing cell of a coupled
  transient, full or quasi-static: left at 0 the cell would follow the steady
  conduction balance at every exchange, with no thermal inertia. Cells that
  make no power may keep 0, and steady coupling never reads it.
- `ConductionSolver` takes a Cartesian/r-z `Grid` or a `TriGrid`, and an
  `op_cls` only if it is that grid's operator or a subclass of it. A
  `MeshGrid` is refused with a `TypeError` (its operator already carries the
  cell volumes, so the conduction would count them twice): conduction on
  unstructured meshes is not implemented.

### No new discretization

This is the operator the diffusion solver already builds,
`-div(D grad .) + Sigma_r`, read with `D -> k` and `Sigma_r -> h`. So the
conduction solve inherits, unchanged and bit-for-bit:

- harmonic-mean face coefficients (exact for piecewise-constant `k`),
- the `active` mask for non-rectangular cores,
- the Robin boundary machinery,
- Cartesian, cylindrical r-z, triangular and extruded-prism meshes,
- the matrix-free CPU/GPU stencil and the Jacobi-CG solve.

`ConductionSolver` picks `GroupOperator` or `TriGroupOperator` from the grid
type; both take arbitrary per-cell `D` and `removal` arrays and carry no
neutronics semantics.

### The ambient boundary term

A Robin surface at temperature `T_inf` contributes a source that has to match
the operator's own boundary coefficients exactly — including the cylindrical
metric weights and the core-surface faces of a masked mesh. Rather than
re-deriving `robin_face_term` (and getting a weight subtly wrong), the solver
reads the term back out of the operator:

```python
w   = op.rhs_weight if op.rhs_weight is not None else 1.0
bnd = op.apply(ones) - h * w                 # the Robin surface terms, alone
rhs = w * (q + h * T_sink) + T_inf * bnd
```

On a **constant** field the interior face couplings telescope to zero, so
`A.1 = h*w + (surface terms)` exactly. Subtracting the sink leaves the surface
terms whatever the geometry.

Two consequences worth knowing:

- Excised cells fall out for free. The operators give them a unit diagonal and
  no couplings, so `A.1 = 1` there and they solve to exactly `T_inf` — inert,
  and they drop out of the energy balance identically. No masking needed.
- **Discontinuity factors break it.** With `df` set the two sides of a face
  carry different weights, a constant is no longer in the leakage null space,
  and the identity picks up a spurious interior source. `ConductionSolver`
  raises rather than mis-solving.

### The energy balance is exact

Summing the discrete equations over all cells makes interior face couplings
cancel in pairs (the operator is symmetric), leaving

```
Sum_c V_c q_c  ==  Sum_c V_c h_c (T_c - T_sink)  +  Sum_c V_c bnd_c (T_c - T_inf)
   fission heat            heat-pipe removal              vessel loss
```

as an **identity of the discretization**, not an approximation that improves
with mesh. That makes `ThermalResult.balance_residual` a real check: a sign
error, a dropped metric weight or a mis-scaled boundary term all break it while
CG converges perfectly happily. It runs at ~1e-13 on the HP-MR core.

---

## 2. Power density

A k-eigenvalue flux carries an arbitrary normalization, so criticality gives a
power *shape* and nothing else. The absolute source comes from the shape plus
one imposed number, the rated thermal power:

```
q'''(r) = P_rated * kappa_Sigma_f . phi(r) / sum_cells kappa_Sigma_f . phi V
```

Normalizing this way means the absolute units of the library's `kappaFission`
never enter — whatever they are, they cancel — and only its *shape* is used.
That is the honest reading, because multigroup libraries disagree on those
units while the reactor's power is a design specification.

Power is proportional to `kappa*Sigma_f`, **not** `nu*Sigma_f`. Both vanish
outside the fuel, so either puts heat in the right place, but `nu` varies by
group (on the HP-MR's 11-group set `kappaSigma_f/nuSigma_f` spans 1.12x), so
nu-weighting tilts the distribution by the local spectrum. `power_density`
falls back to `nu_sigma_f` only when no material carries `kappaFission`, and
`fission_energy_xs` reports which was used.

> Two bugs fixed while wiring this up: `griffin_xs.volume_homogenize` dropped
> `kappa_fission`, so every homogenized HP-MR core silently fell back to
> nu-weighting; and `Material.kappa_fission` was never converted to an array in
> `__post_init__`, unlike every other cross section.
>
> Since 2026-12-16 `volume_homogenize` also prepares each library
> constituent for diffusion before blending (`griffin_xs.prepare_material`:
> net absorption, then the out-scatter transport correction) and blends chi
> by fission production, so the HP-MR builders hand the conduction and the
> power edit prepared data by default. The raw library data stay available
> with `transport_correction=None, absorption="library"`.

---

## 3. Temperature feedback

Two linearized effects about the temperature at which the cross sections were
tabulated:

**Doppler** — resonance broadening exposes more of each self-shielded resonance
to the flux:

```
dSigma_a,g(T) = c_D * Sigma_a,g(T_ref) * (sqrt(T) - sqrt(T_ref))
```

applied **additively to absorption**. Never as a scale on `removal`: removal is
`sigma_a + out-scatter`, so scaling it would drag the scattering along and
change the spectrum as well as the absorption. This is why `Fields` now keeps
`sigma_a` separately.

**Density / expansion** — `f(T) = 1 - beta_exp (T - T_ref)`, with every
macroscopic cross section scaled by `f` and `D` by `1/f`. Unlike Doppler this
one *is* legitimately multiplicative on removal, since it scales absorption and
the whole scattering matrix equally. `chi` is untouched: it is a normalized
emission spectrum, not a cross section.

*Honest limitation:* the mesh does not move, so `beta_exp` is a density effect
on frozen geometry — a standard reduction of a fuel-density coefficient, but
not core expansion, and it should not be reported as one.
`hpmr_feedback(expansion_pcm_per_K=..., fuel_density_worth_pcm=W)` converts a
reactivity coefficient to `beta_exp = -alpha / W` through the core's measured
fuel-density worth `W = d rho / d ln N`
(`garnet.benchmarks.hpmr_thermal.FUEL_DENSITY_WORTH_PCM`: 2153 pcm on the
2-group set and 8805 pcm on the 11-group set, refine 3, drums out). The
values are for the published geometry, the default since 2026-12-30; with
`geometry="former"` they are 1952 and 7596 pcm. `W` is required whenever `expansion_pcm_per_K`
is given; the old call without it raises.

**Tabulated branches.** `garnet.feedback.TabulatedFeedback` replaces the
analytic laws by the library's own temperature branches: absorption,
production, total, group transfer and diffusion coefficient are read at
each tabulation node and interpolated linearly in T, as ratios to the node
the solver's own data were tabulated at (`reference`, checked against the
node count at construction). `chi` does not move; a `chi` table is accepted
and never read. Outside the nodes each table is extrapolated from its end
interval with the law of the field (`garnet.feedback.EXTRAPOLATION`):
absorption, production, total and 1/D linear in sqrt(T), the Doppler law;
the group transfer linear in T and floored at zero. An extrapolated
absorption, total or diffusion coefficient that would change sign raises.
The first time a cell of the tabulated material leaves the nodes, one
`RuntimeWarning` per feedback object gives the range and the extreme
temperature. Until 2026-12-16 the tables were clamped to the end nodes
instead, so the HP-MR Doppler feedback stopped growing above 1200 K, which is
non-conservative for a hot excursion.
`hpmr_tabulated_feedback()` builds it for the HP-MR fuel from the vendored
600-1200 K branches. On the refine-3 core with the prepared data the Doppler
coefficient is -3.6 pcm/K averaged over 600-1200 K, -4.03 pcm/K across
600-700 K easing to -3.37 across 1000-1200 K (-3.5, -3.98 and -3.30 on the
raw library data). Past the table, on the refine-2 core, the extrapolated
branches give k 315 pcm below the former clamp at 1300 K and 922 pcm below
at 1500 K (about -3.1 pcm/K).

**Mixed cells.** Each material's change is evaluated under its *own* law —
its own `c_D`, `T_ref`, `beta_exp` and cross sections — and the changes are
blended, `dSigma_cell = sum_i w_i dSigma_i(T)` (and `1/D` likewise, the
harmonic blend being linear in `1/D`). Blending the coefficients first and
multiplying by the cell's blended `Sigma_a` put the fuel's Doppler on its
partner's absorption (50.5x too much in a 50/50 fuel/absorber cell) and
averaged reference temperatures (a cell whose fuel sat at its own `T_ref`
still moved). Where both components respond differently the per-material
change needs each one's cross sections, so `ThermalFeedback.hook(T,
materials=...)` takes the material list; the coupling drivers pass it, and a
mixed cell with differing laws and no material list is refused.

**Power follows the feedback.** The power edit weights by `kappa*Sigma_f` from
the static tables, which no feedback law touches; but expansion and tabulated
branches move `Sigma_f` (the HP-MR fuel's `nu*Sigma_f` changes 1.7–2.5%
between 600 and 1200 K). Every coupled power edit scales `kappa*Sigma_f` by
the same per-cell, per-group ratio the feedback applied to `nu*Sigma_f`
(`kappa/nu` is a nuclide property, ~constant in temperature):

- the steady state, on the evaluated temperature;
- the full coupled transient, refreshed whenever the temperature moves and
  built from the state the neutronics solves: when `problem_at(t)` returns
  other materials, map or volume mix (object identity, the transient's own
  rebuild test), `kappa*Sigma_f` is rebuilt from that state, so a
  perturbation of the fissile data moves the heat deposition;
- the quasi-static coupled transient (since 2026-12-15), whose unit power
  shape applies the feedback's ratio taken from the shape operator's own
  fields, so a null quasi-static transient under density feedback holds the
  coupled steady state. Before, the quasi-static edit used the unscaled
  `kappa*Sigma_f` (the 2026-12-15 code review measured a null transient
  drifting by 0.63 % in power and 3.6 K).

### Where it plugs in

`Fields.__init__` takes an optional `xs_update(fields)` callable, run as the
last step of construction and free to modify the assembled per-cell arrays.
`ThermalFeedback.hook(T)` builds one. Every eigen solver accepts `xs_update=`
and forwards it.

`Fields` is the right seam because `TriDiffusionEigenSolver`, the SP3/SPN/SDPN
families and all their `Tri*` variants override only `_build_operators` — so
they inherit the hook for free — and because the transient and noise solvers
build `Fields` too, should they ever want it.

Two things to know:

- Operators **copy** their coefficients at construction, so mutating a `Fields`
  after its solver exists changes nothing. A driver that varies the state must
  rebuild the solver — measured at 12 ms against a 530 ms solve on the 2-group
  HP-MR at refine 6, and a smaller share again on the 11-group core. Not worth
  a second, incremental code path to keep bit-consistent with the first.
- `TransientSolver` rebuilds its fields only when `problem_at(t)` or
  `xs_update_at(t)` returns different *objects*. The coupled transient hands
  it the same hook object until the temperature actually moves, so the
  operators are rebuilt once per thermal exchange, not once per neutron
  step; a hook that changed its result without a new object would freeze at
  `t = 0`.

---

## 4. The coupled steady state

```
T -> cross sections -> k-eigenvalue solve -> phi -> q''' -> conduction -> T'
```

**What is computed, and what is not.** The eigenvalue solve renormalizes its
flux, so the power *level* is imposed and not computed. Feedback cannot change
how much heat the core makes; it changes where the heat is made, and it changes
`k`. That is the standard steady-state coupled formulation, and it is why the
iteration is strongly contractive — measured contraction factor ~8e-3 per
iteration on the HP-MR, converging in 4–6 Picard steps with no acceleration
needed. `test_coupling.py` asserts that ratio stays below 0.5; if it ever fails
the physics is wrong, not the accelerator.

The reportable result is `k` at hot full power against the cold unfed core —
the **temperature defect** — and, through `criticality_search`, the drum angle
that holds the core critical once that defect is paid for.

### What converges, and what is returned

`tol` bounds the **fixed-point residual** `max|G(T) - T| / span`, not the size
of the last step. Under Picard relaxation the step is `omega` times the
residual, so testing the step loosened the tolerance by `1/omega`; an Anderson
step can likewise be small while the residual is not. The result is one
evaluated state: `temperature` is the field the cross sections were evaluated
at, and `k_eff`, `flux` and `power_density` belong to exactly that field.
`thermal.temperature` is its conduction response `G(T)`, within `tol * span`.

`criticality_search(rebuild, ctx_kwargs, bracket=(0.0, 180.0))` needs
`k - target` to change sign across the bracket (a `ValueError` otherwise)
and keeps a sign-changing
bracket that every evaluation shrinks: a secant step inside it, and a
bisection where the secant would leave it or is undefined (a flat
stretch), so a kinked or non-monotone worth curve still converges to the
bracketed root. It raises unless `|k - target| < tol` at the angle it
returns, with the best `k` and the final bracket in the message — including
on a coarse-mesh staircase, where the bracket closes on a jump that never
meets `tol`. `HexLattice.critical_angle(coupled=True)` answers the same
question without a hand-written `rebuild`.

### Convergence tolerance has a floor

The inner eigen solve converges only to `tol_source`, and that noise reappears
as jitter in the temperature. On the 11-group HP-MR at `tol_source = 1e-9` the
coupled residual settles around 1e-6 K on a ~430 K span. Measured:

| coupled `tol` | iterations | wall | k_eff | peak T |
|---|---|---|---|---|
| 1e-8 | 4 | 23 s | 1.1541105 | 829.2817 K |
| 1e-10 | 31 | 164 s | 1.1541105 | 829.2817 K |

Same answer to 7 digits; the tighter tolerance just chases noise. Keep `tol` at
least ~50x above `tol_source / span`.

### Warm starting: the flux, not `k`

Reusing the previous flux is safe and saves time. Reusing the previous `k` as
well is **not**: the power iteration stops on the change between successive
outers, so seeding `k_guess` makes the first `|dk|` vanish and the solve exits
before the flux has responded to the new cross sections. Measured, that froze
the coupling after one iteration and reported a `k` 0.9 pcm off, with a
residual of exactly zero that looked exactly like convergence.

---

## 5. The preCICE coupling

Two processes — `examples/precice/neutronics.py` and `thermal.py` — exchanging
`Power` (W/cm³) and `Temperature` (K).

**Volume coupling.** The meshes are point clouds of cell centroids over the
whole core, not surfaces. preCICE needs connectivity only for projection-based
mappings; `nearest-neighbor` wants coordinates alone.

**The mapping is exact.** Both participants build their vertex list from the
single function `garnet.coupling.coupling_vertices`, on identically-constructed
problems, so every vertex's nearest neighbour is itself at distance zero: the
mapping is the identity permutation and data crosses preCICE bit-exact. That is
what makes the comparison against the internal driver a test of coupling
machinery alone. If the two sides ever drift, preCICE will *not* complain — it
will map each vertex to a nearby wrong cell and the coupling quietly becomes a
smoother, which is why there is an explicit exactness test.

**Neither participant contains physics.** Both call `neutronics_step` and
`thermal_step` from `garnet.coupling`, the same functions `CoupledSolver` calls.
If each script re-implemented its half, the two couplings agreeing would only
show that the same assumptions were made twice.

**Steady state as pseudo-time.** One time window, `serial-implicit`, with the
iterations inside it as the Picard steps.

Config points that bite:

- `waveform-degree="0"` requires `substeps="false"` on the exchanges — with
  constant interpolation there is nothing to sample.
- `initialize="true"` goes on the **Temperature** exchange, not Power.
  `Neutronics` is `first`, so it reads before `Thermal` has run in the window;
  `Thermal` is therefore the participant whose `requires_initial_data()`
  returns true. Power needs none — it is written before it is read, inside the
  iteration.
- In `serial-implicit`, acceleration acts on the **second** participant's data,
  i.e. `Temperature`. This is why the internal driver relaxes `T` and not `q` —
  otherwise the two loops are different iterations and lockstep is meaningless.
- XML comments cannot contain `--`.

### Running it

The system `libprecice` on this machine is an Ubuntu 24.04 build on a 22.04
box; it needs GLIBC_2.38 and cannot load, so `pip install pyprecice` (source-only
on PyPI) would link against it and fail at import. Use conda-forge:

```bash
conda create -n garnet-precice --override-channels -c conda-forge \
    python=3.13 pyprecice numpy scipy pytest
conda run -n garnet-precice python -m pip install -e . --no-deps
conda run -n garnet-precice bash examples/precice/run.sh --refine 4 --groups 11
```

`examples/precice/precice-config.xml` uses constant relaxation (for the
lockstep verification), `precice-config-iqnils.xml` uses IQN-ILS (for real
runs), and `precice-config-3d.xml` is the `dimensions="3"` variant for the
extruded core (`--nz > 0`). The participants assert that the config's
dimensionality matches the centroids they built.

---

## 6. Verification

Run:

```bash
pytest tests/verification/test_conduction.py tests/verification/test_feedback.py \
       tests/verification/test_power_density.py tests/verification/test_coupling.py \
       tests/verification/test_coupling_convergence.py \
       tests/verification/test_review_coupling_quick.py
conda run -n garnet-precice python -m pytest tests/benchmarks/test_coupled_precice.py
```

`test_review_coupling_quick.py` holds the 2026-12-15 review's coupling
fixes: the quasi-static and full-transient power edits following the
feedback and `problem_at`, the heat-capacity and sink-temperature refusals,
the bracketing `criticality_search` and the `ConductionSolver` grid check.
`test_feedback.py` also checks the tabulated feedback's extrapolation laws
against the raw tables.

**Conduction against closed form.** The sinked equation has an exact hyperbolic
solution on a slab, `T(x) = T_sink + q/h + A cosh(x/L_d)` with
`L_d = sqrt(k/h)` — genuinely curved, not a polynomial the scheme reproduces by
accident. Both the Dirichlet and the Robin branch converge at **second order**
(measured 1.96 → 2.00 over four mesh doublings), and the triangular-prism path
reproduces the Cartesian errors digit-for-digit, confirming the tri-z closure.

**Exact invariants.** `T = T_sink + q/h` with no conduction; `T ≡ T_inf` for a
sourceless problem with a Robin surface (this is what pins the ambient boundary
term); energy balance closure < 1e-10 on the real masked HP-MR core.

**Feedback.** Sign is negative; reactivity is linear in the coefficient
amplitude (which is what justifies single-probe calibration); Doppler and
expansion are separable and additive to within the genuine second-order cross
term; a zeroed feedback is **bit-identical** to no hook at all.

**preCICE vs internal**, three tiers:

| tier | what it tests | measured |
|---|---|---|
| mapping is the identity | data crossing preCICE is bit-exact | equal as strings, every iteration |
| same fixed-point iteration | constant relaxation 0.5 both sides, lockstep | `max\|Δk\| < 1e-10` and peak-temperature agreement < 1e-6 K (asserted) at every one of 33 iterations, 2-D and 3-D; measured 4.9e-13 and 4.9e-10 K (the traces' print precision), recorded in `lockstep.csv` |
| same fixed point, different accelerator | IQN-ILS vs Anderson | same `k` to < 2e-8; **6 iterations vs 33** for constant relaxation |

Record: 6/6 passed on merlin7 CPU node cn014, 2026-12-04 (job 11858160,
preCICE 3.5.0). The JUnit file and the participant traces are in
`vv/verification/coupling/precice-coupling/data/hpmr-20261204/`. Both
constant-relaxation runs (2-D and 3-D) take 33 coupling iterations and IQN-ILS
takes 6, all converged to a relative residual of 1e-10 (since 2026-12-30 the power
to 1e-8: the eigenvalue solve does not repeat it to 1e-10). The internal driver is
run with `max_iter` equal to the preCICE count, so the equal iteration count in
the lockstep is a condition of the test, not a result. That record predates
the stored internal history: since 2026-12-04 the lockstep tests write
`lockstep.csv` next to the participants' traces (per iteration: `k` of both
couplings, and the peak of the evaluated temperature and of its conduction
response on both sides) and the worst differences as JUnit testsuite
properties. A local run (WSL CPU, the same `envs/precice`, 6/6 in 377 s)
measured `max|Δk|` 4.9e-13 (2-D) and 4.7e-13 (3-D) and peak temperatures
within 4.9e-10 K. No GH200 run of this test exists yet.

The lockstep tier is the sharp one. Two different iterations can share a fixed
point, so agreeing only at convergence proves little; agreeing at *every* step
localizes any discrepancy to the step where it appears. It requires four things
the test enforces: warm start off (so `G(T)` is a pure function of `T`),
identical inner tolerances, the same initial field, and the literal expression
`omega*G(T) + (1-omega)*T` on the internal side — not the algebraically
identical `T + omega*(G(T) - T)`, whose last bits differ and propagate through
CG's stopping decision.

---

## 7. Coupled transients and GPU cost controls

`coupled_transient` marches the diffusion `TransientSolver` (the model
method refuses any other `method=`; section "Model-level entry points" gives
the transport route) and uses its `on_step` as the exchange seam. Flux,
precursors, cross sections, temperature and accumulated power remain on the
solve device; temperature advances every `dt_thermal`. For fixed scalar
neutron widths this must be an integer multiple of `dt`. Adaptive BDF lands
exactly on thermal exchanges. Explicit nonuniform neutron schedules are also
accepted when every exchange is already a schedule endpoint. A final partial
thermal window advances with its actual width. Every power-producing cell
needs a positive `heat_capacity` (section 1, input rules). Through the model,
`coupled_transient(..., time=TimeControl(...))` sets the neutron march as
`transient_kwargs` does below. It takes no `event_times`: abrupt control
frames are marked with `bdf_restart_times` in `transient_kwargs`, as in the
second example.

The production-oriented coupled defaults differ deliberately from the
verification defaults of the individual solvers:

```python
r = coupled_transient(
    ctx, t_end=60.0, dt=0.05, dt_thermal=0.5,
    precond_degree=1, check_every=4,
    thermal_rtol=1e-8, thermal_check_every=4,
    thermal_diagnostics_every=0,
)
```

The neutron integrator can use the same CPU-validated BDF path through
`transient_kwargs`, while the thermal window remains backward Euler:

```python
r = coupled_transient(
    ctx, t_end=60.0, dt=0.05, dt_thermal=0.5,
    transient_kwargs={
        "time_scheme": "bdf3",
        "bdf_restart_times": [10.0, 20.0],  # abrupt cached control frames
    },
)
```

The experimental diffusion FTM can be selected with
`transient_kwargs={"time_scheme": "ftm", "step_solver": "monolithic"}`.
By default `power_quadrature="scheme"` integrates its assumed exponential
endpoint heat source over each neutron step before averaging over the thermal
window. BE/BDF keep the existing endpoint-source rule. Select
`power_quadrature="endpoint"` to isolate the quadrature effect in an FTM study.
Results expose the actual `step_source_weights` and `step_frequencies`.

**The coupling is explicit, first-order Lie splitting.** Over each thermal
window the neutronics advances with cross sections frozen at the temperature
of the window START, and only then does conduction (backward Euler) advance
with the window-mean power; feedback is not iterated within a window. The
coupled scheme is therefore first order in `dt_thermal` *whatever* the
neutron integrator: selecting BDF2/BDF3 or FTM raises the order of the neutron
sub-problem, not of the coupled one, and the global error falls only linearly
as `dt_thermal` is halved. Better neutron or source integration cannot by
itself remove that splitting error; refine `dt_thermal` independently (and
check convergence in it) when the feedback acts on the time scale of interest. The
[prototype comparison](../vv/studies/exponential-prototype/README.md)
includes slow/fast feedback and two exchange cadences. The separate LRA driver
also supports FTM with fully implicit adiabatic heating, integrating heat
increments rather than applying an exponential transform to absolute temperature.

Degree-1 Neumann-PCG and spaced residual checks reduce global synchronization
in the repeated neutron solves. The thermal tolerance is set by the accuracy
needed by feedback rather than by the `1e-12` balance-verification default.
The exact thermal energy balance costs three steady or four transient global
reductions, so production runs disable it or request it every N thermal steps
with `thermal_diagnostics_every=N`.

`precond_dtype="float32"` is an opt-in GPU control. It retains the FP64
neutron state, physical operator, residual evaluation, and convergence test,
while evaluating the degree-N polynomial preconditioner through a shadow FP32
operator. Periodic true-residual replacement prevents an FP32 residual floor;
unsafe setup or non-finite behavior automatically returns to FP64 and increments
the `mixed_precision_fallbacks` profile/result counter.

The power normalization integral remains a zero-dimensional device value. Peak
and mean temperature are copied together only when temperature actually moves,
not twice per neutron step. That same three-scalar transfer checks that every
normalization in the thermal window had finite positive fission power.

Pass `profile=True` to collect `result.phase_seconds` and `result.counters`.
GPU timings use CUDA events resolved after one final synchronization and emit
NVTX ranges; phase measurement therefore does not itself serialize the device.
Reported phases distinguish the neutron solve, feedback/operator rebuild,
power edit, thermal solve, telemetry transfer and final result transfer.
`examples/hpmr_coupled_transient.py --profile` prints both dictionaries.

The first quasi-static acceleration stage is available as an explicit advanced
API:

```python
from garnet import (fixed_shape_coupled_transient,
                   quasistatic_coupled_transient)

qs = fixed_shape_coupled_transient(
    ctx, t_end=60.0, dt=0.2, dt_thermal=1.0,
    problem_at=drum_frames, profile=True,
)
print(qs.power, qs.rho, qs.counters)

iqs = quasistatic_coupled_transient(
    ctx, t_end=60.0, dt=0.2, dt_thermal=1.0,
    shape_dt=2.0, adjoint_every=5,
    residual_tol=2e-3, fallback_residual=1e-2,
    problem_at=drum_frames, profile=True,
)
```

It reuses the converged coupled forward flux, solves one adjoint, projects each
changed control/temperature operator, marches only the small effective
amplitude/precursor system at `dt`, and drives conduction with the
amplitude-scaled fixed power shape. This eliminates full-core fixed-source
solves from the time loop. `problem_at(0)` must be physically identical to the
base `ctx`, and callers should return cached objects between real state changes
to avoid redundant operator rebuilds.

The power edit applies the feedback's `nu*Sigma_f` ratio to
`kappa*Sigma_f` (section 3), and the heat-capacity rule of section 1 holds
here too. `problem_at(t)` may return `(materials, material_map)`, the four
arrays with the volume mix, or a fifth element `bcf`: per-group boundary
coefficients that reach the initial eigen solve, the shape solves and the
IQS corrector steps alike. This is how an SPH-DF model's boundary factors
travel; the coupled steady state then needs `ctx.solver_cls` carrying the
same factors (`functools.partial(TriDiffusionEigenSolver, bcf=...)`, which
the model API builds), and the transport shape families refuse a `bcf`.
Every quasi-static result records `time_scheme`, `time_orders`,
`step_iterations` and `step_widths` of its amplitude march.

`fixed_shape_coupled_transient` performs no shape correction and is not an
appropriate approximation for a large drum or rod movement.
`quasistatic_coupled_transient` defaults to a time-dependent IQS macro
corrector. It removes the corrector's independent global amplitude mode and
uses its time-dependent spatial flux shape, while retaining the spatial
precursor inventory advanced by the accepted fine-step amplitude history.
At each replacement, the old/new ``<phi*,V^-1 psi>`` ratio keeps the
adjoint-weighted population coordinate continuous and converts it to physical
fission power. Results expose that split as `.amplitude`, `.power`, and
`.power_shape_factor`. The precursor inventory is projected back into the same
adjoint coordinate after each correction. Set `QuasiStatic(method="adiabatic")` for
periodic eigen shapes instead.

Each IQS interval is a predictor–corrector iteration. The amplitude, power
edits and thermal windows are replayed from the interval start with the
end-shape kinetics correction until the end power settles to
`iqs_iteration_tol` (default `1e-4`, at most `iqs_max_iterations=4` replays).
`iqs_predictor_tol` adds an amplitude guard. If the corrector's own end power
and the accepted power differ by more than this relative tolerance, the
*current* interval is rejected and retried from its start with half the width.
An interval that does not converge is rejected in the same way. Widths double
back towards `shape_dt` after calm intervals, in which the disagreement is
below one quarter of the tolerance. Before 2026-10-29 the guard only halved
*subsequent* intervals and never replayed one. The HP-MR guard profile was
re-checked under the new behaviour and kept
([record](../vv/studies/hpmr-iqs-gh200/README.md)). See the
[quasi-static plan](quasistatic_acceleration_plan.md#predictor-corrector-iqs-2026-10-29-audit-fix).
`iqs_substeps>1` also makes a macro corrector traverse cached intermediate
`problem_at` states, but is primarily a convergence control: the HP-MR CPU
sweep found substantially more cost than accuracy benefit from 2–4 substeps.

`residual_tol` measures the current loss/fission shape defect after projecting
out the adjoint amplitude mode and forces an early correction.
`fallback_residual` is the hard guard: that fine interval is advanced with the
full spatial diffusion equations and its precursor history replaces the IQS
state. Results record residual/fallback times, reasons, predictor disagreement,
iterations, and phase timings. See
[the quasi-static acceleration plan](quasistatic_acceleration_plan.md).

Adjoint eigen solves can dominate guarded IQS even when shape correctors are
inexpensive. `adjoint_every` is a hard maximum number of shape corrections for
which an importance shape may be reused. Set `adjoint_residual_tol` to check the
amplitude-free residual of the transposed eigenproblem at every correction and
refresh sooner only when that residual is exceeded. Full-diffusion fallback
always refreshes the adjoint regardless of either setting. Results expose
`.adjoint_residual_times`, `.adjoint_residual`, and corresponding counters.

---

## 8. Time rollback for external coupling (preCICE, MOOSE)

Sections 5 and 7 couple GARNET's *diffusion* solvers. This section is the
route for every transient method, and the only thermal-coupling route for
SP_N/SDP_N, S_N and 2D/1D: a model's `stepper(method=..., with_inputs=True)`
reads the partner's temperature through `materials_at(t, inputs)`, and
`ConductionTransientStepper` (or, for a steady state, `EigenStepper` with
`ConductionStepper`) is the thermal partner. The first planned
external coupling is the **S_N transient** with a CFD/LES code (NekRS, through
Cardinal), and two hosts are kept open for it: preCICE, and MOOSE with GARNET
as a MultiApp sub-application. Both need one thing that a monolithic
`solve(t_end, dt)` cannot offer: **repeating time**. An implicit coupling
iterates each window to a fixed point and returns to its start every
iteration, and a MOOSE parent restores its sub-apps before every repeated
fixed-point iteration and after a failed step it cuts back. The pieces:

```
                 garnet.rollback                  garnet.coupling_backends
  solver  <-->  Checkpointable / Steppable  <-->  PreciceAdapter  (GARNET owns the loop)
  (S_N)         RollbackController                MooseExternalApp (MOOSE owns the loop)
                                                  CellFieldMap    (cell fields <-> vertices)
```

### The solver side: `SNTransientStepper`

`garnet.sn_stepper.SNTransientStepper` is the time loop of
`TransientSNSolver` turned inside out: `initialize()` (steady state at
t = 0), `advance(dt)` (one step), `save_state()` / `restore_state(snap)`
(in-memory checkpoints, deep copies on the solver's device) and
`state_to_bytes()` / `state_from_bytes()` (host-serialized, for hosts that
store backups themselves). `TransientSNSolver.solve` runs on the stepper,
so there is one implementation of the march; the refactor reproduced the
former loop bit for bit on twelve configurations (Cartesian and triangular
engines, BE/BDF2/BDF3/Crank-Nicolson, CMFD, P2, in-place material updates,
rebalance).

A checkpoint holds the march state: time and step counters, scalar and
angular fluxes, fission source, precursor history, the time scheme's
carried-field history, the engine-held boundary/moment state, the external
input fields and the output traces -- and `k0`, the t = 0 eigenvalue every
step divides the fission source by (since 2026-12-10, for every stepper, with
the diffusion transient's coarse adjoint and adaptive width limits), so a
checkpoint restores onto a fresh stepper initialized from other inputs and
continues the saved march. The bytes carry a format number and a problem
fingerprint, checked on load ([model_api.md](model_api.md), coupling hosts). It does **not** hold the transport
engine (operators, sweep schedules, factorizations): those follow from the
materials and the time-step shift, and the stepper compares the next step's
needs with what the engine *actually holds*, not with the restored step's
problem. After a rollback the engine still holds the discarded iteration's
materials; comparing with the restored problem would skip the reload (the
negative control misses by a factor 2 in power).

Exactness: advancing, restoring and advancing again is **bit-identical** to
never having taken the discarded steps, for in-memory and serialized
checkpoints, on engines that are rebuilt on a material change. The levels
engine updates its sweep tables in place; on 2-D SCB a table refreshed in
place differs from a freshly built one in round-off (closed-form 3 x 3
inverses), so there the identity holds to ~1e-13 when the discarded iteration
changed the materials (on prisms the refresh repeats the build, bit for
bit). Forcing a rebuild
on every restore would buy the last bits with a sweep-schedule rebuild per
coupling iteration.

Coupled inputs: `set_problem(fn, with_inputs=True)` makes the provider
`fn(t, inputs)`, with `inputs` the fields set by `set_input(name, values)`,
e.g. a cell temperature from the CFD side mapped to cross sections. Return
the same material objects while nothing changed, or the engine is updated
every step. The default output is `fission_rate_density()` (the fission
source per cell, P(0) = 1); absolute power normalization is a scale on the
adapters (`write_scale`, `out_scale`).

Step widths: a host may change dt (MOOSE cut-backs, preCICE window ends,
rollback retries). Every scheme accepts any width (since 2026-12-16; before,
only backward Euler did). BDF keeps its exact coefficient table while the
widths its order reaches back over are equal, so a constant-width march is
bit for bit what it was, and takes the variable-coefficient formula
(`BDF.prepare_step`) on the steps whose history holds another width; the
theta-method and Crank-Nicolson rescale their carried explicit half to the
new width. `variable_dt=True` forces the variable formula on every step
(second order measured on a non-uniform width pattern, error ratio 4.1 on
halving); it differs from the table at equal widths only in round-off, for
BDF3 and higher. A checkpoint written before 2026-12-16 holds no width
history: restored, it continues at its own width and raises on a change.

Step ends: the stepper has `exact_targets = True`, so `garnet.time_march`
passes the schedule's step end (`advance(dt, to=t)`) and the step ends
exactly there, on an event or a window end, instead of at a float sum of
widths. `on_step` is called after each accepted step only, never at t = 0,
with a private copy of the flux in the grid layout ((nx, ny, 1) per group on
Cartesian S_N), so a callback cannot disturb the march or its BDF history.

### The generic layer: `RollbackController`

Named checkpoints (`save` / `restore` / `discard`), serialized export and
import (`export_bytes` / `import_bytes`), and a time-window state machine
(`begin_window(dt)` -> `advance_window()` -> `retry_window()` ... ->
`accept_window()`, or `abort_window()`), with sub-cycling by `max_step` into
equal sub-steps. A new solver joins both couplings by implementing the
`Steppable` protocol (`time`, `advance`, `save_state`, `restore_state`,
`state_to_bytes`, `state_from_bytes`). A new host only has to drive the
controller.

### preCICE: `PreciceAdapter`

The participant loop with implicit-coupling rollback:
`requires_writing_checkpoint` -> `controller.save`,
`requires_reading_checkpoint` -> `controller.restore`, window complete ->
`discard`. The `precice.Participant` is constructed by the caller and passed
in, so `garnet` itself never imports preCICE. Reads go through `set_input`,
writes through output callables, on the vertex set of `CellFieldMap`. That is
the same `coupling_vertices` order as section 5, so two participants built
from one problem still map exactly. Sub-cycling: the solver takes steps of at
most `max_step` inside a window (preCICE's `get_max_time_step_size` bounds
them from above). The existing steady preCICE example keeps working
unchanged; it has no state to roll back.

Face reads (a flow code on GARNET's mesh, the coupled velocity of
[precursor_drift.md](precursor_drift.md#coupled-to-a-flow-code-on-the-same-mesh)):
`face_reads={data: input}` on a second mesh `face_mesh` that GARNET provides
with the vertices of a `FaceFieldMap` (default: every face of
`model.face_geometry()`). The configuration maps the flow code's face mesh
onto it with `nearest-neighbor`, which copies values between coincident
points. `host_face_mesh` names the flow code's mesh, also received with
`api-access="true"`. The adapter sets its access region before `initialize`,
and after it checks that the received coordinates coincide one to one with
GARNET's face centres (`FaceFieldMap.check_coincident`, refused otherwise).
This closes the gap noted in section 5: a drifted mesh is refused instead of
mapped to wrong faces. Vector data are projected on GARNET's normals, which
needs no orientation; names in `face_unsigned` (a density) are copied
without sign. preCICE 3.5's just-in-time mapping (`map_and_read_data` on the
received mesh) works but is experimental API (it needs
`<precice-configuration experimental="true">`), so the adapter does not use
it. `tests/benchmarks/test_precice_face_velocity.py` runs both sides through
real preCICE.

### MOOSE: `MooseExternalApp`

Under MOOSE the parent owns the time loop, so the adapter is the Python face
of a future C++ `ExternalProblem` (planned name `GarnetSNProblem`):

| MOOSE | `MooseExternalApp` |
|---|---|
| `initialSetup()` | `initial_setup()` |
| `syncSolutions(TO_EXTERNAL_APP)` | `sync_to_app(name, values)` |
| `externalSolve()` | `external_solve(dt)`, sub-stepped by `max_step`; `SolveFailed` on non-convergence |
| `syncSolutions(FROM_EXTERNAL_APP)` | `sync_from_app(name)` |
| backup (restartable data store) | `backup() -> bytes` |
| restore (restartable data load) | `restore(bytes)` |

The wrapper will store the bytes as restartable data (a `dataStore` /
`dataLoad` pair around a `std::string`), so MOOSE's own backup/restore of a
MultiApp, and its checkpoint files, carry GARNET's state with no special
casing. A failed `external_solve` leaves the stepper's state undefined, and
MOOSE restores before retrying, which is what the reference loop does.

Until the wrapper exists, `moose_reference_loop` reproduces in Python what a
MOOSE parent does to a sub-app: back up at the start of the step, restore
before each repeated fixed-point iteration, transfer, solve, transfer back,
and on failure restore, cut dt and finish the original step with the
remainder. It is the executable specification the wrapper's own tests should
replay.

**Liquid fuel.** A MOOSE flow solution can carry the delayed-neutron
precursors. Map its velocity variables to stepper inputs with
`fields_in={"vel_x": "velocity_x", ...}`, then build the stepper with
`precursor_flow=coupled_flow(grid, ("velocity_x", "velocity_y", "velocity_z"),
loop=ExternalLoop(...))` and `with_inputs=True` (diffusion, SP_N/SDP_N,
S_N and 2D/1D, where the model takes them: the `precursor_flow` rows of the
[capability tables](_generated/capabilities.md)). The backup bytes include the
loop's delay line. Variables on another vertex set go through `maps={MOOSE
variable: map}`: a cell field in MOOSE's element order with
`garnet.coupling.match_cells`, or a face field with `match_faces`
(`unsigned=` for a face density). A face field needs the C++ wrapper, which
passes the face centres, normals and areas once and a flat face vector per
step: MOOSE transfers carry no face data. See
[precursor_drift.md](precursor_drift.md).

### Steady state: pseudo-time steppers (`garnet.steady_steppers`)

A steady coupled state is run in *pseudo time*: each "step" is one solve of
the steady problem with the partner's latest field. `SNEigenStepper` (the
S_N k-eigenvalue solve, cross sections from `problem_at(inputs)`, W/cm^3
output) and `ConductionStepper` (steady `ConductionSolver`) implement the
same `Steppable` protocol as the transient, through the shared
`rollback.StateCheckpointMixin`, so the same `PreciceAdapter` and
`MooseExternalApp` drive them. Two ways to reach the coupled state:

- **tight**: one `serial-implicit` window iterated to convergence; both
  participants are rolled back to the window start before every repeated
  iteration;
- **loose**: many `serial-explicit` windows, one solve each, no rollback.

Without acceleration they are the same Picard iteration, iterate by
iterate. The checkpoint holds the clock, the inputs and the solution; the
*starting guess* of the next solve (the latest flux / temperature) is
deliberately carried across a restore, because a steady solution does not
depend on it and restoring it would restart every iteration cold. So in a
steady coupling the rollback only governs the window bookkeeping -- a
broken restore leaves the fields unchanged and runs the clock on -- while in
a transient the step solution depends on the rolled-back state.

`TriSNTransportSolver.solve(initial_flux=...)` takes the warm-start flux (the flux
only, k still starts at 1, as for the diffusion warm start above).

Verified on `garnet.benchmarks.sn_thermal_toy` (2-D triangular S_N, P1, SCB,
four fuel zones with temperature feedback, conduction with a volumetric
sink; Picard contraction 0.30), in process
(`tests/verification/test_steady_coupling_rollback.py`) and through real
preCICE 3.5 (`examples/precice_sn/`,
`tests/benchmarks/test_precice_sn_steady.py`): one implicit window of 22
iterations is bit-identical, every temperature iterate and every k, to 22
explicit windows; with constant relaxation 0.5 (a different iteration: 3 K
apart at the second iterate) the implicit window reaches the explicit fixed
point to 4e-9 K and 1e-12..1e-9 in k; the MOOSE loop with byte backups
reaches it too.

### Coupled transient: implicit vs explicit windows

The same toy problem from its coupled steady state, with a +1.5 % nu Sigma_f
step in one fuel zone: the S_N transient (`SNTransientStepper`, one
backward-Euler step per window) and transient conduction
(`ConductionTransientStepper`, heat capacity 1 J/(cm^3 K); its temperature
is march state, so it is checkpointed and rolled back). Implicit windows are
iterated to a fixed point (plain Picard, both solvers rolled back before each
repeated iteration); explicit windows exchange once, so the neutronics sees
the previous window's temperature. At equal window width the time
discretization is the same, so the explicit-implicit gap is the coupling
error alone (`tests/verification/test_transient_coupling_windows.py`, GH200
and CPU; real preCICE: `tests/benchmarks/test_precice_sn_transient.py`):

| window (s) | implicit iterations / window | max explicit-implicit gap in power | final gap in temperature |
|---|---|---|---|
| 0.04 | 22 | 0.41 | 0.26 K |
| 0.02 | 11.4 | 0.21 | 0.13 K |
| 0.01 | 7.7 | 0.12 | 0.064 K |
| 0.005 | 5.7 | 0.065 | 0.032 K |

The power jumps to 1.77 and the feedback pulls it back to 1.11 by 0.2 s. The
explicit coupling drifts: the lagged feedback lets its power overshoot
during the excursion, and it stays on a different trajectory afterwards. The
gap is first order in the window (ratios 1.8-1.9 in power, 2.0 in
temperature per halving), so short enough windows make the explicit
coupling converge to the implicit one -- at the price of the window count,
while the implicit windows pay in iterations.

### Diffusion and SPN transients

The same protocol for the other kinetics solvers, on a shared skeleton
(`garnet.kinetics_stepper.KineticsStepper`: clock and anchoring, inputs,
traces, checkpoint keys):

- `SDPNTransientStepper` (`garnet/spn_stepper.py`): SPN / SDPN, including SP1
  = P1 / diffusion kinetics and `"sdp1"`; `TransientSDPNSolver.solve`
  delegates to it (bit-identical on 20 configurations); any width under
  every scheme (BDF variable coefficients, theta rescaled), exact step ends
  (`exact_targets`), the volume mix of drum cores included (since
  2026-12-16).
- `SN2D1DTransientStepper` (`garnet/sn2d1d_stepper.py`): the 2D/1D
  transient, on the S_N stepper's march, with its flux, fission rate density
  and result in the grid layout.
- `DiffusionTransientStepper` (`garnet/diffusion_stepper.py`): the full
  diffusion `TransientSolver`. Its 1700-line `solve` runs its march as
  closures over one shared state -- `step_once` (one pass of the former
  loop body), `capture` / `restore` (the march state: flux restored in
  place, precursor and time-scheme histories, controller state, traces),
  `set_target` / `set_horizon` -- and `solve` itself loops over `step_once`,
  so the stepper and `solve` are one code path (a 44-configuration snapshot
  of every feature stayed bit-identical through the refactor).
  - fixed steps: every time scheme at any width (BE, BDF with variable
    coefficients, theta / Crank-Nicolson with the carried half rescaled
    since 2026-12-16, FTM / FTM2 / FTM-BDF2), both step solvers (fixed
    point; monolithic with implicit feedback);
  - adaptive BDF / adaptive FTM (with the coupled run's horizon `t_end`):
    `advance(dt)` is a coupling window; the controller picks the steps
    inside it (rejections included) and lands on the window end, which it
    treats as one more stop. The controller state (proposed width,
    rejection streak, order) is checkpointed, so an implicit iteration
    restarts with the window's own step sequence.
  - **Adaptive BDF restarts its history at each window start** (default
    `restart_windows`): partner fields are held per window (preCICE
    waveform degree 0), so the cross sections jump at window starts, and a
    BDF error estimate across a jump fails at any width. It restarts as at a
    discontinuity event (first steps of each window at low order, the
    controller ramps back up). Adaptive FTM's step doubling needs no
    restart. The better long-term remedy is time-continuous coupling data
    (waveform interpolation of the partner field inside the window), which
    needs time-dependent stepper inputs -- not done.
- Adaptive transport steppers: `AdaptiveWindowStepper`
  (`garnet/time_march.py`) puts an SP_N/SDP_N, S_N or 2D/1D stepper under
  the adaptive BDF controller, one coupling window per `advance(dt)`, with
  the same window restarts and checkpointed controller state; the model's
  `stepper(time=TimeControl(adaptive=AdaptiveBDF(...)))` returns it. Its
  `advance` takes no exact step end, so it declares `exact_targets = False`
  itself rather than forwarding the inner stepper's `True` (which made
  `garnet.time_march.march` call `advance(dt, to=...)` on it).
- Steady: `EigenStepper` (S_N, diffusion, SPN eigen solvers alike;
  `SNEigenStepper` is the same class under its first name).

Coupling tests for all three methods (S_N on the triangular toy, diffusion
and SP3 on a Cartesian variant with the fuel block off-centre): the steady
implicit window equals the explicit windows iterate by iterate, and the
coupled transient's explicit-implicit gap is first order in the window
(`tests/verification/test_steady_coupling_rollback.py`,
`test_transient_coupling_windows.py`, `test_spn_rollback.py`,
`test_diffusion_rollback.py`, `test_diffusion_adaptive_stepper.py`).

**Not yet:** the window-averaged power for the partner (the adapters send the
end-of-window power density; heat deposition wants the window integral --
the per-step source quadrature weights exist); time-continuous inputs.

### Verification (`tests/verification/test_sn_rollback.py`)

Exact rollback on three engines, with a negative control for each ingredient
(engine re-sync, scheme history, engine-held moments). Implicit coupling
inside every step -- each Picard iteration restored to the step's checkpoint
and solved with new cross sections from the partner's temperature -- equal
to a plain march fed the accepted iterations' inputs: bit-identical on the
Cartesian and tri LU engines, 1.4e-13 on the levels engine (in-place
material reload); negative controls for the precursor history, the time
scheme's angular-flux history and the clock (6.6e-3 to 0.23 off). The
fission source, scalar flux and P_L moments are only warm starts: not
restoring them costs exactness, not accuracy (3e-10). Serialized restart of
a fresh stepper (negative control: precursors dropped). Variable-width BDF2
at second order (negative control: fixed-width coefficients -> first order).
The preCICE adapter against an in-process fake serial-implicit participant,
bit-identical to a hand-written implicit loop (negative control:
read-checkpoint ignored). The MOOSE reference loop reaching the same coupled
solution as the preCICE path (2e-11 apart; plain Picard needs 7-8 iterations
per window against 26-29 with constant relaxation 0.5). A failed-and-cut step
equal to a clean run with the cut widths (negative control: restore a
no-op). The same identities on the GPU (device checkpoints,
host-serialized bytes).

### Not done yet (the groundwork stops here)

- **The MOOSE wrapper** (C++ `ExternalProblem`, Python embedding, transfers
  to MOOSE variables). Not possible without MOOSE/Cardinal at hand. The
  Python contract above is what it will call.
- **Feedback for NekRS.** The temperature -> cross-section provider is the
  user's (`set_problem`). For the heat-pipe microreactor it should come
  from the tabulated cross sections of section 3. Density feedback from the
  fluid, and the CFD mesh -> transport mesh mapping (Cardinal's
  transfers), are open.
- **Absolute power.** Outputs are the relative fission source times a
  scale. A `kappa * Sigma_f`-weighted, volume-normalized power density
  (section 2) on the S_N cell layout is the next output to add.
- **Unstructured meshes.** Every transient method of the structured and
  triangular models is `Steppable` (section "Diffusion and SPN transients";
  from a model: `stepper()`, `"sdp1"` and `"sn-2d1d"` included), but
  `MeshModel` has no stepper (`MeshModel.stepper()` raises
  `garnet.Unsupported`) and `ConductionSolver` does not run on a
  `MeshGrid`. The protocol is solver-agnostic.
- **Checkpoint cost.** The angular flux psi (groups x directions x cells
  or SCB corners, 8 B each) dominates. Measured (arrays shared between the
  iterate and the scheme history counted once,
  results/sn-stepper/checkpoint_memory.py): backward Euler 1.15 psi, BDF2
  3.2 psi, BDF3 4.2 psi -- BDF-q keeps q + 1 levels, the extra one for the
  adaptive-step error estimate. For the 2-D HP-MR S_N recipe (11 groups,
  4 x 16 quadrature, SCB, refine 16: 169,362 triangles) psi is 2.9 GB, so a
  checkpoint is ~3.3 GB (BE) or ~9 GB (BDF2), on the device; a restore
  briefly allocates one more copy (deep copy of the snapshot). Possible
  savings, not done: restore by copying into the live arrays (no extra
  copy), and not keeping the error-estimate level at a fixed step width.
