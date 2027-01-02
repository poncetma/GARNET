# The GARNET Model API

> New to GARNET? Start with the [user guide](user_guide.md). It explains the
> supported modeling scope and follows one reactor through geometry, steady
> neutronics, SPH hand-off, kinetics, thermal feedback, GPU coupling, results,
> and validation. This page is the detailed builder reference.

The `Model` family is a high-level front end for defining and running a reactor.
The low-level solver classes (`DiffusionEigenSolver`, `SPNEigenSolver`, the
triangular and unstructured solvers) are fully general but ask you to build a
grid, hand-assemble a `material_map` array, and read a terse `Result`. The
builders here wrap the common cases: define a reactor in centimetres, paint it
with named materials, set boundary conditions by name, and get a transparent,
human-readable report.

Four geometry front ends share one steady report type (`ReactorResult`):

| Builder | Geometry | Steady methods |
|---|---|---|
| [`Model`](#model--structured-cartesian) | structured Cartesian, 1-D / 2-D / 3-D | diffusion, SP_N/SDP_N; S_N and hybrid S_N in 2-D, 2D/1D in 3-D |
| [`CylindricalModel`](#cylindricalmodel--r-z) | full cylindrical body, radial/axial cells | diffusion, SP_N/SDP_N |
| [`MeshModel`](#meshmodel--unstructured) | arbitrary unstructured mesh (Gmsh or assembled), 2-D / 3-D | diffusion, SP_N, SDP_N; S_N in 2-D and on whole layers in 3-D, there also 2D/1D |
| [`HexLattice` → `TriReactor`](#hexlattice--trireactor) | hexagonal/prismatic cores on the triangular solver | diffusion, SP_N/SDP_N, S_N; hybrid S_N in 2-D, 2D/1D on prisms |

What each builder runs with each method (adjoint, transients, time control,
steppers, quasi-static, thermal coupling, analysis, GPU) is in the
[capability tables](_generated/capabilities.md), generated from the registry
the code refuses through; see [Refusals](#refusals-garnetunsupported).

Materials are ordinary `garnet.Material` objects throughout, so defining cross
sections is unchanged — only the grid/array bookkeeping is removed.

For time integration, event schedules and result telemetry, see the
[transient API guide](transient_api.md). Neutron transients on Cartesian,
cylindrical, triangular and unstructured grids share `TransientModelResult`.

### From a benchmark problem: `to_model()`

A benchmark builder returns a problem dataclass; `to_model()` turns it into
the model to solve, with every field carried over (volume mix, inactive cells,
edge law, kinetics, raster):

```python
core = hpmr_core(refine=4, drums=30)     # TriReactor; layers=20: the 3-D core
cart = build_c5g7_2d(refine=8, pin_resolved=True).to_model()  # Model, pin mix
mesh = lattice.build_mesh(levels=1).to_model()                   # MeshModel, drum mix
result = core.steady(method="sp3")
```

| Problem | `to_model()` returns |
|---|---|
| `HpmrProblem` (`hpmr_problem`; `hpmr_core` gives the model itself) | `TriReactor` |
| `Vver440Problem` | `TriReactor` at t = 0; pass `at=problem.problem_at` to `transient()` |
| `C5G7Problem` (pin-resolved: with the volume mix), `C5G73DProblem` | `Model` |
| `ReflectedSlabProblem` | `Model` |
| `TriMeshProblem` (`HexLattice.build_mesh`, `refine_drum_band`) | `MeshModel` |

The result equals the hand-built solver call on the same arrays, eigenvalue
and flux, to round-off (`tests/verification/test_model_bridges.py`). Problems
that leave a boundary law to the caller (the HP-MR assembly, Takeda) or need
inactive cells on a Cartesian grid (Biblis, IAEA) have no `to_model()` yet.
The model-API examples in [examples/api/](../examples/api/README.md) start
from these builders and reproduce their V&V records.

---

## Materials

A `Material` is a homogenized multigroup cross-section set (macroscopic, 1/cm; D
in cm). Group order is fast → thermal.

```python
from garnet import Material

fuel = Material(
    name="fuel",
    diffusion=[1.26, 0.35],          # D_g
    sigma_a=[0.012, 0.121],          # absorption
    nu_sigma_f=[0.0085, 0.185],      # nu * fission production
    sigma_s=[[0.0, 0.026],           # scatter[g_from][g_to]; here fast -> thermal
             [0.0, 0.0]],
    chi=[1.0, 0.0],                  # fission spectrum (defaults to all in group 0)
)
```

`sigma_s`, `chi`, and `total` are optional. A material with `nu_sigma_f = 0` is a
non-fissile reflector/absorber. `total` (Σ_t) supplies the higher angular moments
in SPN/SDPN. Optional `kappa_fission` supplies energy-release cross sections
for power shaping. Give it to every fissile material or to none: κΣf and νΣf
have different units, so a power edit that mixes fissile materials with and
without it raises `ValueError`. Non-fissile materials may omit it.

The library readers follow the same rule. `read_xsec` (FEMFFUSION `.xsec`)
stores `kappa_fission = energy_per_fission * Sigma_f`, with a default of
200 MeV in J. This constant cancels when the power is normalised to a rated
total. For a 3-D file it returns one map per `PLANE n` block in `core_map`,
bottom first, and reports their number in `n_planes`; a 2-D file has
`n_planes == 0`. `read_material_xml` (FEMFFUSION XML) stores `SigF` the same
way (`energy_per_fission=`; a mix without `SigF` gets no `kappa_fission`),
does not read `SigmaR`, and refuses a fissile mix without a positive `Chi`
instead of putting every fission neutron in group 1. The file's kinetics
blocks (`Beta`, `Lambda`, `ChiD`, `Velocities`) are read by
`garnet.femffusion.read_kinetics_xml`, which returns a `Kinetics` or `None`.
The Griffin readers require
`Total`, `Absorption` and `Scattering` and raise `KeyError` when one is
missing, instead of reading zeros. They also reject incomplete fission data,
such as a positive `nuFission` without a `FissionSpectrum`.

`sigma_s_moments` (optional, shape `(L+1, G, G)`, `[l][g_from][g_to]`) carries
the Legendre scattering moments P0…PL without the `(2l+1)` factor; moment 0
must equal `sigma_s`. `read_material` fills it from a Griffin ISOXML library,
which stores the TRUE total cross section in `Total` (Σa + ΣP0 out-scatter),
not a transport cross section, so its `diffusion = 1/(3 Total)` carries no
transport correction. Two ways to use the moments:

- `TriSNTransportSolver(..., scattering_order=L)` scatters anisotropically up to
  order `L` (steady 2-D and prisms; on the model API `transport=SN(scattering_order=L)`).
- `transport_corrected(material, method)` returns isotropic data with
  Σtr = Σt − c, `D = 1/(3Σtr)` and the within-group P0 reduced by `c`, where
  `c = Σ_g' Σs1(g→g')` (`"outscatter"`, the default) or `Σs1(g→g)`
  (`"diagonal"`). The balance (removal, transfers, absorption, fission) is
  unchanged. A within-group P0 that would go negative is clipped at zero with a
  `RuntimeWarning`; the HP-MR YH moderator needs this in group 8 under
  `"outscatter"`.

`blend_materials` blends the moments linearly, and a constituent without them
counts as isotropic. SPH scaling multiplies them by the factor like every other
cross section.

Every GARNET solver removes `Σa + Σ_{g'≠g} Σs(g→g')` from a group
(`Material.removal`), while a transport code given the total and the P0 matrix
removes `Σt − Σs(g→g)`. They agree only when `Σa + Σ_g' Σs0(g→g') = Σt`. A
library whose scattering matrix counts (n,2n) with its multiplicity and whose
total counts it once breaks this. The HP-MR library does so for Be, by 0.0146
/cm in the fastest group, and with its stored absorption GARNET loses the
(n,2n) gain. `net_absorption(material)` sets `Σa = Σt − Σ_g' Σs0(g→g')`,
which can be negative. `Material` accepts a negative absorption while the
removal stays positive in every group. Use it only on data whose `sigma_t` is
the true total.

`garnet.griffin_xs.prepare_material(material, transport_correction="outscatter",
absorption="net")` applies both to library data: net absorption first, then
the transport correction. A material without P1 or higher moments is returned
unchanged (it is prepared already, or isotropic). `transport_correction=None`
keeps the true total and the moments for an anisotropic S_N solve, and
`absorption="library"` keeps the stored absorption; with both, the material
comes back as stored. `volume_homogenize` and the HP-MR material builders
`hpmr_materials_builtin` and `hpmr_endfb8_materials` prepare every constituent
this way by default and take the same two options
(`transport_correction=None, absorption="library"` for the raw data);
`hpmr_endfb8_builtin` returns the prepared default.

Use `fuel.replace(sigma_a=fuel.sigma_a * 1.01)` to change selected constants.
It returns a validated copy, retains the other fields (including
`kappa_fission`), and copies array data so the original material is independent.

---

## `Model` — structured Cartesian

### Building the geometry

`Model(size, cells)` defines a rectangular box in centimetres; the length of
`size`/`cells` (1, 2 or 3) sets the dimensionality. Paint it with `fill` (the
background) and `add_box` (rectangular overrides, ranges in cm; a `None` axis
spans the whole core). Methods return `self`, so they chain.

```python
import garnet

model = (
    garnet.Model(size=(120, 120, 120), cells=(40, 40, 40))   # 3-D, cm
    .fill(reflector)                                        # background material
    .add_box(fuel, x=(30, 90), y=(30, 90), z=(30, 90))      # central fuel block
    .set_boundary("vacuum")
)
```

Later `add_box` calls overwrite earlier ones. Inspect what you built with
`model.material_map` (an integer array, squeezed to the model's dimension) and
`model.materials` (index 0 is the background). Bounds select cell centres;
a box that selects none raises `ValueError`, and a `UserWarning` reports a box
whose painted extent differs from the request by half a cell or more (for
example `x=(30, 90)` on seven 17.1 cm cells paints 51.4 cm, not 60 cm). Calling `fill` again clears all
previous assignments and the material list. `model.grid` exposes the underlying
three-axis grid; unused axes have one cell and a 1 cm extent.

> **Distinct regions need distinct `Material` objects.** Regions are keyed by
> object identity: painting two boxes with the *same* `Material` gives them the
> same index. If two regions must be controlled independently (e.g. one is
> perturbed in a transient), give them separate `Material` instances — even if
> their cross sections are identical.

### Boundary conditions

`set_boundary` takes a face spec by name: `"vacuum"`, `"reflective"`,
`"zero-flux"`, or a finite non-negative albedo `α` (the law
`J_net = α · φ_surface`). Python and NumPy real scalars are accepted. NaN,
`inf` and booleans are rejected; use `"zero-flux"` for the Dirichlet limit.

```python
model.set_boundary("vacuum")                                    # every face
model.set_boundary(x=("reflective", "zero-flux"), y="vacuum")   # per axis / per face
```

A single string applies to all real axes; `x`/`y`/`z` override one axis (a face
spec, or a `(lo, hi)` pair for the axis's two faces). Collapsed axes of a 1-D/2-D
model are always reflective. Use `"zero-flux"` (Dirichlet) to compare against the
analytic bare-reactor buckling; `"vacuum"` (a Robin/Marshak condition) is the
physical leakage boundary. A reflective x or y face is a symmetry plane for
moving fuel too: a `precursor_flow` through it is refused (see
[precursor_drift.md](precursor_drift.md#use), "Symmetry planes").

Every SP_N/SDP_N method (`sp1`–`sp7`, `sdp1`–`sdp3`) applies the coupled
Marshak vacuum condition by default, which mixes the moments on each vacuum
face (Brantley–Larsen; Carreño et al. 2024 for the SDP_N family). It applies
on Cartesian grids (the vacuum faces of a low-level `active` mask included),
on r-z grids (the outer radius and the z ends), on triangular lattices
(`TriReactor`, core edge and z faces) and on the solver-level mesh
SP_N/SDP_N. Two cases keep the per-moment Robin term: an SP_N/SDP_N solve
with a `transport_region` (the solvers' `hybrid_mask`), and an r-z grid with
a vacuum `active` mask. The per-moment term remains available everywhere as
`solver_kwargs={"marshak_vacuum": False}`; for SP3 it is 120–250 pcm off on
small leaky cores. The coupled term makes the SDP_N blocks non-symmetric
(GMRES by default), and `solver_kwargs={"symmetrize": True}` cannot carry
it: where the coupled term applies, `symmetrize=True` raises unless
`marshak_vacuum=False` is given as well.
[examples/api/c5g7_sp3_sdp3.py](../examples/api/c5g7_sp3_sdp3.py) runs SP3 and
SDP3 with the coupled condition on the pin-resolved C5G7 core
(vv/validation/carreno2024-sdpn).

### Running

```python
result = model.steady(method="diffusion", device="auto")
print(result)                    # the human-readable report
result.k_eff                     # float
result.flux                      # (G, nx, ny, nz) NumPy array
result.reactivity_pcm            # (1 - 1/k) * 1e5
result.leakage_fraction          # fraction of produced neutrons that leak out
```

Every method and geometry returns the same attributes:

| Of | Attributes |
|---|---|
| the solve | `k_eff`, `reactivity_pcm`, `converged`, `method`, `adjoint`, `outer_iterations`, `inner_iterations` (S_N methods: the sweeps), `sweeps` (S_N methods), `solve_seconds`, `timings`, `device`, `precision`, `k_history`, `source_error_history`, `wielandt_shift` |
| the solved state | `flux` (G, *cells), `cell_volumes`, `active`, `materials`, `material_map`, `mix_material`, `mix_weight`, `absorber_fraction()`, `grid`, `geometry`, `boundary_conditions`, `model` |
| results | `summary()`, `power_density()`, `basic_results()`, `moments()` (SP_N, SDP_N), `angular_moments()` (S_N, 2D/1D), `to_vtk()`, `to_pyvista()` |

The maps, masks and materials are copies of the solved state: editing the model afterwards
does not change them. The moments need `keep_solver=True`. `garnet.steady_view(raw, problem)` gives a bare solver's
result the same attributes.

`method` accepts `"diffusion"`, `"sp1"`, `"sp3"`, `"sp5"`, `"sp7"`,
`"sdp1"`, `"sdp2"`, or `"sdp3"`; `device` is `"auto"` / `"cpu"` / `"gpu"`.
Tolerances default to `tol_k=1e-7`, `tol_source=1e-6`, those of the solvers
(1e-6 and 1e-5 until 2027-01-01).

`keep_solver=True` keeps the eigen-solver on the result as `result.solver`,
for analyses that need the operator after the solve. It is off by default
because on a GPU the solver holds the device arrays; `result.solver` is then
`None`.

Constructor options belong in `solver_kwargs`, the eigenvalue iteration in `eigen=`
(below); tolerances and `max_outer` are ordinary solve keywords. The same split is available on every model class (`Model`,
`CylindricalModel`, `MeshModel`, `TriReactor`, and `HexLattice.steady`):

```python
result = model.steady(
    device="auto", solver_kwargs={"precond_degree": 1},
    tol_k=1e-8, tol_source=1e-7, max_outer=1000,
)
```

Degree zero is the default Jacobi preconditioner; higher degrees use Neumann
polynomial preconditioning. Its Jacobi sweeps are damped automatically: a
one-off Lanczos estimate sets the damping before the first application. Odd
degrees therefore stay positive definite on the SP5/SP7 blocks as well. On
diffusion the damping is within a few percent of one. Measure the trade-off
on the target workload. For non-symmetric SDPN blocks, such as SDP3 with
vacuum faces or any order with Marshak, the default `linear_solver` is GMRES.
An explicit `"bicgstab"` still works and runs its inner solves a decade
tighter. If Anderson acceleration keeps restarting without progress, the outer
loop falls back to plain power iteration. `eigen=EigenControl(dtype="float32")`
solves in single precision; the GMRES/FGMRES inner solves then ask for no
less than their rounding level, `eps · ‖diag(A) x0‖ / ‖b‖`, and k agrees
with float64 to about 0.1–0.3 pcm on the 2-D cores measured.

The stopping test depends on the iteration. With Anderson acceleration (the
forward default, `anderson_depth=8`), `tol_k` and `tol_source` bound the
per-outer change. Plain power iteration (`anderson_depth<=1`, and always the
adjoint) scales both by `(1 − ρ̂)`, where ρ̂ is the dominance ratio estimated
from the iteration history. They then bound the error, not the last step.
Until the history gives an estimate (the first three outers) ρ̂ is taken at
its cap, 0.999, so a warm-started solve does not stop on its first small
steps. The scaling costs about 25–80% more outer iterations for an error
about 100 times smaller.

`eigen=garnet.EigenControl(...)` sets the iteration of diffusion, SP_N and SDP_N:

```python
from garnet import EigenControl

model.steady("sp3")                                   # the defaults
model.steady("sp3", eigen=EigenControl(shift=None))   # plain power iteration
model.steady("sp3", eigen=EigenControl(shift=0.1, dtype="float32"))
```

| `EigenControl` field | Meaning |
|---|---|
| `shift` | Wielandt shift δk: `"auto"` (default), `None` for the plain power iteration, or a positive number |
| `shift_mode` | `"fixed"` (default) keeps `k_s = k + δk` constant, `"adaptive"` steers it by the cost of each shifted solve |
| `anderson_depth` | Anderson mixing of the fission source (8; 1 turns it off) |
| `cmfd` | options of the coarse-mesh CMFD, Cartesian diffusion, forward, e.g. `dict(blocks=(4, 4, 4))` |
| `dtype` | `"float64"` (default) or `"float32"` |

The shift replaces the single group sweep of each outer with a multigroup solve, upscatter
and fission included. `"auto"` takes δk = 0.3 where the cross sections have upscatter, and no
shift otherwise: there it costs more than it saves. On the 11-group HP-MR it takes about 10 outers
for 100 to 300 and 2 to 4 times fewer inner iterations. Moving fuel and the CMFD run
without it. The shifted solve keeps `2·restart + 4` copies of the multigroup flux on the cells of the
core. `"auto"` takes restart 10, enough for its 3 to 8 iterations; a shift given as a number takes 20
unless `multigroup_kwargs=dict(restart=...)` says otherwise. On a GPU `"auto"` shortens the restart
further, down to 4, to fit the free memory, or leaves the shift off. `solver.wielandt_shift_used` tells which shift ran.
The former keywords `wielandt_shift`, `wielandt_mode`, `anderson_depth` and `cmfd` of
`steady()` still work and warn; S_N and 2D/1D refuse `eigen=`, their settings are in
`transport=`. See
[the implementation notes](numerical_implementation_notes.md#wielandt-shifted-eigenvalue-iteration).
Geometry, boundary conditions and device settings stay with the model and
cannot be overridden inside `solver_kwargs`.

### Material replacement and result edits

`Model`, `MeshModel`, and `TriReactor` all accept a complete replacement list
or a partial mapping. Names must identify exactly one existing material; use
its integer index when names are repeated. Unspecified materials are retained.
The original model and its material map are preserved.

```python
hot_fuel = fuel.replace(sigma_a=fuel.sigma_a * 1.01)
hot_model = model.with_materials({"fuel": hot_fuel})
# A full ordered list, such as sph_result.corrected_materials, also works.

q = result.power_density(total_power=2e6)  # NumPy W/cm³
watts = (q * result.cell_volumes).sum()   # 2e6 W in the modeled domain
for row in result.material_summary:
    print(row.name, row.volume_fraction, row.fission_fraction)
raw = result.raw                         # underlying solver result
```

Power shaping uses `kappa_fission` when available and otherwise falls back to
`nu_sigma_f`. `fission_fraction` is a fraction of neutron fission production,
not an energy-weighted power fraction. These physical edits apply to forward
solutions; `power_density` rejects an adjoint result. Result postprocessing
keeps copies of the solved materials and maps, so later edits to the builder
do not change the saved power shape. The flux itself remains user-accessible.

For 1-D/2-D Cartesian models, omitted dimensions have a 1 cm extent. A 2-D
`total_power` is therefore the power of that slice. General meshes use their
cell areas/volumes, and triangular grids use their configured thickness.

The report:

```
GARNET reactor solution
======================
  geometry    : 120 x 120 x 120 cm,  40 x 40 x 40 cells (64,000)  [3D]
  groups      : 2     method: diffusion     device: cpu (numpy)
  boundary    : x: vacuum | y: vacuum | z: vacuum

  k_eff       : 1.109007
  reactivity  : +9829 pcm   (rho = (k-1)/k)
  status      : converged in 29 outer / 681 inner iterations, 0.96 s

  where the fission neutrons go (per neutron produced / k):
    absorbed  :  96.3 %
    leaked    :   3.7 %

  flux peaking (thermal group): peak / average = 4.17

  material           volume   fission
    reflector        87.5%      0.0%
    fuel             12.5%    100.0%
```

The balance (`absorbed + leaked = 100%`) comes from the reaction rates
`Σ_a·φ` / `νΣ_f·φ` and `leakage = production/k − absorption`, so it is correct
for diffusion and SP3 alike.

### Adjoint (importance)

`run(adjoint=True)` solves the adjoint k-eigenproblem: the same eigenvalue, but
the "flux" is the neutron *importance* (how much a neutron born at each point
contributes to the chain reaction). It is the weighting function for
perturbation theory and adjoint-weighted kinetics.

```python
adj = model.steady(adjoint=True)
adj.k_eff                        # equals the forward eigenvalue
```

The report labels the importance solution and omits the physical balance (an
importance function is not a neutron population). Non-symmetric operators are
solved on their algebraic transpose. These include the SDPN blocks, the r-z
divergence form (`symmetric_operator=False`), Cartesian ADF diffusion and
triangular diffusion with discontinuity factors. The block solvers exchange
their source and scalar-flux moment weights, so for SDPN the returned "flux" is
the scalar importance. The adjoint uses plain power iteration with the
error-based stopping test above.

### Transients

Every transient starts from a steady state. `Model.transient` makes this
explicit: it solves the t = 0 equilibrium first, uses its eigenvalue `k0` to
normalise the fission source (the **critical adjustment** — so an *unperturbed*
run stays at `P/P0 = 1`), then marches in time. Both the power history and the
initial steady solution come back on the result.

```python
from garnet import Kinetics

model.set_kinetics(Kinetics(velocities=[1e7, 3e5], beta=[0.0065], decay=[0.08]))

result = model.transient(
    t_end=3.0, dt=0.02,
    materials_at=lambda t: {"fuel": hot_fuel} if t > 0.5 else {},
)

result.k0            # initial eigenvalue (fission source normalised by it)
result.steady        # a full ModelResult for the t = 0 state
result.times         # (n_steps + 1,)
result.power         # P/P0 at each time
result.peak_power, result.peak_time, result.final_power
```

`kinetics` is `Kinetics(velocities, beta, decay)` — one velocity per group, one
`beta`/`decay` per delayed-neutron family — set via `set_kinetics` or passed to
`transient(kinetics=...)`. The perturbation callback `materials_at(t)` returns
a partial name/index mapping or materials **in the model's index
order** at time `t`. Each mapping is applied to the base model; `{}` restores
its materials. Return cached `Material` objects while nothing changes so the
solver reuses its operators. Omit it for an unperturbed run. Pass a `Kinetics`
object directly with `model.set_kinetics(kinetics)` if it is already available.

Delayed neutrons can have a spectrum distinct from the material's fission
spectrum. Pass `chi_delayed=[...]` for one shared spectrum, or a table with
shape `(precursor_families, energy_groups)` for family-specific spectra:

```python
model.set_kinetics(Kinetics(
    velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 0.3],
    chi_delayed=[[0.95, 0.05], [0.85, 0.15]],
))
```

Each delayed spectrum is normalized on construction. `Material.chi` denotes
the total equilibrium fission spectrum; the diffusion transient derives
prompt production as `chi - sum_i beta_i * chi_delayed[i]` and adds delayed
emission from the evolving precursor inventories. Omitting `chi_delayed`
uses each material's `chi` for delayed emission as well. This applies to
Cartesian, cylindrical, and triangular diffusion transients, including the
monolithic and group-sweep solution methods. The SP_N/SDP_N, S_N and 2D/1D
transients use the same delayed-emission weights, per-family tables
included (S_N and 2D/1D since 2026-12-16; they accepted one shared
`chi_delayed` only).

For moving assignments, `state_at(t)` returns cached `Model` frames with the
same dimensions, physical size and boundaries. The `at=` escape hatch still
takes a raw `t → (materials, material_map)` callback, which gets the model's
volume mix (drum cores) for every method, or the four entries with
`(mix_material, mix_weight)`, or five with a `bcf` (boundary factors,
diffusion; the transport methods take `None`), or a `garnet.ProblemState`
holding them by name. Before 2026-12-16 the S_N and 2D/1D transients ran a
two-array return without the mix and refused five entries. Only one of these
three callbacks may be supplied. `initial_steady=result` reuses a compatible public
steady result (or the low-level solver result); it must describe the t=0 state.

`event_times=[...]` lists control-event times strictly inside `(0, t_end)`.
Each event is an exact step end, under every time scheme: fixed steps are
split there (a step end within 1e-3 of the local width is moved onto it
instead), adaptive steps are aligned to it, and the time history restarts
there (BDF at order one; Crank-Nicolson and theta re-seed their explicit
half). Events on the grid `k·dt` keep a scalar `dt`, and a graded start
grades again after each event. `event_times` cannot be combined with
`bdf_restart_times`. At
an event time `t_e`, `materials_at(t_e)` must still return the pre-event
state, so test `t > t_e` strictly. `on_step(t, flux, power)` is called once
after each accepted step, never at t = 0 or for a rejected trial; `flux` is a
private copy on the solver device. `precond_degree`,
`precond_dtype` and `linear_solver` set the within-step linear solver. All of
these are direct arguments of `transient`. Time integration is one typed
argument, `time=TimeControl(scheme=..., weight=..., startup=..., adaptive=...,
ftm=...)`, with `AdaptiveBDF(...)` or `AdaptiveFTM(...)` (an experimental
step-doubling controller for `ftm2` and `ftm-bdf2`) for error-controlled steps
and `FTM(...)` for the frequency-transform settings; fields left `None` keep
the solver defaults. `scheme="theta"` needs `weight`, in (0, 1] on the
end-of-step operator (1/2 is Crank-Nicolson, 1 backward Euler).
`startup="graded"` is for BDF3 and BDF4 with a scalar `dt`; BDF1, BDF2, BDF5,
BDF6 and adaptive control refuse it. `dt` may also be a list of widths
summing to `t_end`; the BDF schemes, Crank-Nicolson and theta take any
widths, for every method. An adaptive controller selects
monolithic stepping unless `step_solver` is given; a trial step whose
fixed point does not converge is retried at half the width, down to
`min_dt`. The former keywords (`time_scheme=`, `adaptive_bdf=`,
`adaptive_ftm=`, `bdf_startup=`, `time_weight=`, `ftm_kwargs=`) were removed
on 2026-12-08 and raise a `TypeError` naming `time=`. `linsolve_kwargs` goes directly to `transient`. Other `TransientSolver` constructor settings,
such as `xs_update_at`, go in `solver_kwargs`. A misspelt keyword raises
`TypeError` before any solver is built. Full low-level telemetry remains
available as `result.raw`.
[examples/api/anl7416_8a1.py](../examples/api/anl7416_8a1.py) runs an r-z
transient with `time=TimeControl(scheme="bdf2")`
(vv/verification/code-to-code/anl7416-8a1).

The report includes a power-vs-time sparkline:

```
  initial steady state : k0 = 0.913100  (fission source normalised by k0; unperturbed -> P/P0 stays 1)
  time span            : 0 -> 0.5 s, 100 steps (backward-euler), ...
  power P/P0:
    peak      : 2.1310 at t = 0.5 s
    final     : 2.1310 at t = 0.5 s
    trace     : ▁▁▂▃▃▄▄▅▅▆▆▆▇▇▇▇████...
```

### Cartesian thermal coupling

`Model` also provides `configure_thermal`, `coupled_steady` and
`coupled_transient` (also quasi-static), with the same named thermal/feedback inputs as
[`TriReactor`](#thermal-coupling). The geometry and diffusion solver are selected
automatically; thermal coupling is diffusion only, and `method=` on
`coupled_steady`/`coupled_transient` takes `"diffusion"` alone (another
method raises `garnet.Unsupported`). The complete runnable
[Cartesian diffusion workflow](../examples/diffusion_workflow.py) shows power
edits, a material perturbation, hot equilibrium and a coupled transient.

---

## `CylindricalModel` — r-z

```python
core = (garnet.CylindricalModel(radius=60, height=120, cells=(12, 24))
        .fill(reflector)
        .add_region(fuel, r=(0, 40), z=(10, 110))
        .set_boundary(r="vacuum", z=("reflective", "vacuum")))
result = core.steady(device="auto")
```

`r` and `z` ranges select cell centres; `add_box` is an alias for `add_region`.
The r=0 symmetry axis has zero face area. `material_map` is `(nr, nz)` and flux
is `(groups, nr, 1, nz)`. Use `radial_centers` and `axial_centers` for coordinates.
`result.cell_volumes` contains full annular volumes, and
`result.power_density(total_power=...)` therefore uses full-cylinder watts.
Steady, adjoint, neutron-transient and coupled methods follow the Cartesian API.

`Model.from_grid(grid, materials, material_map, bc=..., kinetics=...,
mix_material=..., mix_weight=...)` wraps an existing structured problem and
returns `CylindricalModel` when the grid is cylindrical. The optional volume
mix blends a partner material into each cell by volume fraction, as the
solvers do (pin-resolved C5G7); `add_box` makes the cells it paints pure. On Cartesian input, trailing one-cell axes are collapsed like a
model built in 1-D or 2-D: `model.ndim` excludes them and a single `bc` spec
(the default `"vacuum"` included) leaves them reflective. An explicit per-axis
or per-face `bc` that closes a one-cell axis keeps it as a real one-cell slab.
The grid's physical extents are preserved. See the
[r-z workflow](transient_api.md#cylindrical-r-z-geometry) and
[runnable example](../examples/cylindrical_transient.py).

---

## `MeshModel` — unstructured

Runs the matrix-free finite-volume solver on an arbitrary mesh — a Gmsh `.msh`
file, or a `Mesh` assembled with `assemble_mesh` / `assemble_mesh_3d` — in 2-D or
3-D (triangles, quads, tets, hexes, prisms). Materials are assigned by physical
region rather than by box only:

```python
mm = (
    garnet.MeshModel("core.msh", scale=0.1)       # a mesh drawn in mm; or MeshModel(mesh_object)
    .fill(reflector)
    .assign(fuel, tag="fuel")                     # by Gmsh physical name (or number, tag=1)
    .assign(absorber, where=lambda c: c[2] > 100) # by a predicate on the cell centroid
    .add_box(control, x=(40, 60), y=(40, 60))     # by centroid box
    .set_boundary("vacuum")                       # one albedo on all boundary faces
)
print(mm.steady(device="auto"))
```

`assign` takes either `tag=` or `where=` (a boolean mask over cells, or a
callable receiving each cell centroid). `tag=` is a Gmsh physical group: its
number, or its `$PhysicalNames` name, which must name a group of the cells'
dimension. A cell written under several groups belongs to each
(`mesh.cell_groups`); a mesh without groups matches its per-cell tag. The
report is volume-weighted, so material fractions and the balance are correct
on non-uniform meshes. Ambiguous selectors, wrong mask shapes and assignments
selecting no cells raise `ValueError`. Paths may be strings or
`pathlib.Path`. Lengths are cm: `scale` multiplies the coordinates of a file
read from a path (`scale=0.1` for mm, `100` for m); an assembled `Mesh` keeps
its coordinates, and a `scale` other than 1 with one raises `ValueError`.
`materials`, `material_map`, `with_materials`, `steady`, `solver_kwargs`,
and the result power/material edits follow the Cartesian API.

`MeshModel` runs diffusion and SP_N/SDP_N (`method="sp1"`..`"sp7"`,
`"sdp1"`..`"sdp3"`): `steady()` (with `adjoint=True` too) and
`transient()`, quasi-static runs included, with one boundary law on every
boundary face; `stepper()`, `configure_thermal`, `coupled_steady`,
`coupled_transient`, `reactivity_worth` and a result's `effective_kinetics`
as on the other models. It has all their entry points, so
`hasattr(mm, "sph")` is true, but these raise `garnet.Unsupported` with the
registry's reason: `noise`, `state_at`, quasi-static S_N, hybrid S_N
and a per-face `set_boundary`. On a 2-D mesh, or a 3-D one of whole layers,
`steady(method="sn", transport=SN(scheme="scb"))` runs S_N on the CPU or the GPU
(`adjoint=True` and `transient` too), see
[mesh S_N](mesh_solvers.md#mesh-s_n); in 3-D also `"sn-2d1d"`. Ask the
registry instead of `hasattr`: `garnet.capability(mm, "diffusion",
"noise").supported` is `False`. The full list is the
[MeshModel table](_generated/capabilities.md#meshmodel). Face discontinuity
factors are a solver-level API on
`MeshGrid`; see [mesh_solvers.md](mesh_solvers.md).

The face flux uses normal distances from the cell centres to each face. A
lagged non-orthogonal correction, built from least-squares cell gradients,
makes the scheme consistent on skewed meshes such as general triangulations,
tetrahedra and hanging nodes. There it converges at second order, whereas the
plain two-point flux is inconsistent and does not converge (−1,800 to
−6,000 pcm on the skewed meshes measured in 2026-12). Orthogonal meshes are
unchanged. `solver_kwargs={"nonorthogonal_correction": False}` restores the
plain two-point flux; the setting reaches the adjoint and the transient too
(where the corrected operator is nonsymmetric, the adjoint solves with GMRES
even if `linear_solver="cg"` is given).

The assembler pairs non-conforming interfaces of any ratio, in 2-D and 3-D,
up to round-off in the node coordinates: two faces pair when their normals
oppose and every vertex lies within 1e-3 of the smaller face size from the
other face's line or plane. A boundary face with meshed cells behind it (an
interface the assembler could not pair, or overlapping cells) raises
`ValueError`; a closed boundary surface around an unmeshed hole gives a
`UserWarning`, since a void can be intended. See
[mesh_solvers.md](mesh_solvers.md#assembly-and-gmsh-input).

`read_gmsh(path, scale=1.0)` (and a path given to `MeshModel`) reads Gmsh MSH
2.x ASCII files with any number of element tags. The first tag, the physical
group, becomes the cell tag, and node ids need not be contiguous.
`$PhysicalNames` fills `mesh.physical_names` (`{name: (dim, tag)}`). MSH 4,
binary files, higher-order elements and pyramids are refused with a message;
export with `gmsh -format msh22`. A 2-D mesh in a coordinate plane keeps its
own two axes, unrotated: (x, y), (x, z) or (y, z). One in an oblique plane is
projected onto a fitted basis of it; `mesh.plane_frame` maps either back to
3-D. A non-planar surface mesh is refused.

---

## `HexLattice` → `TriReactor`

`HexLattice` is the geometry builder; `build()` rasterizes it once and returns a
reusable `TriReactor`. This split matters for reactor design: the same validated
mesh and material ordering can be used for diffusion/SPN/SDPN, kinetics,
SPH-corrected material replacement, thermal coupling, and GPU coupled
transients. `HexLattice.steady()` is shorthand for `build().steady()`. The
lattice keeps its last raster and drum mix, so a repeated `steady()` or a
drum-angle sweep does not rasterize again; each `build()` returns its own
copies, which may be edited freely.

Sites use axial hex coordinates `(R, C)`. Complete disks and rings do not need
to be listed manually:

```python
core = (
    garnet.HexLattice(pitch=20.0, refine=4)
    .set_disk(3, reflector)                 # background, overwritten below
    .set_disk(2, fuel)
    .set_boundary("vacuum")                 # radial core edge
    .extrude(height=200.0, nz=20, boundary="vacuum")
    .add_axial_region(axial_reflector, z=(0, 20), replace=fuel)
    .add_axial_region(axial_reflector, z=(180, 200), replace=fuel)
    .set_kinetics(Kinetics(velocities=[1e7, 3e5], beta=[0.0065], decay=[0.08]))
    .build(name="new prismatic reactor")
)

diffusion = core.steady(method="diffusion", device="gpu")
transport = core.steady(method="sp3", device="gpu")
kinetics = core.transient(t_end=1.0, dt=0.02, device="gpu")
```

`refine` sets `6·refine²` triangles per hex. `steady(method=...)` accepts
`diffusion`, `sp1/3/5/7`, `sdp1/2/3` and the [transport
methods](#transport-methods-s_n-and-hybrid-s_ndiffusion) `sn`, `hybrid-sn`
(2-D) and `sn-2d1d` (prisms); `adjoint=True` is available except for the last
two. Inactive raster padding is generated and excluded from reports
automatically.

`transient` returns the same public history/report type as `Model`, including
`steady`, `power_at`, `step_widths`, `precursors_numpy`, and `raw`. Existing
solver telemetry is forwarded. Final public flux is NumPy; use `raw.flux` for
the original device array. Timed controls, accepted-step callbacks and adaptive
BDF options are described in the [time integration guide](time_integration.md).

The compiled object exposes `grid`, `materials`, `material_map`, `active`,
`mix_material`, and `mix_weight` for advanced uses. `TriReactor(...)` can also
wrap any compatible `TriGrid` and maps, so the API is not restricted to
geometries made by `HexLattice`.

Every face that an active cell exposes takes `mask_bc` (default `"vacuum"`):
in-plane faces toward an inactive cell or off the array edge, and axial faces
toward an inactive layer. The mask needs no void border. `bc` is the lattice
law. Its z entry sets the bottom and top faces of prisms (reflective when
`bc` is omitted, `bc=None`). In-plane it can only wrap the lattice
(`"periodic"`, below): every other in-plane face is an exposed face and takes
`mask_bc`, so a non-periodic in-plane entry of `bc` that differs from
`mask_bc` raises `ValueError` instead of being ignored. Give the z faces
alone as `bc=(mask_bc, mask_bc, z)` or with `set_boundary(z=...)`.
`set_boundary(spec)` sets `mask_bc` and keeps `bc`'s in-plane entries in
step with it; one law per in-plane face is refused (`garnet.Unsupported`).
On a `HexLattice`, `set_boundary(spec)` is the lattice edge and
`extrude(height, nz, boundary=...)` the axial faces, each checked when set.
The low-level triangular and hexagonal solvers called without a mask apply
`bc` to the lattice's outer in-plane edges, using the row (axis 0) and
column (axis 1) entries. Inactive cells carry no fission or scattering
source, whatever material the map assigns there, in steady and transient
solves alike.

A periodic lattice (`bc="periodic"`) wraps the array into a torus: the down
triangles of row 0 meet the up triangles of the last row, column 0 meets the
last column, and on prisms the bottom layer meets the top one. The wrap faces
are ordinary interior faces, so a homogeneous periodic lattice gives k_inf
exactly. Each axis wraps on its own: `bc=("periodic", "periodic", "vacuum")`
wraps in-plane only, and `set_boundary(z="periodic")` axially only. Both faces
of a wrapped axis must be periodic, and the core edge (`mask_bc`) still applies
to a cell that faces an inactive one across the wrap.

- **Methods:** `diffusion`, `sp1/3/5/7`, `sdp1/2/3` and `sn` (the triangular
  S_N engine, CPU with `engine="lu"`). S_N wraps the two in-plane directions
  together, so it needs both periodic. Diffusion and SP_N/SDP_N transients
  wrap too, and `reactivity_worth` and `effective_kinetics` work on a
  periodic lattice.
- **Refused:** `hybrid-sn`, `sn-2d1d` and the quasi-static transient refuse a
  periodic lattice (`ValueError`), and so do the partial-current and
  boundary-leakage helpers used for SPH-DF and boundary discontinuity factors;
  the default `sph()` of a periodic lattice is therefore plain SPH.

`garnet.pin_power.reconstruct_pin_powers` and `sample_power_shape` accept a
3-D prismatic flux with `layer=`: `None` returns one in-plane shape per axial
layer (trailing `nz` axis), an integer selects one layer, and `"integrate"`
sums the layers.

### SPH-corrected constants

SPH generation remains an explicit reference/coarse calculation, but applying
the resulting constants no longer requires rebuilding geometry:

```python
sph_model = core.with_materials(sph_result.corrected_materials,
                                name="SPH-corrected core")
sph_solution = sph_model.steady(device="gpu")
```

The replacement list preserves material count/order; a partial name/index
mapping is also accepted. Geometry, volume mixing, kinetics, and configured
thermal data are retained. Maps are copied so edits do not affect the original.
SPH homogenization keeps `kappa_fission` and the fine materials' scattering
moments (collapsed like the P0 matrix, with the true total);
`flux_weighted_homogenize(..., transport_correction="outscatter")` (or
`"diagonal"`) returns transport-corrected constants instead, with
`D = 1/(3Σtr)` and no moments, and refuses data without a P1 moment. On a non-uniform grid, pass the same
per-cell `cell_volume` array to `flux_weighted_homogenize` and to
`region_average`, the coarse-solve region average. On r-z grids that array is
`grid.cell_volumes`. The default of 1 is correct only on a uniform grid.

The low-level `sph_correct` takes `normalization="flux-volume"` (its default;
needs `region_volume`, the third return of `flux_weighted_homogenize`) for
reflective generation geometries, or `normalization="none"` with `k_ref` for
vacuum-bounded ones. The model-level `coarse.sph(...)` chooses for you (SPH-DF
or `"none"`, see [Analysis](#analysis-on-results-and-models)). `sph_regions` restricts the correction to a subset of
regions, such as the fuel. `SphResult.converged` is `residual <= tol`,
measured at the returned factors. For transients, pass the kinetics through
`sph_kinetics(kinetics, sph_result.factors)`, which returns per-material
speeds `v / mu`; the user guide has a complete generation example.
`apply_sph_factors(materials, factors)` applies tabulated factors to
tabulated zone materials of another state. Per-group pin form functions
(Kumar et al. 2026) are in `garnet.pin_power`: `pin_footprints`,
`footprint_flux`, `group_form_functions` and
`reconstruct_group_form_functions`.

### Thermal coupling

Thermal data and analytic feedback can be keyed by material names instead of
internal integer indices. Inactive padding is filled automatically:

```python
core.configure_thermal(
    {
        "fuel": garnet.ThermalMaterial(0.25, sink_coeff=0.015,
                                      sink_temperature=650, heat_capacity=2.5),
        "reflector": garnet.ThermalMaterial(0.35, heat_capacity=2.0),
        "axial reflector": garnet.ThermalMaterial(0.32, heat_capacity=2.1),
    },
    total_power=2.0e6,
    feedback={
        "fuel": garnet.FeedbackSpec(reference_temperature=800,
                                    doppler=[2e-4, 0.0]),
    },
    thermal_mask_bc=0.01,
    ambient_temperature=400,
)

hot = core.coupled_steady(device="gpu")
run = core.coupled_transient(t_end=10, dt=0.05, dt_thermal=0.5,
                             device="gpu", profile=True)
# Opt-in experiment: FP32 polynomial preconditioning inside FP64 PCG.
mixed = core.coupled_transient(
    t_end=10, dt=0.05, dt_thermal=0.5, device="gpu",
    precond_degree=1, precond_dtype="float32", profile=True)
qs = core.coupled_transient(
    t_end=60, dt=0.2, dt_thermal=1.0, time=TimeControl(quasistatic=QuasiStatic(shape_dt=2.0)),
    adjoint_every=6, adjoint_residual_tol=5e-3,
    residual_tol=2e-3, fallback_residual=1e-2,
    device="gpu", state_at=control_state, profile=True)
```

`total_power` is the power in the modeled domain. For a full 3-D core this is
the core rating; for a 2-D slice it is the slice power for the modeled
thickness. Missing feedback entries mean zero feedback. An existing
`ThermalFeedback` or tabulated feedback object may be passed instead. A
`TabulatedFeedback` interpolates its temperature table linearly and
extrapolates beyond it from the end interval: `sigma_a`, `nu_sigma_f`,
`sigma_t` and `1/D` linear in √T, the group transfers linear in T. It warns
once per feedback object when a cell leaves the table, refuses an
extrapolated cross section that changes sign (a transfer is floored at
zero), checks `reference` against the nodes when built, and accepts a `chi`
table without reading it.

A `ThermalMaterial` with `sink_coeff > 0` needs a positive
`sink_temperature` (K), and a coupled transient, full or quasi-static,
needs a positive `heat_capacity` in every power-producing cell: both
defaults (0) raise `ValueError` there instead of running.

For moving controls, prebuild a small set of same-shaped `TriReactor` frames and
pass `state_at(t)` returning a cached frame. `problem_at=` remains available for
the raw two- or four-array callback used by low-level code (a fifth element is a
`bcf` field; a `garnet.ProblemState` holds the five by name).

Mixed preconditioning leaves the model state and convergence test in FP64; the
result's `mixed_precision_fallbacks` reports any automatic return to the native
FP64 preconditioner. Keep it opt-in until benchmarked on the target GPU.

Quasi-static `coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(...)))` uses those cached frames in a time-dependent IQS solve:
the adjoint-weighted population amplitude and spatial precursor inventory
advance at `dt`, while the spatial flux shape is corrected at `shape_dt`
(2.0 s when omitted here, a thermal time scale; a neutron-only quasi-static
transient takes `4 * dt`).
Physical `.power` is `.amplitude * .power_shape_factor`; the factor applies the
old/new adjoint time-importance ratio and is one for a fixed shape.
Adjoint-weighted residual thresholds can force an early correction or
full-diffusion fine-interval fallback. Its result adds shape, residual,
fallback, predictor-error, and iteration telemetry.
`adjoint_residual_tol` independently checks whether a reused adjoint still
satisfies the current transposed eigenproblem; it can trigger an early adjoint
refresh while `adjoint_every` remains the hard maximum reuse age.
Each IQS interval is iterated as a predictor–corrector (`iqs_iteration_tol`,
`iqs_max_iterations`). Set `iqs_predictor_tol=0.02`, for example, to reject and
retry an interval with half the width when the corrector's end power differs
from the accepted power by more than 2%; the maximum interval is restored
geometrically once the manoeuvre settles. See the
[transient guide](transient_api.md#thermal-coupling) for the counters.
`QuasiStatic(method="adiabatic")` selects instantaneous eigen shapes instead.

### Control drums

A hex site can instead be a **control drum** — an assembly body carrying a thin
absorber *arc* that rotates to change reactivity. `set_drum` volume-mixes the arc
into the drum cells by area fraction (so it is represented smoothly even when
thinner than a triangle, and varies continuously with rotation):

```python
lat.set_drum((0, 3), body=beryllium, absorber=b4c,
             inner_radius=12.25, outer_radius=13.25,   # the annular arc, cm from the hex centre
             arc_deg=90,                                # angular span of the arc
             angle_deg=180)                             # 0 = toward core, 180 = outward
```

`angle_deg=0` points the arc inward (inserted) and 180 points it outward
(withdrawn), so sweeping 0→180 traces the **drum-worth curve**. "Inward" means
toward the lattice origin, the centre of site `(0, 0)`; centre the core there.
Any number of drums may be placed and rotated independently. The absorber's
per-triangle area fraction is computed exactly, so the mixed absorber area
equals the analytic sector area at any `refine`. Axial regions painted over a drum site replace
the absorber blend in those layers. The report's neutron balance accounts for the mixed
absorber. This reproduces `garnet.benchmarks.hpmr_core`'s drum model
exactly; see `examples/hpmr_hexlattice.py`, which builds the full HP-MR
microreactor — 55 assemblies and 12 drums — and sweeps the worth curve.

### An empty channel (`set_cavity`)

Diffusion has no meaning in a void. A channel meshed as air needs a limited diffusion coefficient
(`axial_diffusion_limit`), whose large values cost many inner iterations. In a 3-D core the channel can
be left out instead: its walls then send neutrons to each other by free flight.

```python
core = lattice.set_site((0, 0), air).extrude(200.0, 20).set_cavity((0, 0)).build()   # a hexagon of a lattice
core.set_cavity(air)          # any TriReactor: the material that fills the channel, or a mask of its cells
core.set_cavity(None)         # meshed again
core = hpmr_core(4, layers=20)                # the 3-D HP-MR has it by default; central="air" meshes the cell
```

- **What it covers:** diffusion, SP_N and SDP_N in `steady` (also adjoint), `transient`, `stepper` and quasi-static
  runs, and coupled runs (diffusion). The flux in the channel is 0 there. S_N and 2D/1D mesh it.
- **SP_N, SDP_N:** the walls send back an isotropic distribution, as the coupled Marshak source; SP1 is diffusion.
- **Meshes:** a `MeshModel` in layers of any heights (a refined core, drums meshed along the arc) takes it in `steady` and
  `transient`; `refine` and `refine_mesh` keep it. The mesh must be orthogonal at the channel's wall.
- **What it needs:** an extruded core; a channel through all layers with one convex cross section and open (vacuum)
  ends; one weakly absorbing material, whose absorption counts on the way and whose scattering is neglected.
- **Accuracy of diffusion, HP-MR, refine 8, 40 layers, against S_N:** k +1639 pcm with the drums in and +619 with them out (meshed
  air: +1375 and +449), drum worth 8838 pcm (8964; S_N 10017), largest error of an assembly power 17 % (18 %).
- **Speed of diffusion on a GH200:** steady solves 1.8, 2.3 and 2.5 times faster at refine 4, 8 and 12 with a quarter of the inner
  iterations, transients 2.1 to 2.7 times; on the core meshed along its drums 1.4 to 2.4 times. The
  view factors and one dense matrix per group (patches of the wall squared: 480, 1920 and 4320 patches) come on top.
- **SP_N, SDP_N on a GH200:** 2.6, 3.1, 5.7 and 6.0 times faster for SP3, SP5, SDP1 and SDP2 at refine 8; against
  meshed air k is 118 to 239 pcm higher and the drum worth about 1 % lower, as in diffusion.
- **Refused:** the noise solver, SPH-DF, plane and Cartesian models.

Method: `garnet/cavity.py`. Study: [`vv/studies/hpmr-central-channel`](../vv/studies/hpmr-central-channel/README.md).

### Refining part of a Cartesian model (`Model.refine`)

```python
mesh = core.refine("absorber", levels=2)                  # by material name
mesh = core.refine(lambda c: c[0] < 20 and c[1] < 20)     # by cell centre (cm)
mesh = core.refine(mask, levels=1, axial=True)            # by mask, layers split too
mesh.steady()
```

Each selected cell is split into `2**levels` x `2**levels`; neighbours are
split as needed so that cells sharing a face differ by one level at most. The
result is a `MeshModel` with the model's materials, volume mix, kinetics and
the boundary law of each side, so it solves diffusion and SP_N/SDP_N (steady, adjoint,
transient) and, in 2-D, steady S_N. `levels=0` gives the structured k, and
splitting every cell gives the finer grid's. Hanging nodes keep the scheme at
second order as long as the mesh solver's non-orthogonal correction stays on
(the default). A split cell has the composition of the whole one: for a
geometry finer than the coarse cells, paint the result (`mesh.add_box`,
`mesh.assign`). `mesh.parent` and `mesh.level` map its cells to the model's.

Triangular models do the same: `reactor.refine(where, levels)` on a
`TriReactor` (4 triangles per level, prism layers whole unless `axial=True`),
and on the lattice itself

```python
mesh = lattice.refine_mesh("drums", levels=2)      # the band the drum arcs sweep
mesh = lattice.refine_mesh("fuel", levels=1)       # or any `where` of refine()
```

where the parts take their composition from the lattice built at
`refine * 2**level`: exact drum area fractions and hexagon edges, and axial
regions at the finer layers. (`refine` is the lattice's resolution, hence the
other name.)

**Refining one region alone can move k away from the answer.** The errors of
two regions may cancel on the coarse mesh. On a 7-hexagon core with one drum,
refine 3, the drum band contributes about -600 pcm and the rest +350; with the
band split twice the +350 remains. Refine the base as well: with the band
split, k is 343, 88 and 20 pcm from the refine 24 lattice at base refine 3, 6
and 12.

### Refining the drum band (`build_mesh`)

A 1 cm absorber arc needs drum cells of about 2 cm or less before the model is
smooth in drum angle, but the rest of the core does not. `build_mesh` keeps the
raster of `build()` everywhere and splits every cell in the band the arcs sweep
into `4**levels` sub-triangles, for all rotations at once:

```python
problem = lat.build_mesh(levels=1)            # drums at refine * 2, rest at refine
result = problem.to_model().steady()          # MeshModel; mixed cells blended per cell
```

It returns a `garnet.TriMeshProblem`; `to_model()` makes it a `MeshModel`
(the low-level route is `problem.solver_materials()` and
`UnstructuredDiffusionSolver`). Its
coarse-to-fine interfaces are conservative hanging nodes. The arc stays
volume-mixed at its exact area fraction (`absorber="centroid"` paints whole
cells instead), and `levels=0` reproduces the raster solve exactly. The mesh is
2-D, vacuum-bounded and needs at least one drum. `refine_drum_band` is the
underlying function for any raster and list of drum specs
(`lat.drum_specs()`); `garnet.benchmarks.hpmr_problem(mesh="local")`
is the HP-MR case.

**Use refine ≥ 12 in the drum cells for drum-worth curves and drum
transients.** The volume-mixed arc has the exact area, but a linear mix of a
near-black absorber in the cells it cuts misses its self-shielding, and by an
amount that depends on where the arc sits in those cells. `k(θ)` therefore
ripples as the drum turns: on the 2-D HP-MR core (polar drums) the ripple,
RMS / max, is 25 / 57 pcm at refine 4, 18 / 50 at refine 6, 12 / 32 at
refine 8 and 1.8 / 4.7 pcm at refine 12 (2026-12-04). It scales with the
absorber strength. Flux-weighted mixing only halves it, so mesh refinement is
the remedy: refine ≥ 12 everywhere, or a refined drum band with
`refine * 2**levels >= 12` (refine 6 with `levels=1`, refine 4 with
`levels=2`; same drum-cell size, ripple not measured separately). Coarser drum cells put a spurious reactivity oscillation into
any transient that turns the drums.

The refined band is a mesh for one set of drum angles, and the model-level
drum workflows do not use it: `drum_worth`, `critical_angle`, `transient`
and `stepper` of a `HexLattice`/`TriReactor` run on the raster of `build()`,
so for them take refine ≥ 12 everywhere. A `MeshModel` has no `state_at`, and `build_mesh` is 2-D and vacuum-bounded. On
the band a worth curve takes one `build_mesh(...).to_model().steady()` per
angle, and a drum transient a time-dependent volume mix: the low-level
`TransientSolver` route [below](#drum-transients-with-tabulated-sph-df-on-the-drum-band-mesh)
(`SphDfTable.problem_at`), or `MeshModel.transient(at=...)` returning
`(materials, cell_material, mix_material, mix_weight)`.

### Equivalence zones and SPH-DF for drum cores

Assembly-level SPH on a vacuum-bounded drum core reproduces `k` and every
zone's rate at every drum angle with **SPH plus boundary discontinuity
factors** (`sph_bcf_correct`, Labouré et al. 2019) on the zones of
`garnet.equivalence`:

- one zone per hex site;
- every non-fuel hex on the vacuum boundary split into an inner zone and an
  outer zone, the outer one being the first row of node cells;
- each drum hex a core plus `n_sectors` ring sectors fixed in space, 4 by
  default (8 before 2026-12-29);
- each drum's outer layer kept free of absorber.

The arc moves through the sectors as the drum turns, so the zone constants
change continuously with angle. No boundary zone holds absorber, which is what
keeps SPH-DF solvable at every angle.

```python
from garnet import (SphDfNode, drum_core_zones, flux_weighted_homogenize,
                    inherit_zones, sph_bcf_correct)
from garnet.pin_power import tri_cell_centroids

node_model = lat.build()                     # or lat.build_mesh(levels=1)
zones, cells, boundary, drums = drum_core_zones(lat, node_model)     # 4 drum sectors

# Reference: a nested finer raster (refine an integer multiple), e.g. an S_N solve.
fine = lat_fine.build()
ref_zones = inherit_zones(zones, cells, tri_cell_centroids(fine.raster),
                          fine.active.shape, fine.active, fine.mix_material,
                          absorber_ids=[d["absorber_id"] for d in drums])
hm, ref_flux, ref_vol = flux_weighted_homogenize(
    ref.flux_numpy, fine.materials, fine.material_map, ref_zones.region_map,
    cell_volume=fine.grid.cell_volume, mix_material=fine.mix_material,
    mix_weight=fine.mix_weight, mix_region_map=ref_zones.mix_region_map)
# J_ref: (B, G) reference outgoing current of each boundary zone, e.g.
# garnet.equivalence.reference_boundary_currents(sn_solver, sn_result, ref_zones, boundary)

node = SphDfNode.raster(zones, boundary, node_model.grid, node_model.active,
                        node_model.mix_weight, node_model.mask_bc)
# or SphDfNode.mesh(zones, boundary, problem) for a drum-band mesh
out = sph_bcf_correct(hm, ref_flux, J_ref, node, region_volume=ref_vol)
# out.corrected_materials, out.factors (SPH), out.bcf (boundary factors per zone, group)
```

- **Factors between zones.** `SphDfNode.raster(..., interfaces=pairs)` and
  `sph_bcf_correct(..., reference_interface_current=J)` add a discontinuity
  factor on the surface of each zone pair, so that the reference current
  crosses it; `zone_interfaces` lists the pairs and
  `reference_interface_currents` tallies them. Choose the pairs with care: a
  zone whose whole surface is matched gains nothing from an SPH factor, and
  the current through a surface is limited by the zone's own flux shape.
  Factors that run to their bounds mean that no solution exists, for
  example for a drum smeared over its whole hexagon.
- **Containment transfer.** `inherit_zones` gives every reference cell the zone
  of the node cell that contains it. It is exact when the reference refines
  the node mesh by an integer factor (a multiple of `2**levels` for a
  drum-band mesh).
- **Two node solvers.** `SphDfNode` wraps `TriDiffusionEigenSolver` (raster) or
  `UnstructuredDiffusionSolver` (mesh), both with per-cell boundary
  coefficients `bcf`. It returns the zone fluxes, `k` and each boundary zone's
  leakage. `UnstructuredDiffusionSolver.boundary_leakage` is the mesh tally.
- **Tables in drum angle.** Interpolate the zone constants, SPH factors,
  boundary factors and per-group form functions linearly. **Use 4 drum sectors
  and 5° tables.** Turning the HP-MR drums from 90° to 82.5°, a midpoint, then
  gives the reactivity within 17 of 577 pcm and the power within 2.7 % after
  1 s and 3.2 % after 10 s.
- **Coarser tables lose accuracy quickly.** With 15° tables the same power
  errors are 8.1 and 11.3 % with 4 sectors, 10.4 and 14.6 % with 8. One sector
  does well there but has no solution with the drums in
  ([review](qa/hpmr_modelling_review_2026-12.md)). The
  sector constants go from reflector to near-black within one sector of
  rotation.

The method, its feasibility conditions and the HP-MR measurements are in
`docs/qa/sph_audit_2026-11-13.md` §10.6 and the control-drums skill.

### Drum transients with tabulated SPH-DF on the drum-band mesh

`SphDfTable` holds SPH-DF entries at several drum angles, interpolates them
linearly, and produces the node state at any angle. `MeshGrid` lets
`TransientSolver` run on the drum-band mesh, the default node.

```python
from garnet import (MeshDiffusionEigenSolver, MeshGrid, MeshGroupOperator, SphDfTable,
                    TransientSolver)
from garnet.benchmarks.hpmr import hpmr_sphdf_geometry
from garnet.benchmarks.hpmr_thermal import hpmr_kinetics_11g

geometry_at = hpmr_sphdf_geometry(refine=4, levels=1)        # angle -> (zones, mix_weight)
table = SphDfTable.load("sphdf_tables_sec4ba_local41polar", geometry_at)   # n_sectors of the table
q = geometry_at.problem(90.0)
grid = MeshGrid(q.mesh, q.alpha_boundary)

theta = lambda t: 90.0 + 2.5 * min(t / 2.0, 1.0)             # drum angle in degrees
solver = TransientSolver(grid, table.problem_at(theta),
                         table.kinetics(hpmr_kinetics_11g(), 90.0),   # v/mu at theta0
                         group_operator=MeshGroupOperator,
                         eig_solver=MeshDiffusionEigenSolver, linear_solver="gmres")
result = solver.solve(t_end=20.0, dt=0.05, tol_step=1e-6, step_solver="monolithic")
```

Monolithic steps are about six times faster than fixed-point steps here. The
default fixed-point step (Anderson, no rebalance) stalls on a near-critical core
like the HP-MR; if you use it, take the settings of `hpmr_transient_bench`.

- **What `problem_at(t)` returns.** It may return a fifth element, `bcf` (G, *grid.shape), with the boundary coefficients (boundary discontinuity factors) at that time. `SphDfTable.problem_at` returns them with the materials and the absorber blend. This is the only route for `bcf`: `TransientSolver(..., bcf=...)` raises `garnet.Unsupported`, and so do non-unit mesh `face_df`/`boundary_df`, which the step operators do not carry.
- **GMRES on hanging-node meshes.** The mesh operator applies the non-orthogonal correction implicitly. On a mesh with hanging nodes it is not symmetric: use `linear_solver="gmres"`. Monolithic steps precondition with the operator's symmetric part.
- **Kinetics.** `table.kinetics` freezes the SPH speeds v/μ at one angle.
- **Quasi-static S_N reference.** `sn_effective_kinetics(forward_solver, forward, adjoint_solver, adjoint, kinetics)` gives β_eff and Λ of an S_N state, using an `adjoint=True` solve. `adiabatic_point_kinetics(k_of_angle, theta, parameters0, t_end, dt)` marches the amplitude with ρ(t) = 1 − k0/k(θ(t)).

---

## Worked example: the TWIGL benchmark (verified against literature)

The TWIGL seed–blanket benchmark (Hageman & Yasinsky, 1969) is a two-group,
80 × 80 cm quarter core with three rectangular regions — a blanket, an L-shaped
seed, and a central perturbable seed — reflective on the inner faces and
zero-flux on the outer ones. It has published values for both the **static
eigenvalue** and the **transient power**, so it verifies the whole Model API
end to end (a comparison with published deterministic solutions: verification,
not validation).

```python
import numpy as np
import garnet
from garnet import Kinetics, Material

seed_xs = dict(diffusion=1 / (3 * np.array([0.238095, 0.83333])),
               sigma_a=[0.010, 0.150], nu_sigma_f=[0.007, 0.200],
               sigma_s=[[0.0, 0.01], [0.0, 0.0]], chi=[1, 0])
blanket_xs = dict(diffusion=1 / (3 * np.array([0.25641, 0.66667])),
                  sigma_a=[0.008, 0.050], nu_sigma_f=[0.003, 0.060],
                  sigma_s=[[0.0, 0.01], [0.0, 0.0]], chi=[1, 0])

blanket = Material(name="blanket", **blanket_xs)
seed = Material(name="seed", **seed_xs)
seed_c = Material(name="seed (perturbable)", **seed_xs)   # distinct object -> its own region

model = (
    garnet.Model(size=(80, 80), cells=(40, 40))
    .fill(blanket)
    .add_box(seed, x=(0, 24), y=(24, 56)).add_box(seed, x=(24, 56), y=(0, 24))  # L-shaped seed
    .add_box(seed_c, x=(24, 56), y=(24, 56))                                    # central seed
    .set_boundary(x=("reflective", "zero-flux"), y=("reflective", "zero-flux"))
    .set_kinetics(Kinetics(velocities=[1.0e7, 2.0e5], beta=[0.0075], decay=[0.08]))
)

print("static k_eff:", model.steady(tol_k=1e-8, tol_source=1e-7).k_eff, " (published 0.91321)")

# Ramp transient: the central seed's thermal absorption falls over 0.2 s.
def ramp(t):
    f = 1.0 - 0.11667 * min(max(t, 0.0), 0.2)
    pert = Material(name="pert", **{**seed_xs, "sigma_a": [0.010, 0.150 * f]})
    return [blanket, seed, pert]

res = model.transient(t_end=0.5, dt=0.005, materials_at=ramp)
at = lambda tt: res.power[np.argmin(np.abs(res.times - tt))]
print(f"ramp P(0.1) = {at(0.1):.2f} (published 1.31),  P(0.5) = {at(0.5):.2f} (published 2.11)")
```

Result (40 × 40 cells):

| quantity | Model API | published | notes |
|---|---|---|---|
| static k_eff | 0.91310 | 0.91321 | −11 pcm; → −3 pcm at 80 × 80 (2nd-order) |
| ramp P(0.1 s) | 1.309 | 1.31 | |
| ramp P(0.5 s) | 2.110 | 2.11 | |
| step P(0.1 s) | 2.061 | 2.06 | |
| step P(0.5 s) | 2.131 | 2.13 | |

The runnable version is `examples/twigl_benchmark.py`, and
`tests/benchmarks/test_model_twigl.py` guards these numbers against the published
references. The ramp alone, with `time=TimeControl(...)`, is
[examples/api/twigl_ramp.py](../examples/api/twigl_ramp.py); it reproduces the
record vv/verification/code-to-code/twigl-langenbuch.

---

## Transient methods and mesh kinetics

`transient(method=...)` runs the kinetics with another angular method; the
default stays diffusion. The transient methods are `"diffusion"` (every
model, `MeshModel` included), the SP_N/SDP_N methods `"sp1"`–`"sp7"` and
`"sdp1"`–`"sdp3"` (`Model`, `CylindricalModel`, `TriReactor` in 2-D and on
prisms, drum volume mixes and periodic lattices included), `"sn"`
(`transport=SN(...)`; `TriReactor` and 2-D `Model`) and `"sn-2d1d"`
(`transport=SN2D1D(...)`; extruded `TriReactor` and 3-D `Model`);
`"hybrid-sn"` is steady only. Every transient method takes the same time
control: backward Euler, BDF2–BDF6, Crank-Nicolson and theta, width lists,
a graded BDF3/BDF4 start, events and adaptive BDF. What stays diffusion only:
the FTM schemes and adaptive FTM, and per-material kinetics. A spectrum per
precursor family runs in every transient method (S_N and 2D/1D since
2026-12-16); an anisotropic S_N transient needs the `levels` engine (the GPU
default, `SN(engine="levels")` on the CPU), on 2-D lattices and prisms alike
(prism S_N transients run on the GPU since 2026-12-26). The cell-by-cell
answer is in the
[capability tables](_generated/capabilities.md) (one table per model kind),
whose refusals the code raises as `garnet.Unsupported`.

`on_step(t, flux, power)` is available for every method: called once after
each accepted step, never at t = 0 or for a rejected trial, with private
copies of the scalar flux per group in the grid layout (writing to them does
not change the march). So is `initial_steady`: for a transport method a
`steady(method, keep_solver=True)` result of the same discretization, whose
eigen solver the transient takes over instead of solving its own (SP_N/SDP_N:
both operators must agree group by group on the given state; S_N and 2D/1D:
the same engine, quadrature, cross sections, axial operator). With
`TimeControl(quasistatic=QuasiStatic(...))` the flux shape may also come from
`"sp1"`–`"sp7"`, `"sdp1"`–`"sdp3"` or `"sn"` (neutron-only; with
`shape_dt == dt` IQS reproduces that method's full transient).

On a `TriReactor` the SP_N/SDP_N transients use the triangular moment stencil
of the steady `TriSP*`/`TriSDP*` solvers, and each starts from
`steady(method)`'s state bit for bit. `"sp3"` and `"sdp1"` are the U-form
SP3 and SDP1 on every model (`SP3UEigenSolver`/`TriSP3UEigenSolver`,
`SDP1UEigenSolver`/`TriSDP1UEigenSolver`, and in time
`TransientSPNSolver(order=1)`, `TransientSDPNSolver(order=1)`), the
order-1 members of the SP_N and SDP_N families. They apply the coupled
Marshak vacuum by default; `marshak_vacuum=False` (in `solver_kwargs`) gives
the per-moment vacuum term.

```python
result = core.transient(0.5, 0.01, method="sn", transport=SN(n_polar=2, n_azi=8),
                        materials_at=lambda t: {"fuel": hot_fuel} if t > 0 else {})
result.steady.method        # "sn": the transient starts from the S_N eigenstate
```

The transient of each method starts from that method's eigenstate (`k0`
equals `steady(method).k_eff`) and equals its low-level solver run by hand
(`tests/verification/test_model_transient_methods.py`).

Every method -- diffusion, SP_N/SDP_N, S_N and 2D/1D -- marches on one set
of time schemes (`garnet.timescheme`) and one driver (`garnet.time_march`:
the schedule, events, graded start and the adaptive BDF controller); each
method supplies only its step. Diffusion moved onto it on 2026-12-09,
bit-identical to its former loop, which is kept frozen as
`garnet.reference.diffusion_loop`. The FTM family (the FTM schemes and
adaptive FTM) followed on 2026-12-29, bit-identical too; with it the
within-step iteration became the transport steppers' (`step_driver="own"`
keeps the former one, and FTM on the frozen loop, for one release). Since 2026-12-11 the last three diffusion cases
on the loop's own schedule and controller are on the driver too, and the
loop's controller is retired: `step_alignment_times`, adaptive BDF with
per-material kinetics, and adaptive BDF with a coupled driver's error-state
or order hooks (`adaptive_error_state`, `adaptive_order_error_state`,
`adaptive_order_callback`), bit for bit against the frozen loop. Every
method's result carries the same per-step record (`time_scheme`,
`time_orders`, `step_widths`, the adaptive diagnostics), and the transport
solvers' `solve()` take `time=TimeControl(...)` (their loose keywords are
deprecated); see [time integration](time_integration.md). On every
method's adaptive march `on_step` sees
each accepted step once and never a rejected trial. So:
`time=TimeControl(scheme=..., weight=..., startup=...)`, `event_times` and a
list of step widths mean the same for every method. At an event BDF restarts
at order one, and Crank-Nicolson and theta re-seed their explicit half F^n
at the event's right side, for every method as for diffusion: SP_N/SDP_N
from the post-event operator applied to the moment state, S_N (2D/1D
included) without a streaming apply, per ordinate from the last step's rate
plus the jump of the local terms (the 2D/1D axial leakage among them). SP1
equals the diffusion loop's restarted CN to 1.7e-13; S_N and 2D/1D stay
second order across the event. On the exact
infinite-medium references SP1/SP3/SDP3 reproduce the diffusion transient's
errors and observed orders; SP1 equals the diffusion loop to 1e-12
(`tests/verification/test_transport_time_schemes.py`). SDP1 marches on the
same SDP_N stepper, as the order-1 SDP_N transient.

`method="sn-2d1d"` is the 2D/1D transient (`garnet.sn2d1d_stepper`): the time
term in the planar S_N equation, the axial leakage (FD diffusion/SP3 or the
nodal closures, whose drift is refitted each step) implicit in every group
solve (FGMRES with 3-D diffusion preconditioning, on the GPU too), triangular
or Cartesian planes. Against the 3-D prism S_N transient on the same mesh the
power differs by 3.7e-4 (`tests/verification/test_sn2d1d_transient.py`).
A Cartesian model's reflective x/y faces (below) carry into the transient: a
symmetry quarter marches the full model's power trace (to 1.2e-9, the
iterations' level; `tests/verification/test_model_cart2d1d_radial_bc.py`).
With moving fuel, a Cartesian model's reflective x/y faces are symmetry
planes for every method. A `precursor_flow` with a normal component through
one is refused with a `ValueError`. Build the flow with
`PrecursorFlow(..., symmetry=("x_lo", "y_lo"))` instead, which mirrors a cell
velocity on the plane (see [precursor_drift.md](precursor_drift.md#use),
"Symmetry planes").

`TimeControl(adaptive=AdaptiveBDF(...))` runs the diffusion transient's
adaptive BDF controller on the same driver: the predictor-corrector defect of
the scalar flux and precursors, rejection by restoring the saved step, and
automatic order selection. With no history (t = 0, a restart) the first step
is predicted by explicit Euler from the right-limit rates; for S_N these come
without a streaming apply, since across a material jump only the local terms
change. SP1 on this driver takes the diffusion loop's steps (same widths to
1e-9, same rejections and orders). A trial step whose within-step fixed
point (or implicit feedback) does not converge, `garnet.transient.StepNotConverged`,
is restored like a rejection, recorded with an infinite error and retried at
half the width; the run stops only at `min_dt` or after `max_rejections`.
Adaptive control does not combine with a graded start. Adaptive FTM and the
FTM schemes are diffusion only.

`transient(..., time=TimeControl(quasistatic=QuasiStatic(shape_dt=...)))`
runs the neutron transient quasi-statically, with no thermal physics: point
kinetics on the fine step `dt` and the flux shape updated every `shape_dt`
(default `4 * dt`; `method="iqs"`, the predictor-corrector improved
quasi-static method, or `"adiabatic"`). Quasi-static marching is a property of
the march ([time integration](time_integration.md#quasi-static-marching));
`quasistatic=True, shape_dt=, shape_method=` are the deprecated spelling.
With `shape_dt == dt` IQS reproduces the full transient (7e-9 on the
two-group test core); at 4 dt the power error is 2e-3 against 1.1e-2 for
adiabatic (`tests/verification/test_model_quasistatic_neutron.py`). The
march takes one fixed `dt` (a list of widths is refused) and no
`event_times`. The result and its `steady` carry the method solved
(`result.method`), and it keeps the per-step record of a full transient
(`time_scheme`, `time_orders`, `step_iterations`, `step_widths`). The
shapes may also be SP_N/SDP_N (`method="sp3"`, ..., `"sdp1"` included) or S_N
(`method="sn"`): the method's own eigen solves, an adjoint-weighted
projection consistent with its operator, and an IQS corrector that is that
method's transient march started from the shape. With `shape_dt == dt` IQS
then reproduces the method's full transient (SP3 2.7e-9, SDP3 1.2e-8, S_N
5.7e-11 tri, 4.7e-10 Cartesian). The S_N weight is the angular adjoint
(the first-order weight for every material change: projection errors fall
about 4x per halving of a change of Σt or of the scattering, P1 included); `tests/verification/test_qs_shapes.py`.
Transport shapes are neutron-only for now, solve their own initial state
(no `initial_steady`), and `"sn-2d1d"` has none.

`TimeControl(scheme="bdf2", quasistatic=...)` (any BDF; `startup` too) sets the IQS
corrector march and the amplitude/precursor march, both restarted at each
shape interval. The gain is limited by IQS itself: at 4 dt the error drops
from 2.5e-3 to 1.7e-3, whereas the full transient at dt drops from 2.0e-3 to
2.2e-4. Each interval re-solves the shape from a non-stationary start, and
the corrections are interpolated linearly across it. Theta/CN (they need
F at the interval start), adaptive control and `QuasiStatic(method="adiabatic")`
(no corrector march) refuse a scheme. The coupled thermal version is
`coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(...)))`
(`quasistatic_transient()` was removed).

`MeshModel` has kinetics too: `set_kinetics(Kinetics(...))`, then
`transient(t_end, dt, materials_at=...)` with the diffusion time controls
(every scheme, width lists, events, adaptive BDF and FTM), and
`steady(adjoint=True)` (the exact transpose of the non-orthogonal operator).
Both run on the mesh transient framework's solver, whose eigenvalue equals
the forward `steady()` to 1e-10
(`tests/verification/test_model_mesh_kinetics.py`). `MeshModel.transient`
has no `kinetics` argument (the third positional argument of the other
models' `transient` is `kinetics`, here `materials_at`: pass callbacks by
keyword) and takes `materials_at` or the raw `at(t)`; `state_at`,
`initial_steady`, quasi-static marching, a non-diffusion `method` and
`transport=` raise `garnet.Unsupported`.

## Transport methods: S_N and hybrid S_N/diffusion

`steady(method="sn")` runs discrete ordinates on the model's own arrays, and
`steady(method="hybrid-sn")` runs S_N in a region and diffusion elsewhere.
Settings come only as a `garnet.SN` options object (a dict is refused):

```python
from garnet import SN
core = hpmr_core(refine=4, drums=30, data="placeholder")
fwd = core.steady("sn", transport=SN(n_polar=2, n_azi=8, scheme="scb"))
adj = core.steady("sn", adjoint=True, transport=SN(n_polar=2, n_azi=8, scheme="scb"))
hyb = core.steady("hybrid-sn", transport=SN(n_polar=2, n_azi=8),
                  transport_region=["hpmr-drum_be (placeholder)"])
fwd.sweeps                     # transport sweeps of the solve (None for hybrid/diffusion)
```

| `SN` field | Meaning | Engines |
|---|---|---|
| `n_polar`, `n_azi` | polar levels per hemisphere (2-D and prisms alike; default 3 in 2-D, 2 on prisms) and azimuths over 2π; prisms sweep both hemispheres, 2 x `n_polar` x `n_azi` directions | all |
| `scheme` | `"step"` or `"scb"` on triangles; Cartesian is diamond difference | triangular |
| `scattering_order` | Legendre order of the scattering source (true-total data with moments) | triangular, steady 2-D and prisms |
| `acceleration` | within-group: `"dsa"`, `"dsa-gmres"`, `"gmres"`, `"si"` | all |
| `outer` | fission source: `"cmfd"` or `"power"` | pure S_N |
| `engine` | `"lu"` (CPU) or `"levels"` | triangular, mesh |
| `scb_form` | `"corner"` (default, second order) or `"cell"` | triangular |
| `sweep` | `"fused"` (default on a GPU) or `"levels"`; Cartesian: `"wavefront"` (default) or `"rows"`; cost only | triangular, Cartesian |
| `cmfd_coarsening` | CMFD blocks of b x b cells: b, or `"auto"` (the default on triangles) | triangular, Cartesian |

Further CMFD settings go in `solver_kwargs`; on a mesh that includes the block size,
`solver_kwargs=dict(cmfd_cells=...)`. `cmfd_coarsening=2` runs the CMFD on blocks of b x b cells
(Cartesian) or rhombi (triangles), for the steady outers and the transient
step alike, with its own Wielandt eigensolve whatever `cmfd_eigen` says; the
same converged answer, a different convergence rate
([time integration](time_integration.md#methods-and-capabilities)). On
triangles, prisms and 2D/1D the default is `"auto"`: blocks for the steady
solve once the mesh exceeds 5000 cells. On the
triangles the deprecated `cmfd_aggregate` sets the transient step's blocks alone
(the steady CMFD stays per triangle).

What raises is decided per model and method in the [capability
tables](_generated/capabilities.md#trireactor-2d); boundary laws are never
changed behind your back. In short:

- **`"sn"` on a `TriReactor`** runs in 2-D and on prisms, forward and
  adjoint, with the volume mix. The core edge (`mask_bc`) must be vacuum,
  and the prism z faces are both vacuum or both periodic (one law per z face
  is refused); a periodic lattice wraps both in-plane directions together
  (CPU, `engine="lu"`).
- **`"sn"` on a `Model`** is 2-D only (a 3-D Model takes `"sn-2d1d"`, below),
  diamond difference, isotropic scattering, with vacuum or reflective faces,
  one per face (no zero-flux or albedo law). It has no volume mix and no
  adjoint.
- **`"hybrid-sn"` is deprecated** (2026-12-29): use `"sn"` on the whole core. On
  the HP-MR it takes as long and gives a drum worth 13 % low. It is 2-D,
  forward and steady only. On a `TriReactor` the
  transport region must stay off the core edge unless `mask_bc` is vacuum;
  on a `Model` one law applies to every face, each region is a rectangle,
  and a region on a non-vacuum domain face raises (the S_N boxes take no
  incoming flux there; reflection on the domain edge is not implemented).

`transport_region` takes material names or a bool mask. A material that
appears only through the volume mix (the polar drum absorber) fills no cell
and cannot name a region; name the drum body instead. The result equals the
hand-built engine call bit for bit
(`tests/verification/test_model_transport_api.py`).
[examples/api/sn_absorber_block.py](../examples/api/sn_absorber_block.py)
compares S_N with diffusion and SP3 on a 2-D `Model`
(vv/verification/analytic/sn-transport).

On an SP_N/SDP_N method, `transport_region` marks the cells that keep the
angular block, with diffusion elsewhere (the solvers' `hybrid_mask`):
`core.steady("sp3", transport_region=["drum body"])`.

### 2D/1D transport: `method="sn-2d1d"`

On an extruded `TriReactor` or a 3-D `Model`, `steady("sn-2d1d",
transport=SN2D1D(...))` runs planar S_N in every axial layer, an axial
diffusion or SP_N closure, and a 3-D CMFD (`TriSN2D1DSolver`,
`CartSN2D1DSolver`; equal to them bit for bit,
`tests/verification/test_model_coupling_api.py`):

```python
from garnet import SN2D1D
core3d = lattice.extrude(160.0, 32, boundary="vacuum").build()
r = core3d.steady("sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=8, scheme="scb",
                                              axial="sp3"))
```

`SN2D1D` holds the planar S_N fields of `SN` plus `axial` (`"diffusion"`,
`"sp3"`, `"sp5"`, `"sdp1"`, `"sdp2"`), `axial_discretization` (`"fd"`,
`"nodal"`) and `axial_diffusion`; CMFD and inner-iteration settings go in
`solver_kwargs`. The axial faces take the model's z law. On an extruded
`TriReactor` the radial boundary (core edge) is vacuum. On a 3-D `Model` the
x and y faces are vacuum or reflective, with at most one reflective face per
axis -- a symmetry half or quarter -- mapped one to one onto
`CartSN2D1DSolver(radial_bc=((x_lo, x_hi), (y_lo, y_hi)), axial_bc=(z_lo,
z_hi))`, steady and transient alike; the planes reflect exactly, so the
quarter of a mirror-symmetric model gives the full model's k and flux to
round-off (`tests/verification/test_model_cart2d1d_radial_bc.py`):

```python
quarter = (Model(size=(25.0, 25.0, 25.0), cells=(10, 10, 5)).fill(refl)
           .add_box(fuel, x=(0, 15), y=(0, 15), z=(0, 15))
           .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"),
                         z=("reflective", "vacuum")))
r = quarter.steady("sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=8))
```

Two reflective faces on one axis (two facing mirrors would need a
boundary-flux iteration, which the staged sweep does not do), and a
zero-flux or albedo x/y face, raise `Unsupported`; `radial_bc` is the
model's, not a `solver_kwargs` entry. So do an adjoint, a periodic lattice
and, on a Cartesian model, a non-diamond scheme or anisotropic scattering.
Anisotropic scattering (`scattering_order`) runs in the steady triangular
2D/1D solve, not in its transient. A 3-D mesh with refined planes takes the method
too ([2D/1D on refined planes](mesh_solvers.md#2d1d-on-refined-planes)).

## Analysis on results and models

| Call | Returns | Wraps |
|---|---|---|
| `model.reactivity_worth(perturbed, forward=, adjoint=, exact=False)` | `ReactivityWorth` (first-order pcm, optional exact pcm) | `perturbation.first_order_reactivity` (diffusion) |
| `result.effective_kinetics(adjoint, kinetics=None)` | `EffectiveKinetics` (beta_eff, Lambda) | `project_effective_kinetics`; triangular S_N via `sn_effective_kinetics` (both solves with `keep_solver=True`) |
| `result.pin_powers(sites, pin_centres, form, pin_kind=, layer=)` | `(power, xy)` | `pin_power.reconstruct_pin_powers` (reactors with a raster) |
| `result.basic_results(total_power=, sph=, pitch=, assemblies=, pins=)` | dictionary: k, balance, peaking, power by material, layer, assembly | `garnet.steady_view(result).basic_results`, which also writes JSON and CSV ([postprocessing](postprocessing.md)) |
| `result.to_vtk(path, fields=, groups=, total_power=)` / `result.to_pyvista(...)` | `.vtu` file / PyVista grid | `garnet.steady_view(result).to_vtk` |
| `garnet.steady_view(result).angular_moments(order=2)` | net current and second moments of an S_N or 2D/1D solve with `keep_solver=True` | [postprocessing](postprocessing.md#current-and-angular-moments-of-s_n-and-2d1d) |
| `garnet.FieldWriter("run.pvd", every=, times=, fields=)` as `on_step` | one `.vtu` per saved time and a `.pvd` index | [postprocessing](postprocessing.md#transients) |
| `garnet.transient_view(transient_result)` | history, initial and final state; JSON, CSV, VTK | `garnet.postprocess_transient` |
| `result.power_at(points, layer=)` | power density at points | `pin_power.sample_power_shape` |
| `result.homogenize(regions, transport_correction=None)` / `result.region_flux(regions)` | `Homogenized` / (R, G) | `sph.flux_weighted_homogenize` / `region_average` (active cells, true cell volumes) |
| `coarse.sph(reference, reference_regions, **opts)` | `SphResult` with `.model` corrected | SPH-DF (`sph.sph_bcf_correct`) on a 2-D `TriReactor` or `MeshModel` whose edge leaks, `sph.sph_correct` with `normalization="none"` elsewhere (below) |
| `coarse.sph(reference, reference_regions, boundary_regions=[...])` | `SphResult` with `.model`, `.bcf`, `.bcf_field` | `sph.sph_bcf_correct` (SPH-DF; 2-D `TriReactor`, `MeshModel`; diffusion or kept-solver S_N reference) |
| `model.noise(omega, source, detectors={name: Detector(where, response)}, angular="diffusion")` | `NoiseResult`, `.detectors[name]` a `DetectorReading` (value, static, relative) | `NoiseSolver`; `source` per material name or grid-shaped |
| `lattice.drum_worth(angles)` | `DrumWorth` | `set_drum_angle` + `build` + `steady`; any non-empty iterable of angles; angles restored |
| `lattice.critical_angle(bracket, target_k=1.0)` | `CriticalAngle` | Brent root of k(angle), neutronics |
| `lattice.configure_thermal(...)` then `lattice.critical_angle(..., coupled=True)` | `CriticalAngle` with `.coupled` | Brent root of the coupled k(angle) (`coupled_steady` per angle), the question of `coupling.criticality_search` |

```python
fwd, adj = core.steady(), core.steady(adjoint=True)
worth = core.reactivity_worth(core.with_materials({"fuel": hot_fuel}),
                              forward=fwd, adjoint=adj, exact=True)
ek = fwd.effective_kinetics(adj)                 # ek.beta_total, ek.generation_time
curve = lattice.drum_worth(range(0, 181, 15))     # curve.k_eff, curve.worth_pcm
```

Each call equals the low-level function on the same arrays
(`tests/verification/test_model_analysis_api.py`,
`tests/verification/test_model_analysis_extras.py`). A detector reading is
`sum response_g * delta-phi_g * V` over its cells.

Which methods each call takes is in the [capability
tables](_generated/capabilities.md) (the "analysis" rows): first-order worth
is diffusion only, effective kinetics diffusion and triangular S_N, SPH and
SPH-DF a diffusion coarse model, noise diffusion and SP3/SP5/SP7
(`angular=`); `MeshModel` has none of them.

- **Converged pairs, same options.** `reactivity_worth` and
  `effective_kinetics` need a converged forward and adjoint of this model,
  solved with the same `solver_kwargs`; anything else raises. Each result
  keeps a copy of the options it was solved with, `result.solver_kwargs`,
  and the operators of the worth, the kinetics and the SPH-DF reference
  currents are rebuilt with them (`bcf`, `df`, `adf`, `xs_update`, ...), so
  a null perturbation reads 0. An omitted adjoint is solved with the
  forward's options; the `exact=True` solve, every `drum_worth` angle and
  every `critical_angle` solve must converge too (the error names the
  angle). `noise(solver_kwargs=)` takes `dtype`, `precond_degree` and
  `marshak_vacuum` and refuses the others.
- **Noise is not a core solver.** It has no S_N, SDP_N, 2D/1D or mesh
  version, no per-material kinetics, feedback, moving fuel or adjoint, and
  `NoiseSolver.generation_time()` is not adjoint-weighted (it warns). Use
  `effective_kinetics` for the generation time.
- **Forward fluxes only.** `pin_powers`, `power_at`, `homogenize`,
  `region_flux` and `power_density` raise on an adjoint result.
- **`homogenize`** keeps the fine materials' scattering moments with the
  true total; `transport_correction="outscatter"` or `"diagonal"` returns
  transport-corrected constants instead.

**SPH on a `MeshModel`** (2-D and 3-D). `coarse = model.with_zones(zone_of_cell, reference)` makes the
coarse model, one averaged material per zone. In 3-D the default is plain SPH at the reference k; correct
the fuel only (`sph_regions=`) and use layers of 10 cm or less next to an axial reflector: on 20 cm layers
the HP-MR had no solution. SPH-DF on a core meshed along its drum arcs, 2-D:

```python
from garnet import SN, arc_drum_zones
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import DRUM_BE, PITCH, hpmr_drum_specs

p = hpmr_problem(4, drums=90.0, mesh="conforming", sectors=48, absorber_rings=2, size=1.5)
core = p.to_model()
z = arc_drum_zones(p, hpmr_drum_specs(90.0), PITCH, body=DRUM_BE, merge="rotation")
ref = core.steady("sn", transport=SN(n_polar=2, n_azi=12), keep_solver=True)
out = core.with_zones(z.regions, ref).sph(ref, z.regions, follow=z.follow, streaming=z.streaming,
                                          depth=10, tol=1e-4)
k = out.model.steady().k_eff              # the S_N k, zone rates and edge leakages
```

`follow={zone: leader}` gives an air gap the factor of the drum body beside it; `streaming={gap:
boundary zone}` makes the gap's D the unknown of the leakage behind the absorber, which fast neutrons
reach along the gap. Without it this core has no SPH-DF solution.

`coarse.sph(...)` corrects a diffusion coarse model holding one homogenized
material per region (a material that fills no active cell, such as the void
around a `HexLattice` build, keeps factor 1); a coarse model that blends a
second material into its cells (`mix_material`, drum arcs) is refused, and
so is an adjoint or unconverged reference. Without `boundary_regions` or
`normalization` it chooses:

- on a 2-D `TriReactor` or `MeshModel` whose edge leaks (vacuum or albedo),
  SPH-DF, the boundary regions being those that own an exposed face; it
  needs a diffusion reference, or an S_N one solved with `keep_solver=True`;
- everywhere else (other models, reflective or periodic lattices, an SP_N or
  SDP_N reference), plain SPH with `normalization="none"` and `k_ref` the
  reference k.

On a two-ring hex lattice with a vacuum edge the default (SPH-DF there)
reproduced the reference k to 0.0000 pcm, against −103 pcm without
correction and +237 pcm with flux-volume SPH (2026-12-16).
`normalization="flux-volume"` or `"none"` asks for plain SPH, and
`boundary_regions=[...]` for SPH-DF on those regions (not both).

`out.model` is the coarse model with the corrected materials. After SPH-DF
it also carries the boundary factors (`out.bcf_field`), which every
diffusion solve of it applies (steady, transient, stepper, quasi-static,
coupled; `with_materials` keeps them), so `out.model.steady()` reproduces
the reference k alone; `solver_kwargs={"bcf": None}` solves without them,
and `out.solver_kwargs` says what was applied (`{"bcf": out.bcf_field}`,
or `{}` after plain SPH). A corrected model refuses a non-diffusion
`steady`, `transient` or `stepper` (its materials are diffusion's SPH
transform), refuses `noise()` after SPH-DF, and cannot be SPH-corrected
again. Factors that miss the tolerance give a `RuntimeWarning` and
`out.converged == False`; `out.model` then raises, and `out.best_model`
holds the best factors found, for diagnosis.

## Coupling hosts: steppers, preCICE, MOOSE

`model.stepper(t_end, dt, materials_at=..., method=...)` is `transient()` as
a checkpointable, step-wise solver for every transient method (diffusion,
SP_N/SDP_N with `sdp1`, S_N, `sn-2d1d`; not `hybrid-sn`): `advance(width)`, `save_state()` /
`restore_state()`, `state_to_bytes()` / `state_from_bytes()` (a restart into
a fresh stepper), `restart()` before the step leaving a discontinuity,
`result()`. Every stepper takes the schemes of `time=TimeControl(...)` and
a new width at any `advance` under every scheme (a host's cut-back or a
remainder sub-step), adaptive BDF (`advance(width)` is then a coupling
window, the controller's steps inside it, the BDF history restarted at each
window start) and `initial_steady` (checked as for `transient()`). A graded
start is refused: the host chooses the widths. With `with_inputs=True`,
`materials_at(t, inputs)` sees the coupled fields set by `set_input`.

The stepper contract is written down as `typing.Protocol` classes in
`garnet.protocols` (`TransientStepper`, `CheckpointableStepper`,
`ExactTargetStepper`, `CoupledStepper`, `OnStep`; the same names are
exported from `garnet`), checked over every stepper by
`tests/verification/test_stepper_protocols.py`. The SP_N/SDP_N, S_N and
2D/1D steppers also take `advance(dt, to=t)`, which ends the step at `t`
exactly; `garnet.takes_exact_target(stepper)` says whether a stepper does.
The diffusion stepper and an adaptive transport stepper (an
`AdaptiveWindowStepper`, whose `exact_targets` is `False`) take
`advance(width)` only.

A checkpoint is self-contained (2026-12-10): besides the march state it holds
what `initialize()` derived and every step uses -- `k0`, the t = 0 eigenvalue
the fission source is divided by, the coarse adjoint, the adaptive width
limits -- so it restores onto a fresh stepper of the same problem initialized
from other inputs (a disk restart whose replacement started at another
temperature) and continues the saved march exactly. `state_to_bytes()`
writes a header, the checkpoint format and a problem fingerprint (stepper,
solver and order, grid, groups, precursor families, time scheme, adaptive
or not, CPU or GPU); `state_from_bytes()` refuses another format or a
mismatched fingerprint, naming the field. What the fingerprint cannot see
stays the caller's: the same materials and kinetics data, the same solver
options, the same GARNET version. A CPU checkpoint does not restore on the
GPU or the reverse (refused). The t = 0 steady result in
`result().steady` is the replacement's own. `model.precice_participant(participant,
stepper, mesh=..., reads=...)` and `model.moose_app(stepper, ...)` wrap it
for preCICE and MOOSE on the model's active cells (`model.field_map()`).
See [coupling.md](coupling.md), section 8.

## Refusals: `garnet.Unsupported`

A combination the code does not run raises `garnet.Unsupported`. Its
meaning is `NotImplementedError`, its base
class. It is also a `ValueError` and a `TypeError`, for compatibility only:
several refusals raised one of those before they went through the registry,
and `except ValueError` or `pytest.raises(TypeError)` keep catching them.
Refusals of boundary or option combinations outside the registry (a
periodic lattice for `hybrid-sn`, a non-vacuum core edge for triangular
S_N, a zero-flux or albedo face for Cartesian S_N, a zero-flux or albedo
x/y face or two facing reflective x/y faces for Cartesian 2D/1D, a non-diffusion solve of an SPH-corrected model) raise
`Unsupported` too. Invalid input (an unknown method name, a malformed
boundary spec, a wrong array shape) stays a plain `ValueError` or
`TypeError`; `except ValueError` catches those and `Unsupported` alike.

What runs is declared in one registry, `garnet.capabilities`: a cell per
model kind (`Model-2d` for 1-D and 2-D, `Model-3d`, `CylindricalModel`,
`TriReactor-2d`, `TriReactor-3d` with their `HexLattice`, `MeshModel`),
method (`diffusion`, `sp1`–`sp7`, `sdp1`–`sdp3`, `sn`, `sn-2d1d`,
`hybrid-sn`) and feature (steady and adjoint solves, boundaries, volume
mix, transient time control, steppers, quasi-static, thermal coupling,
analysis, GPU), with a status `"yes"`, `"no"` or `"partial"` (a restricted
form runs) and, for the others, the reason. The model API refuses through
it, so the message of a cell refusal is the registry's reason with a
pointer into these docs, and `refusal.cell` is the cell (`None` for an
option combination outside the registry, which raises `Unsupported` with
its own message).

```python
import garnet
from garnet.capabilities import require

model = garnet.Model(size=(100, 100), cells=(20, 20)).fill(fuel)
cell = garnet.capability(model, "sp3", "coupled_steady")
cell.status, cell.reason      # "no", "thermal coupling (...) is diffusion only: method='diffusion'"
require(model, "diffusion", "coupled_steady")    # returns the cell; raises on "no"
try:
    model.coupled_steady(method="sp3")
except garnet.Unsupported as refusal:
    print(refusal.cell.feature, refusal)          # coupled_steady, the reason and a docs pointer
```

`garnet.capability(model, method, feature)` takes a model (or a kind name)
and returns the cell (`status`, `reason`, `docs`, `supported`);
`garnet.capabilities.require` raises `Unsupported` on a `"no"` cell and
returns the cell otherwise. Ask the registry rather than `hasattr`:
`MeshModel`, for one, has the `sph` and `noise` entry points of the other
models, and they raise. The
[capability tables](_generated/capabilities.md) are generated from the
registry by `tools/capability_tables.py` (one table per model kind, the
reasons as notes, and what the matrix test runs per feature), and
`tests/verification/test_capability_matrix.py` runs a small case of every
CPU cell: each `"yes"` cell must run and each `"no"` cell must raise
`Unsupported` with its reason. GPU cells are marked for confirmation on the
GPU run after 2026-12-26.

## Reference

- The builders, `TriReactor`, and `ReactorResult` live in `garnet/model.py`.
- The [API audit](api_audit.md) records the reviewed workflows, changes,
  regression checks and remaining limitations.
- SPH generation on equivalence zones (the drum-core SPH-DF above) and
  unusual solver formulations still use the low-level solver functions;
  `coarse.sph(...)` covers a coarse model with one material per region.
  A corrected material list returns to the public API via
  `TriReactor.with_materials(...)`; custom preconditioners enter through
  `steady(solver_kwargs=...)` or the transient solver controls.
- `examples/custom_tri_reactor.py` is a complete non-benchmark 3-D design,
  including named thermal data and a coupled transient.
- TWIGL: R. A. Hageman & J. B. Yasinsky, "Comparison of alternating-direction
  time-differencing methods … ", *Nucl. Sci. Eng.* (1969); cross sections here
  match the FEMFFUSION `2D_TWIGL` example.
