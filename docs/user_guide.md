# GARNET user guide

GARNET is a finite-volume multigroup reactor solver designed for fast,
device-resident calculations on structured grids. Its main application is a
homogenized full-core model on a body-fitted triangular grid, including
SPH-corrected diffusion, delayed-neutron transients, heat conduction, and
temperature feedback. The same calculation runs through NumPy on a CPU or
CuPy on an NVIDIA GPU.

This guide describes the public, human-oriented Python API. For the complete
builder reference and a validated TWIGL example, see
[model_api.md](model_api.md). For coupling internals and external thermal-code
integration, see [coupling.md](coupling.md).

The [transient and r-z guide](transient_api.md) covers the model workflow,
progress callbacks, shared transient results, and full cylindrical models with
physical annular volumes. [Time integration](time_integration.md) covers the
schemes, events, adaptive control, steppers, checkpoints and quasi-static
marching for every method.

## Main capabilities

| Capability | Public entry point | Current scope |
|---|---|---|
| Hexagonal/prismatic full-core models | `HexLattice.build()` → `TriReactor` | 2-D triangular and extruded 3-D triangular-prism grids |
| Cartesian models | `Model` | 1-D, 2-D, or 3-D structured grids |
| Cylindrical r-z models | `CylindricalModel` | Full body of revolution with annular cell volumes |
| General meshes | `MeshModel` | Gmsh or assembled 2-D/3-D finite-volume meshes; diffusion, SP_N/SDP_N; steady S_N in 2-D |
| Criticality | `steady(method=...)` | Diffusion; SP1/3/5/7 and SDP1/2/3 on every structured model (Cartesian, r-z, tri-grid); S_N (`"sn"`) on a `TriReactor` or a 2-D `Model`; 2D/1D transport (`"sn-2d1d"`) on an extruded `TriReactor` or a 3-D `Model`; hybrid S_N/diffusion (`"hybrid-sn"`) in 2-D; diffusion on unstructured meshes |
| Importance | `steady(adjoint=True)` | Diffusion, SP_N/SDP_N, triangular S_N |
| Neutron kinetics | `transient(method=...)` | Diffusion, SP_N/SDP_N, S_N and 2D/1D with delayed-neutron families; every scheme, width lists, events and adaptive BDF; FTM schemes for diffusion |
| Quasi-static kinetics | `transient(time=TimeControl(quasistatic=QuasiStatic(...)))` | IQS or adiabatic shapes from diffusion, SP_N/SDP_N or S_N |
| Coupling-host steppers | `stepper(method=...)` | Every transient method, checkpointable, for preCICE and MOOSE |
| SPH | `sph()`, `with_materials()` | SPH and SPH-DF of a diffusion coarse model; full lists or partial name/index mappings |
| Analysis | `model.reactivity_worth()`, `model.noise()`, `result.effective_kinetics()`, `result.pin_powers()` | Worth by diffusion; noise by diffusion or SP3/5/7; effective kinetics by diffusion or triangular S_N; see the [capability tables](_generated/capabilities.md) |
| Postprocessing | `result.basic_results()`, `result.to_vtk()`, `garnet.steady_view()`, `garnet.transient_view()`, `garnet.FieldWriter` | Steady results and transients of every method: tables (JSON, CSV) and VTK files for ParaView and PyVista; see [postprocessing](postprocessing.md) |
| Thermal feedback | `configure_thermal()` | Material conductivity, heat capacity, sinks, Doppler and density feedback |
| Coupled calculations | `coupled_steady()`, `coupled_transient()` (also quasi-static) | Cartesian, r-z and triangular diffusion/conduction coupling (`method="diffusion"`); transport methods couple through `stepper()` |
| Moving controls | `state_at(t)` | Cached same-shaped reactor states, including rotating drum frames |
| CPU/GPU portability | `device="auto"` | NumPy CPU fallback or CuPy/CUDA GPU execution |

Which method runs which feature on which model is recorded in one place, the
capability registry (`garnet/capabilities.py`), whose tables are generated
into [docs/_generated/capabilities.md](_generated/capabilities.md) and checked
against the code cell by cell by `tests/verification/test_capability_matrix.py`.
A combination the registry marks "no" raises `garnet.Unsupported` (a
`NotImplementedError`, also a `ValueError` and a `TypeError`) whose message
is the registry's reason; `garnet.capability(model, method, feature)` returns
the cell without running anything (see
[refusals](model_api.md#refusals-garnetunsupported) in the model reference).

Most solvers have a model-level entry; the [low-level solvers](#low-level-solvers)
remain for research options and custom drivers.

## Which model builder should I use?

For a new hexagonal or prismatic reactor design, start with `HexLattice` and
compile it to a `TriReactor`. This is the most complete user path and the one
intended for SPH-corrected coupled transients.

| Design | Builder | Use it when |
|---|---|---|
| Hexagonal assembly lattice or microreactor | `HexLattice` | The design maps naturally to hex sites and triangular cells |
| Rectangular benchmark or Cartesian core | `Model` | Regions can be painted as axis-aligned boxes |
| Cylindrical reactor | `CylindricalModel` | Regions are specified by radius and axial height |
| Existing CAD-derived/Gmsh mesh | `MeshModel` | An unstructured diffusion or SP_N/SDP_N calculation (steady, adjoint or neutron transient), or 2-D steady S_N, is required |
| Custom discretization or research method | Solver classes | You need direct access to operators, arrays, or an experimental method |

GARNET is mainly a homogenized diffusion-family solver, with S_N and 2D/1D
transport on the same structured and triangular grids; it is not a general
CAD system. A design should be represented by macroscopic cross sections over
cells or assemblies. The tri-grid is especially suitable for hexagonal cores,
control drums, and axially extruded prismatic regions.

## Installation and device selection

From a checkout:

```bash
pip install -e .             # NumPy/SciPy CPU installation
pip install -e .[cuda12]     # add CuPy for a CUDA 12.x runtime
```

Every public solve accepts `device="cpu"`, `"gpu"`, or `"auto"`. Use `auto` in
portable scripts; it chooses CUDA when CuPy and a working GPU are available.
Requesting `gpu` explicitly is useful in production because a missing CUDA
installation then fails instead of silently running on the CPU.

```python
solution = core.steady(device="auto")
print(solution.device)
```

For a hosted GPU check, run
[`colab_coupled_transient_gpu_latest.ipynb`](../notebooks/colab_coupled_transient_gpu_latest.ipynb).
It exercises the current tri-grid API, steady solve, transient, coupled
transient, thermal subcycling, profiler counters, and an optional one-minute
3-D HP-MR workload. The proposed acceleration path for that long calculation
is documented in [quasistatic_acceleration_plan.md](quasistatic_acceleration_plan.md).

## 1. Define homogenized materials

All builders use `Material`. Lengths are in centimetres, macroscopic cross
sections are in cm⁻¹, and diffusion coefficients are in centimetres. Energy
groups are ordered fast to thermal.

```python
import garnet

fuel = garnet.Material(
    name="fuel",
    diffusion=[1.25, 0.35],
    sigma_a=[0.012, 0.120],
    nu_sigma_f=[0.0085, 0.185],
    sigma_s=[
        [0.0, 0.026],   # from fast to [fast, thermal]
        [0.0, 0.0],     # from thermal to [fast, thermal]
    ],
    chi=[1.0, 0.0],
)

reflector = garnet.Material(
    name="reflector",
    diffusion=[1.15, 0.25],
    sigma_a=[0.001, 0.020],
    nu_sigma_f=[0.0, 0.0],
    sigma_s=[[0.0, 0.035], [0.0, 0.0]],
)

absorber = garnet.Material(
    name="absorber",
    diffusion=[0.50, 0.12],
    sigma_a=[0.040, 0.80],
    nu_sigma_f=[0.0, 0.0],
    sigma_s=[[0.0, 0.010], [0.0, 0.0]],
)
```

`sigma_s[g_from][g_to]` is the scattering convention. `chi` defaults to all
prompt fission neutrons in group zero. `total` is needed by transport-corrected
SPN/SDPN formulations. Optional `kappa_fission` values are the groupwise
energy-release cross sections κΣf used to shape thermal power, not κ alone.
They are retained through SPH scaling. If every material omits them, power
shaping falls back to `nu_sigma_f` and the requested `total_power` still fixes
the absolute normalization. Give them to every fissile material or to none:
the two cross sections have different units, so a mixture raises an error.

Library data that carry the true total and Legendre scattering moments (P1
and higher) are not diffusion data as stored. `garnet.griffin_xs.prepare_material`
makes them so: net absorption first (total minus the P0 out-scatter sum,
which keeps the Be (n,2n) gain the library absorption loses), then the
out-scatter transport correction (transport-corrected total,
D = 1/(3 Σtr), no moments). Since 2026-12-16 the HP-MR builders
(`hpmr_materials_builtin`, `hpmr_endfb8_materials`, `hpmr_endfb8_builtin`) and
`griffin_xs.volume_homogenize` hand out prepared data by default. The raw
library data stay available on request: `transport_correction=None,
absorption="library"` (for an anisotropic S_N solve, `transport_correction=None`
with the default net absorption). On the refine-3 2-D HP-MR core (former geometry, diffusion,
polar absorber) the preparation moved k from 1.088620 to 1.066088 with the
drums in and from 1.150950 to 1.145856 with them out, and the drum worth from
4975 to 6530 pcm, against 8548 pcm from a pin-resolved anisotropic S_N
reference.

Give thermally coupled materials unique, non-empty names. Name-keyed thermal
and feedback dictionaries avoid exposing the integer material ordering.

For a variation on an existing material, use
`hot_fuel = fuel.replace(sigma_a=fuel.sigma_a * 1.01)`. This validates and copies
the constants while retaining scattering, spectra and energy-release data.
`core.with_materials({"fuel": hot_fuel})` returns a separate model on the same
geometry. `Model`, `CylindricalModel`, `MeshModel` and `TriReactor` support this partial name/index mapping as well
as a complete ordered list.

## 2. Build a 2-D or 3-D tri-grid reactor

Hex sites use axial `(R, C)` coordinates. Paint broad regions first: later
calls overwrite earlier ones.

```python
axial_reflector = garnet.Material(
    name="axial reflector",
    diffusion=[1.10, 0.23],
    sigma_a=[0.0015, 0.023],
    nu_sigma_f=[0.0, 0.0],
    sigma_s=[[0.0, 0.033], [0.0, 0.0]],
)

core = (
    garnet.HexLattice(pitch=18.0, refine=3)
    .set_disk(2, reflector)                  # 19-site background
    .set_disk(1, fuel)                       # central seven sites
    .set_site((0, 0), fuel)                  # individual override
    .set_boundary("vacuum")                 # radial edge
    .extrude(height=100.0, nz=10, boundary="vacuum")
    .add_axial_region(axial_reflector, z=(0.0, 10.0), replace=fuel)
    .add_axial_region(axial_reflector, z=(90.0, 100.0), replace=fuel)
    .set_kinetics(
        velocities=[1.0e7, 3.0e5],
        beta=[0.0065],
        decay=[0.08],
    )
    .build(name="demonstration prismatic core")
)
```

The main geometry operations are:

| Operation | Meaning |
|---|---|
| `set_site((R, C), material)` | Paint one assembly site |
| `set_sites(sites, material)` | Paint several sites |
| `set_ring(radius, material)` | Paint the `6 × radius` sites on one ring |
| `set_disk(radius, material)` | Paint all sites through a ring |
| `set_boundary(spec)` | Set the outer radial neutronic boundary |
| `extrude(height, nz, boundary=...)` | Turn the 2-D mesh into `nz` prism layers |
| `add_axial_region(material, z=(lo, hi), replace=...)` | Override selected layers |
| `set_drum(...)` | Add a rotating annular absorber arc |
| `build_mesh(levels=...)` | 2-D unstructured mesh with the drum band refined `4**levels` times (`TriMeshProblem`) |
| `build(name=...)` | Rasterize once and return a reusable reactor |

Each hex contains `6 × refine²` triangles. Increase `refine` until important
integral results and control worths are insensitive to further refinement.
Choose axial layer boundaries that coincide with physical interfaces when
exact region heights matter; axial painting selects cells by their centres.

`core` is a `TriReactor`. Its `grid`, `materials`, `material_map`, `active`,
`mix_material`, and `mix_weight` remain accessible when an advanced workflow
needs the compiled arrays.

### Control drums

An absorber drum is represented as a volume-mixed annular arc, so a thin arc
can move smoothly across triangular cells:

```python
lattice = garnet.HexLattice(pitch=30.0, refine=4)
lattice.set_disk(2, reflector)
lattice.set_drum(
    (0, 2),
    body=reflector,
    absorber=absorber,
    inner_radius=12.25,
    outer_radius=13.25,
    arc_deg=90.0,
    angle_deg=180.0,
)
lattice.set_drum_angle((0, 2), 90.0)
drum_state = lattice.build()
```

An angle of 0° points the absorber toward the core centre, taken as the lattice
origin (site `(0, 0)`); 180° points it outward. For drum cells finer than the
rest of the core, `lattice.build_mesh(levels=1)` refines only the band the arcs
sweep. For assembly-level SPH of a drum core (zones, SPH with boundary
discontinuity factors, tables in drum angle) see `garnet.equivalence` and the
model API guide. The absorber area fraction of
each triangle is computed exactly.

**Method for drum worths.** What limits diffusion and SP_N here is first of all the mesh.
3-D HP-MR, drums in to drums out, 11 groups, published geometry with its axial
diffusion limits, refine 4 with 20 layers (2026-12-31):

| Method | Standard mesh | Drums meshed along the arc |
|---|---|---|
| 2D/1D (reference) | 10064 pcm | 9993 pcm |
| diffusion | 8441 pcm | 9813 pcm |
| SP3 | 8106 pcm | 9459 pcm (48 sectors) |

On the standard mesh they are 7 to 19 % low at refine 4 to 16, without converging,
because their B4C cells hide the absorber. Along the arc diffusion is 2 % low and SP3 5 %,
and from 90 to 91 degrees diffusion gives 100 pcm and 2D/1D 99. So take
`hpmr_core(..., mesh="conforming")` for drum worths with diffusion or SP_N, S_N or 2D/1D on
either mesh, or diffusion with SPH factors where they exist (2-D). With the drums in,
diffusion on the standard mesh also gives the assemblies beside them up to 20 % too much
power; along the arc this has not been compared yet. Without the axial limits the worth of
plain diffusion comes close by a cancellation of errors: its k is then 3400 pcm low.

**Mesh for worth curves, small rotations and drum transients: mesh the drums along
the arc.** On the standard mesh a cell that the arc cuts holds an even mix of absorber
and drum body. A little B4C spread over a cell absorbs too much; in diffusion a cell full
of B4C absorbs too little, because its tiny D hides it. Both errors change as the drum
turns, so `k` ripples with the angle. Largest deviation from a smooth curve between 88 and
95 degrees, 2-D HP-MR, 11 groups (2026-12-31):

| Mesh | Diffusion | S_N |
|---|---|---|
| standard, refine 4 / 6 / 8 / 12 | 467 / 228 / 272 / 201 pcm | - / - / 54 / 40 pcm |
| along the arc, 96 sectors, between sector lines | 16 pcm | 21 pcm |

A finer standard mesh does not cure it. (The 57 to 4.7 pcm quoted here before were for two
groups in steps of 15 degrees.) The slope is about 75 pcm per degree.

```python
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr_thermal import hpmr_drum_ramp, hpmr_drum_worth

core = hpmr_problem(4, drums=90.0, mesh="conforming", sectors=96, absorber_rings=3)   # layers=20: 3-D
worth = hpmr_drum_worth(90.0, [90.5, 91.0, 92.0], core=core, method="diffusion")
ramp = hpmr_drum_ramp(core, angle_from=90.0, angle_to=91.0, t_start=1.0, t_ramp=4.0, n_angles=41)
result = core.to_model().transient(20.0, 0.05, at=ramp)
```

`hpmr_drum_ramp` moves in `n_angles` steps: take them small against the reactivity that matters.
For another hexagonal core, build the mesh with `garnet.drum_mesh.conform_drums` and give it
the materials of `correct_absorber`. `drum_worth`, `critical_angle` and `state_at` of a
`HexLattice` run on the standard mesh and carry its ripple, as does
`lattice.build_mesh(levels=...)`. Comparing methods or time steps on one standard
mesh stays valid, because they share the error.

## 3. Run steady and adjoint calculations

```python
diffusion = core.steady(
    method="diffusion",
    device="auto",
    tol_k=1e-8,
    tol_source=1e-7,
)
print(diffusion)

importance = core.steady(method="diffusion", adjoint=True)
sp3 = core.steady(method="sp3", device="gpu")
sn = core.steady(method="sn", transport=garnet.SN(n_polar=2, n_azi=12))
```

The defaults (`tol_k=1e-7`, `tol_source=1e-6`) leave k within about 0.1 pcm of the converged value.

On a `TriReactor`, `method` can be `diffusion`, `sp1`, `sp3`, `sp5`, `sp7`,
`sdp1`, `sdp2`, `sdp3`, `sn` (discrete ordinates, settings in
`transport=garnet.SN(...)`), `sn-2d1d` (extruded reactors) or `hybrid-sn`
(S_N in a `transport_region`, 2-D). The solve is `steady()` on every model
class (`run()` was removed). A method a model does not support raises
`garnet.Unsupported` naming the reason; the
[capability tables](_generated/capabilities.md) list them.

Diffusion, SP_N and SDP_N shift the eigenvalue iteration by themselves where the cross
sections have upscatter, as the 11-group HP-MR data do: about 10 outer iterations for 100 to
300, and 5 to 6 times faster on a GPU at refine 8. The shift needs more memory; on a GPU it
is cut to what is free. `eigen=garnet.EigenControl(shift=None)` turns it off, and other
fields set the Anderson depth, the CMFD and single precision
([model reference](model_api.md#running)). `result.wielandt_shift` tells what ran.

Without the shift, the adjoint uses plain power iteration, and its tolerances are scaled by
`1 − ρ̂` (the estimated dominance ratio) so that they bound the error rather
than the last step. It then takes more outer iterations than the
Anderson-accelerated forward solve. Every SP_N/SDP_N solve applies the coupled
Marshak vacuum condition by default, on Cartesian, r-z and triangular grids
(`"sp3"` and `"sdp1"` are the unified U-form solvers since 2026-12-15). See the
[model reference](model_api.md#running) for solver defaults and the
pre-2026-10-29 options.

The returned `ReactorResult` is deliberately ordinary Python/NumPy data:

```python
diffusion.k_eff
diffusion.reactivity_pcm
diffusion.flux                 # NumPy array, group first
diffusion.leakage_fraction
diffusion.absorbed_fraction
diffusion.raw                  # underlying solver result, when needed
```

Printing it gives convergence, neutron balance, leakage, flux peaking, and
volume/fission shares by material. Inactive raster padding and volume-mixed
drum absorber are accounted for in those diagnostics.

## 4. Apply SPH-corrected cross sections

SPH-factor generation is an explicit reference/coarse calculation because the
reference solution and region collapse are problem-specific. Through the
model API the coarse model holds one homogenized material per region, and
`coarse.sph(reference, reference_regions)` corrects it against a converged
forward reference result:

```python
out = coarse.sph(reference, reference_regions)   # reference: a ReactorResult
corrected = out.model            # the coarse model with corrected materials
k = corrected.steady().k_eff     # reproduces the reference k
```

With neither `boundary_regions` nor `normalization` given, `sph()` chooses
the correction (2026-12-16):

- on a 2-D `TriReactor` whose edge leaks (vacuum or albedo), SPH-DF (SPH
  with boundary discontinuity factors, Laboure et al. 2019) on the regions
  that own an exposed face. It reproduces `k`, the region rates and the
  boundary leakages. The reference must be a diffusion result or an S_N one
  solved with `keep_solver=True`;
- everywhere else, plain SPH with `normalization="none"` and `k_ref` the
  reference `k`.

On a 2-ring hex lattice with a vacuum edge, no correction missed `k` by
-103 pcm, the former flux-volume default by +237 pcm, and SPH-DF by
0.0000 pcm. `normalization="flux-volume"` or `"none"` asks for plain SPH,
`boundary_regions=[...]` for SPH-DF on those regions. After SPH-DF,
`out.model` carries the boundary factors (`out.bcf_field`): its steady
solves, transients, steppers, quasi-static and coupled runs apply them
unless given their own `bcf` (`out.solver_kwargs` says what was applied). The
corrections are those of the diffusion equation, so `sph()` solves the coarse
model by diffusion only, and `out.model` refuses any other method (and its
`noise()` after SPH-DF) with `garnet.Unsupported`. Factors that miss the
tolerance give a `RuntimeWarning`, and `out.model` then raises;
`out.best_model` holds the best factors for diagnosis. A coarse model that
blends a second material into its cells (drum arcs) is refused.

The low-level functions do the same steps by hand. The coarse mesh may be a
node mesh with its own region map and cell volumes:

```python
from garnet import (flux_weighted_homogenize, region_average, sph_correct,
                    sph_kinetics)

# reference: any fine-mesh eigen-solution with a physical scalar flux
hmats, rflux, rvol = flux_weighted_homogenize(
    ref.flux_numpy, materials, material_map, region_map, cell_volume=dV)

def coarse_solve(region_materials):
    r = DiffusionEigenSolver(coarse_grid, region_materials,
                             material_map=coarse_region_map, bc=bc).solve()
    return (region_average(r.flux_numpy, coarse_region_map,
                           cell_volume=coarse_dV), r.k_eff)

# vacuum-bounded reference (full core): fixed k, no normalization, fuel only
sph_result = sph_correct(hmats, coarse_region_map, rflux, coarse_solve,
                         normalization="none", k_ref=ref.k_eff,
                         sph_regions=[m.is_fissile for m in hmats])
# reflective assembly or colorset: per-group flux-volume normalization
# sph_result = sph_correct(hmats, coarse_region_map, rflux, coarse_solve,
#                          region_volume=rvol)
assert sph_result.converged, sph_result.residual
transient_kinetics = sph_kinetics(kinetics, sph_result.factors)   # v / mu
```

Every cross section and the diffusion coefficient are multiplied by the
factor. Use the fixed-`k` formulation when the reference has a vacuum boundary
and the flux-volume normalization when it is fully reflected (`sph_correct`
keeps `normalization="flux-volume"` as its own default; only the model-level
`sph()` chooses for you). A fixed-`k`
problem need not have a solution: `converged` is then false and `residual`
holds the least-squares floor. The coarse mesh has to resolve the reflector's
thermal diffusion length. Transients with the corrected materials need the
`v / mu` speeds from `sph_kinetics`. See
[numerical implementation notes](numerical_implementation_notes.md#sph-nonlinear-solves).

Once a `SphResult` exists, corrected constants enter the user API without
rebuilding the mesh:

```python
sph_core = core.with_materials(
    sph_result.corrected_materials,
    name="SPH-corrected demonstration core",
)
sph_solution = sph_core.steady(method="diffusion", device="gpu")
```

The replacement list must retain the original material count and order.
Geometry, volume mixtures, kinetics, and thermal configuration are preserved.
See `examples/hpmr_sph_reference_families.py` for generation from SP3, SDP1,
and SDP2 reference solutions.

## 5. Run a neutron-only transient

Kinetics can be attached while building the lattice or later with
`core.set_kinetics(...)`. One velocity is required per energy group; `beta` and
`decay` contain one entry per delayed-neutron family.

```python
rodded_fuel = garnet.Material(
    name="fuel",
    diffusion=fuel.diffusion,
    sigma_a=fuel.sigma_a * [1.0, 1.002],
    nu_sigma_f=fuel.nu_sigma_f,
    sigma_s=fuel.sigma_s,
    chi=fuel.chi,
)

result = core.transient(
    t_end=1.0,
    dt=0.01,
    device="gpu",
    materials_at=lambda t: [
        rodded_fuel if (t > 0.2 and m.name == "fuel") else m
        for m in core.materials
    ],
)

result.times
result.power                 # relative power P(t)/P(0)
result.k0                    # initial critical adjustment
result.flux_numpy            # final flux transferred to NumPy
result.step_iterations
```

The solver first obtains the initial eigenstate and uses `k0` to make it
critical. Consequently an unperturbed transient remains at `P/P0 = 1`, even if
the physical model's initial `k_eff` is not exactly one.

`transient(method=...)` selects the kinetics: `"diffusion"` (default), an
SP_N/SDP_N name (`"sp3"`, `"sdp2"`, ...; Cartesian, r-z and triangular
models, drum volume mixes included), `"sn"` (`transport=SN(...)`; a
`TriReactor` or a 2-D `Model`) or `"sn-2d1d"` (an extruded `TriReactor` or a
3-D `Model`). Each starts from the same method's steady state (`k0` is that
method's eigenvalue). Every method takes the schemes and step controls of
`time=TimeControl(...)` (backward Euler, BDF2-BDF6, Crank-Nicolson and the
θ-method, explicit width lists, a graded BDF3/BDF4 start, `event_times`,
adaptive BDF). The FTM schemes, adaptive FTM and per-material kinetics are
diffusion only, and `"hybrid-sn"` is steady only. The
[capability tables](_generated/capabilities.md) give the full matrix, and the
[time integration guide](time_integration.md) the schemes.
`on_step(t, flux, power)` runs after each accepted step, never at t = 0, and
receives private copies that it may keep or modify.

`materials_at(t)` must preserve material count and ordering. Return cached
material objects while the state is unchanged so operator data can be reused.
For moving geometry, use `state_at(t)` and return a cached `TriReactor` with the
same grid shape.

## 6. Configure thermal feedback

The built-in conduction model is both a useful coupled solver and the reference
adapter for integration with a larger thermal core code.

```python
core.configure_thermal(
    {
        "fuel": garnet.ThermalMaterial(
            conductivity=0.25,
            heat_capacity=2.5,
            sink_coeff=0.015,
            sink_temperature=650.0,
        ),
        "reflector": garnet.ThermalMaterial(
            conductivity=0.35,
            heat_capacity=2.0,
        ),
        "axial reflector": garnet.ThermalMaterial(
            conductivity=0.32,
            heat_capacity=2.1,
        ),
    },
    total_power=50_000.0,
    feedback={
        "fuel": garnet.FeedbackSpec(
            reference_temperature=700.0,
            doppler=[2.0e-4, 0.0],
            expansion=0.0,
        ),
    },
    thermal_mask_bc=0.01,
    ambient_temperature=400.0,
)
```

`ThermalMaterial` describes cell conductivity, volumetric heat capacity, and
an optional linear heat sink. `FeedbackSpec.doppler` may be a scalar or one
coefficient per group; `expansion` is the optional frozen-geometry density
coefficient. Missing feedback entries mean zero feedback. `feedback` may also
be a feedback object, such as a `garnet.feedback.TabulatedFeedback` that
interpolates a library's temperature branches and extrapolates past them with
a warning ([coupling guide](coupling.md#3-temperature-feedback)).

Two `ThermalMaterial` defaults are refused where they would change the
physics silently: a material with `sink_coeff > 0` needs a positive
`sink_temperature` (the 0.0 default would pull it toward 0 K), and in a
coupled transient every power-producing material needs a positive
`heat_capacity` (with 0.0 the cell would follow the steady balance, with no
thermal inertia). Thermal physics needs a `Model`, `CylindricalModel` or
`TriReactor`: `MeshModel.configure_thermal` raises `garnet.Unsupported`.

`total_power` is the power represented by the modeled domain. For a full 3-D
core, use the core power. For a 2-D model, use the power assigned to its modeled
unit thickness, not the entire plant rating.

## 7. Run coupled steady and transient calculations

```python
hot = core.coupled_steady(
    device="gpu",
    tol=1e-6,
    max_iter=100,
    anderson_depth=4,
)

coupled = core.coupled_transient(
    t_end=10.0,
    dt=0.01,                 # neutron step
    dt_thermal=0.10,         # thermal step; integer multiple of dt
    device="gpu",
    state_at=control_state,     # cached-state callback; see below
    profile=True,
)

# Slow control motion / long thermal follow-through: advance amplitude at dt,
# but correct the full spatial shape every 2 s and the adjoint every 5 shapes.
qs = core.coupled_transient(
    t_end=60.0, dt=0.2, dt_thermal=1.0, time=TimeControl(quasistatic=QuasiStatic(shape_dt=2.0)),
    adjoint_every=5, device="gpu", state_at=control_state, profile=True,
    residual_tol=2e-3, fallback_residual=1e-2,
)
```

The coupled transient keeps flux, cross-section fields, precursors, power, and
temperature on the selected device. `dt_thermal` can be larger than the
neutron step because conduction evolves more slowly; power is accumulated
between thermal advances. This avoids forcing a GPU neutronics calculation
through a CPU-speed exchange on every small kinetics step.

`coupled_steady` and `coupled_transient` (full or quasi-static) solve the
neutronics by diffusion: they take `method="diffusion"`, the default, and
any other method raises `garnet.Unsupported`. An SP_N/SDP_N, S_N or 2D/1D
transient is coupled to conduction through `core.stepper(method=...,
with_inputs=True)`, whose `materials_at(t, inputs)` reads the temperature
input, with a conduction stepper under preCICE, MOOSE or a rollback loop; see
[time rollback for external coupling](coupling.md#8-time-rollback-for-external-coupling-precice-moose).
The power edits of the coupled runs scale κΣf by the feedback's change of
νΣf, so heat deposition follows the temperature and the controlled state.

The result exposes both physics and performance information:

```python
coupled.times
coupled.power                    # P(t)/P(0)
coupled.peak_temperature         # K at each output time
coupled.mean_temperature
coupled.temperature              # final host temperature field
coupled.flux                     # final device flux
coupled.steady                   # initial coupled equilibrium
coupled.phase_seconds            # populated by profile=True
coupled.counters                 # steps, iterations, rebuilds, transfers
```

The same quasi-static method runs without thermal physics as a standalone
neutron transient: `transient(t_end, dt, materials_at=...,
time=TimeControl(quasistatic=QuasiStatic(shape_dt=...)))` (no
`configure_thermal()` needed; diffusion, SP_N/SDP_N or S_N shapes, not
`"sn-2d1d"` or `MeshModel`; `QuasiStatic(method="iqs")` or `"adiabatic"`;
one fixed `dt`, no `event_times`). The result and its `steady` carry the
method solved, and every quasi-static result records `time_scheme`,
`time_orders`, `step_iterations` and `step_widths`. See
[quasi-static marching](time_integration.md#quasi-static-marching).

Quasi-static `coupled_transient(...)` defaults to time-dependent IQS
treatment (`QuasiStatic(method="iqs")`; the former `quasistatic_transient()`
was removed). It carries
the accepted fine-step spatial precursor history through each macro shape
solve, removes the corrector's independent amplitude component, maintains
the adjoint-weighted neutron-population coordinate, and corrects physical
fission power with the new shape's time importance. Its result distinguishes
`.amplitude` from `.power` and records `.power_shape_factor` plus the
shape/residual/fallback histories; for a fixed shape the factor is one and
amplitude equals power.
`residual_tol` forces an early correction; `fallback_residual` advances an
unsafe fine interval with the full diffusion equations. Each IQS interval is
replayed with the end-shape correction until its end power settles to
`iqs_iteration_tol`. `iqs_predictor_tol` rejects and retries the current
interval with half the width when the corrector's end power disagrees with
the accepted power, and the width is restored after the event settles. Use
`QuasiStatic(method="adiabatic")` to select instantaneous eigen shapes.
For production HP-MR drum transients, guarded adaptive IQS is preferred over
fixed-cadence IQS. The r4, 11-group GH200 calibration uses
`residual_tol=2e-3`, `fallback_residual=1e-2`,
`iqs_predictor_tol=2e-2`, and `adjoint_every=5`: it reduced maximum sampled
power error against the available full-diffusion reference from 5.708% to
0.173% at a 25.5% transient-time cost. On the published geometry (2026-12-31,
+0.308 $), the guarded power stays within 0.002% of full diffusion at every step,
against 7.5% for fixed cadence, at 1.4× the fixed-cadence time and a tenth of
that of full diffusion. The HPMR example applies this guard
profile automatically when IQS is selected; pass `--unguarded-iqs` only for
fixed-cadence benchmark comparisons. See
[`vv/studies/hpmr-iqs-gh200`](../vv/studies/hpmr-iqs-gh200/README.md).
For expensive adjoint solves, combine a larger `adjoint_every` with
`adjoint_residual_tol`: the former limits maximum adjoint age and the latter
refreshes early when the amplitude-free transposed-eigenproblem residual is too
large. A hard full-diffusion fallback always refreshes the adjoint.
Thresholds are model- and mesh-dependent: establish them against a shorter
full-diffusion reference before relying on them for a long production run.

Useful performance controls are `precond_degree`, `check_every`,
`thermal_precond_degree`, `thermal_check_every`, and
`thermal_diagnostics_every`. Start with the defaults. Profile a representative
full-core case before tuning them; small meshes often run faster on the CPU
because GPU launch overhead dominates.

Diffusion transients also reuse one persistent PCG workspace per energy group
by default, avoiding repeated solver-vector allocation. This does not change
iterations or tolerances. `reuse_krylov_workspaces=False` exists for profiling
and regression A/B runs; ordinary simulations should leave reuse enabled.

Each time step is solved directly as one multigroup system; its settings:

```python
direct = core.transient(
    t_end=1.0, dt=0.02, device="cpu",
    step_solver="monolithic",
    multigroup_kwargs={"scatter_sweeps": 3, "energy_anderson": 1,
                       "inner_rtol": 0.1},
)

coupled_direct = core.coupled_transient(
    t_end=10.0, dt=0.02, dt_thermal=0.2, device="cpu",
    transient_kwargs={
        "step_solver": "monolithic",
        "multigroup_kwargs": {"scatter_sweeps": 3, "energy_anderson": 1,
                              "inner_rtol": 0.1},
    },
)
```

This solves the same analytically precursor-eliminated implicit BDF step as one
matrix-free block system using flexible GMRES. On 11-group 2-D HP-MR CPU
gates it reduced a tightly converged step by 2.5--3.3x. It is the
default since 2026-12-29, except when a setting of the fixed point is given.
It keeps up to `2 restart` multigroup fluxes in memory (`restart` is 30). Its
`step_iterations` and coupled `neutron_outer_iterations` count FGMRES applies,
not fission-source sweeps.

`energy_anderson=1` applies a depth-one dynamic correction between the group
subsweeps. On the 11-group 2-D HP-MR gate it reduced inner work by 17--21% and
CPU solve time by 13--18% at the conservative `inner_rtol=1e-3`. Because
FGMRES tests the true outer residual, an inexact `inner_rtol=0.1` is both safe
and substantially faster on that CPU gate. The T4 result has the opposite
ranking. A three-sample interleaved T4 gate gives median times of 2.310 s for
plain group PCG, 2.620 s for tolerance-based Anderson, and 2.098 s for the
reduction-free polynomial configuration. For the current GPU experiment use
four sweeps with `energy_anderson=1` and `inner_fixed_relaxations=1`; its 1.101x
gain over plain PCG is accepted as an opt-in result. Keep the CPU and GPU
configurations explicit until other devices and reactor libraries are measured.

The diffusion solver also supports constant- or explicitly nonuniform-step
BDF1--BDF6 on both in-step solver paths:

```python
from garnet import FTM, AdaptiveBDF, AdaptiveFTM, TimeControl

bdf = core.transient(
    t_end=1.0, dt=0.01, device="cpu", time=TimeControl(scheme="bdf3"),
    step_solver="monolithic",
    # A cached control frame changes abruptly at these step boundaries.
    bdf_restart_times=[0.25, 0.50, 0.75],
)

# Nonuniform widths must be positive and sum exactly to t_end.
event_aligned = core.transient(
    t_end=0.10, dt=[0.01, 0.01, 0.005, 0.005, 0.02, 0.05],
    time=TimeControl(scheme="bdf2"),
)
print(event_aligned.time_orders)
```

BDF order ramps up as accepted history becomes available. A restart time is
a step end that belongs to the old segment: the callback must return the
pre-event state there. Flux and precursor history is discarded before the
step *leaving* it, which uses BDF1. Use restarts at discontinuous
material/control frames and feedback-law corners. With constant widths (the
default `TimeControl(startup="uniform")`), BDF3–6 converge only at second order,
because the BDF1, BDF2, ... startup steps run at full width; on the smooth
kinetics ramp of `tests/verification/test_kinetics_reference.py` the
observed orders tend to 2.0 for BDF3, BDF4, BDF5 and BDF6 alike, with the
same error at 640 steps (7.6–7.9e-8 relative). `TimeControl(startup="graded")` (with a
scalar `dt`) starts each smooth segment with short, growing steps, again
after each event or restart time, and restores the full order for BDF3 and
BDF4 (observed 2.97 and 4.19), at the cost of 8–17 extra steps. It is
**refused for BDF5 and BDF6** (`ValueError`): their variable-step formulas
diverge on growing steps. It is also refused for BDF1 and BDF2, which have
nothing to grade, under adaptive control (`garnet.Unsupported`: the
controller chooses the widths) and in a `stepper()`, whose host chooses the
widths. So fixed-step BDF5/6 are second-order methods in practice; for
higher order use graded BDF3/4, or the adaptive controller below, which
grades by its error control. Every scheme, Crank-Nicolson and the θ-method
included, takes explicit width lists, and every event or restart time is an
exact step end. Width lists and graded schedules end exactly on `t_end`. See
the [time integration guide](time_integration.md#schemes).
BDF3--6 are A(alpha)-stable, not A-stable, so they require a stability and
time-step convergence comparison for the intended transient. Explicit step
schedules remain the deterministic production path. An experimental adaptive
width/order controller is available for every transient method (diffusion
selects monolithic BDF1--BDF6 steps under it unless overridden):

```python
adaptive = core.transient(
    t_end=3.0, dt=1e-4, step_solver="monolithic", bdf_restart_times=[2.0],
    time=TimeControl(scheme="bdf5", adaptive=AdaptiveBDF(
        rtol=1e-3, min_dt=1e-6, max_dt=0.1, automatic_order=True,
        # Optional practical-tolerance optimization. Failed steps
        # still shrink by at least a factor of two.
        rejection_strategy="error", reject_max_factor=0.5)),
)
print(adaptive.step_widths, adaptive.local_errors,
      adaptive.rejected_steps)
```

Rejected attempts roll back flux, precursor, and BDF history and do not invoke
the accepted `on_step` hook. A trial step whose fixed point does not
converge (`garnet.transient.StepNotConverged`) is treated as a rejection
with infinite error and retried at half the width; the run raises only at
`min_dt` or after the maximum number of rejections. The controller measures flux and precursor
defects; coupled drivers may append temperature or other external accepted
state through `adaptive_error_state`. Each field must pass the tolerance
against its own scale (`error_norm="blockwise"`, the default);
`error_norm="concatenated"` reproduces the paper's joined-state norm, under
which the field with the largest values in its own units decides
([measured effect](../vv/studies/adaptive-bdf-error-norm/)). The LRA driver uses that seam for its
fully implicit temperature. With `automatic_order=True`, the orders
`q-1/q/q+1` compete by proposed safe width, each scored by the full-state
defect an order-k step of this width would show (`BDF.error_constants`).
When the next step is capped by `max_dt` or a stop time, the smallest defect
at the capped width decides. Event restarts drop to order one, and until the
history can score `q+1` the order ramps as with a fixed maximum. Before audit
item O15 the `q+1` score measured the order-q error, so at loose `rtol` the
order stalled at one or two. The corrected LRA CPU gate showed a 5.18x matched-error
speedup over adaptive backward Euler with the concatenated norm. Error-scaled rejection with a 0.5 cap
reduced practical-tolerance LRA work by 5.6%; the default factor-two policy is
retained for paper reproduction. Rejected-attempt time, width, and order are
available in `rejected_times`, `rejected_step_widths`, and
`rejected_time_orders`. Do not treat `rtol` as equivalent to
FEMCORE/LSODE tolerances or make this the default until the HP-MR and GPU gates
also pass.
`garnet.BDF.error_norm(...)` and `garnet.BDFStepController` remain public for
benchmark and custom-driver development.

An experimental shared-frequency exponential method is available for diffusion:

```python
ftm = core.transient(
    t_end=0.10, dt=0.001, time=TimeControl(scheme="ftm"), step_solver="monolithic",
)
print(ftm.power)
```

FTM estimates growth from accepted neutron populations, modifies the time
diagonal and history source separately, and integrates its exponential-source
precursor model analytically. It supports fixed or explicit nonuniform widths;
`AdaptiveBDF` remains BDF-only. `TimeControl(ftm=FTM(frequency=0.0))` is a useful
analytic-precursor control and differs from BE. Rates with
`abs(frequency * dt) > 0.5` use actual BE for that step. The
[prototype study](../vv/studies/exponential-prototype/README.md)
compares BE, adaptive BE/BDF and thermal coupling at declared error budgets.
This first-order prototype has not earned a production performance promotion.

An experimental second-order neutron variant is selected with
`TimeControl(scheme="ftm2")`, using the same `FTM` settings. It applies the trapezoidal
rule after removing the shared exponential and integrates linear transformed
delayed-neutron production. Fixed and explicit nonuniform widths are supported.
The accepted physical neutron derivative and endpoint production are carried
between steps; unsafe frequencies fall back to BE and report order one.
This scheme uses ordinary endpoint heat quadrature and leaves the heat-transfer
solver unchanged. Its second-order result applies to smooth neutron problems;
prompt events can ring, and coupled thermal accuracy is a separate question.
See the [first development checkpoint](../vv/studies/exponential-second-order/README.md)
for verification and a neutron solve-count comparison against BE, CN and BDF.

FTM2 also accepts `FTM(startup_be_steps=2)` for actual BE steps
after initialization and declared restarts. Choose suitably small initial
widths; this option does not refine the schedule. FTM and FTM2 can request
up to N extra endpoint solves with `frequency_iterations=N` (default zero),
`frequency_tolerance=1e-6` and `frequency_relaxation=1.0`. Refinement runs
with either step solver (not with `step_driver="own"`), cannot use a prescribed frequency, and currently refuses
implicit feedback. The result records `step_frequency_refinements` and
`step_frequency_log_defects`; existing solve/Krylov counters include all
repetitions. Iteration convergence is separate from time accuracy. See the
[prompt-event checkpoint](../vv/studies/exponential-second-order/CHUNK2.md)
for controls, shared-mesh comparisons and remaining stability work.

For research comparisons, FTM2 also accepts
`FTM(precursor_production="quadratic-physical")`, which integrates
delayed-neutron production quadratically in physical time through the last
three accepted endpoints (PARCS style), or `"linear-physical"`. Neither
depends on the frequency. The quadratic history starts and restarts as linear,
and `result.step_precursor_productions` reports the model used per step. The
[eighth checkpoint](../vv/studies/exponential-second-order/CHUNK8.md)
found the same accepted steps and work as the default linear transformed
production, with precursor accuracy better or worse by regime; it is not a
recommended setting.

An alternative second-order transform is available as `TimeControl(scheme="ftm-bdf2")`:

```python
damped = core.transient(
    t_end=0.1, dt=0.001, time=TimeControl(scheme="ftm-bdf2"), step_solver="monolithic",
)
print(damped.time_orders, damped.ftm_fallback_reasons)
```

It applies BDF2 to neutrons and precursors in the current step's exponential
frame, with one endpoint solve per step before any frequency refinements.
This supplies stiff-mode damping; it does not guarantee positivity or resolve
sharp events at coarse widths. Its precursor update is a rational BDF
recurrence, distinct from FTM2's analytic production integral. Zero frequency
reproduces ordinary BDF2. Startup and event restarts use BDF1; unsafe frequency,
history exponent or width-ratio growth uses actual BE and reports the cause.
Fixed and explicit nonuniform widths, `event_times`, named materials and
progress callbacks work through the model API. `AdaptiveBDF` is refused.
Thermal coupling keeps its existing endpoint heat rule.

Use `TimeControl(adaptive=AdaptiveFTM(rtol=1e-4, min_dt=1e-10, max_dt=0.01))` to
enable physical-state full-step/two-half-step error control for `ftm2` or
`ftm-bdf2`. The fine trajectory is committed once per macro endpoint, with
rollback on rejection and exact event alignment. Each flux group and
precursor family has its own volume/mask-aware defect; all trial solves are
charged. This opt-in controller supports monolithic neutron/precursor
integration only. Add `output_rtol=1e-4` to test the existing midpoint
against the endpoint line in each physical field and in power, restricting
macro widths for linear output without an extra spatial solve. This output
tolerance is separate from the integration tolerance and does not certify
accumulated error. See the [adaptive API details](transient_api.md),
[fourth checkpoint](../vv/studies/exponential-second-order/CHUNK4.md)
and [output checkpoint](../vv/studies/exponential-second-order/CHUNK5.md).

`AdaptiveFTM(rtol=1e-4, output_rtol=1e-4, estimator="history")`
selects an experimental quadratic physical-history state check. Smooth
second-order attempts use two half-step solves; startup, events and unsafe
histories retain step doubling. `"estimator": "history-audit"` records both
defects while retaining reference decisions. The output check remains
independent. See the [estimator checkpoint](../vv/studies/exponential-second-order/CHUNK6.md)
for physical error and solve-count comparisons; fewer solves do not establish
a runtime speedup or a gain over adaptive BDF.

The [TWIGL spatial assessment](../vv/studies/exponential-second-order/CHUNK7.md)
compares independently measured power, shape, region power, integrated power
and final precursor errors. At the declared 0.1% temporal budget, tuned
adaptive BDF uses less work than the tested transforms on the step; with
`output_rtol=1e-3` as well (chunk 8), FTM2 ties BDF on the ramp. Mesh refinement
still changes the 40×40 thermal-group shape by about 1.10%, so these temporal
results do not establish 0.1% spatial accuracy or earn a production speedup
claim.

The [damping checkpoint](../vv/studies/exponential-second-order/CHUNK3.md)
records independent verification and 196 error/work configurations. Adaptive
BDF remains the strongest tested comparator. The two-stage transformed
SDIRK2 candidate remains a dense research driver because its extra stages
did not earn a finite-volume implementation.

`coupled_transient` supports adaptive BDF controls through
`transient_kwargs`. Thermal exchange times are exact non-restarting adaptive
endpoints, and unequal neutron-step powers are averaged by elapsed time rather
than step count. The coupled HP-MR gate shows why method speedups must be
matched by error: its mild drum motion stays almost entirely at BDF order one,
so adaptive BDF and adaptive backward Euler have essentially the same cost.

On GPU, the adaptive error estimator performs one two-scalar host transfer per
complete multigroup/precursor norm; it does not synchronize once per field.
BDF history extrapolation uses the `adaptive` fused-kernel family. Monolithic
steps reuse bounded FGMRES basis/work storage and, when the free-VRAM guard
allows it, batched energy-group contractions. Coupled profiles expose
`group_batch_active` and `fgmres_workspace_bytes`; check both before comparing
timings. The executable 3-D, 11-group accuracy and performance gate is
[`notebooks/colab_hpmr3d_adaptive_bdf_gpu.ipynb`](../notebooks/colab_hpmr3d_adaptive_bdf_gpu.ipynb).

For a long run, `multigroup_kwargs={"coarse_correction": True}` adds an
adjoint-weighted rank-one amplitude correction. It reduces group work but first
computes an adjoint eigenstate, so it is normally a loss on short histories. An
advanced IQS/coupling driver that already has a compatible device-resident
adjoint may pass it as `coarse_adjoint` to avoid that startup solve.

CUDA-graph PCG is currently experimental. Set matching values through the
low-level solve controls, for example
`linsolve_kwargs={"check_every": 3, "graph_block": 3}`. Capture is used only
for a compatible fused CuPy operator with at most 65,536 cells per group;
otherwise the solve continues normally and records the reason in
`result.cuda_graph_errors`. Successful runs report capture/replay counts.

For an opt-in mixed-precision GPU experiment, pass
`precond_dtype="float32"` with `precond_degree=1` or higher. Only the
polynomial preconditioner uses FP32; physical state, true residuals, and
stopping decisions remain FP64. Unsafe or failed mixed solves automatically
retry with the native FP64 preconditioner, reported as
`result.mixed_precision_fallbacks`. Keep this option disabled until it wins on
the target GPU and problem size.

### Cached moving-control states

Build control positions ahead of a transient and select among them in the
callback. Do not rebuild or rasterize geometry inside every time step.

```python
frames = {
    0.0: inserted_core,
    90.0: half_core,
    180.0: withdrawn_core,
}

def control_state(t):
    if t <= 1.0:       # an event time returns the pre-event frame
        return frames[180.0]
    if t <= 2.0:
        return frames[90.0]
    return frames[0.0]
```

All frames must preserve grid dimensions, physical size, boundaries, active
cells and material count. The base reactor owns the thermal configuration; a
state supplies the time-dependent material and volume-mix arrays.

For timed controls, `event_times=[...]` on neutron `transient` splits fixed
schedules (every scheme and method) or aligns adaptive BDF, and restarts
history at the listed times. Each event is an exact step end, not a float sum
of widths that may land just past it. The callback's value at an event time
is the pre-event state, so switch with `t > event`. Quasi-static runs take no
`event_times`.
All model grids return `TransientModelResult`, including `power_at(times)`,
accepted `step_widths`, `precursors_numpy`, and the initial public `steady`
report. Solver telemetry is forwarded from `raw`; final device fields are
available there. See the [transient guide](transient_api.md) for details.

## Cartesian and unstructured alternatives

For a rectangular model, paint boxes with `Model`:

```python
box = (
    garnet.Model(size=(120.0, 120.0, 200.0), cells=(48, 48, 80))
    .fill(reflector)
    .add_box(fuel, x=(20, 100), y=(20, 100), z=(20, 180))
    .set_boundary("vacuum")
)
result = box.steady(method="diffusion", device="auto")
print(result)
q = result.power_density(total_power=2e6)  # W/cm³; integrates to 2 MW
print((q * result.cell_volumes).sum())
```

`Model` supports the same `configure_thermal`, `coupled_steady`,
`coupled_transient` (and its quasi-static form) calls described above. Neutron
transients accept `materials_at(t)` returning either an ordered list or a
partial mapping such as `{"fuel": hot_fuel}`; `{}` selects the base materials.
For moving assignments, `state_at(t)` may return a cached Cartesian `Model`.
Only one perturbation callback may be supplied.

Both `Model` and `TriReactor` accept a `Kinetics` object in `set_kinetics` and a
compatible public steady result in `transient(initial_steady=result)`.
For diffusion and SP_N/SDP_N kinetics, `set_kinetics(..., chi_delayed=...)`
accepts either one delayed spectrum or one per precursor family (S_N and
2D/1D take one shared spectrum). These may differ from
`Material.chi`, the total equilibrium fission spectrum; the solver accounts
for prompt production and delayed precursor emission separately. See the
[kinetics API](model_api.md) for the spectrum convention and an example.
Construction controls such as the Neumann preconditioner degree go in
`solver_kwargs={"precond_degree": 1}`; tolerances go directly to `steady` or `transient`, the
eigenvalue iteration in `eigen=EigenControl(...)`, the S_N and 2D/1D settings in `transport=` and
the time integration in `time=TimeControl(...)`. `MeshModel` uses this split too. `result.raw` retains the underlying solver result and its telemetry.

Steady forward results expose `material_summary` rows (`name`,
`volume_fraction`, `fission_fraction`) and `power_density(total_power=...)`.
The latter uses a snapshot of the solved materials and maps. One- and
two-dimensional Cartesian models represent a 1 cm extent in each omitted
direction, so use the power of that modeled slice.

See [diffusion_workflow.py](../examples/diffusion_workflow.py) for a complete
Cartesian calculation with named perturbations and thermal feedback.

For an existing Gmsh model, assign material by physical group (its number or
its `$PhysicalNames` name) or centroid:

```python
mesh_model = (
    garnet.MeshModel("core.msh")            # lengths in cm; a mm mesh: scale=0.1
    .fill(reflector)
    .assign(fuel, tag=1)                     # or tag="fuel" with $PhysicalNames
    .assign(absorber, where=lambda centre: centre[2] > 180.0)
    .set_boundary("vacuum")
)
mesh_solution = mesh_model.steady(device="auto")
```

`MeshModel` reads Gmsh MSH 2.x ASCII files; export MSH 4 or binary meshes with
`gmsh -format msh22`. `MeshModel(path, scale=...)` multiplies every node
coordinate on reading. A non-orthogonal correction is applied on skewed or
locally refined meshes. Both are described in the
[model reference](model_api.md#meshmodel--unstructured).

`MeshModel` runs diffusion and SP_N/SDP_N, and in 2-D steady S_N: `steady()` (forward and adjoint) and
`transient()` with every time control of the structured models (schemes,
width lists, graded start, `event_times`, adaptive BDF and FTM) through
`materials_at(t)` or the raw `at(t)`. It takes one boundary law for every
boundary face. Not available on meshes, each raising `garnet.Unsupported`
with its reason: other methods, `state_at`, `initial_steady`, quasi-static
marching, moving precursors, `stepper()`, thermal coupling
(`configure_thermal`, `coupled_*`), `reactivity_worth`, `sph` and `noise`.
The steady options `bcf`, `face_df` and `boundary_df` are refused in its
transient's `solver_kwargs` (unit discontinuity factors pass); boundary
coefficients for a transient go in a 5th element of `at(t)`. Use `Model`, `CylindricalModel` or `TriReactor` for the SP_N/SDP_N,
S_N, stepper, quasi-static, coupled and analysis workflows.

## Low-level solvers

The following interfaces are the low-level solvers; those with a model-level
entry name it ([Model reference](model_api.md#transport-methods-s_n-and-hybrid-s_ndiffusion),
[analysis](model_api.md#analysis-on-results-and-models)). The solvers take a
grid, a material list and a material map directly; a built model exposes these
as `grid`, `materials` and `material_map`. A benchmark problem becomes a model
with `problem.to_model()` ([Model reference](model_api.md#from-a-benchmark-problem-to_model));
`steady(keep_solver=True)` keeps the eigen-solver on the result as
`result.solver`.

| Interface | What it does | Example or reference |
|---|---|---|
| `NoiseSolver` | Frequency-domain neutron noise (first-order response to a perturbation); model entry `model.noise(omega, source)`. **Not a core solver**: important features are missing, and its `generation_time()` is not adjoint-weighted ([garnet/noise.py](../garnet/noise.py), "Status") | [noise_transfer_function.py](../examples/noise_transfer_function.py), [noise_hpmr_localization.py](../examples/noise_hpmr_localization.py) |
| `garnet.perturbation.first_order_reactivity` | First-order perturbation reactivity from forward and adjoint fluxes; model entry `model.reactivity_worth(perturbed)` | [noise_transfer_function.py](../examples/noise_transfer_function.py) |
| `garnet.adf` | Assembly discontinuity factors (ADF) | [adf_slab_reference.py](../examples/adf_slab_reference.py) ([notes](adf_slab_reference.md)), [c5g7_colorset_adf.py](../examples/c5g7_colorset_adf.py) ([notes](c5g7_colorset_adf.md)), [bernal_adf_benchmark.py](../examples/bernal_adf_benchmark.py) ([notes](bernal_adf_benchmark.md)) |
| `SNTransportSolver`, `TriSNTransportSolver` | Discrete-ordinates (S_N) transport on Cartesian, triangular and prism grids; model entry `steady(method="sn", transport=SN(...))` | [sn_dsa_benchmark.py](../examples/sn_dsa_benchmark.py), [hpmr_tri_sn.py](../examples/hpmr_tri_sn.py), [hpmr_3d_sn.py](../examples/hpmr_3d_sn.py) |
| `garnet.sphere_sn.SphereSNSolver` | 1-D spherical S_N | [Godiva study](godiva_sn_replication_plan.md) |
| `HybridSNDiffusionSolver`, `HybridTriSNDiffusionSolver` | Hybrid S_N/diffusion: S_N in a sub-region, diffusion elsewhere; model entry `steady(method="hybrid-sn", transport_region=...)` | [hybrid_sn_hpmr.py](../examples/hybrid_sn_hpmr.py), [hybrid_tri_sn_hpmr.py](../examples/hybrid_tri_sn_hpmr.py) ([design](hybrid_tri_sn_design.md)) |
| `TransientSNSolver`, `garnet.sn2d1d_stepper.TransientSN2D1DSolver` | S_N and 2D/1D transients; model entries `transient(method="sn")` and `transient(method="sn-2d1d")` | [transient_sn_pk_benchmark.py](../examples/transient_sn_pk_benchmark.py) |
| `TransientSPNSolver`, `TransientSDPNSolver` | SPN and SDPN transients (order 1 is SP3 and SDP1); model entry `transient(method="sp3")` etc. | [sdpn_brantley_larsen_transient.py](../examples/sdpn_brantley_larsen_transient.py) |
| `SNTransientStepper`, `SDPNTransientStepper`, `DiffusionTransientStepper`, `EigenStepper`, `ConductionStepper`, `ConductionTransientStepper` | Checkpointable steppers for coupling hosts; model entry `stepper(method=...)` | [coupling guide](coupling.md#8-time-rollback-for-external-coupling-precice-moose) |
| `garnet.griffin_xs.read_velocity`, `read_kinetics` | Group speeds and delayed-neutron data from a Griffin ISOXML library | No example; see [griffin_xs.py](../garnet/griffin_xs.py) |
| `garnet.pin_power.reconstruct_pin_powers` | Pin-power reconstruction on hex-lattice cores; model entry `result.pin_powers(...)` | [Model reference](model_api.md#hexlattice--trireactor) |

## Accuracy and validation checklist

A runnable result is not automatically a predictive reactor model. Before
using a new design for engineering conclusions:

1. Confirm units, group order, scattering orientation, fission spectrum, and
   delayed-neutron data against the cross-section source.
2. Check the printed material volume shares and plot or inspect the material
   map before interpreting `k_eff`.
3. Repeat the steady solve with increased radial `refine` and axial `nz`.
4. Repeat transients with a smaller neutron `dt` and, for coupled cases, a
   smaller `dt_thermal`.
5. Check the neutron balance and solver convergence status.
6. Validate control worth, temperature coefficients, and integral power
   against a higher-fidelity calculation or experiment.
7. Generate SPH factors using a representative transport reference, region
   definition, leakage environment, and control state.
8. Compare CPU and GPU results for one reduced case before a long production
   campaign.

The repository separates exact verification tests (`tests/verification/`),
code-to-code and analytic benchmark verification (`tests/benchmarks/`), and
validation against Monte Carlo or experiment (`tests/validation/`); see
[the test layout](../tests/README.md).

## Complete examples

| Example | Demonstrates |
|---|---|
| `examples/custom_tri_reactor.py` | New 3-D design, named thermal data, coupled transient |
| `examples/hpmr_hexlattice.py` | Full hex lattice, 12 control drums, worth sweep |
| `examples/hpmr_coupled_transient.py` | Full-diffusion or quasi-static coupled transient and profiling |
| `examples/hpmr_sph_reference_families.py` | SPH generation and reference-method comparison |
| `examples/twigl_benchmark.py` | Validated static and transient Cartesian workflow |
| `examples/diffusion_workflow.py` | Named Cartesian material edits, power, kinetics and thermal feedback |
| `examples/cylindrical_transient.py` | Full r-z geometry, timed controls and fixed/adaptive BDF |
| `examples/unstructured_mesh.py` | Gmsh/finite-volume `MeshModel` workflow |

## Public API at a glance

```text
Material(...)
  .replace(**changes) -> Material

HexLattice(pitch, refine)
  .set_site(...) / .set_sites(...) / .set_ring(...) / .set_disk(...)
  .set_drum(...) / .set_drum_angle(...)
  .set_boundary(...)
  .extrude(height, nz, boundary=...)
  .add_axial_region(material, z, replace=...)
  .set_kinetics(...)
  .build(name=...) -> TriReactor
  .steady(...) -> ReactorResult          # shorthand for build().steady(...)
  .drum_specs() -> list[dict]
  .drum_worth(angles, ...) / .critical_angle(bracket, ..., coupled=...)
  .build_mesh(levels=..., band_margin=..., absorber=...) -> TriMeshProblem   # 2-D only

hex_ring(radius) / hex_disk(radius) -> list[(R, C)]

TriReactor
  .shape / .is_3d / .raster
  .set_boundary(spec, z=...) -> TriReactor
  .steady(method=..., device=..., adjoint=..., transport=SN(...)) -> ReactorResult
  .transient(t_end, dt, method=..., materials_at=... | state_at=..., time=TimeControl(...))
  .stepper(t_end, dt, method=..., materials_at=..., with_inputs=...)
  .with_materials(corrected_materials) -> TriReactor
  .sph(reference, reference_regions, ...) -> SphResult       # .model, .best_model
  .reactivity_worth(perturbed, ...) / .noise(omega, source, ...)
  .configure_thermal(thermal_materials, total_power=..., feedback=...)
  .coupled_steady(..., method="diffusion")
  .coupled_transient(t_end, dt, dt_thermal=..., state_at=..., profile=...)
  .coupled_transient(t_end, dt, time=TimeControl(quasistatic=QuasiStatic(shape_dt=...)),
                     adjoint_every=...)
  .precice_participant(participant, stepper, mesh=...) / .moose_app(stepper, ...)

Model(size, cells)
  .fill(...) / .add_box(...) / .set_boundary(...) / .set_kinetics(...)
  .boundary_conditions
  .steady(...) / .transient(...) / .stepper(...)
  .with_materials(list_or_mapping) -> Model
  .sph(...) / .reactivity_worth(...) / .noise(...)
  .configure_thermal(...) / .coupled_steady(...)
  .coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(...)))

CylindricalModel(radius, height, cells=(nr, nz))
  .fill(...) / .add_box(material, r=..., z=...) / .set_boundary(r=..., z=...)
  .steady(...) / .transient(...) / .stepper(...) / .with_materials(...)
  .configure_thermal(...) / .coupled_steady(...)
  .coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(...)))

Model.from_grid(grid, materials, material_map, bc=..., kinetics=...)

MeshModel(mesh, scale=1.0)
  .fill(...) / .assign(material, tag=... | where=...) / .add_box(...)
  .set_boundary(spec) / .set_kinetics(...)
  .steady(...) / .transient(t_end, dt, materials_at=... | at=..., time=TimeControl(...))
  .with_materials(list_or_mapping)
  # .stepper / .configure_thermal / .coupled_* / .reactivity_worth / .sph / .noise
  # raise garnet.Unsupported

ReactorResult
  .model / .power_density(total_power=...) / .cell_volumes / .material_summary / .raw
  .active / .materials / .material_map / .mix_material / .mix_weight / .geometry
  .k_history / .source_error_history / .timings / .precision / .wielandt_shift
  .basic_results(...) / .moments() / .angular_moments() / .to_vtk(path) / .to_pyvista()
  .solver_kwargs / .effective_kinetics(adjoint) / .pin_powers(...) / .power_at(points)
  .homogenize(regions, transport_correction=...) / .region_flux(regions)

TransientModelResult
  .model / .steady / .times / .power / .power_at(times) / .step_widths / .raw

garnet.Unsupported                       # a refused combination; message = registry reason
garnet.capability(model, method, feature) -> Capability
```

When the public objects do not expose a research-specific option,
`ReactorResult.raw`, `TriReactor.coupling_context()`, and the compiled grid/map
attributes provide a controlled path to the low-level solver APIs without
duplicating geometry construction.
