# Postprocessing: tables and VTK files

Every `steady(method)` result, whatever the solver, can be turned into a table
of basic results (dictionary, JSON, CSV) and into a VTK file for ParaView or
PyVista. [Transients](#transients) have a view of the whole run and a writer that
saves the fields in time.

```python
import garnet
from garnet import HexLattice, Material

fuel = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
beryllium = Material(name="Be", diffusion=[0.6, 0.5], sigma_a=[0.0, 0.001],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
b4c = Material(name="B4C", diffusion=[0.9, 0.1], sigma_a=[0.05, 2.0], nu_sigma_f=[0.0, 0.0])

core = HexLattice(pitch=18.0, refine=3).set_disk(1, fuel)
core.set_drum((1, 0), body=beryllium, absorber=b4c, inner_radius=7.0, outer_radius=8.0,
              arc_deg=120.0, angle_deg=60.0)
core.extrude(60.0, nz=6)
result = core.build().steady("sp3", keep_solver=True)

result.to_vtk("core.vtu", total_power=2e6)       # power density in W/cm3

view = garnet.steady_view(result)                # the same for every method
table = view.basic_results(total_power=2e6)
print(table["k_eff"], table["peaking"], table["balance"])
for row in table["assemblies"]:
    print(row["name"], row["relative_power"])
view.to_json("core.json", total_power=2e6)
view.to_csv("core.csv", total_power=2e6)
view.to_vtk("moments.vtu", fields=["flux", "moments"], groups=[1])
```

## Basic results

`basic_results(total_power=None, pins=None)` holds k, the reactivity, the
solver's counts and time, and

| Key | Content |
|---|---|
| `balance` | absorbed and leaked fraction of the fission neutrons |
| `peaking` | thermal flux; power density over the average of the cells that produce power; axial, assembly and pin power where they exist |
| `materials` | volume, share of the fission neutrons and of the power; a volume-mixed cell is split between its two materials |
| `layers` | power by axial layer, 3-D and r-z |
| `assemblies` | power by hexagon of a `HexLattice`; for other cores pass `pitch=` (hexagons) or `assemblies=`, an integer per cell with -1 outside |
| `pins` | with `pins=dict(sites=..., pin_centres=..., form=...)`, the arguments of `result.pin_powers` |
| `sph` | with `sph=`, the `SphResult` of `model.sph(...)`: factors, boundary factors and discontinuity ratios by zone and group |

The powers are fractions of the power of the modelled domain. With
`total_power` (W, of the modelled domain: of a quarter core, a quarter) they are
also given in W. `power_from` tells whether they come from `kappa_fission` or,
where no material has it, from `nu_sigma_f`.

`sph`, `pitch` and `assemblies` are arguments of `garnet.steady_view(result, ...)`
and of `result.basic_results(...)`.

## VTK files

`to_vtk(path, fields=None, groups=None, total_power=None,
normalization="production", dtype=np.float32)` writes the active cells and, as
cell data:

| Field | Arrays |
|---|---|
| `flux` | `flux_g0`, `flux_g1`, ... (`adjoint_flux_g0` of an adjoint) |
| `power` | `power_density`: W/cm3 with `total_power`, otherwise its integral is 1 |
| `material` | `material`, the index; the names are the field data `material_names` |
| `absorber` | `absorber_fraction`, the volume fraction of the material mixed into the cell (the absorber of a drum), and `mix_material`, its index |
| `sph` | `sph_g0`, ... and after SPH-DF `boundary_factor_g0`, ... |
| `moments` | `phi2_g0`, `phi4_g0`, ... of SP_N and SDP_N: only when asked for |
| `angular` | the vector `current_g0`, ... and `R20_g0`, `R2c1_g0`, ... of S_N and 2D/1D: only when asked for ([below](#current-and-angular-moments-of-s_n-and-2d1d)) |
| always | `volume` (cm3) and `cell`, the flat index in the solver's arrays |

- **Groups** count from 0, as in the arrays: `flux_g0` is `result.flux[0]`,
  the fastest group.
- **Normalisation.** The solvers normalise their fluxes differently. The file
  scales the flux to one fission neutron produced per second in the modelled
  domain, so files of different methods compare directly;
  `normalization="solver"` keeps the solver's. The factor is the field data
  `flux_scale`. `result.flux` never changes.
- **Integrals** use the array `volume`. A 2-D core is drawn in the plane z = 0
  and an r-z core in the half plane y = 0 with x the radius, where the area of a
  cell is not its volume. In 3-D, VTK up to 9.6 and VTK 9.7 give the volume of a
  prism opposite signs.
- **Hanging nodes** of locally refined meshes stay hanging: every cell is
  written with its own corners.

With PyVista (`pip install "garnet[viz]"`):

```python
grid = result.to_pyvista(total_power=2e6)
grid.clip("x").plot(scalars="power_density")
```

## Moments

SP_N and SDP_N solve for pseudo-moments U_i = (2i-1) phi_(2i-2) + 2i phi_(2i),
some of them in a symmetrised basis. `view.moments()` and the field `moments`
undo both and give the even Legendre moments

    phi_l = integral of P_l(mu) psi dmu,    psi = sum_l (2l+1)/2 phi_l P_l(mu)

without the factor 2l+1, for both families. phi_0 is the scalar flux. In a slab
these are the moments of the angular flux; in 2-D and 3-D they are those of the
simplified equations, not components of the angular flux. The solver holds them
only with `steady(method, keep_solver=True)`.

## Current and angular moments of S_N and 2D/1D

```python
result = model.steady("sn", keep_solver=True)
m = garnet.steady_view(result).angular_moments()        # order=2
m["current"]                                             # (G, 3, *cells): J_x, J_y, J_z
m["R20"]                                                 # (G, *cells)
result.to_vtk("sn.vtu", fields=["flux", "angular"])      # current_g0, R20_g0, ...
```

All are cell averages of

    integral of R(Omega) psi dOmega,    R = 1 gives the scalar flux,

summed over the ordinates of the solve and normalised as the flux:

| Name | R |
|---|---|
| `current` | Omega_x, Omega_y, Omega_z: the net current |
| `R20` | (3 Omega_z^2 - 1) / 2 |
| `R2c1`, `R2s1` | sqrt(3) Omega_x Omega_z, sqrt(3) Omega_y Omega_z |
| `R2c2`, `R2s2` | sqrt(3)/2 (Omega_x^2 - Omega_y^2), sqrt(3) Omega_x Omega_y |

R are the real spherical harmonics with sum_k R_lk(O) R_lk(O') = P_l(O.O'), the
basis of the P_L scattering of the S_N solvers. x, y, z are the axes of the file.
`angular_moments(order=L)` gives them up to order L (`R3c1`, ...) as far as
the ordinates resolve them; files hold orders 1 and 2. The second moments give the
tensor P_ab = integral Omega_a Omega_b psi: P_zz = (phi + 2 R20)/3,
P_xx, P_yy = (phi - R20)/3 +- R2c2/sqrt(3), P_xy = R2s2/sqrt(3),
P_xz = R2c1/sqrt(3), P_yz = R2s1/sqrt(3).

- **Not `phi2`.** The `phi2` of SP_N and SDP_N belongs to the simplified
  equations, which have one direction per cell and no axes. Only in a slab is it a
  moment of the angular flux: R20 with the slab along z, (sqrt(3) R2c2 - R20)/2
  along x. In 2-D and 3-D do not compare them; hence the other names.
- **How.** The solver sweeps its own converged source once more per group (with
  Cartesian mirrors a few times), P_L and transport-corrected scattering, corner sources
  and axial leakage included. The solve, its result and its memory stay as they are.
  The scalar flux of these sweeps must be that of the result within 10 times
  `tol_source`, or it raises: loosen it with `tolerance=`. With transport-corrected
  data these are the moments of the corrected problem.
- **2-D** cores have J_z = 0; `R2c1` and `R2s1` vanish and are left out.
- **2D/1D** has J_x, J_y, `R2c2` and `R2s2` from the planar S_N and J_z from the
  axial solver (the mean of the currents through the cell's two horizontal faces).
  `R20` is left out: the planes see the axial leakage as isotropic, the axial solver
  has no radial gradients, so neither has all of it. `R2c1`, `R2s1` and higher
  orders have no equation in 2D/1D.
- Adjoints, hybrid S_N, diffusion and SP_N raise.

## Transients

```python
writer = garnet.FieldWriter("run/ramp.pvd", every=10, total_power=2e6)
result = model.transient(0.5, 1e-3, materials_at=ramp, on_step=writer)

view = garnet.transient_view(result, total_power=2e6)
view.to_csv("run/ramp.csv")                      # one row per step
view.to_json("run/ramp.json")                    # the run, its first and last state
view.final.to_vtk("run/end.vtu", fields=["power", "precursors"])
```

ParaView opens `ramp.pvd` as an animation; the states are `ramp_000010.vtu`, ...,
numbered by step. PyVista reads it with `pyvista.get_reader("run/ramp.pvd")`.

**FieldWriter** is passed as `on_step` to `transient` of any model with any method,
or to `coupled_transient`.

- `every=n` saves t = 0 and every n-th accepted step. `times=[...]` saves the first
  step at or after each time. The writer never changes the steps: a time that must
  be met exactly has to be the end of a step (the widths, or `event_times`).
- The march is not touched: P(t) is the same to the last bit.
- `fields` and `groups` select as for `to_vtk`: `flux`, `power`, `material`,
  `absorber` and, in a coupled run, `temperature`. Moments and, during the run,
  precursors are not handed out by the solvers.
- The index is renewed after every state, so a run can be watched. The state at
  t = 0 is written at the end.
- **Quasi-static runs** are saved at their shape updates only, whatever the
  amplitude step: `every=n` counts updates, `times` takes the first update at or after
  each time, and the file has the number of the amplitude step. The flux is P(t) times the
  shape the method accepted at t (IQS: the corrector's; adiabatic: the eigenmode
  at t; a step done by the full equations: its flux), with the materials,
  the temperature and the final P(t) of t. Between updates the method has no
  shape of the core at that time (IQS interpolates integral parameters, the
  adiabatic method keeps the old shape), so nothing is written. Intervals that IQS
  rejects or repeats leave no file. For more states, take a smaller `shape_dt`.
- `xs_update_at` changes cross sections the writer cannot see: it raises. So does
  a writer given to a `stepper()`.

**Each state belongs to its time.** The materials, volume mixing and power density
are those the step was solved with, so a turning drum turns in the files.

**Units.** The flux is that of a core that produces one fission neutron per second
at t = 0, and its production follows P(t). The power density integrates to P(t)
times `total_power`, the power at t = 0 in W (a coupled run has its own), or to
P(t) without it. P(t) is the solver's power, the ratio of the fission neutron
production; the power density takes its shape from `kappa_fission`. The files hold
`time` and `relative_power`.

**transient_view(result)** holds `times`, `power`, `k0`, `method`, the counts in
`work`, and `history`: P(t), the power in W, and where the result has them the peak
and mean temperature, the reactivity and the amplitude (quasi-static). `initial`
and `final` are the states at both ends, with `basic_results`, `to_vtk` and
`to_pyvista` as a steady view but without k and balance. The final state also has
the precursors, except after a quasi-static run. For k and the balance at t = 0, use
`garnet.steady_view(result.steady)`.

In a coupled run the power density uses the feedback at the temperature saved with
it. The step itself was solved at the temperature of the exchange before it.

## Results of the low-level solvers

They do not hold their materials, so give the problem as well:

```python
raw = solver.solve()
view = garnet.steady_view(raw, solver=solver, materials=materials,
                          material_map=material_map, active=active)
view.to_vtk("low_level.vtu")
```

or, where a model exists, `garnet.steady_view(raw, model, method="sn")`. A
triangular grid also needs `raster=` to lie where the core does.
