# Postprocessing steady results

Every `steady(method)` result, whatever the solver, can be turned into a table
of basic results (dictionary, JSON, CSV) and into a VTK file for ParaView or
PyVista. Transients are not covered yet; a transient's `.steady` is.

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
| `moments` | `phi2_g0`, `phi4_g0`, ...: only when asked for |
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
only with `steady(method, keep_solver=True)`. S_N and 2D/1D results have none.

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
