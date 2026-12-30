# Plan addition: harmonised solver outputs and a postprocessing module

Status 2026-12-30: steps 1 to 4 started for steady states, with the recommended
answers to the open decisions (cell averages first, thin PyVista helper).

**Goal:** every core solver returns the same kind of result, and one module,
`garnet/postprocess.py`, turns it into basic results and VTK files for PyVista
and ParaView.

## Today

- `Model.steady()` already wraps results in `ReactorResult` (k, flux, power
  density, neutron balance). The low-level solvers return `Result`, `SNResult`,
  `TriSN2D1DResult` and `MeshResult`, with different fields and flux layouts.
- SPH results and transients have their own classes. There is no VTK output.

## Steps

1. **One result interface**
   - Common fields: `k_eff`, `converged`, outer/inner/sweep counts, times,
     residuals, method, device, precision, host flux by group and cell, and
     optional moments.
   - Each result carries what postprocessing needs: grid or mesh, active cells,
     cell volumes, materials, volume mixing.
   - Existing attribute names keep working and no number changes.
   - Moments: SP_N/SDP_N return their moment fluxes with a documented
     definition. S_N and 2D/1D give the scalar flux, plus higher moments and
     currents on request, which may cost an extra sweep.
2. **Basic results** (`summary()`, a dictionary, JSON/CSV)
   - k, reactivity, neutron balance and leakage, total power, peaking factors.
   - Power by cell, material, layer, assembly and pin, reusing `power.py` and
     `pin_power.py`.
   - SPH and discontinuity factors by zone and group; kinetics parameters when
     an adjoint is given.
3. **VTK export** (`result.to_vtk(path, fields=...)`)
   - Geometries: Cartesian, r-z, triangles, prisms, hexagonal lattices,
     unstructured and locally refined meshes.
   - Fields by cell: group flux, moments, power density, material, absorber
     fraction, SPH factors, and temperature in coupled runs.
   - Transients: one file per saved time and a `.pvd` index, which ParaView
     shows as an animation.
   - A small `.vtu` writer of our own (NumPy only, compressed binary). PyVista
     stays optional (`garnet[viz]`), for `to_pyvista()` and quick plots.
4. **Tests**, each broken on purpose first
   - Power and reaction rates integrated from the file equal the solver's; cell
     volumes and orientation are right on every geometry; PyVista reads the files.
   - One case through every method gives the same field names, shapes and
     normalisation.
5. **Use it:** a user guide page, an HP-MR example with ParaView and PyVista,
   and the V&V scripts moved over step by step.

**Order:** after the solver commit and the HP-MR speed-up report. Steady states
first (steps 1 to 3), transients after them.

## Risks

- SP_N and SDP_N define their moments differently: the names in the file must say
  which one is written.
- Large files: 844,800 prisms with 11 groups are 74 MB of flux in float64. The
  export takes a selection of fields and groups and writes float32 by default.

## Open decisions

- S_N corner fluxes (three per triangle): cell averages first, corners later
  (recommended), or both from the start.
- Plotting: only a thin PyVista helper (recommended), or a set of standard plots.
