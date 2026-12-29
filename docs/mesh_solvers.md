# Unstructured-mesh solvers: discontinuity factors and SPN/SDPN

These are solver-level APIs on `garnet.mesh.MeshGrid`. `MeshModel` is the
model-API front end, for diffusion and SPN/SDPN (steady, adjoint and transient;
see [model_api.md](model_api.md#meshmodel--unstructured)); use the classes below
for face discontinuity factors (DFs)
or a mesh without vertices. All of them use the two-point flux (TPFA) of
`UnstructuredDiffusionSolver` on the same faces, and integrate reactions and
sources over the cell volumes.

## Assembly and Gmsh input

`read_gmsh(path, scale=1.0)` reads a Gmsh MSH 2.x ASCII file and assembles a
`Mesh` (`assemble_mesh` / `assemble_mesh_3d` do the same from node and cell
lists). Lengths are cm: `scale` multiplies every node coordinate, so a CAD
mesh in mm takes `scale=0.1` (in m, `100`); `MeshModel(path, scale=...)`
passes it on. MSH 4, binary files, higher-order elements and pyramids are
refused; export with `gmsh -format msh22`.

`extrude_mesh(mesh, z, tags=None)` turns a 2-D mesh into whole layers between
the increasing heights `z`. Cells may have any number of sides and the plane
may have hanging nodes; `assemble_mesh_3d` takes tetrahedra, prisms and
hexahedra only. Cells are numbered layer by layer from the bottom, each layer
in the order of the 2-D mesh.

- **Physical groups.** The first element tag, the physical group, is the
  cell tag. `$PhysicalNames` fills `mesh.physical_names` as
  `{name: (dim, tag)}` (dim `None` for an MSH 2.0 file). MSH 2 writes an
  element once per physical group it belongs to; the copies become one cell,
  whose `cell_tag` is the first group's, and `mesh.cell_groups` lists every
  group's cells. `MeshModel.assign(material, tag=...)` takes a group number
  or name and selects through `cell_groups`.
- **Planar meshes.** A 2-D mesh in a coordinate plane keeps its own two axes,
  unrotated and uncentred: (x, y), (x, z) or (y, z). A mesh in an oblique
  plane is expressed in an orthonormal basis fitted through its nodes (an
  isometry). `mesh.plane_frame = (origin, axes)` maps back to 3-D:
  `xyz = origin + coords @ axes`. A non-planar surface mesh is refused.
- **Face pairing.** Conforming faces pair by their node set. Non-conforming
  faces of different cells, of any size ratio, pair by overlap when their
  normals oppose and every vertex lies within 1e-3 of the smaller face size
  from the other face's line or plane, so node coordinates rounded off by the
  mesher still pair; overlaps and leftovers below 4e-3 of the face measure are
  dropped as round-off slivers.
- **Internal-boundary check.** After pairing, each boundary face is probed a
  short distance outside it. A probe that lands inside another cell, not a
  neighbour, means an unpaired interface or overlapping cells: the assembly
  raises `ValueError` with their count and first locations, since such a
  face would otherwise become an internal vacuum surface. A closed boundary
  surface around an unmeshed hole gives a `UserWarning` only (a void channel
  left out of the mesh can be intended; its surface takes the outer boundary
  law, which for vacuum is a black absorber). Hand-built meshes without face
  normals are not checked.

## Grid and boundary classes

`MeshGrid(mesh, boundary_conditions="vacuum", nonorthogonal_correction=True)`
holds the geometry shared by all groups and solves. Fields and fluxes are
per-cell vectors, `shape = (n_cells,)`.

`boundary_conditions` gives one class per boundary face. A scalar applies to
every face; a sequence follows `mesh.bfaces` order. A class is one of:

| Class | Diffusion | Mesh SPN/SDPN |
|---|---|---|
| `"vacuum"` | Robin, `alpha = 1/2` | Coupled Marshak (default), or Robin per moment with `marshak_vacuum=False` |
| `"reflective"` | No current | No current |
| `"zero-flux"` | `phi_s = 0` (leakage `S D/d`) | Same, per moment |
| a number `alpha >= 0` | Robin `J = alpha phi_s` (`inf` means zero flux, in a sequence too) | Robin per moment |

`MeshGrid(mesh, 0.5)` and `MeshGrid(mesh, alpha_boundary=0.5)` keep the earlier
scalar-Robin form. The solvers' `bc=` (or `boundary_conditions=`) overrides the
grid's classes. `TransientSolver` passes `bc=None` on a mesh grid, so the grid's
classes apply there (and so does the frozen reference loop,
`garnet.reference.diffusion_loop`).

A bare `Mesh` given to `MeshDiffusionEigenSolver` gets the non-orthogonal
correction, as `UnstructuredDiffusionSolver` does, and so do the mesh SPN/SDPN
solvers; pass `MeshGrid(mesh, ..., nonorthogonal_correction=False)` for the
plain two-point scheme.

Side distances `d_i`, `d_j` are the normal distances from the cell centroids to
the face. They come from the face normals and centres that `assemble_mesh`,
`assemble_mesh_3d` and `read_gmsh` record. A mesh may instead supply them in
`Mesh.face_distances` (`(n_faces, 2)`, i/j order); this overrides the geometry.
A hand-built mesh with neither splits `faces[f][3]` equally and has no
non-orthogonal correction.

## Discontinuity factors in mesh diffusion

| Argument | Shape | Order and meaning |
|---|---|---|
| `face_df` | `(G, n_interior_faces, 2)` | `face_df[g, f, 0]` belongs to cell `mesh.faces[f][0]`, `face_df[g, f, 1]` to `mesh.faces[f][1]` |
| `boundary_df` | `(G, n_boundary_faces)` | `mesh.bfaces` order |
| `bcf` | `(G, n_cells)` | Per-cell multiplier of the Robin coefficient of the boundary faces a cell owns (SPH-DF boundary factors) |

Factors are dimensionless, finite and positive; omitted factors are ones.
Lengths are cm (scale a mesh drawn in other units when reading it,
`read_gmsh(path, scale=...)`) and `D` in the same units.

- **Interface.** The corrected traces are continuous, `f_i phi_i,s = f_j phi_j,s`,
  and so is the normal current. Eliminating the traces gives the face current
  from i to j:

  `J = S (f_i phi_i - f_j phi_j) / (f_i d_i / D_i + f_j d_j / D_j)`

  with `S` the face measure (edge length in 2-D, area in 3-D). The same current
  leaves one cell and enters the other, so the scheme is conservative. Unit
  factors give the plain TPFA, bit for bit.
- **Boundary.** The corrected trace is `f_B phi_s`, with the Robin law
  `J = alpha f_B phi_s`. The face loss is `S a D / (D + a d)`, with
  `a = alpha * boundary_df * bcf[owner]`. Reflective faces carry no current
  and zero-flux faces give `S D / d`, whatever the factors.
- **Symmetry and solvers.** Equal factors on both sides of every face keep the
  matrix symmetric, and CG is the default. Unequal factors, or the
  non-orthogonal correction, make it nonsymmetric: the default becomes GMRES,
  and CG is rejected.
  `MeshGroupOperator.apply_transpose` is the exact transpose, so the adjoint
  eigenvalue solve works with unequal factors.

Where the factors are accepted:

- `MeshDiffusionEigenSolver(mesh_or_grid, materials, cell_material, face_df=, boundary_df=, bcf=)`
  (structured-solver framework: blends, `xs_update`, adjoint). Its transients
  (`TransientSolver` on a mesh) carry `bcf` only as the fifth element of
  `problem_at(t)`'s return, `(materials, cell_material, mix, weight, bcf)`
  (with `MeshModel.transient`, of `at(t)`'s). They do not carry
  `face_df`/`boundary_df`: `TransientSolver(..., bcf=...)`, non-unit
  `face_df`/`boundary_df` given to it, and a transient from an eigen solver
  with non-unit factors raise `garnet.Unsupported`; unit factors pass.
- `UnstructuredDiffusionSolver(mesh, materials, cell_material, ..., face_df=, boundary_df=)`
  (steady solver with the lagged correction).
- `MeshGroupOperator(xp, grid, D, removal, face_df=(n_faces, 2), boundary_df=(n_bfaces,))`
  and `MeshGrid.group_terms(...)` for one group.

## Mesh SPN and SDPN

`MeshSP1EigenSolver`, `MeshSP3EigenSolver` and `MeshSDP1EigenSolver` are the
common cases. `MeshSPNEigenSolver(..., order=0..3)` gives SP1/SP3/SP5/SP7 and
`MeshSDPNEigenSolver(..., order=1..3)` gives SDP1/SDP2/SDP3. They use the
coefficient tables of the structured `SPNEigenSolver`/`SDPNEigenSolver`, with
`MeshGroupOperator` as the spatial operator of every moment. As on Cartesian
grids, `marshak_vacuum` defaults to True wherever a face is `"vacuum"`: the
moments couple on those faces through the Marshak matrices, summed per owner
cell. The SDPN block is then nonsymmetric (GMRES by default; CG is rejected),
while SPN keeps a symmetric block on an orthogonal mesh. With `marshak_vacuum=False` each moment
takes its own Robin term on `"vacuum"` faces. The defaults equal the
Cartesian solvers' defaults on uniform rectangles (the triangular solvers
apply the coupled Marshak term by default too).

On a skewed or hanging-node mesh every moment carries the implicit
non-orthogonal correction, and the block is nonsymmetric (GMRES by default).
Its cell gradients are least-squares fits that include the boundary law. On a
coupled vacuum face the law is

    D_i n.grad U_i + sum_j g_ij (U_j + grad U_j . dx) = 0,

so in cells owning such a face the gradients of all moments are fitted
together (`MeshGrid.coupled_vacuum_correction`, a sparse matrix over those
cells). A linear field that satisfies the law has zero leakage to round-off,
and SP1 is mesh diffusion. SP3 on randomly distorted triangles (24 cm quarter
core, two groups) is 448, 137 and 33 pcm from the Cartesian limit with 512,
2,048 and 8,192 triangles.

`solve(adjoint=True)` solves the exact transpose, correction included.
`TransientSPNSolver` and `TransientSDPNSolver` take a `MeshGrid`, which
carries the boundary (leave `bc` unset); fixed and adaptive BDF, Crank-Nicolson
and theta run as on the structured grids.

## Mesh S_N

`MeshSNTransportSolver` (`MeshModel.steady(method="sn", transport=SN(...))`)
is a discrete-ordinates solver on convex polygons, hanging nodes included, and
on 3-D meshes made of whole layers of them (`Model.refine` and
`HexLattice.refine_mesh` without `axial=True`), on the CPU and the GPU. Scattering is isotropic; forward and adjoint.

- **`scheme="step"`** (the default until 2026-12-29): one unknown per cell, upwind, first order.
- **`scheme="scb"`** (default): simple corner balance, one unknown per polygon corner,
  second order. A hanging node is one more corner of the coarse cell, so the
  corners on both sides of a face match one to one and nothing is
  interpolated. A square with one hanging node has five corners.

SCB here is the form `TriSNTransportSolver` calls `scb_form="corner"`, its
default since 2026-12-29 (steady and transient, triangles and prisms, planes of
2D/1D, CPU and GPU); the two solvers agree to round-off. The former default,
`scb_form="cell"`, differs in two ways. The scattering and
fission source is taken corner by corner, not flat over the cell. In triangles
the faces between corners carry the mean of the three corners, not the average
of two, with which the scheme falls to first order on fine triangular meshes
(measured against the exact flux in an absorber).
`solver_kwargs={"tri_engine_scb": True}` gives that former form here. Error in k on a seven-hexagon
core with one drum, against the Richardson limit of the new form:

| lattice `refine` | "cell" form | "corner" form |
|---|---|---|
| 3 | -7881 pcm | -709 pcm |
| 6 | -2970 pcm | -102 pcm |
| 12 | -1122 pcm | -54 pcm |
| 24 | -412 pcm | -14 pcm |

On Cartesian cells neither scheme is the diamond difference of `Model`, so
`model.refine(levels=0)` does not give the structured S_N k; the difference
vanishes with the mesh. A 24 cm quarter core (12 cm of fuel in water, n x n
cells) with the outer quarter of the fuel split once, against diamond
difference on 128 x 128 cells:

| n | step, refined | SCB, refined | diamond difference, not refined |
|---|---|---|---|
| 8 | -11136 pcm | 236 pcm | -160 pcm |
| 16 | -5765 pcm | 71 pcm | -39 pcm |
| 32 | -2885 pcm | 15 pcm | -9 pcm |

**On a plain Cartesian core the structured S_N of `Model` stays the better
choice.** Mesh S_N is for geometry it cannot represent. Use SCB: step needs
far finer meshes for the same answer. SCB has about four times the unknowns on
squares: on 24,768 cells, 36 ordinates and two groups,
52 s and 1.8 GB against 13 s and 1.0 GB for step (one thread).

Boundary faces are `"vacuum"` or `"reflective"`. A reflective face must map the
ordinates onto themselves: its normal lies at a multiple of 180/`n_azi`
degrees, which x and y always do. Other faces raise `ValueError`.

Convex cells in two dimensions have an upwind order for every direction. On
the CPU each ordinate's matrix is factorized once in that order without fill
(`SN(engine="lu")`). On the GPU the cells of equal upwind depth are solved
together over all ordinates (`engine="levels"`, also available on the CPU);
both give the same k to round-off. The
within-group problem (scalar flux and the reflective faces' incoming flux) is
solved by GMRES, preconditioned by two-point diffusion, which also estimates
the error: with little leakage and absorption the residual alone is far below
it. A CMFD eigenproblem follows every outer, on the mesh cells up to 5000 of
them, else on square blocks of cells (`solver_kwargs={"cmfd_cells": n}`: at most
n blocks). What a CMFD cell leaves alone, the shape inside a block or between
the corners of an SCB cell, is Anderson-mixed. The block size changes the
cost, not the answer. DSA and CMFD run on the host.

**3-D.** Each prism has the corners of its polygon, twice along the axis
(`axial_corners=2`, default) or once. The quadrature then covers both
hemispheres. A refined triangle-prism core has the k of `TriSNTransportSolver` with
`scb_form="corner"` when no cell is split. Meshes with split layers and general
tetrahedral or hexahedral meshes raise `ValueError`. The level sweep keeps one
corner block per cell shape, ordinate and total cross section. The LU factors
of the within-group diffusion preconditioner fill in on large 3-D meshes, so above 3000
cells it is two algebraic multigrid V-cycles (`solver_kwargs={"dsa_solver": "lu" |
"amg"}`; needs `pyamg`, else LU). On 24,768 boxes in two groups this took the
solve from 13.6 s to 4.8 s, with the same k.

### 2D/1D on refined planes

`steady("sn-2d1d", transport=SN2D1D(...))` on the same 3-D meshes
(`MeshSN2D1DSolver`) runs planar S_N in every layer, hanging nodes included, and one
of the axial closures of `TriSN2D1DSolver`:

```python
core = lattice.extrude(200.0, 20, boundary="vacuum")
mesh = core.refine_mesh("drums", levels=1)
r = mesh.steady("sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=12, scheme="scb", axial="sp3",
                                            axial_discretization="nodal"))
```

On a mesh without split cells k agrees with the triangular 2D/1D solver to
1e-6 pcm for every closure (SCB with `tri_engine_scb`). Its own SCB takes the source and
the axial leakage corner by corner. Side faces may be mirrors, two facing ones
included; the axial ends take one law each, vacuum or reflective. Scattering is
isotropic and there is no adjoint. `transient(method="sn-2d1d")` takes the
finite-difference diffusion closure only.

**Transients.** `MeshModel.transient(method="sn", transport=SN(...))` marches with
every S_N time scheme (not FTM), event and step control. Fission source and
precursors are kept corner by corner with SCB. A step CMFD on the steady
solver's CMFD cells accelerates each step.

Tests: `tests/verification/test_mesh_sn.py`, `test_mesh_sn_3d.py`,
`test_mesh_sn_transient.py`.

## Volume-weighted power iteration

On a `MeshGrid`, power iteration integrates the fission source with the cell
volumes (`grid.integration_weights`): the `k` update, the source change, the
normalization and the Anderson inner products. The eigenvalue is unchanged.
The flux is normalized to a volume-mean fission source of 1 (the structured
grids keep a cell-mean of 1).

## Limits

- **Non-orthogonal correction.** It is refused with unequal `face_df` sides,
  because corrected gradients for a trace jump are not implemented. Equal
  factors cancel in the face weight, and `boundary_df` (like `bcf`)
  multiplies the Robin coefficient, so both work with the correction. Use
  `MeshGrid(..., nonorthogonal_correction=False)` or
  `UnstructuredDiffusionSolver(..., nonorthogonal_correction=False)`: this is
  the conservative TPFA approximation, which is inconsistent on skewed meshes.
- **Mesh SPN/SDPN on thin cells.** The within-group solves are preconditioned
  with a sparse LU per group on 2-D meshes (`block_preconditioner="auto"`; on a
  GPU only when the largest cell is 1000 times the smallest, factorized and
  solved on the host). `"jacobi"` is the former diagonal one, which does not
  converge with 48 absorber rings in a B4C drum arc. 3-D meshes and time steps
  still use Jacobi.
- **Mesh SPN/SDPN.** No face or boundary DFs, `bcf` or `df`; no `active` or
  hybrid masks; no `spn_precondition`; no symmetrizing congruence.
- **Transients.** Mesh transients are SPN/SDPN (above) and diffusion (`TransientSolver` with
  `group_operator=MeshGroupOperator, eig_solver=MeshDiffusionEigenSolver`,
  or `MeshModel.transient`). Precursor drift (`PrecursorFlow`) needs a `Grid`
  or a `TriGrid` and raises `garnet.Unsupported` on a mesh.
- **Masks.** A mesh has no inactive cells. Expose boundary faces explicitly
  and give them a class.

## Rectilinear meshes without vertices

`garnet.nodal_mesh.build_rectilinear_mesh_3d(x_edges, y_edges, z_edges, active_mask=, tags=)`
returns a `Mesh` and a topology dictionary for a masked Cartesian grid.
`active_mask` and `tags` are `(nx, ny, nz)` arrays, and the face sides are
numbered x−, x+, y−, y+, z−, z+ (`topology["side_names"]`), the conventions of
`garnet.adf` and `Grid`. The contributed version used `(nz, ny, nx)` and
x−, y−, x+, y+; arrays built for that order swap x+ with y−. The
mesh carries cell volumes, exact half-width `face_distances` and no vertices,
so it drives the finite-volume operators but not vertex-based export. Boundary
faces lie on the outer box or next to inactive cells
(`topology["boundary_outer_box"]`, `topology["boundary_masked"]`); the caller
chooses their classes.

```python
import numpy as np
from garnet import MeshDiffusionEigenSolver, MeshSP3EigenSolver
from garnet.nodal_mesh import build_rectilinear_mesh_3d

# materials: [fuel, water] as garnet.Material
edges = np.array([0., 10., 20., 25.])                # cm, unequal widths
mask = np.ones((3, 3, 2), dtype=bool)                # (nx, ny, nz), as Grid.shape
mask[2, 2, :] = False                                # an inactive corner column
tags = np.zeros(mask.shape, dtype=int)
tags[2, :, :] = 1                                    # outer x column is water
mesh, topology = build_rectilinear_mesh_3d(edges, edges, [0., 30., 60.],
                                           active_mask=mask, tags=tags)
specs = ["vacuum" if outer else "reflective"
         for outer in topology["boundary_outer_box"]]

face_df = np.ones((2, len(mesh.faces), 2))           # [g, f, 0] -> mesh.faces[f][0]
i, j = topology["face_owners"].T
water = mesh.cell_tag == 1
face_df[:, water[i] & ~water[j], 0] = 1.1            # water side of fuel/water faces
face_df[:, ~water[i] & water[j], 1] = 1.1

diffusion = MeshDiffusionEigenSolver(mesh, materials, mesh.cell_tag,
                                     boundary_conditions=specs, face_df=face_df).solve()
sp3 = MeshSP3EigenSolver(mesh, materials, mesh.cell_tag, boundary_conditions=specs,
                         marshak_vacuum=True).solve()
```

The checks are listed in
[verification_validation.md](verification_validation.md#core-numerical-verification).
