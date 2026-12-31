"""Postprocessing of steady states: one view of every solver's result, the
basic results as a dictionary, JSON or CSV, and the fields as a VTK file.

:func:`steady_view` takes the :class:`~garnet.ReactorResult` of any
``steady(method)`` or the result of a low-level solver with its problem, and
returns a :class:`SteadyView`::

    result = model.steady("sp3")
    result.to_vtk("core.vtu", total_power=2e6)       # ParaView, PyVista
    view = garnet.steady_view(result)
    view.basic_results(total_power=2e6)["peaking"]
    view.to_json("core.json")

Groups count from 0, in the file names too (``flux_g0`` is ``flux[0]``).
"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import _vtu
from .backend import asnumpy, device_name
from .grid import Grid
from .hexraster import TriRaster, hex_site_xy, point_sites
from .mesh import Mesh, MeshGrid
from .model import ReactorResult, TransientModelResult, _diagnostics
from .pin_power import peaking, tri_cell_vertices
from .power import fission_energy_xs
from .tri import TriGrid

_TRANSPORT = ("sn", "sn-2d1d", "hybrid-sn")
NORMALIZATIONS = ("production", "solver")
FIELDS = ("flux", "power", "material", "absorber", "sph", "moments", "angular")

MOMENT_DEFINITION = (
    "phi_l(r) = integral of P_l(mu) psi dmu, l = 0, 2, 4, ..., without the factor (2l+1), "
    "as in psi = sum_l (2l+1)/2 phi_l P_l(mu); phi_0 is the scalar flux. In more than one "
    "dimension mu is the direction of the simplified-PN substitution, so phi_l (l > 0) is "
    "not a component of the angular flux.")


# ------------------------------------------------------------------ geometry
def _compact(points, connectivity):
    """Drop the points no cell uses."""
    used, connectivity = np.unique(connectivity, return_inverse=True)
    return points[used], connectivity.reshape(-1)


def _uniform(points, nodes, kind):
    """Cells of one type from their node table (n_cells, corners)."""
    points, connectivity = _compact(points, nodes)
    return _oriented(_vtu.Cells(points, connectivity,
                                np.arange(1, len(nodes) + 1) * nodes.shape[1],
                                np.full(len(nodes), kind)))


def _oriented(cells):
    """Corner orders as VTK defines them, whatever the mesh used: tetrahedra
    and hexahedra right-handed, the first triangle of a wedge with its normal
    out of the cell. (VTK 9.7 takes the opposite wedge as positive, 9.3 to 9.6
    and the format's description this one: measured 2026-12-30. Only the sign
    of a volume VTK computes itself depends on it, so use ``volume``.)"""
    for kind, corners, flipped, sign in (
            (_vtu.TETRA, 4, (0, 2, 1, 3), 1.0),
            (_vtu.HEXAHEDRON, 8, (4, 5, 6, 7, 0, 1, 2, 3), 1.0),
            (_vtu.WEDGE, 6, (3, 4, 5, 0, 1, 2), -1.0)):
        ends = cells.offsets[cells.types == kind]
        if not len(ends):
            continue
        at = ends[:, None] - corners + np.arange(corners)
        nodes = cells.connectivity[at]
        p = cells.points[nodes]
        up = p[:, 3 if corners != 8 else 4] - p[:, 0]
        # hexahedra: the first face's diagonals, for any convex quadrilateral
        base = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) if corners != 8 else
                np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
        wrong = sign * np.einsum("cd,cd->c", base, up) < 0.0
        cells.connectivity[at[wrong]] = nodes[wrong][:, flipped]
    return cells


def _grid_cells(grid, active, planar):
    """Cartesian boxes, or quadrilaterals: of an x-y ``planar`` grid, and of
    an r-z grid in its half plane (x = r, y = 0, z)."""
    i, j, k = np.nonzero(active)
    edges = [np.arange(n + 1) * d for n, d in zip(grid.shape, grid.spacing)]
    if grid.geometry == "cylindrical":
        corners, edges[1] = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], np.zeros(2)
    else:
        corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        if planar:
            edges[2] = np.zeros(2)
        else:
            corners += [(a, b, 1) for a, b, _ in corners]
    points = np.stack(np.meshgrid(*edges, indexing="ij"), axis=-1).reshape(-1, 3)
    a, b, c = np.array(corners).T
    nodes = np.ravel_multi_index((i[:, None] + a, j[:, None] + b, k[:, None] + c),
                                 tuple(n + 1 for n in grid.shape))
    return _uniform(points, nodes, _vtu.QUAD if len(corners) == 4 else _vtu.HEXAHEDRON)


def _tri_cells(grid, active, raster):
    """Triangles or prisms in the frame of the core's raster; without one, in
    the frame :meth:`garnet.TriReactor.refine` uses (rhombus (0, 0) at the
    origin, rows along y)."""
    rows, cols = grid.shape[:2]
    if raster is None:
        raster = TriRaster(np.zeros((rows, cols, 2), int), grid.side, (1, 1))
    if (np.shape(raster.material_map)[:2] != (rows, cols)
            or not math.isclose(raster.side, grid.side, rel_tol=1e-9)):
        raise ValueError("the raster and the grid are not the same lattice")
    index = np.nonzero(active)
    r, c, t = index[:3]
    # (row, column) of the corners, in the order of tri_cell_vertices
    corner = np.array([[(0, 0), (0, 1), (1, 0)], [(0, 1), (1, 0), (1, 1)]])[t]
    nodes = (r[:, None] + corner[..., 0]) * (cols + 1) + c[:, None] + corner[..., 1]
    plane = np.zeros(((rows + 1) * (cols + 1), 3))
    plane[nodes.reshape(-1), :2] = tri_cell_vertices(raster)[r, c, t].reshape(-1, 2)
    nodes[t == 1] = nodes[t == 1][:, [0, 2, 1]]              # counter-clockwise as t = 0
    if len(index) == 3:
        return _uniform(plane, nodes, _vtu.TRIANGLE)
    levels = grid.nz + 1
    points = np.repeat(plane, levels, axis=0)
    points[:, 2] = np.tile(np.arange(levels) * grid.dz, len(plane))
    low = nodes * levels + index[3][:, None]
    return _uniform(points, np.concatenate([low, low + 1], axis=1), _vtu.WEDGE)


def _mesh_cells(mesh):
    """The cells of a :class:`~garnet.Mesh`: polygons in the plane, or
    tetrahedra, hexahedra and upright prisms on any polygon."""
    counts = np.fromiter(map(len, mesh.cells), np.int64, mesh.n_cells)
    if counts.min() < 3 or not len(mesh.coords):
        raise ValueError("this mesh has no cell vertices (garnet.nodal_mesh): it cannot be "
                         "written as a VTK file")
    connectivity = np.fromiter((n for cell in mesh.cells for n in cell), np.int64, counts.sum())
    points = np.asarray(mesh.coords, float)
    if points.shape[1] == 2:
        # a planar mesh of a 3-D file goes back where the file has it
        origin, axes = mesh.plane_frame or (np.zeros(3), np.eye(3)[:2])
        points = origin + points @ axes
        types = np.full(len(counts), _vtu.POLYGON)
        types[counts == 3], types[counts == 4] = _vtu.TRIANGLE, _vtu.QUAD
    else:
        types = np.full(len(counts), _vtu.POLYHEDRON)
        for n, kind in ((4, _vtu.TETRA), (6, _vtu.WEDGE), (8, _vtu.HEXAHEDRON)):
            types[counts == n] = kind
    points, connectivity = _compact(points, connectivity)
    cells = _oriented(_vtu.Cells(points, connectivity, np.cumsum(counts), types))
    solids = np.flatnonzero(types == _vtu.POLYHEDRON)
    if len(solids):                    # extrude_mesh: the bottom nodes, then the top ones
        faces, ends = [], np.full(len(counts), -1)
        for c in solids:
            low, top = cells.connectivity[cells.offsets[c] - counts[c]:cells.offsets[c]
                                          ].reshape(2, -1).tolist()
            sides = [(low[i - 1], low[i], top[i], top[i - 1]) for i in range(len(low))]
            faces.append(len(sides) + 2)
            for face in (low, top, *sides):
                faces += [len(face), *face]
            ends[c] = len(faces)
        cells.faces, cells.face_offsets = np.array(faces), ends
    return cells


# ---------------------------------------------------------------------- view
def steady_view(result, problem=None, *, materials=None, material_map=None, active=None,
                mix_material=None, mix_weight=None, raster=None, method=None, adjoint=False,
                solver=None, sph=None, pitch=None, assemblies=None):
    """The :class:`SteadyView` of a steady result.

    result : the result of any ``steady(method)``; or what a low-level solver
        returned (:class:`~garnet.Result`, :class:`~garnet.SNResult`,
        :class:`~garnet.TriSN2D1DResult`, :class:`~garnet.MeshResult`), with
        ``problem``, a model or the :class:`~garnet.Grid`,
        :class:`~garnet.TriGrid`, :class:`~garnet.Mesh` or
        :class:`~garnet.MeshGrid` of the solve (default: the grid of
        ``solver``). With a grid or a mesh, ``materials``, ``material_map``,
        ``active``, ``mix_material`` and ``mix_weight`` are those given to the
        solver, and ``raster`` places a triangular grid
        (:class:`garnet.hexraster.TriRaster`).
    sph : a :class:`~garnet.SphResult` whose regions are the materials of
        ``result`` (``model.sph(...)``): its factors join the results and fields.
    pitch : hexagon pitch (cm) that sorts the cells into assemblies; known
        for a :class:`~garnet.HexLattice`.
    assemblies : instead, an integer per cell, -1 outside every assembly.
    """
    if isinstance(result, TransientModelResult):
        raise TypeError("a transient: use garnet.transient_view(result), or pass its .steady")
    if not isinstance(result, ReactorResult):
        if not (hasattr(result, "k_eff") and hasattr(result, "flux")):
            raise TypeError(f"{type(result).__name__} is not the result of a steady solve"
                            + ("; pass it as sph=" if hasattr(result, "factors") else ""))
        problem = getattr(solver, "grid", None) if problem is None else problem
        result = _wrapped(result, problem, materials, material_map, active, mix_material,
                          mix_weight, raster, method, adjoint, solver)
    elif any(x is not None for x in (problem, materials, material_map, active, mix_material,
                                     mix_weight, raster, method, solver)) or adjoint:
        raise ValueError("a ReactorResult carries its own problem: pass only sph, pitch or "
                         "assemblies with it")
    return SteadyView(result, sph=sph, pitch=pitch, assemblies=assemblies)


def _wrapped(raw, problem, materials, material_map, active, mix_material, mix_weight, raster,
             method, adjoint, solver):
    """A low-level result as a :class:`~garnet.ReactorResult`."""
    model = None
    if hasattr(problem, "_wrap_result"):
        given = (materials, material_map, active, mix_material, mix_weight, raster)
        if any(x is not None for x in given):
            raise ValueError("a model carries its own materials, maps and raster")
        model, materials = problem, problem.materials
        material_map, active = problem.material_map, getattr(problem, "active", None)
        mix_material = getattr(problem, "mix_material", getattr(problem, "_mix_material", None))
        mix_weight = getattr(problem, "mix_weight", getattr(problem, "_mix_weight", None))
        problem = getattr(problem, "grid", None) or problem.mesh
    grid = None
    if isinstance(problem, (Mesh, MeshGrid)):
        mesh = getattr(problem, "mesh", problem)
        shape, volumes = (mesh.n_cells,), np.asarray(mesh.area, float)
        model = model or SimpleNamespace(mesh=mesh)
    elif isinstance(problem, (Grid, TriGrid)):
        grid, shape = problem, tuple(problem.shape)
        volumes = grid.cell_volumes if isinstance(grid, Grid) else grid.cell_volume
        model = model or SimpleNamespace(raster=raster)
    else:
        raise TypeError("problem must be a model, a Grid, a TriGrid or a Mesh, not "
                        f"{type(problem).__name__}")
    if materials is None:
        raise ValueError("the low-level results do not hold their materials: pass materials= "
                         "(and material_map=)")
    materials = list(materials) if isinstance(materials, (list, tuple)) else [materials]
    if material_map is None and len(materials) > 1:
        raise ValueError("material_map is required with several materials")

    def cellwise(values, default):
        return default if values is None else np.asarray(asnumpy(values)).reshape(shape)
    if active is not None and np.size(active) != np.prod(shape):
        active = np.repeat(np.asarray(active, bool)[..., None], shape[-1], axis=-1)   # 2D/1D
    flux = np.asarray(asnumpy(raw.flux))
    sweeps = getattr(raw, "n_sweeps", None)
    out = ReactorResult(
        k_eff=raw.k_eff, converged=raw.converged, outer_iterations=raw.outer_iterations,
        inner_iterations=getattr(raw, "inner_iterations", None),
        solve_seconds=raw.solve_seconds, device=getattr(raw, "device", None),
        method=method or type(solver or raw).__name__, materials=materials,
        flux=flux.reshape((len(flux),) + shape),
        cell_material=cellwise(material_map, np.zeros(shape, int)), cell_volume=volumes,
        active=cellwise(active, None), adjoint=adjoint, grid=grid, model=model,
        mix_material=cellwise(mix_material, None), mix_weight=cellwise(mix_weight, None))
    out.raw, out.solver, out.sweeps = raw, solver, sweeps
    out._solve_device = _solver_device(solver)
    return out


def _solver_device(solver):
    """Name of the device a solver runs on, or None."""
    xp = getattr(solver, "xp", None) or getattr(getattr(solver, "planar", None), "xp", None)
    return None if xp is None else device_name(xp)


class SteadyView:
    """The same attributes for every steady result (made by :func:`steady_view`).

    result : the :class:`~garnet.ReactorResult` behind the view; its numbers
        are not changed.
    k_eff, reactivity_pcm, converged, method, adjoint : of the solve.
    outer_iterations, inner_iterations, sweeps : ``inner_iterations`` is None
        for the S_N methods, ``sweeps`` for the others (and for hybrid S_N,
        which does not count them).
    solve_seconds, timings : wall time, and its parts where the solver has them.
    k_history : k after every outer iteration, or None.
    device, precision : the device, and the dtype of the returned flux.
    flux : (G, *cells) host scalar flux as the solver normalised it.
    volumes, active, material_map, mix_material, mix_weight : (*cells), the
        last two None without volume mixing; volumes in cm3.
    materials : the materials of the solved state.
    """

    def __init__(self, result, *, sph=None, pitch=None, assemblies=None):
        self.result = result
        raw = getattr(result, "raw", None)
        self.k_eff, self.reactivity_pcm = result.k_eff, result.reactivity_pcm
        self.converged, self.adjoint = result.converged, bool(result.adjoint)
        self.method, self.sweeps = result.method, result.sweeps
        self.outer_iterations = int(result.outer_iterations)
        transport = self.method in _TRANSPORT or self.sweeps is not None
        self.inner_iterations = None if transport else result.inner_iterations
        self.solve_seconds = float(result.solve_seconds)
        self.timings = dict(getattr(raw, "timings", None) or {})
        history = getattr(raw, "k_history", None)
        self.k_history = [float(k) for k in history] if history is not None and len(history) else None
        self.device = getattr(result, "_solve_device", None) or result.device
        self.flux, self.n_groups = result.flux, result.n_groups
        self.precision = str(self.flux.dtype)
        self.volumes, self.active = result.cell_volumes, result._active
        self.materials, self.material_map = result._materials, result._material_map
        self.mix_material, self.mix_weight = result._mix_material, result._mix_weight
        self.sph = sph
        if sph is not None and len(sph.factors) != len(self.materials):
            raise ValueError(f"sph has {len(sph.factors)} regions, the result "
                             f"{len(self.materials)} materials: they must be the same")
        self._pitch = getattr(result.model, "lattice_pitch", None) if pitch is None else pitch
        self._assemblies = assemblies
        self._cells = None
        # (G, *cells) ratio a temperature feedback puts on the fission cross
        # sections (coupled states, garnet.postprocess_transient)
        self._fission_scale = None

    # ---- geometry ---------------------------------------------------------
    @property
    def shape(self):
        return self.flux.shape[1:]

    @property
    def geometry(self):
        """``"cartesian"``, ``"r-z"``, ``"triangular"`` or ``"mesh"``."""
        grid = self.result.grid
        if grid is None:
            return "mesh"
        if isinstance(grid, TriGrid):
            return "triangular"
        return "r-z" if grid.geometry == "cylindrical" else "cartesian"

    @property
    def cells(self):
        """The active cells in VTK layout (:class:`garnet._vtu.Cells`), in the
        order of ``field[view.active]``."""
        if self._cells is None:
            grid, model = self.result.grid, self.result.model
            if grid is None:
                self._cells = _mesh_cells(model.mesh)
            elif isinstance(grid, TriGrid):
                self._cells = _tri_cells(grid, self.active, getattr(model, "raster", None))
            else:
                planar = grid.shape[2] == 1 and getattr(model, "ndim", 2) < 3
                self._cells = _grid_cells(grid, self.active, planar)
        return self._cells

    def _layers(self):
        """(layer of every active cell, bottoms, tops), or None: a 2-D core or
        cells that do not form whole layers."""
        low = self.cells.reduce_vertices(np.minimum)[:, 2]
        high = self.cells.reduce_vertices(np.maximum)[:, 2]
        tol = 1e-6 * max(float(np.ptp(self.cells.points[:, 2])), 1e-300)
        z = np.sort(low)
        bottoms = z[np.concatenate([[True], np.diff(z) > tol])]
        layer = np.searchsorted(bottoms, low + tol) - 1
        tops = np.full(len(bottoms), -np.inf)
        np.maximum.at(tops, layer, high)
        if len(bottoms) < 2 or np.any(tops[:-1] > bottoms[1:] + tol):
            return None
        return layer, bottoms, tops

    def _assembly_cells(self):
        """(assembly of every active cell, names, centres), or None."""
        if self._assemblies is not None:
            ids = np.asarray(self._assemblies)
            if ids.size != self.active.size or not np.issubdtype(ids.dtype, np.integer):
                raise ValueError(f"assemblies must hold one integer per cell {self.shape}")
            ids = ids.reshape(self.shape)[self.active]
            present, index = np.unique(ids, return_inverse=True)
            index = index.reshape(-1) - int(present[0] < 0)          # -1 stays -1
            return index, [str(i) for i in present if i >= 0], None
        if self._pitch is None:
            return None
        if self.geometry not in ("triangular", "mesh"):
            raise ValueError("pitch is that of a hexagonal lattice; on this geometry give "
                             "the assemblies as an integer map")
        if self.geometry == "triangular" and getattr(self.result.model, "raster", None) is None:
            raise ValueError("pitch needs the raster that places the triangles")
        sites = np.stack(point_sites(self.cells.vertex_mean[:, :2], self._pitch), axis=1)
        present, index = np.unique(sites, axis=0, return_inverse=True)
        return (index.reshape(-1), [f"({r}, {c})" for r, c in present],
                [hex_site_xy(int(r), int(c), self._pitch) for r, c in present])

    # ---- fields -----------------------------------------------------------
    def power_density(self, total_power=None):
        """Power density (*cells), W/cm3 at ``total_power`` W in the modelled
        domain; without it, per cm3 for a total power of 1."""
        return self._fission_result().power_density(1.0 if total_power is None else total_power)

    def _fission_result(self):
        """The result whose flux gives the fission rates with the tabulated
        cross sections: its own, or with the feedback's ratio in it."""
        if self._fission_scale is None:
            return self.result
        out = copy.copy(self.result)
        out.flux, out._report_values = self.flux * self._fission_scale, None
        return out

    def flux_scale(self, normalization="production"):
        """Factor from ``flux`` to a normalisation all methods share:
        ``"production"``, one fission neutron produced per second in the
        modelled domain (of a 2-D core, its thickness); ``"solver"``, 1.
        An adjoint flux has no such scale and keeps the solver's."""
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if normalization == "solver" or self.adjoint:
            return 1.0
        return 1.0 / sum(row[2] for row in self.result._material_stats)

    def absorber_fraction(self):
        """(*cells) volume fraction of the material mixed into a cell: of the
        absorber, in a control drum. None without volume mixing. Cells filled
        with an absorber as their own material are not counted."""
        if self.mix_material is None:
            return None
        out = np.where(self.mix_material >= 0, self.mix_weight, 0.0)
        model = self.result.model
        rims = getattr(model, "drum_rims", None) or getattr(model, "_drum_rims", None)
        if rims is not None and rims.outside_share:
            # on the rim the mixed material holds some of what surrounds the drum
            share = np.zeros(max(len(self.materials), max(rims.outside_share) + 1))
            share[list(rims.outside_share)] = list(rims.outside_share.values())
            out = out * (1.0 - share[self.material_map])
        return out

    def moments(self):
        """(G, M, *cells) even Legendre moments phi_0, phi_2, ... of an SP_N
        or SDP_N solve, normalised as ``flux``.

        They come from the last state of the solver, so the solve needs
        ``steady(method, keep_solver=True)``; the iteration is not touched.
        Both families solve for pseudo-moments
        U_i = (2i-1) phi_(2i-2) + 2i phi_(2i), i = 1..M, without the last
        phi_(2M), some orders in a symmetrised basis; this undoes both. The
        definition of phi_l is :data:`MOMENT_DEFINITION` for SP_N and SDP_N
        alike, the two families close the equations differently. Diffusion
        results, adjoints and hybrid masks have none; S_N and 2D/1D results
        have others, :meth:`angular_moments`.
        """
        from .solver import SDPNEigenSolver
        from .spn import _SDPN_C, _congruence_transform, _diag_similarity
        solver = self.result.solver
        if self.adjoint:
            raise ValueError("moments of a forward solve only")
        if solver is None and self.method.startswith(("sp", "sdp")):
            raise ValueError("the moments are read from the solver: solve with "
                             "steady(method, keep_solver=True)")
        if not isinstance(solver, SDPNEigenSolver):
            raise ValueError(f"method {self.method!r} returns no angular moments phi_l (SP_N "
                             "and SDP_N do; S_N and 2D/1D: angular_moments())")
        if solver.hybrid_mask is not None:
            raise ValueError("moments are not defined outside a hybrid mask")
        order = solver._order
        coeffs = _SDPN_C if solver._coeffs is None else solver._coeffs
        if not solver._symmetrize:
            basis = np.eye(order + 1)
        elif solver._diag_sym:                               # V = diag(r) U
            basis = np.diag(1.0 / np.array(_diag_similarity(coeffs[order])))
        else:                                                # U = S V
            basis = _congruence_transform(order, solver._coeffs)["S"]
        i = np.arange(order + 1)
        to_u = np.diag(2.0 * i + 1.0) + np.diag(2.0 * i[1:], 1)
        weights = np.linalg.solve(to_u, basis)
        out = np.stack([np.tensordot(weights, np.asarray(asnumpy(state), float), axes=1)
                        for state in solver.state])
        flux = np.asarray(self.flux, float)
        if np.abs(out[:, 0] - flux).max() > 1e3 * np.finfo(self.flux.dtype).eps * np.abs(flux).max():
            raise ValueError("the solver no longer holds the state of this result (it was "
                             "used for another solve)")
        return out

    def angular_moments(self, order=2, *, tolerance=None):
        """Cell-averaged moments of the angular flux of an S_N or 2D/1D solve,
        ``{name: (G, *cells)}``, normalised as ``flux``:

        ``current`` : (G, 3, *cells), the net current J_x, J_y, J_z;
        ``R20, R2c1, R2s1, R2c2, R2s2`` : with ``order=2`` (default) the real
        spherical harmonics (:data:`garnet._angular_moments.DEFINITION`), and
        so on up to ``order``. The axes are those of the VTK file. In 2-D the
        moments odd in z are zero and left out (J_z = 0).

        They are sums over the solver's ordinates of one more sweep per group
        (a few with Cartesian mirrors) with its converged source, scattering
        of every order included, so the
        solve needs ``steady(method, keep_solver=True)``; neither it nor its
        result changes. 2D/1D (order 1 or 2) has J_x, J_y, R2c2 and R2s2 from
        the planar S_N and J_z from the axial solver, the mean of a cell's two
        face currents; it does not define the others.

        These are not the ``phi2`` of :meth:`moments`: only in a slab does that
        one equal a moment of the angular flux, R20 along z and
        (sqrt(3) R2c2 - R20) / 2 along x.

        The zeroth moment of the sweeps must be ``flux`` within ``tolerance``
        of the group's largest flux (default 10 times the ``tol_source`` of the
        solve), else it raises.
        """
        from ._angular_moments import angular_moments
        solver = self.result.solver
        if self.method.startswith(("diffusion", "sp", "sdp", "hybrid")):
            raise ValueError(f"method {self.method!r} has no moments of the angular flux: S_N and "
                             "2D/1D do (SP_N and SDP_N: moments())")
        if self.adjoint:
            raise ValueError("moments of a forward solve only")
        if not self.converged:
            raise ValueError("the moments need a converged solve")
        if solver is None:
            raise ValueError("the moments are swept by the solver: solve with "
                             "steady(method, keep_solver=True)")
        if tolerance is None:
            tolerance = 10.0 * (getattr(self.result, "_tol_source", None) or 1e-6)
        return angular_moments(solver, self.flux, self.k_eff, order, tolerance)[0]

    # ---- basic results ----------------------------------------------------
    def basic_results(self, total_power=None, *, pins=None):
        """The basic results as a dictionary of plain Python values.

        total_power : W in the modelled domain; adds the powers in W to the
            power fractions.
        pins : arguments of :meth:`garnet.ReactorResult.pin_powers` as a
            mapping (``sites``, ``pin_centres``, ``form``, ``pin_kind``,
            ``layer``), for the pin powers relative to the mean fuel pin.

        ``peaking["power"]`` is the largest power density over the
        volume average of the cells that produce power. ``layers`` and
        ``assemblies`` appear where the geometry has them, ``sph`` with an
        :class:`~garnet.SphResult`. An adjoint has no balance and no powers;
        nor has the balance of a solve with ``xs_update``, whose cross
        sections the result does not hold.
        """
        active, volumes = self.active, self.volumes[self.active]
        out = dict(
            k_eff=self.k_eff, reactivity_pcm=self.reactivity_pcm, converged=self.converged,
            method=self.method, adjoint=self.adjoint, device=self.device,
            precision=self.precision, geometry=self.geometry, n_groups=self.n_groups,
            n_cells=int(active.sum()), volume_cm3=float(volumes.sum()),
            outer_iterations=self.outer_iterations, inner_iterations=self.inner_iterations,
            sweeps=self.sweeps, solve_seconds=self.solve_seconds)
        out["peaking"] = {"thermal_flux": self.result.peaking}
        if not self.adjoint:
            if not self.result._external_xs:
                out["balance"] = {"absorbed_fraction": self.result.absorbed_fraction,
                                  "leakage_fraction": self.result.leakage_fraction}
            self._add_power(out, total_power, volumes, pins)
        elif total_power is not None or pins is not None:
            raise ValueError("an adjoint result has no power")
        if self.sph is not None:
            out["sph"] = self._sph_results()
        return _plain(out)

    def _add_power(self, out, total_power, volumes, pins):
        density = self.power_density()[self.active]
        power = density * volumes
        out["peaking"]["power"] = density.max() / (power.sum() / volumes[density > 0.0].sum())
        energy, out["power_from"] = fission_energy_xs(self.materials)
        out["total_power_W"] = total_power

        def row(fraction, **named):
            watts = {} if total_power is None else {"power_W": fraction * total_power}
            return dict(named, power_fraction=fraction, **watts)
        # the split of mixed cells is that of the material table; the names
        # carry the material index through it
        def split(xs):
            relabelled = [m.replace(nu_sigma_f=x, name=str(i))
                          for i, (m, x) in enumerate(zip(self.materials, xs))]
            return _diagnostics(relabelled, self.material_map,
                                self._fission_result().flux.reshape(self.n_groups, -1),
                                self.volumes.reshape(-1),
                                self.active.reshape(-1), mix_material=self.mix_material,
                                mix_weight=self.mix_weight)[2]
        production = {int(r[0]): r[3] for r in split([m.nu_sigma_f for m in self.materials])}
        out["materials"] = [
            row(fraction, index=int(i), name=self.materials[int(i)].name or f"material {i}",
                volume_cm3=share * volumes.sum(), production_fraction=production[int(i)])
            for i, share, _, fraction in split(energy)]
        layers = self._layers()
        if layers is not None:
            layer, low, high = layers
            shares = np.bincount(layer, power, len(low))
            out["layers"] = [row(p, index=i, z_low_cm=a, z_high_cm=b)
                             for i, (p, a, b) in enumerate(zip(shares, low, high))]
            heights = high - low
            fuel = shares > 0.0
            out["peaking"]["axial_power"] = ((shares / heights).max()
                                             / (shares.sum() / heights[fuel].sum()))
        found = self._assembly_cells()
        if found is not None:
            index, names, centres = found
            inside = index >= 0
            shares = np.bincount(index[inside], power[inside], len(names))
            mean = shares[shares > 0.0].mean()
            rows = [row(p, name=n, relative_power=p / mean) for n, p in zip(names, shares)]
            for r, xy in zip(rows, centres or ()):
                r.update(x_cm=xy[0], y_cm=xy[1])
            out["assemblies"] = rows
            out["peaking"]["assembly_power"] = shares.max() / mean
        if pins is not None:
            power, xy = self.result.pin_powers(**pins)
            factor, _, mean = peaking(power, pins.get("pin_kind"))
            out["peaking"]["pin_power"] = factor
            out["pins"] = {"relative_power": power / mean, "xy_cm": xy}

    def _sph_results(self):
        s = self.sph
        names = [m.name or f"material {i}" for i, m in enumerate(self.materials)]
        out = dict(k_eff=s.k_eff, converged=s.converged, residual=s.residual,
                   normalization=s.normalization,
                   factors=[dict(index=i, name=n, mu=mu)
                            for i, (n, mu) in enumerate(zip(names, s.factors))])
        if s.bcf is not None:
            # of boundary zone b: the material boundary_regions[b] (model.sph)
            zones = getattr(s, "boundary_regions", None)
            out["boundary_factors"] = [
                dict(index=b, name=str(b) if zones is None else names[zones[b]], factor=f)
                for b, f in enumerate(s.bcf)]
        if s.log_df is not None:
            out["discontinuity_ratios"] = [dict(index=i, ratio=np.exp(f))
                                           for i, f in enumerate(s.log_df)]
        return out

    def to_json(self, path, total_power=None, *, pins=None):
        """Write :meth:`basic_results` as JSON; returns the path."""
        path = Path(path)
        path.write_text(json.dumps(self.basic_results(total_power, pins=pins), indent=1,
                                   allow_nan=False) + "\n")
        return path

    def to_csv(self, path, total_power=None, *, pins=None):
        """Write :meth:`basic_results` as one long table with the columns
        ``table, index, name, quantity, value`` (a group value is the quantity
        ``mu_g0``, ...); returns the path."""
        return _write_table(path, self.basic_results(total_power, pins=pins))

    # ---- VTK --------------------------------------------------------------
    def _selected_groups(self, groups):
        chosen = range(self.n_groups) if groups is None else np.atleast_1d(groups).tolist()
        for g in chosen:
            if isinstance(g, bool) or not isinstance(g, int) or not 0 <= g < self.n_groups:
                raise ValueError(f"groups count from 0 to {self.n_groups - 1}, got {g!r}")
        return list(chosen)

    #: the names ``fields`` may hold
    _FIELDS = FIELDS

    def _vtk_info(self, scale):
        """The field data every file has."""
        return dict(k_eff=self.k_eff, converged=float(self.converged), method=self.method,
                    geometry=self.geometry, flux_scale=scale)

    def _vtk_data(self, fields, groups, total_power, normalization, dtype):
        """(cell data, field data) of a file."""
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64")
        if fields is None:
            fields = ["flux", "material"] + ([] if self.adjoint else ["power"])
            fields += [] if self.mix_material is None else ["absorber"]
            fields += [] if self.sph is None else ["sph"]
        else:
            fields = [fields] if isinstance(fields, str) else list(fields)
            unknown = [f for f in fields if f not in self._FIELDS]
            if unknown:
                raise ValueError(f"unknown fields {unknown}; choose from {self._FIELDS}")
        groups, width = self._selected_groups(groups), len(str(self.n_groups - 1))
        scale, active = self.flux_scale(normalization), self.active
        data, info = {}, self._vtk_info(scale)

        def put(name, values):
            data[name] = np.asarray(values)[active].astype(dtype)

        def by_group(name, values):
            for g in groups:
                put(f"{name}_g{g:0{width}d}", values[g])
        put("volume", self.volumes)
        data["cell"] = np.flatnonzero(active).astype(np.int64)
        if "flux" in fields:
            by_group("adjoint_flux" if self.adjoint else "flux",
                     [self.flux[g] * scale if g in groups else None
                      for g in range(self.n_groups)])
        if "power" in fields:
            put("power_density", self.power_density(total_power))
            info["total_power"] = 1.0 if total_power is None else float(total_power)
        elif total_power is not None:
            raise ValueError("total_power scales the field 'power', which is not selected")
        if "material" in fields:
            data["material"] = self.material_map[active].astype(np.int32)
            info["material_names"] = [m.name or f"material {i}"
                                      for i, m in enumerate(self.materials)]
        if "absorber" in fields:
            if self.mix_material is None:
                raise ValueError("no 'absorber' field: this core mixes no material into a cell")
            put("absorber_fraction", self.absorber_fraction())
            data["mix_material"] = self.mix_material[active].astype(np.int32)
        if "sph" in fields:
            if self.sph is None:
                raise ValueError("the field 'sph' needs sph=, the SphResult")
            by_group("sph", np.asarray(self.sph.factors).T[:, self.material_map])
            if getattr(self.sph, "bcf_field", None) is not None:
                by_group("boundary_factor", self.sph.bcf_field)
        if "moments" in fields:
            moments = self.moments()
            for m in range(1, moments.shape[1]):
                by_group(f"phi{2 * m}", moments[:, m] * scale)
            info["moment_definition"] = MOMENT_DEFINITION
        if "angular" in fields:
            from ._angular_moments import DEFINITION, SOURCE_2D1D
            for name, values in self.angular_moments().items():
                if name != "current":
                    by_group(name, values * scale)
                    continue
                for g in groups:
                    data[f"current_g{g:0{width}d}"] = (
                        values[g][:, active].T * scale).astype(dtype)
            info["angular_moment_definition"] = DEFINITION
            if self.method == "sn-2d1d":
                info["angular_moment_source"] = SOURCE_2D1D
        return data, info

    def to_vtk(self, path, fields=None, groups=None, *, total_power=None,
               normalization="production", dtype=np.float32):
        """Write the active cells and their fields as a ``.vtu`` file.

        fields : any of ``"flux"`` (``flux_g0``, ...; ``adjoint_flux_g0`` of
            an adjoint), ``"power"`` (``power_density``), ``"material"`` (the
            index, the names in the field data ``material_names``),
            ``"absorber"`` (:meth:`absorber_fraction`, and the index
            ``mix_material``, -1 for none), ``"sph"`` (``sph_g0``, ... and,
            after SPH-DF, ``boundary_factor_g0``, ...), ``"moments"``
            (``phi2_g0``, ...: :meth:`moments`) and ``"angular"`` (the vector
            ``current_g0``, ..., and ``R20_g0``, ...:
            :meth:`angular_moments`). Default: all that the result
            has, without the moments. ``volume`` (cm3) and ``cell`` (the flat
            index in the solver's arrays) are always written.
        groups : the groups to write, from 0; default all.
        total_power : W in the modelled domain, for ``power_density`` in
            W/cm3; without it the power density integrates to 1.
        normalization : of the flux and moments (:meth:`flux_scale`); the
            factor applied is the field data ``flux_scale``.
        dtype : float32 or float64 (the points are always float64).

        2-D cores are drawn in the plane z = 0 and r-z cores in the half plane
        y = 0 (x the radius); ``volume`` is the solver's cell volume there too,
        so integrals must use it. A mesh read from a Gmsh file keeps the
        file's coordinates. Returns the path.
        """
        path = Path(path)
        if path.suffix != ".vtu":
            if path.suffix:
                raise ValueError(f"the file is a .vtu, not {path.suffix!r}")
            path = path.with_suffix(".vtu")
        _vtu.write_vtu(path, self.cells,
                       *self._vtk_data(fields, groups, total_power, normalization, dtype))
        return path

    def to_pyvista(self, fields=None, groups=None, **options):
        """The file of :meth:`to_vtk` as a ``pyvista.UnstructuredGrid`` (needs
        PyVista: ``pip install garnet[viz]``)."""
        import tempfile
        try:
            import pyvista
        except ImportError as error:
            raise ImportError("to_pyvista needs PyVista: pip install 'garnet[viz]'; "
                              "to_vtk writes the file without it") from error
        with tempfile.TemporaryDirectory() as folder:
            return pyvista.read(self.to_vtk(Path(folder) / "view.vtu", fields, groups, **options))


def _write_table(path, results):
    """The dictionary of basic results as one long table (:meth:`SteadyView.to_csv`)."""
    def rows(table, index, name, values):
        for key, value in values.items():
            if isinstance(value, dict):
                yield from rows(key, "", "", value)
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                prefix = f"{table}." if table else ""
                for i, item in enumerate(value):
                    item = dict(item)
                    yield from rows(prefix + key, item.pop("index", i),
                                    item.pop("name", ""), item)
            elif isinstance(value, list):
                numbered = np.asarray(value, dtype=object)
                tag = "_g{}" if numbered.ndim == 1 else "[{}]"
                for at in np.ndindex(numbered.shape):
                    yield (table, index, name,
                           key + tag.format(",".join(map(str, at))), numbered[at])
            else:
                yield table, index, name, key, value
    path = Path(path)
    with open(path, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("table", "index", "name", "quantity", "value"))
        writer.writerows(rows("", "", "", results))
    return path


def _plain(value):
    """NumPy values as Python ones; NaN and infinities as None (JSON has none)."""
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in (value.tolist() if isinstance(value, np.ndarray) else value)]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value
