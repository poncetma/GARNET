"""Discrete-ordinates (S_N) transport on unstructured meshes, CPU and GPU:
2-D, or 3-D in whole layers (:mod:`garnet._mesh_layers`).

The S_N counterpart of :class:`garnet.solver.MeshDiffusionEigenSolver`: convex
polygons that may meet at hanging nodes (``Model.refine``, Gmsh meshes). Step
and simple corner balance (SCB), the schemes of
:class:`~garnet.tri_sn.TriSNTransportSolver`, whose results it reproduces on an
equilateral-triangle mesh.

Everything is assembled from *links*, directed exchanges between two unknowns
through a line segment with an area vector: an upwind link lies on a cell face,
a central one (SCB) between two corners of a cell. A hanging node is one more
vertex of the coarse polygon, so its corners face the fine cells' one to one
and no interpolation is needed.

* step: one unknown per cell, one link per mesh face.
* SCB: one unknown per polygon corner; its sub-volume is spanned by the vertex,
  the midpoints of its two faces and the cell centroid. A face gives two links,
  one per half, upwinded between the corners at the shared vertex. Two
  things differ from the triangular engine (``tri_engine_scb=True`` restores
  its scheme): the scattering and fission source is that of each corner, not
  flat over the cell, and in triangles the faces between corners carry the mean
  of the three corners, as linear finite elements do, not the average of two,
  with which SCB falls to first order on fine triangular meshes.

In two dimensions convex cells can always be ordered along a direction, so each
ordinate's operator is block lower triangular; it is factorized once per group
in that order, without fill, and a sweep is a triangular solve
(``engine="lu"``, CPU), or the cells of one depth are solved together over all
ordinates (``engine="levels"``, :mod:`garnet._mesh_sweep`, GPU). Reflective
faces, whose incoming flux another ordinate supplies, join the within-group
GMRES as unknowns.
"""

from __future__ import annotations

import copy
import time
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu

from ._coarse_cmfd import HOST_MAX_CELLS, CoarseOuterMixer
from ._eigen_driver import (EigenDriver, EigenEngine, InnerTolerance, SourceAnderson,
                            StoppingTest)
from ._mesh_layers import LayeredMesh
from ._mesh_sweep import LevelSweep
from .backend import asnumpy, get_backend, resolve_device
from .linalg import amg_cycles
from .materials import Material
from .mesh import Mesh, MeshGrid
from .sn import (DEFAULT_N_POLAR, DEFAULT_N_POLAR_PRISMS, SNResult, _anderson, _cmfd_power,
                 quadrature_2d, quadrature_3d)
from .tri_sn import TriSNTransportSolver, _topological_sweep_levels

SCHEMES = ("step", "scb")


def polygon_faces(mesh):
    """The faces of every cell in counter-clockwise order.

    Returns ``(cell, face, sign, start)``: entry e is the ``face[e]``-th face
    (interior ones first, then ``mesh.bfaces``) seen from ``cell[e]``, ``sign``
    +1 where the face normal points out of the cell; cell c's entries are
    ``start[c]:start[c + 1]``.
    """
    ni, nb = len(mesh.faces), len(mesh.bfaces)
    ends = np.array([f[:2] for f in mesh.faces], dtype=float).reshape(ni, 2).astype(np.int64)
    owner = np.array([f[0] for f in mesh.bfaces], dtype=float).reshape(nb).astype(np.int64)
    cell = np.concatenate([ends[:, 0], ends[:, 1], owner])
    face = np.concatenate([np.arange(ni), np.arange(ni), ni + np.arange(nb)])
    sign = np.concatenate([np.ones(ni), -np.ones(ni), np.ones(nb)])
    center = np.concatenate([np.reshape(mesh.face_center, (ni, 2)),
                             np.reshape(mesh.bface_center, (nb, 2))])
    d = center[face] - mesh.centroid[cell]
    order = np.lexsort([np.arctan2(d[:, 1], d[:, 0]), cell])
    start = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=mesh.n_cells))])
    return cell[order], face[order], sign[order], start


class _MeshSNEngine(EigenEngine):
    """:class:`MeshSNTransportSolver` under the shared outer iteration: fluxes
    per point (cell, or corner), integrals with the point volumes."""

    def __init__(self, solver, phi, mixed):
        s, home = solver, solver.home
        self.solver, self.phi, self.before, self.groups = s, phi, phi, range(s.G)
        self.volume, self.measure = s.point_volume, s.point_volume.sum()
        self.nsf, self.chi = ([x.reshape(-1)[home] for x in field] for field in (s.nsf, s.chi))
        self.scatter = [[None if x is None else x.reshape(-1)[home] for x in row]
                        for row in s.scatter]
        self.order = list(self.groups)[::-1] if s.adjoint else list(self.groups)
        self.has_coarse = s.outer_acceleration == "cmfd"
        self.mixer = CoarseOuterMixer([x * self.volume for x in self.nsf]) if mixed else None

    def integral(self, field):
        return field @ self.volume

    def source(self):
        return sum(self.nsf[g] * self.phi[g] for g in self.groups)

    def scale(self, factor):
        self.phi = [p * factor for p in self.phi]

    def external(self, g):
        q = self.chi[g] * self.fission
        for gf in self.groups:
            if gf != g and self.scatter[gf][g] is not None:
                q = q + self.scatter[gf][g] * self.phi[gf]
        return q

    def sweep(self, source, k, tol):
        s = self.solver
        self.k, self.fission, s._stalled = k, source / k, False
        self.before, self.phi = self.phi, list(self.phi)
        for g in self.order:
            self.phi[g] = s._solve_group(g, self.external(g), self.before[g], tol)
        return self.source()

    def coarse(self, k, error):
        """One more sweep per group gives a flux and currents in balance."""
        s = self.solver
        swept, currents = [], []
        for g in self.groups:
            q = self.external(g) + s._within(g, self.phi[g])
            p, _, J, Jb = s._sweep(g, q, s._incoming[g], currents=True)
            swept.append(p)
            currents.append((J, Jb))
        average = s._positive([s._cell_average(p) for p in swept], self.positive_tol)
        if average is None:
            return None
        s._finish_currents(average, currents, self.k)
        new, k, ok = s._cmfd(average, currents, self.k, self.order)
        if not ok:
            return None
        # the corners keep their shape within a cell
        self.phi = [p * (c / a)[s.home] for p, c, a in zip(swept, new, average)]
        return self.source(), k

    def change(self, factor):
        """Largest change of a group flux over the largest flux of the group."""
        out = 0.0
        for new, old in zip(self.phi, self.before):
            new = new * factor
            out = max(out, np.max(np.abs(new - old)) / max(np.max(np.abs(new)), 1e-30))
        return out

    def mix_coarse(self, source, error):
        if self.mixer is None:
            return source
        self.phi, _ = self.mixer(self.before, self.phi, error)
        source = self.source()
        factor = self.measure / self.integral(source)
        self.scale(factor)
        return source * factor

    def coarse_rejected(self):
        if self.mixer is not None:
            self.mixer.reset()


class MeshSNTransportSolver:
    """S_N k-eigenvalue solver on a :class:`~garnet.Mesh` or
    :class:`~garnet.MeshGrid`, 2-D or 3-D in whole layers of upright prisms.

    boundary_conditions (or bc) : one class for every boundary face, or one per
        face in ``mesh.bfaces`` order: ``"vacuum"`` or ``"reflective"``. A
        reflective face must map the ordinates onto themselves: normals along
        x or y, or at a multiple of 180/n_azi degrees.
    n_polar, n_azi : product quadrature, as for the other S_N solvers.
    axial_corners : SCB in 3-D: 2 (default) splits every prism into halves with
        their own corners, second order along z; 1 does not (half the unknowns).
    scheme : ``"step"`` (first order, non-negative) or ``"scb"`` (second order,
        one unknown per polygon corner).
    tri_engine_scb : ``"scb"`` exactly as
        :class:`~garnet.tri_sn.TriSNTransportSolver` has it, for comparisons:
        a source flat over each cell and two-corner averages on the faces
        between corners. Default False: the more accurate form.
    acceleration : the within-group iteration, ``"dsa-gmres"`` (default: GMRES
        on the scalar flux and the reflective faces' incoming flux,
        preconditioned by the mesh's two-point diffusion)
        or ``"gmres"``.
    outer_acceleration : ``"cmfd"`` (default: a drift-corrected diffusion
        eigenproblem after every outer) or ``"power"``
        (Anderson-accelerated power iteration).
    cmfd_cells : the CMFD runs on at most this many cells: on the mesh cells
        while they are no more, else on square blocks of them ("auto":
        5000). Changes the cost, not the answer.
    dsa_solver : ``"lu"``, or ``"amg"`` (two algebraic multigrid V-cycles; needs
        pyamg). "auto": amg on 3-D meshes above 3000 cells, whose LU
        fills in. Changes the cost, not the answer.
    engine : ``"lu"`` (CPU) or ``"levels"`` (NumPy or CuPy); None: lu on the
        CPU, levels on the GPU. ``graphs=False`` turns the GPU sweep's CUDA
        graphs off.
    adjoint : solve the adjoint problem (transposed transfers, fission spectrum
        and production swapped); its flux is that of the reversed directions.
    mix_material, mix_weight : per-cell volume mixing, as everywhere.

    Isotropic scattering. ``flux`` has shape ``(G, n_cells)``, cell
    averages; after ``solve()``, ``point_flux`` holds the flux of each source
    point (corner or cell).
    """

    ACCELERATIONS = ("dsa-gmres", "gmres")
    _set_fields = TriSNTransportSolver._set_fields      # cross sections of a cell field
    _make_adjoint = TriSNTransportSolver._make_adjoint
    _aniso = False
    sigma_t_shift = None
    planar = False                  # 2D/1D (garnet.mesh_2d1d): ordinates without an axial part

    def __init__(self, mesh, materials, material_map=None, *, boundary_conditions=None, bc=None,
                 n_polar=None, n_azi: int = 12, scheme: str = "scb",
                 tri_engine_scb: bool = False,
                 acceleration: str = "dsa-gmres", outer_acceleration: str = "cmfd",
                 mix_material=None, mix_weight=None, adjoint: bool = False,
                 device: str = "auto", engine: str | None = None, graphs: bool = True,
                 cmfd_cells: int | str = "auto", axial_corners: int = 2,
                 dsa_solver: str = "auto"):
        if boundary_conditions is not None and bc is not None:
            raise ValueError("pass boundary_conditions or bc, not both")
        specs = boundary_conditions if boundary_conditions is not None else bc
        if isinstance(mesh, MeshGrid):
            grid = mesh if specs is None else MeshGrid(mesh.mesh, specs)
        elif isinstance(mesh, Mesh):
            grid = MeshGrid(mesh, "vacuum" if specs is None else specs)
        else:
            raise TypeError("mesh solver expects a Mesh or MeshGrid")
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        if acceleration not in self.ACCELERATIONS:
            raise ValueError(f"acceleration must be one of {self.ACCELERATIONS}")
        if outer_acceleration not in ("cmfd", "power"):
            raise ValueError("outer_acceleration must be 'cmfd' or 'power'")
        if not grid.has_geometry:
            raise ValueError("mesh S_N needs a mesh with face normals and centres")
        if axial_corners not in (1, 2):
            raise ValueError("axial_corners must be 1 or 2")
        self.is3d = grid.centroid.shape[1] == 3
        self.axial_corners = int(axial_corners) if self.is3d and scheme == "scb" else 1
        if self.is3d and tri_engine_scb and not self.planar:
            raise ValueError("tri_engine_scb is a 2-D comparison form")
        unknown = sorted({str(s) for s in grid.boundary_conditions}
                         - {"vacuum", "reflective"})
        if unknown:
            raise ValueError("mesh S_N boundary faces are 'vacuum' or 'reflective', not "
                             + ", ".join(unknown))
        if dsa_solver not in ("auto", "lu", "amg"):
            raise ValueError("dsa_solver must be 'auto', 'lu' or 'amg'")
        if dsa_solver == "auto":
            large = grid.centroid.shape[1] == 3 and grid.n_cells > 3000
            dsa_solver = "amg" if large and find_spec("pyamg") else "lu"
        self.dsa_solver = dsa_solver
        if engine not in (None, "lu", "levels"):
            raise ValueError("engine must be 'lu' or 'levels'")
        self.xp = get_backend(resolve_device(device, cpu_only=engine == "lu"))
        self.engine = engine or ("lu" if self.xp is np else "levels")
        if self.engine == "lu" and self.xp is not np:
            raise ValueError("engine='lu' is CPU-only; use engine='levels'")
        cmfd_cells = HOST_MAX_CELLS if cmfd_cells == "auto" else int(cmfd_cells)
        if cmfd_cells < 1:
            raise ValueError("cmfd_cells must be 'auto' or a positive integer")
        self.grid, self.mesh, self.scheme = grid, grid.mesh, scheme
        self.acceleration, self.outer_acceleration = acceleration, outer_acceleration
        materials = [materials] if isinstance(materials, Material) else list(materials)
        self.G, self.N = materials[0].n_groups, grid.n_cells
        self.active = np.ones(grid.shape, dtype=bool)
        cells = np.zeros(self.N, int) if material_map is None else np.asarray(material_map)
        self._set_fields(materials, cells.reshape(grid.shape), mix_material, mix_weight)
        if not np.any(self.nsf):
            raise ValueError("no fissile material: k-eigenvalue is undefined")
        self.adjoint = bool(adjoint)
        if self.adjoint:
            self._make_adjoint()
        self._set_ordinates(n_polar, n_azi)
        self.M = self.mu.size
        self._build_links()
        # source points: where the scalar flux and the source live
        self.tri_engine_scb = bool(tri_engine_scb)
        corner = scheme == "scb" and not self.tri_engine_scb
        self.point = np.arange(self.cell.size) if corner else self.cell
        self.home = self.cell if corner else np.arange(self.N)       # their cells
        self.point_volume = self.volume if corner else grid.cell_volume
        self._build_reflection()
        self._order = self._sweep_orders()
        self._clear()
        self._levels = LevelSweep(self, self.xp, graphs) if self.engine == "levels" else None
        self._block = self._cmfd_blocks(cmfd_cells)
        self.cmfd_cells = self.N if self._block is None else int(self._block.max()) + 1

    def _set_ordinates(self, n_polar, n_azi):
        if self.is3d:
            self.mu, self.eta, self.xi, self.w = quadrature_3d(
                DEFAULT_N_POLAR_PRISMS if n_polar is None else n_polar, n_azi)
            self._omega = np.stack([self.mu, self.eta, self.xi], axis=1)
        else:
            self.mu, self.eta, self.w = quadrature_2d(
                DEFAULT_N_POLAR if n_polar is None else n_polar, n_azi)
            self._omega = np.stack([self.mu, self.eta], axis=1)

    # ---- the same mesh with other cross sections (transients) -------------------
    def _clear(self):
        self._lu = [None] * self.G
        self._dsa = [None] * self.G
        self._incoming = [np.zeros(self._ref_link.size) for _ in range(self.G)]
        self._sweep_count = 0

    def _sibling(self, time_source=False):
        out = copy.copy(self)
        out._clear()
        if self._levels is not None:
            out._levels = self._levels.share(out, time_source)
        return out

    def with_materials(self, materials, material_map, mix_material=None, mix_weight=None):
        """A forward solver on this one's mesh, links and sweep order."""
        out = self._sibling()
        out._set_fields(list(materials), np.asarray(material_map).reshape(self.grid.shape),
                        mix_material, mix_weight)
        return out

    def shifted(self, theta):
        """This solver with theta[g] added to the total cross section, for the
        time source ``angular`` of :meth:`_sweep`."""
        out = self._sibling(time_source=True)
        out.st = self.st + np.reshape(theta, (self.G,) + (1,) * (np.ndim(self.st) - 1))
        return out

    def angular_layout(self, field):
        """A field per unknown in the layout of one ordinate's angular flux."""
        if self._levels is None:
            return np.asarray(field)
        out = self.xp.zeros(self.N * self._levels.S)
        out[self.xp.asarray(self._levels.pad)] = self.xp.asarray(field)
        return out

    def angular_volume(self):
        return self.angular_layout(self.volume) if self._levels is None else (
            self._levels.volume.reshape(-1))

    # ---- geometry ------------------------------------------------------------
    def _build_links(self):
        """Unknowns (their cell and volume) and links: ``up_*`` on interior
        faces, ``in_*`` between a cell's corners, ``bd_*`` on boundary faces;
        ``*_v`` the area vectors, out of the first unknown. ``ring``: the
        corners of one polygon (a prism has one ring per axial half)."""
        if self.is3d:
            layers = self.layers = LayeredMesh(self.grid)
            p = layers.plane
            plane = self._plane_links(p, p.area, np.concatenate([p.face_length, p.bface_length]))
            vars(self).update(vars(layers.links(plane, self.axial_corners)))
            return
        grid = self.grid
        vars(self).update(vars(self._plane_links(
            self.mesh, grid.cell_volume, np.concatenate([grid.face_measure,
                                                         grid.boundary_measure]))))
        self.ring = self.cell

    def _plane_links(self, mesh, area, length):
        """:meth:`_build_links` for a 2-D ``mesh`` with these cell areas and face
        lengths (interior, then boundary)."""
        links, N = SimpleNamespace(), mesh.n_cells
        ni, nb = len(mesh.faces), len(mesh.bfaces)
        ends = np.array([f[:2] for f in mesh.faces], dtype=float).reshape(ni, 2).astype(np.int64)
        owner = np.array([f[0] for f in mesh.bfaces], dtype=float).reshape(nb).astype(np.int64)
        normal = np.concatenate([np.reshape(mesh.face_normal, (ni, 2)),
                                 np.reshape(mesh.bface_normal, (nb, 2))])
        vector = normal * length[:, None]
        if self.scheme == "step":
            links.cell = np.arange(N)
            links.volume = area.copy()
            links.up_a, links.up_b = ends[:, 0], ends[:, 1]
            links.up_v, links.up_face = vector[:ni], np.arange(ni)
            links.bd_a, links.bd_v, links.bd_face = owner, vector[ni:], np.arange(nb)
            links.in_a = links.in_b = np.zeros(0, np.int64)
            links.in_v = np.zeros((0, 2))
            return links
        cell, face, sign, start = polygon_faces(mesh)
        E = cell.size
        # corner e is the vertex where face entry e starts (counter-clockwise);
        # it lies between entry before[e] and entry e
        after = np.arange(E) + 1
        after[start[1:] - 1] = start[:-1]
        before = np.empty(E, np.int64)
        before[after] = np.arange(E)
        center = np.concatenate([np.reshape(mesh.face_center, (ni, 2)),
                                 np.reshape(mesh.bface_center, (nb, 2))])
        out = normal[face] * sign[:, None]
        along = np.stack([-out[:, 1], out[:, 0]], axis=1)       # counter-clockwise
        middle = center[face]
        vertex = middle - 0.5 * length[face][:, None] * along
        middle = middle - mesh.centroid[cell]
        vertex = vertex - mesh.centroid[cell]

        def cross(a, b):
            return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        links.cell = cell
        volume = 0.5 * (cross(middle[before], vertex) + cross(vertex, middle))
        total = np.bincount(cell, weights=volume, minlength=N)
        if np.any(volume <= 0.0) or np.any(np.abs(total / area - 1.0) > 1e-2):
            raise ValueError("SCB needs convex cells whose faces close around them")
        links.volume = volume * (area / total)[cell]
        # inside a cell: corners e and after[e] meet between the middle of face
        # e and the centroid
        links.in_a, links.in_b = np.arange(E), after
        v = np.stack([middle[:, 1], -middle[:, 0]], axis=1)
        links.in_v = v * np.where(np.einsum("ed,ed->e", v, along) < 0.0, -1.0, 1.0)[:, None]
        # face f seen from its owner (entry p) and its neighbour (entry q): the
        # owner's first half meets the neighbour's second one
        entry = np.full((ni + nb, 2), -1)
        entry[face, np.where(sign > 0, 0, 1)] = np.arange(E)
        p, q = entry[:ni, 0], entry[:ni, 1]
        links.up_a = np.concatenate([p, after[p]])
        links.up_b = np.concatenate([after[q], q])
        links.up_v = np.concatenate([0.5 * vector[:ni]] * 2)
        links.up_face = np.concatenate([np.arange(ni)] * 2)
        p = entry[ni:, 0]
        links.bd_a = np.concatenate([p, after[p]])
        links.bd_v = np.concatenate([0.5 * vector[ni:]] * 2)
        links.bd_face = np.concatenate([np.arange(nb)] * 2)
        return links

    def _build_reflection(self):
        """The incoming (ordinate, boundary link) pairs of reflective faces and
        the ordinate whose outgoing flux each one takes."""
        reflective = np.array([s == "reflective" for s in self.grid.boundary_conditions],
                              dtype=bool)
        links = np.flatnonzero(reflective[self.bd_face]) if reflective.size else np.zeros(0, int)
        v = self.bd_v[links]
        n = v / np.linalg.norm(v, axis=1)[:, None]
        flow = self._omega @ n.T                                # (M, links)
        m, l = np.nonzero(flow < 0.0)
        image = self._omega[m] - 2.0 * flow[m, l][:, None] * n[l]
        source = np.empty(m.size, np.int64)
        for s in range(0, m.size, 65536):
            part = slice(s, s + 65536)
            gap = np.abs(image[part, None, :] - self._omega[None]).max(axis=2)
            source[part] = gap.argmin(axis=1)
            if gap.min(axis=1).max() > 1e-6:
                raise ValueError("a reflective face does not map the ordinates onto "
                                 "themselves; choose n_azi so that its normal lies at a "
                                 "multiple of 180/n_azi degrees")
        self._ref_m, self._ref_link, self._ref_source = m, links[l], source
        self._ref_gain = -self.w[m] * flow[m, l] * np.linalg.norm(v, axis=1)[l]
        self._ref_by_m = [np.flatnonzero(m == k) for k in range(self.M)]
        self._ref_from = [np.flatnonzero(source == k) for k in range(self.M)]

    def _lateral_faces(self):
        """The interior faces a sweep crosses: all of them."""
        return slice(None)

    def _sweep_orders(self):
        """Per ordinate, the unknowns in an upwind-to-downwind cell order."""
        grid, crossed = self.grid, self._lateral_faces()
        a, b = grid.face_owner[crossed], grid.face_neighbor[crossed]
        v = grid.face_normal[crossed]
        flow = self._omega @ v.T
        ahead = flow > 0.0
        level = _topological_sweep_levels(
            [[np.where(s, a, b)] for s in ahead], [[np.where(s, b, a)] for s in ahead],
            self.active.reshape(-1), keys=[s.tobytes() for s in ahead])
        self._level = level
        return [np.lexsort([self.cell, lv[self.cell]]) for lv in level]

    # ---- the sweep -----------------------------------------------------------
    def _streaming(self, m):
        """Omega . grad of ordinate m (CSR), without the incoming boundary flux."""
        f = self.up_v @ self._omega[m]
        out, inc = np.maximum(f, 0.0), np.minimum(f, 0.0)
        c = self.in_v @ self._omega[m]
        a, b, i, j, n = self.up_a, self.up_b, self.in_a, self.in_b, self.cell.size
        rows = [a, b, b, a, self.bd_a]
        cols = [a, a, b, b, self.bd_a]
        vals = [out, -out, -inc, inc, np.maximum(self.bd_v @ self._omega[m], 0.0)]
        ring = self.ring
        corners = np.bincount(ring)[ring]
        mean = (corners[i] == 3) & (ring[i] == ring[j]) & (not self.tri_engine_scb)
        half, i2, j2 = 0.5 * c[~mean], i[~mean], j[~mean]
        rows += [i2, i2, j2, j2]
        cols += [i2, j2, j2, i2]
        vals += [half, half, -half, -half]
        net = np.bincount(i[mean], weights=c[mean], minlength=n)
        net = net - np.bincount(j[mean], weights=c[mean], minlength=n)
        k = np.flatnonzero(corners == 3)               # the mean of a triangle's corners
        if mean.any():
            first = np.searchsorted(ring, ring[k])
            if self.adjoint:                           # its outflow: our inflow
                rows.append(k)
                cols.append(k)
                vals.append(net[k])
            for step in range(3):
                rows.append(k)
                cols.append(first + step)
                # the mean is not symmetric: the adjoint takes the transpose of
                # the reversed direction's block, so that its k is the forward one
                vals.append(-net[first + step] / 3.0 if self.adjoint else net[k] / 3.0)
        return sp.csr_matrix((np.concatenate(vals),
                              (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def _factors(self, g):
        if self._lu[g] is None:
            collision = sp.diags(self.st[g].reshape(-1)[self.cell] * self.volume)
            self._lu[g] = []
            for m, order in enumerate(self._order):
                A = (self._streaming(m) + collision).tocsc()[order][:, order]
                self._lu[g].append(splu(A.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.01))
        return self._lu[g]

    def _sweep(self, g, q, incoming, currents=False, angular=None, keep_psi=False):
        """One sweep of all ordinates with the source ``q`` per point (and volume) and
        the reflective faces' ``incoming`` flux: (phi, new incoming), and with
        ``currents`` the net currents of the interior (owner to neighbour) and
        boundary (outward) faces. ``angular``: an integrated source per ordinate
        and unknown (:meth:`angular_layout`); ``keep_psi``: the angular flux too,
        last."""
        self._sweep_count += 1
        base = q[self.point] * self.volume
        if self.engine == "levels":
            return self._sweep_levels(g, base, incoming, currents, angular, keep_psi)
        lus = self._factors(g)
        phi = np.zeros(self.home.size)
        back = np.empty_like(incoming)
        J, Jb = np.zeros(len(self.mesh.faces)), np.zeros(len(self.mesh.bfaces))
        kept = np.empty((self.M, base.size)) if keep_psi else None
        for m, order in enumerate(self._order):
            rhs = base if angular is None else base + angular[m]
            own = self._ref_by_m[m]
            if own.size:
                link = self._ref_link[own]
                gain = -(self.bd_v[link] @ self._omega[m]) * incoming[own]
                rhs = rhs + np.bincount(self.bd_a[link], weights=gain, minlength=base.size)
                if currents:
                    Jb -= self.w[m] * np.bincount(self.bd_face[link], weights=gain,
                                                  minlength=Jb.size)
            psi = np.empty_like(base)
            psi[order] = lus[m].solve(rhs[order])
            if keep_psi:
                kept[m] = psi
            phi += self.w[m] * np.bincount(self.point, weights=psi * self.volume,
                                           minlength=phi.size)
            to = self._ref_from[m]
            back[to] = psi[self.bd_a[self._ref_link[to]]]
            if currents:
                f = self.up_v @ self._omega[m]
                J += self.w[m] * np.bincount(
                    self.up_face, weights=f * np.where(f > 0.0, psi[self.up_a], psi[self.up_b]),
                    minlength=J.size)
                f = np.maximum(self.bd_v @ self._omega[m], 0.0)
                Jb += self.w[m] * np.bincount(self.bd_face, weights=f * psi[self.bd_a],
                                              minlength=Jb.size)
        phi /= self.point_volume
        return ((phi, back) + ((J, Jb) if currents else ()) + ((kept,) if keep_psi else ()))

    def _sweep_levels(self, g, base, incoming, currents, angular, keep_psi):
        """``_sweep`` on the level engine."""
        levels, nb = self._levels, len(self.mesh.bfaces)
        gain = self._ref_gain / self.w[self._ref_m] * incoming
        psi = levels.sweep(g, base, gain, angular)
        phi = np.bincount(self.point, weights=levels.scalar(psi) * self.volume,
                          minlength=self.home.size) / self.point_volume
        back = levels.outgoing(psi)
        kept = (psi.copy(),) if keep_psi else ()
        if not currents:
            return (phi, back) + kept
        J, out = levels.currents(psi)
        Jb = np.bincount(self.bd_face, weights=out, minlength=nb)
        Jb -= np.bincount(self.bd_face[self._ref_link], weights=self._ref_gain * incoming,
                          minlength=nb)
        J = np.bincount(self.up_face, weights=J, minlength=len(self.mesh.faces))
        return (phi, back, J, Jb) + kept

    def region_partial_currents(self, result, region_map):
        """Partial currents between regions and through the boundary, per group,
        in the form and normalization of
        :meth:`garnet.TriSNTransportSolver.region_partial_currents`:
        ({(from, to): (G, 2)}, {region: (G, 2)}) of [J_out, J_in] for ``result``,
        the last solve of this solver, by one more sweep per group."""
        if self.adjoint:
            raise ValueError("region_partial_currents is a forward tally; the adjoint "
                             "solve carries the reversed angular flux")
        regions = np.asarray(region_map).reshape(-1)
        if regions.size != self.N:
            raise ValueError(f"region_map needs one region per cell ({self.N})")
        phi = getattr(self, "point_flux", None)
        if phi is None or not np.allclose([self._cell_average(p) for p in phi], result.flux,
                                          rtol=1e-12, atol=0.0):
            raise ValueError("result is not the last solve of this solver")
        home, G = self.home, self.G
        nsf, chi = ([x.reshape(-1)[home] for x in field] for field in (self.nsf, self.chi))
        fission = sum(nsf[g] * phi[g] for g in range(G)) / float(result.k_eff)
        ends = np.array([f[:2] for f in self.mesh.faces], dtype=np.int64).reshape(-1, 2)
        pair, across = regions[ends], regions[ends[:, 0]] != regions[ends[:, 1]]
        owner = regions[np.array([f[0] for f in self.mesh.bfaces], dtype=np.int64)]
        flow = self.up_v @ self._omega.T                               # (links, M)
        exit_ = np.maximum(self.bd_v @ self._omega.T, 0.0)
        interfaces, boundaries = {}, {}
        for g in range(G):
            q = chi[g] * fission + self._within(g, phi[g])
            for gf in range(G):
                if gf != g and self.scatter[gf][g] is not None:
                    q = q + self.scatter[gf][g].reshape(-1)[home] * phi[gf]
            _, _, _, net, psi = self._sweep(g, q, self._incoming[g], currents=True, keep_psi=True)
            psi = asnumpy(psi).reshape(self.M, -1)
            if self.engine == "levels":
                psi = psi[:, self._levels.pad]
            along = np.einsum("lm,ml,m->l", np.maximum(flow, 0.0), psi[:, self.up_a], self.w)
            back = np.einsum("lm,ml,m->l", np.maximum(-flow, 0.0), psi[:, self.up_b], self.w)
            along, back = (np.bincount(self.up_face, weights=x, minlength=len(ends))
                           for x in (along, back))
            out = np.bincount(self.bd_face, minlength=net.size, weights=np.einsum(
                "lm,ml,m->l", exit_, psi[:, self.bd_a], self.w))
            for (a, b), x, y in zip(pair[across].tolist(), along[across], back[across]):
                interfaces.setdefault((a, b), np.zeros((G, 2)))[g] += (x, y)
                interfaces.setdefault((b, a), np.zeros((G, 2)))[g] += (y, x)
            for r in np.unique(owner):
                own = owner == r
                boundaries.setdefault(int(r), np.zeros((G, 2)))[g] = (
                    out[own].sum(), (out - net)[own].sum())
        return interfaces, boundaries

    # ---- diffusion operators: DSA and CMFD ------------------------------------
    def _diffusion_weight(self, g, thick=False):
        """Two-point weight of every interior face; ``thick`` adds the CMFD's
        damping of optically thick cells."""
        grid, st = self.grid, np.maximum(self.st[g].reshape(-1), 1e-6)
        a, b = grid.face_owner, grid.face_neighbor
        weight = grid.face_measure / (3.0 * (grid.dist_owner * st[a] + grid.dist_neighbor * st[b]))
        if thick:
            tau = np.maximum(st[a], st[b]) * (grid.dist_owner + grid.dist_neighbor)
            weight = weight + 0.25 * grid.face_measure * np.maximum(
                0.0, 1.0 - 1.0 / np.maximum(tau, 1e-30))
        return weight

    def _cell_matrix(self, g, weight, drift, boundary):
        """The matrix of removal phi + leakage = S (per cell, not per volume), the face current from owner to
        neighbour being weight (phi_o - phi_n) + drift (phi_o + phi_n) and the
        boundary leakage ``boundary`` phi."""
        grid, N = self.grid, self.N
        a, b, c = grid.face_owner, grid.face_neighbor, np.arange(N)
        removal = (self.st[g] - self.ss_self[g]).reshape(-1) * grid.cell_volume
        diagonal = removal + np.bincount(grid.boundary_owner, weights=boundary, minlength=N)
        out, inc = weight + drift, -weight + drift
        return sp.csc_matrix((np.concatenate([diagonal, out, inc, -out, -inc]),
                              (np.concatenate([c, a, a, b, b]), np.concatenate([c, a, b, a, b]))),
                             shape=(N, N))

    def _vacuum_weight(self, g):
        """Boundary leakage per cell flux of the diffusion operator, Marshak:
        J = phi_s / 2 behind the half cell's resistance."""
        grid = self.grid
        st = np.maximum(self.st[g].reshape(-1), 1e-6)[grid.boundary_owner]
        vacuum = np.array([s == "vacuum" for s in grid.boundary_conditions], dtype=float)
        return vacuum * grid.boundary_measure / (2.0 + 3.0 * st * grid.boundary_distance)

    def _dsa_solver(self, g):
        if self._dsa[g] is None:
            weight = self._diffusion_weight(g)
            A = self._cell_matrix(g, weight, np.zeros_like(weight), self._vacuum_weight(g))
            self._dsa[g] = splu(A).solve if self.dsa_solver == "lu" else amg_cycles(A.tocsr())
        return self._dsa[g]

    def _cmfd_matrix(self, g, phi, J, Jb):
        a, b = self.grid.face_owner, self.grid.face_neighbor
        weight = self._diffusion_weight(g, thick=True)
        drift = (J - weight * (phi[a] - phi[b])) / np.maximum(phi[a] + phi[b], 1e-30)
        return self._cell_matrix(g, weight, drift,
                                 Jb / np.maximum(phi[self.grid.boundary_owner], 1e-30))

    def _cmfd_blocks(self, limit):
        """The CMFD block of every cell: None (each cell its own) while there
        are at most ``limit``, else the finest square lattice whose occupied
        blocks are no more."""
        if self.N <= limit:
            return None
        x = self.grid.centroid - self.grid.centroid.min(axis=0)
        extent = x.max(axis=0) * (1.0 + 1e-9) + 1e-300

        def blocks(n):
            cell = np.floor(x / extent.max() * n).astype(np.int64)
            index = cell[:, 0]
            for c in cell.T[1:]:
                index = index * (n + 1) + c
            return np.unique(index, return_inverse=True)[1]
        low, high = 1, int(np.sqrt(self.N)) + 2
        while high - low > 1:
            n = (low + high) // 2
            low, high = (n, high) if blocks(n).max() < limit else (low, n)
        return blocks(low)

    def _cmfd(self, swept, currents, k, order):
        """The CMFD eigenproblem of the swept cell fluxes and face currents:
        (new cell fluxes, k, accepted)."""
        c = self._cmfd_system(swept, currents)
        solvers = [lambda q, solve=splu(A).solve: solve(np.asarray(q, float) * c.volume)
                   for A in c.matrices]
        new, k, ok = _cmfd_power(solvers, c.nsf, c.chi, c.scatter, c.phi, k, group_order=order)
        if self._block is None:
            return new, k, ok
        return [s * (new[g] / c.phi[g])[c.block] for g, s in enumerate(swept)], k, ok

    def _cmfd_system(self, swept, currents):
        """The drift-corrected diffusion problem of the CMFD cells that has
        the swept cell fluxes and face currents as its solution: per group
        ``matrices`` (removal and leakage, integrated over the cell) and ``phi``,
        the cells' ``nsf``, ``chi``, ``scatter`` and ``volume``, and ``block``,
        the CMFD cell of every mesh cell."""
        G, grid, block = self.G, self.grid, self._block
        nsf, chi = (list(np.asarray(x).reshape(G, -1)) for x in (self.nsf, self.chi))
        if block is None:
            return SimpleNamespace(
                matrices=[self._cmfd_matrix(g, swept[g], *currents[g]) for g in range(G)],
                phi=swept, nsf=nsf, chi=chi, volume=grid.cell_volume, block=np.arange(self.N),
                scatter=[[None if s is None else s.reshape(-1) for s in row]
                         for row in self.scatter])
        n, V = self.cmfd_cells, grid.cell_volume
        add = lambda x: np.bincount(block, weights=x, minlength=n)
        volume = add(V)
        rate = [add(p * V) for p in swept]                  # flux integrals
        phi = [r / volume for r in rate]
        # flux-weighted cross sections, the spectrum by fission source, so that
        # the blocks have the cells' reaction rates
        weigh = lambda x, g: add(x * swept[g] * V) / rate[g]
        made = sum(nsf[g] * swept[g] for g in range(G)) * V
        total = add(made)
        fissile = np.where(total > 0.0, total, 1.0)
        c_nsf = [weigh(nsf[g], g) for g in range(G)]
        c_chi = [add(chi[g] * made) / fissile for g in range(G)]
        c_scat = [[None if s is None else weigh(s.reshape(-1), gf) for s in row]
                  for gf, row in enumerate(self.scatter)]
        # one coarse face per pair of blocks that touch
        a, b = block[grid.face_owner], block[grid.face_neighbor]
        across = a != b
        low, high = np.minimum(a, b)[across], np.maximum(a, b)[across]
        pair, face = np.unique(low * n + high, return_inverse=True)
        low_c, high_c = pair // n, pair % n
        area = np.bincount(face, weights=grid.face_measure[across], minlength=pair.size)
        sign = np.where(a < b, 1.0, -1.0)[across]
        matrices = []
        for g in range(G):
            J, Jb = currents[g]
            st = np.maximum(weigh(self.st[g].reshape(-1), g), 1e-6)
            removal = weigh((self.st[g] - self.ss_self[g]).reshape(-1), g)
            width = (volume[low_c] + volume[high_c]) / (2.0 * area)
            mean = 0.5 * (st[low_c] + st[high_c])
            weight = area / (3.0 * mean * width) + 0.25 * area * np.maximum(
                0.0, 1.0 - 1.0 / (np.maximum(st[low_c], st[high_c]) * width))
            net = np.bincount(face, weights=sign * J[across], minlength=pair.size)
            p = phi[g]
            drift = (net - weight * (p[low_c] - p[high_c])) / (p[low_c] + p[high_c])
            leak = np.bincount(block[grid.boundary_owner], weights=Jb, minlength=n) / p
            c = np.arange(n)
            out, inc = weight + drift, -weight + drift
            A = sp.csc_matrix((np.concatenate([removal * volume + leak, out, inc, -out, -inc]),
                               (np.concatenate([c, low_c, low_c, high_c, high_c]),
                                np.concatenate([c, low_c, high_c, low_c, high_c]))), shape=(n, n))
            matrices.append(A)
        return SimpleNamespace(matrices=matrices, phi=phi, nsf=c_nsf, chi=c_chi, scatter=c_scat,
                               volume=volume, block=block)

    # ---- iterations ------------------------------------------------------------
    def _error_estimate(self, g, r):
        """The within-group error of an iterate whose residual is ``r`` (flux,
        then the reflective faces' incoming flux): r itself plus the diffusion
        flux of the scattering source and of the inflow it stands for."""
        P, wall = self.home.size, self.cell[self.bd_a[self._ref_link]]
        gain = np.bincount(self.home, weights=self._within(g, r[:P]) * self.point_volume,
                           minlength=self.N)
        gain = gain + np.bincount(wall, weights=self._ref_gain * r[P:], minlength=self.N)
        phi = self._dsa_solver(g)(gain)
        out = np.array(r, float)
        out[:P] += phi[self.home]
        out[P:] += phi[wall]
        return out

    def _within(self, g, x):
        """The source that the flux ``x`` of the points makes in its own group:
        scattering, and in 2D/1D minus the axial leakage."""
        return self.ss_self[g].reshape(-1)[self.home] * x

    def _solve_group(self, g, q, phi0, tol, angular=None, keep_psi=False):
        """Scalar flux of group g for the external source ``q``: GMRES on
        the flux and the reflective faces' incoming flux together. ``angular``:
        a source per ordinate besides (:meth:`_sweep`). ``keep_psi``: (flux,
        angular flux), by one more sweep where GMRES ran."""
        P = self.home.size
        size = P + self._ref_link.size

        def response(x, source=0.0):
            return np.concatenate(self._sweep(g, self._within(g, x[:P]) + source, x[P:]))

        def full(x):
            return self._sweep(g, self._within(g, x[:P]) + q, x[P:], angular=angular, keep_psi=keep_psi)
        x0 = np.concatenate([phi0, self._incoming[g]])
        phi, back, *psi = full(x0)
        residual = np.concatenate([phi, back]) - x0
        # tol bounds the error, not the residual: with little absorption and
        # leakage (small reflected cells) the error is far larger
        norm = np.linalg.norm(residual)
        error = np.linalg.norm(self._error_estimate(g, residual))
        target = (min(tol, 1e-4) * np.linalg.norm(x0 + residual)
                  / max(1.0, error / max(norm, 1e-300)))
        if norm <= target:
            x = x0 + residual
        else:
            M = None
            if self.acceleration == "dsa-gmres":
                M = LinearOperator((size, size), dtype=float,
                                   matvec=lambda r: self._error_estimate(g, r))
            A = LinearOperator((size, size), matvec=lambda x: x - response(x), dtype=float)
            dx, info = gmres(A, residual, M=M, rtol=0.0, atol=target, restart=40, maxiter=20)
            self._stalled = self._stalled or info != 0
            x = x0 + dx
            if keep_psi:
                phi, back, *psi = full(x)
                x = np.concatenate([phi, back])
        self._incoming[g] = x[P:]
        return (x[:P], psi[0]) if keep_psi else x[:P]

    def _cell_average(self, phi):
        return np.bincount(self.home, weights=phi * self.point_volume,
                           minlength=self.N) / self.grid.cell_volume

    def _start(self):
        """(point fluxes, k) of the first outer without a starting flux."""
        return [np.ones(self.home.size) for _ in range(self.G)], 1.0

    def _finish_currents(self, average, currents, k):
        """Complete the face currents of a sweep over the groups, in place, from
        its cell fluxes: nothing to do where the sweep crosses every face."""

    def _positive(self, average, tolerance):
        """The cell averages made positive for the CMFD, or None if that is no detail. SCB undershoots zero deep in a black absorber, by 1e-8 of the
        peak flux: there the CMFD takes the magnitude, as long as the collisions
        this changes stay below ``tolerance`` of all."""
        changed = total = 0.0
        for g, p in enumerate(average):
            rate = np.abs(p) * self.st[g].reshape(-1) * self.grid.cell_volume
            total += rate.sum()
            changed += 2.0 * rate[p <= 0.0].sum()
        if changed > tolerance * total:
            return None
        return [np.maximum(np.abs(p), 1e-30) for p in average]

    # garnet._eigen_driver in place of the loop of ``solve``: the same iterates
    # to rounding. Private and temporary, until every method has moved.
    _shared_eigen_driver = False

    def _solve_shared(self, t0, sweeps0, phi, k, tol_k, tol_source, max_outer, verbose):
        # the CMFD leaves the shape inside its cells (blocks, or mesh cells with
        # a flux per corner) to the outers: mix those, on tighter group solves,
        # whose error the mixing would take for a part of the outer map
        mixed = self._block is not None or self.home.size > self.N
        engine = _MeshSNEngine(self, phi, mixed)
        engine.positive_tol = 0.01 * tol_k
        source = engine.source()
        factor = engine.measure / engine.integral(source)
        engine.scale(factor)
        out = EigenDriver(
            engine, np,
            tolerance=InnerTolerance(share=0.005 if mixed else 0.05,
                                     floor=max(0.01 * tol_k, 1e-10), with_k=True),
            stopping=StoppingTest(tol_k, tol_source,
                                  inner_limit=np.nextafter(max(1e-8, tol_k), 0.0)),
            mixing=SourceAnderson(6, np, guard="restart"),
            max_outer=max_outer, verbose=verbose).solve(source * factor, k)
        self.point_flux = np.stack(engine.phi)
        flux = np.stack([self._cell_average(p) for p in engine.phi])
        return SNResult(
            k_eff=float(out.k), flux=flux, converged=out.converged and not self._stalled,
            outer_iterations=out.outers, solve_seconds=time.perf_counter() - t0,
            n_ordinates=self.M, k_history=[float(x) for x in out.k_history],
            n_sweeps=self._sweep_count - sweeps0)

    def solve(self, tol_k: float = 1e-7, tol_source: float = 1e-6, max_outer: int = 500,
              verbose: bool = False, phi0=None) -> SNResult:
        """k-eigenvalue solve; ``phi0`` (G, n_cells) is a starting flux.
        ``converged`` is False when a within-group solve of the last outer
        missed its tolerance."""
        t0 = time.perf_counter()
        G, sweeps0 = self.G, self._sweep_count
        home, volume = self.home, self.point_volume
        phi, k = self._start()
        if phi0 is not None:
            phi, k = [np.array(p, float).reshape(-1)[home] for p in phi0], 1.0
        if self._shared_eigen_driver:
            return self._solve_shared(t0, sweeps0, phi, k, tol_k, tol_source, max_outer, verbose)
        nsf, chi = ([x.reshape(-1)[home] for x in field] for field in (self.nsf, self.chi))
        scat = [[None if s is None else s.reshape(-1)[home] for s in row]
                for row in self.scatter]
        order = list(range(G))[::-1] if self.adjoint else list(range(G))

        def external(g, fission, fluxes):
            q = chi[g] * fission
            for gf in range(G):
                if gf != g and scat[gf][g] is not None:
                    q = q + scat[gf][g] * fluxes[gf]
            return q

        def scaled(fluxes):
            """The fluxes and their fission source, of mean one: always scaled
            together, or the upscatter source has the wrong size and the outers
            converge at the rate of the upscatter."""
            source = sum(nsf[g] * fluxes[g] for g in range(G))
            factor = volume.sum() / (source @ volume)
            return [p * factor for p in fluxes], source * factor
        phi, source = scaled(phi)
        history, mixed = [], []
        # the CMFD leaves the shape inside its cells (blocks, or mesh cells with
        # a flux per corner) to the outers: mix those, on tighter group solves,
        # whose error the mixing would take for a part of the outer map
        mixer, share = None, 0.05
        if self._block is not None or home.size > self.N:
            mixer, share = CoarseOuterMixer([x * volume for x in nsf]), 0.005
        converged, outer, previous, last_change = False, 0, 1.0, np.inf
        for outer in range(1, max_outer + 1):
            tol = min(1e-3, max(share * previous, 0.01 * tol_k, 1e-10))
            self._stalled = False
            new = list(phi)
            for g in order:
                new[g] = self._solve_group(g, external(g, source / k, new), phi[g], tol)
            ok = False
            if self.outer_acceleration == "cmfd":
                # one more sweep per group gives a flux and currents in balance
                swept, face_currents = [], []
                for g in range(G):
                    q = external(g, source / k, new) + self._within(g, new[g])
                    p, _, J, Jb = self._sweep(g, q, self._incoming[g], currents=True)
                    swept.append(p)
                    face_currents.append((J, Jb))
                average = self._positive([self._cell_average(p) for p in swept], 0.01 * tol_k)
                ok = average is not None
                if ok:
                    self._finish_currents(average, face_currents, k)
                    coarse, k_new, ok = self._cmfd(average, face_currents, k, order)
                if ok:                     # corners keep their shape within a cell
                    new = [p * (c / a)[home] for p, c, a in zip(swept, coarse, average)]
            raw = sum(nsf[g] * new[g] for g in range(G))
            if not ok:
                k_new = k * (raw @ volume) / (source @ volume)
            new, raw = scaled(new)
            dk = abs(k_new - k)
            change = max(np.max(np.abs(new[g] - phi[g])) / max(np.max(np.abs(new[g])), 1e-30)
                         for g in range(G))
            before, phi, k = phi, new, float(k_new)
            history.append(k)
            if verbose:
                print(f"  outer {outer:3d}  k = {k:.7f}  dk = {dk:.2e}  rel = {change:.2e}")
            if dk < tol_k and change < tol_source and tol < max(1e-8, tol_k):
                converged = not self._stalled
                break
            if ok:
                mixed, source = [], raw
                if mixer is not None and outer < max_outer:
                    phi, source = scaled(mixer(before, phi, change)[0])
            else:
                if mixer is not None:
                    mixer.reset()
                if change > 1.1 * last_change:
                    mixed = []
                mixed = (mixed + [(source, raw)])[-6:]
                source = _anderson(mixed)
                source *= volume.sum() / (source @ volume)
            previous, last_change = max(change, dk), change
        self.point_flux = np.stack(phi)
        flux = np.stack([self._cell_average(p) for p in phi])
        return SNResult(k_eff=k, flux=flux, converged=converged, outer_iterations=outer,
                        solve_seconds=time.perf_counter() - t0, n_ordinates=self.M,
                        k_history=history, n_sweeps=self._sweep_count - sweeps0)
