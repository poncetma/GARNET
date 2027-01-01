"""Unstructured finite-volume diffusion on a Gmsh mesh.

Reads a Gmsh 2.2 ``.msh`` file -- 2D triangle/quad cells, or 3D tetrahedra,
hexahedra and prisms -- and solves the multigroup k-eigenvalue diffusion problem
on the arbitrary geometry it describes, the same job FEMFFUSION or GeN-Foam do
from a mesh rather than from a structured lattice. This is the general-geometry
escape hatch: where the structured Cartesian/hex operators need a lattice, this
one needs only cells, their vertices, and per-cell materials.

The scheme is a cell-centred two-point-flux finite volume: for a face shared by
cells i and j, the coupling is A_face / (d_i/D_i + d_j/D_j) with A_face the
shared face measure (edge length in 2D, polygon area in 3D) and d_i, d_j the
normal distances from the centroids to the face; boundary faces get the
Robin/albedo term (vacuum alpha = 1/2). On non-orthogonal meshes (general
triangulations, tets, hanging nodes) a deferred non-orthogonal correction built
from least-squares cell gradients restores consistency (see
:class:`UnstructuredDiffusionSolver`). The 2D and 3D assemblers produce the
same face quantities, so the operator and solver below are dimension-agnostic.
The connectivity is irregular, but
the within-group operator is still applied matrix-free as a pure *gather*: the
faces are stored as a row-wise ELLPACK adjacency (each cell's neighbours padded
to the maximum degree), and the apply reads each cell's neighbour fluxes and
combines them with per-slot weights -- no scatter, hence no GPU atomics, and a
coalesced write, the same access pattern that makes the structured stencils fast
on CUDA. The single NumPy/CuPy code path runs on CPU or GPU and reuses the
structured solvers' Jacobi/Neumann-PCG, putting the general-geometry track on the
GPU alongside the structured lattices rather than the earlier SciPy sparse direct
factorisation. Power iteration drives the outer fission source.
"""

from __future__ import annotations

import math
import numbers
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._arguments import renamed_argument
from ._eigen_driver import (EigenDriver, EigenEngine, InnerTolerance, SourceAnderson,
                            StoppingTest, inner_floor)
from .backend import asnumpy, device_name, get_backend, synchronize
from .cavity import cavity_groups
from .capabilities import Unsupported
from .linalg import get_linear_solver, neumann_preconditioner, pcg
from .stencil import _face_valid, face_alpha


_VACUUM_ALPHA = 0.5


@dataclass
class Mesh:
    """Cells and faces of a 2D or 3D finite-volume mesh.

    ``area`` holds the cell measure (area in 2D, volume in 3D) and each face its
    measure (edge length in 2D, face area in 3D); the two-point-flux operator
    consumes these identically in either dimension.

    The assemblers also record each face's unit normal (owner -> neighbour for
    interior faces, outward for boundary faces) and centre. The solver needs
    them to split the face distance per side and to correct for
    non-orthogonality; a hand-built Mesh without them falls back to the plain
    centroid-distance two-point flux.

    ``face_distances`` (optional, (n_faces, 2)) stores each side's positive
    normal distance in the i/j order of ``faces``. When given it overrides the
    distances derived from the face geometry; vertex-free meshes such as
    :func:`garnet.nodal_mesh.build_rectilinear_mesh_3d` supply it in place of
    normals and centres. The assemblers leave it None.

    :func:`read_gmsh` also fills ``physical_names`` (``{name: (dim, tag)}`` from
    the file's ``$PhysicalNames``, empty when it has none) and ``cell_groups``
    (``{physical tag: sorted cell indices}``, every group each cell was written
    under; ``cell_tag`` holds only the first). ``plane_frame`` is set when
    :func:`assemble_mesh` reduces 3-D node coordinates of a planar mesh to the
    2-D ``coords``: ``(origin (3,), axes (2, 3))`` with node xyz =
    ``origin + coords @ axes`` (see :func:`_planar_coords`). All three are None
    otherwise.
    """

    coords: np.ndarray              # (n_nodes, 2) or (n_nodes, 3)
    cells: list                     # list of node-index tuples (per cell)
    cell_tag: np.ndarray            # (n_cells,) physical/elementary tag per cell
    centroid: np.ndarray            # (n_cells, 2) or (n_cells, 3)
    area: np.ndarray                # (n_cells,) cell measure (2D area / 3D volume)
    faces: list                     # (i, j, face_measure, normal_distance) interior
    bfaces: list                    # (i, face_measure, centroid_to_face_normal_distance) boundary
    face_normal: np.ndarray = None  # (n_faces, dim) unit normal, i -> j
    face_center: np.ndarray = None  # (n_faces, dim) face (or face-overlap) centre
    bface_normal: np.ndarray = None  # (n_bfaces, dim) outward unit normal
    bface_center: np.ndarray = None  # (n_bfaces, dim) boundary face centre
    face_distances: np.ndarray | None = None  # (n_faces, 2) explicit side distances i, j
    physical_names: dict | None = None  # Gmsh name -> (dim, physical tag)
    cell_groups: dict | None = None     # physical tag -> (k,) cell indices in that group
    plane_frame: tuple | None = None    # 2D from 3D nodes: (origin (3,), axes (2, 3))

    @property
    def n_cells(self) -> int:
        return len(self.cells)


# Gmsh element type -> node count, split by dimension.
_GMSH_2D = {2: 3, 3: 4}                          # triangle, quad
_GMSH_3D = {4: 4, 5: 8, 6: 6}                     # tetrahedron, hexahedron, prism
# Area/volume element types we recognise but cannot use (higher-order elements,
# pyramids): refused rather than silently dropped from the mesh.
_GMSH_UNSUPPORTED = {7: "5-node pyramid", 9: "6-node triangle", 10: "9-node quad",
                     11: "10-node tetrahedron", 12: "27-node hexahedron",
                     13: "18-node prism", 14: "14-node pyramid", 16: "8-node quad",
                     17: "20-node hexahedron", 18: "15-node prism",
                     19: "13-node pyramid"}


def read_gmsh(path: str, scale: float = 1.0) -> Mesh:
    """Parse a Gmsh 2.x ASCII mesh and assemble a Mesh.

    Handles 2D meshes of triangles (type 2) / quads (type 3) and 3D meshes of
    tetrahedra (4) / hexahedra (5) / prisms (6). If any 3D volume element is
    present the mesh is built in 3D (surface elements are ignored); otherwise the
    2D path is used. Each element line is ``id type ntags tag... node...``: the
    tag count is read from the line (0, 1, 2, or the 3+ a partitioned mesh
    writes), the first tag (the physical group) becomes the cell tag, and node
    ids are mapped through the $Nodes table, so they need not be contiguous.
    MSH 4 and binary files are refused (export with ``-format msh22``).

    scale : factor applied to every node coordinate (finite, > 0). The solvers
        work in cm and the file's lengths are taken as cm, so a CAD mesh in mm
        needs ``scale=0.1`` (in m, ``scale=100``).

    MSH 2 writes an element once per physical group it belongs to; copies with
    the same type and node set are merged into one cell, whose ``cell_tag`` is
    the first copy's tag, and ``Mesh.cell_groups`` lists every group's cells.
    ``$PhysicalNames`` (``dim tag "name"`` lines) is read into
    ``Mesh.physical_names`` as ``{name: (dim, tag)}``; a name used in several
    dimensions maps to its group of the cells' dimension (2 or 3), and an MSH
    2.0 file, whose lines carry no dimension, gives dim None. A 2D mesh may lie
    in any plane: see :func:`_planar_coords` for the coordinates it gets.
    """
    if (not isinstance(scale, numbers.Real) or isinstance(scale, bool)
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError(f"scale must be finite and positive, got {scale!r}")
    with open(path) as fh:
        lines = [ln.strip() for ln in fh.read().splitlines()]
    if "$MeshFormat" in lines:
        head = lines[lines.index("$MeshFormat") + 1].split()
        version, file_type = head[0], (head[1] if len(head) > 1 else "0")
        if int(float(version)) != 2:
            raise ValueError(f"{path}: Gmsh MSH {version} is not supported; only "
                             "the ASCII 2.x format is read (export with "
                             "`gmsh -format msh22` or Mesh.MshFileVersion = 2.2)")
        if file_type != "0":
            raise ValueError(f"{path}: binary MSH files are not supported; "
                             "write ASCII (Mesh.Binary = 0)")
    ni = lines.index("$Nodes")
    nn = int(lines[ni + 1])
    coords = np.zeros((nn, 3))
    node_index = {}                              # Gmsh node id -> row of coords
    for k in range(nn):
        t = lines[ni + 2 + k].split()
        node_index[int(t[0])] = k
        coords[k] = (float(t[1]), float(t[2]), float(t[3]))
    coords *= float(scale)
    ei = lines.index("$Elements")
    ne = int(lines[ei + 1])
    elems = [[int(x) for x in lines[ei + 2 + k].split()] for k in range(ne)]
    for t in elems:
        if t[1] in _GMSH_UNSUPPORTED:
            raise ValueError(f"{path}: element {t[0]} is a {_GMSH_UNSUPPORTED[t[1]]} "
                             f"(Gmsh type {t[1]}); only first-order triangles, "
                             "quads, tetrahedra, hexahedra and prisms are supported")
    is_3d = any(t[1] in _GMSH_3D for t in elems)
    table = _GMSH_3D if is_3d else _GMSH_2D
    cells, tags, first = [], [], {}
    groups = defaultdict(list)                   # physical tag -> cells written under it
    for t in elems:
        nnode = table.get(t[1])
        if nnode is None:
            continue
        ntags = t[2]
        nodes = t[3 + ntags:]
        if len(nodes) != nnode:
            raise ValueError(f"{path}: element {t[0]} (type {t[1]}, {ntags} tags) "
                             f"lists {len(nodes)} nodes, expected {nnode}")
        try:
            cell = tuple(node_index[g] for g in nodes)
        except KeyError as err:
            raise ValueError(f"{path}: element {t[0]} references node {err.args[0]}, "
                             "which is not in $Nodes") from None
        tag = t[3] if ntags else 0               # first tag (physical / assembly id)
        # An element in several physical groups is written once per group: its
        # copies (same type and node set) are one cell, tagged by the first.
        c = first.setdefault((t[1],) + tuple(sorted(cell)), len(cells))
        if c == len(cells):
            cells.append(cell)
            tags.append(tag)
        groups[tag].append(c)
    names, cell_dim = {}, (3 if is_3d else 2)
    if "$PhysicalNames" in lines:
        pi = lines.index("$PhysicalNames")
        for ln in lines[pi + 2:pi + 2 + int(lines[pi + 1])]:
            head, _, name = ln.partition('"')    # dim tag "name" (MSH 2.0: tag "name")
            nums = [int(v) for v in head.split()]
            dim = nums[0] if len(nums) > 1 else None
            name = name.rsplit('"', 1)[0]
            if name not in names or dim == cell_dim:
                names[name] = (dim, nums[-1])
    mesh = (assemble_mesh_3d if is_3d else assemble_mesh)(coords, cells, tags)
    mesh.physical_names = names
    mesh.cell_groups = {g: np.unique(v) for g, v in groups.items()}
    return mesh


def _planar_coords(coords, cells):
    """2D coordinates of a planar 3D surface mesh, and the frame they are in.

    Gmsh writes x, y, z for every node. A mesh in a coordinate plane -- the
    nodes the cells use span at most 1e-9 of the mesh size along z, y or x,
    tested in that order -- drops that axis and keeps the other two in their
    natural order, unrotated and uncentred: (x, y), (x, z) or (y, z). Boxes and
    centroid selectors then act in the file's own coordinates. A mesh in any
    other plane must be rotated first or every area and distance comes out
    wrong: the plane is fitted (SVD) through the nodes the cells use and the
    nodes are expressed in an orthonormal basis of it, centred on their mean --
    an isometry, so the finite-volume geometry is exact. Non-coplanar nodes (a
    curved shell) are refused.

    Returns ``(coords_2d, (origin, axes))``: node xyz = ``origin + coords_2d @
    axes`` with ``axes`` (2, 3) orthonormal rows -- the two kept unit vectors
    and the plane's offset along the dropped axis for a coordinate plane, the
    fitted basis and the nodes' mean for any other.
    """
    used = np.unique(np.fromiter((n for ns in cells for n in ns), dtype=np.int64))
    if used.size == 0:
        return coords[:, :2].copy(), (np.zeros(3), np.eye(3)[:2])
    P = coords[used]
    scale = max(float(np.ptp(P, axis=0).max()), 1e-300)
    for k in (2, 1, 0):                          # plane normal along z, y, x
        if np.ptp(P[:, k]) <= 1e-9 * scale:
            origin = np.zeros(3)
            origin[k] = P[:, k].mean()
            return np.delete(coords, k, axis=1), (origin, np.delete(np.eye(3), k, axis=0))
    origin = P.mean(0)
    _, sv, vt = np.linalg.svd(P - origin, full_matrices=False)
    if sv[2] > 1e-9 * scale * np.sqrt(len(P)):
        raise ValueError("2D elements are not coplanar (the mesh is a curved "
                         "surface); only planar 2D meshes are supported")
    return (coords - origin) @ vt[:2].T, (origin, vt[:2])


def _side_distances(normal, center, ci, cj, centroid):
    """Normal distances from the two cell centres to a face, each positive for a
    convex cell; a non-positive one means a non-convex or inverted cell, whose
    two-point flux has no meaning."""
    di = float(normal @ (center - centroid[ci]))
    dj = float(normal @ (centroid[cj] - center)) if cj is not None else 1.0
    if di <= 0.0 or dj <= 0.0:
        raise ValueError(f"cell {ci if di <= 0.0 else cj} has its centroid on the "
                         "far side of one of its faces (non-convex or inverted cell)")
    return di, dj


# Two one-cell faces whose vertices all lie within this fraction of the smaller
# face's size (edge length in 2D, sqrt(area) in 3D) of each other's line/plane
# are one non-conforming interface. Until 2026-12-16 the faces were grouped by
# their (normal, offset) rounded to 7 decimals, so a node off by round-off split
# an interface into two internal vacuum surfaces, measured 2026-12-16 with the
# nodes rounded to 1e-4 cm: HP-MR drum band (refine=3) -840 pcm, 1:3 squares
# rotated 30 degrees -33,241 pcm, rotated 2|6 hex blocks -9,281 pcm. A relative
# tolerance follows the local mesh size; an absolute one cannot serve both
# 0.01 cm pin cells and 20 cm reflector blocks.
_PAIR_RTOL = 1e-3
# Overlaps and uncovered remainders below this fraction of the face measure
# are round-off slivers (rounding moves an endpoint by up to ~2 tolerances, a
# 3D face outline by its perimeter times that): dropped, i.e. closed, rather
# than kept as a pair or as a boundary sliver that the internal-boundary check
# would flag.
_SLIVER_RTOL = 4.0 * _PAIR_RTOL


def _near_pairs(xa, ra, xb, rb):
    """All (ia, ib) with |xa[ia] - xb[ib]| <= ra[ia] + rb[ib], sorted.

    One KD-tree per power-of-two class of ``rb``, so a few large faces or cells
    (a graded reflector) do not widen every query to their size."""
    from scipy.spatial import cKDTree

    empty = np.zeros(0, dtype=np.int64)
    if len(xa) == 0 or len(xb) == 0:
        return empty, empty
    rb_max = float(rb.max())
    cls = np.floor(np.log2(np.maximum(rb, 1e-12 * rb_max if rb_max > 0 else 1.0)))
    ia_all, ib_all = [], []
    for c in np.unique(cls):
        sel = np.flatnonzero(cls == c)
        hits = cKDTree(xb[sel]).query_ball_point(xa, ra + rb[sel].max(),
                                                 return_sorted=False)
        lens = np.fromiter(map(len, hits), dtype=np.int64, count=len(hits))
        if not lens.sum():
            continue
        ia = np.repeat(np.arange(len(xa), dtype=np.int64), lens)
        ib = sel[np.concatenate([h for h in hits if h]).astype(np.int64)]
        d = np.sqrt(((xa[ia] - xb[ib]) ** 2).sum(1))
        keep = d <= ra[ia] + rb[ib]
        ia_all.append(ia[keep])
        ib_all.append(ib[keep])
    if not ia_all:
        return empty, empty
    ia, ib = np.concatenate(ia_all), np.concatenate(ib_all)
    order = np.lexsort((ib, ia))
    return ia[order], ib[order]


def _pad_vertices(polys, dim):
    """(n, k_max, dim) face vertices, short faces padded with their last vertex
    (harmless for the max-distance and projection tests below)."""
    lens = np.fromiter(map(len, polys), dtype=np.int64, count=len(polys))
    V = np.zeros((len(polys), int(lens.max()) if len(polys) else 1, dim))
    for L in np.unique(lens):
        sel = np.flatnonzero(lens == L)
        V[sel, :L] = np.array([np.asarray(polys[s], dtype=float) for s in sel])
        V[sel, L:] = V[sel, L - 1:L]
    return V, lens


def _clip_convex(poly, clip):
    """Sutherland-Hodgman: the part of convex polygon ``poly`` inside convex,
    counter-clockwise polygon ``clip`` (both (m, 2) arrays)."""
    out = list(poly)
    for k in range(len(clip)):
        a, b = clip[k], clip[(k + 1) % len(clip)]
        e = b - a
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) >= 0.0

        for m in range(len(inp)):
            p, q = inp[m], inp[(m + 1) % len(inp)]
            pin, qin = inside(p), inside(q)
            if pin:
                out.append(p)
            if pin != qin:
                dp, dq = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]), \
                    e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])
                out.append(p + (q - p) * (dp / (dp - dq)))
    return np.array(out)


def _polygon_area_centroid_2d(P):
    """Area and centroid of a simple polygon (shoelace); signed area > 0 for CCW."""
    x, y = P[:, 0], P[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a2 = float(cr.sum())
    if abs(a2) <= 0.0:
        return 0.0, P.mean(0)
    return 0.5 * a2, np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (3.0 * a2)


def _match_nonconforming(owner, normals, centers, measures, polys, centroid, dim):
    """Pair one-cell faces that overlap across a non-conforming interface.

    The faces listed (owner cell, normal of any sign, centre, measure, vertices)
    are those touched by a single cell. A face of a locally refined region meets
    its coarse neighbour face without sharing its node set (2:1, 1:3, 1:4,
    multi-level, or arbitrary non-matching), so the two show up here as separate
    one-cell faces lying in the same line (2D) or plane (3D), with their cells on
    opposite sides and positive overlap. Each such overlap is an interior face
    carrying the overlap measure; whatever part of a one-cell face no opposite
    face covers is a true boundary.

    Candidates are faces of different cells whose circumscribed balls meet
    (KD-tree), whose outward normals face each other, and whose vertices lie
    within ``_PAIR_RTOL`` of the smaller face's size of the other face's
    line/plane: a round-off tolerance at the local mesh size, so nodes written
    with a few digits still pair. The outer boundary of a conforming mesh has no
    two faces facing each other, so it is left untouched (bit-for-bit).

    Returns (pairs, leftovers): pairs = [(fa, fb, measure, centre)] with the
    overlap taken in fa's line/plane, leftovers = {f: [(measure, centre), ...]}
    for every face with a nonzero overlap (faces absent from it are wholly
    boundary).
    """
    nb = len(owner)
    if nb == 0:
        return [], {}
    owner = np.asarray(owner, dtype=np.int64)
    N = np.asarray(normals, dtype=float).reshape(nb, dim)
    X = np.asarray(centers, dtype=float).reshape(nb, dim)
    A = np.asarray(measures, dtype=float)
    out = np.einsum("fd,fd->f", N, X - centroid[owner]) < 0.0
    N = np.where(out[:, None], -N, N)                  # outward from each owner
    V, nv = _pad_vertices(polys, dim)
    R = np.sqrt(((V - X[:, None]) ** 2).sum(2)).max(1)
    h = A if dim == 2 else np.sqrt(A)

    ia, ib = _near_pairs(X, R, X, R)
    m = (ia < ib) & (owner[ia] != owner[ib])
    ia, ib = ia[m], ib[m]
    m = np.einsum("pd,pd->p", N[ia], N[ib]) < -0.5    # cells on opposite sides
    ia, ib = ia[m], ib[m]
    tol = _PAIR_RTOL * np.minimum(h[ia], h[ib])
    da = np.abs(np.einsum("pkd,pd->pk", V[ib] - X[ia][:, None], N[ia])).max(1)
    db = np.abs(np.einsum("pkd,pd->pk", V[ia] - X[ib][:, None], N[ib])).max(1)
    m = (da <= tol) & (db <= tol)
    ia, ib = ia[m], ib[m]

    pairs, covered = [], defaultdict(list)
    if dim == 2:
        u = np.stack([-N[ia, 1], N[ia, 0]], axis=1)    # direction along a's line
        sa = np.einsum("pkd,pd->pk", V[ia, :2], u)
        sb = np.einsum("pkd,pd->pk", V[ib, :2], u)
        lo = np.maximum(sa.min(1), sb.min(1))
        hi = np.minimum(sa.max(1), sb.max(1))
        keep = hi - lo > _SLIVER_RTOL * np.minimum(h[ia], h[ib])
        base = X[ia] - np.einsum("pd,pd->p", u, X[ia])[:, None] * u   # s = 0 on a's line
        p_lo = base + lo[:, None] * u
        p_hi = base + hi[:, None] * u
        for q in np.flatnonzero(keep):
            fa, fb = int(ia[q]), int(ib[q])
            pairs.append((fa, fb, float(hi[q] - lo[q]), 0.5 * (p_lo[q] + p_hi[q])))
            covered[fa].append((p_lo[q], p_hi[q]))
            covered[fb].append((p_lo[q], p_hi[q]))
    else:
        for fa, fb in zip(ia.tolist(), ib.tolist()):
            # Project both onto a's plane and clip the convex polygons.
            n = N[fa]
            e1 = np.cross(n, [1.0, 0.0, 0.0])
            if np.linalg.norm(e1) < 0.5:
                e1 = np.cross(n, [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            P = []
            for f in (fa, fb):
                Q = V[f, :nv[f]] @ np.c_[e1, e2]
                P.append(Q[::-1] if _polygon_area_centroid_2d(Q)[0] < 0.0 else Q)
            clip = _clip_convex(P[0], P[1])
            if len(clip) < 3:
                continue
            Ao, c2 = _polygon_area_centroid_2d(clip)
            if Ao <= _SLIVER_RTOL * min(A[fa], A[fb]):
                continue
            c3 = c2[0] * e1 + c2[1] * e2 + float(n @ X[fa]) * n
            pairs.append((fa, fb, Ao, c3))
            covered[fa].append((Ao, c3))
            covered[fb].append((Ao, c3))

    leftovers = {}
    for f, parts in covered.items():
        rest = []
        if dim == 2:
            u = np.array([-N[f, 1], N[f, 0]])
            p = V[f, 0]
            s0, s1 = sorted((float(u @ p), float(u @ V[f, 1])))
            base = p - (u @ p) * u
            cut = _SLIVER_RTOL * h[f]
            cur = s0
            for lo, hi in sorted(sorted((float(u @ a), float(u @ b))) for a, b in parts):
                if lo - cur > cut:
                    rest.append((lo - cur, base + 0.5 * (cur + lo) * u))
                cur = max(cur, hi)
            if s1 - cur > cut:
                rest.append((s1 - cur, base + 0.5 * (cur + s1) * u))
        else:
            A_left = A[f] - sum(Ao for Ao, _ in parts)
            if A_left > _SLIVER_RTOL * A[f]:
                c_left = (A[f] * X[f] - sum(Ao * c for Ao, c in parts)) / A_left
                rest.append((A_left, c_left))
        leftovers[f] = rest
    return pairs, leftovers


def _finish_faces(dim, centroid, interior, boundary, nonconf):
    """Common tail of the 2D and 3D assemblers.

    interior : arrays (i, j, measure, unit normal, centre) of the conforming shared faces.
    boundary : [(i, measure, unit normal, centre, vertices, node ids)] one-cell
               faces (normal any sign).
    nonconf  : True to search the one-cell faces for non-conforming overlaps.
    Orients every normal (owner -> neighbour / outward), splits matched
    non-conforming faces, and returns the Mesh face lists and geometry arrays,
    plus the node ids of each boundary face's parent one-cell face (for
    :func:`_check_internal_boundaries`).
    """
    faces, fn, fc, bfaces, bn, bc, bnodes = [], [], [], [], [], [], []

    def add_interior(i, j, A, n, x):
        if n @ (x - centroid[i]) < 0.0:
            n = -n
        di, dj = _side_distances(n, x, i, j, centroid)
        faces.append((i, j, A, di + dj))
        fn.append(n)
        fc.append(x)

    def add_boundary(i, A, n, x, nodes):
        if n @ (x - centroid[i]) < 0.0:
            n = -n
        di, _ = _side_distances(n, x, i, None, centroid)
        bfaces.append((i, A, di))
        bn.append(n)
        bc.append(x)
        bnodes.append(nodes)

    ci, cj, A, N, X = interior
    N = np.where((np.einsum("fd,fd->f", N, X - centroid[ci]) < 0.0)[:, None], -N, N)
    di = np.einsum("fd,fd->f", N, X - centroid[ci])
    dj = np.einsum("fd,fd->f", N, centroid[cj] - X)
    bad = np.flatnonzero((di <= 0.0) | (dj <= 0.0))
    if len(bad):                                       # raises, naming the cell
        _side_distances(N[bad[0]], X[bad[0]], int(ci[bad[0]]), int(cj[bad[0]]), centroid)
    faces = list(zip(ci.tolist(), cj.tolist(), A.tolist(), (di + dj).tolist()))
    if nonconf:
        owner = [b[0] for b in boundary]
        normals = [b[2] for b in boundary]
        pairs, leftovers = _match_nonconforming(
            owner, normals, [b[3] for b in boundary], [b[1] for b in boundary],
            [b[4] for b in boundary], centroid, dim)
        for fa, fb, A, x in pairs:
            add_interior(int(owner[fa]), int(owner[fb]), A, normals[fa], x)
        for k, (i, A, n, x, _, nodes) in enumerate(boundary):
            if k in leftovers:
                for Ar, xr in leftovers[k]:
                    add_boundary(i, Ar, n, xr, nodes)
            else:
                add_boundary(i, A, n, x, nodes)
    else:
        for i, A, n, x, _, nodes in boundary:
            add_boundary(i, A, n, x, nodes)
    as_arr = lambda v: np.array(v, dtype=float).reshape(len(v), dim)
    fn, fc = np.concatenate([N, as_arr(fn)]), np.concatenate([X, as_arr(fc)])
    return faces, fn, fc, bfaces, as_arr(bn), as_arr(bc), bnodes


# Outward probe distance for the internal-boundary check, as a fraction of the
# owner's centroid-to-face distance: deep enough to clear round-off and any
# gap the pairing tolerance leaves, shallow enough that only a hole narrower
# than ~1/20 of a cell (never a modelling choice) could be taken for a missed
# interface.
_PROBE_FRACTION = 0.1


def _cell_radii(mesh, cells_idx):
    """Largest centroid-to-vertex distance of each listed cell."""
    cl = [mesh.cells[c] for c in cells_idx]
    lens = np.fromiter(map(len, cl), dtype=np.int64, count=len(cl))
    R = np.zeros(len(cl))
    for L in np.unique(lens):
        sel = np.flatnonzero(lens == L)
        nodes = np.array([cl[s] for s in sel], dtype=np.int64)
        R[sel] = np.sqrt(((mesh.coords[nodes] - mesh.centroid[cells_idx[sel]][:, None])
                          ** 2).sum(2)).max(1)
    return R


def _check_internal_boundaries(mesh, bnodes):
    """Refuse boundary faces lying inside the mesh; warn about enclosed cavities.

    A boundary face gets the outer boundary condition (vacuum by default), so a
    coarse/fine interface the assembler failed to pair becomes an internal
    vacuum surface without any other symptom (-33,000 pcm on the rotated 1:3
    squares of 2026-12-16). Two checks on the assembled boundary faces:

    1. Each face is probed a short distance outside it (``_PROBE_FRACTION`` of
       its owner's centroid-to-face distance). A probe landing strictly inside
       another cell, not a neighbour of the owner, means the space behind the
       face is meshed: an unpaired interface (nodes off by more than
       ``_PAIR_RTOL`` of the face size) or overlapping cells. No valid mesh does
       that, so it raises ``ValueError`` with the count and locations.
       (Neighbours are exempt: the leftover of a 3D face partly covered by a
       neighbour has one area-weighted centre that may fall on the covered
       part.)
    2. Boundary faces are grouped into surfaces through shared nodes. A closed
       surface (sum of A n ~ 0) whose outward normals point into the volume it
       encloses (sum of A n.x < 0, the divergence theorem with the sign
       flipped) bounds a cavity: an unmeshed hole inside the mesh. That can be
       intended (a void channel left out of the mesh), so it only warns, with
       the count and the cavity centres; its surface takes the outer boundary
       condition, which for vacuum is a black absorber, not a void.

    Cost: KD-tree queries and array operations over the boundary faces only,
    plus one pass over the interior face list when a probe needs a cell's
    planes. Measured 2026-12-16 (CPU): 0.03 s for 1e6 rotated quads (47 s to
    assemble), 0.05 s for 1.25e5 rotated hexes (26 s to assemble). Hand-built
    meshes without face normals are not checked.
    """
    nb = len(mesh.bfaces)
    if nb == 0 or mesh.bface_normal is None or mesh.bface_center is None:
        return
    nc = mesh.n_cells
    bown = np.fromiter((b[0] for b in mesh.bfaces), dtype=np.int64, count=nb)
    bA = np.fromiter((b[1] for b in mesh.bfaces), dtype=float, count=nb)
    bdi = np.fromiter((b[2] for b in mesh.bfaces), dtype=float, count=nb)
    Nb, Xb = mesh.bface_normal, mesh.bface_center

    # 1. Probes just outside each boundary face.
    d = _PROBE_FRACTION * bdi
    P = Xb + d[:, None] * Nb
    U = np.unique(bown)                   # only boundary cells can hold a probe
    k, ic = _near_pairs(P, np.zeros(nb), mesh.centroid[U], _cell_radii(mesh, U))
    c = U[ic]
    m = c != bown[k]
    k, c = k[m], c[m]
    if len(k):
        fij = np.array([(f[0], f[1]) for f in mesh.faces], dtype=np.int64).reshape(-1, 2)
        inC = np.zeros(nc, dtype=bool)
        inC[c] = True
        si, sj, sb = inC[fij[:, 0]], inC[fij[:, 1]], inC[bown]
        pc = np.concatenate([fij[si, 0], fij[sj, 1], bown[sb]])
        pn = np.concatenate([mesh.face_normal[si], -mesh.face_normal[sj], Nb[sb]])
        px = np.concatenate([mesh.face_center[si], mesh.face_center[sj], Xb[sb]])
        order = np.argsort(pc, kind="stable")
        pc, pn, px = pc[order], pn[order], px[order]
        start = np.searchsorted(pc, c, "left")
        cnt = np.searchsorted(pc, c, "right") - start
        first = np.cumsum(cnt) - cnt
        rep = np.repeat(np.arange(len(k)), cnt)
        idx = np.repeat(start, cnt) + np.arange(int(cnt.sum())) - np.repeat(first, cnt)
        val = np.einsum("qd,qd->q", pn[idx], P[k[rep]] - px[idx])
        inside = np.maximum.reduceat(val, first) < -1e-3 * d[k]
        k, c = k[inside], c[inside]
        if len(k):
            keys = np.sort(np.concatenate([fij[:, 0] * nc + fij[:, 1],
                                           fij[:, 1] * nc + fij[:, 0]]))
            q = bown[k] * nc + c
            pos = np.minimum(np.searchsorted(keys, q), max(len(keys) - 1, 0))
            nbr = (keys[pos] == q) if len(keys) else np.zeros(len(q), dtype=bool)
            k, c = k[~nbr], c[~nbr]
        if len(k):
            bad, first_hit = np.unique(k, return_index=True)
            where = "; ".join(
                f"face of cell {int(bown[f])} at {np.round(Xb[f], 6).tolist()} "
                f"(behind it: cell {int(c[h])})"
                for f, h in zip(bad[:3], first_hit[:3]))
            raise ValueError(
                f"{len(bad)} boundary faces (total measure {bA[bad].sum():.6g}) lie "
                "inside the mesh: the space just outside each belongs to another "
                "cell, so they would act as internal vacuum surfaces. Either an "
                "interface was not paired (its nodes are off the shared "
                f"line/plane by more than {_PAIR_RTOL:g} of the face size: "
                "rounded or perturbed coordinates) or cells overlap. "
                f"First: {where}. Fix the mesh coordinates.")

    # 2. Enclosed cavities (boundary surfaces facing inwards).
    if bnodes is None or len(bnodes) != nb:
        return
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lens = np.fromiter(map(len, bnodes), dtype=np.int64, count=nb)
    cols = np.fromiter((v for ns in bnodes for v in ns), dtype=np.int64,
                       count=int(lens.sum()))
    nn = len(mesh.coords)
    g = coo_matrix((np.ones(len(cols)), (np.repeat(np.arange(nb), lens), nb + cols)),
                   shape=(nb + nn, nb + nn))
    _, lab = connected_components(g, directed=False)
    _, lab = np.unique(lab[:nb], return_inverse=True)
    SA = np.bincount(lab, bA)
    SN = np.stack([np.bincount(lab, bA * Nb[:, a]) for a in range(Nb.shape[1])], 1)
    x0 = Xb.mean(0)
    SX = np.bincount(lab, bA * np.einsum("fd,fd->f", Nb, Xb - x0))
    ext = float(np.ptp(Xb, axis=0).max()) or 1.0
    cav = (np.sqrt((SN ** 2).sum(1)) <= 1e-3 * SA) & (SX < -1e-9 * SA * ext)
    if cav.any():
        sel = cav[lab]
        cen = np.stack([np.bincount(lab, bA * Xb[:, a]) for a in range(Xb.shape[1])], 1)
        cen = cen[cav] / SA[cav, None]
        warnings.warn(
            f"{int(sel.sum())} boundary faces bound {int(cav.sum())} cavities "
            "enclosed by the mesh (unmeshed holes); their surface takes the outer "
            "boundary condition (vacuum by default: a black absorber, not a void). "
            "Cavity centres: "
            + "; ".join(str(np.round(x, 4).tolist()) for x in cen[:3])
            + (" ..." if cav.sum() > 3 else "")
            + ". Mesh the region (void or a material) if it is not meant to absorb.",
            stacklevel=3)


def _by_length(cells):
    """(cell numbers, node array) of the cells of each node count."""
    lens = np.fromiter(map(len, cells), dtype=np.int64, count=len(cells))
    for L in np.unique(lens):
        sel = np.flatnonzero(lens == L)
        yield sel, np.array([cells[s] for s in sel], dtype=np.int64).reshape(len(sel), L)


def _group_faces(owner, keys):
    """Match faces with the same sorted nodes ``keys`` (rows).

    Returns (first, second, count), one entry per distinct face in order of first
    appearance: the rows of its first and last occurrence and how often it occurs."""
    _, first, inverse, count = np.unique(keys, axis=0, return_index=True, return_inverse=True,
                                         return_counts=True)
    inverse = np.asarray(inverse).reshape(-1)
    last = np.zeros(len(first), dtype=np.int64)
    np.maximum.at(last, inverse, np.arange(len(owner)))
    order = np.argsort(first, kind="stable")
    return first[order], last[order], count[order]


def assemble_mesh(coords, cells, tags) -> Mesh:
    """Build a Mesh (centroids, areas, interior/boundary faces) from polygons.

    coords : (n_nodes, 2) node coordinates ((n_nodes, 3) is accepted for a planar
    mesh in any orientation; :func:`_planar_coords` reduces it to 2D and
    ``Mesh.plane_frame`` records the frame). cells : list of node-index tuples,
    each a convex polygon. tags : one integer per cell (material/assembly id). A
    face is a boundary face when only one cell borders it.

    Nonconforming (locally-refined) interfaces are supported in general: two
    one-cell edges that are collinear, overlap with positive length and have
    their cells on opposite sides are coupled through an interior face carrying
    the overlap length -- the standard conservative two-point-flux treatment.
    That covers 2:1 hanging nodes, 1:3, 1:4, multi-level refinement and
    arbitrary non-matching edges; any uncovered remainder stays a boundary.
    "Collinear" allows round-off at the local mesh size: nodes within
    ``_PAIR_RTOL`` (1e-3) of the smaller edge's length of the other edge's line
    (a file written with a few decimals). Conforming meshes are unaffected
    (their one-cell edges are the outer boundary, with every cell on the
    inside).

    The boundary is then checked (:func:`_check_internal_boundaries`): a
    boundary edge with another cell just outside it (an interface left unpaired,
    overlapping cells) raises ``ValueError``; a closed boundary loop enclosing
    an unmeshed hole warns.
    """
    coords = np.asarray(coords, dtype=float)
    frame = None
    if coords.ndim == 2 and coords.shape[1] == 3:
        coords, frame = _planar_coords(coords, cells)
    cells = [tuple(int(n) for n in c) for c in cells]
    nc = len(cells)
    centroid = np.zeros((nc, 2))
    area = np.zeros(nc)
    owner, slot, ends = [], [], []
    for sel, nodes in _by_length(cells):
        P, Q = coords[nodes], coords[np.roll(nodes, -1, axis=1)]
        origin = P[:, :1]                         # keeps the digits far from (0, 0)
        p, q = P - origin, Q - origin
        cross = p[..., 0] * q[..., 1] - q[..., 0] * p[..., 1]
        signed = 0.5 * cross.sum(1)
        area[sel] = abs(signed)
        flat = np.flatnonzero(~(area[sel] > 0.0))
        if len(flat):
            c = int(sel[flat[0]])
            raise ValueError(f"cell {c} {cells[c]} has zero area (degenerate or repeated nodes)")
        centroid[sel] = P[:, 0] + ((p + q) * cross[..., None]).sum(1) / (6.0 * signed)[:, None]
        m = nodes.shape[1]
        owner.append(np.repeat(sel, m))
        slot.append(np.tile(np.arange(m), len(sel)))
        ends.append(np.sort(np.stack([nodes, np.roll(nodes, -1, axis=1)], -1).reshape(-1, 2), axis=1))
    if nc:
        order = np.lexsort((np.concatenate(slot), np.concatenate(owner)))
        owner, ends = np.concatenate(owner)[order], np.concatenate(ends)[order]
    else:
        owner, ends = np.zeros(0, np.int64), np.zeros((0, 2), np.int64)
    first, last, count = _group_faces(owner, ends)
    if np.any(count > 2):
        f = np.flatnonzero(count > 2)[0]
        raise ValueError(f"edge {tuple(ends[first[f]].tolist())} is shared by {count[f]} cells "
                         "(overlapping or non-manifold mesh)")
    P, Q = coords[ends[first, 0]], coords[ends[first, 1]]
    T = Q - P
    length = np.hypot(T[:, 0], T[:, 1])
    normal, middle = np.column_stack([T[:, 1], -T[:, 0]]) / length[:, None], 0.5 * (P + Q)
    two = count == 2
    interior = (owner[first[two]], owner[last[two]], length[two], normal[two], middle[two])
    boundary = [(int(owner[first[f]]), float(length[f]), normal[f], middle[f], (P[f], Q[f]),
                 tuple(ends[first[f]].tolist())) for f in np.flatnonzero(~two)]
    faces, fn, fc, bfaces, bn, bcen, bnodes = _finish_faces(2, centroid, interior,
                                                            boundary, True)
    mesh = Mesh(coords=coords, cells=cells, cell_tag=np.asarray(tags), centroid=centroid,
                area=area, faces=faces, bfaces=bfaces, face_normal=fn, face_center=fc,
                bface_normal=bn, bface_center=bcen, plane_frame=frame)
    _check_internal_boundaries(mesh, bnodes)
    return mesh


# Local face node-orderings per 3D element type, keyed by node count. Orientation
# is irrelevant here: face areas and cell volumes are taken in magnitude and a
# face is identified by the *set* of its nodes, so any consistent enumeration of
# each element's bounding faces works. (Gmsh 4=tet, 5=hex, 6=prism/wedge.)
_TET_FACES = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
_HEX_FACES = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
              (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
_PRISM_FACES = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
_FACE_TEMPLATES = {4: _TET_FACES, 8: _HEX_FACES, 6: _PRISM_FACES}


def _cross3(a, b):
    """Cross product along the last axis."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def _poly_area_centroid_3d(pts):
    """Areas, area-weighted centroids and unit normals of planar polygons in 3D,
    pts (n, nodes, 3) (fan triangulation; the normal is the area-weighted mean,
    so a slightly warped quad gets its average plane)."""
    p0 = pts[:, 0]
    atot, csum, nsum = np.zeros(len(pts)), np.zeros((len(pts), 3)), np.zeros((len(pts), 3))
    for i in range(1, pts.shape[1] - 1):
        cr = _cross3(pts[:, i] - p0, pts[:, i + 1] - p0)
        a = 0.5 * np.sqrt((cr * cr).sum(1))
        atot += a
        csum += a[:, None] * (p0 + pts[:, i] + pts[:, i + 1]) / 3.0
        nsum += 0.5 * cr
    nlen = np.linalg.norm(nsum, axis=1)
    normal = nsum / np.where(nlen > 0, nlen, 1.0)[:, None]
    centre = np.where((atot > 0)[:, None], csum / np.where(atot > 0, atot, 1.0)[:, None],
                      pts.mean(1))
    return atot, centre, normal


def _cell_volume_centroid_3d(cell_pts, faces_local):
    """Volumes and volume-weighted centroids of star-convex polyhedra of one
    type, cell_pts (n, nodes, 3).

    Decomposes into tetrahedra from a seed point (the vertex mean) to a fan
    triangulation of every bounding face. Exact for convex tets/hexes/prisms.
    """
    g = cell_pts.mean(1)
    vtot, csum = np.zeros(len(g)), np.zeros((len(g), 3))
    for f in faces_local:
        fp = cell_pts[:, list(f)]
        p0 = fp[:, 0]
        for i in range(1, len(f) - 1):
            v = abs((_cross3(fp[:, i] - g, fp[:, i + 1] - g) * (p0 - g)).sum(1)) / 6.0
            vtot += v
            csum += v[:, None] * (g + p0 + fp[:, i] + fp[:, i + 1]) / 4.0
    return vtot, np.where((vtot > 0)[:, None], csum / np.where(vtot > 0, vtot, 1.0)[:, None], g)


def assemble_mesh_3d(coords, cells, tags) -> Mesh:
    """Build a 3D Mesh (volumes, centroids, interior/boundary faces) from cells.

    coords : (n_nodes, 3) node coordinates. cells : list of node-index tuples,
    each a tetrahedron (4 nodes), prism/wedge (6) or hexahedron (8) in Gmsh
    ordering. tags : one integer per cell (material id). Two cells share a face
    when they share the same set of face nodes; a face touched by one cell is a
    boundary face -- unless it is coplanar with, overlaps, and faces the cell
    across one or more other one-cell faces (a non-conforming interface from
    local refinement, hanging nodes on faces or edges). Those are clipped
    against each other (convex polygon intersection) and coupled through the
    overlap area, as the 2D assembler does with collinear edges, with the same
    round-off tolerance (``_PAIR_RTOL`` of sqrt(face area)) and the same
    internal-boundary check (raise) and cavity warning.

    The returned Mesh carries the same two-point-flux quantities the 2D path
    does -- so `Mesh.area` holds the cell *volume* and each face its *area* and
    normal centroid-to-centroid (or centroid-to-face) distance -- and drives the
    exact same operator and solver.
    """
    coords = np.asarray(coords, dtype=float)
    cells = [tuple(int(n) for n in c) for c in cells]
    nc = len(cells)
    centroid = np.zeros((nc, 3))
    volume = np.zeros(nc)
    # one row per cell face: owner, position in the cell, nodes padded with -1
    owner, slot, gface = [], [], []
    for c, ns in enumerate(cells):
        if len(ns) not in _FACE_TEMPLATES:
            raise ValueError(f"cell {c} has {len(ns)} nodes; expected a tet (4), "
                             "prism (6) or hex (8)")
    for sel, nodes in _by_length(cells):
        tmpl = _FACE_TEMPLATES[nodes.shape[1]]
        volume[sel], centroid[sel] = _cell_volume_centroid_3d(coords[nodes], tmpl)
        flat = np.flatnonzero(~(volume[sel] > 0.0))
        if len(flat):
            c = int(sel[flat[0]])
            raise ValueError(f"cell {c} {cells[c]} has zero volume (degenerate or repeated nodes)")
        for k, fl in enumerate(tmpl):
            row = np.full((len(sel), 4), -1, dtype=np.int64)
            row[:, :len(fl)] = nodes[:, list(fl)]
            owner.append(sel)
            slot.append(np.full(len(sel), k))
            gface.append(row)
    if nc:
        order = np.lexsort((np.concatenate(slot), np.concatenate(owner)))
        owner, gface = np.concatenate(owner)[order], np.concatenate(gface)[order]
    else:
        owner, gface = np.zeros(0, np.int64), np.zeros((0, 4), np.int64)
    first, last, count = _group_faces(owner, np.sort(gface, axis=1))
    shape = gface[first]                          # nodes in the first owner's order
    if np.any(count > 2):
        f = np.flatnonzero(count > 2)[0]
        raise ValueError(f"face {tuple(int(v) for v in shape[f] if v >= 0)} is shared by "
                         f"{count[f]} cells (non-manifold or overlapping mesh)")
    measure, middle, normal = (np.zeros(len(first)), np.zeros((len(first), 3)),
                               np.zeros((len(first), 3)))
    for m in (3, 4):
        s = np.flatnonzero((shape >= 0).sum(1) == m)
        measure[s], middle[s], normal[s] = _poly_area_centroid_3d(coords[shape[s, :m]])
    two = count == 2
    interior = (owner[first[two]], owner[last[two]], measure[two], normal[two], middle[two])
    boundary = []
    for f in np.flatnonzero(~two):
        nodes = tuple(int(v) for v in shape[f] if v >= 0)
        boundary.append((int(owner[first[f]]), float(measure[f]), normal[f], middle[f],
                         coords[list(nodes)], nodes))
    faces, fn, fc, bfaces, bn, bcen, bnodes = _finish_faces(3, centroid, interior,
                                                            boundary, True)
    mesh = Mesh(coords=coords, cells=cells, cell_tag=np.asarray(tags),
                centroid=centroid, area=volume, faces=faces, bfaces=bfaces,
                face_normal=fn, face_center=fc, bface_normal=bn, bface_center=bcen)
    _check_internal_boundaries(mesh, bnodes)
    return mesh


def extrude_mesh(mesh, z, tags=None) -> Mesh:
    """The 3D mesh of whole layers on a 2D one: every cell, of any number of
    sides, becomes an upright prism between consecutive heights ``z``.

    Hanging nodes of the plane become hanging edges with the same overlaps, so
    nothing is paired again and polygons :func:`assemble_mesh_3d` has no element
    for are fine. Cells are numbered layer by layer from the bottom, in the order
    of ``mesh``; ``tags`` (n_layers, n_cells) or (n_cells,), default ``mesh.cell_tag``.
    A cell lists its bottom nodes, then its top ones.
    """
    z = np.asarray(z, dtype=float).reshape(-1)
    if z.size < 2 or not np.all(np.diff(z) > 0.0):
        raise ValueError("z must hold at least two increasing heights")
    if mesh.face_normal is None or np.shape(mesh.centroid)[1] != 2:
        raise ValueError("extrude_mesh needs a 2D mesh with face normals and centres")
    n, layers, nodes = mesh.n_cells, z.size - 1, len(mesh.coords)
    height, middle = np.diff(z), 0.5 * (z[1:] + z[:-1])
    tags = np.asarray(mesh.cell_tag if tags is None else tags)
    if tags.shape not in ((n,), (layers, n)):
        raise ValueError(f"tags must have shape ({n},) or ({layers}, {n}), got {tags.shape}")

    def lift(v, w):                          # plane vectors with a third component
        return np.column_stack([np.asarray(v, float).reshape(-1, 2),
                                np.full(len(v), float(w))])

    def side(table, centers, normals, owners):
        """Vertical faces, ``owners`` leading columns being cell indices."""
        rows = [tuple(int(c) + l * n for c in f[:owners])
                + (f[owners] * height[l],) + tuple(f[owners + 1:])
                for l in range(layers) for f in table]
        return (rows, np.tile(lift(normals, 0.0), (layers, 1)),
                np.concatenate([lift(centers, m) for m in middle]))
    area, cells = np.asarray(mesh.area, float), np.arange(n)
    faces, fn, fc = side(mesh.faces, mesh.face_center, mesh.face_normal, 2)
    bfaces, bn, bc = side(mesh.bfaces, mesh.bface_center, mesh.bface_normal, 1)
    up = np.array([0.0, 0.0, 1.0])
    for l in range(layers - 1):
        distance = 0.5 * (height[l] + height[l + 1])
        faces += [(int(c) + l * n, int(c) + (l + 1) * n, float(area[c]), distance) for c in cells]
    fn = np.concatenate([fn, np.tile(up, ((layers - 1) * n, 1))])
    fc = np.concatenate([fc] + [lift(mesh.centroid, h) for h in z[1:-1]])
    for l, h, sign in ((0, z[0], -1.0), (layers - 1, z[-1], 1.0)):
        bfaces += [(int(c) + l * n, float(area[c]), 0.5 * height[l]) for c in cells]
        bn = np.concatenate([bn, np.tile(sign * up, (n, 1))])
        bc = np.concatenate([bc, lift(mesh.centroid, h)])
    split = None
    if mesh.face_distances is not None:
        split = np.concatenate([np.tile(mesh.face_distances, (layers, 1))]
                               + [np.tile(0.5 * height[l:l + 2], (n, 1)) for l in range(layers - 1)])
    return Mesh(coords=np.concatenate([lift(mesh.coords, h) for h in z]),
                cells=[tuple(int(i) + l * nodes for i in c) + tuple(int(i) + (l + 1) * nodes for i in c)
                       for l in range(layers) for c in mesh.cells],
                cell_tag=(np.tile(tags, layers) if tags.ndim == 1 else tags.reshape(-1)),
                centroid=np.concatenate([lift(mesh.centroid, m) for m in middle]),
                area=np.concatenate([area * h for h in height]), faces=faces, bfaces=bfaces,
                face_normal=fn, face_center=fc, bface_normal=bn, bface_center=bc,
                face_distances=split)


@dataclass
class MeshResult:
    k_eff: float
    flux: np.ndarray                # (G, n_cells)
    converged: bool
    outer_iterations: int
    solve_seconds: float
    device: str = "cpu (numpy)"
    inner_iterations: int = 0
    k_history: list = None
    source_error_history: list = None


def _build_ell(face_i, face_j, n):
    """Row-wise (ELLPACK) adjacency from a symmetric face list.

    Each interior face (i, j) couples both endpoints, so it appears once in row
    i (neighbour j) and once in row j (neighbour i). The rows are padded to the
    maximum cell degree K and stored column-major, (K, n): ``nbr[s, c]`` is the
    s-th neighbour cell of c and ``fidx[s, c]`` the face feeding that slot (-1 on
    padding). Padding neighbours point at the cell itself with a zero weight, so
    they are inert. This lets the operator apply be a *gather* (read each
    neighbour's flux) with a coalesced write, instead of a *scatter* (atomic adds
    on the GPU) -- the same access pattern that makes the structured stencils
    fast on CUDA.
    """
    face_count = face_i.size
    owner = np.concatenate([face_i, face_j])
    neighbor = np.concatenate([face_j, face_i])
    face_indices = np.concatenate([np.arange(face_count), np.arange(face_count)]).astype(np.int64)
    neighbor_count = np.bincount(owner, minlength=n)
    max_neighbors = max(int(neighbor_count.max()) if face_count else 0, 1)
    offset = np.zeros(n, dtype=np.int64)
    if n:
        offset[1:] = np.cumsum(neighbor_count)[:-1]
    order = np.argsort(owner, kind="stable")
    sorted_owner = owner[order]
    slot = np.arange(owner.size) - offset[sorted_owner]           # 0..deg-1 within each row
    neighbors = np.tile(np.arange(n, dtype=np.int64), (max_neighbors, 1))      # (K, n), self-padded
    face_map = np.full((max_neighbors, n), -1, dtype=np.int64)
    if face_count:
        neighbors[slot, sorted_owner] = neighbor[order]
        face_map[slot, sorted_owner] = face_indices[order]
    return neighbors, face_map


class _MeshGroupOperator:
    """Matrix-free within-group FV operator on an unstructured mesh.

    Exposes the same ``apply`` / ``inv_diag`` interface as the structured
    :class:`~garnet.operator.GroupOperator`, so it drops straight into the shared
    Jacobi/Neumann-PCG. The connectivity is an explicit ELLPACK adjacency
    (:func:`_build_ell`) rather than a shifted stencil, but the apply is still a
    pure *gather*: for every cell read its neighbours' flux and combine with the
    per-slot weights, ``A phi = diag*phi - sum_s w[s]*phi[nbr[s]]``. No scatter,
    so no GPU atomics and the write is coalesced. The assembled operator --
    volume-integrated resistance-weighted two-point-flux leakage, plus removal and the
    Robin boundary term on the diagonal -- is symmetric for equal face-side
    factors. Unequal scalar factors produce a conservative nonsymmetric matrix.
    """

    def __init__(self, xp, nbr, w_ell, diag, cavity=None):
        # cavity: (cells, own, rest) of garnet.cavity, the coupling of a streaming
        # channel's walls with each other
        self.cavity = None
        if cavity is not None:
            cells, own, rest = cavity
            diag = diag.copy()
            diag[cells] += own.astype(diag.dtype)
            self.cavity = cells, rest.astype(diag.dtype)
        self.xp = xp
        self.nbr = nbr                # (K, n) int32 neighbour cell per slot
        self.w_ell = w_ell            # (K, n) coupling weight per slot (0 on padding)
        self.diag = diag              # (n,) assembled diagonal
        self.inv_diag = 1.0 / diag    # Jacobi preconditioner

    def apply(self, phi, out=None):
        gathered = phi[self.nbr]                      # (K, n) neighbour flux
        result = self.diag * phi - (self.w_ell * gathered).sum(axis=0)
        if self.cavity is not None:
            cells, rest = self.cavity
            result[cells] += rest.astype(phi.dtype, copy=False) @ phi[cells]
        if out is None:
            return result
        out[...] = result
        return out


@dataclass
class MeshGroupTerms:
    """Host arrays of one group's assembled operator on a :class:`MeshGrid`.

    ``w_ell[s, c]`` couples row ``c`` to its neighbour ``nbr[s, c]``. With
    unequal face-side discontinuity factors the matrix is nonsymmetric and
    ``w_ell_transpose`` holds the slot weights of its transpose; it is None
    for a symmetric matrix."""
    w_ell: np.ndarray              # (K, n) coupling weight per ELLPACK slot
    diag: np.ndarray               # (n,) diagonal: removal, leakage, Robin
    boundary_alpha: np.ndarray     # (n_bfaces,) effective Robin coefficient
    boundary_weight: np.ndarray    # (n_bfaces,) Robin face term a D A / (d a + D)
    w_ell_transpose: np.ndarray | None = None


def _mesh_df(value, shape, name):
    """Validate scalar diffusion factors on host, including empty face lists."""
    factors = np.ones(shape) if value is None else np.asarray(asnumpy(value), dtype=float)
    if factors.shape != shape or not np.all(np.isfinite(factors)) or np.any(factors <= 0):
        raise ValueError(f"{name} must be finite positive factors with shape {shape}")
    return factors


def refuse_transient_discontinuity_factors(eig):
    """The transient step operators carry ``bcf`` (through ``problem_at``) but
    not a mesh eigen solver's ``face_df``/``boundary_df``: a transient started
    from such a steady state would step without its factors and jump at the
    first step. Refused until the factors are carried through like ``bcf``."""
    for name in ("face_df", "boundary_df"):
        factors = getattr(eig, name, None)
        if factors is not None and np.any(np.asarray(asnumpy(factors)) != 1):
            raise Unsupported(
                f"mesh {name} is steady-only: the transient step operators do not carry "
                "discontinuity factors yet (bcf, through problem_at, they do)")


class MeshGrid:
    """An unstructured :class:`Mesh` as a geometry of the structured-solver
    framework: :class:`garnet.solver.MeshDiffusionEigenSolver`, the mesh
    SPN/SDPN solvers, and :class:`garnet.transient.TransientSolver` with
    ``group_operator=MeshGroupOperator, eig_solver=MeshDiffusionEigenSolver``.

    ``shape`` is ``(n_cells,)``: material maps, blends (``mix_material``,
    ``mix_weight``), kinetics fields and fluxes are per-cell vectors. Cells have
    different volumes, so the operators are volume-integrated and carry
    ``rhs_weight`` = cell volume, and :meth:`cell_weights` gives the power
    integral its volume weights.

    ``boundary_conditions`` gives exactly one boundary class per physical
    boundary face: a scalar applies to every face, a sequence follows
    ``mesh.bfaces`` order. A class is ``"vacuum"`` (Robin 1/2), ``"reflective"``,
    ``"zero-flux"`` or a non-negative Robin coefficient (``inf`` = zero flux).
    Vacuum faces may represent outer or explicitly exposed void surfaces. No
    active mask or discontinuity-factor interface is inferred from this grid;
    per-cell boundary coefficients (``bcf``) and per-face trace factors are
    operator arguments. The solvers' ``bc``/``mask_bc`` arguments default to
    this classification.

    It also holds the geometry that assembly shares between groups and solves:
    face arrays, per-side normal distances, the ELLPACK adjacency and the
    least-squares gradient data of the non-orthogonal correction. The side
    distances come from ``mesh.face_distances`` when given, else from the face
    normals and centres the assemblers record; a hand-built mesh with neither
    splits the centroid distance equally and has no correction.
    ``alpha_boundary`` is accepted as a keyword alias of a scalar
    ``boundary_conditions``. ``nonorthogonal_correction`` (default True) enables the implicit
    correction in :class:`MeshGroupOperator` and the lagged one in
    :class:`UnstructuredDiffusionSolver`; it is active only when the mesh
    carries normal geometry and is non-orthogonal (``nonorthogonal``).
    """

    geometry = "mesh"

    def __init__(self, mesh: Mesh, boundary_conditions="vacuum",
                 nonorthogonal_correction=True, *, alpha_boundary=None):
        if alpha_boundary is not None:
            # Keyword of the scalar-Robin API: the same coefficient on every face.
            boundary_conditions = alpha_boundary
        self.mesh = mesh
        self.n_cells = n = mesh.n_cells
        self.shape = (n,)
        self.cell_volume = np.asarray(mesh.area, dtype=float).reshape(-1)
        if (n < 1 or self.cell_volume.size != n or not np.all(np.isfinite(self.cell_volume))
                or np.any(self.cell_volume <= 0)):
            raise ValueError("mesh cell volumes must be finite and positive")
        # Volume weights of right-hand sides and integrals, in field shape.
        self.integration_weights = self.cell_volume
        faces = np.array(mesh.faces, dtype=float).reshape(-1, 4)
        bfaces = np.array(mesh.bfaces, dtype=float).reshape(-1, 3)
        for owners in (faces[:, :2], bfaces[:, :1]):
            if np.any(owners != np.floor(owners)) or np.any(owners < 0) or np.any(owners >= n):
                raise ValueError("mesh face has an invalid cell owner")
        if np.any(faces[:, 0] == faces[:, 1]):
            raise ValueError("interior face must join different cells")
        for geometry in (faces[:, 2:], bfaces[:, 1:]):
            if not np.all(np.isfinite(geometry)) or np.any(geometry <= 0):
                raise ValueError("mesh face measures and distances must be finite and positive")
        self.face_owner = faces[:, 0].astype(np.int64)
        self.face_neighbor = faces[:, 1].astype(np.int64)
        self.face_measure = faces[:, 2].copy()
        center_distance = faces[:, 3].copy()
        self.boundary_owner = bfaces[:, 0].astype(np.int64)
        self.boundary_measure = bfaces[:, 1].copy()
        self.boundary_distance = bfaces[:, 2].copy()
        # Per-side normal distances: explicit ones when the mesh supplies them,
        # else from the face geometry when the assembler recorded it, else (a
        # hand-built Mesh) half the centroid distance each.
        self.has_geometry = geom = (mesh.face_normal is not None
                                    and mesh.bface_normal is not None)
        self.centroid = cen = np.asarray(mesh.centroid, dtype=float)
        if geom:
            dim = cen.shape[1]
            self.face_normal = np.asarray(mesh.face_normal, dtype=float).reshape(len(mesh.faces), dim)
            self.face_center = np.asarray(mesh.face_center, dtype=float).reshape(len(mesh.faces), dim)
        if mesh.face_distances is not None:
            distances = np.asarray(mesh.face_distances, dtype=float)
            if (distances.shape != (len(mesh.faces), 2) or not np.all(np.isfinite(distances))
                    or np.any(distances <= 0)):
                raise ValueError("face_distances must be positive with shape (n_faces, 2)")
            self.dist_owner, self.dist_neighbor = distances[:, 0].copy(), distances[:, 1].copy()
        elif geom:
            self.dist_owner = np.einsum("fd,fd->f", self.face_normal,
                                        self.face_center - cen[self.face_owner])
            self.dist_neighbor = np.einsum("fd,fd->f", self.face_normal,
                                           cen[self.face_neighbor] - self.face_center)
        else:
            self.dist_owner = self.dist_neighbor = 0.5 * center_distance
        # ELLPACK adjacency (geometry, shared across groups).
        self.nbr, self.fmap = _build_ell(self.face_owner, self.face_neighbor, n)
        self.fpad = np.where(self.fmap >= 0, self.fmap, 0)    # safe index for padding
        # Whether row c of a slot is the owner side of the slot's face.
        self._owner_row = (self.face_owner[self.fpad] == np.arange(n)[None, :]
                           if self.face_owner.size else np.zeros(self.fmap.shape, dtype=bool))
        self.boundary_conditions = self.classify_boundary(boundary_conditions)
        self.boundary_alpha = np.array([face_alpha(s) for s in self.boundary_conditions],
                                       dtype=float).reshape(-1)
        self.nonorthogonal_correction = bool(nonorthogonal_correction)
        self._lsq = None
        self.nonorthogonal = bool(nonorthogonal_correction and geom and self.face_owner.size
                                  and self._gradient_geometry() is not None)

    def classify_boundary(self, bc=None):
        """Resolve exactly one boundary class for each physical boundary face."""
        if bc is None:
            return self.boundary_conditions
        if isinstance(bc, (str, int, float, np.number)):
            if not isinstance(bc, str) and np.isinf(bc) and bc > 0:
                bc = "zero-flux"
            specs = [bc] * len(self.mesh.bfaces)
        else:
            # inf = zero flux, per face as for a scalar. Only a real number is
            # tested; any other entry goes to _face_valid, which names it.
            specs = ["zero-flux" if (isinstance(s, numbers.Real) and not isinstance(s, bool)
                                     and math.isinf(s) and s > 0) else s
                     for s in bc]
            if len(specs) != len(self.mesh.bfaces):
                raise ValueError("mesh boundary_conditions must have one entry per boundary face")
        result = tuple(_face_valid(s) for s in specs)
        if any(np.isnan(face_alpha(s)) for s in result):
            raise ValueError("mesh boundary coefficients must not be NaN")
        return result

    def _alpha_for(self, bc):
        """Per-face Robin coefficients of a boundary specification."""
        if bc is None or bc is self.boundary_conditions:
            return self.boundary_alpha
        specs = self.classify_boundary(bc)
        if specs == self.boundary_conditions:
            return self.boundary_alpha
        return np.array([face_alpha(s) for s in specs], dtype=float).reshape(-1)

    def moment_boundary_conditions(self, bc=None, strip_vacuum=False):
        specs = self.classify_boundary(bc)
        return tuple("reflective" if strip_vacuum and s == "vacuum" else s for s in specs)

    def boundary_blocks(self, xp, bc, D_list, g, axial_limits=None):
        """Integrated Marshak loss, summed on host by unique cell owner.

        Trace elimination uses the same geometric normal distance for every
        moment: ``K = S G solve(diag(D/d) + G, diag(D/d))``. Aggregating before
        device indexing avoids repeated-index scatter loss on GPU backends.
        """
        specs = self.classify_boundary(bc)
        M = len(D_list)
        D = [asnumpy(d).reshape(-1) for d in D_list]
        gm = np.asarray(g, dtype=D[0].dtype)
        blocks = {}
        limits = None if axial_limits is None else [asnumpy(x).reshape(-1) for x in axial_limits]
        for f, ((owner, measure, distance), spec) in enumerate(zip(self.mesh.bfaces, specs)):
            owner = int(owner)  # validated integer-like mesh identifiers
            if spec != "vacuum":
                continue
            own = [d[owner] for d in D]
            if limits is not None and abs(self.mesh.bface_normal[f, 2]) > _HORIZONTAL:
                own = [min(d, x[owner]) for d, x in zip(own, limits)]
            A = np.diag([d / distance for d in own])
            K = measure * gm @ np.linalg.solve(A + gm, A)
            blocks[owner] = blocks.get(owner, np.zeros((M, M), dtype=gm.dtype)) + K
        if not blocks:
            return []
        owners = np.asarray(sorted(blocks), dtype=np.int32)
        sl = (xp.asarray(owners),)
        return [(sl, xp.asarray(np.stack([blocks[c] for c in owners]))) ]

    def coupled_vacuum_correction(self, D_list, g, bc, moment_terms):
        """The non-orthogonal correction's share of the coupled Marshak vacuum:
        a host CSR matrix on the stacked moments (M n_cells), or None.

        The moment operators carry no leakage on vacuum faces
        (:meth:`boundary_blocks` does), so their own :meth:`correction_terms`
        (``moment_terms``, one per moment) fit the gradients next to such a face
        to a zero normal current. The law there is

            D_i n.grad U_i + sum_j g_ij (U_j + grad U_j . dx_b) = 0,

        which couples the moments' gradients: in every cell owning a vacuum
        face they are fitted jointly, each face's M rows scaled by
        (diag(D) + |dx_b| g)^-1 (for one moment, the Robin row of
        :meth:`correction_terms`). The matrix is the face flux of the
        difference between the joint and the separate gradients.
        """
        from scipy import sparse
        vacuum = np.array([s == "vacuum" for s in self.classify_boundary(bc)], dtype=bool)
        if not self.nonorthogonal or not vacuum.any():
            return None
        L = self._gradient_geometry()
        M, n, dim = len(D_list), self.n_cells, self.centroid.shape[1]
        terms = [[np.asarray(asnumpy(a), dtype=float) for a in t] for t in moment_terms]
        D = np.stack([np.asarray(asnumpy(d), dtype=float).reshape(-1) for d in D_list])
        g = np.asarray(g, dtype=float)
        eye = np.eye(M)
        bo, bdx, blen, bnorm = self.boundary_owner, L["bdx"], L["blen"], L["bnorm"]
        cells = np.unique(bo[vacuum])
        at = np.full(n, -1)
        at[cells] = np.arange(cells.size)
        nv = cells.size
        # normal equations of the joint fit, unknowns (moment, direction)
        A = np.einsum("ij,vde->vidje", eye, L["M_int"][cells])
        B = np.zeros((nv, M, dim, M))                       # right-hand side per U_j(cell)
        b = np.flatnonzero(vacuum)
        Db = D[:, bo[b]].T                              # (faces, M)
        scale = np.linalg.inv(Db[:, :, None] * eye + blen[b, None, None] * g)
        rows = (np.einsum("fi,ij,fd->fijd", Db, eye, bnorm[b])
                + np.einsum("ij,fd->fijd", g, bdx[b]))
        rows = np.einsum("fki,fijd->fkjd", scale, rows)
        value = -np.einsum("fki,ij->fkj", scale, g)
        np.add.at(A, at[bo[b]], np.einsum("fkid,fkje->fidje", rows, rows))
        np.add.at(B, at[bo[b]], np.einsum("fkid,fkj->fidj", rows, value))
        # the other faces of these cells keep their separate rows
        other = np.flatnonzero(~vacuum & (at[bo] >= 0))
        if other.size:
            alpha = self._alpha_for(bc)[other]
            fixed = np.isinf(alpha)
            a = np.where(fixed, 0.0, alpha)
            for i in range(M):
                Db = D[i, bo[other]]
                s = a * blen[other] + Db
                row = (a[:, None] * bdx[other] + Db[:, None] * bnorm[other]) / s[:, None]
                beta = -a / s
                row[fixed] = bdx[other][fixed] / blen[other][fixed, None]
                beta[fixed] = -1.0 / blen[other][fixed]
                np.add.at(A, (at[bo[other]], i, slice(None), i), np.einsum("fd,fe->fde", row, row))
                np.add.at(B, (at[bo[other]], i, slice(None), i), row * beta[:, None])
        inverse = np.linalg.pinv(A.reshape(nv, M * dim, M * dim)).reshape(nv, M, dim, M, dim)
        # gradient (v, i, d) of the joint fit per U_j of the neighbour in slot s
        # and of the cell itself, less the separate fit the operators apply
        near = np.einsum("vidje,svje->vidjs", inverse,
                         np.broadcast_to((L["u"] * L["inv_len"][..., None])[:, cells, None, :],
                                         (self.nbr.shape[0], nv, M, dim)))
        own = np.einsum("vidke,vkej->vidj", inverse, B) - near.sum(axis=-1)
        for i in range(M):
            own[:, i, :, i] -= terms[i][0][:, cells].T
            near[:, i, :, i] -= terms[i][1][:, :, cells].transpose(2, 0, 1)
        v, i, d, j = (x.ravel() for x in np.indices((nv, M, dim, M)))
        column = [j * n + cells[v]]
        value = [own.ravel()]
        for s in range(self.nbr.shape[0]):
            column.append(j * n + self.nbr[s, cells[v]])
            value.append(near[..., s].ravel())
        gradient = sparse.csr_matrix(
            (np.concatenate(value), (np.tile((v * M + i) * dim + d, len(value)),
                                     np.concatenate(column))), shape=(nv * M * dim, M * n))
        # its outward face flux, in the cell itself and in its neighbours
        rows, columns, values = [], [], []
        slot, row = np.nonzero((self.fmap >= 0) & (at[self.nbr] >= 0))
        for i in range(M):
            for d in range(dim):
                rows += [i * n + cells, i * n + row]
                columns += [(np.arange(nv) * M + i) * dim + d,
                            (at[self.nbr[slot, row]] * M + i) * dim + d]
                values += [terms[i][2][d, cells], terms[i][3][d, slot, row]]
        flux = sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(M * n, nv * M * dim))
        return (flux @ gradient).tocsr()

    def cell_weights(self):
        """Cell areas (volumes): the weights of the power integral."""
        return self.cell_volume

    def group_terms(self, D, removal, bcf=None, dtype=np.float64, *, bc=None,
                    face_df=None, boundary_df=None, axial_limit=None) -> MeshGroupTerms:
        """Assemble one group: TPFA face weights, diagonal and Robin terms.

        ``D``, ``removal`` per cell (n,); ``bcf`` per cell (n,) or None, a
        multiplier of the Robin coefficient of every boundary face it owns.
        ``bc`` overrides the grid's boundary classes. ``face_df`` (n_faces, 2)
        are scalar trace factors f in face i/j order (continuity of f*phi);
        ``boundary_df`` (n_bfaces,) multiplies each face's Robin coefficient.
        On orthogonal faces the resistance is ``f_i d_i/D_i + f_j d_j/D_j``; the
        same face current enters the two rows with opposite signs. Zero-flux
        faces give ``S D/d`` whatever the factors. ``axial_limit`` (n,): the
        largest D of the horizontal faces of a 3-D mesh.
        Arithmetic is float64; the returned arrays are cast to ``dtype``."""
        n = self.n_cells
        D = np.asarray(asnumpy(D), dtype=float).reshape(-1)
        removal = np.asarray(asnumpy(removal), dtype=float).reshape(-1)
        fo, fn = self.face_owner, self.face_neighbor
        measure = self.face_measure
        # each side's D on the interior faces, and the owner's on the boundary
        Do, Dn = (_limited_across(D[c], axial_limit, c, self.mesh.face_normal) for c in (fo, fn))
        factors = None if face_df is None else _mesh_df(face_df, (fo.size, 2), "face_df")
        if factors is None:
            # Series resistance of the two half-cells: the harmonic mean of
            # D weighted by each side's normal distance (equal halves on a
            # uniform orthogonal mesh give the familiar 2 D_i D_j/(D_i+D_j) A/d).
            left = right = measure / (self.dist_owner / Do
                                      + self.dist_neighbor / Dn)
        elif np.all(factors == 1):
            left = right = measure / (factors[:, 0] * self.dist_owner / Do
                                      + factors[:, 1] * self.dist_neighbor / Dn)
        else:
            w = measure / (factors[:, 0] * self.dist_owner / Do
                           + factors[:, 1] * self.dist_neighbor / Dn)
            left, right = w * factors[:, 0], w * factors[:, 1]
        symmetric = left is right or np.array_equal(left, right)
        valid = self.fmap >= 0
        if fo.size:
            # Row c couples to nbr[s, c] with the far side's coefficient.
            w_ell = np.where(valid, np.where(self._owner_row, right[self.fpad],
                                             left[self.fpad]), 0.0)
            w_t = (None if symmetric else
                   np.where(valid, np.where(self._owner_row, left[self.fpad],
                                            right[self.fpad]), 0.0))
        else:
            w_ell, w_t = np.zeros(self.fmap.shape), None
        diag = removal * self.cell_volume
        diag = diag + np.bincount(fo, weights=left, minlength=n)
        diag = diag + np.bincount(fn, weights=right, minlength=n)
        bo = self.boundary_owner
        base = self._alpha_for(bc)
        zero_flux = np.isinf(base)
        alpha = base
        if boundary_df is not None:
            alpha = alpha * _mesh_df(boundary_df, (bo.size,), "boundary_df")
        if bcf is not None:
            bcf = np.asarray(asnumpy(bcf), dtype=float).reshape(-1)
            if bcf.size != n:
                raise ValueError(f"bcf must have one value per cell ({n}), got {bcf.size}")
            alpha = alpha * bcf[bo]
        Db = _limited_across(D[bo], axial_limit, bo, self.mesh.bface_normal)
        finite = np.where(zero_flux, 0.0, alpha)
        boundary_weight = finite * Db * self.boundary_measure / (self.boundary_distance * finite + Db)
        if np.any(zero_flux):                            # zero-flux (Dirichlet) limit
            alpha = np.where(zero_flux, np.inf, alpha)
            boundary_weight = np.where(zero_flux, Db * self.boundary_measure
                                       / self.boundary_distance, boundary_weight)
        diag = diag + np.bincount(bo, weights=boundary_weight, minlength=n)
        cast = (lambda a: a.astype(dtype))
        return MeshGroupTerms(w_ell=cast(w_ell), diag=cast(diag),
                              boundary_alpha=np.asarray(alpha, dtype=float),
                              boundary_weight=np.asarray(boundary_weight, dtype=float),
                              w_ell_transpose=None if w_t is None else cast(w_t))

    def _gradient_geometry(self):
        """Group-independent data of the non-orthogonal correction, or None
        when the mesh is orthogonal (every centroid line parallel to its face
        normal), where the correction vanishes identically. Cached."""
        if self._lsq is not None:
            return self._lsq or None
        cen, nbr, fmap = self.centroid, self.nbr, self.fmap
        n = nbr.shape[1]
        dim = cen.shape[1]
        valid = fmap >= 0
        fpad = self.fpad
        dx = cen[nbr] - cen[None, :, :]                     # (K, n, dim) slot vectors
        dx[~valid] = 0.0
        nrm = self.face_normal[fpad]                        # (K, n, dim), sign irrelevant
        dn = np.einsum("knd,knd->kn", nrm, dx)
        dtan = dx - nrm * dn[..., None]
        dlen = np.linalg.norm(dx, axis=-1)
        rel = np.linalg.norm(dtan, axis=-1) / np.where(valid, dlen, 1.0)
        if not np.any(rel[valid] > 1e-8):
            self._lsq = {}
            return None
        # Owner-side fraction t of the normal centroid distance for each slot.
        own_side = self._owner_row
        d_self = np.where(own_side, self.dist_owner[fpad], self.dist_neighbor[fpad])
        t = np.where(valid, d_self / np.where(valid, self.dist_owner[fpad]
                                              + self.dist_neighbor[fpad], 1.0), 0.0)
        dtan[~valid] = 0.0
        # Interior least-squares rows u_s = dx/|dx|, right-hand side (phi_s - phi_c)/|dx|.
        inv_len = np.where(valid, 1.0 / np.where(valid, dlen, 1.0), 0.0)
        u = dx * inv_len[..., None]                         # (K, n, dim)
        M_int = np.einsum("kni,knj->nij", u, u)
        mesh = self.mesh
        bnorm = np.asarray(mesh.bface_normal, dtype=float).reshape(len(mesh.bfaces), dim)
        bdx = np.asarray(mesh.bface_center, dtype=float).reshape(len(mesh.bfaces), dim) \
            - cen[self.boundary_owner]
        blen = np.linalg.norm(bdx, axis=1)
        self._lsq = dict(t=t, dtan=dtan, u=u, inv_len=inv_len, M_int=M_int,
                         bnorm=bnorm, bdx=bdx, blen=blen)
        return self._lsq

    def correction_terms(self, D, boundary_alpha, w_ell, axial_limit=None):
        """Host (G0, Gs, corrA, corrB) of one group's non-orthogonal correction,
        or None when it is off or the mesh is orthogonal.

        Gradient: g_c = G0[:, c] phi_c + sum_s Gs[:, s, c] phi[nbr[s, c]], the
        least-squares fit to the neighbour differences (rows weighted by
        1/|dx|) plus, for each boundary face, the Robin law applied to the
        linear reconstruction, alpha (phi_c + g.dx_b) + D g.n = 0 (exact for
        a linear flux satisfying the boundary condition, and enough to pin the
        gradient of a corner cell with a single neighbour); a zero-flux face
        imposes phi_c + g.dx_b = 0.
        Correction: the explicit part of the outward face flux,
        w (t g_c + (1 - t) g_nbr) . d_tan per slot, with d_tan the component of
        the centroid line tangential to the face and t the owner's fraction of
        the normal distance. The ELLPACK layout keeps both a pure gather.
        ``w_ell`` must be symmetric (unit or equal-sided face factors).
        """
        if not self.nonorthogonal:
            return None
        L = self._gradient_geometry()
        n, dim = self.n_cells, self.centroid.shape[1]
        bo = self.boundary_owner
        Db = _limited_across(np.asarray(asnumpy(D), dtype=float).reshape(-1)[bo], axial_limit, bo,
                             self.mesh.bface_normal)
        alpha = np.asarray(boundary_alpha, dtype=float)
        bdx, blen, bnorm = L["bdx"], L["blen"], L["bnorm"]
        zero_flux = np.isinf(alpha)
        a = np.where(zero_flux, 0.0, alpha)
        s = a * blen + Db
        a_row = (a[:, None] * bdx + Db[:, None] * bnorm) / s[:, None]
        beta = -a / s
        if np.any(zero_flux):
            a_row[zero_flux] = bdx[zero_flux] / blen[zero_flux, None]
            beta[zero_flux] = -1.0 / blen[zero_flux]
        M = L["M_int"].copy()
        np.add.at(M, bo, np.einsum("bi,bj->bij", a_row, a_row))
        bvec = np.zeros((n, dim))
        np.add.at(bvec, bo, a_row * beta[:, None])
        Minv = np.linalg.pinv(M)                            # (n, dim, dim)
        Gs = np.einsum("nij,knj->ikn", Minv, L["u"] * L["inv_len"][..., None])  # (dim, K, n)
        G0 = -Gs.sum(axis=1) + np.einsum("nij,nj->in", Minv, bvec)            # (dim, n)
        w = np.asarray(w_ell, dtype=float)
        corrA = np.einsum("kn,kn,knd->dn", w, L["t"], L["dtan"])               # (dim, n)
        corrB = np.einsum("kn,kn,knd->dkn", w, 1.0 - L["t"], L["dtan"])        # (dim, K, n)
        return G0, Gs, corrA, corrB


def _mesh_correction(terms, nbr, phi):
    """Explicit (non-orthogonal) part of the leakage at flux phi."""
    G0, Gs, corrA, corrB = terms
    grad = G0 * phi + (Gs * phi[nbr]).sum(axis=1)                      # (dim, n)
    return (corrA * grad).sum(axis=0) + (corrB * grad[:, nbr]).sum(axis=(0, 1))


def _mesh_correction_transpose(terms, nbr, y, xp):
    """Transpose of :func:`_mesh_correction`: the correction is the face map
    grad -> sum_d corrA g_c + sum_{d,s} corrB g_nbr after the gradient map
    phi -> G0 phi_c + sum_s Gs phi_nbr; both transposes gather at the cell and
    scatter-add to the neighbours (bincount over the ELLPACK slots)."""
    G0, Gs, corrA, corrB = terms
    n = y.shape[0]
    flat = nbr.reshape(-1)
    # h = Cg^T y: (dim, n)
    h = corrA * y
    for d in range(corrB.shape[0]):
        h[d] = h[d] + xp.bincount(flat, weights=(corrB[d] * y).reshape(-1), minlength=n)
    # Grad^T h: (n,)
    out = (G0 * h).sum(axis=0)
    for d in range(Gs.shape[0]):
        out = out + xp.bincount(flat, weights=(Gs[d] * h[d]).reshape(-1), minlength=n)
    return out


#: |n_z| above which a face of a 3-D mesh counts as horizontal
_HORIZONTAL = 1.0 - 1e-9


def _limited_across(D, limit, cells, normals):
    """The ``cells``' D on their faces: min(D, limit) on the horizontal ones."""
    if limit is None:
        return D
    limit = np.asarray(asnumpy(limit), dtype=float).reshape(-1)[cells]
    return np.where(np.abs(normals[:, 2]) > _HORIZONTAL, np.minimum(D, limit), D)


class MeshGroupOperator:
    """Within-group integrated diffusion operator on a :class:`MeshGrid`.

    Same constructor as the structured group operators,
    ``(xp, grid, D, removal, bc=, active=, mask_bc=, bcf=)``, so it plugs into
    :class:`garnet.transient.TransientSolver`, the mesh eigenvalue solvers and
    the shared moment drivers. Reactions and the RHS carry the cell volume
    exactly once (``rhs_weight``). ``bc=None`` uses the grid's boundary
    classes; ``mask_bc`` is ignored and ``active`` must be None (a mesh has no
    inactive cells).

    Two-point flux: on orthogonal faces the resistance is ``d_i/D_i + d_j/D_j``;
    legacy geometry without side distances splits the centroid separation
    equally, retaining harmonic-centroid TPFA for unit factors. Scalar face
    factors ``face_df`` (n_faces, 2) enforce continuity of the corrected trace
    f*phi; the same face current enters the two rows with opposite signs, so
    unequal sides give a conservative nonsymmetric matrix. At a boundary the
    corrected trace is f_B*phi_surface; eliminating it gives
    ``S a D/(D + a d)`` with ``a = alpha * boundary_df * bcf[owner]``.
    Reflective leakage is zero and the zero-flux limit is S*D/d.

    On a non-orthogonal grid (``grid.nonorthogonal``) the non-orthogonal
    correction is applied implicitly, so the operator is exact for linear
    fluxes but not symmetric: use ``linear_solver="gmres"`` there.
    ``nonorthogonal_correction=False`` builds the plain TPFA operator on any
    grid. The correction with non-unit face or boundary trace factors is not
    implemented and is refused (per-cell ``bcf`` is supported).
    ``symmetric_part`` is the TPFA operator alone (present when it is
    symmetric): the monolithic transient step's energy-group preconditioner
    runs its inner CG on it while the outer FGMRES applies the full operator.
    :class:`UnstructuredDiffusionSolver` lags the same correction into the
    source instead; both converge to the same discrete solution.
    ``apply_transpose`` is the exact algebraic transpose (unequal factors and
    the correction included). ``apply`` and ``apply_transpose`` preserve the
    shape of their argument. ``axial_limit`` (n,): the largest D of the
    horizontal faces (:class:`garnet.tri.TriGroupOperator`).
    """

    takes_axial_limit = True

    def __init__(self, xp, grid: MeshGrid, D, removal, bc=None, active=None,
                 mask_bc=None, bcf=None, symmetric=None, face_df=None,
                 boundary_df=None, nonorthogonal_correction=None, axial_limit=None, cavity=None):
        if active is not None:
            raise ValueError("mesh active masks are unsupported (a mesh has no inactive cells, "
                             "active=None); expose boundary faces explicitly")
        if symmetric is not None and not symmetric:
            raise ValueError("mesh operators use the integrated symmetric form")
        self.xp = xp
        self.grid = grid
        n = grid.n_cells
        dtype = np.asarray(asnumpy(D)).dtype
        D_host = np.asarray(asnumpy(D), dtype=float).reshape(-1)
        r_host = np.asarray(asnumpy(removal), dtype=float).reshape(-1)
        if (D_host.size != n or r_host.size != n or not np.all(np.isfinite(D_host))
                or np.any(D_host <= 0)):
            raise ValueError("mesh diffusion must have one finite positive value per cell")
        factors = None if face_df is None else _mesh_df(face_df, (len(grid.mesh.faces), 2), "face_df")
        correct = grid.nonorthogonal and (nonorthogonal_correction is None
                                          or bool(nonorthogonal_correction))
        # Under the correction only UNEQUAL interior factors are unsupported
        # (corrected gradients for a trace jump are not implemented). Equal
        # factors cancel in the face weight, and boundary_df multiplies the
        # Robin coefficient exactly as bcf does, which the correction takes.
        if correct and factors is not None and np.any(factors[:, 0] != factors[:, 1]):
            raise ValueError("nonorthogonal correction with unequal face discontinuity factors "
                             "is unsupported; use MeshGrid(..., nonorthogonal_correction=False) "
                             "for the conservative TPFA approximation")
        walls = None
        if cavity is not None:                         # one group of a garnet.cavity.StreamingCavity
            if factors is not None and np.any(factors[:, 0] != factors[:, 1]):
                raise ValueError("a streaming cavity does not combine with discontinuity factors")
            walls = cavity.terms(xp, D_host)
            D_host, r_host = cavity.taken_out(D_host, r_host)
        t = grid.group_terms(D_host, r_host, bcf, dtype, bc=bc, face_df=factors,
                             boundary_df=boundary_df, axial_limit=axial_limit)
        self.boundary_alpha = t.boundary_alpha
        self.boundary_weight = t.boundary_weight
        self._nbr = xp.asarray(grid.nbr.astype(np.int32))
        self._tpfa = _MeshGroupOperator(xp, self._nbr, xp.asarray(t.w_ell), xp.asarray(t.diag), walls)
        self.tpfa_symmetric = t.w_ell_transpose is None
        self._tpfa.symmetric = self.tpfa_symmetric
        self._tpfa_transpose = (self._tpfa if self.tpfa_symmetric else _MeshGroupOperator(
            xp, self._nbr, xp.asarray(t.w_ell_transpose), self._tpfa.diag))
        noc = (grid.correction_terms(D_host, t.boundary_alpha, t.w_ell, axial_limit)
               if correct else None)
        if cavity is not None:
            cavity.check_correction(noc, grid.nbr)
        self._noc = (None if noc is None
                     else tuple(xp.asarray(a.astype(dtype)) for a in noc))
        self.symmetric = self.tpfa_symmetric and self._noc is None
        if self.tpfa_symmetric:
            self.symmetric_part = self._tpfa
        self.shape = tuple(grid.shape)
        self.diag = self._tpfa.diag.reshape(self.shape)
        self.inv_diag = self._tpfa.inv_diag.reshape(self.shape)
        self.rhs_weight = xp.asarray(grid.cell_volume.astype(dtype)).reshape(self.shape)

    def _finish(self, phi, result, out):
        result = result.reshape(phi.shape)
        if out is None:
            return result
        out[...] = result
        return out

    def apply(self, phi, out=None):
        flat = phi.reshape(-1)
        result = self._tpfa.apply(flat)
        if self._noc is not None:
            result = result + _mesh_correction(self._noc, self._nbr, flat)
        return self._finish(phi, result, out)

    def apply_transpose(self, phi, out=None):
        """A^T phi: the transposed TPFA slot weights, the correction transposed
        exactly (:func:`_mesh_correction_transpose`). The adjoint eigen solve
        and the monolithic step's adjoint coarse correction use it."""
        flat = phi.reshape(-1)
        result = self._tpfa_transpose.apply(flat)
        if self._noc is not None:
            result = result + _mesh_correction_transpose(self._noc, self._nbr, flat, self.xp)
        return self._finish(phi, result, out)


def __getattr__(name):
    # The mesh diffusion eigenvalue solver shares the mesh moment solvers' setup
    # in garnet.solver; keep the ``garnet.mesh.MeshDiffusionEigenSolver`` path.
    if name == "MeshDiffusionEigenSolver":
        from .solver import MeshDiffusionEigenSolver
        return MeshDiffusionEigenSolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _UnstructuredEngine(EigenEngine):
    """:class:`UnstructuredDiffusionSolver` under the shared outer iteration."""

    def __init__(self, solver, phi):
        self.solver, self.phi = solver, phi
        self.measure, self.inner_iterations = solver.mesh.n_cells, 0

    def integral(self, field):
        return self.solver.xp.sum(field)

    def source(self):
        return sum(nsf * phi for nsf, phi in zip(self.solver.nsf, self.phi))

    def sweep(self, source, k, tol):
        s, phi = self.solver, self.phi
        for g in range(s.G):
            q = s.chi[g] / k * source * s.area
            for (gf, gt), sigma in s.scat.items():
                if gt == g:
                    q = q + sigma * phi[gf] * s.area
            if s._noc is not None:              # lagged at the latest iterate
                q = q - s._correction(g, phi[g])
            phi[g], n = s._linsolve(s.ops[g].apply, q, phi[g], s.ops[g].inv_diag, s.xp,
                                    rtol=tol, precond=s.preconds[g])
            self.inner_iterations += n
        return self.source()

    def scale(self, factor):
        self.phi = [p * factor for p in self.phi]


class UnstructuredDiffusionSolver:
    """Multigroup k-eigenvalue diffusion FV solver on an arbitrary Gmsh mesh.

    materials      : list of Material (all same group count, up- or down-scatter).
    cell_material  : (n_cells,) index into `materials` for each cell.
    alpha_boundary : Robin coefficient on every boundary face (0.5 = vacuum,
                     0 = reflective, inf = zero flux, or a custom albedo), or a
                     sequence of one law per face of ``mesh.bfaces``
                     (:class:`MeshGrid`'s ``boundary_conditions``).
    device         : "auto" (GPU if present) | "gpu" | "cpu".
    precond_degree : Neumann-polynomial preconditioner degree for the inner CG
                     (0 = plain Jacobi, the default), as on the structured
                     solvers.
    linear_solver  : None (CG for equal factors, BiCGSTAB for unequal factors),
                     "cg", "gmres", or "bicgstab".
    nonorthogonal_correction : apply the deferred non-orthogonal correction
                     (default True; only active with normal geometry on a
                     non-orthogonal mesh). Non-unit discontinuity factors on
                     such meshes require False: corrected gradients for those
                     factors are not implemented (``bcf`` is supported).
    bcf            : optional (G, n_cells) boundary coefficients: the Robin
                     coefficient of every boundary face is ``alpha_boundary``
                     times the value of its owner cell, per group (as the
                     triangular solvers' ``bcf``). These are the boundary
                     discontinuity factors of :func:`garnet.sph.sph_bcf_correct`;
                     the face term ``a D A / (d a + D)`` is homogeneous of degree
                     one in (D, a), so a per-group rescaling of SPH factors and
                     boundary coefficients together is a gauge. ``bcf`` and
                     ``boundary_df`` multiply.
                     :meth:`boundary_leakage` tallies the leakage per region.
    face_df        : optional (G,n_interior_faces,2) corrected trace factors.
    boundary_df    : optional (G,n_boundary_faces) corrected trace factors.

    Face flux. For a face with unit normal n and centre x_f between cells i and
    j, let d_i = n.(x_f - x_i), d_j = n.(x_j - x_f) be the normal distances and
    x_i', x_j' the points at those distances either side of the face along n
    (through the point where the centroid line crosses the face). The flux is
    the two-point flux between those two points,

        J = A (phi(x_i') - phi(x_j')) / (d_i/D_i + d_j/D_j),

    which is exact for a linear flux on any mesh. phi(x_i') = phi_i + g_i.r_i,
    with r_i = x_i' - x_i the (tangential) offset, splits it into an implicit
    symmetric two-point term and an explicit term in the cell gradients g. On an
    orthogonal mesh (rectangles, equilateral triangles, extruded wedges) r = 0
    and the scheme is the classical TPFA. On a skewed one (triangulations,
    hanging nodes, tets) the explicit term is the standard over-relaxed
    non-orthogonal correction: the gradients are least-squares reconstructions
    (exact for linear fields, with the Robin law closing boundary cells) and the
    term is lagged into the source of each inner solve, so the operator the CG
    sees stays symmetric and matrix-free. Without it the bare TPFA is
    inconsistent on such meshes (diagonal-cut squares: -316 pcm at n = 64, not
    converging). Boundary faces use the normal distance d_i, so the Robin term
    is consistent without any correction.
    """

    def __init__(self, mesh: Mesh, materials, cell_material,
                 alpha_boundary=_VACUUM_ALPHA, device="auto",
                 precond_degree=0, dtype=np.float64, linear_solver=None,
                 nonorthogonal_correction=True, bcf=None, face_df=None,
                 boundary_df=None, axial_diffusion_limit=None, cavity=None):
        # cavity: a garnet.cavity.StreamingCavity of an extruded mesh.
        # axial_diffusion_limit (3-D meshes): as garnet.tri.TriDiffusionEigenSolver's
        self.xp = xp = get_backend(device)
        self.device = device_name(xp)
        self.dtype = dtype
        self.mesh = mesh
        self.mats = list(materials)
        self.cm = cm = np.asarray(cell_material)
        if np.ndim(alpha_boundary) == 0:
            self.alpha = float(alpha_boundary)
            if not self.alpha >= 0.0:
                raise ValueError("alpha_boundary must be >= 0 (inf = zero flux), "
                                 f"got {alpha_boundary!r}")
            boundary = "zero-flux" if np.isinf(self.alpha) else self.alpha
        else:                                            # one law per boundary face
            self.alpha, boundary = None, list(alpha_boundary)
        self.G = G = self.mats[0].n_groups
        n = mesh.n_cells
        self.face_df = _mesh_df(face_df, (G, len(mesh.faces), 2), "face_df")
        self.boundary_df = _mesh_df(boundary_df, (G, len(mesh.bfaces)), "boundary_df")
        nonsymmetric = np.any(self.face_df[..., 0] != self.face_df[..., 1])
        self._linsolve = get_linear_solver(linear_solver or ("bicgstab" if nonsymmetric else "cg"))
        if nonsymmetric and self._linsolve is pcg:
            raise ValueError("CG cannot solve a nonsymmetric mesh diffusion DF operator; use bicgstab or gmres")
        if bcf is not None:
            bcf = np.asarray(bcf, dtype=float)
            if bcf.shape != (G, n):
                raise ValueError(f"bcf must be (G, n_cells) = {(G, n)}, got {bcf.shape}")
            if np.any(bcf < 0) or not np.all(np.isfinite(bcf)):
                raise ValueError("bcf must be finite and non-negative")

        cell_measure = np.asarray(mesh.area, dtype=dtype)
        D = [np.array([self.mats[m].diffusion[g] for m in cm], dtype=dtype) for g in range(G)]
        removal = [np.array([self.mats[m].removal[g] for m in cm], dtype=dtype) for g in range(G)]

        # Geometry (faces, side distances, ELLPACK adjacency, the least-squares
        # gradient data) is shared with the transient operators: MeshGrid.
        self.grid = grid = MeshGrid(mesh, boundary, nonorthogonal_correction)
        if grid.nonorthogonal and np.any(self.face_df[..., 0] != self.face_df[..., 1]):
            raise ValueError("nonorthogonal correction with unequal face discontinuity factors "
                             "is unsupported; use nonorthogonal_correction=False for "
                             "the conservative TPFA approximation")
        self._b_owner = grid.boundary_owner
        self._b_alpha, self._b_weight = [], []
        nbr_dev = xp.asarray(grid.nbr.astype(np.int32))
        from .tri import checked_axial_limit
        limit = checked_axial_limit(axial_diffusion_limit, G, grid)
        channels = cavity_groups(cavity, G, grid)
        if cavity is not None and nonsymmetric:
            raise ValueError("a streaming cavity does not combine with discontinuity factors")
        self.ops = []
        noc = []
        for g in range(G):
            channel, walls = channels[g].get("cavity"), None
            if channel is not None:
                walls = channel.terms(xp, D[g])
                D[g], removal[g] = channel.taken_out(D[g], removal[g])
            t = grid.group_terms(D[g], removal[g], None if bcf is None else bcf[g], dtype,
                                 face_df=self.face_df[g] if face_df is not None else None,
                                 boundary_df=self.boundary_df[g] if boundary_df is not None else None,
                                 axial_limit=None if limit is None else limit[g])
            self._b_alpha.append(t.boundary_alpha)
            self._b_weight.append(t.boundary_weight)
            op = _MeshGroupOperator(xp, nbr_dev, xp.asarray(t.w_ell), xp.asarray(t.diag), walls)
            op.symmetric = t.w_ell_transpose is None
            self.ops.append(op)
            noc.append(grid.correction_terms(D[g], t.boundary_alpha, t.w_ell,
                                             None if limit is None else limit[g]))
            if channel is not None:
                channel.check_correction(noc[g], grid.nbr)
        self.preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                                 int(precond_degree))
                         for op in self.ops]

        self._nbr = nbr_dev
        self._noc = (None if noc[0] is None else
                     [tuple(xp.asarray(a.astype(dtype)) for a in terms) for terms in noc])

        # Source data, device-resident.
        self.area = xp.asarray(cell_measure)
        self.nsf = [xp.asarray(np.array([self.mats[m].nu_sigma_f[g] for m in cm], dtype=dtype))
                    for g in range(G)]
        self.chi = [xp.asarray(np.array([self.mats[m].chi[g] for m in cm], dtype=dtype))
                    for g in range(G)]
        # scattering g'->g (both down- and up-scatter); lagged through the source.
        self.scat = {}
        for gf in range(G):
            for gt in range(G):
                if gt != gf:
                    col = np.array([self.mats[m].sigma_s[gf, gt] for m in cm], dtype=dtype)
                    if np.any(col):
                        self.scat[(gf, gt)] = xp.asarray(col)

    def boundary_leakage(self, g, phi, region_map, n_regions):
        """Leakage through the boundary faces of each region, group ``g``,
        (n_regions,): the Robin term of every boundary face (with ``bcf``)
        times its owner cell's flux. Boundary faces carry no non-orthogonal
        correction, so this is the solver's own boundary current; the coarse
        counterpart of the reference outgoing current for boundary
        discontinuity factors (:func:`garnet.sph.sph_bcf_correct`)."""
        phi = np.asarray(asnumpy(phi), dtype=float).reshape(-1)
        reg = np.asarray(region_map).reshape(-1)
        own = self._b_owner
        return np.bincount(reg[own], weights=self._b_weight[g] * phi[own],
                           minlength=int(n_regions)).astype(float)

    def _correction(self, g, phi):
        """Explicit (non-orthogonal) part of the leakage of group g at flux phi."""
        return _mesh_correction(self._noc[g], self._nbr, phi)

    @renamed_argument("flux0", "initial_flux")
    def solve(self, tol_k=1e-7, tol_source=1e-8, max_outer=1000,
              inner_rtol_floor=None, anderson_depth=8, initial_flux=None,
              k_guess=1.0) -> MeshResult:
        """Power iteration on the fission source, Anderson-accelerated.

        The fission-source map ``F -> (1/k) sum_g nuSigma_f,g A_g^-1 chi_g F`` is a
        fixed point whose plain power iteration converges at the dominance ratio;
        for a loosely-coupled core (ratio near 1) that is hundreds of outers.
        Anderson acceleration mixes a short history of source residuals (the same
        scheme used in the transient step and the SPH solve), collapsing the slow
        modes so the eigenvector converges in far fewer outers. ``anderson_depth``
        <= 1 recovers the plain power iteration.

        ``initial_flux`` (G, n_cells) and ``k_guess`` warm-start the iteration from a
        previous solve, e.g. inside an SPH factor solve where each evaluation
        perturbs the cross sections only slightly; the converged eigenpair is
        unchanged.

        ``inner_rtol_floor``: the tightest within-group tolerance, by default
        1e-11, or tol_k / 1000 where that is tighter (at least 1e-12).
        """
        xp, G = self.xp, self.G
        inner_rtol_floor, resolvable = inner_floor(inner_rtol_floor, tol_k, 1e-11)
        synchronize(xp)
        t0 = time.perf_counter()
        n = self.mesh.n_cells
        phi = ([xp.ones(n, dtype=self.dtype) for _ in range(G)] if initial_flux is None
               else [xp.asarray(np.asarray(initial_flux)[g], dtype=self.dtype).copy()
                     for g in range(G)])
        engine = _UnstructuredEngine(self, phi)
        out = EigenDriver(
            engine, xp, tolerance=InnerTolerance(floor=inner_rtol_floor),
            stopping=StoppingTest(tol_k, tol_source, resolvable=resolvable,
                                  inner_limit=max(tol_source, inner_rtol_floor)),
            mixing=SourceAnderson(anderson_depth, xp), max_outer=max_outer,
        ).solve(engine.source(), k_guess)
        synchronize(xp)
        return MeshResult(
            k_eff=out.k, flux=np.array([asnumpy(p) for p in engine.phi]),
            converged=out.converged, outer_iterations=out.outers,
            solve_seconds=time.perf_counter() - t0, device=self.device,
            inner_iterations=engine.inner_iterations, k_history=out.k_history,
            source_error_history=out.errors)
