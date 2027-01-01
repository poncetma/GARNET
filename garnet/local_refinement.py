"""Local refinement of a structured model into a hanging-node mesh.

:meth:`garnet.Model.refine`, :meth:`garnet.TriReactor.refine` and
:meth:`garnet.HexLattice.refine` split the selected cells and return a
:class:`~garnet.MeshModel` of the same reactor. The refinement
levels are graded first (:func:`graded_levels`): face neighbours differ by at
most one level, so every coarse face meets at most 2 (2-D, or 3-D with the
layers kept) or 4 fine ones, coupled conservatively by the mesh assemblers
(:func:`garnet.mesh.assemble_mesh`, :func:`~garnet.mesh.assemble_mesh_3d`).
"""

from __future__ import annotations

import numbers

from copy import copy

import numpy as np

from .capabilities import Unsupported

#: 2**8 = 256 cells per edge: beyond it, a typing error rather than a mesh
MAX_LEVELS = 8


def checked_levels(levels) -> int:
    if (isinstance(levels, bool) or not isinstance(levels, numbers.Integral)
            or not 0 <= levels <= MAX_LEVELS):
        raise ValueError(f"levels must be an integer from 0 to {MAX_LEVELS}, got {levels!r}")
    return int(levels)


def graded_levels(selected, levels):
    """(shape) int: ``levels`` where ``selected``, and around it the smallest
    levels that leave a difference of at most 1 between face neighbours."""
    out = np.where(selected, levels, 0)
    for _ in range(levels - 1):
        need = out.copy()
        for ax in range(out.ndim):
            a = np.moveaxis(out, ax, 0)
            n = np.moveaxis(need, ax, 0)                   # a view: written in place
            np.maximum(n[1:], a[:-1] - 1, out=n[1:])
            np.maximum(n[:-1], a[1:] - 1, out=n[:-1])
        out = need
    return out


def graded_triangle_levels(selected, levels, active):
    """:func:`graded_levels` on a triangular grid (rows, columns, 2[, layers]);
    nothing spreads through inactive cells."""
    out = np.where(selected & active, levels, 0)
    for _ in range(levels - 1):
        need = out.copy()
        lo, up = out[:, :, 0] - 1, out[:, :, 1] - 1
        n0, n1 = need[:, :, 0], need[:, :, 1]              # views: written in place
        # triangle 0 of a rhombus touches triangle 1 of the same rhombus, of
        # the one a row before and of the one a column before
        np.maximum(n0, up, out=n0)
        np.maximum(n1, lo, out=n1)
        np.maximum(n0[1:], up[:-1], out=n0[1:])
        np.maximum(n1[:-1], lo[1:], out=n1[:-1])
        np.maximum(n0[:, 1:], up[:, :-1], out=n0[:, 1:])
        np.maximum(n1[:, :-1], lo[:, 1:], out=n1[:, :-1])
        if out.ndim == 4:
            np.maximum(need[..., 1:], out[..., :-1] - 1, out=need[..., 1:])
            np.maximum(need[..., :-1], out[..., 1:] - 1, out=need[..., :-1])
        out = np.where(active, need, 0)
    return out


def _assemble(nodes, scale, parent):
    """Mesh of cells given by integer node coordinates (cells, corners, dim),
    in the order of ``parent``; ``scale`` maps node coordinates to cm."""
    from .mesh import assemble_mesh, assemble_mesh_3d
    dim = nodes.shape[2]
    unique, cells = np.unique(nodes.reshape(-1, dim), axis=0, return_inverse=True)
    assemble = assemble_mesh if dim == 2 else assemble_mesh_3d
    return assemble(scale(unique), cells.reshape(len(nodes), -1).tolist(), parent)


def _triangle_children(level):
    """The 4**level parts of the triangles 0 and 1 of a rhombus: for each an
    (n, 3) array of (row, column, triangle) in the rhombus cut 2**level times."""
    n = 2 ** level
    i, j, t = (a.reshape(-1) for a in np.indices((n, n, 2)))
    below = i + j + t < n                    # on triangle 0's side of the diagonal
    parts = np.stack([i, j, t], axis=1)
    return parts[below], parts[~below]


def split_triangular(shape, side, origin, height, active, levels, axial):
    """Mesh of the active cells of a triangular grid, cell c split into
    4**levels[c] triangles (and 2**levels[c] layers with ``axial``).

    Returns (mesh, parent, fine): parent as :func:`split_cartesian`'s; fine
    (n_cells, 3 or 4) the (row, column, triangle[, layer]) of every mesh cell on
    the lattice cut 2**level times, rows and columns counted from the origin
    of the plane (not of the array).
    """
    prisms = len(shape) == 4
    top = int(levels.max())
    index = np.argwhere(active)
    flat, own_level = np.flatnonzero(active), levels[active]
    fine, factor, parents = [], [], []
    for level in np.unique(own_level):
        n = 2 ** int(level)
        for tri, parts in enumerate(_triangle_children(int(level))):
            own = np.flatnonzero((own_level == level) & (index[:, 2] == tri))
            layers = np.arange(n if axial else 1)
            children = np.repeat(parts, len(layers), axis=0)
            cell = np.empty((len(own), len(children), len(shape)), dtype=np.int64)
            for ax in (0, 1):
                cell[..., ax] = ((index[own, ax] + origin[ax])[:, None] * n + children[:, ax])
            cell[..., 2] = children[:, 2]
            if prisms:
                cell[..., 3] = (index[own, 3][:, None] * len(layers)
                                + np.tile(layers, len(parts)))
            fine.append(cell.reshape(-1, len(shape)))
            factor.append(np.full(len(fine[-1]), 2 ** (top - int(level))))
            parents.append(np.repeat(flat[own], len(children)))
    parent = np.concatenate(parents)
    order = np.argsort(parent, kind="stable")
    parent, fine, factor = parent[order], np.concatenate(fine)[order], np.concatenate(factor)[order]
    corners = np.array([[(0, 0), (0, 1), (1, 0)], [(0, 1), (1, 0), (1, 1)]])
    nodes = (fine[:, None, :2] + corners[fine[:, 2]]) * factor[:, None, None]
    # rows run along (0, h), columns along (h sqrt(3) / 2, h / 2)
    h = side / 2 ** top

    def plane(rc):
        return np.stack([rc[:, 1] * h * np.sqrt(3.0) / 2, (rc[:, 0] + 0.5 * rc[:, 1]) * h], axis=1)
    if not prisms:
        return _assemble(nodes, plane, parent), parent, fine
    layer = factor if axial else np.ones_like(factor)
    dz = height / (shape[3] * (2 ** top if axial else 1))
    nodes = np.concatenate([
        np.concatenate([nodes, np.broadcast_to(((fine[:, 3] + up) * layer)[:, None, None],
                                               (len(nodes), 3, 1))], axis=2)
        for up in (0, 1)], axis=1)
    mesh = _assemble(nodes, lambda p: np.column_stack([plane(p), p[:, 2] * dz]), parent)
    return mesh, parent, fine


def split_cartesian(shape, size, levels, axial):
    """Mesh of a Cartesian grid whose cell c is split 2**levels[c] times per
    edge (the third axis only with ``axial``).

    Returns (mesh, parent): parent (n_cells,) is the flat (C-order) index of
    the grid cell a mesh cell lies in; the cells of one parent are contiguous
    and in C order, so without splits the order is the grid's.
    """
    ndim = len(shape)
    top = int(levels.max())
    splits = [ax < 2 or axial for ax in range(ndim)]
    # integer node coordinates in units of the finest edge
    unit = np.array([2 ** top if s else 1 for s in splits])
    lows, steps, parents = [], [], []
    index = np.indices(shape).reshape(ndim, -1).T
    flat = levels.reshape(-1)
    for level in np.unique(flat):
        own = np.flatnonzero(flat == level)
        n = [2 ** int(level) if s else 1 for s in splits]
        child = np.indices(n).reshape(ndim, -1).T
        step = np.array([2 ** (top - int(level)) if s else 1 for s in splits])
        lows.append((index[own][:, None] * unit + child[None] * step).reshape(-1, ndim))
        steps.append(np.broadcast_to(step, lows[-1].shape))
        parents.append(np.repeat(own, len(child)))
    parent = np.concatenate(parents)
    order = np.argsort(parent, kind="stable")
    parent = parent[order]
    low, step = np.concatenate(lows)[order], np.concatenate(steps)[order]
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    corners = square if ndim == 2 else np.array([(*c, z) for z in (0, 1) for c in square])
    nodes = low[:, None] + corners[None] * step[:, None]
    widths = np.asarray(size, float) / (np.asarray(shape) * unit)
    return _assemble(nodes, lambda p: p * widths, parent), parent


def selected_cells(where, cells, materials, material_map, mix_material, mix_weight, centres,
                   *, layered, active=None):
    """The boolean cell mask of a refinement's ``where`` on a grid of shape
    ``cells`` (``layered``: the last axis is the layers, which a mask may leave out);
    ``centres()`` gives the cell centres in cm, shape (*cells, dim)."""
    active = np.ones(cells, bool) if active is None else active
    names = [where] if isinstance(where, str) else where
    if where is None:
        out = active.copy()
    elif isinstance(names, (list, tuple)) and names and all(isinstance(n, str) for n in names):
        known = [m.name for m in materials]
        missing = [n for n in names if n not in known]
        if missing:
            raise ValueError(f"where names no material of the model: {missing}; "
                             f"materials: {known}")
        ids = [i for i, n in enumerate(known) if n in names]
        out = np.isin(material_map, ids)
        if mix_material is not None:                   # cells that hold a part of it
            out |= np.isin(mix_material, ids) & (mix_weight > 0.0)
    elif callable(where):
        out = np.zeros(cells, bool)
        out[active] = [bool(where(p)) for p in centres()[active]]
    else:
        out = np.asarray(where)
        if out.dtype != bool:
            raise ValueError("where must be a boolean mask, a callable centre -> bool, or "
                             f"material names, got an array of {out.dtype}")
        plane = tuple(cells[:-1]) if layered else None
        if plane is not None and out.shape == plane:
            out = np.repeat(out[..., None], cells[-1], axis=-1)
        if out.shape != tuple(cells):
            raise ValueError(f"where mask must have the model's shape {tuple(cells)}"
                             + (f" or {plane}" if plane is not None else "")
                             + f", got {out.shape}")
    out = out & active
    if not out.any():
        raise ValueError("where selects no cells")
    return out


def _refuse_sph(model):
    """SPH factors reproduce the reference on the mesh of their fit only, and a mesh model has
    no place for the boundary factors: until 2027-01-01 refine() dropped those silently."""
    if model._sph_corrected:
        raise Unsupported("this model is SPH-corrected (sph()): its factors belong to its own mesh. "
                          "Refine the uncorrected model and fit the factors there")


def refine_model(model, where, levels, axial):
    """:meth:`garnet.Model.refine`."""
    from .model import MeshModel
    _refuse_sph(model)
    from .stencil import normalize_bc
    levels = checked_levels(levels)
    if model.ndim == 1:
        raise ValueError("refine needs a 2-D or 3-D model; give a 1-D model more cells")
    if not model._materials:
        raise ValueError("call fill() to set the background material first")
    if axial and model.ndim == 2:
        raise ValueError("axial=True splits the layers of a 3-D model; this one is 2-D")
    def centres():
        return np.stack(np.meshgrid(*model._centers[:model.ndim], indexing="ij"), axis=-1)
    chosen = selected_cells(where, tuple(model.cells), model.materials, model.material_map,
                            model.mix_material, model.mix_weight, centres,
                            layered=model.ndim == 3)
    per_cell = graded_levels(chosen, levels)
    mesh, parent = split_cartesian(model.cells, model._size3[:model.ndim], per_cell, bool(axial))
    out = MeshModel(mesh)
    out._materials = list(model._materials)
    out._cellmat = model._map.reshape(-1)[parent].copy()
    if model._mix_material is not None:
        out._mix_material = model._mix_material.reshape(-1)[parent].copy()
        out._mix_weight = model._mix_weight.reshape(-1)[parent].copy()
    out._kinetics = model._kinetics
    # every boundary face lies on one of the box's sides: it takes that side's law
    faces = normalize_bc(model._full_bc())
    normal = mesh.bface_normal
    axis = np.abs(normal).argmax(1)
    high = normal[np.arange(len(axis)), axis] > 0
    out._face_bc = [faces[a][int(h)] for a, h in zip(axis, high)]
    out._bc_text = model._boundary_line()
    out.parent, out.level = parent, per_cell.reshape(-1)[parent]
    return out


def triangle_centres(reactor, origin):
    """Cell centres of a triangular grid (cm), shape (*grid.shape, 2 or 3)."""
    shape, h = reactor.grid.shape, reactor.grid.side
    row, col, tri = np.indices(shape[:3])
    third = (1.0 + tri) / 3.0
    row, col = row + origin[0] + third, col + origin[1] + third
    out = np.stack([col * h * np.sqrt(3.0) / 2, (row + 0.5 * col) * h], axis=-1)
    if len(shape) == 3:
        return out
    z = (np.arange(shape[3]) + 0.5) * reactor.grid.dz
    return np.concatenate([np.repeat(out[:, :, :, None], shape[3], axis=3),
                           np.broadcast_to(z[:, None], (*shape, 1))], axis=-1)


def _joined(materials, more):
    """Index of each of ``more`` in the list ``materials``, which takes those
    it does not hold yet (the same objects count as held)."""
    held = {id(m): i for i, m in enumerate(materials)}
    out = []
    for m in more:
        if id(m) not in held:
            held[id(m)] = len(materials)
            materials.append(m)
        out.append(held[id(m)])
    return np.array(out, dtype=np.int64)


def refine_triangular(reactor, where, levels, axial, finer=None):
    """:meth:`garnet.TriReactor.refine`; with ``finer(level)``, the reactor on
    the lattice cut 2**level times, the parts take their composition there
    (:meth:`garnet.HexLattice.refine`)."""
    _refuse_sph(reactor)
    from .model import MeshModel
    from .stencil import BC_PERIODIC, normalize_tri_bc
    levels = checked_levels(levels)
    shape, prisms = tuple(reactor.grid.shape), reactor.is_3d
    if axial and not prisms:
        raise ValueError("axial=True splits the layers of a 3-D reactor; this one is 2-D")
    z_faces = normalize_tri_bc(reactor.bc)[2] if prisms else ()
    if any(f == BC_PERIODIC for axis in normalize_tri_bc(reactor.bc) for f in axis):
        raise ValueError("refine does not take a periodic boundary: a mesh has none")

    def origin_of(r):
        # raster.origin is the rhombus at index 1 (the array has a void border)
        return (0, 0) if r.raster is None else tuple(int(o) - 1 for o in r.raster.origin)
    origin = origin_of(reactor)
    chosen = selected_cells(where, shape, reactor.materials, reactor.material_map,
                            reactor.mix_material, reactor.mix_weight,
                            lambda: triangle_centres(reactor, origin),
                            layered=prisms, active=reactor.active)
    per_cell = graded_triangle_levels(chosen, levels, reactor.active)
    mesh, parent, fine = split_triangular(
        shape, reactor.grid.side, origin, getattr(reactor.grid, "height", None),
        reactor.active, per_cell, bool(axial))
    level = per_cell.reshape(-1)[parent]
    fields = [reactor.material_map, reactor.mix_material, reactor.mix_weight]
    fields = [None if f is None else f.reshape(-1)[parent].copy() for f in fields]
    materials, rims = list(reactor.materials), copy(reactor.drum_rims)
    if finer is not None:
        for n in np.unique(level[level > 0]):
            source, own = finer(int(n)), level == n
            # a finer lattice blends its own materials for the drums' rims:
            # they join the list, and its maps follow (-1: no mixed material)
            number = np.append(_joined(materials, source.materials), -1)
            if source.drum_rims is not None:
                rims.materials = materials
                rims._slot = rims._slot + [int(number[s]) for i, s in enumerate(source.drum_rims.slot)
                                           if number[i] >= len(rims._slot)]
                rims.outside_share = {**rims.outside_share, **{
                    int(number[i]): y for i, y in source.drum_rims.outside_share.items()}}
            at = fine[own]
            at[:, :2] -= origin_of(source)
            for field, values in zip(fields, (number[source.material_map],
                                              None if source.mix_material is None else
                                              number[source.mix_material], source.mix_weight)):
                if field is not None:
                    field[own] = values[tuple(at.T)]
    out = MeshModel(mesh)
    out._materials, out._drum_rims = materials, rims
    out.lattice_pitch = reactor.lattice_pitch
    out._cellmat, out._mix_material, out._mix_weight = fields
    out._kinetics = reactor.kinetics
    limit = reactor.axial_diffusion_limit
    if limit is not None:                              # (G, *grid.shape) to (G, cells)
        limit = np.broadcast_to(limit, (reactor.n_groups, *shape))
        out.axial_diffusion_limit = limit.reshape(reactor.n_groups, -1)[:, parent]
    # the z law on the two ends, the core-edge law on every other exposed face
    law = [reactor.mask_bc] * len(mesh.bfaces)
    if prisms:
        nz, z = mesh.bface_normal[:, 2], mesh.bface_center[:, 2]
        height = reactor.grid.height
        for end, law_z in ((0.0, z_faces[0]), (height, z_faces[1])):
            for f in np.flatnonzero((np.abs(nz) > 0.5) & (np.abs(z - end) < 1e-9 * height)):
                law[f] = law_z
    channel, reactor = reactor.cavity, copy(reactor)
    reactor.cavity = None                              # not in the text: the mesh adds its own
    out._face_bc, out._bc_text = law, reactor._boundary_line()
    out.parent, out.level = parent, level
    if channel is not None:
        out.set_cavity(channel.mask.reshape(-1)[parent],
                       absorption=None if reactor._cavity_own else channel.absorption)
    return out


def drum_band(lattice, reactor, margin):
    """The plane's cells whose centre lies within ``margin`` cm of the band the
    absorber arc of the nearest drum sweeps, at any drum angle."""
    drums = lattice.drum_specs()
    if not drums:
        raise ValueError('where="drums" needs a drum; place one with set_drum()')
    origin = tuple(int(o) - 1 for o in reactor.raster.origin)
    xy = triangle_centres(reactor, origin)
    xy = xy[:, :, :, 0, :2] if reactor.is_3d else xy
    distance = np.stack([np.hypot(xy[..., 0] - d["centre"][0], xy[..., 1] - d["centre"][1])
                         for d in drums])
    nearest = distance.argmin(0)
    r = distance.min(0)
    inner, outer = (np.array([d[key] for d in drums])[nearest] for key in ("inner", "outer"))
    return (r >= inner - margin) & (r <= outer + margin)
