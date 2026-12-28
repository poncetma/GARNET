"""A 3-D mesh of whole layers read as a 2-D mesh times layers, for the S_N sweep.

:class:`LayeredMesh` finds, for a mesh whose cells are upright prisms in columns
(``Model.refine`` and ``HexLattice.refine_mesh`` of a 3-D core without
``axial=True``, hanging nodes in the plane included), the 2-D mesh of one layer
and which cell and face of the 3-D mesh each of its cells and faces is in every
layer. :meth:`LayeredMesh.links` then gives the unknowns and links of
:class:`garnet.mesh_sn.MeshSNTransportSolver` from the 2-D ones.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class LayeredMesh:
    def __init__(self, grid):
        mesh, centroid = grid.mesh, grid.centroid
        bad = ValueError("S_N on a 3-D mesh needs whole layers of upright prisms: a 3-D model "
                         "refined without axial=True")
        self.normal = np.concatenate([grid.face_normal, np.reshape(mesh.bface_normal, (-1, 3))])
        center = np.concatenate([grid.face_center, np.reshape(mesh.bface_center, (-1, 3))])
        measure = np.concatenate([grid.face_measure, grid.boundary_measure])
        ni = len(mesh.faces)
        upright = np.abs(self.normal[:, 2]) > 1.0 - 1e-9
        if np.any(~upright & (np.abs(self.normal[:, 2]) > 1e-9)):
            raise bad
        unit = 1e-6 * np.sqrt(np.ptp(centroid[:, :2], axis=0).max() ** 2 + 1.0)

        def ranks(z):                       # equal heights up to round-off
            order = np.argsort(z)
            step = np.concatenate([[0], np.cumsum(np.diff(z[order]) > unit)])
            rank = np.empty(z.size, np.int64)
            rank[order] = step
            return rank
        layer = ranks(centroid[:, 2])
        nz = int(layer.max()) + 1
        n = grid.n_cells // nz
        order = np.lexsort([np.arange(grid.n_cells), layer])
        if grid.n_cells % nz or np.any(np.bincount(layer) != n):
            raise bad

        def like_first(xy, table):
            """Sort every layer's rows as the first layer's (matched by place)."""
            keys = [np.lexsort(np.round((p - xy.reshape(-1, 2).min(0)) / unit / 64).T)
                    for p in xy]
            out = np.empty_like(table)
            for l, key in enumerate(keys):
                out[l, keys[0]] = table[l, key]
                if np.abs(xy[l, key] - xy[0, keys[0]]).max() > 64 * unit:
                    raise bad
            return out
        #: cells[l, c]: the 3-D cell of column c in layer l
        self.cells = like_first(centroid[order, :2].reshape(nz, n, 2), order.reshape(nz, n))
        column = np.empty(grid.n_cells, np.int64)
        column[self.cells] = np.arange(n)
        self.column, self.layer, self.n_layers = column, layer, nz

        def by_layer(faces, owner):
            faces = faces[np.argsort(layer[owner], kind="stable")]
            if faces.size % nz:
                raise bad
            faces = faces.reshape(nz, -1)
            return like_first(center[faces, :2], faces)
        a, b = grid.face_owner, grid.face_neighbor
        self.inner = by_layer(np.flatnonzero(~upright[:ni]), a[~upright[:ni]])
        self.outer = by_layer(ni + np.flatnonzero(~upright[ni:]), grid.boundary_owner[~upright[ni:]])
        first, edge = self.inner[0], self.outer[0]
        top = np.concatenate([a, grid.boundary_owner])
        # the layers' heights: cell volume over the area of a horizontal face
        area = np.zeros(grid.n_cells)
        flat = np.flatnonzero(upright)
        np.maximum.at(area, top[flat], measure[flat])
        inside = flat[flat < ni]
        np.maximum.at(area, b[inside], measure[inside])
        height = grid.cell_volume / area
        self.height = height[self.cells].mean(axis=1)
        if np.abs(height[self.cells] - self.height[:, None]).max() > 1e-6 * self.height.max():
            raise bad
        #: inner[l, f] joins the columns of inner[0, f]; +1 in the same direction
        self.sign = np.where(column[a[self.inner]] == column[a[first]], 1.0, -1.0)
        self.up = [f for f in range(ni) if upright[f]]
        self.ends = np.flatnonzero(upright[ni:])
        self.plane = SimpleNamespace(
            faces=np.stack([column[a[first]], column[b[first]]], axis=1),
            bfaces=column[grid.boundary_owner[edge - ni]][:, None],
            face_center=center[first, :2], bface_center=center[edge, :2],
            face_normal=self.normal[first, :2], bface_normal=self.normal[edge, :2],
            centroid=centroid[self.cells[0], :2], n_cells=n,
            area=(grid.cell_volume / height)[self.cells[0]],
            face_length=measure[first] / self.height[0], bface_length=measure[edge] / self.height[0])
        self.grid, self.ni = grid, ni

    def links(self, p, halves):
        """The solver's arrays for the prisms from those of the plane ``p`` (its
        attributes of the same names), each prism cut into ``halves`` (1 or 2)
        along the axis."""
        grid, nz, H = self.grid, self.n_layers, halves
        count = np.bincount(p.cell, minlength=self.plane.n_cells)
        offset = np.cumsum(count) - count
        local = np.arange(p.cell.size) - offset[p.cell]
        size = H * count[self.column]
        start = np.cumsum(size) - size                      # first unknown of a 3-D cell

        def place(u, l, h):
            """The 3-D unknown of plane unknown u in half h of layer l."""
            return start[self.cells[l, p.cell[u]]] + h * count[p.cell[u]] + local[u]
        L, Z = (x.ravel() for x in np.indices((nz, H)))     # one entry per layer and half
        dz = self.height[L] / H

        def lift(u):
            return np.concatenate([place(u, l, h) for l, h in zip(L, Z)])

        def vectors(v, sign=None):
            return np.concatenate([np.column_stack(
                [v * d * (1.0 if sign is None else sign[l][:, None]), np.zeros(len(v))])
                for l, d in zip(L, dz)])
        out = SimpleNamespace()
        every = np.arange(p.cell.size)
        where = lift(every)
        n = where.size
        out.cell, out.volume, out.ring = np.empty(n, np.int64), np.empty(n), np.empty(n, np.int64)
        out.cell[where] = np.concatenate([self.cells[l, p.cell] for l in L])
        out.volume[where] = np.concatenate([p.volume * d for d in dz])
        out.ring[where] = np.concatenate([H * self.cells[l, p.cell] + h for l, h in zip(L, Z)])
        # faces between columns: the plane's links, turned where this layer's
        # face counts from the other cell
        a, b, v = lift(p.up_a), lift(p.up_b), vectors(p.up_v)
        turn = np.concatenate([self.sign[l][p.up_face] < 0 for l in L])
        out.up_a, out.up_b = np.where(turn, b, a), np.where(turn, a, b)
        out.up_v = np.where(turn[:, None], -v, v)
        out.up_face = np.concatenate([self.inner[l][p.up_face] for l in L])
        out.bd_a, out.bd_v = lift(p.bd_a), vectors(p.bd_v)
        out.bd_face = np.concatenate([self.outer[l][p.bd_face] - self.ni for l in L])
        out.in_a, out.in_b, out.in_v = lift(p.in_a), lift(p.in_b), vectors(p.in_v)
        # horizontal faces: every plane unknown meets the one above it
        by_column = np.argsort(p.cell, kind="stable")

        def stack(faces, cells):
            """(face index, plane unknown) of every unknown on each face."""
            c = self.column[cells]
            f = np.repeat(np.arange(len(faces)), count[c])
            within = np.arange(f.size) - np.repeat(np.cumsum(count[c]) - count[c], count[c])
            return f, by_column[offset[c][f] + within]
        up = np.asarray(self.up, np.int64)
        f, u = stack(up, grid.face_owner[up])
        face = up[f]
        rise = self.normal[face, 2]
        la, lb = self.layer[grid.face_owner[face]], self.layer[grid.face_neighbor[face]]
        area = p.volume[u]
        out.up_a = np.concatenate([out.up_a, place(u, la, np.where(rise > 0, H - 1, 0))])
        out.up_b = np.concatenate([out.up_b, place(u, lb, np.where(rise > 0, 0, H - 1))])
        zero = np.zeros(u.size)
        out.up_v = np.concatenate([out.up_v, np.column_stack([zero, zero, rise * area])])
        out.up_face = np.concatenate([out.up_face, face])
        f, u = stack(self.ends, grid.boundary_owner[self.ends])
        face = self.ends[f]
        rise = self.normal[self.ni + face, 2]
        l = self.layer[grid.boundary_owner[face]]
        zero = np.zeros(u.size)
        out.bd_a = np.concatenate([out.bd_a, place(u, l, np.where(rise > 0, H - 1, 0))])
        out.bd_v = np.concatenate([out.bd_v, np.column_stack([zero, zero, rise * p.volume[u]])])
        out.bd_face = np.concatenate([out.bd_face, face])
        if H == 2:                                          # between the two halves
            low = np.concatenate([place(every, l, 0) for l in range(nz)])
            high = np.concatenate([place(every, l, 1) for l in range(nz)])
            zero = np.zeros(low.size)
            out.in_a = np.concatenate([out.in_a, low])
            out.in_b = np.concatenate([out.in_b, high])
            out.in_v = np.concatenate([out.in_v, np.column_stack(
                [zero, zero, np.tile(p.volume, nz)])])
        return out
