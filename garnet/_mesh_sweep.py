"""Level-scheduled S_N sweep on unstructured meshes, NumPy or CuPy.

The ``engine="levels"`` of :class:`garnet.mesh_sn.MeshSNTransportSolver`. Every
(ordinate, cell) pair has a level, one more than the deepest cell upwind of it;
the pairs of one level, over all ordinates, are solved in one batch: gather the
inflow, add the source, multiply by the inverse of the cell's corner block.

The tables are read off the solver's own streaming matrices, so the LU engine
and this one solve the same equations. Cells have different numbers of corners
(a hanging node adds one); all are padded to the largest, S, with a unit
diagonal, and an angular flux has the layout (M, N S).
"""

from __future__ import annotations

import copy

import numpy as np

from . import kernels
from .backend import asnumpy


class LevelSweep:
    #: replay the sweep of a group as a CUDA graph; False: separate launches
    GRAPHS = True

    def __init__(self, solver, xp, graphs=True):
        s, self.s, self.xp = solver, solver, xp
        M, N, cell = s.M, s.N, s.cell
        count = np.bincount(cell, minlength=N)
        self.S = S = int(count.max())
        local = np.arange(cell.size) - (np.cumsum(count) - count)[cell]
        self.pad = cell * S + local                     # unknown -> padded place
        volume = np.zeros(N * S)
        volume[self.pad] = s.volume
        volume = volume.reshape(N, S)
        # Corner blocks by kind: cells of the same shape have the same one, so
        # they (and the inverses of every group) are stored once per kind. The
        # kinds are found by a hash of the entries rounded to 1e-11 of the largest.
        links, kinds, kind, seen = [], [], np.empty((M, N), np.int64), {}
        mix = np.random.default_rng(1).integers(1, 2**62, S * S + S) * 2 + 1
        padding = np.eye(S) * (np.arange(S) >= count[:, None])[:, :, None]
        for m in range(M):
            A = s._streaming(m).tocsr()
            A.sum_duplicates()
            A = A.tocoo()
            own = cell[A.row] == cell[A.col]
            blocks = padding.copy()
            blocks[cell[A.row[own]], local[A.row[own]], local[A.col[own]]] += A.data[own]
            rows = np.concatenate([blocks.reshape(N, -1) / np.abs(blocks).max(),
                                   volume / volume.max()], axis=1)
            code = (np.rint(rows * 1e11).astype(np.int64) * mix).sum(axis=1)     # wraps
            code, first, back = np.unique(code, return_index=True, return_inverse=True)
            number = np.empty(code.size, np.int64)
            for i, (c, f) in enumerate(zip(code.tolist(), first)):
                if (m, c) not in seen:
                    seen[m, c] = len(kinds)
                    kinds.append((blocks[f], volume[f]))
                number[i] = seen[m, c]
            kind[m] = number[back]
            row, col, val = A.row[~own], A.col[~own], -A.data[~own]     # rows ascending
            keep = val != 0.0
            row, col, val = row[keep], col[keep], val[keep]
            first = np.searchsorted(row, row)
            links.append((row, col, val, np.arange(row.size) - first))
        width = max([1] + [int(slot.max()) + 1 for *_, slot in links if slot.size])
        upwind = np.zeros((M, N * S, width), np.int64)
        weight = np.zeros((M, N * S, width))
        for m, (row, col, val, slot) in enumerate(links):
            upwind[m, self.pad[row], slot] = m * N * S + self.pad[col]
            weight[m, self.pad[row], slot] = val
        level = s._level.reshape(-1)
        order = np.argsort(level, kind="stable")        # (ordinate, cell) pairs by level
        self.bounds = np.searchsorted(level[order], np.arange(int(level.max()) + 2))
        index = np.int32 if M * N * S < 2**31 else np.int64
        upwind = upwind.reshape(M * N, S, width)[order]
        weight = weight.reshape(M * N, S, width)[order]
        self.kind = kind.reshape(-1)[order]
        self.cells = order % N
        self.kinds = [np.stack(x) for x in zip(*kinds)]         # blocks, corner volumes
        self.volume = xp.asarray(volume)
        self.w = xp.asarray(s.w)
        self.omega = xp.asarray(s._omega)
        place = order[:, None] * S + np.arange(S)
        self.levels, self.work = [], []
        for a, b in zip(self.bounds[:-1], self.bounds[1:]):
            self.levels.append((xp.asarray(upwind[a:b].astype(index)), xp.asarray(weight[a:b]),
                                xp.asarray((order[a:b] % N).astype(np.int32)),
                                xp.asarray(order[a:b].astype(index)),
                                xp.asarray(place[a:b].ravel().astype(index))))
            self.work.append((xp.zeros((b - a, S, width)), xp.zeros((b - a, S)),
                              xp.zeros((b - a, S)), xp.zeros((b - a, S)),
                              xp.zeros((b - a, S, S))))
        self.psi, self.source = xp.zeros(M * N * S), xp.zeros((N, S))
        # reflective faces: their inflow enters (ordinate, unknown) sources;
        # a corner between two of them takes both
        place = s._ref_m * N * S + self.pad[s.bd_a[s._ref_link]]
        self.wall, where = np.unique(place, return_inverse=True)
        self.wall_of = where
        self.walls, self.time_source = None, False
        if self.wall.size:
            self.walls = xp.zeros((M * N, S))
            self.wall_dev = xp.asarray(self.wall)
            self.back = xp.asarray(s._ref_source * N * S + self.pad[s.bd_a[s._ref_link]])
        self.tables = [None] * s.G
        self.graphs = {} if graphs and self.GRAPHS and xp is not np else None
        self.graph_error = None
        self._current_maps = None

    def share(self, solver, time_source=False):
        """This sweep for another solver of the same mesh and ordinates (its own
        inverse blocks); ``time_source``: with a source per ordinate."""
        out = copy.copy(self)
        out.s, out.tables = solver, [None] * solver.G
        out.graphs = None if self.graphs is None else {}
        if time_source and not self.time_source:
            out.time_source = True
            out.walls = self.xp.zeros((solver.M * solver.N, self.S))
        return out

    def _table(self, g):
        """The inverse corner blocks of group g, one per (kind, Sigma_t), and
        each level's indices into them."""
        if self.tables[g] is None:
            xp, S = self.xp, self.S
            values, which = np.unique(self.s.st[g].reshape(-1), return_inverse=True)
            pairs, index = np.unique(self.kind * values.size + which[self.cells],
                                     return_inverse=True)
            kind, sigma = pairs // values.size, values[pairs % values.size]
            table, eye = xp.empty((pairs.size, S, S)), xp.arange(S)
            chunk = max(1, int(2.5e7) // S**2)
            for a in range(0, pairs.size, chunk):
                k = kind[a:a + chunk]
                B = xp.asarray(self.kinds[0][k])
                B[:, eye, eye] += xp.asarray(sigma[a:a + chunk, None] * self.kinds[1][k])
                table[a:a + chunk] = xp.linalg.inv(B)
            index = index.astype(np.int32)
            self.tables[g] = (table, [xp.asarray(index[a:b]) for a, b in
                                      zip(self.bounds[:-1], self.bounds[1:])])
        return self.tables[g]

    def _run(self, table):
        xp, psi, fused = self.xp, self.psi, kernels.use_fused(self.xp, "block")
        psi.fill(0.0)
        inverse, indices = table
        for index, level, work in zip(indices, self.levels, self.work):
            upwind, weight, cells, pairs, place = level
            inflow, rhs, extra, flux, block = work
            xp.take(inverse, index, axis=0, out=block)
            xp.take(psi, upwind, out=inflow)
            xp.multiply(inflow, weight, out=inflow)
            xp.sum(inflow, axis=2, out=rhs)
            xp.take(self.source, cells, axis=0, out=extra)
            xp.add(rhs, extra, out=rhs)
            if self.walls is not None:
                xp.take(self.walls, pairs, axis=0, out=extra)
                xp.add(rhs, extra, out=rhs)
            if fused:
                kernels.batched_matvec(xp, flux, block, rhs)
            else:
                xp.multiply(block, rhs[:, None, :], out=block)
                xp.sum(block, axis=2, out=flux)
            xp.put(psi, place, flux)

    def _execute(self, g):
        """Run group g's levels, on a GPU as one captured CUDA graph (falling
        back to separate launches for good if the capture fails)."""
        table = self._table(g)
        if self.graphs is None:
            self._run(table)
            return
        cuda = self.xp.cuda
        if g not in self.graphs:
            cuda.get_current_stream().synchronize()
            stream = cuda.Stream(non_blocking=True)
            # What CuPy allocates inside (casts, reductions) belongs to the graph: from a pool of its own, which lives
            # with it. In the default pool it was freed where memory ran short, and the replay read freed memory
            # (S_N transient of the 3-D HP-MR, illegal address; 2027-01-02).
            pool = cuda.MemoryPool()
            try:
                with cuda.using_allocator(pool.malloc), stream:
                    self._run(table)              # compiles, and fills the memory pool
                    stream.synchronize()
                    stream.begin_capture()
                    self._run(table)
                    self.graphs[g] = stream.end_capture(), pool
            except Exception as error:            # capture unsupported here
                try:
                    stream.end_capture()
                except Exception:
                    pass
                self.graph_error = f"{type(error).__name__}: {error}"
                self.graphs = None
                self._run(table)
                return
        self.graphs[g][0].launch()

    def sweep(self, g, base, inflow, angular=None):
        """Angular flux (M, N S) for the source ``base`` per unknown and the
        ``inflow`` of the reflective (ordinate, link) pairs, both integrated,
        and ``angular`` (M, N S), a source per ordinate. A reused buffer."""
        xp, s = self.xp, self.s
        source = np.zeros(s.N * self.S)
        source[self.pad] = base
        self.source[...] = xp.asarray(source.reshape(s.N, self.S))
        if self.time_source:
            self.walls[...] = 0.0 if angular is None else angular.reshape(self.walls.shape)
        if self.wall.size:
            into = xp.asarray(np.bincount(self.wall_of, weights=inflow, minlength=self.wall.size))
            if self.time_source:
                into = into + self.walls.reshape(-1)[self.wall_dev]
            self.walls.reshape(-1)[self.wall_dev] = into
        self._execute(g)
        return self.psi.reshape(s.M, -1)

    def scalar(self, psi):
        """sum_m w_m psi_m per unknown, on the host."""
        return asnumpy(self.w @ psi)[self.pad]

    def outgoing(self, psi):
        """The angular flux that each reflective pair sends back (host)."""
        return np.zeros(0) if not self.wall.size else asnumpy(psi.reshape(-1)[self.back])

    def currents(self, psi):
        """Per upwind link the net current, per boundary link the outgoing one."""
        xp, s = self.xp, self.s
        if self._current_maps is None:
            self._current_maps = [xp.asarray(x) for x in (
                s.up_v, self.pad[s.up_a], self.pad[s.up_b], s.bd_v, self.pad[s.bd_a])]
        up_v, a, b, bd_v, c = self._current_maps
        J, out = xp.zeros(a.size), xp.zeros(c.size)
        for m in range(s.M):
            p, f = psi[m], up_v @ self.omega[m]
            J += s.w[m] * f * xp.where(f > 0.0, p[a], p[b])
            out += s.w[m] * xp.maximum(bd_v @ self.omega[m], 0.0) * p[c]
        return asnumpy(J), asnumpy(out)
