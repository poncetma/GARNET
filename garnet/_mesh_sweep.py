"""Level-scheduled S_N sweep on unstructured meshes, NumPy or CuPy.

The ``engine="levels"`` of :class:`garnet.mesh_sn.MeshSNTransportSolver`. Every
(ordinate, cell) pair has a level, one more than the deepest cell upwind of it.
A pair is solved by gathering the inflow of its corners, adding the source and
multiplying by the inverse of the cell's corner block.

On a GPU one kernel does all of that for a pair, its values in registers. Two ways
to keep the order of the levels (``LevelSweep.MODE``):

blocks    one launch a sweep. A thread block takes one ordinate (of one region, where
          the mesh has parts that no swept face joins, as the planes of 2D/1D) and
          walks its levels with a barrier after each.
launches  one launch a level, over all ordinates, replayed as a CUDA graph. For levels
          of far more pairs an ordinate than a block has threads.

On NumPy a level is a batch of array operations.

The tables are read off the solver's own streaming matrices, so the LU engine
and this one solve the same equations. Cells have different numbers of corners
(a hanging node adds one); all are padded to the largest, S, with a unit
diagonal, and an angular flux has the layout (M, N S), zero in the padding.
"""

from __future__ import annotations

import copy

import numpy as np

from ._cmfd_2d1d import _scatter_add
from .backend import asnumpy

_KERNEL = r"""
#define S __S__
#define W __W__
#define WALLS __WALLS__        /* a source per (ordinate, corner) besides */
#define TABLES const int* __restrict__ pairs, const int* __restrict__ index, \
    const int* __restrict__ upwind, const int* __restrict__ corners, \
    const double* __restrict__ inverse, const double* __restrict__ weight, \
    const double* __restrict__ source, const double* __restrict__ walls, \
    double* psi, const int N

__device__ __forceinline__ void solve_pair(const int i, TABLES)
{
    const int p = pairs[i], m = p / N, c = p - m * N, n = corners[c];
    const long base = (long)m * N * S;
    const long t = index[i];
    const int* up = upwind + (long)i * S * W;
    const double* w = weight + t * S * W;
    const double* inv = inverse + t * S * S;
    double r[S];
#pragma unroll
    for (int x = 0; x < S; ++x) {
        r[x] = 0.0;
        if (x < n) {
            double v = source[(long)c * S + x];
#if WALLS
            v += walls[(long)p * S + x];
#endif
#pragma unroll
            for (int f = 0; f < W; ++f) {
                const int from = up[x * W + f];
                if (from >= 0) v += w[x * W + f] * psi[base + from];
            }
            r[x] = v;
        }
    }
#pragma unroll
    for (int x = 0; x < S; ++x) {
        if (x < n) {
            double v = 0.0;
#pragma unroll
            for (int y = 0; y < S; ++y) if (y < n) v += inv[x * S + y] * r[y];
            psi[base + (long)c * S + x] = v;
        }
    }
}

extern "C" __global__ void sweep_blocks(
    const int* __restrict__ start, const int* __restrict__ depth, const int blocks, TABLES)
{
    const int b = blockIdx.x, L = depth[b];
    for (int l = 0; l < L; ++l) {
        const long at = (long)l * blocks + b;
        const int end = start[at + 1];
        for (int i = start[at] + threadIdx.x; i < end; i += blockDim.x)
            solve_pair(i, pairs, index, upwind, corners, inverse, weight, source, walls, psi, N);
        __syncthreads();
    }
}

extern "C" __global__ void sweep_level(const int first, const int end, TABLES)
{
    const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < end)
        solve_pair(i, pairs, index, upwind, corners, inverse, weight, source, walls, psi, N);
}
"""

_modules = {}                   # compiled kernels by (S, W, WALLS)


class LevelSweep:
    #: how a GPU keeps the order of the levels: "blocks" or "launches" (see the module); "auto": launches from
    #: WIDE pairs a level and block on. HP-MR, GH200: 134 pairs 6.7 ms (blocks) to 10.5, 667 pairs 50 to 25 ms
    MODE = "auto"
    WIDE = 350
    #: launches: replay the sweep of a group as a CUDA graph; False: launch every time
    GRAPHS = True
    #: threads of a block
    THREADS = 256

    def __init__(self, solver, xp, graphs=True):
        s, self.s, self.xp = solver, solver, xp
        M, N, cell = s.M, s.N, s.cell
        count = np.bincount(cell, minlength=N)
        self.S = S = int(count.max())
        if M * N >= 2**31 or N * S >= 2**31:
            raise ValueError("too many (ordinate, cell) pairs for one sweep table")
        local = np.arange(cell.size) - (np.cumsum(count) - count)[cell]
        self.pad = cell * S + local                     # unknown -> padded place
        volume = np.zeros(N * S)
        volume[self.pad] = s.volume
        volume = volume.reshape(N, S)
        # pairs by (level, ordinate, region): a level is one slice of the tables,
        # and so is the part of it that a thread block takes
        region = self._regions()
        self.blocks = M * (int(region.max()) + 1)
        level = np.asarray(s._level).reshape(-1)
        block = (np.arange(M)[:, None] * (int(region.max()) + 1) + region).reshape(-1)
        place = level.astype(np.int64) * self.blocks + block
        order = np.argsort(place, kind="stable")
        depth = int(level.max()) + 1
        self.start = np.searchsorted(place[order], np.arange(depth * self.blocks + 1))
        self.bounds = self.start[::self.blocks]
        self.depth = np.zeros(self.blocks, np.int64)     # levels of every block
        np.maximum.at(self.depth, block, level + 1)
        row_of = np.empty(M * N, np.int64)
        row_of[order] = np.arange(M * N)
        row_of = xp.asarray(row_of)
        self.pairs, self.cells = order, order % N
        # Corner blocks by kind: cells of the same shape have the same one, and the
        # same weights of their inflow, so they (and the inverses of every group) are
        # stored once per kind. The kinds are found by a hash of the entries rounded
        # to 1e-11 of the largest.
        # most inflows of a corner: no more than the faces it has
        self.width = width = max(1, int(np.bincount(np.concatenate([s.up_a, s.up_b]), minlength=1).max()))
        #
        # The places of the matrix' values are the same for every ordinate: they are sorted once, and the rest is
        # array work on ``xp``. (A sparse matrix per ordinate on the host: 198 s before a 3-D S_N solve
        # of 673 s on a GPU, 563,808 cells, 2027-01-02.)
        stream = s._stream_maps(xp)
        rows, cols = stream.rows, stream.cols
        inside = np.flatnonzero(cell[rows] == cell[cols])
        inside = inside[np.argsort(cell[rows[inside]], kind="stable")]
        block_cell, block_place = cell[rows[inside]], local[rows[inside]] * S + local[cols[inside]]
        # between cells: a place of every link among the inflows of its unknown
        across = np.flatnonzero(cell[rows] != cell[cols])
        across = across[np.lexsort([cols[across], rows[across]])]
        row, col = rows[across], cols[across]
        new = np.concatenate([[True], (row[1:] != row[:-1]) | (col[1:] != col[:-1])]) if row.size else np.zeros(0, bool)
        link = np.cumsum(new) - 1                                   # two faces between the same corners: one link
        row, col = row[new], col[new]
        slot = np.arange(row.size) - np.searchsorted(row, row)
        place = self.pad[row] * width + slot
        mix = xp.asarray(np.random.default_rng(1).integers(1, 2**62, S * S + S + S * width) * 2 + 1)
        edge = xp.asarray(np.searchsorted(block_cell, np.arange(N + 1)))
        several = xp.asarray(np.flatnonzero(~new)) if not new.all() else None
        inside, across, link, place, source, block_cell, block_place, corners = (xp.asarray(x) for x in (
            inside, across, link, place, self.pad[col], block_cell, block_place, count))
        first_link = xp.asarray(np.flatnonzero(new))
        volumes = xp.asarray(volume)
        of_volume = (xp.rint(volumes * (1e11 / volume.max())).astype(np.int64) * mix[S * S:S * S + S]).sum(axis=1)
        from_ = xp.full(N * S * width, -1, np.int32)
        from_[place] = source.astype(np.int32)
        from_ = from_.reshape(N * S, width)
        every = xp.arange(N * S)[:, None]
        self.kind, self.upwind = xp.empty(M * N, np.int32), xp.empty((M * N, S, width), np.int32)
        kinds, number = [], 0
        for m in range(M):
            values = s._stream_values(m, stream)
            own, inflow = values[inside], -values[across]
            if several is not None:
                total = xp.zeros(row.size)
                _scatter_add(xp, total, link, inflow)
                inflow = total
            largest = float(xp.max(xp.abs(own)))
            weight = xp.zeros(N * S * width)
            weight[place] = inflow
            weight = weight.reshape(N * S, width)
            up = xp.where(weight != 0.0, from_, -1)
            if width > 1:                            # by weight: the same for cells of one shape
                by = xp.argsort(weight, axis=1)
                weight, up = weight[every, by], up[every, by]
            weight = weight.reshape(N, S, width)
            at = row_of[m * N:(m + 1) * N]
            self.upwind[at] = up.reshape(N, S, width)
            # a hash of every cell's entries (wraps)
            part = xp.rint(own * (1e11 / largest)).astype(np.int64) * mix[block_place]
            total = xp.concatenate([xp.zeros(1, np.int64), xp.cumsum(part)])
            code = of_volume + total[edge[1:]] - total[edge[:-1]] + (
                xp.rint(weight * (1e11 / largest)).astype(np.int64).reshape(N, -1) * mix[S * S + S:]).sum(axis=1)
            _, first, back = xp.unique(code, return_index=True, return_inverse=True)
            self.kind[at] = (number + back.reshape(-1)).astype(np.int32)
            size = int(first.size)
            number += size
            # the blocks of one cell of every kind
            chosen = xp.full(N, -1)
            chosen[first] = xp.arange(size)
            blocks = (xp.eye(S) * (xp.arange(S) >= corners[first][:, None])[:, :, None]).reshape(-1)     # the padding
            k = xp.flatnonzero(chosen[block_cell] >= 0)
            _scatter_add(xp, blocks, chosen[block_cell[k]] * S * S + block_place[k], own[k])
            kinds.append((blocks.reshape(size, S, S), volumes[first], weight[first]))
        self.kinds = [xp.concatenate(x) for x in zip(*kinds)]     # blocks, corner volumes, weights
        self.volume = xp.asarray(volume)
        self.w = xp.asarray(s.w)
        self.omega = xp.asarray(s._omega)
        if xp is not np:
            self.start_dev, self.depth_dev, self.pairs_dev, self.corners = (
                xp.asarray(x.astype(np.int32)) for x in (self.start, self.depth, order, count))
        self.psi, self.source = xp.zeros(M * N * S), xp.zeros((N, S))
        self.pad_dev = xp.asarray(self.pad)
        # reflective faces: their inflow enters (ordinate, unknown) sources;
        # a corner between two of them takes both
        place = s._ref_m * N * S + self.pad[s.bd_a[s._ref_link]]
        self.wall, where = np.unique(place, return_inverse=True)
        self.wall_of = xp.asarray(where.reshape(-1))
        self.walls, self.time_source = None, False
        if self.wall.size:
            self.walls = xp.zeros((M * N, S))
            self.wall_dev = xp.asarray(self.wall)
            self.back = xp.asarray(s._ref_source * N * S + self.pad[s.bd_a[s._ref_link]])
        self.tables = [None] * s.G
        self.graphs = {} if graphs and self.GRAPHS and xp is not np else None
        self.graph_error = None
        self._current_maps = None

    @property
    def mode(self):
        if self.MODE != "auto":
            return self.MODE
        return "launches" if self.pairs.size > self.WIDE * (self.start.size - 1) else "blocks"

    def _regions(self):
        """The region of every cell: no swept face joins two regions."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        s = self.s
        crossed = s._lateral_faces()
        a, b = s.grid.face_owner[crossed], s.grid.face_neighbor[crossed]
        return connected_components(coo_matrix((np.ones(a.size), (a, b)), shape=(s.N, s.N)),
                                    directed=False)[1]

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

    def _cells_of_pairs(self):
        return self.cells if self.xp is np else self.pairs_dev % self.s.N

    def _table(self, g):
        """Group g's inverse corner blocks and inflow weights, one per (kind, Sigma_t),
        and every pair's index into them."""
        if self.tables[g] is None:
            xp, S = self.xp, self.S
            values, which = np.unique(self.s.st[g].reshape(-1), return_inverse=True)
            number, index = xp.unique(self.kind.astype(np.int64) * values.size
                                      + xp.asarray(which.reshape(-1))[self._cells_of_pairs()], return_inverse=True)
            index = index.reshape(-1).astype(np.int32)
            kind, sigma = number // values.size, xp.asarray(values)[number % values.size]
            table, eye = xp.empty((number.size, S, S)), xp.arange(S)
            chunk = max(1, int(2.5e7) // S**2)
            for a in range(0, number.size, chunk):
                k = kind[a:a + chunk]
                B = self.kinds[0][k]
                B[:, eye, eye] += sigma[a:a + chunk, None] * self.kinds[1][k]
                table[a:a + chunk] = xp.linalg.inv(B)
            self.tables[g] = table, self.kinds[2][kind], index
        return self.tables[g]

    def _run_arrays(self, table):
        """The sweep in array operations, a level at a time."""
        xp, S, size = self.xp, self.S, self.s.N * self.S
        inverse, weight, index = table
        for a, b in zip(self.bounds[:-1].tolist(), self.bounds[1:].tolist()):
            pair, cell, t = (xp.asarray(x) for x in (self.pairs[a:b], self.cells[a:b], index[a:b]))
            up, base = self.upwind[a:b], (pair // self.s.N * size)[:, None, None]
            rhs = (weight[t] * self.psi[base + xp.maximum(up, 0)]).sum(axis=2) + self.source[cell]
            if self.walls is not None:
                rhs += self.walls[pair]
            place = pair[:, None] * S + xp.arange(S)
            self.psi[place] = (inverse[t] * rhs[:, None, :]).sum(axis=2)

    def _kernel(self, name):
        key = self.S, self.width, self.walls is not None
        if key not in _modules:
            code = _KERNEL
            for mark, value in zip(("__S__", "__W__", "__WALLS__"), key):
                code = code.replace(mark, str(int(value)))
            _modules[key] = self.xp.RawModule(code=code)
        return _modules[key].get_function(name)

    def _run(self, table):
        xp = self.xp
        if xp is np:
            self._run_arrays(table)
            return
        inverse, weight, index = table
        args = (self.pairs_dev, index, self.upwind, self.corners, inverse, weight, self.source,
                self.source if self.walls is None else self.walls, self.psi, np.int32(self.s.N))
        if self.mode == "blocks":
            kernel = self._kernel("sweep_blocks")
            threads = max(32, min(self.THREADS, int(kernel.max_threads_per_block)) // 32 * 32)
            kernel((self.blocks,), (threads,), (self.start_dev, self.depth_dev,
                                                np.int32(self.blocks)) + args)
            return
        kernel = self._kernel("sweep_level")
        threads = max(32, min(self.THREADS, int(kernel.max_threads_per_block)) // 32 * 32)
        for a, b in zip(self.bounds[:-1].tolist(), self.bounds[1:].tolist()):
            kernel(((b - a + threads - 1) // threads,), (threads,), (np.int32(a), np.int32(b)) + args)

    def _execute(self, g):
        """Run group g's levels; as separate launches on a GPU from one captured CUDA
        graph (launching them for good if the capture fails). The kernels allocate
        nothing, so the graph holds only arrays of this object."""
        table = self._table(g)
        if self.graphs is None or self.mode != "launches":
            self._run(table)
            return
        cuda = self.xp.cuda
        if g not in self.graphs:
            self._kernel("sweep_level")
            cuda.get_current_stream().synchronize()
            stream = cuda.Stream(non_blocking=True)
            try:
                with stream:
                    stream.begin_capture()
                    self._run(table)
                    self.graphs[g] = stream.end_capture()
            except Exception as error:            # capture unsupported here
                try:
                    stream.end_capture()
                except Exception:
                    pass
                self.graph_error = f"{type(error).__name__}: {error}"
                self.graphs = None
                self._run(table)
                return
        self.graphs[g].launch()

    def sweep(self, g, base, inflow, angular=None):
        """Angular flux (M, N S) for the source ``base`` per unknown and the
        ``inflow`` of the reflective (ordinate, link) pairs, both integrated,
        and ``angular`` (M, N S), a source per ordinate; on the solver's
        backend. A reused buffer."""
        xp = self.xp
        self.source.reshape(-1)[self.pad_dev] = base
        if self.time_source:
            self.walls[...] = 0.0 if angular is None else xp.asarray(angular).reshape(self.walls.shape)
        if self.wall.size:
            into = xp.bincount(self.wall_of, weights=inflow, minlength=self.wall.size)
            if self.time_source:
                into = into + self.walls.reshape(-1)[self.wall_dev]
            self.walls.reshape(-1)[self.wall_dev] = into
        self._execute(g)
        return self.psi.reshape(self.s.M, -1)

    def scalar(self, psi):
        """sum_m w_m psi_m per unknown."""
        return (self.w @ psi)[self.pad_dev]

    def outgoing(self, psi):
        """The angular flux that each reflective pair sends back."""
        return self.xp.zeros(0) if not self.wall.size else psi.reshape(-1)[self.back]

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
