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
    #: how a GPU keeps the order of the levels: "blocks" or "launches" (see the module)
    MODE = "blocks"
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
        self.pairs, self.cells = order, order % N
        # Corner blocks by kind: cells of the same shape have the same one, and the
        # same weights of their inflow, so they (and the inverses of every group) are
        # stored once per kind. The kinds are found by a hash of the entries rounded
        # to 1e-11 of the largest.
        # most inflows of a corner: no more than the faces it has
        self.width = width = max(1, int(np.bincount(np.concatenate([s.up_a, s.up_b]), minlength=1).max()))
        kinds, seen = [], {}
        self.kind, upwind = np.empty(M * N, np.int64), np.full((M * N, S, width), -1, np.int32)
        mix = np.random.default_rng(1).integers(1, 2**62, S * S + S + S * width) * 2 + 1
        padding = np.eye(S) * (np.arange(S) >= count[:, None])[:, :, None]
        for m in range(M):                              # one at a time: all of them are 90 GB on a large core
            row, col, val, slot, own = self._links(m)
            blocks, weight = padding.copy(), np.zeros((N * S, width))
            blocks[cell[own.row], local[own.row], local[own.col]] += own.data
            weight[self.pad[row], slot] = val
            weight = weight.reshape(N, S, width)
            from_ = np.full((N * S, width), -1, np.int32)
            from_[self.pad[row], slot] = self.pad[col]
            rows = row_of[m * N:(m + 1) * N]
            upwind[rows] = from_.reshape(N, S, width)
            largest = np.abs(blocks).max()
            entries = np.concatenate([blocks.reshape(N, -1) / largest, volume / volume.max(),
                                      weight.reshape(N, -1) / largest], axis=1)
            code = (np.rint(entries * 1e11).astype(np.int64) * mix).sum(axis=1)     # wraps
            code, first, back = np.unique(code, return_index=True, return_inverse=True)
            number = np.empty(code.size, np.int64)
            for i, (c, f) in enumerate(zip(code.tolist(), first)):
                if (m, c) not in seen:
                    seen[m, c] = len(kinds)
                    kinds.append((blocks[f], volume[f], weight[f]))
                number[i] = seen[m, c]
            self.kind[rows] = number[back]
        self.kinds = [np.stack(x) for x in zip(*kinds)]     # blocks, corner volumes, weights
        self.volume = xp.asarray(volume)
        self.w = xp.asarray(s.w)
        self.omega = xp.asarray(s._omega)
        self.upwind = xp.asarray(upwind)
        if xp is not np:
            self.start_dev, self.depth_dev, self.pairs_dev, self.corners = (
                xp.asarray(x.astype(np.int32)) for x in (self.start, self.depth, order, count))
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

    def _regions(self):
        """The region of every cell: no swept face joins two regions."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        s = self.s
        crossed = s._lateral_faces()
        a, b = s.grid.face_owner[crossed], s.grid.face_neighbor[crossed]
        return connected_components(coo_matrix((np.ones(a.size), (a, b)), shape=(s.N, s.N)),
                                    directed=False)[1]

    def _links(self, m):
        """Ordinate m's inflow: (unknown, upwind unknown, weight, its number among the
        unknown's), and the entries inside the cells."""
        cell, A = self.s.cell, self.s._streaming(m).tocsr()
        A.sum_duplicates()
        A = A.tocoo()
        inside = cell[A.row] == cell[A.col]
        keep = ~inside & (A.data != 0.0)
        row, col, val = A.row[keep], A.col[keep], -A.data[keep]
        order = np.lexsort([val, row])                  # by weight: the same for cells of one shape
        row, col, val = row[order], col[order], val[order]
        slot = np.arange(row.size) - np.searchsorted(row, row)
        own = type(A)((A.data[inside], (A.row[inside], A.col[inside])), shape=A.shape)
        return row, col, val, slot, own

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
        """Group g's inverse corner blocks and inflow weights, one per (kind, Sigma_t),
        and every pair's index into them."""
        if self.tables[g] is None:
            xp, S = self.xp, self.S
            values, which = np.unique(self.s.st[g].reshape(-1), return_inverse=True)
            number, index = np.unique(self.kind * values.size + which.reshape(-1)[self.cells],
                                      return_inverse=True)
            kind, sigma = number // values.size, values[number % values.size]
            table, eye = xp.empty((number.size, S, S)), xp.arange(S)
            chunk = max(1, int(2.5e7) // S**2)
            for a in range(0, number.size, chunk):
                k = kind[a:a + chunk]
                B = xp.asarray(self.kinds[0][k])
                B[:, eye, eye] += xp.asarray(sigma[a:a + chunk, None] * self.kinds[1][k])
                table[a:a + chunk] = xp.linalg.inv(B)
            self.tables[g] = (table, xp.asarray(self.kinds[2][kind]),
                              xp.asarray(index.reshape(-1).astype(np.int32)))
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
        if self.MODE == "blocks":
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
        if self.graphs is None or self.MODE != "launches":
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
