"""Fused level-scheduled sweep for the triangular / prism S_N solver.

The ``levels`` engine of :class:`garnet.tri_sn.TriSNTransportSolver` runs every
dependency level as a chain of separate gather, multiply, reduce, matvec and
scatter kernels over all directions, from per-(direction, cell) tables built
ahead: inflow indices and weights, and for SCB the inverted corner block of
every (direction, cell, group). On the GPU that costs ~1 ns per cell-direction
update for step and ~4 ns for SCB (tools/moc_vs_sn_sweep_bench.py), 40-150
times an MOC segment update, and the SCB tables take 72 bytes per
(direction, cell, group).

Here one CUDA thread block sweeps one direction: it walks that direction's
levels in order with a block barrier between levels, and each thread updates
whole cells -- builds the step denominator or the SCB corner block in
registers from the cell's triangle type (the face normals of the structured
lattice depend only on it), the direction and Sigma_t, gathers its upwind
values and solves the block in place (Gaussian elimination, partial pivoting).
There are no per-level launches and no per-(direction, cell) tables: the
per-cell data are the neighbour indices. The angular flux keeps the levels
engine's layout, so moments, currents, DSA and CMFD are unchanged.

Schemes: step (2-D triangles, 3-D prisms) and SCB (2-D, three corners; prisms
with ``axial_corners`` 2 -- six corners, internal mid-height face -- or 1 --
three corners, two axial caps). Sources: the shared cell source ``rhs`` or the
per-(direction, cell) ``rhs_ang`` (anisotropic scattering, transients), as the
levels engine reads them; for SCB also the per-(direction, cell, corner) source
``IF`` (a time step's old angular flux, the hybrid interface).

SCB has two forms (``scb_form``). The cell form averages the two corners at an
internal face and takes a source per cell. The corner form takes the mean of the
triangle's three corners there (of the axial half, on prisms) and a source per
corner; its adjoint takes the transposed block (``_mean_faces``). Which one is
compiled into the kernel.

On NumPy the same algorithm runs in Python, one direction and level at a time
(slow; for tests of the tables on machines without a GPU).
"""

from __future__ import annotations

import weakref

import numpy as np

from .backend import asnumpy

_SCB_KERNEL = r"""
#define NCO __NCO__
#define NAX __NAX__
#define AXI __AXI__
#define CORNER __CORNER__      /* the corner form */
#define ADJ __ADJ__            /* its adjoint block */
#define IFACE __IFACE__        /* a source per (direction, cell, corner) besides */
extern "C" __global__ void scb_sweep(
    const int* __restrict__ order, const int* __restrict__ ptr,
    const int* __restrict__ nlev, const int lstride, const int K,
    const double* __restrict__ dirs, const int* __restrict__ ctype,
    const int* __restrict__ ext_nbr, const int* __restrict__ ax_nbr,
    const double* __restrict__ nrm, const int* __restrict__ wloc,
    const double* __restrict__ axs, const double* __restrict__ st,
    const double* __restrict__ src, const long src_mstride, double* psi,
    const double h2, const double hi, const double Acap, const double Vc,
    const double* __restrict__ srci, const int nparts)
{
    const int bid = blockIdx.x;                  /* (direction, independent region) */
    const int m = bid / nparts;
    const double mu = dirs[3 * m], eta = dirs[3 * m + 1], xi = dirs[3 * m + 2];
    __shared__ double oe_s[2 * NCO * 2], oi_s[2 * NCO * 2];
    const int nq = 2 * NCO * 2;
    for (int q = threadIdx.x; q < nq; q += blockDim.x) {
        oe_s[q] = mu * nrm[2 * q] + eta * nrm[2 * q + 1];
        oi_s[q] = (mu * nrm[2 * nq + 2 * q] + eta * nrm[2 * nq + 2 * q + 1]) * hi * 0.5;
    }
    __syncthreads();
    const long base = (long)m * K * NCO;
    const int* om = order + (long)m * K;
    const int* pm = ptr + (long)bid * lstride;
    const int L = nlev[bid];
    for (int l = 0; l < L; ++l) {
        const int a = pm[l], b = pm[l + 1];
        for (int i = a + threadIdx.x; i < b; i += blockDim.x) {
            const int c = om[i];
            const int t = ctype[c];
            double B[NCO][NCO];
            double r[NCO];
#if !CORNER
            const double s = src[(long)m * src_mstride + c];
#endif
            const double sc = st[c] * Vc;
#pragma unroll
            for (int x = 0; x < NCO; ++x) {
#if CORNER
                r[x] = src[(long)m * src_mstride + (long)c * NCO + x];
#else
                r[x] = s;
#endif
#if IFACE
                r[x] += srci[base + (long)c * NCO + x];
#endif
#pragma unroll
                for (int y = 0; y < NCO; ++y) B[x][y] = 0.0;
                B[x][x] = sc;
            }
#pragma unroll
            for (int cc = 0; cc < NCO; ++cc) {
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int q = (t * NCO + cc) * 2 + f;   /* t: runtime, data only */
                    const double o = oe_s[q];
                    if (o > 0.0) {
                        B[cc][cc] += o * h2;
                    } else {
                        const int nb = ext_nbr[((long)c * NCO + cc) * 2 + f];
                        if (nb >= 0) r[cc] -= o * h2 * psi[base + nb];
                    }
#if !CORNER
                    const double oi = oi_s[q];
                    B[cc][cc] += oi;
                    B[cc][3 * (cc / 3) + (cc % 3 + 1 + f) % 3] += oi;
#endif
                }
#if CORNER
                {   /* net flow out through the two internal faces, times the
                       mean of the three corners */
                    const int q0 = (t * NCO + cc) * 2;
#if ADJ
                    B[cc][cc] += 2.0 * (oi_s[q0] + oi_s[q0 + 1]);
#pragma unroll
                    for (int y = 0; y < 3; ++y) {
                        const int qy = (t * NCO + 3 * (cc / 3) + y) * 2;
                        B[cc][3 * (cc / 3) + y] -= (oi_s[qy] + oi_s[qy + 1]) * (2.0 / 3.0);
                    }
#else
                    const double net = (oi_s[q0] + oi_s[q0 + 1]) * (2.0 / 3.0);
#pragma unroll
                    for (int y = 0; y < 3; ++y) B[cc][3 * (cc / 3) + y] += net;
#endif
                }
#endif
#if NAX > 0
#pragma unroll
                for (int ax = 0; ax < NAX; ++ax) {
                    const double oz = axs[cc * NAX + ax] * xi;
                    if (oz > 0.0) {
                        B[cc][cc] += oz * Acap;
                    } else {
                        const int nb = ax_nbr[((long)c * NCO + cc) * NAX + ax];
                        if (nb >= 0) r[cc] -= oz * Acap * psi[base + nb];
                    }
                }
#endif
#if AXI
                const double cax = axs[NCO * NAX + cc] * xi * Acap * 0.5;
                B[cc][cc] += cax;
                B[cc][(cc + 3) % 6] += cax;
#endif
            }
            /* Gaussian elimination with partial pivoting, every index a
               compile-time constant after unrolling (the block stays in
               registers): the pivot row is brought up by compare-and-swap
               against each lower row in turn. */
#pragma unroll
            for (int k = 0; k < NCO; ++k) {
#pragma unroll
                for (int x = k + 1; x < NCO; ++x) {
                    if (fabs(B[x][k]) > fabs(B[k][k])) {
#pragma unroll
                        for (int y = k; y < NCO; ++y) {
                            const double tmp = B[k][y]; B[k][y] = B[x][y]; B[x][y] = tmp;
                        }
                        const double tr = r[k]; r[k] = r[x]; r[x] = tr;
                    }
                }
                const double inv = 1.0 / B[k][k];
#pragma unroll
                for (int x = k + 1; x < NCO; ++x) {
                    const double fx = B[x][k] * inv;
#pragma unroll
                    for (int y = k + 1; y < NCO; ++y) B[x][y] -= fx * B[k][y];
                    r[x] -= fx * r[k];
                }
            }
#pragma unroll
            for (int k = NCO - 1; k >= 0; --k) {
                double v = r[k];
#pragma unroll
                for (int y = k + 1; y < NCO; ++y) v -= B[k][y] * r[y];
                r[k] = v / B[k][k];
            }
#pragma unroll
            for (int cc = 0; cc < NCO; ++cc) psi[base + (long)c * NCO + cc] = r[cc];
        }
        __syncthreads();
    }
}
"""

_STEP_KERNEL = r"""
#define NF __NF__
extern "C" __global__ void step_sweep(
    const int* __restrict__ order, const int* __restrict__ ptr,
    const int* __restrict__ nlev, const int lstride, const int N, const int nz,
    const double* __restrict__ dirs, const int* __restrict__ nbr,
    const double* __restrict__ nrm, const double* __restrict__ st,
    const double* __restrict__ src, const long src_mstride, double* psi,
    const double alat, const double aax, const double measure, const int nact,
    const int nparts)
{
    const int bid = blockIdx.x;                  /* (direction, independent region) */
    const int m = bid / nparts;
    const double mu = dirs[3 * m], eta = dirs[3 * m + 1], xi = dirs[3 * m + 2];
    __shared__ double on_s[6];
    if (threadIdx.x < 6)
        on_s[threadIdx.x] = (mu * nrm[2 * threadIdx.x] + eta * nrm[2 * threadIdx.x + 1]) * alat;
    __syncthreads();
    const long base = (long)m * N;
    const int* om = order + (long)m * nact;
    const int* pm = ptr + (long)bid * lstride;
    const int L = nlev[bid];
    for (int l = 0; l < L; ++l) {
        const int a = pm[l], b = pm[l + 1];
        for (int i = a + threadIdx.x; i < b; i += blockDim.x) {
            const int c = om[i];
            const int t = (c / nz) % 2;
            double den = st[c] * measure;
            double in = src[(long)m * src_mstride + c];
#pragma unroll
            for (int e = 0; e < 3; ++e) {
                const double o = on_s[t * 3 + e];
                if (o > 0.0) den += o;
                else {
                    const int nb = nbr[(long)c * NF + e];
                    if (nb >= 0) in -= o * psi[base + nb];
                }
            }
#if NF == 5
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const double o = (e == 0 ? xi : -xi) * aax;
                if (o > 0.0) den += o;
                else {
                    const int nb = nbr[(long)c * NF + 3 + e];
                    if (nb >= 0) in -= o * psi[base + nb];
                }
            }
#endif
            psi[base + c] = in / den;
        }
        __syncthreads();
    }
}
"""


def _per_type(values, ctype, name):
    """The (cell-independent) entry of a per-cell table for each triangle type."""
    out = []
    for t in (0, 1):
        sel = np.flatnonzero(ctype == t)
        if sel.size == 0:
            out.append(np.zeros_like(values[0]))
            continue
        ref = values[sel[0]]
        if not np.allclose(values[sel], ref[None]):
            raise RuntimeError(f"{name} is not a function of the triangle type")
        out.append(ref)
    return np.stack(out)


class FusedSweep:
    """Tables and launcher of the fused sweep for one solver (see module)."""

    def __init__(self, solver):
        s = solver
        if s.engine != "levels":
            raise ValueError("the fused sweep runs on the levels engine")
        self.s, self.xp = weakref.proxy(s), s.xp    # weak: the solver owns this object
        self.M = s.M
        self.scb = s.scheme == "scb"
        self.corner = bool(getattr(s, "_corner", False))
        lbd = s._level_by_direction                      # (M, N), -1 = inactive
        act = s._act_flat
        if self.scb:
            d = s._scb
            ac, K = d["ac"], d["K"]
            self.nco = d.get("nc", 3)
            levels = lbd[:, ac]                          # over compact cells
            cells = np.arange(K)
        else:
            cells = np.flatnonzero(act)
            levels = lbd[:, cells]
        if np.any(levels < 0):
            raise RuntimeError("an active cell has no sweep level")
        n = cells.size
        part = self._regions(cells)                  # independent sweep regions
        nparts = int(part.max()) + 1
        order = np.empty((self.M, n), np.int32)
        nlev = np.empty(self.M * nparts, np.int32)
        ptrs = []
        for m in range(self.M):
            # cells by (region, level): each region's levels are contiguous
            o = np.lexsort((levels[m], part))
            order[m] = cells[o]
            lv, pt = levels[m][o], part[o]
            for q in range(nparts):
                a, b = np.searchsorted(pt, q), np.searchsorted(pt, q, side="right")
                lq = lv[a:b]
                L = int(lq.max()) + 1 if b > a else 0
                nlev[m * nparts + q] = L
                ptrs.append((a + np.searchsorted(lq, np.arange(L + 1))).astype(np.int32))
        lstride = max(p.size for p in ptrs)
        ptr = np.empty((self.M * nparts, lstride), np.int32)
        for i, p in enumerate(ptrs):
            ptr[i, :p.size] = p
            ptr[i, p.size:] = p[-1]
        self.nparts = nparts
        self.lstride, self.nact = lstride, n
        self.h_order, self.h_ptr, self.h_nlev = order, ptr, nlev
        xi = np.zeros(self.M) if s.xi is None else np.asarray(s.xi, float)
        self.h_dirs = np.stack([s.mu, s.eta, xi], 1).astype(float)
        if self.scb:
            self._setup_scb()
        else:
            self._setup_step()
        xp = self.xp
        self.order, self.ptr, self.nlev = (xp.asarray(order), xp.asarray(ptr),
                                           xp.asarray(nlev))
        self.dirs = xp.asarray(self.h_dirs)
        self._st = {}
        self._kernels = {}                           # by IFACE
        import os
        # threads per block (one block per direction and region); tunable for
        # measurements, 256 by default
        self.block = int(os.environ.get("GARNET_FUSED_BLOCK", "256"))

    # ---- tables -------------------------------------------------------------
    def _regions(self, cells):
        """Connected components of the active cells (face adjacency): regions
        that never exchange angular flux, swept by separate thread blocks --
        the stacked planes of the 2D/1D solver. ``cells``: the swept ids
        (compact for SCB). Returns a region index per entry."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        s = self.s
        N = s.N
        act = s._act_flat
        full = (s._scb["ac"][cells] if self.scb else cells)
        idx = np.full(N, -1)
        idx[full] = np.arange(full.size)
        rows, cols = [], []
        cell = np.arange(N).reshape(s.grid.shape)
        nr, nc = s.nr, s.nc
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        from .tri_sn import _EDGES
        for (t, di, dj, tn, _n) in _EDGES:
            ni, nj = ii + di, jj + dj
            ok = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
            a = (cell[:, :, t] if not s.is3d else cell[:, :, t, :])[ok].ravel()
            b = (cell[ni[ok], nj[ok], tn] if not s.is3d
                 else cell[ni[ok], nj[ok], tn, :]).ravel()
            rows.append(a)
            cols.append(b)
        if s.is3d:
            k = np.arange(N) % s.nz
            a = np.flatnonzero(k + 1 < s.nz)
            rows.append(a)
            cols.append(a + 1)
        r, c = np.concatenate(rows), np.concatenate(cols)
        keep = act[r] & act[c]
        r, c = idx[r[keep]], idx[c[keep]]
        good = (r >= 0) & (c >= 0)
        A = coo_matrix((np.ones(good.sum()), (r[good], c[good])),
                       shape=(full.size, full.size))
        return connected_components(A, directed=False)[1]

    def _setup_scb(self):
        s, d = self.s, self.s._scb
        K, nco = d["K"], self.nco
        ac = d["ac"]
        if s.is3d:
            ctype = (ac // s.nz) % 2
            h2, hi, Acap, Vc = s._scb3d_geometry()
            ax_sign = np.asarray(d["ax_sign"], float)     # (nco, A)
            nax = ax_sign.shape[1]
            axi = d.get("ncz", 1) == 2
            ax_nbr = np.asarray(d["ax_nbr"], np.int32)
            axs = np.concatenate([ax_sign.ravel(),
                                  np.asarray(d["axi_sign"], float) if axi else np.zeros(nco)])
        else:
            ctype = np.asarray(d["ct"])
            h2, hi, Acap, Vc = s.h / 2.0, s.h / (2.0 * np.sqrt(3.0)), 0.0, s.area / 3.0
            nax, axi = 0, False
            ax_nbr = np.full((K, nco, 1), -1, np.int32)
            axs = np.zeros(nco + 1)
        ext_n = _per_type(d["ext_n"], ctype, "ext_n")    # (2, nco, 2, 2)
        int_n = _per_type(d["int_n"], ctype, "int_n")
        wloc = _per_type(d["int_w"] - np.arange(K)[:, None, None] * nco, ctype, "int_w")
        # order each corner's two internal faces so that face f couples to
        # corner 3 zc + (lc + 1 + f) % 3: the kernel's block indices are then
        # compile-time constants and the block stays in registers
        for t in (0, 1):
            for cc in range(nco):
                zc, lc = divmod(cc, 3)
                want = [3 * zc + (lc + 1) % 3, 3 * zc + (lc + 2) % 3]
                have = list(wloc[t, cc])
                if have != want:
                    if sorted(have) != sorted(want):
                        raise RuntimeError("unexpected SCB internal-face partners")
                    int_n[t, cc] = int_n[t, cc][::-1]
                    wloc[t, cc] = wloc[t, cc][::-1]
        self.geo = dict(h2=h2, hi=hi, Acap=Acap, Vc=Vc, nax=nax, axi=axi)
        self.h_ctype = ctype.astype(np.int32)
        self.h_ext_nbr = np.asarray(d["ext_nbr"], np.int32)
        self.h_ax_nbr = ax_nbr
        self.h_nrm = np.concatenate([ext_n.ravel(), int_n.ravel()]).astype(float)
        self.h_wloc = wloc.astype(np.int32).ravel()
        self.h_axs = axs.astype(float)
        xp = self.xp
        self.ctype, self.ext_nbr, self.ax_nbr = (xp.asarray(self.h_ctype),
                                                 xp.asarray(self.h_ext_nbr),
                                                 xp.asarray(ax_nbr))
        self.nrm, self.wloc, self.axs = (xp.asarray(self.h_nrm), xp.asarray(self.h_wloc),
                                         xp.asarray(self.h_axs))

    def _setup_step(self):
        from .tri_sn import _EDGES
        s = self.s
        nr, nc, nz, N = s.nr, s.nc, s.nz, s.N
        act = s._act_flat
        F = 5 if s.is3d else 3
        nbr = np.full((N, F), -1, np.int64)
        cell = np.arange(N).reshape(s.grid.shape)
        nrm = np.zeros((2, 3, 2))
        slot = [0, 0]
        for (t, di, dj, tn, (nx, ny)) in _EDGES:
            e = slot[t]
            slot[t] += 1
            nrm[t, e] = (nx, ny)
            ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
            ni, nj = ii + di, jj + dj
            ok = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
            if s.is3d:
                src = cell[:, :, t, :][ok]
                tgt = cell[ni[ok], nj[ok], tn, :]
            else:
                src = cell[:, :, t][ok]
                tgt = cell[ni[ok], nj[ok], tn]
            src, tgt = src.ravel(), tgt.ravel()
            good = act[tgt]
            nbr[src[good], e] = tgt[good]
        if s.is3d:
            for e, dk in ((3, +1), (4, -1)):
                k = cell % nz
                ok = (k + dk >= 0) & (k + dk < nz)
                src = cell[ok]
                tgt = src + dk
                good = act[tgt]
                nbr[src[good], e] = tgt[good]
            alat, aax = s.h * s.dz, s.area
        else:
            alat, aax = s.h, 0.0
        self.F = F
        self.geo = dict(alat=alat, aax=aax, measure=s._measure, nz=nz if s.is3d else 1)
        self.h_nbr = nbr.astype(np.int32)
        self.h_nrm = nrm.ravel()
        xp = self.xp
        self.nbr, self.nrm = xp.asarray(self.h_nbr), xp.asarray(self.h_nrm)

    # ---- execution ----------------------------------------------------------
    def _sigma_t(self, g):
        if g not in self._st:
            st = self.s.st[g].reshape(-1)
            if self.scb:
                st = st[self.s._scb["ac"]]
            self._st[g] = self.xp.asarray(np.ascontiguousarray(st, float))
        return self._st[g]

    def invalidate(self):
        """Forget the cached Sigma_t (after a material update)."""
        self._st = {}

    def run(self, g, psi, src, per_direction, iface=None):
        """Sweep group g into ``psi`` (the levels engine's buffer) for the
        source ``src``: (n,) shared, or (M n,) per direction, n the cells, in
        the corner form the corners. ``iface`` (SCB): a source (M K, nc) besides."""
        n = self.s._scb["K"] if self.scb else self.s.N
        if self.corner:
            n *= self.nco
        stride = n if per_direction else 0
        if iface is not None and not self.scb:
            raise ValueError("a source per corner needs the SCB scheme")
        if self.xp is np:
            return self._run_numpy(g, psi, src, stride, iface)
        kernel = self._kernels.get(iface is not None)
        if kernel is None:
            kernel = self._kernels[iface is not None] = self._compile(iface is not None)
        xp = self.xp
        if self.scb:
            gm = self.geo
            args = (self.order, self.ptr, self.nlev, np.int32(self.lstride),
                    np.int32(self.s._scb["K"]), self.dirs, self.ctype, self.ext_nbr,
                    self.ax_nbr, self.nrm, self.wloc, self.axs, self._sigma_t(g),
                    src, np.int64(stride), psi, np.float64(gm["h2"]),
                    np.float64(gm["hi"]), np.float64(gm["Acap"]), np.float64(gm["Vc"]),
                    src if iface is None else iface)
        else:
            gm = self.geo
            args = (self.order, self.ptr, self.nlev, np.int32(self.lstride),
                    np.int32(self.s.N), np.int32(gm["nz"]), self.dirs, self.nbr,
                    self.nrm, self._sigma_t(g), src, np.int64(stride), psi,
                    np.float64(gm["alat"]), np.float64(gm["aax"]),
                    np.float64(gm["measure"]), np.int32(self.nact))
        args = args + (np.int32(self.nparts),)
        # the register-resident SCB blocks limit the threads per block (6
        # corners: 512 does not launch); never ask for more than the kernel allows
        limit = int(getattr(kernel, "max_threads_per_block", self.block))
        block = max(32, min(self.block, limit) // 32 * 32)
        kernel((self.M * self.nparts,), (block,), args)

    def _compile(self, iface=False):
        import cupy as cp
        if self.scb:
            code = (_SCB_KERNEL.replace("__NCO__", str(self.nco))
                    .replace("__NAX__", str(self.geo["nax"]))
                    .replace("__AXI__", "1" if self.geo["axi"] else "0")
                    .replace("__CORNER__", "1" if self.corner else "0")
                    .replace("__ADJ__", "1" if self.s.adjoint else "0")
                    .replace("__IFACE__", "1" if iface else "0"))
            return cp.RawModule(code=code).get_function("scb_sweep")
        code = _STEP_KERNEL.replace("__NF__", str(self.F))
        return cp.RawModule(code=code).get_function("step_sweep")

    def _run_numpy(self, g, psi, src, stride, iface=None):
        """The kernel's algorithm on NumPy, a direction and a level at a time."""
        st = asnumpy(self._sigma_t(g))
        src = np.asarray(src).reshape(-1)
        mu_eta_xi = self.h_dirs
        if self.scb:
            K, nco = self.s._scb["K"], self.nco
            gm = self.geo
            nq = 2 * nco * 2
            nrm = self.h_nrm.reshape(2, nq, 2)
            wl = self.h_wloc.reshape(2, nco, 2)
            nax = gm["nax"]
            axs = self.h_axs
            P = psi.reshape(self.M, K * nco)
            for bid in range(self.M * self.nparts):
                m = bid // self.nparts
                mu, eta, xi = mu_eta_xi[m]
                oe = (mu * nrm[0, :, 0] + eta * nrm[0, :, 1]).reshape(2, nco, 2)
                oi = ((mu * nrm[1, :, 0] + eta * nrm[1, :, 1]) * gm["hi"] * 0.5
                      ).reshape(2, nco, 2)
                for l in range(self.h_nlev[bid]):
                    c = self.h_order[m, self.h_ptr[bid, l]:self.h_ptr[bid, l + 1]]
                    t = self.h_ctype[c]
                    n = c.size
                    B = np.zeros((n, nco, nco))
                    idx = np.arange(nco)
                    if self.corner:
                        r = src[m * stride + c[:, None] * nco + idx].astype(float)
                    else:
                        r = np.repeat(src[m * stride + c][:, None], nco, 1).astype(float)
                    if iface is not None:
                        r += np.asarray(iface).reshape(self.M, K, nco)[m, c]
                    B[:, idx, idx] = (st[c] * gm["Vc"])[:, None]
                    rows = np.arange(n)
                    for cc in range(nco):
                        for f in range(2):
                            o = oe[t, cc, f]
                            B[:, cc, cc] += np.where(o > 0, o * gm["h2"], 0.0)
                            nb = self.h_ext_nbr[c, cc, f]
                            inflow = (o <= 0) & (nb >= 0)
                            r[:, cc] -= np.where(inflow, o * gm["h2"]
                                                 * P[m, np.maximum(nb, 0)], 0.0)
                            if not self.corner:
                                B[:, cc, cc] += oi[t, cc, f]
                                B[rows, cc, wl[t, cc, f]] += oi[t, cc, f]
                        if self.corner:
                            low = 3 * (cc // 3)
                            if self.s.adjoint:
                                B[:, cc, cc] += 2.0 * oi[t, cc].sum(-1)
                                B[:, cc, low:low + 3] -= oi[t, low:low + 3].sum(-1) * (2 / 3)
                            else:
                                B[:, cc, low:low + 3] += oi[t, cc].sum(-1)[:, None] * (2 / 3)
                        for ax in range(nax):
                            oz = axs[cc * nax + ax] * xi
                            if oz > 0:
                                B[:, cc, cc] += oz * gm["Acap"]
                            else:
                                nb = self.h_ax_nbr[c, cc, ax]
                                r[:, cc] -= np.where(nb >= 0, oz * gm["Acap"]
                                                     * P[m, np.maximum(nb, 0)], 0.0)
                        if gm["axi"]:
                            cax = axs[nco * nax + cc] * xi * gm["Acap"] * 0.5
                            B[:, cc, cc] += cax
                            B[:, cc, (cc + 3) % 6] += cax
                    x = np.linalg.solve(B, r[..., None])[..., 0]
                    P[m, (c[:, None] * nco + np.arange(nco)).ravel()] = x.ravel()
            return
        N, F = self.s.N, self.F
        gm = self.geo
        nrm = self.h_nrm.reshape(2, 3, 2)
        P = psi.reshape(self.M, N)
        for bid in range(self.M * self.nparts):
            m = bid // self.nparts
            mu, eta, xi = mu_eta_xi[m]
            on = (mu * nrm[..., 0] + eta * nrm[..., 1]) * gm["alat"]     # (2, 3)
            for l in range(self.h_nlev[bid]):
                c = self.h_order[m, self.h_ptr[bid, l]:self.h_ptr[bid, l + 1]]
                t = (c // gm["nz"]) % 2
                den = st[c] * gm["measure"]
                inflow = src[m * stride + c].astype(float).copy()
                faces = [(on[t, e], e) for e in range(3)]
                if F == 5:
                    faces += [(np.full(c.size, xi * gm["aax"]), 3),
                              (np.full(c.size, -xi * gm["aax"]), 4)]
                for o, e in faces:
                    nb = self.h_nbr[c, e]
                    den = den + np.where(o > 0, o, 0.0)
                    inflow -= np.where((o <= 0) & (nb >= 0),
                                       o * P[m, np.maximum(nb, 0)], 0.0)
                P[m, c] = inflow / den
