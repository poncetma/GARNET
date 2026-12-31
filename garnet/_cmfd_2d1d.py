"""Device-resident CMFD for the 2D/1D solver: assembly and a Wielandt-shifted
multigroup eigensolve.

The CMFD operator of :class:`garnet.sn_2d1d.TriSN2D1DSolver` is the triangular
drift-corrected diffusion operator of ``TriSNTransportSolver._cmfd_matrix`` on
the stacked planes plus the axial diffusion operator. Its sparsity pattern
never changes; only the drift coefficients do, outer by outer. So the pattern
and the index maps are built once on the host, and every outer only computes
the values on the array backend (NumPy or CuPy) from the transport flux and
radial currents.

The eigenproblem is solved by fixed-shift Wielandt iteration,

    (M - F / k_s) Psi = (1/k - 1/k_s) F phi,      k_s = k (1 + delta),

with M the multigroup CMFD operator (within-group minus in-scatter) and F the
fission coupling. Each shifted system is solved by flexible GMRES over all
groups at once, right-preconditioned by Gauss-Seidel sweeps over the groups of
M with inexact group solves; upscatter is thereby solved in every iteration
instead of lagged, which is what makes plain power iteration slow on the
11-group HP-MR (the design and the shift of ``garnet.solver``'s
``_ShiftedMultigroupSystem``: ~250 -> ~10 outers on HP-MR diffusion).

Group solves: ``"amg"`` -- one smoothed-aggregation V-cycle (default
``group_solve="vcycle"``; or BiCGStab to ``inner_rtol`` preconditioned by
it, ``"bicgstab"``) whose hierarchy (pyamg, host) is built ONCE per group from
the symmetric no-drift operator and moved to the backend, with the coarsest
level inverted densely there; nothing crosses the bus during a solve. One
Gauss-Seidel sweep over the groups by default (``sweeps``): measured on the
HP-MR, the cheapest preconditioner wins although FGMRES then needs more
steps (refine 4, nz = 20: 57 s against 143 s with BiCGStab and two sweeps). ``"lu"`` --
exact sparse LU of each group's drift matrix per outer (host; tests and small
problems).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .backend import asnumpy
from .stencil import harmonic_mean


def _debug():
    import os
    return bool(os.environ.get("GARNET_CMFD_DEBUG"))


def _scatter_add(xp, out, index, values):
    if xp is np:
        np.add.at(out, index, values)
    else:
        import cupyx
        cupyx.scatter_add(out, index, values)


class StackedCMFD:
    _jacobi_kernel = None
    """CMFD operator assembly and eigensolve on the stacked planes.

    ``planar``: the 2D/1D solver's planar ``TriSNTransportSolver``;
    ``axial``: per-group host CSR matrices of the axial leakage operator on the
    stacked cells; ``nsf``, ``chi``, ``scat``: flat host fields as in
    ``_cmfd_power``. ``precond``: "amg" or "lu" (see module docstring).
    """

    def __init__(self, planar, axial, nsf, chi, scat, *, precond="lu",
                 inner_rtol=0.1, inner_maxiter=50, restart=20, maxiter=200,
                 group_solve="vcycle", sweeps=1, families=None, restart_max=60):
        p = planar
        self.p = p
        self.xp = xp = p.xp
        self.G, self.N = p.G, p.N
        self.precond = precond
        self.inner_rtol, self.inner_maxiter = float(inner_rtol), int(inner_maxiter)
        self.restart, self.maxiter = int(restart), int(maxiter)
        self.restart_max = int(restart_max)      # Krylov upgrade on a stall
        self._ws = None
        if group_solve not in ("bicgstab", "vcycle"):
            raise ValueError("group_solve must be 'bicgstab' or 'vcycle'")
        self.group_solve, self.sweeps = group_solve, sweeps
        N = self.N
        act = p._act_flat
        if families is None:
            families = list(triangle_families(p))
        if axial is None:
            axial = [sp.csr_matrix((N, N)) for _ in range(self.G)]
        rows, cols = [np.arange(N)], [np.arange(N)]
        self._both, self._bnd, self._Lv, self._beta_fn, self._hd = [], [], [], [], []
        self._dist = []
        self._shapes = []
        # Per-face geometry: ``Lv`` (face area / cell volume), ``hd`` (damping
        # length), ``dist`` (centroid-to-face distance, Marshak start) are
        # scalars on a uniform mesh or arrays over the family (an aggregated
        # coarse mesh, see garnet._coarse_cmfd); ``beta_fn`` is a callable
        # beta(D_src, D_nbr) or an array g (per face) for beta = harm(D) g.
        for (src, src_act, nbr, nbr_act, Lv, beta_fn, hd, dist) in families:
            self._shapes.append(src.shape)
            both = src_act & nbr_act
            bnd = src_act & ~both
            jb = np.flatnonzero(both.ravel())
            jd = np.flatnonzero(bnd.ravel())
            s_, n_, sb = src.ravel()[jb], nbr.ravel()[jb], src.ravel()[jd]
            self._both.append((jb, s_, n_))
            self._bnd.append((jd, sb))
            Lv = np.broadcast_to(np.asarray(Lv, float), src.shape).ravel()
            self._Lv.append((Lv[jb], Lv[jd]))
            self._dist.append(np.broadcast_to(np.asarray(dist, float), src.shape).ravel()[jd])
            if callable(beta_fn):
                self._beta_fn.append(beta_fn)
            else:
                geom = np.broadcast_to(np.asarray(beta_fn, float), src.shape).ravel()[jb]
                self._beta_fn.append(lambda Ds, Dn, geom=geom: harmonic_mean(Ds, Dn) * geom)
            self._hd.append(np.broadcast_to(np.asarray(hd, float), src.shape).ravel()[jb])
            rows += [s_, s_, sb]
            cols += [s_, n_, sb]
        ax = [a.tocoo() for a in axial]
        n_main = sum(r.size for r in rows)
        rows.append(ax[0].row)
        cols.append(ax[0].col)
        for a in ax[1:]:
            if a.nnz != ax[0].nnz or np.any(a.row != ax[0].row) or np.any(a.col != ax[0].col):
                raise ValueError("axial matrices must share one sparsity pattern")
        r = np.concatenate(rows).astype(np.int64)
        c = np.concatenate(cols).astype(np.int64)
        pattern = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(N, N))
        pattern.sum_duplicates()
        pattern.sort_indices()
        keys = np.repeat(np.arange(N), np.diff(pattern.indptr)) * N + pattern.indices
        self._pos = xp.asarray(np.searchsorted(keys, r * N + c))
        self._indptr = xp.asarray(pattern.indptr)
        self._indices = xp.asarray(pattern.indices)
        self._nnz = pattern.nnz
        self._n_main = n_main
        # per-group constants: removal diagonal, damped coupling beta per face,
        # axial values
        self._diag0, self._beta, self._axial = [], [], []
        tiny = 1e-30
        for g in range(self.G):
            st = p.st[g].reshape(-1)
            D = 1.0 / (3.0 * np.maximum(st, 1e-12))
            self._diag0.append(xp.asarray(np.where(act, st - p.ss_self[g].reshape(-1), 1.0)))
            betas = []
            for (jb, s_, n_), beta_fn, hd in zip(self._both, self._beta_fn, self._hd):
                beta = beta_fn(D[s_], D[n_])
                tau = np.maximum(st[s_], st[n_]) * hd
                betas.append(xp.asarray(beta + 0.25 * np.maximum(
                    0.0, 1.0 - 1.0 / np.maximum(tau, tiny))))
            self._beta.append(betas)
            self._axial.append(xp.asarray(ax[g].data))
        self._dev = [(xp.asarray(jb), xp.asarray(s_), xp.asarray(n_)) for jb, s_, n_ in self._both]
        self._Lv = [(xp.asarray(lb), xp.asarray(ld)) for lb, ld in self._Lv]
        self._dev_bnd = [(xp.asarray(jd), xp.asarray(sb)) for jd, sb in self._bnd]
        self.nsf = [xp.asarray(x) for x in nsf]
        self.chi = [xp.asarray(x) for x in chi]
        self.scat = [[None if s is None else xp.asarray(s) for s in row] for row in scat]
        self.upscatter = any(scat[h][g] is not None for g in range(self.G)
                             for h in range(g + 1, self.G))
        self.order = list(range(self.G))
        self._amg = [None] * self.G
        self.iterations = dict(shifted=0, fgmres=0, group_solves=0)
        self._act = xp.asarray(np.where(act, 1.0, 0.0))
        # the Krylov vectors hold the active cells only (HP-MR: half of the raster)
        self._cells = None if np.all(act) else xp.asarray(np.flatnonzero(act))
        self._undefined = {}             # group -> last matrix() had an undefined drift

    def drift_defined(self):
        """False when the last :meth:`matrix` of some group met a face whose
        two fluxes sum to <= 0 (or a boundary face with flux <= 0): there
        the drift J / (phi_s + phi_n) is unbounded and the operator is not a
        CMFD of the transport iterate. Diamond differencing gives such
        fluxes in vacuum corners (C5G7 full core at one cell per pin,
        2026-12-02): the matrix overflowed to NaN and FGMRES raised
        LinAlgError. Callers reject the CMFD step instead."""
        return not any(self._undefined.values())

    # ---- assembly -------------------------------------------------------------
    def matrix(self, g, p_flux, J6, axial=None, diag=None):
        """Group-g CMFD matrix (backend CSR) for the transport flux ``p_flux``
        (N,) and the face currents ``J6``, one array per face family (2-D:
        ``(6, nr, nc)``, equal to ``planar._cmfd_matrix(g, p_flux, J6) +
        axial[g]``; prisms: the list of ``_sweep_currents_3d``, equal to
        ``_cmfd_matrix_3d``). ``axial``: replacement values of the axial
        matrix in its CSR data order (same pattern), e.g. drift-corrected.
        ``diag``: replacement removal diagonal (Sigma_t - Sigma_s,gg) per
        cell, e.g. flux-weighted on a coarse mesh."""
        xp = self.xp
        tiny = 1e-30
        p = xp.asarray(p_flux).ravel()
        vals = [self._diag0[g] if diag is None else xp.asarray(diag)]
        bad = []
        for k, ((jb, s_, n_), (jd, sb)) in enumerate(zip(self._dev, self._dev_bnd)):
            J = xp.asarray(J6[k]).ravel()
            Lb, Ld = self._Lv[k]
            beta = self._beta[g][k]
            den = p[s_] + p[n_]
            bad += [xp.any(den <= 0.0), xp.any(p[sb] <= 0.0)]
            gh = (J[jb] + beta * (p[n_] - p[s_])) / xp.maximum(den, tiny)
            gb = J[jd] / xp.maximum(p[sb], tiny)
            vals += [Lb * (beta + gh), Lb * (-beta + gh), Ld * gb]
        # a face whose flux sum (or boundary flux) is not positive has no
        # drift that reproduces its current: the matrix is meaningless there
        self._undefined[g] = bool(xp.any(xp.stack(bad))) if bad else False   # one sync
        vals.append(self._axial[g] if axial is None else xp.asarray(axial))
        return self._csr(xp.concatenate(vals))

    def _csr(self, coo_values):
        xp = self.xp
        data = xp.zeros(self._nnz)
        _scatter_add(xp, data, self._pos, coo_values)
        if xp is np:
            return sp.csr_matrix((data, self._indices, self._indptr), shape=(self.N, self.N))
        import cupyx.scipy.sparse as csp
        return csp.csr_matrix((data, self._indices, self._indptr), shape=(self.N, self.N))

    def marshak_currents(self, g):
        """Face currents of a flat unit flux with Marshak vacuum faces, one
        array per family: the no-drift (pure diffusion) operator is
        ``matrix(g, ones, these)``. The vacuum current of a face at distance d
        from the cell centre is 1 / (2 + d / D)."""
        p = self.p
        D = 1.0 / (3.0 * np.maximum(p.st[g].reshape(-1), 1e-12))
        out = []
        for k, (jd, sb) in enumerate(self._bnd):
            J = np.zeros(self._shapes[k])
            J.ravel()[jd] = 1.0 / (2.0 + self._dist[k] / D[sb])
            out.append(J)
        return out

    # ---- group solves ---------------------------------------------------------
    def _amg_hierarchy(self, g):
        """Smoothed-aggregation V-cycle for group g, from the symmetric no-drift
        operator, built once on the host and moved to the backend; coarsest
        level inverted densely on the backend."""
        if self._amg[g] is None:
            from .linalg import seeded_sa_solver
            xp = self.xp
            ones = np.where(self.p._act_flat, 1.0, 0.0)
            A = asnumpy(self.matrix(g, ones, self.marshak_currents(g)).data)
            A = sp.csr_matrix((A, asnumpy(self._indices), asnumpy(self._indptr)),
                              shape=(self.N, self.N))
            # seeded, global RNG untouched: bit-reproducible levels
            ml = seeded_sa_solver(A, max_coarse=500)
            if _debug():
                print(f"    amg g={g}: levels={len(ml.levels)} "
                      f"operator complexity={ml.operator_complexity():.2f} "
                      f"sizes={[L.A.shape[0] for L in ml.levels]}", flush=True)
            if xp is np:
                spm = sp
            else:
                import cupyx.scipy.sparse as spm
            levels = []
            for L in ml.levels[:-1]:
                La = L.A.tocsr()
                levels.append((spm.csr_matrix(La), xp.asarray(1.0 / La.diagonal()),
                               spm.csr_matrix(L.P.tocsr()), spm.csr_matrix(L.R.tocsr())))
            coarse = xp.asarray(np.linalg.inv(ml.levels[-1].A.toarray()))
            self._amg[g] = (levels, coarse)
        return self._amg[g]

    def _vcycle(self, g):
        levels, coarse = self._amg_hierarchy(g)
        xp, w = self.xp, 0.7

        if xp is np:
            def jacobi(x, b, Ax, Dinv):
                return x + w * Dinv * (b - Ax)
        else:
            # one fused kernel per damped-Jacobi update instead of four
            # (the V-cycle on a small CMFD is launch-latency bound)
            if StackedCMFD._jacobi_kernel is None:
                StackedCMFD._jacobi_kernel = xp.ElementwiseKernel(
                    "float64 x, float64 b, float64 Ax, float64 Dinv, float64 w",
                    "float64 y", "y = x + w * Dinv * (b - Ax)", "garnet_cmfd_jacobi")
            kern = StackedCMFD._jacobi_kernel

            def jacobi(x, b, Ax, Dinv):
                return kern(x, b, Ax, Dinv, w)

        def cycle(b, i=0):
            if i == len(levels):
                return coarse @ b
            La, Dinv, P, R = levels[i]
            x = w * Dinv * b
            x = jacobi(x, b, La @ x, Dinv)
            x = x + P @ cycle(R @ (b - La @ x), i + 1)
            for _ in range(2):
                x = jacobi(x, b, La @ x, Dinv)
            return x
        return cycle

    def group_solvers(self, mats):
        """Approximate inverses of the group matrices ``mats`` (backend CSR)."""
        xp = self.xp
        if self.precond == "lu":
            from scipy.sparse.linalg import factorized
            out = []
            for A in mats:
                solve = factorized(sp.csc_matrix(A.get() if xp is not np else A))
                out.append(solve if xp is np else
                           (lambda s: lambda b: xp.asarray(s(asnumpy(b))))(solve))
            return out
        from .linalg import bicgstab
        out = []
        for g, A in enumerate(mats):
            cycle = self._vcycle(g)
            if self.group_solve == "vcycle":
                # one V-cycle of the no-drift hierarchy: a fixed linear
                # approximate inverse, cheap; FGMRES absorbs its inexactness
                def solve(b, cycle=cycle):
                    self.iterations["group_solves"] += 1
                    return cycle(b)
                out.append(solve)
                continue

            def solve(b, A=A, cycle=cycle):
                x, n = bicgstab(lambda y: A @ y, b, xp.zeros_like(b), None, xp,
                                rtol=self.inner_rtol, maxiter=self.inner_maxiter,
                                precond=cycle, raise_on_fail=False)
                self.iterations["group_solves"] += n
                return x
            out.append(solve)
        return out

    # ---- eigensolve -----------------------------------------------------------
    def _production(self, X):
        out = self.nsf[0] * X[0]
        for h in range(1, self.G):
            out = out + self.nsf[h] * X[h]
        return out

    def _in_scatter(self, g, X):
        q = None
        for h in range(self.G):
            s = self.scat[h][g]
            if h != g and s is not None:
                q = s * X[h] if q is None else q + s * X[h]
        return q

    def eigensolve(self, mats, phi0, k0, tol, shift=0.03, max_iterations=100):
        """Wielandt-shifted iteration to fission-source change ``tol`` (and dk
        below tol/10), shift k_s = k (1 + shift), relative. On the HP-MR
        CMFD 0.03 beat 0.1 and 0.3 (1.3 and 4.8 times fewer seconds): a
        small shift makes each shifted system harder but contracts the
        iteration much faster, and with a cheap preconditioner the trade
        favours the small shift. ``mats``: backend CSR group matrices; ``phi0``: list of
        host or backend flat fluxes. Returns (phi host list, k, ok, iterations).
        The flux keeps the total fission source of ``phi0``."""
        from .linalg import fgmres
        xp, G = self.xp, self.G
        if not self.drift_defined():
            return phi0, k0, False, 0            # see drift_defined
        solves = self.group_solvers(mats)
        sweeps = (2 if self.upscatter else 1) if self.sweeps is None else int(self.sweeps)
        X = xp.stack([xp.asarray(np.asarray(asnumpy(x), float).ravel()) for x in phi0])
        fs = self._production(X)
        total0 = float(fs.sum())
        if not np.isfinite(total0) or total0 <= 0.0:
            return phi0, k0, False, 0
        def ratio(Y):
            """k of the flux Y as production over net loss, sum F Y / sum M Y
            (a Rayleigh-type quotient with unit weights; exact for the
            eigenvector)."""
            fis = self._production(Y)
            loss = 0.0
            for g in range(G):
                r = mats[g] @ Y[g]
                q = self._in_scatter(g, Y)
                if q is not None:
                    r = r - q
                loss += float(r.sum())
            prod = float(sum(float((self.chi[g] * fis).sum()) for g in range(G)))
            return prod / loss if loss > 0.0 else np.inf

        k = float(k0)
        # anchor the shift on the incoming flux's own ratio when it is higher:
        # a shift below the fundamental eigenvalue need not find it (drums-out
        # HP-MR at refine 32: the outer's k lagged the CMFD's by 10 % and a
        # wrong but positive eigenpair, k = 0.55, came back)
        k_est = ratio(X)
        if np.isfinite(k_est) and k_est > k:
            k = k_est                    # start from the flux's own estimate
        k_s = k * (1.0 + shift)
        src_err = 1.0
        lam_s = 1.0 / k_s

        def apply(Y):
            fis = self._production(Y)
            out = xp.empty_like(Y)
            for g in range(G):
                out[g] = mats[g] @ Y[g] - lam_s * self.chi[g] * fis
                q = self._in_scatter(g, Y)
                if q is not None:
                    out[g] -= q
            return out

        def precondition(R):
            Z = xp.zeros_like(R)
            for _ in range(sweeps):
                for g in self.order:
                    rhs = R[g]
                    q = self._in_scatter(g, Z)
                    if q is not None:
                        rhs = rhs + q
                    Z[g] = solves[g](rhs) * self._act
            return Z

        cells = self._cells

        def pack(Y):
            return Y if cells is None else Y[:, cells]

        def unpack(Y):
            if cells is None:
                return Y.copy()
            out = xp.zeros_like(X)
            out[:, cells] = Y
            return out

        def on_cells(function):
            return function if cells is None else lambda Y: pack(function(unpack(Y)))

        it = 0
        fgmres0 = self.iterations["fgmres"]
        shift_eff, escalations = shift, 0
        for it in range(1, max_iterations + 1):
            # Re-anchor when the estimate has moved: k_s / k_anchor must stay
            # in [1 + shift/2, 1 + 2 shift]. A k_s far above k is plain power
            # iteration; one BELOW the fundamental eigenvalue breaks the
            # iteration, so the anchor is the larger of the Wielandt k and the
            # current flux's production/loss ratio (an overestimate is safe,
            # an underestimate is not).
            k_r = ratio(X)
            k_anchor = max(k, k_r) if np.isfinite(k_r) and k_r > 0.0 else k
            if not ((1.0 + 0.5 * shift_eff) * k_anchor <= k_s
                    <= (1.0 + 2.0 * shift_eff) * k_anchor):
                k_s = k_anchor * (1.0 + shift_eff)
            lam, lam_s = 1.0 / k, 1.0 / k_s
            b = (lam - lam_s) * xp.stack([self.chi[g] * fs for g in range(G)])
            rtol = max(min(0.1, 0.1 * src_err), 1e-12)
            # zero start: a warm start from the previous flux nearly solves the
            # shifted system already (exactly so for the eigenvector), so a
            # loose relative tolerance would return it unchanged and fake a
            # fixed point; from zero the tolerance bounds the solution's error
            # persistent Arnoldi basis: one host synchronisation per step
            # (batched projections) instead of one per stored vector
            if self._ws is None or self._ws.restart < self.restart:
                from .linalg import FGMRESWorkspace
                # restart_max only after a stall (below): 2 restart fields of G values per active cell
                if self._ws is not None:
                    self._ws = None                 # the smaller one back to the device first:
                    if xp is not np:                # its blocks do not fit the larger one
                        xp.get_default_memory_pool().free_all_blocks()
                self._ws = FGMRESWorkspace.like(pack(X), restart=self.restart)
            b = pack(b)
            Y, n = fgmres(on_cells(apply), b, xp.zeros_like(b), None, xp, rtol=rtol,
                          restart=self.restart, maxiter=self.maxiter, precond=on_cells(precondition),
                          raise_on_fail=False, workspace=self._ws)
            Y = unpack(Y)                        # a copy (the workspace buffer is reused), exact
            #                                      zeros off the active cells
            self.iterations["fgmres"] += n
            if n >= self.maxiter and shift_eff < 1.0:
                # the shifted solve stalled at its cap: the step is biased, and
                # stalled steps repeat the same bias, so the iteration settles
                # on a wrong pair with a tiny source change (Takeda model 1,
                # 2D/1D nodal, 5 cm planes: k 7 pcm low, flux off ~1e-5, a
                # frozen transport-CMFD residual). Do not take it: a larger
                # shift makes the shifted system better conditioned.
                escalations += 1
                if escalations > 5:
                    return phi0, k0, False, it
                shift_eff = min(4.0 * shift_eff, 1.0)
                k_s = max(k, k_r if np.isfinite(k_r) else k) * (1.0 + shift_eff)
                self.iterations["stalls"] = self.iterations.get("stalls", 0) + 1
                # and, for the rest of the run, a larger Krylov space: restart
                # 60, cap 400 (Takeda at 5 cm planes: CMFD 51 -> 19 s, the
                # n = 20 floor gone). Not the default: on HP-MR it gains
                # nothing and costs up to 80 % more device memory.
                if self.restart < self.restart_max:
                    self.restart = max(self.restart, self.restart_max)
                    self.maxiter = max(self.maxiter, 2 * self.restart_max + 280)
                    self.iterations["krylov_upgrades"] = (
                        self.iterations.get("krylov_upgrades", 0) + 1)
                continue
            fs_new = self._production(Y)
            total, total_new = float(fs.sum()), float(fs_new.sum())
            if not np.isfinite(total_new) or total_new <= 0.0:
                # the shift fell below the eigenvalue: enlarge it, redo the step
                escalations += 1
                if escalations > 5:
                    return phi0, k0, False, it
                shift_eff = min(4.0 * shift_eff, 1.0)
                k_s = max(k, k_r if np.isfinite(k_r) else k) * (1.0 + shift_eff)
                self.iterations["escalations"] = self.iterations.get("escalations", 0) + 1
                continue
            k_new = 1.0 / (lam_s + (lam - lam_s) * total / total_new)
            scale = total0 / total_new
            diff = fs_new * scale - fs * (total0 / total)
            src_err = float(xp.max(xp.abs(diff))) / max(float(xp.max(xp.abs(fs_new * scale))), 1e-300)
            dk = abs(k_new - k)
            X, fs, k = Y * scale, fs_new * scale, k_new
            if dk < 0.1 * tol and src_err < tol:
                break
        self.iterations["shifted"] += it
        debug = _debug()
        # Inexact shifted solves leave negatives of solver-error size where the
        # flux is near zero (the B4C arc: -2e-10..-2e-7 at refine 32); those
        # are not a negative flux and are zeroed. Rejecting them handed the
        # outer iteration back to an unaccelerated update (k fell to 0.82 on
        # the drums-out refine-32 core). A negative entry above 1e-5 of its
        # group maximum still fails.
        if bool(xp.isfinite(X).all()) and float(X.min()) < 0.0:
            from .linalg import clip_roundoff_negatives
            Xh = asnumpy(X).copy()
            if clip_roundoff_negatives(Xh, rel=1e-5):
                X = xp.asarray(Xh)
                self.iterations["clipped"] = self.iterations.get("clipped", 0) + 1
        if not bool(xp.isfinite(X).all()) or float(X.min()) < 0.0:
            if debug:
                print(f"    cmfd: k0={k0:.6f} -> {k:.6f} its={it} src_err={src_err:.1e} "
                      f"tol={tol:.1e} FAIL negative min={float(X.min()):.2e}", flush=True)
            return phi0, k0, False, it
        # the eigenpair must be consistent: its own ratio equals k
        kr = ratio(X)
        if debug:
            print(f"    cmfd: k0={k0:.6f} -> {k:.6f} ratio={kr:.6f} its={it} "
                  f"src_err={src_err:.1e} tol={tol:.1e} shift={shift_eff:g} k_s={k_s:.6f} "
                  f"fgmres={self.iterations['fgmres'] - fgmres0}",
                  flush=True)
        # (10 tol: an inexact shifted solve that stalls -- e.g. an AMG built
        # from the no-drift operator against a strong axial drift -- returned
        # a pair 4e-5 apart with tol 3e-6, 27 pcm below the CMFD eigenvalue,
        # and the old 100 tol accepted it; Takeda model 1, 2D/1D SP3, 5 cm)
        if abs(kr - k) > max(1e-6, 10.0 * tol) * k:
            self.iterations["inconsistent"] = self.iterations.get("inconsistent", 0) + 1
            return phi0, k0, False, it
        Xh = asnumpy(X)
        return [Xh[g].copy() for g in range(G)], float(k), True, it


def triangle_families(p):
    """CMFD face families of a 2-D triangular S_N solver ``p``: its six edge
    types (``_nbr_maps``), face/area ratio 4/(sqrt3 h), coupling
    sqrt3 harm(D)/h, damping length h, centroid-to-edge distance h/(2 sqrt3)
    -- the terms of ``_cmfd_matrix``."""
    s3 = np.sqrt(3.0)
    h = p.h
    cell = p._cell
    for (t, tn, nic, njc, nbr_act, src_act, _n) in p._nbr_maps:
        yield (cell[:, :, t], src_act, cell[nic, njc, tn], nbr_act, 4.0 / (s3 * h),
               lambda Ds, Dn: s3 * harmonic_mean(Ds, Dn) / h, h, h / (2.0 * s3))


def prism_families(p):
    """CMFD face families of a prism S_N solver ``p`` (``_faces_3d``): three
    lateral edge types each way and the two axial caps -- the terms of
    ``_cmfd_matrix_3d`` -- with the centroid-to-face distance (h/(2 sqrt3)
    lateral, dz/2 axial) for the Marshak start operator."""
    for (src, src_act, nbr, nbr_act, n, Lv, beta_fn, hd) in p._faces_3d():
        axial = n[2] != 0.0
        dist = 0.5 * p.dz if axial else p.h / (2.0 * np.sqrt(3.0))
        yield (src, src_act, nbr, nbr_act, Lv, beta_fn, hd, dist)


def cartesian_families(nx, ny, nz, hx, hy, reflective=None):
    """StackedCMFD radial face families (+x, -x, +y, -y; outward current per
    cell) of an (nx, ny) lattice of nz planes, flat index k nx ny + i ny + j.
    ``reflective``: optional {"x0", "x1", "y0", "y1": bool}; the faces of a
    reflective lattice side are left out of their family (``src_act``
    False), so they carry no current: no CMFD term, no Marshak start term
    and no radial leakage (the transport net current there is zero)."""
    refl = dict(reflective or {})
    idx = np.arange(nx * ny * nz).reshape(nz, nx, ny)
    ii = np.broadcast_to(np.arange(nx)[None, :, None], idx.shape)
    jj = np.broadcast_to(np.arange(ny)[None, None, :], idx.shape)
    out = []
    for axis, step, h, side in ((1, 1, hx, "x1"), (1, -1, hx, "x0"), (2, 1, hy, "y1"),
                                (2, -1, hy, "y0")):
        n_axis = nx if axis == 1 else ny
        pos = ii if axis == 1 else jj
        nbr_act = (pos + step >= 0) & (pos + step < n_axis)
        nbr = np.roll(idx, -step, axis=axis)
        src_act = nbr_act | (not refl.get(side, False))
        src_act = np.broadcast_to(src_act, idx.shape).copy()
        out.append((idx, src_act, nbr, nbr_act, 1.0 / h,
                    (lambda Ds, Dn, h=h: harmonic_mean(Ds, Dn) / h), h, 0.5 * h))
    return out
