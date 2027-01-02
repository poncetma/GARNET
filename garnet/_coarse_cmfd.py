"""Coarse-mesh CMFD on any aggregation of a transport mesh.

GARNET's CMFD used to run on the transport mesh itself. MPACT's runs on a
coarser mesh (pin cells under the fine MOC regions). :class:`CoarseMeshCMFD`
does the same for any solver whose CMFD is a :class:`garnet._cmfd_2d1d.StackedCMFD`
over face families: each coarse cell is a set of transport cells, each coarse
face the set of fine faces between two aggregates.

* :class:`CoarseMeshCMFD`: the generic coarse CMFD -- a fine-to-coarse cell
  map, the solver's face families (every face of the mesh, radial and, on
  prisms, axial), no separate axial operator. Used by the standalone S_N
  engines (:class:`garnet.tri_sn.TriSNTransportSolver`, 2D triangles and 3D
  prisms; :class:`garnet.sn.SNTransportSolver`, 2D Cartesian) and the
  diffusion solver; its :meth:`~CoarseMeshCMFD.transient_step` is the
  coarse step CMFD of both S_N engines' transients.
* :class:`AggregatedCMFD`: the 2D/1D version for
  :class:`garnet.sn_2d1d.TriSN2D1DSolver` and
  :class:`garnet.cart_2d1d.CartSN2D1DSolver`: the same radial aggregation in
  every plane (coarse columns stay columns), plus the axial diffusion operator
  on the coarse columns with drift fitted to the axial solver's currents.

Restriction (every outer, from the transport fluxes and current sweeps):

* flux: volume average over the aggregate;
* cross sections: flux-weighted (removal, nu Sigma_f, transfers) and
  fission-source-weighted (chi), so the coarse reaction rates are the fine
  ones;
* face currents: the area average of the fine net currents over each coarse
  face (and over each aggregate's boundary, per fine face orientation);
* (2D/1D) axial currents: the fine (nodal or FD) axial currents and node
  averages, averaged over each coarse column, fitted as coarse axial drift.

The coarse operator is the ordinary drift-corrected CMFD (D-hat) of
:class:`garnet._cmfd_2d1d.StackedCMFD` with per-face geometry: face area over
aggregate volume, a coupling harm(D) / d with d = (V_A + V_B) / (2 S_AB),
and the same Wielandt eigensolve on the backend. Prolongation scales each
fine flux by its aggregate's coarse-to-restricted flux ratio, which is 1 at
the transport fixed point: the converged answer does not depend on the
aggregation, only the convergence and the cost do.

Fine cells are assumed to have equal volumes (one triangle or rectangle size,
uniform layers), as in all these solvers.
"""

from __future__ import annotations

import types

import numpy as np
import scipy.sparse as sp

from .backend import asnumpy


#: "auto" backend: the coarse CMFD runs on the host, with exact sparse-LU
#: group solves, up to this many coarse cells (per group: one factorization
#: per group and outer, so the group count does not move the crossover). On
#: the GPU a CMFD this small is launch-latency bound, and its group
#: preconditioner (one V-cycle of the no-drift operator, built from
#: volume-averaged Sigma_t) is weak on blocks that mix materials; above it the
#: per-outer host factorizations lose. GH200, whole solve:
#: Takeda model 1 (2 groups): 1000 cells 2.9 s host / 4.6 s device; 16,000:
#: 12.7 / 7.9 s; 86,500: 226 / 87 s. HP-MR refine 4, 20 planes (11 groups,
#: 2026-12-02, jobs 461008 / 468354): 1180 cells 76 s host / 742 s device
#: (FGMRES 185 per shifted solve on the device), 4040: 100 / 468 s, 14,300:
#: 354 / 225 s; refine 8: 4040 cells 165 / 410 s, 14,660: 435 / 318 s. This
#: limit was 8000 cells x groups before, which sent HP-MR's 1180-cell CMFD to
#: the device.
HOST_MAX_CELLS = 5_000

#: ... and blocks (:class:`CoarseMeshCMFD`, :class:`AggregatedCMFD`) up to twice as many: HP-MR with its
#: pins at refine 8, 40 planes, 8080 blocks: 2D/1D 297 s host / 467 s device, S_N 248 / 400 s (2027-01-02).
HOST_BLOCKS = 2

#: Largest block size "auto" picks (b x b cells or rhombi), and above LARGE_MESH cells.
AUTO_MAX_BLOCK, AUTO_MAX_BLOCK_LARGE = 16, 32


#: ... and the fewest blocks per layer an "auto" CMFD keeps: with fewer, the
#: outers grow more than the coarse solve saves (HP-MR 2D/1D, refine 2: 165
#: blocks per layer 26 outers, about 41 blocks 40, one cell per triangle 20;
#: refine 1 with 8 x 8 blocks 160 outers against 10).
AUTO_MIN_BLOCKS = 100

#: Above this many cells a CMFD without blocks is most of the memory and of the time, and half as many blocks per
#: layer are still better than none: HP-MR with its pins at refine 8, 40 planes (844,800 cells), 2D/1D: none 336 s and
#: 39 GB, 202 blocks per layer 297 s and 26 GB, 59 blocks 170 s and 25 GB.
LARGE_MESH = 500_000


def auto_block(fine, coarse, per_layer=None, otherwise_largest=False):
    """The "auto" block size of a coarse CMFD: 1 while the ``fine`` unknowns
    fit the direct host solve (:data:`HOST_MAX_CELLS`), else the smallest
    b = 2, 4, ... :data:`AUTO_MAX_BLOCK` for which ``coarse(b)`` do. A larger
    b only costs outers. With ``per_layer(b)``, the blocks per layer, b stops
    before they fall below :data:`AUTO_MIN_BLOCKS`.

    When no such b fits: on a mesh of more than :data:`LARGE_MESH` cells the smallest b up to
    :data:`AUTO_MAX_BLOCK_LARGE` that does with half as many blocks per layer, then one with up to
    :data:`HOST_BLOCKS` times the unknowns (until 2027-01-02 no blocks: the largest cores ran out of
    memory). On a smaller one 1 (blocks that still need the device solve cost outers and save
    nothing: HP-MR refine 2 with 40 layers, 2D/1D on a GPU, 13,200 blocks of 52,800
    cells: 39 outers and 255 s against 17 and 50 s, 2026-12-28), or with
    ``otherwise_largest`` the last b tried (the step's two-grid cycle, whose
    alternative is one LU per group on the cells)."""
    if fine <= HOST_MAX_CELLS:
        return 1

    def smallest(most, fewest, largest):
        b = 1
        while 2 * b <= largest and (per_layer is None or per_layer(2 * b) >= fewest):
            b *= 2
            if coarse(b) <= most:
                return b, True
        return b, False
    b, fits = smallest(HOST_MAX_CELLS, AUTO_MIN_BLOCKS, AUTO_MAX_BLOCK)
    if fits or otherwise_largest:
        return b
    if fine > LARGE_MESH:
        for most in (HOST_MAX_CELLS, HOST_BLOCKS * HOST_MAX_CELLS):
            b, fits = smallest(most, AUTO_MIN_BLOCKS // 2, AUTO_MAX_BLOCK_LARGE)
            if fits:
                return b
    return 1


def block_count(active, b):
    """Blocks of b x b lattice positions (the first two axes of ``active``)
    holding an active cell, the last axis (layers) not coarsened."""
    nr, nc = active.shape[:2]
    lat = active.reshape(nr, nc, -1, active.shape[-1]).any(axis=2)
    lat = np.pad(lat, ((0, -nr % b), (0, -nc % b), (0, 0)))
    return int(np.count_nonzero(lat.reshape(lat.shape[0] // b, b, -1, b, lat.shape[2])
                                .any(axis=(1, 3))))


class CoarseGroupFactor:
    """A group's coarse (CMFD) operator for a transient step: callable as its
    LU back-solve, with the assembled ``matrix`` for Krylov coarse solves
    (:meth:`garnet.transient.TransientSNSolver._cmfd_krylov`). Returned by
    the ``t_cmfd_factor`` of the Cartesian and the triangular S_N engines
    (until 2026-12-27 the Cartesian one returned the bare back-solve, so its
    step took the fission-source fixed point, which stalls near
    criticality)."""

    def __init__(self, solve, matrix):
        self.solve, self.matrix = solve, matrix

    def __call__(self, b):
        return self.solve(b)


class CoarseOuterMixer:
    """Anderson mixing of the steady S_N outers whose *coarse* CMFD was
    accepted (``cmfd_coarsening`` > 1), shared by the Cartesian and the
    triangular engines.

    A coarse CMFD scales the flux block by block, so an error shape inside a
    block is left to the transport outer alone, which hardly damps it when the
    block is optically thick (10 x 10 cells of tau = 10, c = 0.9, b = 4: 0.97
    per outer, not converged in 300; 2026-12-28). The CMFD-corrected outer is
    still a fixed-point map with the transport solution as its fixed point, so
    Anderson applies to it. The group fluxes are mixed, not the fission source
    alone: with several groups the source is not the whole state of the map
    (upscatter), and mixing it alone did not help on C5G7 (b = 8: 31 outers
    with or without; 18 with the fluxes).

    Call it with the outer's input and output fluxes, after the convergence
    test (the converged answer is never a mixed iterate); returns the next
    input (list of group fluxes) and its fission source. The history restarts
    when the outer's flux change ``rel`` grows by more than ``GROWTH``; a mixed
    flux with a negative fission source is refused (the plain iterate goes
    on). :meth:`reset` after an outer whose CMFD was not accepted: that outer
    is another map. Holds 2 ``DEPTH`` multigroup fluxes on their backend."""

    DEPTH = 6
    GROWTH = 1.1

    def __init__(self, nsf, xp=np):
        self.nsf, self.xp = nsf, xp
        self.reset()

    def reset(self):
        self.hist, self.prev = [], np.inf

    def _fission(self, phi):
        return sum(self.nsf[g] * phi[g] for g in range(len(self.nsf)))

    def __call__(self, phi, phi_new, rel):
        from .linalg import mix_source_history
        xp = self.xp
        fiss = self._fission(phi_new)
        total_in, total = float(self._fission(phi).sum()), float(fiss.sum())
        if rel > self.GROWTH * self.prev:
            self.hist = []
        self.prev = rel
        if self.DEPTH < 2 or not (total_in > 0.0 and total > 0.0):
            self.hist = []
            return phi_new, fiss
        self.hist.append((xp.stack(list(phi)) / total_in, xp.stack(list(phi_new)) / total))
        self.hist = self.hist[-self.DEPTH:]
        if len(self.hist) < 2:
            return phi_new, fiss
        mixed = mix_source_history(self.hist, self.hist[-1][1], xp, copy_raw=True)
        f = self._fission(mixed)
        s = float(f.sum())
        if not s > 0.0 or float(f.min()) < 0.0:       # (a NaN sum fails too)
            return phi_new, fiss
        mixed *= total / s                            # the outer's own scale
        return [mixed[g] for g in range(len(self.nsf))], f * (total / s)


class CoarseMeshCMFD:
    """Coarse-mesh CMFD of solver ``s`` (counters ``cmfd_retries``,
    ``cmfd_iterations``; settings ``cmfd_precond``, ``cmfd_options``,
    ``cmfd_shift``) whose cell data live on ``p`` (``st``, ``ss_self``,
    ``nsf``, ``chi``, ``scatter``, ``xp``, ``G``, ``N``; ``p`` is ``s``
    itself for a standalone S_N solver). ``fmap``: coarse cell id of every
    fine cell, -1 off the active mesh (ids need not be contiguous; empty ids
    are dropped). ``families``: the fine CMFD face families
    (:class:`StackedCMFD` 8-tuples), in the order of the current arrays the
    solver passes to :meth:`update`. ``axial``: None, or a callable g -> the
    coarse axial matrix (2D/1D), called after the coarse mesh is set up.
    ``backend``: "auto" (host up to :data:`HOST_BLOCKS` x :data:`HOST_MAX_CELLS` coarse
    cells, else the solver's), "host" or "device"."""

    def __init__(self, s, p, fmap, families, backend="auto", axial=None):
        from ._cmfd_2d1d import StackedCMFD
        self.s, self.p, self.fxp, self.G = s, p, p.xp, p.G
        if backend not in ("auto", "host", "device"):
            raise ValueError("backend must be 'auto', 'host' or 'device'")
        fmap = np.asarray(fmap, np.int64).reshape(-1)
        N = p.N
        if fmap.shape != (N,):
            raise ValueError("fmap must give a coarse id (or -1) for every fine cell")
        act = np.flatnonzero(fmap >= 0)
        if act.size == 0:
            raise ValueError("no active fine cell in the aggregation")
        _, inv = np.unique(fmap[act], return_inverse=True)
        fmap = np.full(N, -1, np.int64)
        fmap[act] = inv
        Nc = self.Nc = int(inv.max()) + 1
        host = (backend == "host" or p.xp is np
                or (backend == "auto" and Nc <= HOST_BLOCKS * HOST_MAX_CELLS))
        self.xp = np if host else p.xp
        self.host = host
        self.fmap = fmap
        self._devdata = None                     # device restriction data (_dev)
        count = np.bincount(fmap[act], minlength=Nc).astype(float)
        Vc = count                                       # in fine-cell volumes
        # volume-averaging restriction (Nc x N)
        self.P = sp.csr_matrix((1.0 / count[fmap[act]], (fmap[act], act)), shape=(Nc, N))
        # ---- coarse faces from the fine face families ---------------------------
        A_l, B_l, e_l, w_l, f_l = [], [], [], [], []
        off = 0
        for f, (src, src_act, nbr, nbr_act, Lv, _beta, _hd, _dist) in enumerate(families):
            src, nbr = np.asarray(src).ravel(), np.asarray(nbr).ravel()
            sa, na = np.asarray(src_act).ravel(), np.asarray(nbr_act).ravel()
            Lv = np.broadcast_to(np.asarray(Lv, float), sa.shape)
            n = sa.size
            e = np.flatnonzero(sa & (fmap[src] >= 0))
            A = fmap[src[e]]
            inner = na[e]
            B = np.where(inner, fmap[np.where(inner, nbr[e], 0)], -1)
            keep = ~inner | (B != A)                     # drop faces inside an aggregate
            A_l.append(A[keep])
            B_l.append(B[keep])
            e_l.append(e[keep] + off)
            w_l.append(Lv[e[keep]])                      # face area per fine volume
            f_l.append(np.full(int(keep.sum()), f))
            off += n
        A, B = np.concatenate(A_l), np.concatenate(B_l)
        e, w, fam = np.concatenate(e_l), np.concatenate(w_l), np.concatenate(f_l)
        n_fine = off
        bnd = B < 0
        # interfaces: unique directed pairs (A, B); slot = rank among A's neighbours
        key = A[~bnd] * Nc + B[~bnd]
        ukey, inv = np.unique(key, return_inverse=True)
        uA, uB = ukey // Nc, ukey % Nc
        S = np.bincount(inv, weights=w[~bnd], minlength=ukey.size)   # face area / V_fine
        first = np.searchsorted(uA, np.arange(Nc))
        rank = np.arange(ukey.size) - first[uA]
        nslot = int(rank.max()) + 1 if ukey.size else 0
        # boundary: per aggregate and fine face orientation (a coarse side
        # on a lattice of blocks), so the Marshak start sees half the block
        # width on each side
        bfam = np.unique(fam[bnd])
        brank = np.searchsorted(bfam, fam[bnd])
        Sb = np.zeros((bfam.size, Nc))
        np.add.at(Sb, (brank, A[bnd]), w[bnd])
        cfam = []
        cells = np.arange(Nc)
        for k in range(nslot):
            sel = rank == k
            a, b, Sk = uA[sel], uB[sel], S[sel]
            nb = np.zeros(Nc, np.int64)
            nb[a] = b
            on = np.zeros(Nc, bool)
            on[a] = True
            Lv = np.zeros(Nc)
            Lv[a] = Sk / Vc[a]
            d = np.ones(Nc)
            d[a] = 0.5 * (Vc[a] + Vc[b]) / Sk
            cfam.append((cells, on, nb, on, Lv, 1.0 / d, d, 0.5 * d))
        for Sf in Sb:
            hasb = Sf > 0
            db = np.where(hasb, 0.5 * Vc / np.where(hasb, Sf, 1.0), 1.0)
            cfam.append((cells, hasb, cells, np.zeros(Nc, bool), Sf / Vc, np.zeros(Nc),
                         2.0 * db, db))
        self.nslot, self.nbnd = nslot, bfam.size
        # current restriction: coarse family entries (slot k, cell A) and the
        # boundary entries, as area averages of the fine currents
        rows = np.empty(e.size, np.int64)
        Sface = np.empty(e.size)
        rows[~bnd] = rank[inv] * Nc + uA[inv]
        Sface[~bnd] = S[inv]
        rows[bnd] = (nslot + brank) * Nc + A[bnd]
        Sface[bnd] = Sb[brank, A[bnd]]
        R = sp.csr_matrix((w / Sface, (rows, e)), shape=((nslot + bfam.size) * Nc, n_fine))
        if self.fxp is np:                       # restriction where the currents live
            self.R = R
        else:
            import cupyx.scipy.sparse as csp
            self.R = csp.csr_matrix(R)
        # ---- coarse data and operators -----------------------------------------
        G = self.G
        st = np.stack([self.restrict(p.st[g].reshape(-1)) for g in range(G)])
        ss = np.stack([self.restrict(p.ss_self[g].reshape(-1)) for g in range(G)])
        shim = types.SimpleNamespace(xp=self.xp, G=G, N=Nc, _act_flat=np.ones(Nc, bool),
                                     st=st, ss_self=ss)
        self.cmfd = StackedCMFD(
            shim, None if axial is None else [axial(g) for g in range(G)],
            [self.restrict(p.nsf[g].reshape(-1)) for g in range(G)],
            [self.restrict(p.chi[g].reshape(-1)) for g in range(G)],
            [[None if p.scatter[gf][gt] is None else self.restrict(p.scatter[gf][gt].reshape(-1))
              for gt in range(G)] for gf in range(G)],
            precond="lu" if host else s.cmfd_precond, families=cfam, **s.cmfd_options)

    # ---- restriction / prolongation -----------------------------------------------
    def restrict(self, x):
        """Fine field (N,) -> aggregate volume averages (Nc,), host."""
        return self.P @ np.asarray(asnumpy(x), float).reshape(-1)

    def restrict_currents(self, J):
        """Fine face-family currents -> coarse family currents (one array
        (Nc,) per slot family and per boundary family), backend."""
        fxp = self.fxp
        Jall = fxp.concatenate([fxp.asarray(j, dtype=float).ravel() for j in J])
        Jc = self.R @ Jall
        if self.host:
            Jc = np.asarray(asnumpy(Jc))
        return [Jc[k * self.Nc:(k + 1) * self.Nc] for k in range(self.nslot + self.nbnd)]

    # ---- the coarse eigenproblem ---------------------------------------------------
    def _dev(self):
        """Device copies of the restriction, the cell map and the fine cell
        data (built once): fine fluxes that live on the device (the diffusion
        solvers) are restricted and prolonged there, and only the coarse
        vectors cross the bus."""
        if self._devdata is None:
            import cupyx.scipy.sparse as csp
            fxp, p, G = self.fxp, self.p, self.G

            def d(a):
                return None if a is None else fxp.asarray(
                    np.asarray(asnumpy(a), float).reshape(-1))
            self._devdata = dict(
                P=csp.csr_matrix(self.P), fmap=fxp.asarray(np.maximum(self.fmap, 0)),
                mask=fxp.asarray(self.fmap >= 0),
                rem=[d(np.asarray(asnumpy(p.st[g])) - np.asarray(asnumpy(p.ss_self[g])))
                     for g in range(G)],
                nsf=[d(p.nsf[g]) for g in range(G)], chi=[d(p.chi[g]) for g in range(G)],
                scat=[[d(p.scatter[gf][gt]) for gt in range(G)] for gf in range(G)])
        return self._devdata

    def _restrict_state(self, phi_h):
        """Fine fluxes (host, or device when given there), their coarse
        averages, the safe divisors and the flux-weighted removal; sets the
        coarse nu Sigma_f, chi and transfers (coarse data: host)."""
        p, G = self.p, self.G
        dev = self.fxp is not np and not isinstance(phi_h[0], np.ndarray)
        self._on_device = dev
        if dev:
            D, fxp = self._dev(), self.fxp
            P = D["P"]

            def R(x):
                return np.asarray(asnumpy(P @ x))
            phi = [fxp.asarray(x, dtype=float).reshape(-1) for x in phi_h]
            nsf, chi = D["nsf"], D["chi"]
            remf = [D["rem"][g] * phi[g] for g in range(G)]
            scatf = [[None if D["scat"][gf][gt] is None else D["scat"][gf][gt] * phi[gf]
                      for gt in range(G)] for gf in range(G)]
        else:
            R = self.restrict
            phi = [np.asarray(asnumpy(x), float).reshape(-1) for x in phi_h]
            nsf = [p.nsf[g].reshape(-1) for g in range(G)]
            chi = [p.chi[g].reshape(-1) for g in range(G)]
            remf = [(p.st[g] - p.ss_self[g]).reshape(-1) * phi[g] for g in range(G)]
            scatf = [[None if p.scatter[gf][gt] is None
                      else p.scatter[gf][gt].reshape(-1) * phi[gf]
                      for gt in range(G)] for gf in range(G)]
        phic = [R(x) for x in phi]
        safe = [np.where(pc > 0.0, pc, 1.0) for pc in phic]
        rem = [R(remf[g]) / safe[g] for g in range(G)]
        c = self.cmfd
        c.nsf = [self.xp.asarray(R(nsf[g] * phi[g]) / safe[g]) for g in range(G)]
        fis = sum(nsf[g] * phi[g] for g in range(G))
        fisc = R(fis)
        pos = fisc > 0.0
        c.chi = [self.xp.asarray(np.where(pos, R(chi[g] * fis) / np.where(pos, fisc, 1.0),
                                          self.restrict(p.chi[g].reshape(-1))))
                 for g in range(G)]
        c.scat = [[None if scatf[gf][gt] is None
                   else self.xp.asarray(R(scatf[gf][gt]) / safe[gf])
                   for gt in range(G)] for gf in range(G)]
        return phi, phic, safe, rem

    def _solve_and_prolong(self, mats, phi, phic, safe, phi_h, k, tol, shift):
        s, c = self.s, self.cmfd
        if not c.drift_defined():
            # a coarse flux sum <= 0 (negative transport fluxes not averaged
            # out by the aggregate): no consistent coarse operator, no retry
            s.cmfd_undefined_drift = getattr(s, "cmfd_undefined_drift", 0) + 1
            return phi_h, k, False
        before = c.iterations["shifted"]
        phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, shift)
        if not ok:
            s.cmfd_retries += 1
            phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, 10.0 * shift)
        s.cmfd_iterations = getattr(s, "cmfd_iterations", 0) + c.iterations["shifted"] - before
        if not ok:
            return phi_h, k, False
        out = []
        if getattr(self, "_on_device", False):
            D, fxp = self._dev(), self.fxp
            for g in range(self.G):
                ratio = fxp.asarray(np.asarray(asnumpy(phic_new[g]), float) / safe[g])
                out.append(fxp.where(D["mask"], phi[g] * ratio[D["fmap"]], phi[g]))
            return out, float(k_new), True
        m = self.fmap >= 0
        for g in range(self.G):
            ratio = np.asarray(asnumpy(phic_new[g]), float) / safe[g]
            f = phi[g].copy()
            f[m] *= ratio[self.fmap[m]]
            out.append(f)
        return out, float(k_new), True

    def update(self, phi_h, currents, k, tol, shift):
        """Coarse CMFD eigensolve from the transport fluxes ``phi_h`` and the
        current sweeps ``currents[g]`` (one array per fine face family);
        returns (fine fluxes, k, ok)."""
        phi, phic, safe, rem = self._restrict_state(phi_h)
        mats = [self.cmfd.matrix(g, phic[g], self.restrict_currents(currents[g]), diag=rem[g])
                for g in range(self.G)]
        return self._solve_and_prolong(mats, phi, phic, safe, phi_h, k, tol, shift)

    # ---- the transient step ----------------------------------------------------------
    def transient_step(self, phi_h, currents, ctx):
        """One coarse step of the transient S_N fixed point
        (:meth:`garnet.transient.TransientSNSolver._cmfd_step` with
        ``cmfd_coarsening`` > 1), shared by the Cartesian and the triangular
        engines. ``phi_h``: the fine scalar fluxes of one transient sweep per
        group (time source, current scattering and fission sources);
        ``currents[g]``: that sweep's fine face currents, one array per face
        family; ``ctx``: the step context of the stepper (``theta``,
        ``w_fis_h``, ``nsf_h``, ``dsrc_h``, ``phi_old_h``, ``k0``).

        The cell data of ``p`` must carry the step's collision shift (Sigma_t
        + theta; the Cartesian engine passes a shifted view, the triangular
        engine is built shifted). The coarse removal, transfers and
        production are flux-weighted, the emission share fission-source-
        weighted (the step's prompt weights ``w_fis``), the face currents
        area-averaged with a fitted drift and the thick-cell damping
        (:meth:`StackedCMFD.matrix`); the coupled multigroup step

            A_g x_g - sum_g' s(g' -> g) x_g' - w_g sum_g' nuSf_g' x_g' / k0
                = <delayed_g + theta_g phi_old,g>

        is solved by one sparse LU on the host, and each fine flux is scaled
        by its aggregate's coarse-to-restricted ratio. At the transport fixed
        point the ratio is 1, so the coarsening changes the convergence rate
        only. Returns (fission source (N,), fine flux (G, N)), host arrays,
        or None when the coarse step is undefined (a coarse flux sum <= 0),
        its LU fails or its solution is not positive (the step then goes on
        without it); :attr:`reject` says which ("undefined", "singular",
        "negative"; None after an accepted step)."""
        from scipy.sparse.linalg import splu
        G, Nc, c = self.G, self.Nc, self.cmfd
        phi, phic, safe, rem = self._restrict_state([asnumpy(x) for x in phi_h])
        mats = [c.matrix(g, phic[g], self.restrict_currents(currents[g]), diag=rem[g])
                for g in range(G)]
        self.reject = "undefined"
        if not c.drift_defined():
            return None
        k0 = float(ctx["k0"])
        nsf = [np.asarray(ctx["nsf_h"][g], float).reshape(-1) for g in range(G)]
        fis = sum(nsf[g] * phi[g] for g in range(G))
        fisc = self.restrict(fis)
        pos = fisc > 0.0
        blocks = [[None] * G for _ in range(G)]
        rhs = np.empty(G * Nc)
        for g in range(G):
            A = mats[g].tocsr() if sp.issparse(mats[g]) else sp.csr_matrix(mats[g])
            w = np.asarray(ctx["w_fis_h"][g], float)
            wc = np.where(pos, self.restrict(w * fis) / np.where(pos, fisc, 1.0), 0.0)
            for gf in range(G):
                d = np.zeros(Nc)
                if gf != g and c.scat[gf][g] is not None:
                    d -= np.asarray(asnumpy(c.scat[gf][g]), float)
                if np.any(wc):
                    d -= wc * np.asarray(asnumpy(c.nsf[gf]), float) / k0
                if np.any(d):
                    blocks[g][gf] = sp.diags(d)
            blocks[g][g] = A if blocks[g][g] is None else A + blocks[g][g]
            rhs[g * Nc:(g + 1) * Nc] = self.restrict(
                np.asarray(ctx["dsrc_h"][g], float)
                + float(ctx["theta"][g]) * np.asarray(ctx["phi_old_h"][g], float))
        try:
            x = splu(sp.bmat(blocks, format="csc")).solve(rhs).reshape(G, Nc)
        except RuntimeError:                       # "Factor is exactly singular"
            self.reject = "singular"
            return None
        if not np.all(np.isfinite(x)) or np.any(x <= 0.0):
            self.reject = "negative"
            return None
        self.reject = None
        m = self.fmap >= 0
        X = np.zeros((G, self.p.N))
        for g in range(G):
            X[g, m] = phi[g][m] * (x[g] / safe[g])[self.fmap[m]]
        return sum(nsf[g] * X[g] for g in range(G)) / k0, X

    def start(self):
        """No-drift coarse diffusion eigenpair (Marshak boundaries), prolonged
        flat over each aggregate."""
        c, G, s = self.cmfd, self.G, self.s
        self._drift_prev = [None] * G               # a new solve: no drift history
        ones = np.ones(self.Nc)
        mats = [c.matrix(g, ones, c.marshak_currents(g)) for g in range(G)]
        phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, s.cmfd_shift)
        if not ok:
            phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, 10 * s.cmfd_shift)
        m = self.fmap >= 0
        N = self.p.N
        if not ok:
            return [np.where(m, 1.0, 0.0) for _ in range(G)], 1.0
        out = []
        for x in phi:
            f = np.zeros(N)
            f[m] = np.asarray(asnumpy(x), float)[self.fmap[m]]
            out.append(f)
        return out, float(k)


class AggregatedCMFD(CoarseMeshCMFD):
    """Coarse-mesh CMFD of a 2D/1D solver ``solver`` on the radial aggregation
    ``agg`` (coarse column id of every active radial column, in the order of
    ``solver._cols``). ``backend``: "auto" (host below
    :data:`HOST_MAX_CELLS` coarse cells, else the solver's), "host" or
    "device"."""

    def __init__(self, solver, agg, backend="auto"):
        from .axial_diffusion import AxialDiffusionOperator
        s, p = solver, solver.planar
        cols = np.asarray(s._cols)
        ncol, nz = cols.shape
        agg = np.asarray(agg, np.int64).reshape(-1)
        if agg.shape != (ncol,) or agg.min() < 0:
            raise ValueError("agg must give a coarse column id >= 0 for every active column")
        _, agg = np.unique(agg, return_inverse=True)
        ncol_c = int(agg.max()) + 1
        self.ncol_c, self.nz = ncol_c, nz
        # fine stacked cell -> coarse cell (plane-major: k ncol_c + C); every
        # (column, plane) pair is a coarse cell, so the ids stay contiguous
        fmap = np.full(p.N, -1, np.int64)
        fmap[cols] = np.arange(nz)[None, :] * ncol_c + agg[:, None]
        ccount = np.bincount(agg, minlength=ncol_c).astype(float)
        self.Pcol = sp.csr_matrix((1.0 / ccount[agg], (agg, np.arange(ncol))),
                                  shape=(ncol_c, ncol))
        self.Dc = self.restrict_columns(s.axial.diffusion)
        self.axial = AxialDiffusionOperator(self.Dc, 0.0 * self.Dc, s.dz, s._axial_bc)
        self.cols = np.arange(nz)[None, :] * ncol_c + np.arange(ncol_c)[:, None]
        self.Nc = ncol_c * nz
        self._drift_prev = [None] * p.G             # last coarse drift per group
        super().__init__(s, p, fmap, list(s._face_families()), backend=backend,
                         axial=self.axial_matrix)
        if self.Nc != ncol_c * nz:
            raise RuntimeError("coarse 2D/1D cells must be (column, plane) pairs")

    def restrict_columns(self, a):
        """Fine column arrays (..., ncol, n) -> coarse columns (..., ncol_c, n)."""
        a = np.asarray(a, float)
        lead, (ncol, n) = a.shape[:-2], a.shape[-2:]
        flat = np.moveaxis(a, -2, 0).reshape(ncol, -1)
        out = (self.Pcol @ flat).reshape((self.ncol_c,) + lead + (n,))
        return np.moveaxis(out, 0, -2)

    def axial_matrix(self, g, drift=None):
        ax, cols = self.axial, self.cols
        dd = (0.0, 0.0, 0.0) if drift is None else drift
        rows, cidx = [cols.ravel()], [cols.ravel()]
        vals = [(ax.diagonal[g] - ax.removal[g] + dd[0]).ravel()]
        if self.nz > 1:
            rows += [cols[:, 1:].ravel(), cols[:, :-1].ravel()]
            cidx += [cols[:, :-1].ravel(), cols[:, 1:].ravel()]
            vals += [(ax.lower[g] + dd[1]).ravel(), (ax.upper[g] + dd[2]).ravel()]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cidx))),
                             shape=(self.Nc, self.Nc))

    def update(self, phi_h, cmfd_inputs, k, tol, shift):
        """Coarse CMFD eigensolve from the transport fluxes ``phi_h`` and the
        current sweeps; returns (fine fluxes, k, ok)."""
        from .axial_nodal import drift_bands
        s, G = self.s, self.G
        phi, phic, safe, rem = self._restrict_state(phi_h)
        c = self.cmfd
        # axial: fine axial currents (nodal or FD) and their fluxes, averaged
        # over each coarse column
        if s.axial_nodal is not None and getattr(s, "_last_nodal", None) is not None:
            Jf, avg = (np.asarray(asnumpy(a), float) for a in s._last_nodal)
        else:
            avg = np.stack([x[s._cols] for x in phi])
            Jf = (s.axial_sp3.currents(avg) if s.axial_sp3 is not None
                  else s.axial.currents(avg))
        Jc, avgc = self.restrict_columns(Jf), self.restrict_columns(avg)
        Jfd = self.axial.currents(avgc)
        cond = self.axial.face_conductance if s.axial_drift_positive else None
        # the solver's drift under-relaxation, applied to the coarse drift as
        # the fine path applies it to the fine drift (same fixed point).
        # Without it the period-2 drift mode that the solver's "auto" switch
        # damps on the fine CMFD survives on the coarse one: HP-MR refine 4,
        # b = 2, nodal: k alternating 0.96341 / 0.96370 for 300 outers
        # (residual 7e-3) against 18 outers with the fine CMFD (2026-12-02).
        # None: an extra CMFD-nodal pass in the same outer, unrelaxed and not
        # stored (as the fine path's nodal_updates passes).
        w = getattr(s, "_coarse_drift_w", 1.0)
        mats = []
        for g in range(G):
            drift = drift_bands(Jc[g], Jfd[g], avgc[g], self.axial.widths,
                                None if cond is None else cond[g])
            if w is not None:
                prev = self._drift_prev[g]
                if prev is not None and w < 1.0:
                    drift = tuple(a + w * (b - a) for a, b in zip(prev, drift))
                self._drift_prev[g] = drift
            mats.append(c.matrix(g, phic[g], self.restrict_currents(cmfd_inputs[g][1]),
                                 axial=self.axial_matrix(g, drift).data, diag=rem[g]))
        return self._solve_and_prolong(mats, phi, phic, safe, phi_h, k, tol, shift)
