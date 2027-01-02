"""Axial nodal expansion method (NEM) for 2D/1D: diffusion, SP_N and SDP_N.

The finite-difference axial solvers of the 2D/1D solver
(:mod:`garnet.axial_diffusion`, :mod:`garnet.axial_sp3`) need layers of
~1 cm on leaky cores: a two-point face current cannot carry the thermal
flux peak at a core-reflector interface across a 5 cm cell (Takeda model 1:
-2233 pcm at 5 cm against -1394 pcm at 0.25 cm). Production 2D/1D codes
(MPACT's NEM and NEM-SP3, nTRACER's SENM) solve the axial problem with a
nodal method on 5 cm planes. This module is that solver for GARNET's
independent pin (prism) columns.

Equations. Every closure is written in the diffusive U-form of
:mod:`garnet.spn` (Carreno et al., Ann. Nucl. Energy 207 (2024) 110675):
M = N + 1 pseudo-flux moments U per group and column,

    -D_i U_i'' + sum_j A_ij U_j = u_i q,     D_i = 1 / ((4i - 1) Sigma_{2i-1}),
    A = sum_m c^(m) Sigma_{2m-2},  phi0 = v . U,  c^(1) = u v^T,

with q the isotropic source *without* the axial leakage (fission, in-scatter,
minus the radial transverse leakage) and Sigma_0 = Sigma_t - Sigma_s0,gg
(within-group scattering implicit). The tables c^(m) and the Marshak vacuum
matrices g (outward -D dU/dn = g U) are GARNET's: diffusion = SP1 (M = 1),
"sp3" (M = 2, the closure of :mod:`garnet.axial_sp3` with U_2 = 3 phi2),
"sp5" (M = 3), "sdp1" (M = 2) and "sdp2" (M = 3), the simplified double-P_N
closures. Every table has c^(m) row 0 = 0 for m >= 2, so the first equation
is the scalar-flux balance and the net current is J = -D_1 U_1'.

Expansion. In each node, with xi in [-1, 1] the local coordinate,
U_i = Ubar_i + sum_n a_in P_n(xi), n = 1..4 (quartic Legendre: NEM's
order), and q quadratic, q = q_avg + q1 P1 + q2 P2. The 5 M unknowns of a
node are fixed by the weighted-residual P0, P1, P2 moments of the M
equations and the 2 M surface values of U.

Fixed-source form. The node averages are unknowns: the nodal problem is a
fixed-source problem whose source comes from the transport fluxes (fission
with the outer's k, in-scatter). The 2D/1D solver then fits the CMFD's axial
drift (D-hat, :func:`drift_bands`) to the nodal currents and the *nodal*
averages; at its fixed point nodal, transport and CMFD fluxes coincide.
(A version that imposed the transport averages and dropped the node balance
oscillated with period 2 and diverged on a 1D slab.)

The node problem is linear: its surface currents (J_i = -D_i U_i'), its
average phi0 and the first two phi0 moments are a fixed response to its
surface values and source moments. Continuity of U and of every J_i at
interfaces, plus the boundary laws (Marshak g, reflective zero current;
diffusion also an albedo), give a block-tridiagonal system per column in the
surface values (M x M blocks).

Source moments. q1, q2 of group g come from the phi0 moments of all groups
(lagged, updated group by group, Gauss-Seidel) minus the moments of the
radial transverse leakage (see :meth:`AxialNodalSolver.currents`: positive
leakage split off as an implicit pseudo-absorption, the moments fitted by a
quadratic over the node and its neighbours).

Arrays are NumPy or CuPy (``xp``): shapes ``(G, ncol, nz)`` for cell data,
faces ``(..., nz + 1)``; currents are positive in +z.
"""

from __future__ import annotations

import numpy as np

from .stencil import face_alpha, normalize_bc

from .spn import _SDPN_C, _SDPN_G, _SPN_C, _SPN_G  # noqa: E402

# closure -> (coefficient tables c^(m), Marshak matrix g, order N; M = N + 1)
CLOSURES = {
    "diffusion": (_SPN_C[0], _SPN_G[0], 0),
    "sp3": (_SPN_C[1], _SPN_G[1], 1),
    "sp5": (_SPN_C[2], _SPN_G[2], 2),
    "sdp1": (_SDPN_C[1], _SDPN_G[1], 1),
    "sdp2": (_SDPN_C[2], _SDPN_G[2], 2),
}


def _array_module(a):
    """NumPy, or CuPy for a CuPy array."""
    if isinstance(a, np.ndarray) or np.isscalar(a):
        return np
    try:
        import cupy
        return cupy.get_array_module(a)
    except ImportError:
        return np


def transverse_leakage_weights(widths):
    """``(nz, 2, 3)`` weights: the P1 and P2 Legendre moments over node i of
    the quadratic whose averages over nodes i-1, i, i+1 are given, as a
    linear combination of those three averages. End nodes use a mirrored
    ghost (same width, same value), folded into the node's own weight."""
    w = np.asarray(widths, float)
    nz = w.size
    W = np.zeros((nz, 2, 3))
    for i in range(nz):
        h = w[i]
        hm = w[i - 1] if i > 0 else h
        hp = w[i + 1] if i < nz - 1 else h
        spans = ((-0.5 * h - hm, -0.5 * h), (-0.5 * h, 0.5 * h), (0.5 * h, 0.5 * h + hp))
        # average of 1, x, x^2 over each span
        A = np.array([[1.0, 0.5 * (a + b), (a * a + a * b + b * b) / 3.0] for a, b in spans])
        Ai = np.linalg.inv(A)
        # p = c0 + c1 x + c2 x^2, x = h xi / 2: P1 coefficient c1 h/2,
        # P2 coefficient c2 h^2/4 * 2/3 (xi^2 = (2 P2 + 1)/3)
        W[i, 0] = 0.5 * h * Ai[1]
        W[i, 1] = h * h / 6.0 * Ai[2]
    W[0, :, 1] += W[0, :, 0]
    W[0, :, 0] = 0.0
    W[-1, :, 1] += W[-1, :, 2]
    W[-1, :, 2] = 0.0
    return W


def node_response(D, A, h, u, v):
    """Linear response of fixed-source NEM nodes in the U-form, any M.

    ``D``: ``S + (M,)`` diffusion coefficients D_i; ``A``: ``S + (M, M)``
    reaction matrices; ``h``: node widths (broadcast to ``S``); ``u``, ``v``:
    the source and scalar-flux weights (c^(1) = u v^T, length M). Inputs
    (last axis of the result): (U_1,L, U_1,R, ..., U_M,L, U_M,R, q_avg, q1,
    q2). Outputs (second-to-last axis): (J_1,L, J_1,R, ..., J_M,L, J_M,R,
    phi0_avg, m1, m2, Ubar_1, ..., Ubar_M), J_i = -D_i U_i' positive toward
    +xi, m1, m2 the P1, P2 Legendre moments of phi0 = v . U. Returns
    ``S + (3 M + 3, 2 M + 3)``."""
    xp = _array_module(D)
    D = xp.asarray(D, float)
    S, M = D.shape[:-1], D.shape[-1]
    h = xp.broadcast_to(xp.asarray(h, float), S)
    a = (4.0 / (h * h))[..., None]                      # (S, 1)
    nu, ni, no = 5 * M, 2 * M + 3, 3 * M + 3
    Am = xp.zeros(S + (nu, nu))
    B = xp.zeros(S + (nu, ni))
    C = xp.zeros(S + (no, nu))
    aD = a * D                                          # (S, M)
    left = xp.asarray([1.0, -3.0, 6.0, -10.0])         # (2/h)^-1 dP_n/dxi at -1
    right = xp.asarray([1.0, 3.0, 6.0, 10.0])          # ... at +1
    c = (-2.0 * D / h[..., None])                       # (S, M)
    for i in range(M):
        r, k = 5 * i, 5 * i                             # rows / unknowns of moment i
        # P0: -aD (3 a2 + 10 a4) + sum_j A_ij Ubar_j = u_i q_avg
        Am[..., r, k + 2] = -3.0 * aD[..., i]
        Am[..., r, k + 4] = -10.0 * aD[..., i]
        # P1: -15 aD a3 + sum_j A_ij a_j1 = u_i q1;  P2: -35 aD a4 + ... = u_i q2
        Am[..., r + 1, k + 3] = -15.0 * aD[..., i]
        Am[..., r + 2, k + 4] = -35.0 * aD[..., i]
        for j in range(M):
            for n in range(3):
                Am[..., r + n, 5 * j + n] += A[..., i, j]
        for n in range(3):
            B[..., r + n, 2 * M + n] = u[i]
        # surfaces: U_i(+1) = U_i,R, U_i(-1) = U_i,L
        Am[..., r + 3, k:k + 5] = xp.asarray([1.0, 1.0, 1.0, 1.0, 1.0])
        B[..., r + 3, 2 * i + 1] = 1.0
        Am[..., r + 4, k:k + 5] = xp.asarray([1.0, -1.0, 1.0, -1.0, 1.0])
        B[..., r + 4, 2 * i] = 1.0
        C[..., 2 * i, k + 1:k + 5] = c[..., i, None] * left
        C[..., 2 * i + 1, k + 1:k + 5] = c[..., i, None] * right
        for n in range(3):
            C[..., 2 * M + n, k + n] = v[i]
        C[..., 2 * M + 3 + i, k] = 1.0
    return C @ xp.linalg.solve(Am, B)


#: Nodes whose responses are computed at once: the dense systems take about 3 kB per node (SP3), the result 0.5 kB.
RESPONSE_NODES = 100_000


class AxialNodalSolver:
    """NEM axial currents of independent columns, U-form closures.

    Cell data have shape ``(G, ncol, nz)``: ``d1`` (D_1 = 1/(3 Sigma_1), the
    axial diffusion coefficient), ``sigma0`` (Sigma_t - Sigma_s0,gg),
    ``nsf``, ``chi``; ``scatter[gf][gt]`` ``(ncol, nz)`` or None for gf != gt
    (P0 transfer gf -> gt); ``widths`` scalar or ``(nz,)``; ``bc`` a face spec
    or (lower, upper) pair. ``closure``: "diffusion" (default), "sp3", "sp5",
    "sdp1" or "sdp2" (:data:`CLOSURES`); beyond diffusion it needs
    ``sigma_l`` = {l: Sigma_l} for l = 2 .. 2N + 1 (Sigma_t - Sigma_s,l, or
    Sigma_t) and supports vacuum (Marshak) and reflective ends only.

    :meth:`currents` returns the face currents of the fixed-source nodal
    problem whose sources come from given node-average fluxes; the phi0
    moments of the last call are kept as the lagged source moments of the
    next one (:attr:`moments`, ``(G, 2, ncol, nz)``; :meth:`reset`).
    :attr:`average` holds the nodal phi0 averages, :attr:`moment_average`
    the U averages ``(G, M, ncol, nz)``, :attr:`surface` the last group's
    surface U values ``(ncol, nz + 1, M)``.
    """

    def __init__(self, d1, sigma0, widths, bc="vacuum", *, nsf=None, chi=None,
                 scatter=None, closure="diffusion", sigma_l=None, xp=np):
        d1 = np.asarray(d1, float)
        if d1.ndim != 3 or not d1.size:
            raise ValueError("d1 must have shape (G, ncol, nz)")
        self.shape = d1.shape
        G, ncol, nz = self.shape
        self.G, self.ncol, self.nz = G, ncol, nz
        sigma0 = np.broadcast_to(np.asarray(sigma0, float), self.shape)
        w = np.broadcast_to(np.asarray(widths, float), (nz,)).copy()
        for name, arr in (("d1", d1), ("widths", w)):
            if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if not np.all(np.isfinite(sigma0)):
            raise ValueError("sigma0 must be finite")
        if closure not in CLOSURES:
            raise ValueError(f"closure must be one of {sorted(CLOSURES)}")
        self.closure = closure
        tables, g_end, order = CLOSURES[closure]
        self.M = M = order + 1
        c = [np.asarray(cm, float) for cm in tables]
        for cm in c[1:]:
            if np.any(cm[0] != 0.0):
                raise ValueError("closure table row 0 must be the balance equation")
        self._u, self._v = c[0][:, 0].copy(), c[0][0].copy()       # c^(1) = u v^T
        if not np.allclose(np.outer(self._u, self._v), c[0]):
            raise ValueError("c^(1) must be rank one")
        self.widths = w
        self.bc = normalize_bc(("reflective", "reflective", bc))[2]
        sig = {0: sigma0}
        for l in range(2, 2 * M):
            if sigma_l is None or l not in sigma_l:
                raise ValueError(f"closure {closure!r} needs sigma_l[{l}]")
            sig[l] = np.broadcast_to(np.asarray(sigma_l[l], float), self.shape)
            if not np.all(np.isfinite(sig[l])) or np.any(sig[l] <= 0):
                raise ValueError(f"sigma_l[{l}] must be finite and positive")
        if M > 1:
            for spec in self.bc:
                if spec not in ("vacuum", "reflective"):
                    raise ValueError(f"nodal {closure} supports 'vacuum' (Marshak) and "
                                     f"'reflective' ends, got {spec!r}")
        # U-form: D_i = 1/((4i - 1) Sigma_{2i-1}) (D_1 = d1), A_ij = sum_m c^(m)_ij Sigma_{2m-2}
        Dm = np.empty(self.shape + (M,))
        Dm[..., 0] = d1
        for i in range(1, M):
            Dm[..., i] = 1.0 / ((4 * (i + 1) - 1) * sig[2 * i + 1])
        Am = np.zeros(self.shape + (M, M))
        for m_, cm in enumerate(c):
            Am += cm * sig[2 * m_][..., None, None]
        # data on the array backend ``xp`` (NumPy, or CuPy: the per-outer
        # node responses are batched small dense solves, cheap on a GPU)
        self.xp = xp

        def dev(a):
            return None if a is None else xp.asarray(
                np.ascontiguousarray(np.broadcast_to(np.asarray(a, float), self.shape)))
        self.d1, self.sigma0, self.nsf, self.chi = dev(d1), dev(sigma0), dev(nsf), dev(chi)
        self._D, self._A = xp.asarray(Dm), xp.asarray(Am)
        self._c1 = xp.asarray(c[0])
        self.scatter = [[None if (scatter is None or scatter[gf][gt] is None)
                         else xp.asarray(np.asarray(scatter[gf][gt], float))
                         for gt in range(G)] for gf in range(G)]
        self.tl_weights = xp.asarray(transverse_leakage_weights(w))
        self._widths_dev = xp.asarray(w)
        self.moments = xp.zeros((G, 2, ncol, nz))
        self.average = xp.zeros(self.shape)
        self.moment_average = xp.zeros((G, M, ncol, nz))
        self._groups = [None] * G
        # boundary current laws: outward current = E U (M x M)
        self._ends = []
        for spec in self.bc:
            if M > 1:
                E = np.asarray(g_end, float) if spec == "vacuum" else np.zeros((M, M))
            else:
                alpha = face_alpha(spec)
                if not np.isfinite(alpha):
                    raise ValueError("nodal diffusion does not support zero-flux ends")
                E = np.array([[alpha]])
            self._ends.append(xp.asarray(E))

    def reset(self):
        """Forget the lagged source moments."""
        self.moments[:] = 0.0

    # ---- per-group setup ------------------------------------------------------
    def _group(self, g, absorption=None):
        """Node responses and the block-LU factors of the surface system of
        group g: cached when they depend on the data only; rebuilt when an
        extra ``absorption`` (the implicit transverse leakage, ``(ncol, nz)``)
        is added to Sig0."""
        xp = self.xp
        if absorption is None and self._groups[g] is not None:
            return self._groups[g]
        m, nz = self.M, self.nz
        A = self._A[g]
        if absorption is not None:
            # the implicit leakage adds to Sigma_0: A += c^(1) absorption
            A = A + self._c1 * absorption[..., None, None]
        step = max(1, RESPONSE_NODES // nz)                  # columns at a time
        R = xp.empty((self.ncol, nz, 3 * m + 3, 2 * m + 3))
        for c0 in range(0, self.ncol, step):
            part = slice(c0, c0 + step)
            R[part] = node_response(self._D[g][part], A[part], self._widths_dev, self._u, self._v)
        iL = [2 * i for i in range(m)]
        iR = [2 * i + 1 for i in range(m)]
        RLL = R[..., iL, :][..., iL]
        RLR = R[..., iL, :][..., iR]
        RRL = R[..., iR, :][..., iL]
        RRR = R[..., iR, :][..., iR]
        ncol = self.ncol
        # block tridiagonal over faces f = 0..nz: L_f s_{f-1} + D_f s_f + U_f s_{f+1} = r_f
        D = xp.empty((nz + 1, ncol, m, m))
        L = xp.zeros((nz + 1, ncol, m, m))
        U = xp.zeros((nz + 1, ncol, m, m))
        D[0] = RLL[:, 0] + self._ends[0]
        U[0] = RLR[:, 0]
        for f in range(1, nz):
            L[f] = RRL[:, f - 1]
            D[f] = RRR[:, f - 1] - RLL[:, f]
            U[f] = -RLR[:, f]
        L[nz] = RRL[:, nz - 1]
        D[nz] = RRR[:, nz - 1] - self._ends[1]
        # block LU: D'_f = D_f - L_f D'^-1_{f-1} U_{f-1}
        Dinv = xp.empty_like(D)
        Dinv[0] = xp.linalg.inv(D[0])
        for f in range(1, nz + 1):
            Dinv[f] = xp.linalg.inv(D[f] - L[f] @ Dinv[f - 1] @ U[f - 1])
        out = dict(R=R, L=L, U=U, Dinv=Dinv, iL=iL, iR=iR)
        if absorption is None:
            self._groups[g] = out
        return out

    # ---- sources --------------------------------------------------------------
    def transverse_moments(self, tl):
        """P1, P2 moments ``(2, ..., nz)`` of the quadratic transverse
        leakage fitted to the node averages ``tl`` ``(..., nz)``."""
        xp = self.xp
        tl = xp.asarray(tl, float)
        W = self.tl_weights                                   # (nz, 2, 3)
        lo = xp.zeros_like(tl)
        hi = xp.zeros_like(tl)
        lo[..., 1:] = tl[..., :-1]
        hi[..., :-1] = tl[..., 1:]
        return xp.stack([W[:, l, 0] * lo + W[:, l, 1] * tl + W[:, l, 2] * hi
                         for l in range(2)])

    def _source(self, g, phi0, k, tl, tl_mom):
        """(q_avg, q1, q2) of group g: the node averages from the given
        fluxes ``phi0`` (all groups), the P1, P2 moments from the latest
        nodal phi0 moments; minus the transverse leakage."""
        xp = self.xp
        q = xp.zeros((3, self.ncol, self.nz))
        if tl is not None:
            q[0] -= tl[g]
            if isinstance(tl_mom, tuple):
                full, lam = tl_mom
                q[1:] -= full[:, g] - lam[g][None] * self.moments[g]
            else:
                q[1:] -= tl_mom[:, g]
        mom = self.moments
        if self.nsf is not None and self.chi is not None and xp.any(self.chi[g]):
            q[0] += self.chi[g] * xp.einsum("gcz,gcz->cz", self.nsf, phi0) / k
            q[1:] += self.chi[g][None] * xp.einsum("gcz,glcz->lcz", self.nsf, mom) / k
        for gf in range(self.G):
            s = self.scatter[gf][g]
            if gf != g and s is not None:
                q[0] += s * phi0[gf]
                q[1:] += s[None] * mom[gf]
        return q

    # ---- solve ----------------------------------------------------------------
    def solve_group(self, g, q, absorption=None):
        """Fixed-source nodal solve of group g for the source ``q`` =
        (q_avg, q1, q2) ``(3, ncol, nz)`` (within-group scattering implicit).
        Updates :attr:`average` [g], :attr:`moments` [g] and
        :attr:`moment_average` [g]; returns the net face currents
        J = -D_1 U_1' ``(ncol, nz + 1)``. ``absorption``: extra removal
        ``(ncol, nz)`` (implicit transverse leakage)."""
        xp = self.xp
        c = absorption if isinstance(absorption, dict) else self._group(g, absorption)
        m, nz = self.M, self.nz
        R, L, U, Dinv, iL, iR = c["R"], c["L"], c["U"], c["Dinv"], c["iL"], c["iR"]
        ext = xp.moveaxis(xp.asarray(q, float), 0, -1)            # (ncol, nz, 3)
        const = xp.einsum("cznk,czk->czn", R[..., 2 * m:], ext)  # (ncol, nz, no)
        cL, cR = const[..., iL], const[..., iR]                  # (ncol, nz, m)
        r = xp.empty((nz + 1, self.ncol, m))
        r[0] = -cL[:, 0]
        for f in range(1, nz):
            r[f] = cL[:, f] - cR[:, f - 1]
        r[nz] = -cR[:, nz - 1]
        # forward elimination, back substitution
        y = xp.empty_like(r)
        y[0] = r[0]
        for f in range(1, nz + 1):
            y[f] = r[f] - xp.einsum("cij,cj->ci", L[f] @ Dinv[f - 1], y[f - 1])
        s = xp.empty_like(r)
        s[nz] = xp.einsum("cij,cj->ci", Dinv[nz], y[nz])
        for f in range(nz - 1, -1, -1):
            s[f] = xp.einsum("cij,cj->ci", Dinv[f],
                             y[f] - xp.einsum("cij,cj->ci", U[f], s[f + 1]))
        s = xp.moveaxis(s, 0, 1)                                  # (ncol, nz+1, m)
        surf = xp.empty((self.ncol, nz, 2 * m))
        # input order: (U_1,L, U_1,R, ..., U_M,L, U_M,R)
        for j in range(m):
            surf[..., 2 * j] = s[:, :-1, j]
            surf[..., 2 * j + 1] = s[:, 1:, j]
        out = xp.einsum("cznk,czk->czn", R[..., :2 * m], surf) + const
        o = 2 * m
        self.average[g] = out[..., o]
        self.moments[g, 0] = out[..., o + 1]
        self.moments[g, 1] = out[..., o + 2]
        self.moment_average[g] = xp.moveaxis(out[..., o + 3:o + 3 + m], -1, 0)
        J = xp.empty((self.ncol, nz + 1))
        J[:, :-1] = out[..., 0]
        J[:, -1] = out[:, -1, 1]
        self.surface = s
        return J

    def currents(self, phi0, k=1.0, transverse_leakage=None, sweeps=1, split=True,
                 tl_shape="quadratic"):
        """Net axial face currents ``(G, ncol, nz + 1)`` of the fixed-source
        nodal problem whose node-average sources come from the fluxes
        ``phi0`` ``(G, ncol, nz)`` (fission with eigenvalue ``k``, in-scatter)
        minus the node-average radial transverse leakage per unit volume
        ``(G, ncol, nz)`` (None: zero). The source moments use the nodal phi0
        moments, updated group by group; ``sweeps`` passes over the groups.
        The nodal node averages are left in :attr:`average`; at a 2D/1D
        fixed point they equal ``phi0``.

        ``split`` (default): transverse-leakage splitting. A positive node
        leakage TL acts as the pseudo-absorption TL / phi0 (implicit, its
        shape in the node that of the flux), a negative one stays an
        explicit source with the quadratic shape. Subtracting a large
        positive TL explicitly leaves a small or negative net source, and the
        fixed-source solve turns any inconsistency of the iterate into
        negative fluxes (a 4 x 4-pin core with vacuum sides, k = 0.035:
        node averages of -2.5 after one outer). ``split=False``: all of TL
        explicit, quadratic (classic NEM).

        ``tl_shape`` (split only): "quadratic" (default, classic NEM and
        MPACT) adds to the implicit TL / phi0 * phi an explicit, lagged
        moment correction -- quadratic-fit moments minus TL / phi0 times the
        nodal phi0 moments -- so that at convergence the leakage has the
        quadratic shape fitted to the node and its neighbours. "flux" keeps
        the shape of the flux (exact for a separable flux in an axially
        uniform region). Takeda model 1 (2D/1D, n = 10, 5 cm planes):
        quadratic within 2 pcm of the axially converged k, flux shape
        +50 pcm. On an extremely leaky small core (k = 0.30, one 5 cm
        reflector node at each end) the quadratic fit across the
        core/reflector interfaces overshoots instead: +194e-5 in k at 5 cm
        against -13e-5 for the flux shape (both ~1e-5 at 1.25 cm)."""
        xp = self.xp
        phi0 = xp.asarray(phi0, float)
        if phi0.shape != self.shape:
            raise ValueError(f"phi0 must have shape {self.shape}")
        tl = tl_mom = None
        absorption = [None] * self.G
        if transverse_leakage is not None:
            tl = xp.broadcast_to(xp.asarray(transverse_leakage, float), self.shape)
            if tl_shape not in ("quadratic", "flux"):
                raise ValueError("tl_shape must be 'quadratic' or 'flux'")
            full_mom = self.transverse_moments(tl)
            if split:
                lam = xp.where((tl > 0.0) & (phi0 > 0.0),
                               tl / xp.where(phi0 > 0.0, phi0, 1.0), 0.0)
                tl = tl - lam * phi0
                absorption = list(lam)
            tl_mom = self.transverse_moments(tl)
            if split and tl_shape == "quadratic":
                tl_mom = (full_mom, lam)      # corrected per sweep (lagged moments)
        # several sweeps use the responses again: kept for all groups where they fit, else built again for
        # every sweep (2D/1D of 11 groups: a quarter of the memory of a solve)
        sweeps, kept = max(1, int(sweeps)), {}
        J = xp.empty((self.G, self.ncol, self.nz + 1))
        for _ in range(sweeps):
            for g in range(self.G):
                factors = kept.get(g)
                if factors is None and absorption[g] is not None:
                    factors = self._group(g, absorption[g])
                    if sweeps > 1 and self._keeps(factors):
                        kept[g] = factors
                J[g] = self.solve_group(g, self._source(g, phi0, k, tl, tl_mom), factors)
                factors = None                               # before the next group's are built
        self.last_currents = J
        return J

    #: share of the free memory of a GPU that the responses of all groups may take
    KEPT_SHARE = 0.3

    def _keeps(self, factors):
        """Whether one more group's responses may stay for the next sweep."""
        if self.xp is np:
            return True
        size = sum(a.nbytes for a in factors.values() if hasattr(a, "nbytes"))
        pool = self.xp.get_default_memory_pool()
        return size * self.G < self.KEPT_SHARE * (self.xp.cuda.Device().mem_info[0] + pool.free_bytes())

    def leakage(self, J):
        """Axial leakage per unit volume from face currents ``(..., nz+1)``."""
        xp = self.xp
        return (J[..., 1:] - J[..., :-1]) / (self._widths_dev if _array_module(J) is not np else self.widths)


def drift_bands(J_target, J_fd, phi, widths, conductance=None, tiny=1e-300):
    """Axial drift (D-hat) bands with which a two-point operator whose face
    currents are ``J_fd`` reproduces ``J_target`` for the flux ``phi``
    ``(ncol, nz)`` (currents ``(ncol, nz+1)``, positive in +z):

        J_face = J_fd + Dhat (phi_below + phi_above),   J_end = J_fd + Dhat phi_cell.

    Returns (diag, lower, upper) per-column arrays added to the leakage
    operator's three bands (lower[:, i] couples row i+1 to column i).

    ``conductance``: the interior face conductances D~ of the two-point
    operator, ``(ncol, nz-1)`` (J_fd = D~ (phi_below - phi_above)). When
    given, faces with |Dhat| > D~ -- where the combined coupling
    J = (D~ + Dhat) phi_below - (D~ - Dhat) phi_above has a positive
    off-diagonal -- are replaced by the one-sided form with the same current,
    J = (J / phi_below) phi_below for J > 0, J = -(-J / phi_above) phi_above
    for J < 0, so the operator keeps nonpositive off-diagonals (M-matrix).

    A face whose two fluxes sum to <= 0, or an end whose cell flux is <= 0
    (diamond difference in coarse reflector cells), has no such Dhat and keeps
    the two-point current. Until 2026-12-28 the sum was clipped to ``tiny``:
    Dhat = 1e295, and the next outer iteration overflowed."""
    def per(current, flux):
        return np.divide(current, flux, out=np.zeros_like(flux), where=flux > tiny)
    f = np.asarray(phi, float)
    dJ = np.asarray(J_target, float) - np.asarray(J_fd, float)
    w = np.asarray(widths, float)
    diag = np.zeros_like(f)
    lower = np.zeros((f.shape[0], f.shape[1] - 1))
    upper = np.zeros_like(lower)
    if f.shape[1] > 1:
        dh = per(dJ[:, 1:-1], f[:, :-1] + f[:, 1:])
        # face i+1/2 current leaves cell i (+) and enters cell i+1 (-):
        # coefficients of phi_below (a) and phi_above (-b) in J, as changes
        # to the two-point operator's
        a, b = dh, -dh
        if conductance is not None:
            c = np.asarray(conductance, float)
            J = np.asarray(J_target, float)[:, 1:-1]
            up = (dh > c) & (f[:, :-1] > tiny)
            down = (dh < -c) & (f[:, 1:] > tiny)
            # one-sided: J = A phi_below (up) or J = -B phi_above (down)
            a = np.where(up, per(J, f[:, :-1]) - c,
                         np.where(down, -c, a))
            b = np.where(up, -c, np.where(down, per(-J, f[:, 1:]) - c, b))
        diag[:, :-1] += a / w[:-1]
        upper -= b / w[:-1]
        diag[:, 1:] += b / w[1:]
        lower -= a / w[1:]
    diag[:, 0] -= per(dJ[:, 0], f[:, 0]) / w[0]
    diag[:, -1] += per(dJ[:, -1], f[:, -1]) / w[-1]
    return diag, lower, upper
