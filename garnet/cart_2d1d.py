"""2D/1D transport on Cartesian (x, y) planes.

:class:`CartSN2D1DSolver` is :class:`garnet.sn_2d1d.TriSN2D1DSolver` on a
Cartesian grid: the same outer iteration (implicit axial coupling in each
group's Krylov solve with a 3D-diffusion DSA preconditioner, Wielandt 3D CMFD,
FD or nodal axial solvers with every closure), with the planes swept by the
diamond-difference S_N of :mod:`garnet.sn` instead of the triangular one.

Rectangular geometries -- LWR pin lattices, the Takeda benchmarks -- are
represented exactly on a Cartesian mesh, where the triangular mesh needs
area-blended cells along every x interface and zigzag outer faces (first-order
convergence of region fluxes on Takeda). The planes are independent in 2D/1D,
so :class:`CartesianPlanes` batches them: on NumPy every anti-diagonal of the
wavefront is one array update over (4 quadrants) x (M/4 directions) x (all
planes) x (diagonal cells); on CuPy a sweep of all planes is one launch of
garnet.sn's fused wavefront kernel (a block per ordinate and plane, cs-2),
steady and transient alike (``CartesianPlanes.WAVEFRONT_ENGINE``).

Layout: cell (i, j, k) of the (nx, ny, nz) grid is flat index
k nx ny + i ny + j (plane-major, no separator cells). Radial boundaries are
vacuum, or reflective on at most one side per axis (``radial_bc``: a symmetry
quarter, e.g. Takeda's x = 0 and y = 0 planes; the sweep then runs in stages,
see :class:`CartesianPlanes`); scattering isotropic (P0); the axial coupling
implicit.
"""

from __future__ import annotations

import types

import numpy as np
import scipy.sparse as sp

from ._cmfd_2d1d import cartesian_families   # moved there (2026-12-27)
from .backend import asnumpy, get_backend
from .grid import Grid
from .sn import (_QUADS, _wavefront_launch, _wavefront_ordinate_sum, diffusion_matrix,
                 quadrature_2d)
from .sn_2d1d import TriSN2D1DSolver, _lattice_blocks
from .solver import Fields
from .tri_sn import TriSNTransportSolver


# The pre-cs-2 one-launch GPU sweep (WAVEFRONT_ENGINE "atomic", the GPU
# default until 2026-12-27; GARNET_FUSED=0 keeps it): phi and the currents
# accumulated by atomicAdd (order not deterministic), FMA contraction allowed.
# The default is now garnet.sn's cart_wavefront_sweep with a plane dimension:
# one kernel for the single-plane and the 2D/1D sweeps, deterministic sums,
# psi bit-identical to the NumPy sweep, and a per-ordinate source and the
# angular flux for the transient, whose sweep was the batched one (~30-40
# launches per anti-diagonal) on the GPU until then.
_CART_KERNEL = r"""
extern "C" __global__ void cart_sweep(
    const double* __restrict__ q, const double* __restrict__ st,
    const double* __restrict__ ab, const double* __restrict__ wq,
    const int* __restrict__ fwd, const int nx, const int ny,
    double* phi, double* Jx, double* Jy, const int currents)
{
    /* block = (direction m, plane k); diamond difference, vacuum sides */
    extern __shared__ double edge[];
    double* xe = edge;            /* x-edge flux entering row j (swept coords) */
    double* ye = edge + ny;       /* y-edge flux entering column i */
    const int m = blockIdx.x, k = blockIdx.y;
    for (int t = threadIdx.x; t < nx + ny; t += blockDim.x) edge[t] = 0.0;
    __syncthreads();
    const double a = ab[2 * m], b = ab[2 * m + 1];
    const double w = wq[3 * m], wmu = wq[3 * m + 1], weta = wq[3 * m + 2];
    const int fx = fwd[2 * m], fy = fwd[2 * m + 1];
    const long plane = (long)k * nx * ny;
    for (int d = 0; d < nx + ny - 1; ++d) {
        const int imin = d - ny + 1 > 0 ? d - ny + 1 : 0;
        const int imax = d < nx - 1 ? d : nx - 1;
        for (int i = imin + threadIdx.x; i <= imax; i += blockDim.x) {
            const int j = d - i;
            const int I = fx ? i : nx - 1 - i;
            const int J = fy ? j : ny - 1 - j;
            const long c = plane + (long)I * ny + J;
            const double xin = xe[j], yin = ye[i];
            const double psi = (q[c] + a * xin + b * yin) / (st[c] + a + b);
            const double xo = 2.0 * psi - xin, yo = 2.0 * psi - yin;
            xe[j] = xo;
            ye[i] = yo;
            atomicAdd(&phi[c], w * psi);
            if (currents) {
                const int fi = fx ? I + 1 : I, fj = fy ? J + 1 : J;
                atomicAdd(&Jx[((long)k * (nx + 1) + fi) * ny + J], wmu * xo);
                atomicAdd(&Jy[((long)k * nx + I) * (ny + 1) + fj], weta * yo);
            }
        }
        __syncthreads();
    }
}
"""


def _radial_reflection(bc):
    """{"x0", "x1", "y0", "y1": reflective?} of a radial face spec: "vacuum",
    or ((x_lo, x_hi), (y_lo, y_hi)) of "vacuum" / "reflective" (garnet.sn's
    form; a third, axial entry is ignored). At most one reflective side per
    axis: the staged sweep needs every ordinate's chain of reflections to
    start at a vacuum side (two facing mirrors would need a boundary-flux
    iteration)."""
    from .stencil import normalize_bc
    if not isinstance(bc, (str, int, float)) and len(list(bc)) == 2:
        bc = tuple(bc) + ("vacuum",)
    faces = normalize_bc(bc)[:2]
    flat = faces[0] + faces[1]
    for spec in flat:
        if spec not in ("vacuum", "reflective"):
            raise ValueError(f"radial_bc faces must be 'vacuum' or 'reflective', got {spec!r}")
    refl = {f: spec == "reflective" for f, spec in zip(("x0", "x1", "y0", "y1"), flat)}
    for ax in "xy":
        if refl[ax + "0"] and refl[ax + "1"]:
            raise ValueError(f"radial_bc: both {ax} sides reflective is not supported "
                             "(one reflective side per axis)")
    return refl


class CartesianPlanes:
    """The planar transport solver of :class:`CartSN2D1DSolver`: nz
    independent (nx, ny) planes, isotropic sources, vacuum sides, diamond
    differencing, swept together.

    ``radial_bc`` may make one side per axis reflective (a symmetry quarter).
    The ordinates are then sorted by stage -- the number of reflective sides
    an ordinate enters through (0, 1 or 2) -- and the sweep runs stage by
    stage: before a stage, the incoming edge flux of each ordinate on a
    reflective side is the exit flux of its mirror (mu -> -mu on x, eta ->
    -eta on y), swept in an earlier stage. That is the exact reflection, not
    a lagged boundary iteration, so the sweep stays a linear operator of the
    source (as the 2D/1D Krylov solve needs). Reflective sides carry no CMFD
    current (:func:`cartesian_families`) and are reflective in the planar
    DSA. The batched and fused engines support it, the 2D/1D transient's
    sweeps (per-ordinate source, angular flux) included; the atomic kernel
    does not ("auto" falls back to the batched sweep). Exposes the interface the 2D/1D solver uses
    of a planar solver (sweeps, current sweeps as CMFD face families, the
    planar DSA operator, diffusion and CMFD solver factories, cross-section
    fields on the flat layout)."""

    engine = "levels"           # device-resident sweeps (NumPy or CuPy)
    _aniso = False
    #: GPU sweep engine (cs-2): "auto" -- on CuPy (``fused`` not False) the
    #: fused wavefront kernel of garnet.sn when garnet.kernels fusion is on
    #: (``GARNET_FUSED``), else the atomic kernel above (the old default);
    #: the batched NumPy/CuPy wavefront on NumPy or with ``fused=False``
    #: (``sweep="wavefront"``). "batched", "fused" (on NumPy the kernel's
    #: Python transcription; slow, for tests) and "atomic" (CuPy only) force
    #: one. The 2D/1D transient sweeps with the fused kernel when this
    #: resolves to "fused", else with the batched wavefront, as before.
    WAVEFRONT_ENGINE = "auto"

    def __init__(self, shape, hx, hy, st, ss_self, nsf, chi, scatter, *, n_polar=3,
                 n_azi=12, device="auto", acceleration="dsa", max_inner=800,
                 cmfd_solver="lu", dsa_rtol=1e-4, dsa_maxiter=100, fused=None,
                 radial_bc="vacuum", dsa_solver="auto"):
        nx, ny, nz = shape
        self.nx, self.ny, self.nz = nx, ny, nz
        self.hx, self.hy = float(hx), float(hy)
        self.N = nx * ny * nz
        self.xp = xp = get_backend(device)
        self.G = st.shape[0]
        self.st, self.ss_self, self.nsf, self.chi = st, ss_self, nsf, chi   # (G, nz, nx, ny)
        self.scatter = scatter
        self._act_flat = np.ones(self.N, bool)
        self.acceleration, self.max_inner = acceleration, int(max_inner)
        self.cmfd_solver = cmfd_solver
        self.dsa_rtol, self.dsa_maxiter = dsa_rtol, dsa_maxiter
        self.dsa_solver = dsa_solver
        self._refl = _radial_reflection(radial_bc)
        self.reflective = any(self._refl.values())
        self.radial_bc = ((("reflective" if self._refl["x0"] else "vacuum"),
                           ("reflective" if self._refl["x1"] else "vacuum")),
                          (("reflective" if self._refl["y0"] else "vacuum"),
                           ("reflective" if self._refl["y1"] else "vacuum")))
        self.mu, self.eta, self.w = quadrature_2d(n_polar, n_azi)
        if self.reflective:
            # stage = reflective sides entered; ordinates sorted by stage so
            # that each stage is one contiguous range (one fused launch)
            stage = self._stage(self.mu > 0.0, self.eta > 0.0)
            order = np.argsort(stage, kind="stable")
            self.mu, self.eta, self.w = self.mu[order], self.eta[order], self.w[order]
        self.M = self.mu.size
        if self.M % 4:
            raise ValueError("the quadrature needs M/4 directions per quadrant")
        fx, fy = self.mu > 0.0, self.eta > 0.0
        self._qsel = [np.where((fx == a) & (fy == b))[0] for a, b in _QUADS]
        if any(s.size != self.M // 4 for s in self._qsel):
            raise ValueError("the quadrature is not quadrant-symmetric")
        if self.reflective:
            self._setup_stages(fx, fy)

        def per_quad(v):
            return xp.asarray(np.stack([v[s] for s in self._qsel])[:, :, None, None])
        self._aq = per_quad(2.0 * np.abs(self.mu) / self.hx)    # (4, Mq, 1, 1)
        self._bq = per_quad(2.0 * np.abs(self.eta) / self.hy)
        self._wq = per_quad(self.w)
        self._wmuq = per_quad(self.w * self.mu)
        self._wetaq = per_quad(self.w * self.eta)
        # wavefront tables, as garnet.sn (swept coordinates march +x, +y)
        self._diags = []
        for d in range(nx + ny - 1):
            isw = np.arange(max(0, d - ny + 1), min(d, nx - 1) + 1)
            jsw = d - isw
            fph = np.stack([(isw if a else nx - 1 - isw) * ny + (jsw if b else ny - 1 - jsw)
                            for a, b in _QUADS])
            self._diags.append((xp.asarray(isw), xp.asarray(jsw), xp.asarray(isw * ny + jsw),
                                xp.asarray(fph)))
        self._st_dev = [xp.asarray(st[g].reshape(nz, nx * ny)) for g in range(self.G)]
        self._sweep_count = 0
        # one-launch CUDA sweep (default on the GPU; WAVEFRONT_ENGINE): a
        # block per (direction, plane) walking the anti-diagonals with a
        # barrier between them; the vectorized wavefront stays the CPU path
        self.fused = (xp is not np) if fused is None else bool(fused)
        if self.fused and xp is np:
            raise ValueError("the fused Cartesian sweep needs CuPy (device='gpu')")
        self._kernel = None                   # the atomic kernel, compiled on first use
        # the fused kernel's per-ordinate constants (ordinate order), on the
        # backend once: a sweep then moves nothing between host and device
        self._f_a = xp.asarray(2.0 * np.abs(self.mu) / self.hx)
        self._f_b = xp.asarray(2.0 * np.abs(self.eta) / self.hy)
        self._f_fx, self._f_fy = xp.asarray(fx.astype(np.int32)), xp.asarray(fy.astype(np.int32))
        self._f_w = xp.asarray(self.w)
        self._f_wmu, self._f_weta = xp.asarray(self.w * self.mu), xp.asarray(self.w * self.eta)
        self.families = cartesian_families(nx, ny, nz, self.hx, self.hy, reflective=self._refl)
        self._host_cmfd = None

    # ---- reflective sides: the staged sweep ----------------------------------------
    def _stage(self, fx, fy):
        """Number of reflective sides that ordinates of direction signs (fx,
        fy) enter through (+x enters at x0, -x at x1; same in y)."""
        r = self._refl
        fx, fy = np.asarray(fx, bool), np.asarray(fy, bool)
        return (np.where(fx, r["x0"], r["x1"]).astype(int)
                + np.where(fy, r["y0"], r["y1"]).astype(int))

    def _setup_stages(self, fx, fy):
        """Stage tables of both engines. Fused (ordinate order): per stage
        (s0, s1, tx, sx, ty, sy): the ordinate range and the targets t /
        mirror sources s of the reflected incoming x and y edges. Batched
        (quadrant layout of ``_qsel``): per stage the quadrants and, per
        reflected side, (quadrant, mirror quadrant, mirror positions)."""
        from .ldfe import mirror_maps
        xp = self.xp
        xmir, ymir = mirror_maps(self.mu, self.eta)
        stage = self._stage(fx, fy)
        if np.any(np.diff(stage) < 0):
            raise AssertionError("ordinates not sorted by stage")
        refl_x = np.where(fx, self._refl["x0"], self._refl["x1"])
        refl_y = np.where(fy, self._refl["y0"], self._refl["y1"])
        self._f_stages = []
        for s in np.unique(stage):
            m = np.flatnonzero(stage == s)
            tx, ty = m[refl_x[m]], m[refl_y[m]]
            self._f_stages.append((
                int(m[0]), int(m[-1]) + 1,
                xp.asarray(tx) if tx.size else None, xp.asarray(xmir[tx]) if tx.size else None,
                xp.asarray(ty) if ty.size else None, xp.asarray(ymir[ty]) if ty.size else None))
        qstage = [int(self._stage(a, b)) for a, b in _QUADS]
        where = {}                       # ordinate -> (quadrant, position)
        for q, sel in enumerate(self._qsel):
            for pos, m in enumerate(sel):
                where[int(m)] = (q, pos)
        self._q_stages = []
        for s in sorted(set(qstage)):
            quads = [q for q in range(4) if qstage[q] == s]
            xin, yin = [], []
            for q in quads:
                sel = self._qsel[q]
                if refl_x[sel[0]]:
                    src = [where[int(xmir[m])] for m in sel]
                    xin.append((q, src[0][0], xp.asarray([p for _, p in src])))
                if refl_y[sel[0]]:
                    src = [where[int(ymir[m])] for m in sel]
                    yin.append((q, src[0][0], xp.asarray([p for _, p in src])))
            self._q_stages.append((quads, xin, yin))

    # ---- sweeps ------------------------------------------------------------------
    def _wavefront_engine(self):
        """The sweep engine this call takes: "batched", "fused" or "atomic"
        (``WAVEFRONT_ENGINE``)."""
        engine = self.WAVEFRONT_ENGINE
        if engine == "auto":
            if not self.fused:
                return "batched"
            from .kernels import use_fused
            if use_fused(self.xp):
                return "fused"
            return "batched" if self.reflective else "atomic"
        if engine not in ("batched", "fused", "atomic"):
            raise ValueError("WAVEFRONT_ENGINE must be 'auto', 'batched', 'fused' or 'atomic'")
        if engine == "atomic" and self.xp is np:
            raise ValueError("the atomic Cartesian sweep needs CuPy (device='gpu')")
        if engine == "atomic" and self.reflective:
            raise ValueError("the atomic Cartesian sweep has vacuum sides only")
        return engine

    def _sweep_planes(self, g, q, currents=False):
        """Diamond-difference sweep of the isotropic source ``q`` (N,) in all
        planes, vacuum sides. Returns phi (N,) and, with ``currents``, the
        net face currents Jx (nz, nx+1, ny), Jy (nz, nx, ny+1) (+x, +y)."""
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        self._sweep_count += 1
        engine = self._wavefront_engine()
        if engine == "fused":
            phi, J, _ = self._sweep_wavefront_fused(g, q, currents)
            return (phi, J) if currents else phi
        if engine == "atomic":
            return self._sweep_atomic(g, q, currents)
        Mq = self.M // 4
        src = xp.asarray(q).reshape(nz, nx * ny)
        stg = self._st_dev[g]
        phi_sw = xp.zeros((4, nz, nx * ny))
        xe = xp.zeros((4, Mq, nz, ny))           # x-edge flux entering each row
        ye = xp.zeros((4, Mq, nz, nx))
        jx = jy = None
        if currents:
            jx = xp.zeros((4, nz, nx + 1, ny))
            jy = xp.zeros((4, nz, nx, ny + 1))
        if not self.reflective:
            self._batched_pass(src, stg, slice(None), phi_sw, xe, ye, jx, jy)
        else:
            self._staged_pass(src, stg, phi_sw, xe, ye, jx, jy)
        phi = xp.zeros((nz, nx, ny))
        pq = phi_sw.reshape(4, nz, nx, ny)
        if currents:
            Jx = xp.zeros((nz, nx + 1, ny))
            Jy = xp.zeros((nz, nx, ny + 1))
        for qd, (fx, fy) in enumerate(_QUADS):
            sx, sy = (1 if fx else -1), (1 if fy else -1)
            phi = phi + pq[qd][:, ::sx, ::sy]
            if currents:
                Jx = Jx + jx[qd][:, ::sx, ::sy]
                Jy = Jy + jy[qd][:, ::sx, ::sy]
        if currents:
            return phi.reshape(-1), (Jx, Jy)
        return phi.reshape(-1)

    def _staged_pass(self, src, stg, phi_sw, xe, ye, jx, jy, qa=None, psi_sw=None):
        """The batched wavefront with reflective sides: stage by stage (the
        class docstring), each stage's incoming reflected edges the exit
        flux of the mirror ordinates of an earlier stage. Arrays in the
        quadrant layout of :meth:`_batched_pass` (all four quadrants),
        updated in place; ``qa`` (4, Mq or 1, nz, nx ny) a per-ordinate
        source and ``psi_sw`` (4, Mq, nz, nx ny) the angular flux out, both
        in swept coordinates, or None (the 2D/1D transient's sweep)."""
        currents = jx is not None
        for quads, xin, yin in self._q_stages:
            for qd, qsrc, pos in xin:        # exit flux of the mirror ordinates
                xe[qd] = xe[qsrc][pos]
            for qd, qsrc, pos in yin:
                ye[qd] = ye[qsrc][pos]
            sub = (phi_sw[quads], xe[quads], ye[quads],
                   None if jx is None else jx[quads], None if jy is None else jy[quads])
            if currents:                     # incoming boundary faces
                sub[3][:, :, 0, :] = (self._wmuq[quads] * sub[1]).sum(axis=1)
                sub[4][:, :, :, 0] = (self._wetaq[quads] * sub[2]).sum(axis=1)
            psub = None if psi_sw is None else psi_sw[quads]
            self._batched_pass(src, stg, quads, *sub,
                               qa=None if qa is None else qa[quads], psi_sw=psub)
            phi_sw[quads], xe[quads], ye[quads] = sub[:3]
            if currents:
                jx[quads], jy[quads] = sub[3], sub[4]
            if psi_sw is not None:
                psi_sw[quads] = psub

    def sweep_currents_ang(self, g, q, q_ang):
        """The 2D/1D transient's sweep for the step CMFD: the isotropic source
        ``q`` (N,) plus the per-ordinate ``q_ang`` (the layout of the engine's
        transient sweep). Returns the scalar flux (N,) and the outward net
        currents per face family, as :meth:`_sweep_currents`."""
        if self._wavefront_engine() == "fused":
            self._sweep_count += 1
            phi, (Jx, Jy), _ = self._sweep_wavefront_fused(g, q, True, q_ang=q_ang)
        else:
            phi, _, (Jx, Jy) = self._sweep_batched_ang(g, q, q_ang, False, currents=True)
        return phi, [Jx[:, 1:, :], -Jx[:, :-1, :], Jy[:, :, 1:], -Jy[:, :, :-1]]

    def _sweep_batched_ang(self, g, q, q_ang=None, want_psi=True, currents=False):
        """The 2D/1D transient's batched sweep with reflective sides
        (garnet.sn2d1d_stepper._cartesian_sweep, which keeps its own vacuum
        loop): the isotropic source ``q`` (N,) plus the per-ordinate
        ``q_ang`` in the swept layout (4, M/4 or 1, nz, nx ny); returns
        (phi (N,), psi (4, M/4, nz, nx ny) in swept coordinates or None), with
        ``currents`` also the net face currents (Jx, Jy) (either kind of side)."""
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        self._sweep_count += 1
        Mq = self.M // 4
        src = xp.asarray(q).reshape(nz, nx * ny)
        phi_sw = xp.zeros((4, nz, nx * ny))
        psi_sw = xp.empty((4, Mq, nz, nx * ny)) if want_psi else None
        xe = xp.zeros((4, Mq, nz, ny))
        ye = xp.zeros((4, Mq, nz, nx))
        jx = xp.zeros((4, nz, nx + 1, ny)) if currents else None
        jy = xp.zeros((4, nz, nx, ny + 1)) if currents else None
        if self.reflective:
            self._staged_pass(src, self._st_dev[g], phi_sw, xe, ye, jx, jy,
                              qa=q_ang, psi_sw=psi_sw)
        else:
            self._batched_pass(src, self._st_dev[g], slice(None), phi_sw, xe, ye, jx, jy,
                               qa=q_ang, psi_sw=psi_sw)

        def total(per_quadrant):
            return sum(per_quadrant[qd][:, ::(1 if fx else -1), ::(1 if fy else -1)]
                       for qd, (fx, fy) in enumerate(_QUADS))
        phi = total(phi_sw.reshape(4, nz, nx, ny)).reshape(-1)
        return (phi, psi_sw, (total(jx), total(jy))) if currents else (phi, psi_sw)

    def _batched_pass(self, src, stg, quads, phi_sw, xe, ye, jx, jy, qa=None, psi_sw=None):
        """The batched wavefront over the quadrants ``quads`` (slice or index
        list into ``_QUADS`` order) of the arrays given (theirs only: phi_sw
        (nq, nz, nx ny), xe (nq, Mq, nz, ny), ye, and jx, jy or None),
        updated in place; xe and ye enter with the incoming edge fluxes.
        ``qa`` (nq, Mq or 1, nz, nx ny): a per-ordinate source, ``psi_sw``
        (nq, Mq, nz, nx ny): the angular flux out (swept coordinates)."""
        a, b, w = self._aq[quads], self._bq[quads], self._wq[quads]
        wmu, weta = self._wmuq[quads], self._wetaq[quads]
        for isw, jsw, swf, fph in self._diags:
            fq = fph[quads]
            s = src[:, fq].transpose(1, 0, 2)[:, None]            # (nq, 1, nz, nd)
            if qa is not None:
                s = s + qa[:, :, :, swf]
            t = stg[:, fq].transpose(1, 0, 2)[:, None]
            xin = xe[:, :, :, jsw]
            yin = ye[:, :, :, isw]
            psi = (s + a * xin + b * yin) / (t + a + b)          # (nq, Mq, nz, nd)
            xo = 2.0 * psi - xin
            yo = 2.0 * psi - yin
            xe[:, :, :, jsw] = xo
            ye[:, :, :, isw] = yo
            phi_sw[:, :, swf] = (w * psi).sum(axis=1)
            if psi_sw is not None:
                psi_sw[:, :, :, swf] = psi
            if jx is not None:
                jx[:, :, isw + 1, jsw] = (wmu * xo).sum(axis=1)
                jy[:, :, isw, jsw + 1] = (weta * yo).sum(axis=1)

    def _sweep_wavefront_fused(self, g, q, currents=False, q_ang=None, want_psi=False):
        """One sweep of every plane as garnet.sn's fused wavefront kernel:
        one launch (a block per ordinate and plane), then the fixed-order
        ordinate sums of phi (and of the currents): 2 launches, 4 with
        currents, plus one fill of the (vacuum) incoming edges; nothing
        crosses the host link. ``q_ang``: a per-ordinate source in the
        physical layout (M, nz, nx ny) or one cell field (nz, nx ny), as
        the transient's theta psi_old. Returns (phi (N,), (Jx, Jy) or None,
        psi (M, nz, nx ny) or None): psi bit-identical to the batched
        sweep's (same operations, no FMA contraction) in physical order,
        phi and the currents equal to it up to the summation order."""
        xp, nx, ny, nz, M = self.xp, self.nx, self.ny, self.nz, self.M
        n2, f64 = nx * ny, np.float64
        src = xp.ascontiguousarray(xp.asarray(q, dtype=f64).reshape(nz, nx, ny))
        total = xp.ascontiguousarray(self._st_dev[g], dtype=f64)   # (nz, nx ny)
        if q_ang is None:
            qa, qa_mstride, qa_kstride, has_qa = src, 0, 0, 0
        else:
            qa = xp.asarray(q_ang, dtype=f64)
            if qa.size == nz * n2:                            # one cell field
                qa_mstride, qa_kstride = 0, n2
            else:
                if qa.size != M * nz * n2:
                    qa = xp.broadcast_to(qa, (M, nz, n2))
                qa_mstride, qa_kstride = nz * n2, n2
            qa, has_qa = xp.ascontiguousarray(qa), 1
        edges = xp.zeros(M * nz * (nx + ny))                  # vacuum sides
        xe = edges[:M * nz * ny].reshape(M, nz, ny)
        ye = edges[M * nz * ny:].reshape(M, nz, nx)
        psi = xp.empty((M, nz, nx, ny))
        if currents:
            exf, eyf = xp.empty((M, nz, nx + 1, ny)), xp.empty((M, nz, nx, ny + 1))
        else:
            exf = eyf = psi                                   # not written
        if not self.reflective:
            _wavefront_launch(xp, nx, ny, nz, src, total, qa, qa_mstride, qa_kstride, has_qa,
                              self._f_a, self._f_b, self._f_fx, self._f_fy, xe, ye, psi,
                              exf, eyf, int(currents))
        else:
            for s0, s1, tx, sx, ty, sy in self._f_stages:     # one launch per stage
                if tx is not None:            # exit flux of the mirror ordinates
                    xe[tx] = xe[sx]
                if ty is not None:
                    ye[ty] = ye[sy]
                st_ = slice(s0, s1)
                # the kernel reads q_ang at (launch-local m) * mstride: a
                # per-ordinate source is sliced to the stage, a cell field not
                qa_s = qa[st_] if has_qa and qa_mstride else qa
                _wavefront_launch(xp, nx, ny, nz, src, total, qa_s, qa_mstride, qa_kstride,
                                  has_qa, self._f_a[st_], self._f_b[st_], self._f_fx[st_],
                                  self._f_fy[st_], xe[st_], ye[st_], psi[st_],
                                  exf[st_], eyf[st_], int(currents))
        phi = _wavefront_ordinate_sum(xp, self._f_w, psi).reshape(-1)
        J = None
        if currents:
            J = (_wavefront_ordinate_sum(xp, self._f_wmu, exf),
                 _wavefront_ordinate_sum(xp, self._f_weta, eyf))
        return phi, J, (psi.reshape(M, nz, n2) if want_psi else None)

    def _atomic_kernel(self):
        if self._kernel is None:
            xp, nx, ny = self.xp, self.nx, self.ny
            self._kernel = xp.RawModule(code=_CART_KERNEL).get_function("cart_sweep")
            self._k_ab = xp.asarray(np.stack([2.0 * np.abs(self.mu) / self.hx,
                                              2.0 * np.abs(self.eta) / self.hy], 1).ravel())
            self._k_wq = xp.asarray(np.stack([self.w, self.w * self.mu,
                                              self.w * self.eta], 1).ravel())
            self._k_fwd = xp.asarray(np.stack([self.mu > 0.0, self.eta > 0.0],
                                              1).astype(np.int32).ravel())
            self._k_threads = int(min(256, max(32, 32 * -(-min(nx, ny) // 32))))
        return self._kernel

    def _sweep_atomic(self, g, q, currents):
        """The pre-cs-2 GPU sweep (``_CART_KERNEL``), kept as the
        ``GARNET_FUSED=0`` / ``WAVEFRONT_ENGINE="atomic"`` path."""
        xp, nx, ny, nz = self.xp, self.nx, self.ny, self.nz
        kernel = self._atomic_kernel()
        qd = xp.ascontiguousarray(xp.asarray(q, dtype=xp.float64).reshape(-1))
        phi = xp.zeros(self.N)
        Jx = xp.zeros((nz, nx + 1, ny)) if currents else xp.zeros(1)
        Jy = xp.zeros((nz, nx, ny + 1)) if currents else xp.zeros(1)
        kernel((self.M, nz), (self._k_threads,),
               (qd, self._st_dev[g], self._k_ab, self._k_wq, self._k_fwd,
                np.int32(nx), np.int32(ny), phi, Jx, Jy, np.int32(1 if currents else 0)),
               shared_mem=8 * (nx + ny))
        if currents:
            return phi, (Jx, Jy)
        return phi

    def _sweep_dev(self, g, src):
        """Backend in, backend out (the 2D/1D Krylov operator)."""
        return self._sweep_planes(g, src), None

    def _sweep(self, g, src):
        return asnumpy(self._sweep_planes(g, src))

    def _sweep_currents(self, g, src):
        """Host scalar flux and the outward net currents of every cell, one
        array (nz, nx, ny) per face family (+x, -x, +y, -y)."""
        phi, (Jx, Jy) = self._sweep_planes(g, src, currents=True)
        return asnumpy(phi), [Jx[:, 1:, :], -Jx[:, :-1, :], Jy[:, :, 1:], -Jy[:, :, :-1]]

    def _sync(self):
        if self.xp is not np:
            self.xp.cuda.Stream.null.synchronize()

    # ---- diffusion operators -------------------------------------------------------
    def _dsa_matrix(self, g):
        """Planar DSA operator: per-plane finite-volume diffusion, harmonic
        D = 1/(3 Sigma_t), removal Sigma_t - Sigma_s,gg, Marshak-vacuum sides
        (garnet.sn's diffusion_matrix), block diagonal over the planes."""
        st = np.maximum(self.st[g], 1e-12)
        rem = np.maximum(st - self.ss_self[g], 1e-12)
        bc = self.radial_bc
        return sp.block_diag([diffusion_matrix(1.0 / (3.0 * st[k]), rem[k], self.hx, self.hy, bc)
                              for k in range(self.nz)], format="csr")

    _make_diff_solver = TriSNTransportSolver._make_diff_solver
    _make_cmfd_solver = TriSNTransportSolver._make_cmfd_solver

    def _cmfd_matrix(self, g, p_flux, J):
        """Host planar CMFD matrix (drift-corrected radial faces, removal):
        the same assembly as the backend StackedCMFD, on NumPy."""
        if self._host_cmfd is None:
            from ._cmfd_2d1d import StackedCMFD
            shim = types.SimpleNamespace(xp=np, G=self.G, N=self.N, _act_flat=self._act_flat,
                                         st=self.st, ss_self=self.ss_self)
            G = self.G
            self._host_cmfd = StackedCMFD(
                shim, None, [self.nsf[g].reshape(-1) for g in range(G)],
                [self.chi[g].reshape(-1) for g in range(G)],
                [[None] * G for _ in range(G)], precond="lu", families=self.families)
        return self._host_cmfd.matrix(g, np.asarray(asnumpy(p_flux)),
                                      [asnumpy(j) for j in J])

    def marshak_currents(self, g):
        """Face currents of a flat unit flux with Marshak vacuum sides (the
        no-drift diffusion start); zero on reflective sides."""
        D = 1.0 / (3.0 * np.maximum(self.st[g], 1e-12))
        out = []
        for (_s, src_act, _n, nbr_act, _Lv, _b, _hd, dist) in self.families:
            out.append(np.where(nbr_act | ~src_act, 0.0, 1.0 / (2.0 + dist / D)))
        return out


class CartSN2D1DSolver(TriSN2D1DSolver):
    """2D/1D transport (planar S_N, diffusion/SP_N/SDP_N axially, 3D CMFD) on
    a Cartesian :class:`~garnet.grid.Grid` of shape (nx, ny, nz).

    Same parameters as :class:`~garnet.sn_2d1d.TriSN2D1DSolver`, except: the
    planes use diamond differencing (``scheme`` is ignored), isotropic
    scattering only, implicit axial coupling only, the levels-style sweep on
    NumPy or CuPy; on the GPU a fused CUDA sweep of all planes, one launch
    (``sweep="wavefront"`` keeps the vectorized one;
    ``CartesianPlanes.WAVEFRONT_ENGINE``; ``engine``, ``lu_cache``,
    ``graphs`` ignored).
    ``active`` must cover the whole lattice.

    ``radial_bc`` (default "vacuum"): the radial sides, garnet.sn's form
    ((x_lo, x_hi), (y_lo, y_hi)) of "vacuum" / "reflective", at most one
    reflective side per axis -- a symmetry quarter is
    ``(("reflective", "vacuum"), ("reflective", "vacuum"))``
    (:class:`CartesianPlanes`); the 2D/1D transient
    (:class:`~garnet.sn2d1d_stepper.TransientSN2D1DSolver`) takes it too.

    ``cmfd_coarsening`` r ("auto" by default, see the base class): the CMFD on blocks of r x r cells per
    plane instead of every transport cell (MPACT's pin-cell CMFD under its
    fine MOC mesh; :class:`garnet._coarse_cmfd.AggregatedCMFD`). Blocks at
    the lattice edge are partial when r does not divide it.
    """

    def __init__(self, grid, materials, material_map=None, *, radial_bc="vacuum", **kw):
        _radial_reflection(radial_bc)                 # validate before the setup
        self.radial_bc = radial_bc
        super().__init__(grid, materials, material_map, **kw)

    def _coarse_aggregation(self, r, whole=False):
        """Coarse column of every radial column: r x r blocks of cells (see
        the base class for ``whole``)."""
        i, j = np.nonzero(self.footprint)
        return _lattice_blocks(i, j, self.radial_shape, r, whole)

    @staticmethod
    def _check_grid(grid):
        if not isinstance(grid, Grid) or grid.geometry != "cartesian":
            raise ValueError("CartSN2D1DSolver needs a Cartesian garnet Grid (nx, ny, nz)")

    @staticmethod
    def _layer_height(grid):
        return grid.size[2] / grid.shape[2]

    def _plane_layout(self):
        nx, ny = self.radial_shape
        nz = self.nz
        index = (np.arange(nz)[None, None, :] * nx * ny
                 + np.arange(nx)[:, None, None] * ny + np.arange(ny)[None, :, None])
        return (nz, nx, ny), index

    def _make_planar(self, mats, s_map, s_active, s_mix, s_weight, kw):
        if kw.get("scattering_order", 0):
            raise ValueError("CartSN2D1DSolver supports isotropic scattering only")
        if kw.get("scb_form") not in (None, "cell"):
            raise ValueError("scb_form applies to triangles, not to CartSN2D1DSolver")
        if self.axial_coupling != "implicit":
            raise ValueError("CartSN2D1DSolver supports axial_coupling='implicit' only")
        if not np.all(s_active):
            raise ValueError("CartSN2D1DSolver needs the whole lattice active")
        nz, nx, ny = self.stacked_shape
        g3 = Grid((nz * nx, ny, 1), (1.0, 1.0, 1.0))
        mm = np.asarray(s_map).reshape(nz * nx, ny, 1)
        mix = None if s_mix is None else np.asarray(s_mix).reshape(nz * nx, ny, 1)
        mw = None if s_weight is None else np.asarray(s_weight).reshape(nz * nx, ny, 1)
        f = Fields(np, g3, mats, mm, np.float64, mix_material=mix, mix_weight=mw)
        G = f.n_groups
        shape = (nz, nx, ny)

        def arr(x):
            return np.asarray(x, float).reshape(shape)
        st = np.stack([arr(f.sigma_t[g]) for g in range(G)])
        removal = np.stack([arr(f.removal[g]) for g in range(G)])
        # within-group scattering = total - removal. A negative value is kept
        # where the cell material has an explicit total AND so does its mix
        # partner (or the cell is pure: no partner, or weight 0), clipped at 0
        # otherwise: the tri S_N rule (TriSNSolver._set_fields). Until
        # 2026-12-27 only the cell's own material was checked, so a mixed cell
        # whose partner's total is 1/(3D) kept a negative value that tri clips.
        explicit = np.array([m.total is not None for m in mats])
        keep = explicit[np.asarray(s_map).reshape(shape)]
        if s_mix is not None:
            mixm = np.asarray(s_mix).reshape(shape)
            mixw = np.asarray(s_weight, float).reshape(shape)
            keep = keep & (explicit[np.clip(mixm, 0, len(mats) - 1)]
                           | (mixm < 0) | (mixw <= 0.0))
        ss_self = np.where(keep[None], st - removal, np.maximum(st - removal, 0.0))
        scatter = [[None if (gf == gt or f.sigma_s[gf][gt] is None) else arr(f.sigma_s[gf][gt])
                    for gt in range(G)] for gf in range(G)]
        hx = self.grid.size[0] / self.grid.shape[0]
        hy = self.grid.size[1] / self.grid.shape[1]
        return CartesianPlanes(
            (nx, ny, nz), hx, hy, st, ss_self,
            np.stack([arr(f.nu_sigma_f[g]) for g in range(G)]),
            np.stack([arr(f.chi[g]) for g in range(G)]), scatter,
            n_polar=kw["n_polar"], n_azi=kw["n_azi"], device=kw["device"],
            acceleration=kw["acceleration"], max_inner=kw["max_inner"],
            cmfd_solver=kw["cmfd_solver"], dsa_rtol=kw["dsa_rtol"],
            dsa_maxiter=kw["dsa_maxiter"], dsa_solver=kw["dsa_solver"],
            fused=None if kw["device"] != "cpu" and kw["sweep"] != "wavefront" else False,
            radial_bc=getattr(self, "radial_bc", "vacuum"))

    def _face_families(self):
        return list(self.planar.families)

    def _diffusion_start(self):
        if self._coarse is not None:
            return self._coarse.start()
        if self.cmfd_eigen == "wielandt":
            return super()._diffusion_start()
        p, G = self.planar, self.G
        ones = np.ones(p.N)
        facs = [self._cmfd_solver(p._cmfd_matrix(g, ones, p.marshak_currents(g))
                                  + self._axial_matrix(g)) for g in range(G)]
        nsf = [p.nsf[g].reshape(-1) for g in range(G)]
        chi = [p.chi[g].reshape(-1) for g in range(G)]
        scat = [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                 for g in range(G)] for gf in range(G)]
        phi, k, ok, _ = self._cmfd_eigen(facs, nsf, chi, scat, [ones] * G, 1.0, 1e-4)
        if not ok:
            return [ones.copy() for _ in range(G)], 1.0
        return [np.asarray(asnumpy(x)) for x in phi], float(k)
