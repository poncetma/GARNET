"""Coarse-mesh CMFD of the 2D/1D solvers (garnet._coarse_cmfd).

The coarse CMFD only accelerates the outer iteration: the 2D/1D fixed point
is that of the fine-mesh CMFD for every aggregation, partial blocks at the
lattice edge included. References:

* the fine-mesh CMFD solve (``cmfd_coarsening=1``) of the same problem, on
  triangles (C5G7-data rodded extrusion with an inactive cell, blocks that do
  and do not divide the lattice) and on Cartesian planes;
* ``_BlockCMFD`` below: the first, Cartesian-only coarse CMFD (block
  averages by reshape, coarse faces by strided slices of the fine face
  families), an independent implementation that the general aggregation
  must reproduce update by update.

Negative controls (scratch patches of garnet/_coarse_cmfd.py, 2026-12-02):
in the test docstrings.
"""

import types
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from garnet import Grid
from garnet.backend import asnumpy
from garnet.cart_2d1d import CartSN2D1DSolver, cartesian_families
from garnet.sn_2d1d import TriSN2D1DSolver

from test_cart_2d1d import _materials as cart_materials
from test_tri_sn_2d1d import _c5g7_rodded

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


class _BlockCMFD:
    """Reference: the first, Cartesian-only coarse CMFD of CartSN2D1DSolver
    (2026-12-01), kept as an independent implementation of the same method:
    blocks of r x r
    transport cells per plane (MPACT's pin-cell CMFD under its fine MOC
    mesh). Restriction: block-averaged flux, flux-weighted cross sections
    (fission-source-weighted chi), so the coarse reaction rates are the fine
    ones; coarse radial currents the averages of the fine face currents along
    each coarse face; coarse axial currents the averages of the fine (nodal)
    axial currents over each coarse column, fitted as coarse axial drift.
    Prolongation: each fine flux is scaled by its block's coarse flux ratio.
    At the transport fixed point the ratios are 1."""

    def __init__(self, solver, r):
        from garnet._cmfd_2d1d import StackedCMFD
        from garnet.axial_diffusion import AxialDiffusionOperator
        p = solver.planar
        nx, ny, nz = p.nx, p.ny, p.nz
        if nx % r or ny % r:
            raise ValueError(f"cmfd_coarsening={r} must divide the lattice ({nx} x {ny})")
        self.r, self.s = r, solver
        self.ncx, self.ncy, self.nz = nx // r, ny // r, nz
        self.Nc = self.ncx * self.ncy * nz
        G = self.G = p.G
        self.xp = p.xp
        # volume-averaged data for the fixed parts (coupling beta, start)
        st = np.stack([self.restrict(p.st[g].reshape(-1)) for g in range(G)])
        ss = np.stack([self.restrict(p.ss_self[g].reshape(-1)) for g in range(G)])
        shim = types.SimpleNamespace(xp=p.xp, G=G, N=self.Nc, _act_flat=np.ones(self.Nc, bool),
                                     st=st, ss_self=ss)
        # coarse axial diffusion operator on the coarse columns
        D = solver.axial.diffusion                                   # (G, ncol, nz)
        self.Dc = self.restrict_columns(D)
        self.axial = AxialDiffusionOperator(self.Dc, 0.0 * self.Dc, solver.dz,
                                            solver._axial_bc)
        ncol_c = self.ncx * self.ncy
        self.cols = (np.arange(nz)[None, :] * ncol_c + np.arange(ncol_c)[:, None])
        mats = [self.axial_matrix(g) for g in range(G)]
        self.cmfd = StackedCMFD(
            shim, mats, [self.restrict(p.nsf[g].reshape(-1)) for g in range(G)],
            [self.restrict(p.chi[g].reshape(-1)) for g in range(G)],
            [[None if p.scatter[gf][gt] is None else self.restrict(p.scatter[gf][gt].reshape(-1))
              for gt in range(G)] for gf in range(G)],
            # the preconditioner rule of AggregatedCMFD (exact LU on the host
            # for a coarse CMFD this small): with pyamg installed the solver's
            # cmfd_precond is AMG, the two inexact eigensolves then agree only
            # to their tolerance (3e-7 in k on the GH200 nodes, 2026-12-02)
            precond="lu" if solver._coarse.host else solver.cmfd_precond,
            families=cartesian_families(self.ncx, self.ncy, nz, r * p.hx, r * p.hy),
            **solver.cmfd_options)

    # ---- restriction / prolongation -------------------------------------------
    def restrict(self, x):
        """Fine cell field (N,) -> coarse block averages (Nc,)."""
        r, xp = self.r, np if isinstance(x, np.ndarray) else self.xp
        return x.reshape(self.nz, self.ncx, r, self.ncy, r).mean(axis=(2, 4)).reshape(-1)

    def prolong(self, xc):
        r = self.r
        xc = xc.reshape(self.nz, self.ncx, 1, self.ncy, 1)
        return np.broadcast_to(xc, (self.nz, self.ncx, r, self.ncy, r)).reshape(-1)

    def restrict_columns(self, a):
        """Fine column arrays (..., ncol, n) -> coarse columns (..., ncol_c, n)."""
        r = self.r
        lead, n = a.shape[:-2], a.shape[-1]
        return a.reshape(lead + (self.ncx, r, self.ncy, r, n)).mean(
            axis=(-4, -2)).reshape(lead + (self.ncx * self.ncy, n))

    def restrict_currents(self, J):
        """Fine radial face families (+x, -x, +y, -y), (nz, nx, ny) each ->
        coarse ones: the fine currents on each coarse face, averaged."""
        r, nz, ncx, ncy = self.r, self.nz, self.ncx, self.ncy
        Jpx, Jmx, Jpy, Jmy = J
        return [Jpx[:, r - 1::r, :].reshape(nz, ncx, ncy, r).mean(axis=3),
                Jmx[:, 0::r, :].reshape(nz, ncx, ncy, r).mean(axis=3),
                Jpy[:, :, r - 1::r].reshape(nz, ncx, r, ncy).mean(axis=2),
                Jmy[:, :, 0::r].reshape(nz, ncx, r, ncy).mean(axis=2)]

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

    # ---- the coarse eigenproblem ------------------------------------------------
    def update(self, phi_h, cmfd_inputs, k, tol, shift):
        """Coarse CMFD eigensolve from the transport fluxes ``phi_h`` and
        current sweeps; returns (fine fluxes, k, ok)."""
        from garnet.axial_nodal import drift_bands
        s, p, G, xp = self.s, self.s.planar, self.G, self.xp
        phi = [np.asarray(x) for x in phi_h]
        phic = [self.restrict(x) for x in phi]
        safe = [np.where(pc > 0.0, pc, 1.0) for pc in phic]
        rem = [self.restrict((p.st[g] - p.ss_self[g]).reshape(-1) * phi[g]) / safe[g]
               for g in range(G)]
        nsf = [self.restrict(p.nsf[g].reshape(-1) * phi[g]) / safe[g] for g in range(G)]
        fis = sum(p.nsf[g].reshape(-1) * phi[g] for g in range(G))
        fisc = self.restrict(fis)
        chi = [np.where(fisc > 0.0, self.restrict(p.chi[g].reshape(-1) * fis)
                        / np.where(fisc > 0.0, fisc, 1.0), self.restrict(p.chi[g].reshape(-1)))
               for g in range(G)]
        scat = [[None if p.scatter[gf][gt] is None
                 else self.restrict(p.scatter[gf][gt].reshape(-1) * phi[gf]) / safe[gf]
                 for gt in range(G)] for gf in range(G)]
        c = self.cmfd
        c.nsf = [xp.asarray(x) for x in nsf]
        c.chi = [xp.asarray(x) for x in chi]
        c.scat = [[None if x is None else xp.asarray(x) for x in row] for row in scat]
        # axial: fine axial currents (nodal or FD) and their fluxes, averaged
        # over each coarse column
        if s.axial_nodal is not None and getattr(s, "_last_nodal", None) is not None:
            Jf, avg = (asnumpy(a) for a in s._last_nodal)      # device-resident nodal
        else:
            avg = np.stack([x[s._cols] for x in phi])
            Jf = s.axial.currents(avg)
        Jc, avgc = self.restrict_columns(Jf), self.restrict_columns(avg)
        Jfd = self.axial.currents(avgc)
        mats = []
        cond = self.axial.face_conductance if s.axial_drift_positive else None
        for g in range(G):
            drift = drift_bands(Jc[g], Jfd[g], avgc[g], self.axial.widths,
                                None if cond is None else cond[g])
            Jr = self.restrict_currents([xp.asarray(j) for j in cmfd_inputs[g][1]])
            mats.append(c.matrix(g, phic[g], Jr, axial=self.axial_matrix(g, drift).data,
                                 diag=rem[g]))
        before = c.iterations["shifted"]
        phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, shift)
        if not ok:
            s.cmfd_retries += 1
            phic_new, k_new, ok, _ = c.eigensolve(mats, phic, k, tol, 10.0 * shift)
        s.cmfd_iterations += c.iterations["shifted"] - before
        if not ok:
            return phi_h, k, False
        out = [phi[g] * self.prolong(np.asarray(phic_new[g]) / safe[g]) for g in range(G)]
        return out, float(k_new), True

    def start(self):
        """No-drift coarse diffusion eigenpair (Marshak sides), prolonged flat."""
        c, G = self.cmfd, self.G
        ones = np.ones(self.Nc)
        mats = [c.matrix(g, ones, c.marshak_currents(g)) for g in range(G)]
        phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, self.s.cmfd_shift)
        if not ok:
            phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, 10 * self.s.cmfd_shift)
        if not ok:
            return [np.ones(self.s.planar.N) for _ in range(G)], 1.0
        return [np.array(self.prolong(np.asarray(x))) for x in phi], float(k)


def _tri_solver(coarse, disc):
    grid, mats, mm, active = _c5g7_rodded(nz=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriSN2D1DSolver(grid, mats, mm, active=active, axial_bc="vacuum", n_polar=2,
                               n_azi=8, scheme="scb", axial_solver="diffusion",
                               axial_discretization=disc, cmfd_coarsening=coarse)


@pytest.mark.parametrize("disc", ["fd", "nodal"])
@pytest.mark.parametrize("b", [2, 3])
def test_triangular_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b, disc):
    """Blocks of b x b rhombi on a 4 x 4 lattice with an inactive cell (b = 3
    leaves partial blocks): same k and flux as the fine-mesh CMFD.
    Negative controls (b = 2, FD; 2026-12-02): coarse vacuum-face currents
    dropped from the restriction -> no convergence in 60 outers, k off by
    0.13; prolongation by the coarse flux instead of the coarse/restricted
    ratio -> no convergence, k off by 6e-4. All four cases fail on each."""
    ref = _tri_solver(1, disc).solve(**TIGHT)
    s = _tri_solver(b, disc)
    assert s._coarse is not None and s._coarse.Nc < s.planar._act_flat.sum() / 3
    r = s.solve(**TIGHT)
    assert ref.converged and r.converged
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    np.testing.assert_allclose(r.flux / r.flux.max(), ref.flux / ref.flux.max(), atol=1e-7)


def test_coarse_cmfd_under_relaxes_its_axial_drift_like_the_fine_path():
    """With a fixed axial_drift_relaxation w the coarse CMFD assembles, at
    every outer, prev + w (fit - prev) of its own coarse drift fits (the
    first outer: the fit), and keeps the fine fixed point.
    The relaxed drift must differ from the raw fit by far more than the
    tolerance, or the check would pass without relaxation.
    Negative control (2026-12-02): update() without the relaxation (the
    first version of garnet._coarse_cmfd) -> the assembled drift equals
    the raw fit, off from the relaxed value by ~1e-2 relative; fails."""
    import garnet.axial_nodal as an
    w = 0.5
    kw = dict(axial_drift_relaxation=w)
    grid, mats, mm, active = _c5g7_rodded(nz=4)

    def make(coarse):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return TriSN2D1DSolver(grid, mats, mm, active=active, axial_bc="vacuum",
                                   n_polar=2, n_azi=8, scheme="scb", axial_solver="sp3",
                                   axial_discretization="nodal", cmfd_coarsening=coarse, **kw)
    ref = make(1).solve(**TIGHT)
    s = make(2)
    c = s._coarse
    raw, used = [], []
    orig_bands, orig_axial = an.drift_bands, c.axial_matrix

    def bands(J, Jfd, phi, *a, **k):
        out = orig_bands(J, Jfd, phi, *a, **k)
        if np.shape(phi)[0] == c.ncol_c:                     # the coarse fits only
            raw.append(out)
        return out

    def axial_matrix(g, drift=None):
        if drift is not None:
            used.append(drift)
        return orig_axial(g, drift)
    an.drift_bands, c.axial_matrix = bands, axial_matrix
    try:
        r = s.solve(**TIGHT)
    finally:
        an.drift_bands = orig_bands
    G = s.G
    assert r.converged and ref.converged and len(used) == len(raw) >= 4 * G
    gap = 0.0
    for n in range(len(used)):
        expect = raw[n] if n < G else tuple(
            a + w * (b - a) for a, b in zip(used[n - G], raw[n]))
        scale = max(float(np.max(np.abs(x))) for x in raw[n])
        for x, y in zip(used[n], expect):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-13 * scale)
        gap = max(gap, max(float(np.max(np.abs(x - y))) for x, y in zip(used[n], raw[n])) / scale)
    assert gap > 1e-4                                   # the relaxation is not a no-op
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)


def _cart_solver(coarse, axial, disc, nx=6, ny=6, **kw):
    mats = cart_materials()
    mm = np.ones((nx, ny), int)
    mm[1:4, 1:4] = 0
    mm[4, 2] = 2
    nz, h = 3, 5.0
    mmap = np.repeat(mm[:, :, None], nz, axis=2)
    mmap[..., -1] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats, mmap,
                                axial_bc="vacuum", n_polar=2, n_azi=8, device="cpu",
                                axial_solver=axial, axial_discretization=disc,
                                cmfd_coarsening=coarse, **kw)


@pytest.mark.parametrize("axial,disc", [("diffusion", "fd"), ("sp3", "nodal")])
@pytest.mark.parametrize("r", [2, 3])
def test_aggregated_cmfd_reproduces_the_block_cmfd_update_by_update(r, axial, disc):
    """On r x r Cartesian blocks the general aggregation is the block CMFD:
    the same start and, at every outer of a full solve, the same coarse
    eigenpair and prolonged flux for the same inputs.
    Negative controls (2026-12-02), each failing all four cases: currents
    averaged over the aggregate's total face area instead of per coarse face
    -> updates off by 5e-2 in k and 0.21 in flux (r = 2); one vacuum face per
    aggregate instead of one per side -> start k off by 2e-2.
    The drift relaxation is pinned to 1: _BlockCMFD has none, so the
    comparison must not depend on whether the auto switch fires; the
    relaxation has its own test
    (test_coarse_cmfd_under_relaxes_its_axial_drift_like_the_fine_path)."""
    s = _cart_solver(r, axial, disc, axial_drift_relaxation=1.0)
    ref = _BlockCMFD(s, r)
    st_new, st_ref = s._coarse.start(), ref.start()
    assert st_new[1] == pytest.approx(st_ref[1], abs=1e-13)
    for a, b in zip(st_new[0], st_ref[0]):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-14)
    new_update, diffs = s._coarse.update, []

    def both(phi_h, inputs, k, tol, shift):
        a = new_update(phi_h, inputs, k, tol, shift)
        b = ref.update(phi_h, inputs, k, tol, shift)
        diffs.append((abs(a[1] - b[1]), max(float(np.max(np.abs(x - y))) / float(np.max(np.abs(y)))
                                            for x, y in zip(a[0], b[0]))))
        return a
    s._coarse.update = both
    res = s.solve(**TIGHT)
    assert res.converged and len(diffs) > 3
    assert max(d[0] for d in diffs) < 1e-13
    assert max(d[1] for d in diffs) < 1e-11


@pytest.mark.parametrize("r", [2, 4])
def test_cartesian_coarse_cmfd_with_partial_blocks_converges_to_the_fine_fixed_point(r):
    """A 6 x 5 lattice: r = 2 and 4 leave partial blocks along y and x."""
    ref = _cart_solver(1, "sp3", "nodal", ny=5).solve(**TIGHT)
    r_ = _cart_solver(r, "sp3", "nodal", ny=5).solve(**TIGHT)
    assert ref.converged and r_.converged
    assert r_.k_eff == pytest.approx(ref.k_eff, abs=1e-9)


def test_coarse_cmfd_rejects_unsupported_settings():
    grid, mats, mm, active = _c5g7_rodded(nz=4)
    # coarsened, the coarse CMFD takes its own Wielandt solve whatever
    # cmfd_eigen says (a ValueError until 2026-12-27)
    s = TriSN2D1DSolver(grid, mats, mm, active=active, cmfd_coarsening=2, cmfd_eigen="power")
    assert s._coarse is not None
    with pytest.raises(ValueError):
        TriSN2D1DSolver(grid, mats, mm, active=active, cmfd_coarsening=0)


# ---- standalone S_N (TriSNTransportSolver): 2D triangles, 3D prisms ----------
# Negative controls (results/coarse-relax/negative_control_standalone.py,
# 2026-12-02): the coarse boundary (vacuum) currents zeroed in the restriction
# -> the 2D and 3D cases fail; the axial (cap) face currents zeroed -> the 3D
# cases fail; each by far more than the tolerances.


def _standalone(coarse=1, cz=1, nz=0, order=0):
    """C5G7 data (7 groups, upscatter): a 5 x 5 rhombus lattice (blocks of 2
    and 3 leave partial blocks), UO2/MOX/water with a rod, one inactive
    cell; ``nz`` > 0: prisms with a water top layer and the rod partly in."""
    from garnet import TriGrid
    from garnet.benchmarks.c5g7 import c5g7_materials
    from garnet.tri_sn import TriSNTransportSolver
    if order:
        from test_tri_sn_2d1d import p2_materials
        mats = p2_materials()
    else:
        t = c5g7_materials()
        mats = [t[n] for n in ("UO2", "MOX-8.7%", "Water", "Control Rod")]
    shape = (5, 5, 2) + ((nz,) if nz else ())
    grid = (TriGrid(shape, 1.26, height=2.0 * nz) if nz else TriGrid(shape, 1.26))
    mm = np.zeros(shape, int)
    if order:
        mm[3:, :] = 1
    else:
        mm[:2, :2] = 1
        mm[:, 4] = 2
        mm[2, 1] = 3
        if nz:
            mm[..., -1] = 2
            mm[2, 1, ..., : nz - 2] = 0                  # rod only in the upper layers
    active = np.ones(shape[:3], bool)
    active[4, 0] = False
    if nz:
        active = np.repeat(active[..., None], nz, axis=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriSNTransportSolver(grid, mats, mm, active=active,
                                    n_polar=1 if nz else 2, n_azi=8,
                                    scheme="scb", cmfd_eigen="wielandt",
                                    cmfd_coarsening=coarse, cmfd_coarsening_z=cz,
                                    scattering_order=order, quadrature_check="warn")


def _same_fixed_point(ref, s, r):
    assert ref.converged and r.converged
    c = s._coarse_cmfd()
    assert c.Nc < s._act_flat.sum() / 3                  # the CMFD really is coarse
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    np.testing.assert_allclose(r.flux / r.flux.max(), ref.flux / ref.flux.max(), atol=1e-7)


@pytest.mark.parametrize("b", [2, 3])
def test_standalone_2d_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b):
    ref = _standalone(1).solve(**TIGHT)
    s = _standalone(b)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


@pytest.mark.parametrize("b,bz", [(2, 1), (2, 2), (1, 2), (3, 3)])
def test_standalone_prism_coarse_cmfd_converges_to_the_fine_cmfd_fixed_point(b, bz):
    """Radial blocks and/or several layers per coarse cell (4 layers: bz = 3
    leaves a partial layer block); the axial faces are ordinary face
    families of the coarse mesh."""
    ref = _standalone(1, nz=4).solve(**TIGHT)
    s = _standalone(b, bz, nz=4)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


def test_standalone_coarse_cmfd_with_p2_scattering_converges_to_the_fine_fixed_point():
    """The higher moments follow the prolonged scalar flux."""
    ref = _standalone(1, order=2).solve(**TIGHT)
    s = _standalone(2, order=2)
    _same_fixed_point(ref, s, s.solve(**TIGHT))


def test_standalone_coarse_cmfd_rejects_unsupported_settings():
    from garnet import TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    from garnet.benchmarks.c5g7 import c5g7_materials
    m = c5g7_materials()["UO2"]
    g2, g3 = TriGrid((4, 4, 2), 1.26), TriGrid((4, 4, 2, 2), 1.26, height=4.0)
    with pytest.raises(ValueError):                      # needs the CMFD outers
        TriSNTransportSolver(g2, m, cmfd_coarsening=2, outer_acceleration="power")
    TriSNTransportSolver(g2, m, cmfd_coarsening=2)       # cmfd_eigen "power": Wielandt
    with pytest.raises(ValueError):
        TriSNTransportSolver(g2, m, cmfd_eigen="wielandt", cmfd_coarsening=0)
    with pytest.raises(ValueError):                      # z blocks need prisms
        TriSNTransportSolver(g2, m, cmfd_eigen="wielandt", cmfd_coarsening_z=2)
    TriSNTransportSolver(g3, m, cmfd_eigen="wielandt", cmfd_coarsening=2, cmfd_coarsening_z=2)
