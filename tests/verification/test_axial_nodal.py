"""Verification of the axial nodal (NEM) solver, garnet.axial_nodal.

References are independent of the nodal code: exact polynomial solutions, the
analytic bare-slab diffusion eigenvalue with Marshak ends, and the fine-mesh
finite-difference diffusion and SP3 column operators (the SP3 one verified
against the Cartesian SP3UEigenSolver in test_tri_sn_2d1d.py), Richardson-
extrapolated. The 1D eigenproblem is solved the way the 2D/1D solver uses the
kernel: a CMFD (FD diffusion with axial drift) eigensolve alternating with
fixed-source nodal solves driven by its flux.

Negative controls (scratch negctl.py, 2026-12-01; each break against the
tolerance of the test it targets):
* the 10 a4 term dropped from the P0 balance row of the diffusion node:
  quartic test misses by 2.0e-2 in J (tolerance 1e-11);
* SP3 node without the 2 phi2_avg term in its Phi surface rows: quartic
  test misses by 2.3 in J1;
* Marshak cross terms of the SP3 ends zeroed: SP3 rodded column at 5 cm
  -108 pcm against +10 pcm correct (tolerance 15 pcm);
* the quadratic transverse-leakage fit replaced by zero weights: the
  transverse-leakage test misses by 0.075 (tolerance 1e-13);
* drift fitted to the CMFD flux instead of the nodal averages (bare slab):
  12 -> 111 iterations at 5 cm, no convergence in 300 at 2.5 cm; same k
  where it converges (a path change, not a fixed-point change).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from numpy.polynomial import legendre as leg
from numpy.polynomial import polynomial as P
from scipy.optimize import brentq

from garnet.axial_diffusion import AxialDiffusionOperator
from garnet.axial_nodal import (AxialNodalSolver, drift_bands, node_response,
                                transverse_leakage_weights)
from garnet.axial_sp3 import AxialSP3Operator

# Takeda model 1 two-group data: (Sigma_tr, nu Sigma_f, Sigma_s[from, to]),
# Sigma_t = Sigma_tr, chi = (1, 0)
TAKEDA = {
    "core": ([2.23775e-01, 1.03864e+00], [9.09319e-03, 2.90183e-01],
             [[1.92423e-01, 2.28253e-02], [0.0, 8.80439e-01]]),
    "refl": ([2.50367e-01, 1.64482e+00], [0.0, 0.0],
             [[1.93446e-01, 5.65042e-02], [0.0, 1.62452e+00]]),
    "rod": ([8.52325e-02, 2.17460e-01], [0.0, 0.0],
            [[6.77241e-02, 6.45461e-05], [0.0, 3.52358e-02]]),
}


def _legendre_moments(coef, a, b):
    """Legendre coefficients over [a, b] of the polynomial ``coef`` (z)."""
    xi = np.linspace(-1.0, 1.0, 9)
    return leg.legfit(xi, P.polyval(a + (b - a) * (xi + 1.0) / 2.0, coef), 4)


def test_nem_reproduces_quartic_solutions_exactly():
    """With Sigma0 = 0 a quartic Phi and a quadratic phi2 (SP3) solve the
    nodal equations exactly, on non-uniform nodes, so the fixed-source nodal
    solve must return the exact face currents and node averages. Diffusion:
    albedo ends matched to the solution; SP3: diagonal end laws matched to it
    (set through the solver's end matrices)."""
    w = np.array([3.0, 5.0, 4.0, 2.0, 6.0])
    z = np.concatenate([[0.0], np.cumsum(w)])
    H, nz, D1 = z[-1], w.size, 1.1

    def moments(c):
        return np.array([_legendre_moments(c, z[i], z[i + 1])[:3] for i in range(nz)]).T

    Phi = np.array([2.0, 0.3, -0.05, 0.004, -1e-4])
    q = -D1 * P.polyder(Phi, 2)
    J = -D1 * P.polyval(z, P.polyder(Phi))
    bc = (-J[0] / P.polyval(0.0, Phi), J[-1] / P.polyval(H, Phi))
    s = AxialNodalSolver(np.full((1, 1, nz), D1), 0.0, w, bc=bc)
    Jn = s.solve_group(0, moments(q)[:, None])
    np.testing.assert_allclose(Jn[0], J, atol=1e-11)
    np.testing.assert_allclose(s.average[0, 0], moments(Phi)[0], atol=1e-11)

    S2, S3 = 0.8, 0.9
    D2 = 9.0 / (35.0 * S3)
    p2 = np.array([0.4, -0.02, 0.003])
    # 2/5 D1 Phi'' = Sig2 phi2 - D2 phi2''
    rhs = (S2 * p2 - D2 * np.concatenate([P.polyder(p2, 2), [0.0, 0.0]])) / (0.4 * D1)
    Phi = np.concatenate([[1.5, -0.1], P.polyint(rhs, 2)[2:]])
    q = -D1 * P.polyder(Phi, 2)
    J1 = -D1 * P.polyval(z, P.polyder(Phi))
    J2 = -D2 * P.polyval(z, P.polyder(p2))
    # U-form: U_1 = Phi, U_2 = 3 phi2, J_2 = -U_2' / (7 Sigma_3) = (5/3) J2
    s = AxialNodalSolver(np.full((1, 1, nz), D1), 0.0, w, bc="reflective",
                         closure="sp3", sigma_l={2: S2, 3: S3})
    J2u = 5.0 / 3.0 * J2
    s._ends = [np.diag([-J1[0] / P.polyval(0.0, Phi), -J2u[0] / (3 * P.polyval(0.0, p2))]),
               np.diag([J1[-1] / P.polyval(H, Phi), J2u[-1] / (3 * P.polyval(H, p2))])]
    Jn = s.solve_group(0, moments(q)[:, None])
    np.testing.assert_allclose(Jn[0], J1, atol=1e-11)
    np.testing.assert_allclose(s.surface[0, :, 1], 3 * P.polyval(z, p2), atol=1e-11)
    phi0 = P.polysub(Phi, 2.0 * p2)
    np.testing.assert_allclose(s.average[0, 0], moments(phi0)[0], atol=1e-11)
    np.testing.assert_allclose(s.moment_average[0, 1, 0], 3 * moments(p2)[0], atol=1e-11)


def test_transverse_leakage_fit_reproduces_quadratic_moments():
    """Interior nodes: the P1, P2 moments of a quadratic are recovered exactly
    from the averages of three non-uniform nodes. End nodes (mirrored ghost):
    a constant gives zero moments."""
    w = np.array([2.0, 3.0, 5.0, 1.5, 4.0])
    z = np.concatenate([[0.0], np.cumsum(w)])
    c = np.array([0.7, -0.3, 0.05])
    avg = np.array([_legendre_moments(c, z[i], z[i + 1])[0] for i in range(w.size)])
    s = AxialNodalSolver(np.ones((1, 1, w.size)), 1.0, w)
    m = s.transverse_moments(avg[None, None])[:, 0, 0]
    for i in range(1, w.size - 1):
        np.testing.assert_allclose(m[:, i], _legendre_moments(c, z[i], z[i + 1])[1:3],
                                   atol=1e-13)
    W = transverse_leakage_weights(w)
    np.testing.assert_allclose(W.sum(axis=-1), 0.0, atol=1e-13)


def test_node_response_is_consistent_between_diffusion_and_sp3():
    """With Sigma_2 -> large the SP3 node drives U_2 -> 0 and its U_1 response
    tends to the diffusion (one-moment) node's."""
    d1, s0, h = 1.3, 0.05, 5.0
    rd = node_response(np.array([d1]), np.array([[s0]]), h, [1.0], [1.0])
    big = 1e9
    A = s0 * np.array([[1.0, -2.0 / 3.0], [-2.0 / 3.0, 4.0 / 9.0]]) \
        + big * np.array([[0.0, 0.0], [0.0, 5.0 / 9.0]])
    rs = node_response(np.array([d1, 1.0]), A, h, [1.0, -2.0 / 3.0], [1.0, -2.0 / 3.0])
    # SP3 inputs (U1_L, U1_R, U2_L, U2_R, q, q1, q2), outputs (J1_L, J1_R, J2_L,
    # J2_R, phi0, m1, m2, U1bar, U2bar); diffusion (U_L, U_R, q, q1, q2) /
    # (J_L, J_R, phi0, m1, m2, Ubar)
    rs_d = rs[[0, 1, 4, 5, 6, 7]][:, [0, 1, 4, 5, 6]]
    np.testing.assert_allclose(rs_d, rd, rtol=1e-6, atol=1e-8)


# ---- 1D eigenproblems ----------------------------------------------------------

def _column(regions, h):
    names = []
    for name, length in regions:
        n = int(round(length / h))
        assert abs(n * h - length) < 1e-9
        names += [name] * n
    st = np.array([[TAKEDA[n][0][g] for n in names] for g in range(2)])
    nsf = np.array([[TAKEDA[n][1][g] for n in names] for g in range(2)])
    ss = np.array([[[TAKEDA[n][2][gf][gt] for n in names] for gt in range(2)]
                   for gf in range(2)])
    chi = np.zeros_like(st)
    chi[0] = 1.0
    return dict(st=st, nsf=nsf, ss=ss, chi=chi, h=h)


def _power(L, F, tol=1e-13):
    lu = spl.splu(sp.csc_matrix(L))
    x, k = np.ones(L.shape[0]), 1.0
    for _ in range(100000):
        y = lu.solve(F @ x)
        k_new = (F @ y).sum() / (F @ x).sum()
        y /= np.abs(y).max()
        if np.abs(y - x).max() < tol and abs(k_new - k) < tol:
            return k_new, y
        x, k = y, k_new
    raise RuntimeError("power iteration did not converge")


def _loss_production(c, leak):
    """Multigroup loss and production matrices with per-group leakage blocks
    ``leak`` (lists of sparse matrices) in an extended unknown space whose
    first G nz entries are phi0."""
    G, nz = c["st"].shape
    n = leak[0].shape[0]
    blocks = [[sp.csr_matrix((n, n)) for _ in range(G)] for _ in range(G)]
    prod = [[sp.csr_matrix((n, n)) for _ in range(G)] for _ in range(G)]

    def pad(d):
        v = np.zeros(n)
        v[:nz] = d
        return sp.diags(v)
    for g in range(G):
        blocks[g][g] = leak[g] + pad(c["st"][g] - c["ss"][g, g])
        for gf in range(G):
            if gf != g:
                blocks[g][gf] = -pad(c["ss"][gf, g])
            prod[g][gf] = pad(c["chi"][g] * c["nsf"][gf])
    return sp.bmat(blocks, format="csr"), sp.bmat(prod, format="csr")


def _fd_k(c, kind, bc="vacuum"):
    G, nz = c["st"].shape
    D = 1.0 / (3.0 * c["st"])
    if kind == "diffusion":
        op = AxialDiffusionOperator(D, 0.0 * D, c["h"], bc)
        leak = [sp.diags([op.lower[g], op.diagonal[g], op.upper[g]], [-1, 0, 1])
                for g in range(G)]
    else:
        # phi0 and phi2 together: [[B11, B12], [B21, B22]]
        op = AxialSP3Operator(D, c["st"], c["st"], c["h"], bc)

        def tri(t, g):
            return sp.diags([t[1][g], t[0][g], t[2][g]], [-1, 0, 1])
        leak = [sp.bmat([[tri(op.B11, g), tri(op.B12, g)], [tri(op.B21, g), tri(op.B22, g)]])
                for g in range(G)]
    return _power(*_loss_production(c, leak))[0]


def _nodal_k(c, kind, bc="vacuum", fit="nodal", maxit=300, tol=1e-12):
    """1D CMFD-nodal eigen iteration; returns (k, iterations or -1)."""
    G, nz = c["st"].shape
    D = 1.0 / (3.0 * c["st"])
    rem = np.array([c["st"][g] - c["ss"][g, g] for g in range(G)])
    scat = [[None if gf == gt else c["ss"][gf, gt][None] for gt in range(G)]
            for gf in range(G)]
    nod = AxialNodalSolver(D[:, None], rem[:, None], c["h"], bc, nsf=c["nsf"][:, None],
                           chi=c["chi"][:, None], scatter=scat, closure=kind,
                           sigma_l={l: c["st"][:, None] for l in range(2, 6)})
    fd = AxialDiffusionOperator(D, 0.0 * D, c["h"], bc)
    phi, k = np.ones((G, nz)), 1.0
    for it in range(maxit):
        J = nod.currents(phi[:, None], k, None, sweeps=3)[:, 0]
        ref = nod.average[:, 0] if fit == "nodal" else phi
        Jd = fd.currents(ref)
        leak = []
        for g in range(G):
            d, lo, up = drift_bands(J[g][None], Jd[g][None], ref[g][None], fd.widths)
            leak.append(sp.diags([fd.lower[g] + lo[0], fd.diagonal[g] + d[0],
                                  fd.upper[g] + up[0]], [-1, 0, 1]))
        k_new, x = _power(*_loss_production(c, leak))
        x = x.reshape(G, nz)
        x *= (c["nsf"] * phi).sum() / (c["nsf"] * x).sum()
        done = abs(k_new - k) < tol and np.abs(x - phi).max() < 10 * tol * phi.max()
        phi, k = x, k_new
        if done:
            return k, it + 1
    return k, -1


def _cartesian_k(regions, h, kind):
    """k of GARNET's Cartesian solver for the column (reflective sides,
    vacuum ends with the coupled Marshak law): diffusion, SP3, or SDP_N of
    order 1, 2 (``SDPNEigenSolver``)."""
    from garnet import DiffusionEigenSolver, Grid, Material, SP3UEigenSolver
    from garnet.solver import SDPNEigenSolver
    names = list(TAKEDA)
    mats = []
    for n in names:
        st, nsf, ss = (np.array(x) for x in TAKEDA[n])
        mats.append(Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                             nu_sigma_f=nsf, sigma_s=ss, total=st, chi=np.array([1.0, 0.0])))
    mm = []
    for name, length in regions:
        mm += [names.index(name)] * int(round(length / h))
    nz = len(mm)
    cls = {"diffusion": DiffusionEigenSolver, "sp3": SP3UEigenSolver,
           "sdp1": type("SDP1Marshak", (SDPNEigenSolver,), {"_order": 1}),
           "sdp2": type("SDP2Marshak", (SDPNEigenSolver,), {"_order": 2})}[kind]
    grid = Grid((1, 1, nz), (1.0, 1.0, nz * h))
    return cls(grid, mats, np.array(mm).reshape(1, 1, nz),
               bc=("reflective", "reflective", "vacuum"), device="cpu").solve(
        tol_k=1e-10, tol_source=1e-9).k_eff


@pytest.mark.parametrize("kind", ["diffusion", "sp3", "sdp1", "sdp2"])
def test_nem_closures_match_the_cartesian_solvers(kind):
    """Every U-form closure against GARNET's Cartesian solver of the same
    closure (Takeda data; core 15 / rod 10 / core 15 / reflector 10 cm, so
    fuel faces the lower vacuum end and the Marshak law matters; coupled
    Marshak ends; fine mesh 0.25 / 0.125 cm, Richardson).

    NEM error (pcm) at 5 / 2.5 / 1.25 cm nodes: diffusion +2.4 / +0.1 /
    +0.01, SP3 +14.6 / +1.3 / +0.01, SDP1 +18.2 / +2.0 / +0.04, SDP2 +25.1 /
    +6.2 / +0.49 (0.625 cm: -0.06); the Cartesian solvers at 5 cm cells:
    +1142 / +1235 / +1266 / +1267. The closures differ by far more than the
    tolerances (references: SP3 - diffusion +2531, SDP1 - SP3 +218, SDP2 -
    SP3 +265 pcm).

    Negative controls at 1.25 cm (scratch negsdp2.py / negsdp3.py; tolerance
    2 pcm): per-moment Robin (1/2) ends instead of the coupled Marshak
    matrix -133 / -196 / -147 (SP3 / SDP1 / SDP2); the SP_N family's Marshak
    matrix with the SDP_N tables -69 (SDP1), -6.5 (SDP2); the SP_N tables
    with the SDP_N Marshak matrix -150 / -47."""
    regions = [("core", 15), ("rod", 10), ("core", 15), ("refl", 10)]
    k1 = _cartesian_k(regions, 0.25, kind)
    k2 = _cartesian_k(regions, 0.125, kind)
    k_ref = k2 + (k2 - k1) / 3.0
    err = {}
    for h in (5.0, 1.25):
        k, its = _nodal_k(_column(regions, h), kind)
        assert its > 0
        err[h] = (k - k_ref) * 1e5
    assert abs(err[5.0]) < 30.0
    assert abs(err[1.25]) < 2.0
    assert abs(_cartesian_k(regions, 5.0, kind) - k_ref) * 1e5 > 1000.0


@pytest.mark.parametrize("h", [10.0, 5.0])
def test_nem_bare_slab_matches_the_analytic_eigenvalue(h):
    """One group, homogeneous 40 cm slab, Marshak ends: k = nuSf / (Sa + D B^2)
    with D B tan(B H / 2) = 1/2. NEM: 0.017 pcm at 10 cm, 3e-4 pcm at 5 cm;
    FD at the same nodes: +898 and +227 pcm."""
    H, D, sa, nsf = 40.0, 1.2, 0.03, 0.04
    B = brentq(lambda b: D * b * np.tan(b * H / 2) - 0.5, 1e-9, np.pi / H - 1e-12)
    k_exact = nsf / (sa + D * B * B)
    nz = int(H / h)
    st = 1.0 / (3.0 * D)
    c = dict(st=np.full((1, nz), st), nsf=np.full((1, nz), nsf),
             ss=np.full((1, 1, nz), st - sa), chi=np.ones((1, nz)), h=h)
    k, its = _nodal_k(c, "diffusion")
    assert its > 0
    assert abs(k - k_exact) * 1e5 < (0.05 if h == 10.0 else 0.002)
    assert abs(_fd_k(c, "diffusion") - k_exact) * 1e5 > 200.0     # the feature matters


@pytest.mark.parametrize("kind", ["diffusion", "sp3"])
def test_nem_two_group_rodded_column_converges_at_fourth_order(kind):
    """Takeda model 1 data, reflector / core / rod / core / reflector (10 cm
    each), vacuum ends, against fine-mesh FD (h = 0.1, 0.05 cm, Richardson).
    NEM at 5 cm nodes: +2.6 (diffusion) / +10.2 (SP3) pcm; 10 -> 5 cm cuts the
    error by more than 2^3. FD at 5 cm: +367 / +600 pcm."""
    regions = [("refl", 10), ("core", 10), ("rod", 10), ("core", 10), ("refl", 10)]
    k1 = _fd_k(_column(regions, 0.1), kind)
    k2 = _fd_k(_column(regions, 0.05), kind)
    k_ref = k2 + (k2 - k1) / 3.0
    err = {}
    for h in (10.0, 5.0):
        k, its = _nodal_k(_column(regions, h), kind)
        assert its > 0
        err[h] = (k - k_ref) * 1e5
    assert abs(err[5.0]) < 15.0
    assert abs(err[10.0]) / abs(err[5.0]) > 8.0
    assert abs(_fd_k(_column(regions, 5.0), kind) - k_ref) * 1e5 > 300.0


@pytest.mark.parametrize("flux, kept", [
    ((1.0, 0.5, -0.6, -0.2), (True, True, False, False, False)),
    ((1.0, -0.2, 0.5, 0.3), (True, True, True, True, True))])
def test_a_face_without_a_drift_keeps_the_two_point_current(flux, kept):
    """Negative fluxes along a column (diamond difference in coarse reflector
    cells): the drift reproduces the target current wherever the two fluxes
    sum to > 0; the other faces and an end with a flux <= 0 keep the two-point
    current. In the second column the one-sided form would divide by the
    negative flux. Broken (divisors clipped to 1e-300, until 2026-12-28):
    bands of 1e299."""
    widths, D = np.array([2.0, 3.0, 2.0, 1.0]), np.array([[0.05, 0.05, 0.05]])
    f = np.array([flux])
    target = np.array([[-0.1, 0.4, 0.3, -0.2, 0.1]])
    two_point = np.concatenate([[[0.0]], D * (f[:, :-1] - f[:, 1:]), [[0.3]]], axis=1)
    expected = np.where([kept], target, two_point)
    for conductance in (None, D):
        d, lo, up = drift_bands(target, two_point, f, widths, conductance)
        assert max(abs(x).max() for x in (d, lo, up)) < 10.0
        leak = d * f
        leak[:, 1:] += lo * f[:, :-1]
        leak[:, :-1] += up * f[:, 1:]
        np.testing.assert_allclose(leak, np.diff(expected - two_point, axis=1) / widths, atol=1e-14)


@pytest.mark.parametrize("pins, blocks", [(24, 3), (24, 1), (25, "auto"), (24, None)])
def test_coarse_reflector_with_negative_fluxes_does_not_overflow(pins, blocks):
    """The outer corner of C5G7-3D (24 x 24 pins, 2 cells per pin, S2x8, NEM):
    252 cells have a negative fast flux. Broken (see above): "Singular matrix"
    on the second outer. With 3 x 3 CMFD blocks it converges in 16 outers. The
    solver goes over to them by itself from b = 1, and from the 4 x 4 of "auto"
    to 8 x 8 where neither divides the mesh (25 pins: 50 cells, 23 outers). Broken (None, no fallback): the CMFD step is
    rejected on every outer and 30 do not converge."""
    from garnet import Grid
    from garnet.benchmarks.c5g7 import build_c5g7_3d
    from garnet.cart_2d1d import CartSN2D1DSolver
    p = build_c5g7_3d("unrodded", refine=2, dz=7.14, full_core=False)
    n = 2 * pins
    mm = np.asarray(p.material_map)[-n:, -n:, :]
    h = [L / m for L, m in zip(p.grid.size, p.grid.shape)]
    s = CartSN2D1DSolver(Grid(shape=mm.shape, size=tuple(x * m for x, m in zip(h, mm.shape))),
                         p.materials, mm, axial_bc=("reflective", "vacuum"), n_polar=2, n_azi=8,
                         axial_discretization="nodal", cmfd_coarsening=blocks or 1)
    if blocks is None:
        s.CMFD_FALLBACK = None
    r = s.solve(tol_k=1e-6, tol_source=1e-5, max_outer=30)
    assert np.asarray(r.flux)[0].min() < 0.0
    if blocks is None:
        assert not r.converged and s.cmfd_undefined_drift == 30
        return
    assert r.converged and s.cmfd_blocks == {24: 3, 25: 8}[pins]
    assert s.cmfd_undefined_drift == (blocks != 3)
    assert r.k_eff == pytest.approx({24: 0.2588876, 25: 0.3084456}[pins], abs=5e-6)
