"""SP3 (and SP_N) with P0-P3 scattering anisotropy against semi-analytic solutions.

Reference: Babcsany and Kis, Ann. Nucl. Energy 148 (2020) 107671 -- one-group
homogeneous slab, infinite cylinder and sphere, coupled Marshak vacuum
(garnet.benchmarks.sp3_semianalytic), plus an independent slab P_N solution of
any odd order (in one dimension SP_N = P_N) for SP5/SP7.

Two layers:

* the reference module reproduces every number the paper publishes (k, the
  critical sizes to 1e-6 cm, the bucklings and the Appendix A amplitudes), and
  misses them when its Marshak coefficients, its moment coupling or its P2/P3
  anisotropy are broken;
* GARNET's SP3 (Cartesian slab; r-z cylinder with the coupled Marshak
  boundary, ``marshak_vacuum=True``) and SP5/SP7 slabs with
  ``anisotropic_scattering=True`` converge to it at second order in k and in
  the phi0 and phi2 cell averages.

The configurations of the convergence checks are the paper's critical slab
(43.003868 cm) and critical cylinder (R = 33.791853 cm): leaky enough that
dropping the P3 moment moves k by about 1 pcm (on the paper's 1 m slab it moves
it by 0.3 pcm, below its own 6-digit print). Measured 2026-12-07 at 100 / 200 /
400 / 800 cells (k error, max phi0 / phi2 cell-average error relative to the
moment's maximum):

    critical slab     +3.076 / +0.775 / +0.194 / +0.0485 pcm; phi2 1.6e-2 ... 2.6e-4
    critical cylinder +1.247 / +0.313 / +0.078 / +0.0196 pcm; phi2 9.7e-3 ... 1.6e-4

Deliberate breaks at 800 cells (worst ratio to a bound below; all fail): P3
dropped 11.8x (slab) / 15.8x (cylinder) on k, 13x / 18x on phi2; P2 dropped
75x / 141x; P2 and P3 dropped 64x / 126x; Sigma_3 taken from Sigma_1 (index
bug) 74x / 101x; per-moment Robin vacuum instead of coupled Marshak 1400x / 2000x;
the r-z Marshak face without its metric weight R about 3.6e5x.
"""

import numpy as np
import pytest

from garnet import Grid, Material
from garnet.benchmarks import sp3_semianalytic as sa
from garnet.solver import Fields, SDP2EigenSolver, SDP3EigenSolver, SP5EigenSolver, \
    SP7EigenSolver
from garnet.solver import _SP3Block as SP3Block  # the deprecated block

TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
M = sa.medium(sa.TABLE1)
P = sa.PUBLISHED
S = sa.TABLE1["sigma_s"]


def _material(data=sa.TABLE1, moments=None):
    st = data["sigma_t"]
    ss = list(data["sigma_s"]) if moments is None else list(moments)
    return Material(diffusion=[1.0], sigma_a=[st - ss[0]], nu_sigma_f=[data["nu_sigma_f"]],
                    total=[st], sigma_s_moments=np.array(ss).reshape(-1, 1, 1))


def _grid_bc(geometry, size, n):
    if geometry == "slab":
        return (Grid((n, 1, 1), (size, 1.0, 1.0)),
                (("vacuum", "vacuum"), "reflective", "reflective"))
    return (Grid((n, 1, 1), (size, 1.0, 1.0), geometry="cylindrical"),
            (("reflective", "vacuum"), "reflective", "reflective"))


def _solve(geometry, size, n, cls=SP3Block, material=None, **kw):
    grid, bc = _grid_bc(geometry, size, n)
    if geometry == "cylinder":
        kw.setdefault("marshak_vacuum", True)
    s = cls(grid, material or _material(), bc=bc, device="cpu",
            anisotropic_scattering=True, **kw)
    r = s.solve(**TIGHT)
    return r.k_eff, s


def _moment_errors(geometry, size, n, s, ref):
    """Max |phi0| and |phi2| cell-average errors relative to each moment's
    maximum, after matching the phi0 normalization (least squares)."""
    u = np.asarray(s.state[0])
    phi0, phi2 = (u[0] - 2.0 * u[1]).ravel(), u[1].ravel()
    h = size / n
    lo = np.arange(n) * h - (0.5 * size if geometry == "slab" else 0.0)
    r0 = ref.cell_average(ref.phi0, lo, lo + h)
    r2 = ref.cell_average(ref.phi2, lo, lo + h)
    c = np.dot(r0, phi0) / np.dot(phi0, phi0)
    return (np.abs(c * phi0 - r0).max() / np.abs(r0).max(),
            np.abs(c * phi2 - r2).max() / np.abs(r2).max())


# ------------------------------------------------------- reference module

@pytest.mark.parametrize("geometry", sa.GEOMETRIES)
def test_module_reproduces_the_published_solutions(geometry):
    sol = sa.solve(M, geometry, P[geometry]["size"])
    assert abs(sol.k - P[geometry]["k"]) < 5e-6                      # printed to 1e-5
    assert abs(sa.critical_size(M, geometry) - P[geometry]["critical_size"]) < 5e-7
    assert abs(sol.B[0].real - P["B1"]) < 5e-7 and abs(sol.B[0].imag) < 1e-12
    assert abs(sol.B[1].imag - P["B2_imag"]) < 5e-5 and abs(sol.B[1].real) < 1e-12
    # Appendix A: phi0 = A f1 + B f2 (B/A), phi2 = C f1 + D f2 scaled to
    # max|phi2| = 1 on its own (see the module docstring). Measured agreement
    # 2e-7 .. 4e-6 relative, except the sphere's C and D at 6e-6 (the paper's
    # sphere normalization is itself approximate: A = 1.00016): 1e-5 here.
    A, B, C, D = P["appendix"][geometry]
    R = sol.size / 2 if geometry == "slab" else sol.size
    p2max = max(abs(sol.phi2(np.array([0.0, R]))))
    assert sol.A_phi0[1].real == pytest.approx(B / A, rel=1e-5)
    assert sol.A_phi2[0].real / p2max == pytest.approx(C, rel=1e-5)
    assert sol.A_phi2[1].real / p2max == pytest.approx(D, rel=1e-5)


def test_module_reproduces_capilla():
    assert abs(sa.eigenvalue(sa.medium(sa.CAPILLA), "slab", 2.0) - P["capilla"]["k"]) < 5e-7


@pytest.mark.parametrize("data,size", [(sa.TABLE1, 100.0), (sa.CAPILLA, 2.0)])
def test_independent_pn_slab_equals_the_uform_sp3(data, size):
    """The first-order P3 moment system with half-range Marshak integrals (no
    U-form, no tables) gives the U-form SP3 eigenvalue to round-off."""
    m = sa.medium(data)
    assert sa.pn_slab_eigenvalue(m, size, 3) == pytest.approx(
        sa.eigenvalue(m, "slab", size), abs=1e-12)


@pytest.mark.parametrize("brk", ["marshak sign", "marshak 7/24", "no P2/P3", "coupling sign"])
def test_module_breaks_miss_the_published_numbers(monkeypatch, brk):
    """Measured: Marshak off-diagonal sign -> critical slab 42.975992 cm;
    7/24 -> 1/2 -> 43.052810; P2/P3 dropped -> 43.011766 (its k, 1.1779854,
    still rounds to the published 1.17799: the critical sizes are the sharp
    check); coupling +4/9 a^2 -> k 1.177853."""
    m = M
    if brk == "marshak sign":
        monkeypatch.setattr(sa, "MARSHAK", ((0.5, 0.125), (0.125, 7.0 / 24.0)))
    elif brk == "marshak 7/24":
        monkeypatch.setattr(sa, "MARSHAK", ((0.5, -0.125), (-0.125, 0.5)))
    elif brk == "no P2/P3":
        m = sa.SP3Medium(M.sigma_t, S[:2], M.nu_sigma_f)
    else:
        def flipped(mm, k):
            a = mm.sigma_n(0) - mm.nu_sigma_f / k
            b = 4.0 / 9.0 * a + 5.0 / 9.0 * mm.sigma_n(2)
            r = np.roots([mm.D1 * mm.D2, mm.D1 * b + mm.D2 * a, a * b + 4.0 / 9.0 * a * a])
            r = np.sort(np.real_if_close(r).astype(complex))[::-1]
            return r[0], r[1], a, b
        monkeypatch.setattr(sa, "bucklings", flipped)
        assert abs(sa.eigenvalue(m, "slab", 100.0) - P["slab"]["k"]) > 1e-4
        return
    assert abs(sa.critical_size(m, "slab") - P["slab"]["critical_size"]) > 5e-3


# ---------------------------------------------------------- GARNET SP3

CASES = {"slab": (P["slab"]["critical_size"], 0.1, 1e-5, 5e-4),
         "cylinder": (P["cylinder"]["critical_size"], 0.05, 4e-6, 3.5e-4)}


@pytest.mark.parametrize("geometry", ["slab", "cylinder"])
def test_sp3_converges_to_the_semianalytic_solution(geometry):
    """Critical slab / cylinder, P3 anisotropy, coupled Marshak: k and both
    moments converge at second order (ratios measured 3.97-4.00); bounds at
    800 cells are about twice the measured errors (module docstring)."""
    size, k_bound, phi0_bound, phi2_bound = CASES[geometry]
    ref = sa.solve(M, geometry, size)
    dk = {}
    for n in (200, 400, 800):
        k, s = _solve(geometry, size, n)
        dk[n] = (k - ref.k) * 1e5
    assert dk[200] / dk[400] > 3.5 and dk[400] / dk[800] > 3.5, dk
    assert abs(dk[800]) < k_bound, dk
    e0, e2 = _moment_errors(geometry, size, 800, s, ref)
    assert e0 < phi0_bound and e2 < phi2_bound, (e0, e2)


@pytest.mark.parametrize("geometry", ["slab", "cylinder"])
@pytest.mark.parametrize("brk", ["no P3", "no P2", "no P2/P3", "Sigma3 from Sigma1",
                                 "per-moment Robin"])
def test_sp3_breaks_fail(monkeypatch, geometry, brk):
    """Each defect exceeds a bound of the convergence test by more than 3x
    at 800 cells (measured margins in the module docstring)."""
    size, k_bound, _, phi2_bound = CASES[geometry]
    kw, material = {}, None
    if brk == "no P3":
        material = _material(moments=[S[0], S[1], S[2], 0.0])
    elif brk == "no P2":
        material = _material(moments=[S[0], S[1], 0.0, S[3]])
    elif brk == "no P2/P3":
        material = _material(moments=S[:2])
    elif brk == "Sigma3 from Sigma1":
        orig = Fields.sigma_moment
        monkeypatch.setattr(Fields, "sigma_moment",
                            lambda self, order: orig(self, 1 if order == 3 else order))
    else:
        kw["marshak_vacuum"] = False
    ref = sa.solve(M, geometry, size)
    k, s = _solve(geometry, size, 800, material=material, **kw)
    _, e2 = _moment_errors(geometry, size, 800, s, ref)
    worst = max(abs(k - ref.k) * 1e5 / k_bound, e2 / phi2_bound)
    assert worst > 3.0, (brk, worst)


def test_rz_marshak_face_weight_break_fails(monkeypatch):
    """The coupled Marshak term on the r-z outer face carries the face's metric
    weight R (as the stencil's Robin faces do). Weight 1 instead of R misses
    the critical cylinder by about 17,900 pcm."""
    from garnet import spn
    orig = spn._marshak_faces

    def unweighted(xp, grid, bc, D_list, g, active=None, mask_bc=None):
        out = orig(xp, grid, bc, D_list, g, active, mask_bc)
        n, R = grid.shape[0], grid.size[0]
        return [(i, K / R if int(i[0][0]) == n - 1 else K) for i, K in out]

    # (the blocks reach it through spn._vacuum_blocks since 2026-12-15)
    monkeypatch.setattr(spn, "_marshak_faces", unweighted)
    size, k_bound, _, _ = CASES["cylinder"]
    k, _ = _solve("cylinder", size, 800)
    assert abs(k - sa.eigenvalue(M, "cylinder", size)) * 1e5 > 3 * k_bound


@pytest.mark.parametrize("geometry", ["slab", "cylinder"])
def test_sp3_reproduces_the_papers_eigenvalue(geometry):
    """The paper's own configurations (1 m slab, R = 77.453155 cylinder): k
    rounds to the published 1.17799 at 800 cells."""
    k, _ = _solve(geometry, P[geometry]["size"], 800)
    assert abs(k - P[geometry]["k"]) < 5e-6


def test_sp3_capilla_isotropic():
    """Capilla's 2 cm slab (isotropic): +2.63 / +0.66 / +0.16 / +0.041 pcm at
    100-800 cells against the semi-analytic 0.65295618."""
    ref = sa.eigenvalue(sa.medium(sa.CAPILLA), "slab", 2.0)
    k, _ = _solve("slab", 2.0, 800, material=_material(sa.CAPILLA))
    assert abs(k - ref) * 1e5 < 0.1


@pytest.mark.parametrize("cls,N", [(SP5EigenSolver, 5), (SP7EigenSolver, 7)])
def test_higher_order_spn_converges_to_the_pn_slab(cls, N):
    """SP5 / SP7 on the critical slab with the P3 anisotropy (P4+ moments
    zero) against the independent slab P_N solution: +1.140 / +0.287 / +0.072
    (SP5) and +1.425 / +0.361 / +0.091 pcm (SP7) at 200 / 400 / 800 cells.
    Dropping P2/P3 misses by 6.5 pcm (> 40x the bound)."""
    size = P["slab"]["critical_size"]
    kref = sa.pn_slab_eigenvalue(M, size, N)
    dk = {n: (_solve("slab", size, n, cls=cls)[0] - kref) * 1e5 for n in (400, 800)}
    assert dk[400] / dk[800] > 3.5 and abs(dk[800]) < 0.15, dk
    kb, _ = _solve("slab", size, 800, cls=cls, material=_material(moments=S[:2]))
    assert abs(kb - kref) * 1e5 > 3 * 0.15


# ----------------------------------------------------------------- SDPN

def test_sdpn_anisotropic_slots_reduce_to_the_isotropic_model():
    """SDPN takes the same per-order slots (structure proven symbolically in
    test_sdpn_derivation.py::test_tables_hold_for_per_order_cross_sections).
    With only P0/P1 moments the anisotropic path is the isotropic model with
    D = 1/(3 Sigma_1), Sigma_l = Sigma_t; adding P2/P3 must move k."""
    size = P["slab"]["critical_size"]
    grid, bc = _grid_bc("slab", size, 200)
    st = sa.TABLE1["sigma_t"]
    iso = Material(diffusion=[1.0 / (3.0 * (st - S[1]))], sigma_a=[st - S[0]],
                   nu_sigma_f=[sa.TABLE1["nu_sigma_f"]], total=[st])
    k_iso = SDP2EigenSolver(grid, iso, bc=bc, device="cpu").solve(**TIGHT).k_eff
    k_p1 = SDP2EigenSolver(grid, _material(moments=S[:2]), bc=bc, device="cpu",
                           anisotropic_scattering=True).solve(**TIGHT).k_eff
    k_p3 = SDP2EigenSolver(grid, _material(), bc=bc, device="cpu",
                           anisotropic_scattering=True).solve(**TIGHT).k_eff
    assert k_p1 == pytest.approx(k_iso, abs=1e-11)
    assert abs(k_p3 - k_p1) * 1e5 > 1.0


def test_anisotropic_sdp3_avoids_the_congruence_path():
    """The SDP3 auto-CG congruence assumes one Sigma_t for all higher moments:
    an anisotropic zero-flux SDP3 must take the plain form (and run)."""
    grid = Grid((200, 1, 1), (P["slab"]["critical_size"], 1.0, 1.0))
    bc = (("zero-flux", "zero-flux"), "reflective", "reflective")
    s = SDP3EigenSolver(grid, _material(), bc=bc, device="cpu",
                        anisotropic_scattering=True)
    assert not s._symmetrize
    assert s.solve(tol_k=1e-9, tol_source=1e-8).converged
    with pytest.raises(ValueError, match="congruence"):
        SDP3EigenSolver(grid, _material(), bc=bc, device="cpu",
                        anisotropic_scattering=True, symmetrize=True)


def test_anisotropic_scattering_needs_the_true_total():
    grid = Grid((10, 1, 1), (10.0, 1.0, 1.0))
    m = Material(diffusion=[1.0], sigma_a=[0.01], nu_sigma_f=[0.02],
                 sigma_s_moments=np.array([0.4, 0.1]).reshape(-1, 1, 1))
    with pytest.raises(ValueError, match="total"):
        SP3Block(grid, m, bc="vacuum", device="cpu", anisotropic_scattering=True)
