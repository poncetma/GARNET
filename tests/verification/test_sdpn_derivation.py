"""Pin the SDPN coefficient tables to first principles.

The SDPN c^(m)/g tables cannot be validated by internal-consistency tests (k_inf,
dense eigensolve) -- those pass for *any* tables. Both real bugs found so far
were coefficient errors: the paper's SDP2 c^(1) sign typo (A.3), and the paper's
SDP3 c rows 2-3 (wrong in the paper AND in the authors' FEMFFUSION code; garnet
carries independently re-derived values, see _SDPN_C in garnet/spn.py).

Two tiers:
  * fast numpy-only checks, run in every install (review 2026-12-15, section
    7: the module-level importorskip("sympy") used to skip them too, and sympy
    was not in the test extra): rank-1 c^(1), the signature entries that
    distinguish the corrected tables from the paper's printed ones, the rows
    and the Marshak row SDP_N shares with SP_N, the diagonal similarity of
    SDP1/SDP2 (none for SDP3), the full SDP2 table as exact fractions, and a
    tight SDP2 k pin (a small heterogeneous vacuum problem to 1e-10);
  * a full from-scratch sympy re-derivation following the paper's own
    recipe: half-range moments of the slab PN system (Eq. 34), odd-moment
    elimination, U-transform (Eq. 13) with D = diag(1/(4j-1)) Sigma^-1, and the
    Marshak condition (Eq. 44). The machinery reproduces the paper's SDP1/SDP2
    tables and every Marshak g exactly, so a mismatch at SDP3 is a paper error,
    not a derivation-convention difference. Only these tests need sympy (in
    the ``test`` extra since 2026-12-16); without it they skip alone.

Broken on purpose (2026-12-16, review wave 3 D), the new fast checks: the
SDP2 k pin (1.0428955583082267, measured at tol_k 1e-13; tol_k 1e-10 gives it
to 8e-13) misses by 1.0e-3 with the paper's -32/33 typo, 1.9e-4 with the SP5
closure row in c^(2), 3.8e-5 with SP5's 9/25 in c^(3), 2.4e-5 with g[1][0]
-2/21 -> -0.1, 4.5e-6 with c^(2)[1][1] 5/9 -> 0.556 and 4.1e-8 with g[2][2]
287/495 -> 0.58 (all against the 1e-10 tolerance; the typo case is kept below
as a parametrized negative control); each of those edits also fails the
exact-fraction SDP2 table; the shared-row check fails with the SP5 closure
row copied into a non-closure row, and the similarity check with SDP2's
c^(2) (2,1) entry changed alone.
"""

from fractions import Fraction

import numpy as np
import pytest

from garnet.operator import _SDPN_C, _SDPN_G, _SPN_C, _SPN_G, _diag_similarity


def _sympy():
    """sympy for the symbolic tier only: a numpy-only install still runs the
    fast checks above it."""
    return pytest.importorskip("sympy")


# ------------------------------------------------------------- fast invariants

@pytest.mark.parametrize("N", [1, 2, 3])
def test_c1_is_rank_one(N):
    """Fission depends only on phi0, so c^(1) = src (x) (V^-1 row 0)."""
    c1 = np.array(_SDPN_C[N][0], dtype=float)
    outer = np.outer(c1[:, 0], c1[0] / c1[0, 0])
    assert np.allclose(c1, outer, atol=1e-14)


def test_signature_entries_of_corrected_tables():
    """The entries where the corrected tables differ from the paper's printed
    appendix -- guards against 'fixing them back' to match the paper."""
    # SDP2 (A.3 typo): closure source weight is +32/33, not -32/33.
    assert _SDPN_C[2][0][2][0] == pytest.approx(32.0 / 33.0)
    # SDP3 (A.6 rows 2-3 wrong in paper and FEMFFUSION): true closure weights.
    assert _SDPN_C[3][0][2][0] == pytest.approx(200.0 / 429.0)   # not 8/15
    assert _SDPN_C[3][0][3][0] == pytest.approx(-16.0 / 13.0)    # not -176/125
    # True SDP3 c^(4) has a nonzero (2,3) coupling the paper's pattern lacks.
    assert _SDPN_C[3][3][2][3] == pytest.approx(3.0 / 77.0)
    assert _SDPN_C[3][3][3][3] == pytest.approx(5.0 / 7.0)       # not 143/175


@pytest.mark.parametrize("N", [1, 2, 3])
def test_sdpn_shares_the_spn_rows_but_not_the_closure(N):
    """The half-range correction lives in the closure rows: rows 0 .. min(N,
    2) - 1 of every c^(m) are the SP_N rows (SDP1/SDP2: all but the last;
    SDP3: rows 0-1, its rows 2-3 re-derived), and the Marshak g row 0 is the
    SP_N one (the phi0 half-range current). The closure row of c^(1) is NOT
    the SP_N row (else the table would be SP_N relabelled)."""
    sdp, spn = _SDPN_C[N], _SPN_C[N]
    for m in range(N + 1):
        for i in range(min(N, 2)):
            np.testing.assert_allclose(sdp[m][i], spn[m][i], rtol=0, atol=1e-15,
                                       err_msg=f"SDP{N} c^({m + 1}) row {i}")
    np.testing.assert_allclose(_SDPN_G[N][0], _SPN_G[N][0], rtol=0, atol=1e-15)
    assert np.abs(np.subtract(sdp[0][N], spn[0][N])).max() > 0.1


def test_sdp1_and_sdp2_admit_a_diagonal_similarity_sdp3_none():
    """The symmetrizing similarity the SDP_N CG path relies on
    (garnet.spn._diag_similarity): r_i c^(m)_ij / r_j symmetric for every m
    for SDP1/SDP2; SDP3's c^(4) (2,3) = 3/77 against (3,2) = 0 admits none."""
    for N in (1, 2):
        r = _diag_similarity(_SDPN_C[N])
        assert r is not None, N
        for cm in _SDPN_C[N]:
            s = np.diag(r) @ np.array(cm) @ np.diag(1.0 / np.array(r))
            np.testing.assert_allclose(s, s.T, rtol=1e-13, atol=1e-15)
    assert _diag_similarity(_SDPN_C[3]) is None


F = Fraction
#: the SDP2 tables of Carreno et al. (2024) Eq. (A.3)/(A.4), with the c^(1)
#: closure entry's sign corrected (+32/33, see garnet/spn.py), as exact fractions
SDP2_C = [[[F(1), F(-2, 3), F(8, 15)],
           [F(-2, 3), F(4, 9), F(-16, 45)],
           [F(32, 33), F(-64, 99), F(256, 495)]],
          [[0, 0, 0],
           [0, F(5, 9), F(-4, 9)],
           [0, F(-80, 99), F(64, 99)]],
          [[0, 0, 0],
           [0, 0, 0],
           [0, 0, F(36, 55)]]]
SDP2_G = [[F(1, 2), F(-1, 8), F(1, 16)],
          [F(-2, 21), F(31, 126), F(-59, 1260)],
          [F(8, 33), F(-38, 99), F(287, 495)]]


def test_the_sdp2_tables_entry_by_entry():
    """Every SDP2 c^(m) and g entry against its exact fraction (the default
    install's guard; the symbolic re-derivation needs sympy)."""
    for m in range(3):
        np.testing.assert_allclose(np.array(_SDPN_C[2][m], float),
                                   np.array(SDP2_C[m], float), rtol=0, atol=1e-15,
                                   err_msg=f"SDP2 c^({m + 1})")
    np.testing.assert_allclose(np.array(_SDPN_G[2], float), np.array(SDP2_G, float),
                               rtol=0, atol=1e-15, err_msg="SDP2 Marshak g")


#: k_eff of _pin_model() with "sdp2", computed 2026-12-16 (CPU, tol_k 1e-13;
#: tol_k 1e-10 gives it to 8e-13). sp5 1.0428676417, sdp3 1.0428922572,
#: sp3 1.0427538558, diffusion 1.0349971017 on the same problem.
SDP2_PIN_K = 1.0428955583082267


def _pin_model():
    """Two groups, a 20 x 20 cm fuel corner in a 30 x 30 cm reflector, 5 cm
    cells, vacuum on the outer x and y faces: heterogeneous (the closure rows
    act) with vacuum faces (the coupled Marshak g acts)."""
    from garnet import Material, Model
    fuel = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                    nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                    total=[0.24, 0.83])
    refl = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]],
                    total=[0.26, 1.11])
    return (Model(size=(30.0, 30.0), cells=(6, 6)).fill(refl)
            .add_box(fuel, x=(0, 20), y=(0, 20))
            .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum")))


def _sdp2_k():
    return _pin_model().steady("sdp2", device="cpu", tol_k=1e-13, tol_source=1e-12, inner_rtol_floor=1e-13).k_eff


def test_sdp2_k_pin():
    """The tight default pin of the SDP2 tables through the solver: k to 1e-10
    (the smallest table edit tried, g[2][2] 287/495 -> 0.58, moves it 4.1e-8;
    module docstring)."""
    assert _sdp2_k() == pytest.approx(SDP2_PIN_K, rel=0, abs=1e-10)


@pytest.mark.parametrize("edit", ["paper c1 sign typo", "SP5 closure row in c2"])
def test_sdp2_k_pin_catches_a_table_error(monkeypatch, edit):
    """Negative controls of the pin, run every time: the paper's printed
    -32/33 (measured -1.0e-3) and SP5's closure row in c^(2) (+1.9e-4)."""
    import copy
    table = copy.deepcopy(_SDPN_C[2])
    if edit == "paper c1 sign typo":
        table[0][2][0] = -32.0 / 33.0
    else:
        table[1][2] = list(_SPN_C[2][1][2])
    monkeypatch.setitem(_SDPN_C, 2, table)
    assert abs(_sdp2_k() - SDP2_PIN_K) > 1e-4


# ------------------------------------------------- full re-derivation (sympy)

def _derive(N, collision=None):
    """Re-derive (c^(m) list, g) for SDPN order N from the paper's Eq. (34).

    Every Legendre order l keeps its own collision cross section S_l (the P_l
    removal Sigma_t - Sigma_s,l of anisotropic scattering); ``collision(l,
    Sig)`` overrides which symbol multiplies phi_l (a deliberate break for
    test_tables_hold_for_per_order_cross_sections)."""
    sp = _sympy()
    R = sp.Rational
    x = sp.Symbol('x')
    M, L = N + 1, 2 * N + 1
    C = {(n, l): sp.integrate(sp.legendre(n, 2 * x - 1) * sp.legendre(l, x),
                              (x, 0, 1))
         for n in range(M) for l in range(L + 2)}

    def Cpm(n, l, s):
        return C[(n, l)] if s > 0 else (-1) ** (n + l) * C[(n, l)]

    dphi = [sp.Symbol(f'dphi{l}') for l in range(L + 1)]
    phi = [sp.Symbol(f'phi{l}') for l in range(L + 1)]
    Sig = [sp.Symbol(f'S{l}') for l in range(L + 1)]
    q = sp.Symbol('q')

    def eq(n, s):
        e = -R(1, 2) * Cpm(n, 0, s) * q
        for l in range(L + 1):
            dc = R(1, 2) * ((l + 1) * Cpm(n, l + 1, s)
                            + (l * Cpm(n, l - 1, s) if l > 0 else 0))
            sig_l = Sig[l] if collision is None else collision(l, Sig)
            e += dc * dphi[l] + R(2 * l + 1, 2) * Cpm(n, l, s) * sig_l * phi[l]
        return sp.expand(e)

    sums = [sp.expand(eq(n, 1) + eq(n, -1)) for n in range(M)]
    difs = [sp.expand(eq(n, 1) - eq(n, -1)) for n in range(M)]
    even_eqs = [sums[n] if n % 2 == 0 else difs[n] for n in range(M)]
    odd_eqs = [difs[n] if n % 2 == 0 else sums[n] for n in range(M)]

    # odd-moment closure y_j = Sigma_{2j+1} phi_{2j+1} = -K_j . grad(phi_even)
    y = [sp.Symbol(f'y{j}') for j in range(M)]
    oe = [sp.expand(e.subs({phi[2 * j + 1]: y[j] / Sig[2 * j + 1]
                            for j in range(M)})) for e in odd_eqs]
    sol = sp.solve(oe, y, dict=True)[0]
    K = sp.Matrix(M, M, lambda j, i: -sp.expand(sol[y[j]]).coeff(dphi[2 * i]))

    V = sp.zeros(M, M)
    for m in range(1, M):
        V[m - 1, m - 1] = 2 * m - 1
        V[m - 1, m] = 2 * m
    V[M - 1, M - 1] = 2 * M - 1
    Vinv = V.inv()

    # closure rows are proportional to U rows: K V^-1 = diag(kappa), kappa the
    # paper's diffusion constants 1/(4j+3)
    KV = K * Vinv
    for j in range(M):
        for m in range(M):
            expected = R(1, 4 * (j + 1) - 1) if m == j else 0
            assert sp.simplify(KV[j, m] - expected) == 0
    kappa = [KV[j, j] for j in range(M)]

    Ep = sp.Matrix(M, M, lambda n, j: even_eqs[n].coeff(dphi[2 * j + 1]))
    Rm = sp.Matrix(M, M, lambda n, l: sp.simplify(
        even_eqs[n].coeff(phi[2 * l]) / Sig[2 * l]))
    s = sp.Matrix(M, 1, lambda n, _: -even_eqs[n].coeff(q))

    W = sp.Matrix(M, M, lambda n, j: Ep[n, j] * kappa[j])
    T = sp.diag(*[R(1, 4 * (j + 1) - 1) for j in range(M)]) * W.inv()
    TR = T * Rm
    c = [sp.Matrix(M, M, lambda i, j: TR[i, m] * Vinv[m, j]) for m in range(M)]

    # Marshak: P phi_even + Q phi_odd = 0, phi_odd = -(D dU/dx) -> g = Q^-1 P V^-1
    P = sp.Matrix(M, M, lambda n, i: R(4 * i + 1, 2) * C[(n, 2 * i)])
    Q = sp.Matrix(M, M, lambda n, j: R(4 * j + 3, 2) * C[(n, 2 * j + 1)])
    g = Q.inv() * P * Vinv
    return c, g


@pytest.mark.slow
@pytest.mark.parametrize("N", [1, 2, 3])
def test_tables_match_first_principles(N):
    c, g = _derive(N)
    M = N + 1
    for m in range(M):
        derived = np.array(c[m].tolist(), dtype=float)
        assert np.allclose(derived, np.array(_SDPN_C[N][m], dtype=float),
                           atol=1e-14), f"SDP{N} c^({m+1}) mismatch"
    derived_g = np.array(g.tolist(), dtype=float)
    assert np.allclose(derived_g, np.array(_SDPN_G[N], dtype=float),
                       atol=1e-14), f"SDP{N} Marshak g mismatch"


@pytest.mark.parametrize("N", [1, 2, 3])
def test_tables_hold_for_per_order_cross_sections(N):
    """The SDPN U-form slots hold for a separate Sigma_l per Legendre order,
    i.e. for anisotropic scattering (Sigma_l = Sigma_t - Sigma_s,l): with S_l
    symbolic in every collision term, the closure gives D_j = 1/((4j+3)
    S_{2j+1}) (the K V^-1 = diag(1/(4j+3)) check inside _derive) and every
    even-moment reaction is a numeric table times S_{2m} -- the derived c^(m)
    and the Marshak g carry no symbol. This is what lets
    SDPNEigenSolver(anisotropic_scattering=True) put Sigma_t - Sigma_s,l in
    those slots for SDPN as for SPN. Broken on purpose: if the order-2
    collision term used S_0 instead of S_2, c^(2) would keep S_0/S_2 (asserted
    below)."""
    c, g = _derive(N)
    for m, cm in enumerate(c):
        assert not cm.free_symbols, (N, m, cm.free_symbols)
    assert not g.free_symbols
    broken, _ = _derive(N, collision=lambda l, Sig: Sig[0] if l == 2 else Sig[l])
    assert any(cm.free_symbols for cm in broken)
