"""2D/1D on Cartesian planes (garnet.cart_2d1d).

References independent of the batched sweep: GARNET's single-plane
wavefront S_N (garnet.sn.SNTransportSolver) for the sweep and its currents,
and its 2D eigenvalue for the z-invariant limit.

Negative controls (scratch negcart.py, 2026-12-01): the y streaming term of
the diamond-difference update replaced by the x one -> sweep test misses by
0.65 (tolerance 1e-13 relative); the -x current family's sign flipped -> 2.7;
group transfer dropped -> z-invariant k off by 78,000 pcm (tolerance 2e-9);
nodal drift zeroed -> the FD answer, -194 pcm at 2.5 cm (tolerance 15).
"""

import warnings

import numpy as np
import pytest

from garnet import Grid, Material
from garnet.backend import asnumpy
from garnet.cart_2d1d import CartSN2D1DSolver, CartesianPlanes
from garnet.sn import SNTransportSolver


def _materials():
    def mat(st, ss, nsf):
        st, ss = np.array(st), np.array(ss)
        return Material(diffusion=1 / (3 * st), sigma_a=st - ss.sum(axis=1),
                        nu_sigma_f=np.array(nsf), sigma_s=ss, total=st,
                        chi=np.array([1.0, 0.0]))
    return [mat([0.22, 1.0], [[0.19, 0.022], [0.0, 0.88]], [0.009, 0.29]),
            mat([0.25, 1.6], [[0.19, 0.056], [0.0, 1.57]], [0.0, 0.0]),
            mat([0.085, 0.22], [[0.068, 6e-5], [0.0, 0.035]], [0.0, 0.0])]


def _lattice(nx=6, ny=5):
    mm = np.ones((nx, ny), int)
    mm[1:4, 1:4] = 0
    mm[4, 2] = 2
    return mm


def test_batched_sweep_matches_the_single_plane_sweep():
    """Every plane of the batched sweep equals garnet.sn's wavefront sweep of
    that plane alone (scalar flux and the four face-current families), for
    random sources and plane-dependent materials."""
    mats = _materials()
    nx, ny, nz, h = 6, 5, 3, 1.3
    rng = np.random.default_rng(4)
    maps = [_lattice(nx, ny), np.roll(_lattice(nx, ny), 1, axis=0), np.ones((nx, ny), int)]
    st = np.stack([np.stack([np.array([m.total[g] for m in mats])[mm] for mm in maps])
                   for g in range(2)])                                    # (G, nz, nx, ny)
    planes = CartesianPlanes((nx, ny, nz), h, h, st, 0 * st, 0 * st, 0 * st,
                             [[None, None], [None, None]], n_polar=2, n_azi=8)
    q = rng.uniform(0.5, 2.0, (nz, nx, ny))
    for g in range(2):
        phi, J = planes._sweep_currents(g, q.ravel())
        phi = phi.reshape(nz, nx, ny)
        for k in range(nz):
            ref = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                                    maps[k].reshape(nx, ny, 1), n_polar=2, n_azi=8,
                                    require_fissile=False)
            p_ref, _, (Jx, Jy) = ref._sweep(q[k], ref.st[g], ref._zero_inc(), currents=True)
            np.testing.assert_allclose(asnumpy(phi[k]), asnumpy(p_ref), rtol=1e-13, atol=1e-14)
            for fam, ref_J in zip(J, (Jx[1:], -Jx[:-1], Jy[:, 1:], -Jy[:, :-1])):
                np.testing.assert_allclose(asnumpy(fam)[k], asnumpy(ref_J),
                                           rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("eigen", ["wielandt", "power"])
def test_z_invariant_reflective_layers_recover_the_2d_cartesian_solver(eigen):
    """Identical layers, reflective ends: no axial leakage, every plane is the
    2D problem of garnet.sn (diamond differencing, same quadrature)."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    k2 = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                           mm.reshape(nx, ny, 1), n_polar=2, n_azi=8).solve(
        tol_k=1e-11, tol_source=1e-10).k_eff
    for disc in ("fd", "nodal"):
        s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                             np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                             n_polar=2, n_azi=8, cmfd_eigen=eigen, axial_discretization=disc)
        r = s.solve(tol_k=1e-11, tol_source=1e-9)
        assert r.converged
        assert r.k_eff == pytest.approx(k2, abs=2e-9)


def test_a_diverging_cmfd_group_solve_rejects_the_step_instead_of_ending_the_solve():
    """Every CMFD group solve raises, as the "mg" BiCGStab did on the C5G7
    full core at one cell per pin (negative diamond-difference fluxes in the
    vacuum corners, residual 1.7e4, 2026-12-02): each CMFD step and the
    diffusion start are rejected, the outer iteration goes on unaccelerated
    and still reaches the 2D garnet.sn eigenvalue of the z-invariant case.
    Negative control (results/c5g7-fix/negative_control_group_solve.py): the
    pre-fix garnet.sn_2d1d lets the RuntimeError end the solve."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    k2 = SNTransportSolver(Grid((nx, ny, 1), (nx * h, ny * h, 1.0)), mats,
                           mm.reshape(nx, ny, 1), n_polar=2, n_azi=8).solve(
        tol_k=1e-11, tol_source=1e-10).k_eff

    def build():
        return CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                                np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                                n_polar=2, n_azi=8, cmfd_eigen="power")

    def diverging(A):
        def solve(b):
            raise RuntimeError("BiCGStab failed to converge (test)")
        return solve
    ok = build().solve(tol_k=1e-10, tol_source=1e-8)
    s = build()
    s._cmfd_solver = diverging
    r = s.solve(tol_k=1e-10, tol_source=1e-8, max_outer=2000)
    assert r.converged
    assert s.cmfd_group_solve_failures >= r.outer_iterations      # every step rejected
    assert r.outer_iterations > ok.outer_iterations + 2            # CMFD really bypassed (15 vs 10)
    assert r.k_eff == pytest.approx(k2, abs=1e-8)


def test_a_face_with_a_negative_flux_sum_rejects_the_cmfd_step_before_any_solve():
    """The drift J / (phi_s + phi_n) is undefined when phi_s + phi_n <= 0
    (diamond differencing in the C5G7 vacuum corners): StackedCMFD flags it
    and eigensolve returns the input untouched, ok = False, without a single
    shifted solve -- before the guard the matrix overflowed (1e30 / NaN) and
    FGMRES raised LinAlgError (job 468354, 2026-12-02). The flat flux with
    Marshak currents is defined, and the same face flipped back is defined.
    Negative controls (results/c5g7-fix/negative_control_undefined_drift.py):
    no flag in matrix() -> drift_defined() stays True; no check in
    eigensolve -> it runs shifted solves on the overflowed operator."""
    mats = _materials()
    mm = _lattice()
    nx, ny, nz, h = mm.shape + (3, 5.0)
    s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, 15.0)), mats,
                         np.repeat(mm[..., None], nz, axis=2), axial_bc="reflective",
                         n_polar=2, n_azi=8)
    c = s._device_cmfd()
    G, N = s.G, c.N
    J = [c.marshak_currents(g) for g in range(G)]
    ones = np.ones(N)
    flat = [c.matrix(g, ones, J[g]) for g in range(G)]
    assert c.drift_defined()
    _, k_flat, ok, _ = c.eigensolve(flat, [ones] * G, 1.0, 1e-6)
    assert ok and np.isfinite(k_flat)
    jb, s_, n_ = c._both[0]
    p = ones.copy()
    p[s_[0]] = p[n_[0]] = -0.5                    # one interior face, phi_s + phi_n = -1
    broken = [c.matrix(g, p, J[g]) for g in range(G)]
    assert not c.drift_defined()
    before = dict(c.iterations)
    phi0 = [p.copy() for _ in range(G)]
    out, k, ok, its = c.eigensolve(broken, phi0, 1.0, 1e-6)
    assert not ok and its == 0 and k == 1.0
    assert all(x is y for x, y in zip(out, phi0))
    assert c.iterations == before                  # no shifted solve, no FGMRES
    p[s_[0]] = p[n_[0]] = 0.5
    [c.matrix(g, p, J[g]) for g in range(G)]
    assert c.drift_defined()


@pytest.mark.parametrize("axial", ["diffusion", "sp3"])
def test_nodal_thick_layers_match_fd_thin_layers(axial):
    """A small, radially very leaky core (24 x 20 cm, k ~ 0.54) with 10 cm
    axial reflectors and a partial rod, vacuum ends: the nodal solve at
    2.5 cm layers agrees with FD extrapolated in the layer thickness (64 /
    128 layers, Richardson; increments 73 / 22 pcm at 32 / 64 / 128) where
    FD at 2.5 cm is far off. Measured (pcm): nodal +7.1 / +9.1 (diffusion /
    SP3; flux-shape transverse leakage +72 / +73), FD -245 / -194; at 5 cm
    layers nodal +71 / +62 (FD +50 / +163, by error cancellation)."""
    mats = _materials()
    nx, ny, h, H = 6, 5, 4.0, 40.0

    def run(nz, disc):
        zc = (np.arange(nz) + 0.5) * H / nz
        mm = np.repeat(_lattice(nx, ny)[..., None], nz, axis=2)
        mm[..., (zc < 10) | (zc > 30)] = 1
        mm[2, 2, zc > 20] = 2
        s = CartSN2D1DSolver(Grid((nx, ny, nz), (nx * h, ny * h, H)), mats, mm,
                             axial_bc="vacuum", n_polar=1, n_azi=8, axial_solver=axial,
                             axial_discretization=disc)
        r = s.solve(tol_k=1e-10, tol_source=1e-8)
        assert r.converged
        return r.k_eff
    k1, k2 = run(64, "fd"), run(128, "fd")
    ref = k2 + (k2 - k1) / 3.0
    assert abs(run(16, "nodal") - ref) * 1e5 < 15.0
    assert abs(run(16, "fd") - ref) * 1e5 > 100.0


def test_gpu_matches_cpu():
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    mats = _materials()
    nz = 4
    mm = np.repeat(_lattice()[..., None], nz, axis=2)
    mm[..., -1] = 1
    kw = dict(axial_bc="vacuum", n_polar=1, n_azi=8, axial_solver="sp3",
              axial_discretization="nodal")
    grid = Grid((6, 5, nz), (24.0, 20.0, 20.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu = CartSN2D1DSolver(grid, mats, mm, **kw).solve(tol_k=1e-11, tol_source=1e-9)
        gpu = CartSN2D1DSolver(grid, mats, mm, device="gpu", cmfd_solver="mg", **kw).solve(
            tol_k=1e-11, tol_source=1e-9)
    assert cpu.converged and gpu.converged
    assert gpu.k_eff == pytest.approx(cpu.k_eff, abs=2e-8)
    np.testing.assert_allclose(gpu.flux / gpu.flux.max(), cpu.flux / cpu.flux.max(),
                               rtol=1e-6, atol=1e-10)


def test_auto_drift_relaxation_converges_the_void_channel():
    """Takeda case 1 (void channel), 2.5 cm cells, 5 cm planes, nodal SP5:
    the lagged nodal drift oscillates with period 2 and grows in the void
    columns (near-singular thermal column problems). axial_drift_relaxation
    "auto" detects the non-contracting alternation and relaxes (0.65): 21
    outers, the same k as a fixed 0.65 relaxation; unrelaxed (the negative
    control) no convergence in 40 outers, k 27 pcm off. SP3: 13 outers with
    the switch against 19 without, same k."""
    from garnet.benchmarks.takeda import build_takeda1_cartesian
    p = build_takeda1_cartesian(case=1, refine=2, dz=5.0)

    def solve(axial, w):
        s = CartSN2D1DSolver(p.grid, p.materials, p.material_map, axial_bc="vacuum",
                             n_polar=2, n_azi=16, axial_solver=axial,
                             axial_discretization="nodal", axial_drift_relaxation=w)
        return s, s.solve(tol_k=1e-8, tol_source=1e-7, max_outer=40)
    s, auto = solve("sp5", "auto")
    assert auto.converged and s.drift_relaxation_switches == 1
    _, fixed = solve("sp5", 0.65)
    assert fixed.converged and auto.k_eff == pytest.approx(fixed.k_eff, abs=2e-7)
    _, plain = solve("sp5", 1.0)
    assert not plain.converged


@pytest.mark.parametrize("shape", [(6, 5, 3), (17, 40, 2)])
def test_gpu_fused_sweep_matches_the_wavefront_sweep(shape):
    """GPU: the fused CUDA sweep (one block per direction and plane, the
    anti-diagonals inside the kernel, atomic accumulation) equals the
    vectorized wavefront sweep -- scalar flux and the four current families --
    for random sources and plane-dependent materials, nx != ny."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    nx, ny, nz = shape
    rng = np.random.default_rng(7)
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
    zero = 0 * st
    kw = dict(n_polar=2, n_azi=16, device="gpu")
    fused = CartesianPlanes((nx, ny, nz), 1.1, 0.7, st, zero, zero, zero,
                            [[None, None], [None, None]], fused=True, **kw)
    vect = CartesianPlanes((nx, ny, nz), 1.1, 0.7, st, zero, zero, zero,
                           [[None, None], [None, None]], fused=False, **kw)
    q = rng.uniform(0.0, 3.0, nx * ny * nz)
    for g in range(2):
        pf, Jf = fused._sweep_currents(g, q)
        pv, Jv = vect._sweep_currents(g, q)
        np.testing.assert_allclose(pf, pv, rtol=1e-12, atol=1e-14)
        for a, b in zip(Jf, Jv):
            np.testing.assert_allclose(cp.asnumpy(a), cp.asnumpy(b), rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(cp.asnumpy(fused._sweep_dev(g, cp.asarray(q))[0]), pv,
                                   rtol=1e-12, atol=1e-14)


def _mixed_cell_case():
    """Fuel (explicit total), a transport-corrected moderator with an explicit
    total below its removal in group 1 (negative self-scatter, kept as the
    data say), the same moderator with total = 1/(3D) (clipped) and one with
    another explicit total, on a 5x4x2 lattice whose mixed cells cover every
    case of the tri S_N keep rule."""
    def mat(st, sa, ss, nsf, explicit):
        st = np.array(st)
        return Material(diffusion=1 / (3 * st), sigma_a=np.array(sa),
                        nu_sigma_f=np.array(nsf), sigma_s=np.array(ss),
                        total=st if explicit else None, chi=np.array([1.0, 0.0]))
    ss_mod = [[0.0, 0.06], [0.0, 0.85]]
    mats = [mat([0.22, 1.0], [0.008, 0.12], [[0.19, 0.022], [0.0, 0.88]], [0.009, 0.29], True),
            mat([0.05, 0.9], [0.001, 0.02], ss_mod, [0.0, 0.0], True),    # explicit, ss_11 < 0
            mat([0.04, 0.9], [0.001, 0.02], ss_mod, [0.0, 0.0], False),   # total = 1/(3D)
            mat([0.045, 0.9], [0.001, 0.02], ss_mod, [0.0, 0.0], True)]   # explicit, another total
    nx, ny, nz = 5, 4, 2
    mm = np.ones((nx, ny, nz), int)
    mm[1:4, 1:3, :] = 0
    mix = np.full(mm.shape, -1)
    w = np.zeros(mm.shape)
    # (cell, partner, weight): explicit+implicit partner -> clipped (the cells
    # the old rule got wrong); explicit+explicit -> kept (with the fuel the
    # blend is positive anyway); implicit partner at w = 0 -> kept; no partner
    # (mix -1, any weight) -> kept; implicit cell -> clipped; w = 1 of an
    # implicit partner -> clipped
    cases = {(0, 0, 0): (1, 2, 0.3), (0, 1, 0): (1, 3, 0.3), (4, 3, 1): (1, 0, 0.3),
             (0, 2, 0): (1, 2, 0.0),
             (0, 3, 0): (1, -1, 0.5), (4, 0, 1): (2, 1, 0.4), (4, 1, 1): (1, 2, 1.0),
             (4, 2, 0): (1, 2, 0.6)}
    for c, (m, p, wt) in cases.items():
        mm[c], mix[c], w[c] = m, p, wt
    return mats, mm, mix, w, cases


def test_mixed_cell_self_scatter_follows_the_tri_sn_rule():
    """The planar Sigma_t and within-group scatter of a mixed cell are the
    volume blend, and a negative self-scatter is kept only where the cell
    material AND its mix partner (or no partner / weight 0) have an explicit
    total, as garnet.tri_sn. Until 2026-12-27 the partner was ignored, so
    the explicit+implicit cells kept a negative value tri S_N clips."""
    mats, mm, mix, w, cases = _mixed_cell_case()
    nx, ny, nz = mm.shape
    h = 5.0
    grid = Grid((nx, ny, nz), (nx * h, ny * h, 2 * h))
    s = CartSN2D1DSolver(grid, mats, mm, mix_material=mix, mix_weight=w,
                         n_polar=2, n_azi=8)
    # independent blend: (1 - w) cell + w partner where a partner is named
    sig_t = np.array([m.sigma_t for m in mats])          # (M, G)
    rem = np.array([m.removal for m in mats])
    explicit = np.array([m.total is not None for m in mats])
    part = np.where(mix >= 0, mix, mm)
    wt = np.where(mix >= 0, w, 0.0)
    st = (1 - wt)[None] * sig_t[mm].transpose(3, 0, 1, 2) + wt[None] * sig_t[part].transpose(3, 0, 1, 2)
    rm = (1 - wt)[None] * rem[mm].transpose(3, 0, 1, 2) + wt[None] * rem[part].transpose(3, 0, 1, 2)
    keep = explicit[mm] & ((mix < 0) | (w <= 0.0) | explicit[part])
    ss = np.where(keep[None], st - rm, np.maximum(st - rm, 0.0))
    # stacked planar layout (G, nz, nx, ny)
    stacked = lambda a: np.moveaxis(a, 3, 1)
    p = s.planar
    assert np.allclose(p.st, stacked(st), rtol=0, atol=1e-15)
    assert np.allclose(p.ss_self, stacked(ss), rtol=0, atol=1e-15)
    # the discriminating cells: blended self-scatter negative, clipped
    for c in [(0, 0, 0), (4, 2, 0)]:
        i, j, k = c
        assert st[0, i, j, k] - rm[0, i, j, k] < -5e-3
        assert p.ss_self[0, k, i, j] == 0.0
    # explicit+explicit and pure explicit cells keep their negative value
    for i, j, k in [(0, 1, 0), (0, 2, 0), (0, 3, 0)]:
        assert p.ss_self[0, k, i, j] < -5e-3


def test_mixed_cell_k_matches_the_per_cell_blended_materials():
    """k of the mixed-cell core equals k of the same core with each mixed cell
    given its own pure blended material, whose total is explicit exactly when
    both constituents' are (the tri S_N rule). The old rule (explicit when the
    cell material's is) moves k well beyond the tolerance."""
    mats, mm, mix, w, cases = _mixed_cell_case()
    nx, ny, nz = mm.shape
    h = 5.0
    grid = Grid((nx, ny, nz), (nx * h, ny * h, 2 * h))
    kw = dict(n_polar=2, n_azi=8)
    solve = lambda s: s.solve(tol_k=1e-11, tol_source=1e-9)

    def pure(old_rule):
        out, cells = list(mats), mm.copy()
        for c, (m, p, wt) in cases.items():
            if p < 0 or wt == 0.0:
                continue
            a, b = mats[m], mats[p]
            lin = lambda x, y: (1 - wt) * np.asarray(x) + wt * np.asarray(y)
            st = lin(a.sigma_t, b.sigma_t)
            both = a.total is not None and (old_rule or b.total is not None)
            out.append(Material(diffusion=1 / (3 * st), sigma_a=lin(a.sigma_a, b.sigma_a),
                                nu_sigma_f=lin(a.nu_sigma_f, b.nu_sigma_f),
                                sigma_s=lin(a.sigma_s, b.sigma_s), chi=np.array([1.0, 0.0]),
                                total=st if both else None))
            cells[c] = len(out) - 1
        return CartSN2D1DSolver(grid, out, cells, **kw)

    r = solve(CartSN2D1DSolver(grid, mats, mm, mix_material=mix, mix_weight=w, **kw))
    ref = solve(pure(False))
    kept = solve(pure(True))
    assert r.converged and ref.converged and kept.converged
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    assert abs(kept.k_eff - ref.k_eff) > 1e-6
