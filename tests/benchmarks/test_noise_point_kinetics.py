"""Frequency-domain neutron noise verified against point-kinetics theory.

For a homogeneous, fully reflected (leakage-free) reactor the fundamental mode
is spatially flat, so a spatially uniform absorption fluctuation drives a flat
response whose complex amplitude is *exactly* the zero-power reactor transfer
function times the reactivity of the perturbation. In one energy group point
kinetics is exact (no spectral distortion), so the neutron-noise solver must
reproduce delta-phi/phi_0 = G(w) * delta-rho to solver precision across the
whole frequency range -- pinning the i w/v term, the delayed-neutron feedback
folded into chi_eff(w), and the noise-source construction.
"""

import numpy as np
import pytest

from garnet import (Grid, Kinetics, Material, NoiseSolver, NoiseSource,
                   zero_power_transfer_function)
from garnet.backend import asnumpy


def _critical_one_group():
    """One-group homogeneous reactor, reflective on all faces. nuSigma_f =
    Sigma_a gives k_inf = 1 and, with no leakage, an exactly critical, flat
    fundamental -- the setting where point kinetics is rigorously exact."""
    mat = Material(name="crit", diffusion=[1.2], sigma_a=[0.020],
                   nu_sigma_f=[0.020])
    grid = Grid(shape=(3, 3, 1), size=(15.0, 15.0, 15.0))
    return mat, grid, "reflective"


@pytest.mark.parametrize("angular", ["diffusion", "sp3", "sp5"])
@pytest.mark.parametrize("families", [
    ([0.0065], [0.0784]),                         # one delayed family
    ([0.00021, 0.00142, 0.00127, 0.00257, 0.00075, 0.00027],
     [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]),  # six-family U-235
])
def test_zero_power_transfer_function(families, angular):
    beta, decay = families
    mat, grid, bc = _critical_one_group()
    kin = Kinetics(velocities=[2.2e5], beta=beta, decay=decay)
    ns = NoiseSolver(grid, mat, kinetics=kin, bc=bc, angular=angular)
    assert abs(ns.k_eff - 1.0) < 1e-9
    Lam = ns.generation_time()

    # Reactivity of a uniform absorption bump, in the critically-scaled (F/k)
    # normalization the noise solver uses: k * (1/k - 1/k'). Finite difference
    # on the eigenvalue -- solver-agnostic, so it also covers the SPN moment
    # solvers (first_order_reactivity handles only scalar-flux solvers). Both
    # the reactivity (exactly -eps/Sigma_a for this 1-group reflective medium)
    # and the noise are linear in eps, so it cancels in the ratio below; eps is
    # only kept large enough (1e-3) for the eigenvalue change to be resolvable.
    eps = 1e-3
    matp = Material(name="p", diffusion=[1.2], sigma_a=[0.020 + eps],
                    nu_sigma_f=[0.020])
    k_pert = NoiseSolver(grid, matp, kinetics=kin, bc=bc, angular=angular).k_eff
    d_rho = ns.k_eff * (1.0 / ns.k_eff - 1.0 / k_pert)

    src = NoiseSource(d_sigma_a=[eps])
    for f in (0.02, 0.2, 2.0, 20.0, 200.0):
        w = 2.0 * np.pi * f
        res = ns.solve(src, w, tol=1e-11)
        assert res.converged
        rel = res.relative()[0]
        amp = complex(np.mean(rel))
        # Response is spatially flat (no spurious spatial mode).
        assert float(np.max(np.abs(rel - amp))) / abs(amp) < 1e-9
        predicted = zero_power_transfer_function(w, kin, Lam) * d_rho
        assert abs(amp / predicted - 1.0) < 1e-6      # magnitude and phase


@pytest.mark.parametrize("angular", ["diffusion", "sp3"])
def test_zero_power_transfer_function_tri(angular):
    """Same point-kinetics check on the body-fitted triangular mesh (HP-MR's
    geometry): a homogeneous tri reactor with no active mask and a reflective
    ``bc`` on its outer in-plane edges has, in 2D, no z faces either, so
    it is leakage-free and flat -- the tri noise operator must reproduce G(w) *
    delta-rho to solver precision, pinning that the i w/v shift, chi_eff(w) and
    the source assembly flow through TriGroupOperator exactly as on the
    Cartesian grid."""
    from garnet.tri import TriGrid
    mat = Material(name="crit", diffusion=[1.2], sigma_a=[0.020], nu_sigma_f=[0.020])
    grid = TriGrid(shape=(4, 4, 2), side=10.0)
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.0784])
    # Without a mask the outer edges take ``bc``; the default is zero flux.
    ns = NoiseSolver(grid, mat, kinetics=kin, angular=angular, bc="reflective")
    assert abs(ns.k_eff - 1.0) < 1e-9
    Lam = ns.generation_time()

    eps = 1e-3
    matp = Material(name="p", diffusion=[1.2], sigma_a=[0.020 + eps],
                    nu_sigma_f=[0.020])
    k_pert = NoiseSolver(grid, matp, kinetics=kin, angular=angular,
                         bc="reflective").k_eff
    d_rho = ns.k_eff * (1.0 / ns.k_eff - 1.0 / k_pert)

    src = NoiseSource(d_sigma_a=[eps])
    for f in (0.02, 0.2, 2.0, 20.0, 200.0):
        w = 2.0 * np.pi * f
        res = ns.solve(src, w, tol=1e-11)
        assert res.converged
        rel = res.relative()[0]
        amp = complex(np.mean(rel))
        assert float(np.max(np.abs(rel - amp))) / abs(amp) < 1e-9
        predicted = zero_power_transfer_function(w, kin, Lam) * d_rho
        assert abs(amp / predicted - 1.0) < 1e-6


def test_noise_tri_matches_cartesian_slab():
    """Cross-geometry consistency: a 1D-like homogeneous slab noise problem
    gives the same flat flux-noise amplitude whether discretized on the
    Cartesian grid or the triangular mesh (both reflective, leakage-free and
    flat here), so the tri path reproduces the Cartesian one to
    discretization-independent agreement on this exact solution."""
    from garnet.tri import TriGrid
    mat = Material(name="crit", diffusion=[1.2], sigma_a=[0.020], nu_sigma_f=[0.020])
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.0784])
    src = NoiseSource(d_sigma_a=[1e-4])
    w = 2.0 * np.pi * 1.0

    ns_c = NoiseSolver(Grid(shape=(3, 3, 1), size=(15.0, 15.0, 15.0)), mat,
                       kinetics=kin, bc="reflective")
    ns_t = NoiseSolver(TriGrid(shape=(4, 4, 2), side=10.0), mat, kinetics=kin,
                       bc="reflective")
    amp_c = complex(np.mean(ns_c.solve(src, w, tol=1e-11).relative()[0]))
    amp_t = complex(np.mean(ns_t.solve(src, w, tol=1e-11).relative()[0]))
    assert abs(amp_t / amp_c - 1.0) < 1e-9


def test_high_frequency_prompt_asymptote():
    """Well above the delayed-neutron break frequencies the response follows the
    prompt transfer function G -> 1/(i w Lambda): |delta-phi/phi| ~ |d_rho|/(w
    Lambda), a slope of -1 in log-log. Checks that chi_eff(w) sheds the delayed
    feedback at high frequency."""
    mat, grid, bc = _critical_one_group()
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.0784])
    ns = NoiseSolver(grid, mat, kinetics=kin, bc=bc)
    Lam = ns.generation_time()
    eps = 1e-6
    src = NoiseSource(d_sigma_a=[eps])

    f_hi = [1.0e3, 1.0e4]
    amps = []
    for f in f_hi:
        res = ns.solve(src, 2.0 * np.pi * f, tol=1e-11)
        amps.append(abs(complex(np.mean(res.relative()[0]))))
        # Prompt asymptote |d_rho|/(w Lambda) (d_rho magnitude cancels in slope).
    slope = np.log(amps[1] / amps[0]) / np.log(f_hi[1] / f_hi[0])
    assert abs(slope + 1.0) < 1e-3                     # -1 decade per decade


def test_localized_source_global_to_local_transition():
    """A localized absorber in a heterogeneous near-critical core: the complex
    fixed point converges at every frequency (Anderson near criticality), and
    the response shape follows the static fundamental at low frequency (global
    point-kinetics response) but localizes around the perturbation as the
    frequency rises -- the global-to-local transition of neutron noise.

    TWIGL (Lambda = 3.2e-5 s, beta = 0.0075, beta/Lambda = 234 1/s ~ 37 Hz).
    Cosine similarity of |d phi_2| with the static phi_2, measured at
    cells_per_8cm = 2 (4 in brackets): 0.01 Hz 0.9989 (0.9987), 10 Hz 0.9951
    (0.9947), 100 Hz 0.966 (0.961), 300 Hz 0.791 (0.772), 1 kHz 0.384 (0.361),
    3 kHz 0.147, 10 kHz 0.062. The transition is centred near 1 kHz, so the
    test brackets it there: still global at 10 Hz, and 0.25 < cos < 0.5 at
    1 kHz. The bracket pins the transition frequency to better than a factor
    of two. Negative controls (group speeds scaled in the solver's Kinetics,
    2026-12-04), each failing the 1 kHz bracket: speeds x2 (the i w/v term
    halved) give cos(1 kHz) = 0.623, speeds x0.5 give 0.211, speeds x1e6 (no
    i w/v term) leave it global at 0.995. The 100 Hz check this replaces
    (drop > 0.02, measured 0.033) sat on the shoulder of the transition.
    """
    from garnet.benchmarks import build_twigl
    p = build_twigl("none", cells_per_8cm=2)
    mats, mmap = p.problem_at(0.0)
    ns = NoiseSolver(p.grid, mats, mmap, kinetics=p.kinetics, bc=p.bc)
    nx, ny, _ = p.grid.shape
    damp = np.zeros(p.grid.shape, dtype=complex)
    damp[nx // 2, ny // 2, 0] = 5e-4
    src = NoiseSource(d_sigma_a=[np.zeros(p.grid.shape), damp])
    phi0 = asnumpy(ns.flux0[1]).ravel()

    def shape_similarity(res):
        d = np.abs(np.asarray(res.d_flux_numpy()[1]).ravel())
        return float(np.dot(d, phi0) / (np.linalg.norm(d) * np.linalg.norm(phi0)))

    cos = {}
    for f in (0.01, 10.0, 1000.0):
        res = ns.solve(src, 2.0 * np.pi * f, tol=1e-8)
        assert res.converged
        cos[f] = shape_similarity(res)

    assert cos[0.01] > 0.99                 # low frequency: fundamental shape
    assert cos[10.0] > 0.99                 # still global below beta/Lambda
    assert 0.25 < cos[1000.0] < 0.5         # localized at 1 kHz (0.384)


def test_generation_time_warns_and_is_not_the_adjoint_weighted_value():
    """The documented limitation of ``NoiseSolver.generation_time`` (weight 1
    for every neutron): it warns, equals the adjoint-weighted Lambda in the
    one-group homogeneous case, and does not in a leaking two-group core. If
    the last assertion ever fails the weighting was fixed: drop the warning
    and the docstring's caveat with it."""
    from garnet import Model

    kin = dict(beta=[0.0065], decay=[0.0784])
    mat, grid, bc = _critical_one_group()
    two = Material(name="two", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.08],
                   nu_sigma_f=[0.007, 0.14], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1, 0])
    ratio = []
    for m, g, b, v in ((mat, grid, bc, [2.2e5]),
                       (two, Grid(shape=(8, 8, 1), size=(60.0, 60.0, 1.0)),
                        ("zero-flux", "zero-flux", "reflective"), [1.0e7, 2.2e5])):
        kinetics = Kinetics(velocities=v, **kin)
        with pytest.warns(UserWarning, match="not adjoint-weighted"):
            unweighted = NoiseSolver(g, m, kinetics=kinetics, bc=b,
                                     device="cpu").generation_time()
        model = Model.from_grid(g, [m], np.zeros(g.shape, int), bc=b, kinetics=kinetics)
        forward, adjoint = (model.steady(device="cpu", adjoint=a) for a in (False, True))
        ratio.append(unweighted / forward.effective_kinetics(adjoint).generation_time)
    assert ratio[0] == pytest.approx(1.0, abs=1e-8)
    assert abs(ratio[1] - 1.0) > 0.01, ratio
