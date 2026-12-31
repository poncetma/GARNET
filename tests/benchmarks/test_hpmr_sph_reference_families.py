"""SPH on the 2D HP-MR with the transport reference swapped across families.

The SPH pipeline (:mod:`garnet.sph`) is reference-agnostic: it consumes the
*physical scalar flux* phi0 of any garnet eigensolver Result and the region
reaction rates that flux implies. For the block transport solvers phi0 is the
reconstructed 0th angular moment (SP3: phi0 = Phi1 - 2 phi2; SDPN: the even-
moment vector dotted with the phi0 closure weights), so swapping the reference
between SP3, SDP1 and SDP2 feeds SPH three genuinely different angular
treatments of the near-black B4C drum arc -- not a re-extraction of the same
field.

This module checks that each family drives the pipeline to convergence and folds
its own transport self-shielding into coarse TriDiffusion (fixed-k SPH, the
vacuum-facing Be reflector uncorrected), with the assertions of
tests/benchmarks/test_hpmr_sph.py (``check_sph``): reaction rates of the
corrected regions from a re-solve with the returned materials, the uncorrected
reflector's rates, the gauge-invariant factor ratios, the per-group level and
the absorber's thermal factor. Both drum states are tested. The three families
must also yield absorber factors that agree with one another far more tightly
than they depart from 1 (they are all transport, differing only in angular
order). The companion example ``examples/hpmr_sph_reference_families.py`` prints
the full comparison table.

The FORMER geometry is used (graphite centre, Be up to the drum hexagons). In
the published one the fixed-k fit of SDP1 and SDP2 did not converge with the drums
in (best: SDP1, started from the SP3 factors, residual 3e-5 after 444 solves; "lm"
from 1: 7e-3), nor that of SDP2 with the drums out. SP3 converges there
(test_hpmr_sph.py). For models with a vacuum boundary SPH-DF is the default.

The arc is the exact-area polar absorber, volume-mixed into the drum cells.
All three references are the U-form solvers (TriSP3UEigenSolver,
TriSDP1UEigenSolver, TriSDP2EigenSolver) with their default coupled Marshak
vacuum (2026-12-16; until then SP3 and SDP1 were the dedicated blocks with the
per-moment vacuum term, SDP2 the U-form with Marshak since 2026-12-15).
Measured at refine 4, SP3/SDP1/SDP2:
  drums in:  diffusion gap -43.9/-43.9/-41.9 pcm, absorber thermal factor
             0.7413/0.7367/0.7349, ratio to fuel 0.801/0.796/0.798, largest
             non-absorber ratio deviation 0.070/0.075/0.076, fuel level
             (1.067, 0.926)/(1.071, 0.926)/(1.072, 0.921);
  drums out: diffusion gap +52.3/+55.4/+57.9 pcm, absorber thermal factor
             0.7590/0.7597/0.7592, ratio 0.839/0.842/0.844, non-absorber ratio
             deviation 0.077/0.082/0.085, fuel level (1.063, 0.905)/
             (1.067, 0.902)/(1.069, 0.899).
(Before 2026-12-16, SP3/SDP1 blocks: absorber thermal 0.7354/0.7282 in,
0.7325/0.7294 out.)
The former |mu - 1| < 0.1 bound failed drums out for all three families
(0.103/0.107/0.109) only through the per-group level; see test_hpmr_sph.py.

Marked slow: six full-core transport solves plus six Newton-iterated sequences
of diffusion solves (~40 s in all on one CPU thread). Run with
``pytest -m slow``.
"""
import numpy as np
import pytest

from garnet import TriSDP1UEigenSolver, TriSDP2EigenSolver, TriSP3UEigenSolver
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import DRUM_ABSORBER
from test_hpmr_sph import check_sph, run_sph

# The three matched-DoF transport references SPH can fold into diffusion.
REFERENCE_FAMILIES = {
    "SP3": TriSP3UEigenSolver,
    "SDP1": TriSDP1UEigenSolver,
    "SDP2": TriSDP2EigenSolver,
}
STATES = {"in": 0.0, "out": 180.0}       # drums inserted / withdrawn
# measured absorber thermal factor (refine 4, polar arc), see the docstring
ABSORBER_THERMAL = {("SP3", "in"): 0.7413, ("SDP1", "in"): 0.7367, ("SDP2", "in"): 0.7349,
                    ("SP3", "out"): 0.7590, ("SDP1", "out"): 0.7597, ("SDP2", "out"): 0.7592}


@pytest.fixture(scope="module")
def sph_runs():
    """Lazily computed SPH runs, shared by the tests of this module."""
    problems, runs = {}, {}

    def get(family, state):
        if (family, state) not in runs:
            if state not in problems:
                problems[state] = hpmr_problem(4, drums=STATES[state], data="placeholder",
                                               geometry="former")
            runs[family, state] = run_sph(problems[state], REFERENCE_FAMILIES[family])
        return runs[family, state]
    return get


@pytest.mark.slow
@pytest.mark.parametrize("state", list(STATES))
@pytest.mark.parametrize("family", list(REFERENCE_FAMILIES))
def test_sph_folds_each_transport_family_into_hpmr_diffusion(sph_runs, family, state):
    check_sph(sph_runs(family, state), ABSORBER_THERMAL[family, state])


@pytest.mark.slow
@pytest.mark.parametrize("state", list(STATES))
def test_sph_reference_families_agree_on_the_factors(sph_runs, state):
    # SP3, SDP1 and SDP2 are all transport treatments of the drum arc. With the
    # eigenvalue fixed at each family's own reference, the comparison that is
    # about SPH (not about the references) is the factors: the absorber's
    # correction must agree across families far more tightly than it departs
    # from 1 (measured, polar arc: thermal 0.735-0.741 drums in, a 0.0064
    # spread on a 0.26 correction; 0.759-0.760 drums out, 0.0007 on 0.24).
    mu = np.array([sph_runs(name, state).out.factors[DRUM_ABSORBER]
                   for name in REFERENCE_FAMILIES])          # (family, group)
    spread = (mu.max(axis=0) - mu.min(axis=0)).max()
    correction = np.abs(1.0 - mu).max()
    assert spread < 0.02
    assert spread < 0.2 * correction
