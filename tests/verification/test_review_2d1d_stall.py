"""The 2D/1D step stall of review wave 3 D (test_review_evidence_2d1d_time.
test_fixed_step_2d1d_converges_at_a_tight_tolerance): its cause and the fix
(wave 3 follow-up C, 2026-12-16).

Cause. The within-step Picard iteration of the S_N / 2D/1D stepper rescales
every sweep's iterate to whole-core balance, f = Fx / (Fx - W(delta)), which
treats a neutron of the fixed source (delayed plus the time source theta
psi_old) as yielding the same fission as a fission neutron. On the
capability sweep's prism core (a 7-hex fuel disk, refine 2, 2 layers of 10
cm, vacuum, two groups, SN2D1D(n_polar=1, n_azi=4)) the fixed source is
mostly the THERMAL time source, and a thermal neutron yields about twice the
fission of a fast-born one in that leaky core. One-mode picture: G(S) =
rho_s S + rho_f Fx, the rebalanced amplitude error changes by d = rho_s -
omega rho_f a sweep (omega the rebalance weight, 1 before the fix). Measured
at BE dt 1.25 ms, t = 12.5 ms: d = 0.961 without the rebalance (rho_s), -0.943
with it, so rho_f = 1.90. d <= -1 is the 2-cycle Wave 2 B switches to
Anderson; -1 < d < -1/2 slipped under that switch's contraction test and
Picard crept at |d| = 0.63-0.98 a sweep: 22-183 sweeps a step, 200 and
StepNotConverged at tight tolerances (and for BDF3 at T/8 at the default).
The inner solves met their tolerance throughout (true residual <= rtol), the
source change and the amplitude error fell together: no floor, no
inconsistency between the two stopping criteria.

Fix (garnet/sn_stepper.py: REFLECT_RATIO, _relaxed_rebalance): CYCLE_SWEEPS
sweeps in a row whose W(delta) flips sign by a ratio below -1/2 while the
update contracts lower the weight to omega / (1 - d) (Aitken); the measured d
then drops to -0.02 and the step converges at the next mode's rate (+0.26).

Each test records the deliberate break that made it fail (2026-12-16, CPU).
"""

import functools

import numpy as np
import pytest

import garnet.transient as gt
from garnet import SN2D1D, HexLattice, Kinetics, Material, TimeControl
from garnet.sn_stepper import SNTransientStepper

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
HOT = FUEL.replace(sigma_a=[0.01, 0.0805])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
T = 0.02


@functools.lru_cache(maxsize=None)
def _core():
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN)
    return lattice.build()


def _stepper(dt, scheme="backward-euler", **kw):
    # the step scheme, on which the ratios and counts below were measured
    return _core().stepper(T, dt, materials_at=lambda t: {"fuel": HOT} if t > 0 else {},
                           method="sn-2d1d", transport=SN2D1D(n_polar=1, n_azi=4, scheme="step"),
                           device="cpu", time=TimeControl(scheme=scheme),
                           solver_kwargs=dict(step_acceleration="none"), **kw)


def _amplitudes(monkeypatch):
    """Record the signed W(delta) / Fx of every sweep (the step loop imports
    _amplitude_error from garnet.transient at each step)."""
    seen = []
    original = gt._amplitude_error

    def record(fixed_total, w_delta):
        seen.append(w_delta / fixed_total)
        return original(fixed_total, w_delta)

    monkeypatch.setattr(gt, "_amplitude_error", record)
    return seen


def test_relaxed_weight_is_the_aitken_weight():
    """omega / (1 - d), d the geometric mean of the last two ratios, kept in
    [1/4, 1]. The measured pair (-0.9265, -0.958) gives 0.5149. Broken
    (omega / (1 + d): 17 for the measured pair, clipped to 1): fails."""
    relax = SNTransientStepper._relaxed_rebalance
    d = -np.sqrt(0.9265 * 0.958)
    assert relax(1.0, [-0.9265, -0.958]) == pytest.approx(1.0 / (1.0 - d), rel=1e-14)
    assert relax(1.0, [-0.9265, -0.958]) == pytest.approx(0.5149, abs=1e-4)
    assert relax(0.5, [-0.5, -0.5]) == pytest.approx(1.0 / 3.0, rel=1e-14)
    assert relax(1.0, [-10.0, -10.0]) == 0.25


def test_rebalance_overshoot_is_the_stall(monkeypatch):
    """The formerly stalled step (BE, dt 1.25 ms, tol_step 1e-8, t = 12.5
    ms), from the same saved state: without the rebalance W(delta) / Fx keeps
    its sign at the ratio rho_s (measured 0.961); with it the sign flips at
    -0.926 / -0.958 (rho_s - rho_f), the step relaxes the weight once, after
    which the next ratio is -0.022, and converges in 15 sweeps (200 and
    StepNotConverged before). Broken (_relaxed_rebalance returning omega
    unchanged, or REFLECT_RATIO -inf): StepNotConverged at t = 0.0125, 200
    sweeps, amplitude error 1.51e-07 against 4.9e-09, as before the fix."""
    st = _stepper(T / 16, tol_step=1e-8)
    for _ in range(9):
        st.advance(T / 16)
    snap = st.save_state()
    seen = _amplitudes(monkeypatch)
    st.rebalance, st.max_sweeps = False, 12
    with pytest.raises(gt.StepNotConverged):
        st.advance(T / 16)
    plain = np.diff(np.log(np.abs(seen)))
    assert all(np.sign(seen) == np.sign(seen[0]))
    rho_s = float(np.exp(plain[-1]))
    assert 0.9 < rho_s < 1.0                                  # 0.961
    st.restore_state(snap)
    st.rebalance, st.max_sweeps = True, 200
    seen.clear()
    relaxed0 = st.rebalance_relaxations
    info = st.advance(T / 16)
    ratios = np.array(seen[1:]) / np.array(seen[:-1])
    assert np.all(ratios[:5] < -0.9)                          # the overshoot, d ~ -0.94
    assert st.rebalance_relaxations == relaxed0 + 1
    assert abs(ratios[5]) < 0.1                               # -0.022 once relaxed
    assert info.sweeps <= 20                                  # 15
    # one-mode consistency: rho_f = rho_s - d, predicted ratio rho_s - omega
    # rho_f (sweep 5 sets omega from the ratios of sweeps 4 and 5; sweep 6's
    # rebalance is the first relaxed one, ratios[5] its ratio)
    d = -np.sqrt(ratios[2] * ratios[3])
    omega = 1.0 / (1.0 - d)
    assert rho_s - omega * (rho_s - d) == pytest.approx(ratios[5], abs=0.05)


def test_slow_converging_steps_take_few_sweeps():
    """The default tol_step: BE at T/16 took 181, 162, 149, 139, 131, 124,
    118 sweeps from t = 12.5 ms on (the first nine steps cycle-switched to
    Anderson), BDF2 at T/8 70, 135, 81, 63, 54, 49, 44, 39. Now at most 11
    and 13 (measured 2026-12-16), the relaxed steps counted. Broken
    (REFLECT_RATIO -inf): max 181 sweeps again; (the relaxation also on
    cycling sweeps): 8 cycle switches instead of 9."""
    be = _stepper(T / 16)
    be_sweeps = [be.advance(T / 16).sweeps for _ in range(16)]
    assert max(be_sweeps) <= 15
    assert be.cycle_switches == 9 and be.rebalance_relaxations == 7
    bdf2 = _stepper(T / 8, "bdf2")
    bdf2_sweeps = [bdf2.advance(T / 8).sweeps for _ in range(8)]
    assert max(bdf2_sweeps) <= 16 and bdf2.cycle_switches == 0
    assert bdf2.rebalance_relaxations == 8


def test_cycle_switched_steps_are_unchanged(monkeypatch):
    """BDF2 at T/16 (every step a 2-cycle switched to Anderson, Wave 2 B) is
    the march without the relaxation bit for bit, no step relaxed: the
    relaxation counts only reversals that contract, the switch only those
    that do not. (The 24-layer FD and 12-layer nodal cores of
    results/time-unify/t6_reference.py, 339 and 350 sweeps, and the 4-layer
    test core never relax either: bit-identical, checked 2026-12-16; the
    latter is pinned in test_review_sn_steppers.py.) Broken (the
    relaxation also on cycling sweeps, the switching one included): all 16
    steps relaxed."""
    def run():
        st = _stepper(T / 16, "bdf2")
        out = [st.advance(T / 16) for _ in range(16)]
        return st, [i.sweeps for i in out], [i.power for i in out]

    st, sweeps, powers = run()
    assert st.cycle_switches == 16 and st.rebalance_relaxations == 0
    monkeypatch.setattr(SNTransientStepper, "REFLECT_RATIO", -np.inf)
    _, sweeps_off, powers_off = run()
    assert sweeps == sweeps_off
    # bit for bit on x86-64; 1.9e-12 apart on the GH200's aarch64 CPU (full
    # run of 2026-12-26), as other 2D/1D identities there
    np.testing.assert_allclose(powers, powers_off, rtol=1e-10, atol=0.0)
