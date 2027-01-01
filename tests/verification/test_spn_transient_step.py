"""The SP_N/SDP_N transient step on upscattering cores, and at= with two
arrays (added 2026-12-14, from the HP-MR and VVER-440 transients).

The step solves the groups in one Gauss-Seidel order per sweep and mixes the
fission source with Anderson. With upscatter one ordered pass leaves a sweep
a function of the incoming flux, not of the source alone, and Anderson loses
its acceleration: on the 11-group HP-MR an SP1 step did not converge to 1e-8
in 4000 sweeps. The diffusion step repeats the pass (``scatter_subsweeps``,
6 by default with upscatter) and can rebalance the whole core
(``rebalance``); the SP_N/SDP_N step now takes both (the same subsweep
default; the rebalance on by default since 2026-12-26, where diffusion
rebalances a moving field only):

* on a 3-group core with thermal upscatter, one pass per sweep does not
  converge (3000 sweeps, measured on a hexagonal and a Cartesian core) where
  the default converges in 39-122 sweeps per step;
* SP1 is the diffusion step: with the same settings it takes the same sweeps
  (rebalanced: 15/14/14 hexagonal, 50/44/41 Cartesian) and the same power
  (1.7e-12; 1.5e-10 with the default Anderson step);
* the rebalance acts: without Anderson (``anderson_depth=1``) the plain
  step takes about 2900 sweeps (hexagonal; Cartesian not converged in
  3000), the rebalanced one 15-52, to the default step's answer (8e-10);
* the quasi-static SP_N/SDP_N corrector takes the diffusion corrector's
  settings beyond two groups, and ``iqs_kwargs`` reaches its step.

``at=`` may return two arrays or four, as for diffusion: the SP_N/SDP_N
transients took four only.

Broken on purpose (2026-12-14), each failing here: one pass per sweep
whatever the setting; ``rebalance`` ignored; ``scatter_subsweeps`` and
``rebalance`` dropped from the quasi-static corrector's keys.
"""

import numpy as np
import pytest

from garnet import HexLattice, Kinetics, Material, Model, QuasiStatic, TimeControl

UP = 0.04                                  # thermal -> epithermal upscatter
F3 = Material(name="fuel", diffusion=[1.5, 0.9, 0.4], sigma_a=[0.008, 0.02, 0.07],
              nu_sigma_f=[0.006, 0.02, 0.12],
              sigma_s=[[0.0, 0.03, 0.0], [0.0, 0.0, 0.08], [0.0, UP, 0.0]],
              chi=[1.0, 0.0, 0.0], total=[0.22, 0.37, 0.83])
R3 = Material(name="refl", diffusion=[1.3, 0.8, 0.3], sigma_a=[0.001, 0.003, 0.02],
              nu_sigma_f=[0.0, 0.0, 0.0],
              sigma_s=[[0.0, 0.04, 0.0], [0.0, 0.0, 0.12], [0.0, UP, 0.0]],
              chi=[1.0, 0.0, 0.0], total=[0.26, 0.42, 1.11])
HOT = F3.replace(name="fuel", sigma_a=[0.008, 0.02, 0.0695])
KIN = Kinetics(velocities=[1.0e7, 1.0e6, 3.0e5], beta=[0.0065], decay=[0.08])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
REBALANCED = dict(rebalance=True, anderson_depth=1)


def _hex():
    return HexLattice(pitch=10.0, refine=2).set_disk(1, F3).set_ring(2, R3).set_kinetics(KIN).build()


def _box():
    return (Model(size=(60.0, 60.0), cells=(6, 6)).fill(R3).add_box(F3, x=(0, 40), y=(0, 40))
            .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"))
            .set_kinetics(KIN))


CORES = {"hexagonal": _hex, "cartesian": _box}


@pytest.fixture(scope="module", params=list(CORES))
def core(request):
    return CORES[request.param]()


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


def _run(core, method, **kw):
    kw.setdefault("max_sweeps", 3000)
    if "at" not in kw:
        kw["materials_at"] = _hot
    return core.transient(0.03, 0.01, method=method, device="cpu",
                          tol_step=1e-10, steady_kwargs=TIGHT, **kw)


def test_upscatter_needs_more_than_one_pass_per_sweep(core):
    default = _run(core, "sp3")
    assert max(default.step_iterations) < 200            # 39-52 hex, 54-122 Cartesian
    assert default.power[-1] > 2.0
    with pytest.raises(RuntimeError, match="did not converge"):
        _run(core, "sp3", scatter_subsweeps=1, max_sweeps=300)   # 3000 not enough either
    explicit = _run(core, "sp3", scatter_subsweeps=6)
    np.testing.assert_array_equal(explicit.power, default.power)


def test_sp1_is_the_diffusion_step(core):
    """With the per-moment vacuum term SP1 is diffusion's arithmetic (power
    1.7e-12 apart); the coupled Marshak term, the default on both cores since
    2026-12-15, is the same boundary applied as a separate term, so the two
    transients agree to the step tolerance instead (4.5e-9 on Grace)."""
    robin = dict(REBALANCED, solver_kwargs={"marshak_vacuum": False})
    sp1, diffusion = _run(core, "sp1", **robin), _run(core, "diffusion", **REBALANCED)
    assert list(sp1.step_iterations) == list(diffusion.step_iterations)
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=1e-10)    # 1.7e-12
    marshak = _run(core, "sp1", **REBALANCED)
    np.testing.assert_allclose(marshak.power, diffusion.power, rtol=1e-8)
    plain = _run(core, "sp1")
    # the default Anderson step: the same answer to its tolerance (1.5e-10)
    np.testing.assert_allclose(plain.power, diffusion.power, rtol=1e-8)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_the_rebalanced_step_is_the_same_transient(core, method):
    default, rebalanced = _run(core, method), _run(core, method, **REBALANCED)
    np.testing.assert_allclose(rebalanced.power, default.power, rtol=1e-8)   # 8e-10
    assert max(rebalanced.step_iterations) < 100                          # 15-52
    # plain Picard without the rebalance: rebalance=False explicitly since the
    # default rebalances (2026-12-26; left at None, this is rebalanced Picard)
    with pytest.raises(RuntimeError, match="did not converge"):
        _run(core, method, anderson_depth=1, max_sweeps=300, rebalance=False)   # ~2900


def test_quasi_static_corrector_takes_the_step_settings(core):
    """Beyond two groups the SP_N/SDP_N corrector runs the diffusion
    corrector's rebalanced step; with shape_dt == dt IQS is the full
    transient. iqs_kwargs reach the corrector's step: one pass per sweep
    and 50 sweeps do not converge here."""
    iqs_time = TimeControl(quasistatic=QuasiStatic(shape_dt=0.01))
    full = _run(core, "sdp3", **REBALANCED)
    iqs = core.transient(0.03, 0.01, method="sdp3", materials_at=_hot, device="cpu",
                         time=iqs_time, iqs_kwargs={"tol_step": 1e-10}, steady_kwargs=TIGHT)
    np.testing.assert_allclose(iqs.power, full.power, rtol=1e-7)
    with pytest.raises(RuntimeError, match="did not converge"):
        core.transient(0.03, 0.01, method="sdp3", materials_at=_hot, device="cpu",
                       time=iqs_time, steady_kwargs=TIGHT,
                       iqs_kwargs={"tol_step": 1e-10, "scatter_subsweeps": 1,
                                   "rebalance": False, "anderson_depth": 5,
                                   "max_sweeps": 50})


@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_at_may_return_two_arrays(core, method):
    hot = core.with_materials({"fuel": HOT})
    grid_map = np.reshape(core.material_map, core.grid.shape)   # the raw grid's map

    def two(t):
        return (hot if t > 0 else core).materials, grid_map

    def four(t):
        return two(t) + (None, None)

    runs = [_run(core, method, at=at) for at in (two, four)]
    runs.append(core.transient(0.03, 0.01, method=method, materials_at=_hot, device="cpu",
                               tol_step=1e-10, steady_kwargs=TIGHT, max_sweeps=3000))
    assert runs[0].power[-1] > 2.0
    for other in runs[1:]:
        np.testing.assert_array_equal(runs[0].power, other.power)


def test_a_step_out_of_sweeps_names_the_monolithic_solver():
    """Broken on purpose (_SDPNStepAdapter.remedy empty): no match."""
    core = _hex()
    with pytest.raises(RuntimeError, match='did not converge.*step_solver="monolithic"'):
        _run(core, "sdp3", max_sweeps=3)
    _run(core, "sdp3", max_sweeps=None, step_solver="monolithic")     # and it does solve it


# ---- the 11-group HP-MR with its drums turning (added 2026-12-30) -------------------

def _hpmr(angle):
    from garnet.benchmarks import hpmr as H
    from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin, hpmr_kinetics_11g
    mats = hpmr_endfb8_builtin(geometry="former")
    lat = HexLattice(pitch=H.PITCH, refine=1).set_boundary("vacuum")
    lat.set_site((0, 0), mats[H.CENTRAL])
    for site in H.HPMR_FUEL_SITES:
        lat.set_site(site, mats[H.FUEL])
    for site in H.HPMR_BE_SITES:
        lat.set_site(site, mats[H.BE_REFLECTOR])
    for site in H.HPMR_DRUM_SITES:
        lat.set_drum(site, body=mats[H.DRUM_BE], absorber=mats[H.DRUM_ABSORBER],
                     inner_radius=H.DRUM_ABSORBER_INNER, outer_radius=H.DRUM_RADIUS,
                     arc_deg=2 * H.DRUM_ARC_HALF_DEG, angle_deg=angle)
    return lat.build().set_kinetics(hpmr_kinetics_11g())


@pytest.fixture(scope="module")
def drum_step():
    """SDP3 steps of 10 ms, 12 drums 150 -> 160 degrees at t = 0+."""
    core, turned = _hpmr(150.0), _hpmr(160.0)
    start = (core.materials, core.material_map, core.mix_material, core.mix_weight)
    end = (core.materials, core.material_map, turned.mix_material, turned.mix_weight)
    steady = core.steady("sdp3", device="cpu", tol_k=1e-9, tol_source=1e-8, keep_solver=True)

    exact = [np.array(u) for u in steady.solver.state]

    def run(steps, noise=0.0, **kw):
        rng = np.random.default_rng(3)
        steady.solver.state = [u * (1.0 + noise * (rng.random(u.shape) - 0.5)) for u in exact]
        return core.transient(0.01 * steps, 0.01, method="sdp3", device="cpu",
                              at=lambda t: start if t <= 0 else end,
                              initial_steady=steady, **kw)
    return run


@pytest.mark.slow
@pytest.mark.parametrize("linear_solver", [None, "bicgstab"])
@pytest.mark.parametrize("noise", [0.0, 1e-9])
def test_the_fixed_point_reaches_its_target(drum_step, linear_solver, noise):
    """86 to 98 sweeps whatever the starting state's last digits, power within 1e-6 of the
    monolithic step. Broken on purpose (BiCGStab at the plain tolerance, tightened only after 50
    sweeps until 2027-01-01): StepNotConverged after 300 sweeps from three of four states."""
    tight = drum_step(1, step_solver="monolithic", tol_step=1e-10)
    fixed = drum_step(1, step_solver="fixed-point", tol_step=1e-6, max_sweeps=130, noise=noise,
                      solver_kwargs=None if linear_solver is None else dict(linear_solver=linear_solver))
    assert tight.power[-1] < 0.95                             # the drums matter
    np.testing.assert_allclose(fixed.power, tight.power, rtol=2e-6)


@pytest.mark.slow
def test_a_late_bicgstab_sweep_at_the_floor_is_below_the_amplitude_target(drum_step, monkeypatch):
    """(With an explicit BiCGStab, which solves a decade tighter.) The inner floor is there to hold the noise of the amplitude estimate
    near 0.1 of its target: one late sweep from the end of a tight step, solved
    at the floor and at 1e-13, 0.03 of the target apart. Broken on purpose
    (no tighter solve): 0.75 and 0.81."""
    import garnet._moment_step as moment
    from garnet.linalg import gmres
    solve, noise = moment.solve_moment_step, []

    def probed(t, adapter, source, options, **kw):
        S, n, workspace = solve(t, adapter, source, options, **kw)
        stepper = adapter.stepper
        state, linsolve = [u.copy() for u in stepper._U], stepper.solver._linsolve
        assert linsolve.__name__ == "bicgstab"
        # the floor and target of the same step at tol_step 1e-6
        target = 1e-6 * kw["amplitude_tol"] / kw["tol_step"]
        floor = 0.1 * kw["fixed_total"] / adapter.emission(S) * target
        adapter.sweeps, swept = 1000, {}                       # a long step's sweep
        for name, solver, rtol in (("floor", linsolve, floor), ("exact", gmres, 1e-13)):
            stepper.solver._linsolve = solver
            stepper._U[:] = [u.copy() for u in state]
            swept[name] = adapter.sweep(S * (1.0 + 1e-7), source.dsrc, rtol)
        stepper.solver._linsolve, stepper._U[:] = linsolve, state
        noise.append(abs(adapter.emission(swept["floor"] - swept["exact"]))
                     / kw["fixed_total"] / target)
        return S, n, workspace
    monkeypatch.setattr(moment, "solve_moment_step", probed)
    drum_step(2, step_solver="monolithic", tol_step=1e-8, solver_kwargs=dict(linear_solver="bicgstab"))
    assert len(noise) == 2
    assert max(noise) < 0.2, noise
