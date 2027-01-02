"""Coupling fixes from the 2026-12-15 code review, on cores small enough to
run in seconds on the CPU.

* The quasi-static power edit scales kappa*Sigma_f by the ratio the feedback
  applied to nu*Sigma_f, as the steady and full-transient edits do, so a null
  quasi-static transient under density feedback holds the coupled steady state.
* The full coupled transient builds kappa*Sigma_f from ``problem_at(t)``, not
  from the time-zero materials.
* ThermalMaterial defaults that silently change the physics are refused: no
  heat capacity in a cell that makes power, a heat-pipe sink at 0 K.
* ``criticality_search`` keeps a sign-changing bracket.
* ``ConductionSolver`` refuses grids and operators it does not support.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import garnet.coupling as coupling
from garnet import DiffusionEigenSolver, Grid, Kinetics, Material
from garnet.backend import asnumpy
from garnet.coupling import (CoupledSolver, CouplingContext, coupled_transient,
                             criticality_search)
from garnet.feedback import ThermalFeedback
from garnet.mesh import MeshGrid, MeshGroupOperator, assemble_mesh
from garnet.power import power_density
from garnet.quasistatic import (fixed_shape_coupled_transient,
                                quasistatic_coupled_transient)
from garnet.stencil import GroupOperator
from garnet.thermal import ConductionSolver, ThermalMaterial
from garnet.tri import TriGrid, TriGroupOperator

REFL = Material(name="refl", diffusion=[1.2, 0.9], sigma_a=[2e-4, 6e-3],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.04], [0.0, 0.0]])
FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.009, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                chi=[1.0, 0.0], kappa_fission=[0.0025, 0.052])
KIN = Kinetics(velocities=[1.5e7, 2.5e5], beta=[0.0065], decay=[0.08])
EIGEN = {"tol_k": 1e-12, "tol_source": 1e-11}
REFL_TH = ThermalMaterial(0.3, heat_capacity=3.0, name="refl")
FUEL_TH = ThermalMaterial(0.05, sink_coeff=0.01, sink_temperature=700.0,
                          heat_capacity=3.5, name="fuel")

# 8 x 8 Cartesian core: 4 x 4 fuel in a reflector, fuel at ~1190-1340 K.
CORE = Grid(shape=(8, 8, 1), size=(80.0, 80.0, 1.0))
CORE_MAP = np.zeros(CORE.shape, dtype=int)
CORE_MAP[2:6, 2:6] = 1
EXPANSION = 3e-4                                       # 1/K, fuel only

# 16-cell slab for the cheap checks.
SLAB = Grid(shape=(16, 1, 1), size=(80.0, 1.0, 1.0))
SLAB_MAP = np.zeros(SLAB.shape, dtype=int)
SLAB_MAP[3:13] = 1


def _core_context():
    return CouplingContext(
        grid=CORE, materials=[REFL, FUEL], material_map=CORE_MAP,
        thermal_materials=[REFL_TH, FUEL_TH],
        feedback=ThermalFeedback(t_ref=[300.0, 800.0], doppler=[0.0, 0.0],
                                 expansion=[0.0, EXPANSION]),
        total_power=9000.0, bc=("vacuum", "vacuum", "reflective"),
        thermal_bc="adiabatic", ambient_temperature=300.0, kinetics=KIN,
        solver_cls=DiffusionEigenSolver, device="cpu", warm_start=False,
        eigen_kwargs=EIGEN)


def _slab_context(fuel_thermal=FUEL_TH, refl_thermal=REFL_TH, **kw):
    args = dict(
        grid=SLAB, materials=[REFL, FUEL], material_map=SLAB_MAP,
        thermal_materials=[refl_thermal, fuel_thermal],
        feedback=ThermalFeedback(t_ref=[300.0, 800.0], doppler=[0.0, 4e-3]),
        total_power=60.0, bc=("vacuum", "reflective", "reflective"),
        thermal_bc="adiabatic", ambient_temperature=300.0, kinetics=KIN,
        solver_cls=DiffusionEigenSolver, device="cpu", warm_start=False,
        eigen_kwargs=EIGEN)
    args.update(kw)
    return CouplingContext(**args)


@pytest.fixture(scope="module")
def hot_core():
    ctx = _core_context()
    steady = CoupledSolver(ctx).solve(tol=1e-10, anderson_depth=3)
    assert steady.converged
    return ctx, steady


@pytest.mark.parametrize("mode", ["fixed", "iqs", "adiabatic", "iqs-fallback"])
def test_quasistatic_null_transient_holds_steady_state_under_density_feedback(
        hot_core, mode):
    """Left alone from the coupled steady state, a quasi-static transient must
    sit still. The steady power edit weights the flux by kappa*Sigma_f times
    the ratio the density law applied to nu*Sigma_f (1 - beta (T - T_ref) per
    cell); a quasi-static edit without that ratio deposits heat in a different
    shape, the temperature walks off and the feedback moves the power.
    "iqs-fallback" forces the full-diffusion fallback at every feedback update
    (19 of them), so its power-shape call is exercised too.

    Fixed: max|P - 1| = 2.5e-13 (fixed), 1.8e-13 (iqs), 6.6e-11 (adiabatic),
    1.3e-13 (iqs-fallback); the temperature does not move at all.

    Breaks checked on 2026-12-15: BREAKS_FIX1
    """
    ctx, steady = hot_core
    T0 = np.asarray(steady.temperature)
    # The case exercises the ratio: the fuel's nu*Sigma_f factor varies
    # across the core by more than 4 %, which no normalization can cancel.
    assert np.ptp(1.0 - EXPANSION * (T0[CORE_MAP == 1] - 800.0)) > 0.04
    options = dict(t_end=20.0, dt=0.5, dt_thermal=1.0, initial_coupled=steady)
    if mode == "fixed":
        result = fixed_shape_coupled_transient(ctx, **options)
    else:
        if mode == "iqs-fallback":
            options["fallback_residual"] = 1e-30
        result = quasistatic_coupled_transient(
            ctx, shape_dt=2.0, shape_method=mode.split("-")[0], **options)
        assert result.counters["shape_updates"] >= 10
        if mode == "iqs-fallback":
            assert result.counters["full_diffusion_fallbacks"] > 0
    assert np.max(np.abs(result.power - 1.0)) < 1e-9
    assert np.max(np.abs(result.temperature - T0)) < 1e-6


def test_full_coupled_transient_deposits_heat_with_the_current_problem_kappa():
    """``problem_at`` doubles the energy release of half the fuel and changes
    nothing else, so the neutronics -- and P -- do not move, but the heat must:
    after one thermal window the temperature is the backward-Euler step, from
    the steady field, of the power shape built from the NEW kappa
    (``power_density`` on the host and a separate conduction solver, not the
    driver's device edit).

    Fixed: the two agree to 0.0 K while the step moves the fuel by 0.90 K.

    Breaks checked on 2026-12-15: BREAKS_KAPPA
    """
    doubled = Material(name="fuel, doubled kappa", diffusion=FUEL.diffusion,
                       sigma_a=FUEL.sigma_a, nu_sigma_f=FUEL.nu_sigma_f,
                       sigma_s=FUEL.sigma_s, chi=FUEL.chi,
                       kappa_fission=2.0 * np.asarray(FUEL.kappa_fission))
    halves = SLAB_MAP.copy()
    halves[8:13] = 2
    before, after = ([REFL, FUEL, FUEL], halves), ([REFL, FUEL, doubled], halves)
    light = ThermalMaterial(0.05, sink_coeff=0.01, sink_temperature=700.0,
                            heat_capacity=0.5, name="fuel")
    ctx = _slab_context(materials=before[0], material_map=halves,
                        thermal_materials=[REFL_TH, light, light],
                        feedback=ThermalFeedback(t_ref=[300.0, 800.0, 800.0],
                                                 doppler=[0.0, 0.0, 0.0]))
    steady = CoupledSolver(ctx).solve(tol=1e-10)
    T0 = np.asarray(steady.temperature)
    result = coupled_transient(ctx, t_end=1.0, dt=1.0, dt_thermal=1.0,
                               initial_coupled_steady=steady,
                               problem_at=lambda t: after if t > 0.0 else before,
                               thermal_rtol=1e-12)
    assert result.power[-1] == pytest.approx(1.0, abs=1e-10)

    flux = result.flux
    flux = (np.stack([asnumpy(f) for f in flux]) if isinstance(flux, (list, tuple))
            else asnumpy(flux))
    q = power_density(flux, after[0], halves,
                      total_power=ctx.total_power * result.power[-1],
                      cell_volume=ctx.thermal_solver().cell_volume)
    conduction = ConductionSolver(SLAB, ctx.thermal_materials, halves,
                                  bc="adiabatic", ambient_temperature=300.0,
                                  device="cpu", time_step=1.0)
    expected = asnumpy(conduction.step(q, T0, rtol=1e-13).temperature)
    assert np.max(np.abs(expected - T0)) > 0.5         # the heat really moved
    np.testing.assert_allclose(result.temperature, expected, rtol=0, atol=1e-9)


def test_coupled_transients_refuse_power_cells_without_heat_capacity():
    """``heat_capacity`` defaults to 0.0; in a fuel cell that silently turns
    the transient into quasi-steady conduction there. Both coupled transient
    drivers refuse it before the coupled steady solve; the steady coupling,
    which never reads rho*cp, still runs, and a non-fissile region may keep
    rho*cp = 0.

    Breaks checked on 2026-12-15: BREAKS_CAPACITY
    """
    bare = ThermalMaterial(0.05, sink_coeff=0.01, sink_temperature=700.0,
                           name="fuel")
    ctx = _slab_context(fuel_thermal=bare)
    with pytest.raises(ValueError, match="no heat capacity"):
        coupled_transient(ctx, t_end=1.0, dt=0.5)
    with pytest.raises(ValueError, match="no heat capacity"):
        quasistatic_coupled_transient(ctx, t_end=1.0, dt=0.5, shape_dt=1.0)
    assert CoupledSolver(ctx).solve(tol=1e-8).converged

    ok = _slab_context(refl_thermal=ThermalMaterial(0.3, name="refl"))
    result = coupled_transient(ok, t_end=1.0, dt=0.5, dt_thermal=0.5)
    assert np.all(np.isfinite(result.power))


def test_coupling_refuses_a_heat_pipe_sink_without_its_temperature():
    """``sink_temperature`` defaults to 0.0, which a sinked cell relaxes
    toward: the slab's fuel came out at 102-137 K instead of ~800 K. The
    default cannot be told apart from an explicit 0.0, and 0 K is never a
    heat-sink temperature in a coupled (absolute-kelvin) calculation, so both
    are refused when building the context; a region without heat pipes may
    leave it unset.

    Breaks checked on 2026-12-15: BREAKS_SINK
    """
    with pytest.raises(ValueError, match="sink_temperature"):
        _slab_context(fuel_thermal=ThermalMaterial(0.05, sink_coeff=0.01,
                                                   heat_capacity=3.5))
    with pytest.raises(ValueError, match="sink_temperature"):
        _slab_context(fuel_thermal=ThermalMaterial(
            0.05, sink_coeff=0.01, sink_temperature=0.0, heat_capacity=3.5))
    refl = _slab_context().thermal_materials[0]          # REFL_TH: no pipes
    assert refl.sink_coeff == 0.0 and refl.sink_temperature == 0.0


def _fake_search(monkeypatch, k_of_angle):
    calls = []

    class FakeSolver:
        def __init__(self, ctx):
            self.angle = ctx

        def solve(self, **_):
            calls.append(self.angle)
            return SimpleNamespace(k_eff=k_of_angle(self.angle), converged=True,
                                   peak_temperature=0.0)

    monkeypatch.setattr(coupling, "CoupledSolver", FakeSolver)
    return (lambda angle: angle), calls                  # rebuild: ctx = angle


def test_criticality_search_keeps_a_sign_changing_bracket(monkeypatch):
    """k dips from 0.9999 at 0 deg to 0.999 at 150 deg, then rises to 1.011
    at 180 deg: one root, at 150 + 30/11 deg. The old secant extrapolated
    twice past 0 deg, clamped both steps onto it, found |fb - fa| = 0 and
    raised "did not converge" after 4 solves with the root still bracketed.
    A smooth monotone curve must still be solved by the secant (9 solves on
    the cubic below; bisection would need about 29 to reach tol = 1e-9).

    Breaks checked on 2026-12-15: BREAKS_SEARCH
    """
    def dip(a):
        return 1.0 + ((-1e-4 - 9e-4 * a / 150.0) if a <= 150.0
                      else (-1e-3 + 1.1e-2 * (a - 150.0) / 30.0))

    rebuild, calls = _fake_search(monkeypatch, dip)
    angle, res = criticality_search(rebuild, {}, tol=1e-9)
    assert angle == pytest.approx(150.0 + 30.0 / 11.0, abs=1e-6)
    assert abs(res.k_eff - 1.0) < 1e-9

    rebuild, calls = _fake_search(monkeypatch,
                                  lambda a: 0.9 + 0.2 * (a / 180.0) ** 3)
    angle, res = criticality_search(rebuild, {}, tol=1e-9)
    assert abs(res.k_eff - 1.0) < 1e-9
    assert angle == pytest.approx(180.0 * 0.5 ** (1.0 / 3.0), abs=1e-6)
    assert len(calls) <= 12


def test_conduction_refuses_grids_and_operators_it_does_not_support():
    """A mismatched op_cls failed later on a missing attribute: it is refused
    up front; the supported pairings build with the physical cell volume. A
    MeshGroupOperator already weights each row by it, so a MeshGrid once
    reported 1e4 for 100 cm^2 cells and was refused (until 2027-01-01).

    Breaks checked on 2026-12-15: BREAKS_GRID
    """
    nodes = [(x, y) for y in (0.0, 10.0, 20.0) for x in (0.0, 10.0, 20.0)]
    quads = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]
    mesh = MeshGrid(assemble_mesh(nodes, quads, [0, 0, 0, 0]),
                    boundary_conditions="reflective")
    plane = Grid(shape=(2, 2, 1), size=(20.0, 20.0, 1.0))
    tri = TriGrid(shape=(2, 2, 2), side=10.0)
    for grid, op_cls, match in ((mesh, GroupOperator, "needs MeshGroupOperator"),
                                (object(), None, "not a object"),
                                (plane, TriGroupOperator, "needs GroupOperator"),
                                (tri, GroupOperator, "needs TriGroupOperator")):
        with pytest.raises(TypeError, match=match):
            ConductionSolver(grid, [FUEL_TH], np.zeros(getattr(grid, "shape", 1), int),
                             op_cls=op_cls, device="cpu")
    assert ConductionSolver(plane, FUEL_TH, device="cpu").cell_volume == 100.0
    for op_cls in (None, MeshGroupOperator):
        np.testing.assert_allclose(ConductionSolver(mesh, FUEL_TH, op_cls=op_cls, device="cpu").cell_volume, 100.0)
    assert ConductionSolver(tri, FUEL_TH, device="cpu").cell_volume == \
        pytest.approx(np.sqrt(3.0) / 4.0 * 100.0)
