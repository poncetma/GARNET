"""Quasi-static, coupled and stepped runs, effective kinetics and worths on unstructured meshes (2027-01-01).

``build_mesh(levels=0)`` is the triangular core of ``build()`` as an unstructured mesh: every run must give the
structured model's numbers, by another operator, other volumes and another linear solver. Cells of different size
and the non-orthogonal correction are in the core meshed along its drums (``_arc``)."""

import os

import numpy as np
import pytest

from garnet import (SN, HexLattice, Kinetics, Material, QuasiStatic, ThermalFeedback, ThermalMaterial, TimeControl,
                    Unsupported)
from garnet.backend import asnumpy
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr_thermal import hpmr_drum_ramp
from garnet.mesh import MeshGrid, assemble_mesh, extrude_mesh
from garnet.thermal import ConductionSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
FUEL = Material(name="fuel", diffusion=[1.3, 0.5], sigma_a=[0.011, 0.11], nu_sigma_f=[0.007, 0.19], chi=[1.0, 0.0],
                sigma_s=[[0.0, 0.019], [0.0, 0.0]])
BODY = Material(name="body", diffusion=[1.1, 0.35], sigma_a=[0.0006, 0.004], nu_sigma_f=[0.0, 0.0], chi=[1.0, 0.0],
                sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABSORBER = Material(name="absorber", diffusion=[0.9, 0.2], sigma_a=[0.03, 1.5], nu_sigma_f=[0.0, 0.0], chi=[1.0, 0.0],
                    sigma_s=[[0.0, 0.01], [0.0, 0.0]])
HOT = FUEL.replace(sigma_a=[0.011, 0.1097])
KINETICS = Kinetics(velocities=[1.0e7, 2.5e5], beta=[0.002, 0.0045], decay=[0.03, 0.4])
THERMAL = {"fuel": ThermalMaterial(conductivity=0.3, heat_capacity=2.5, sink_coeff=4e-4, sink_temperature=700.0),
           "body": ThermalMaterial(conductivity=0.6, heat_capacity=2.0),
           "absorber": ThermalMaterial(conductivity=0.2, heat_capacity=2.0),
           "void": ThermalMaterial(conductivity=0.1)}
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)


def _lattice(angle=70.0):
    lattice = HexLattice(pitch=14.0, refine=3).set_disk(1, FUEL).set_ring(2, BODY)
    lattice.set_drum((2, 0), BODY, ABSORBER, inner_radius=4.5, outer_radius=6.0, arc_deg=100.0, angle_deg=angle)
    return lattice.set_kinetics(KINETICS)


def _hot_core(model):
    laws = {m.name: 600.0 for m in model.materials}
    feedback = ThermalFeedback(np.array([laws[m.name] for m in model.materials]),
                               np.array([2e-3 if m.name == "fuel" else 0.0 for m in model.materials]))
    model.configure_thermal({k: THERMAL[k] for k in laws}, total_power=900.0, feedback=feedback, thermal_mask_bc=2e-3,
                            ambient_temperature=400.0, eigen_kwargs=TIGHT)
    return model


@pytest.fixture(scope="module")
def pair():
    """The core as a TriReactor and as a MeshModel, and the mesh cells in the raster's order."""
    lattice = _lattice()
    tri, mesh = lattice.build(), lattice.build_mesh(levels=0).to_model().set_kinetics(KINETICS)
    from garnet.coupling import coupling_vertices
    xy, flat = coupling_vertices(tri)
    shift = mesh.mesh.centroid.mean(0) - xy.mean(0)
    from scipy.spatial import cKDTree
    distance, order = cKDTree(mesh.mesh.centroid - shift).query(xy)
    assert distance.max() < 1e-9 and np.unique(order).size == xy.shape[0] == mesh.mesh.n_cells
    return _hot_core(tri), _hot_core(mesh), flat, order


def _same_field(tri, mesh, flat, order, rtol):
    a, b = asnumpy(tri), asnumpy(mesh)
    np.testing.assert_allclose(b[..., order], a.reshape(*a.shape[:b.ndim - 1], -1)[..., flat], rtol=rtol)


def _withdraw(model):
    hot = model.with_materials({"fuel": HOT}).materials
    return lambda t: {} if t <= 0 else {"fuel": hot[[m.name for m in model.materials].index("fuel")]}


@pytest.mark.parametrize("quasistatic", ["iqs", "adiabatic"])
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp2"])
def test_quasi_static_runs_are_the_structured_ones(pair, method, quasistatic):
    time = TimeControl(quasistatic=QuasiStatic(shape_dt=0.02, method=quasistatic))
    runs = [m.transient(0.04, 0.005, method=method, materials_at=_withdraw(m), device=DEVICE, time=time,
                        steady_kwargs=TIGHT) for m in pair[:2]]
    np.testing.assert_allclose(runs[1].power, runs[0].power, rtol=1e-7)
    assert runs[0].power[-1] > 1.02


def test_coupled_steady_state(pair):
    tri, mesh, flat, order = pair
    a, b = (m.coupled_steady(device=DEVICE, tol=1e-10) for m in (tri, mesh))
    assert b.k_eff == pytest.approx(a.k_eff, abs=1e-9)
    assert abs(a.k_eff - tri.steady(device=DEVICE, **TIGHT).k_eff) > 1e-4            # the feedback acts
    _same_field(a.temperature, b.temperature, flat, order, 1e-8)
    _same_field(a.power_density, b.power_density, flat, order, 1e-7)
    assert b.thermal.balance_residual < 1e-9


@pytest.mark.parametrize("quasistatic", [None, "iqs"])
def test_coupled_transients(pair, quasistatic):
    tri, mesh, flat, order = pair
    time = None if quasistatic is None else TimeControl(quasistatic=QuasiStatic(shape_dt=0.1))
    runs = [m.coupled_transient(0.4, 0.02, materials_at=_withdraw(m), device=DEVICE, time=time, dt_thermal=0.1)
            for m in (tri, mesh)]
    np.testing.assert_allclose(runs[1].power, runs[0].power, rtol=1e-6)
    _same_field(runs[0].temperature, runs[1].temperature, flat, order, 1e-7)
    assert runs[0].power[-1] > 1.05 and asnumpy(runs[1].temperature).max() > asnumpy(mesh.coupled_steady(device=DEVICE).temperature).max()


def test_kinetics_and_worth(pair):
    tri, mesh, _, _ = pair
    values = []
    for m in (tri, mesh):
        forward, adjoint = (m.steady(device=DEVICE, adjoint=a, **TIGHT) for a in (False, True))
        worth = m.reactivity_worth(m.with_materials({"fuel": HOT}), forward=forward, adjoint=adjoint, exact=True, device=DEVICE,
                                   **TIGHT)
        kin = forward.effective_kinetics(adjoint)
        values.append([kin.generation_time, *kin.beta, worth.first_order_pcm, worth.exact_pcm])
    np.testing.assert_allclose(values[1], values[0], rtol=1e-6)


@pytest.mark.parametrize("method", ["diffusion", "sp3", "sn"])
def test_a_stepper_marches_as_transient(pair, method):
    mesh = pair[1]
    options = dict(method=method, materials_at=_withdraw(mesh), device=DEVICE, steady_kwargs=dict(tol_k=1e-9, tol_source=1e-8),
                   time=TimeControl(scheme="bdf2"))
    if method == "sn":
        options["transport"] = SN(n_polar=1, n_azi=4)
    run, stepper = mesh.transient(0.03, 0.01, **options), mesh.stepper(0.03, 0.01, **options)
    stepper.advance(0.01)
    saved = stepper.state_to_bytes()
    first = stepper.advance(0.01)
    assert first is not None or stepper.time == pytest.approx(0.02)
    stepper.restore_state(stepper.state_from_bytes(saved))
    for _ in range(2):
        stepper.advance(0.01)
    np.testing.assert_allclose(stepper.result().power, run.power, rtol=1e-12)
    np.testing.assert_allclose(asnumpy(stepper.result().flux), asnumpy(run.raw.flux), rtol=1e-10)
    assert run.power[-1] > 1.01
    assert len(mesh.field_map().coords) == mesh.mesh.n_cells


# ---- cells of different size, non-orthogonal faces ---------------------------------------------------------------
@pytest.fixture(scope="module")
def arc():
    return hpmr_problem(2, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1)


def test_the_arc_mesh_needs_weights_and_gmres(arc):
    grid = arc.to_model().grid
    assert grid.nonorthogonal and grid.cell_volume.max() > 20 * grid.cell_volume.min()


@pytest.mark.parametrize("method", ["diffusion", "sp3"])
def test_quasi_static_drums_follow_the_transient(arc, method):
    """With the shape on every step IQS is the transient; a shape every second step stays within 1.2 %
    while the drums turn 10 degrees in 30 ms. Broken on purpose: see test_quasi_static_runs_are_the_structured_ones."""
    model, ramp = arc.to_model(), hpmr_drum_ramp(arc, angle_from=90.0, angle_to=100.0, t_ramp=0.03, n_angles=4)
    options = dict(method=method, at=ramp, device=DEVICE, steady_kwargs=dict(tol_k=1e-10, tol_source=1e-9))
    full = model.transient(0.04, 0.01, tol_step=1e-9, **options).power
    for shape_dt, rtol in ((0.01, 2e-7), (0.02, 1.2e-2)):
        time = TimeControl(quasistatic=QuasiStatic(shape_dt=shape_dt))
        quasi = model.transient(0.04, 0.01, time=time, iqs_kwargs=dict(tol_step=1e-9), **options).power
        np.testing.assert_allclose(quasi, full, rtol=rtol)
    assert full[-1] > 1.03


def test_worth_and_kinetics_on_the_arc_mesh(arc):
    """A small change of the fuel: first-order worth against two eigenvalues, error 10 times smaller for a 10 times
    smaller change (relative to it). Forward and adjoint k agree."""
    model = arc.to_model()
    fuel = next(m for m in model.materials if m.nu_sigma_f.any())
    forward, adjoint = (model.steady(device=DEVICE, adjoint=a, **TIGHT) for a in (False, True))
    assert adjoint.k_eff == pytest.approx(forward.k_eff, abs=1e-8)
    errors = []
    for size in (1e-2, 1e-3):
        worth = model.reactivity_worth(model.with_materials({fuel.name: fuel.replace(sigma_a=fuel.sigma_a * (1 + size))}),
                                       forward=forward, adjoint=adjoint, exact=True, device=DEVICE, **TIGHT)
        errors.append(abs(worth.first_order_pcm / worth.exact_pcm - 1.0))
    assert errors[0] < 0.02 and errors[1] < 0.15 * errors[0]
    kin = forward.effective_kinetics(adjoint)
    assert kin.beta.sum() == pytest.approx(model.kinetics.beta.sum(), rel=1e-6)    # one spectrum for all neutrons


# ---- conduction --------------------------------------------------------------------------------------------------
def _sheared(n, shear=0.4, length=10.0):
    """Quadrilaterals of unequal width, sheared: a non-orthogonal mesh of a strip of height 2."""
    x = length * np.linspace(0.0, 1.0, n + 1) ** 1.5
    m = max(2, n // 4)
    y = np.linspace(0.0, 2.0, m + 1)
    bend = shear * np.sin(np.pi * x / length)
    points = np.array([[xi, yj + b * np.sin(np.pi * yj / 2.0)] for xi, b in zip(x, bend) for yj in y])
    cells = [(i * (m + 1) + j, (i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1)
             for i in range(n) for j in range(m)]
    return assemble_mesh(points, cells, np.zeros(len(cells), dtype=int))


def test_conduction_converges_to_the_slab_solution():
    """k T'' + q = 0 between surfaces with a film coefficient, adiabatic top and bottom: second order, and the
    heat that enters leaves."""
    k, q, film, ambient, length = 0.4, 3.0, 0.05, 350.0, 10.0
    errors = []
    for n in (12, 24, 48):
        mesh = _sheared(n)
        sides = [film if abs(nx[0]) > 1 - 1e-9 and (abs(c[0]) < 1e-9 or abs(c[0] - length) < 1e-9) else "adiabatic"
                 for nx, c in zip(mesh.bface_normal, mesh.bface_center)]
        grid = MeshGrid(mesh, "reflective")
        assert grid.nonorthogonal
        solver = ConductionSolver(grid, [ThermalMaterial(conductivity=k)], mask_bc=sides, ambient_temperature=ambient,
                                  device=DEVICE)
        r = solver.solve(np.full(mesh.n_cells, q))
        x = mesh.centroid[:, 0]
        exact = ambient + q * length / 2 / film + q / (2 * k) * x * (length - x)
        errors.append(np.sqrt(np.average((asnumpy(r.temperature) - exact) ** 2, weights=mesh.area)))
        assert r.source_watts == pytest.approx(q * 20.0) and r.balance_residual < 1e-9
    assert errors[2] < 0.1 and errors[0] / errors[1] > 3.0 and errors[1] / errors[2] > 3.0


def test_surfaces_of_an_extruded_mesh():
    """``bc`` is the law of the ends, ``mask_bc`` of the sides: heat goes where it may."""
    mesh = extrude_mesh(_sheared(6), np.linspace(0.0, 30.0, 5))
    grid, mats = MeshGrid(mesh, "reflective"), [ThermalMaterial(conductivity=0.4)]
    power = np.full(mesh.n_cells, 2.0)
    for bc, mask, top, bottom in ((("adiabatic", "adiabatic", ("adiabatic", 0.1)), "adiabatic", True, False),
                                  ("adiabatic", 0.1, False, False)):
        solver = ConductionSolver(grid, mats, bc=bc, mask_bc=mask, ambient_temperature=300.0, device=DEVICE)
        r = solver.solve(power)
        temperature = asnumpy(r.temperature)
        layers = np.array([temperature[np.isclose(mesh.centroid[:, 2], z)].mean() for z in np.unique(mesh.centroid[:, 2])])
        assert r.balance_residual < 1e-9
        if top:
            assert np.all(np.diff(layers) < -1.0)
        else:
            np.testing.assert_allclose(layers, layers[0], rtol=1e-9)
    with pytest.raises(ValueError, match="mask_bc"):
        ConductionSolver(MeshGrid(_sheared(6)), mats, bc=0.1, mask_bc=0.1, device=DEVICE)
    with pytest.raises(ValueError, match="CG"):
        ConductionSolver(MeshGrid(_sheared(6)), mats, mask_bc=0.1, linear_solver="cg", device=DEVICE)


def test_what_stays_refused(pair):
    mesh = pair[1]
    with pytest.raises(Unsupported, match="quasi-static"):
        mesh.transient(0.02, 0.01, method="sn", device=DEVICE, time=TimeControl(quasistatic=QuasiStatic()))
    with pytest.raises(Unsupported):
        mesh.stepper(0.02, 0.01, state_at=lambda t: mesh)
    with pytest.raises(Unsupported):
        mesh.stepper(0.02, 0.01, precursor_flow=object())
    with pytest.raises(Unsupported):
        mesh.coupled_steady(method="sp3", device=DEVICE)
    with pytest.raises(Unsupported):
        mesh.face_geometry()
    sp3 = [mesh.steady("sp3", device=DEVICE, adjoint=a) for a in (False, True)]
    with pytest.raises(Unsupported):
        sp3[0].effective_kinetics(sp3[1])


def test_a_stepper_on_the_arc_mesh_hands_out_cell_fluxes(arc):
    """S_N on cells of very different size: the stepper works with contents, its result with fluxes. Broken on
    purpose: the structured grids' stepper class."""
    model = arc.to_model()
    options = dict(method="sn", transport=SN(n_polar=1, n_azi=4), device=DEVICE, steady_kwargs=dict(tol_k=1e-8, tol_source=1e-7),
                   at=hpmr_drum_ramp(arc, angle_from=90.0, angle_to=100.0, t_ramp=0.01, n_angles=2))
    run, stepper = model.transient(0.02, 0.01, **options), model.stepper(0.02, 0.01, **options)
    for _ in range(2):
        stepper.advance(0.01)
    np.testing.assert_allclose(asnumpy(stepper.result().flux), asnumpy(run.raw.flux), rtol=1e-9)
    np.testing.assert_allclose(stepper.result().power, run.power, rtol=1e-12)


@pytest.mark.parametrize("layers", [None, pytest.param(10, marks=pytest.mark.slow)])
def test_coupled_hpmr_on_the_arc_mesh(layers):
    """The rated power goes in and comes out, by the heat pipes and the vessel, with the temperatures of the standard mesh
    within 2 %; a drum turn, which changes the materials of the arc's ends, raises both power and fuel temperature."""
    from garnet.benchmarks.hpmr_thermal import RATED_POWER_W, build_hpmr_coupling
    from garnet.coupling import CoupledSolver, coupled_transient
    size = dict(refine=1) if layers else dict(refine=2)
    arc = hpmr_problem(layers=layers, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, **size)
    raster = hpmr_problem(layers=layers, drums=90.0, data="placeholder", **size)
    contexts = [build_hpmr_coupling(p, device=DEVICE, eigen_kwargs=dict(tol_k=1e-8, tol_source=1e-7)) for p in (arc, raster)]
    states = [CoupledSolver(c).solve(tol=1e-7, anderson_depth=5) for c in contexts]
    watts = np.sum(asnumpy(contexts[0].thermal_solver().cell_volume) * asnumpy(states[0].power_density))
    assert watts == pytest.approx(RATED_POWER_W * (1.0 if layers else 1.0 / 160.0), rel=1e-9)
    assert states[0].thermal.balance_residual < 1e-7
    assert states[0].temperature.max() == pytest.approx(states[1].temperature.max(), rel=0.02)
    if layers is None:
        ramp = hpmr_drum_ramp(arc, angle_from=90.0, angle_to=93.0, t_ramp=0.1, n_angles=3)
        assert len(ramp(0.05)[0]) != len(ramp(0.0)[0])
        run = coupled_transient(contexts[0], 0.5, 0.05, problem_at=ramp, dt_thermal=0.25, initial_coupled_steady=states[0])
        assert run.power[-1] > 1.02 and run.peak_temperature[-1] > states[0].temperature.max()
