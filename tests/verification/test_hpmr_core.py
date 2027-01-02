"""garnet.benchmarks.hpmr_core: one function for every HP-MR core.

On 2026-12-31 its problems were compared with those of the seven former
builders on the former code: 118 cores (2-D, 3-D, pins, local and conforming
meshes, three absorbers, both geometries and libraries), 1652 fields, bit for bit the
same. Here the former names must still give that object, through a warning.
"""

import dataclasses

import numpy as np
import pytest

from garnet.benchmarks import hpmr as H, hpmr_core, hpmr_core_pins as P, hpmr_problem
from garnet.benchmarks.hpmr_thermal import hpmr_endfb8_builtin, hpmr_kinetics_11g

ANGLES = 15.0 * np.arange(12)


def _same(a, b):
    """Every array and material of two problems, exactly."""
    compared = 0
    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and np.array_equal(x, y), field.name
            compared += 1
        elif field.name == "materials":
            assert [m.name for m in x] == [m.name for m in y]
            for m, n in zip(x, y):
                for k, v in vars(m).items():
                    if isinstance(v, np.ndarray):
                        assert np.array_equal(v, getattr(n, k)), (m.name, k)
            compared += 1
    assert compared >= 4
    limits = [getattr(p, "axial_diffusion_limit", None) for p in (a, b)]
    assert (limits[0] is None) == (limits[1] is None)
    if limits[0] is not None:
        assert np.array_equal(*limits)


CASES = [
    (lambda: hpmr_problem(4, drums=ANGLES),
     lambda: H.build_hpmr2d(4, ANGLES, hpmr_endfb8_builtin(), absorber="polar")),
    (lambda: hpmr_problem(4, 10, 30.0, data="placeholder", absorber="raster"),
     lambda: H.build_hpmr3d(4, 10, 30.0)),
    (lambda: hpmr_problem(3, 10, 30.0, geometry="former"),
     lambda: H.build_hpmr3d(3, 10, 30.0, hpmr_endfb8_builtin(True, geometry="former"),
                            absorber="polar", geometry="former")),
    (lambda: hpmr_problem(3, drums=30.0, pins=True, mixing="two", absorption="library"),
     lambda: P.build_hpmr2d_pins(3, 30.0, mixing="two", absorption="library")[0]),
    (lambda: hpmr_problem(3, 10, 30.0, pins=True),
     lambda: P.build_hpmr3d_pins(3, 10, 30.0)[0]),
    (lambda: hpmr_problem(3, drums=30.0, mesh="local", levels=2, data="placeholder"),
     lambda: H.hpmr_locally_refined_problem(3, 30.0, 2)),
    (lambda: hpmr_problem(3, drums=30.0, mesh="conforming", pins=True, sectors=48),
     lambda: H.hpmr_conforming_problem(core=P.build_hpmr2d_pins(3, 30.0)[0], sectors=48)),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_the_former_names_give_the_same_core_with_a_warning(case):
    """Broken on purpose: another drum angle, refinement or absorber on one side
    differs in the material map or the mix weights."""
    new, former = CASES[case]
    with pytest.warns(DeprecationWarning, match="hpmr_problem"):
        old = former()
    _same(new(), old)
    with pytest.raises(AssertionError):
        _same(hpmr_problem(4, drums=ANGLES), hpmr_problem(4, drums=ANGLES + 1.0))


def test_the_model_carries_everything():
    core = hpmr_core(3, layers=10, drums=30.0)
    assert np.array_equal(core.axial_diffusion_limit, core.problem.axial_diffusion_limit)
    assert np.array_equal(core.mix_weight, core.problem.mix_weight)
    np.testing.assert_array_equal(core.kinetics.beta, hpmr_kinetics_11g().beta)
    assert hpmr_core(3, data="placeholder").kinetics.velocities.size == 2
    assert core.pins is None and hpmr_core(3, pins=True).pins.xy.shape[1] == 2
    mesh = hpmr_core(3, mesh="local", levels=1)
    assert mesh.kinetics.beta.size == 6 and mesh.problem.mesh is mesh.mesh
    # a list of materials: the kinetics follow its groups
    assert hpmr_problem(3, data=hpmr_endfb8_builtin()).kinetics.beta.size == 6
    # the drums inserted hold the core down (0 degrees is towards the centre)
    k = [hpmr_core(3, drums=a, data="placeholder").steady(device="cpu").k_eff for a in (0.0, 180.0)]
    assert k[1] - k[0] > 0.02


@pytest.mark.parametrize("kw, error, match", [
    (dict(pins=True, mesh="conforming", pin_rings=(2, 1)), ValueError, "pin_sectors"),
    (dict(pins=True, pin_sectors=6), TypeError, "pin_sectors"),
    (dict(mesh="conforming", pin_sectors=6), TypeError, "pin_sectors"),
    (dict(layers=12, mesh="conforming"), ValueError, "multiple of 10"),
    (dict(pins=True, mesh="local"), ValueError, "homogenized"),
    (dict(pins=True, absorber="raster"), ValueError, "absorber"),
    (dict(mesh="local", absorber="smeared"), ValueError, "absorber"),
    (dict(mesh="hexagonal"), ValueError, "mesh"),
    (dict(data="endf7"), ValueError, "data"),
    (dict(geometry="vtb"), ValueError, "geometry"),
    (dict(levels=2), TypeError, "levels"),
    (dict(mixing="two"), TypeError, "mixing"),
    (dict(pins=True, data=[]), ValueError, "core_materials"),
    (dict(layers=12), ValueError, "multiple of 10"),
])
def test_what_does_not_go_together_is_refused(kw, error, match):
    with pytest.raises(error, match=match):
        hpmr_core(2, **kw)


@pytest.mark.parametrize("layers", [None, 10])
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp1"])
def test_the_unrefined_mesh_is_the_standard_core(method, layers):
    """The triangular raster and the same cells as an (extruded) unstructured mesh: two
    solvers, one k. Until 2026-12-31 a mesh model gave SP_N and SDP_N the Robin vacuum
    instead of the coupled Marshak one: 0.7 pcm off in 2-D, 7 to 10 in 3-D."""
    k = [hpmr_core(2, layers, 90.0, data="placeholder", **kw).steady(method, device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff
         for kw in ({}, dict(mesh="local", levels=0))]
    assert k[1] == pytest.approx(k[0], abs=2e-8)


@pytest.mark.parametrize("geometry", ["published", "former"])
def test_the_extruded_arc_mesh_holds_the_same_core(geometry):
    """Volume of every material against the standard 3-D core, and the axial limits: in the
    central channel and around the drums only."""
    core = hpmr_problem(4, 10, 30.0, mesh="conforming", sectors=24, absorber_rings=1, geometry=geometry)
    raster = hpmr_problem(4, 10, 30.0, geometry=geometry)
    stands_for = core.material_slot[core.cell_material]
    volume = lambda i: core.mesh.area[stands_for == i].sum()
    cell = np.sqrt(3) / 4 * raster.grid.side ** 2 * 20.0
    slot = np.arange(len(raster.materials)) if raster.material_slot is None else raster.material_slot
    for i in (H.FUEL, H.BE_REFLECTOR, H.AXIAL_REFLECTOR):
        assert volume(i) == pytest.approx(cell * (slot[raster.material_map] == i).sum(), rel=1e-9)
    arcs = 12 * np.pi / 4 * (H.DRUM_RADIUS ** 2 - H.DRUM_ABSORBER_INNER ** 2) * 200.0
    assert volume(H.DRUM_ABSORBER) == pytest.approx(arcs, rel=1e-9)
    height = core.mesh.centroid[:, 2]
    assert height[stands_for == H.FUEL].min() > 20.0 and height[stands_for == H.FUEL].max() < 180.0
    limit = core.axial_diffusion_limit
    if geometry == "former":
        assert limit is None
        return
    assert np.array_equal(np.isfinite(limit).all(axis=0), stands_for == H.CENTRAL)
    assert set(np.round(np.unique(limit), 3)) >= {0.7, round(H.CENTRAL_AXIAL_LIMIT, 3)}
    assert np.array_equal(core.to_model().axial_diffusion_limit, limit)


@pytest.mark.parametrize("layers", [None, 10])
def test_turning_the_drums_keeps_the_mesh(layers):
    """``turned`` gives the core built at that angle, on the same mesh object."""
    kw = dict(layers=layers, mesh="conforming", sectors=24, absorber_rings=1, data="placeholder")
    core, built = hpmr_problem(2, drums=90.0, **kw), hpmr_problem(2, drums=97.0, **kw)
    there = core.turned(97.0)
    assert there.mesh is core.mesh and np.array_equal(built.mesh.centroid, core.mesh.centroid)
    assert np.array_equal(there.cell_material, built.cell_material)
    assert not np.array_equal(there.cell_material, core.cell_material)
    for a, b in zip(there.materials, built.materials):
        assert np.array_equal(a.sigma_a, b.sigma_a) and np.array_equal(a.diffusion, b.diffusion)
    with pytest.raises(ValueError, match="turn"):
        dataclasses.replace(core, rebuild=None).turned(97.0)


def test_a_drum_transient_on_the_arc_mesh_follows_its_static_worth():
    """All drums from 90 to 94 degrees in 0.5 s, between two sector lines: P(1 s) against point
    kinetics with the static k of every frame. 1.0797 against 1.0780; with the linear mix, whose
    static worth is 18 pcm instead of 45, 1.032: the reactivity of the other one misses by 60 %."""
    from scipy.integrate import solve_ivp
    from garnet.benchmarks.hpmr_thermal import hpmr_drum_ramp, hpmr_drum_worth
    core = hpmr_problem(2, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=2)
    ramp = hpmr_drum_ramp(core, angle_from=90.0, angle_to=94.0, t_ramp=0.5, n_angles=5)
    worth = hpmr_drum_worth(90.0, ramp.angles, core=core)
    rho = 1e-5 * np.array([worth[a] for a in ramp.angles])
    assert (np.diff(rho) > 0).all() and 40e-5 < rho[-1] < 50e-5
    result = core.to_model().transient(1.0, 0.025, at=ramp, device="cpu")
    # adjoint-weighted, from the standard mesh: mesh models have no effective_kinetics
    beta, decay, generation = 0.0065, np.ravel(core.kinetics.decay)[0], 3.77e-5

    def rate(t, y):
        r = rho[min(4, int(round(4 * t / 0.5)))]
        return [(r - beta) / generation * y[0] + decay * y[1], beta / generation * y[0] - decay * y[1]]
    expected = solve_ivp(rate, (0, 1), [1.0, beta / generation / decay], method="BDF", rtol=1e-9,
                         atol=1e-12, max_step=2e-3).y[0, -1] - 1.0
    rise = result.power[-1] / result.power[0] - 1.0
    assert rise == pytest.approx(expected, rel=0.05)
