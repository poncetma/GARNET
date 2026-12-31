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
    (dict(layers=10, mesh="local"), ValueError, "2-D"),
    (dict(layers=10, mesh="conforming"), ValueError, "2-D"),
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
