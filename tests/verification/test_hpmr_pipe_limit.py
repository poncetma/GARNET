"""The axial diffusion limit of the heat pipes in a pin-resolved HP-MR (2027-01-01): the axial D of a fuel hexagon must not
depend on how many cells show the pipes."""

import numpy as np

from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import FUEL, PIPE_AXIAL_LIMIT, hpmr_axial_diffusion_limit


def _mean_axial_d(refine, **options):
    """Per group, over the fuel hexagons at mid-height and above the fuel, where only the pipes go on."""
    core = hpmr_problem(refine, 10, 90.0, pins=True, transport_correction="outscatter", central="air")
    D = np.array([m.diffusion for m in core.materials])[np.asarray(core.material_map)]
    used = np.minimum(np.moveaxis(D, -1, 0), hpmr_axial_diffusion_limit(core, **options))
    fuel = np.asarray(core.raster.material_map) == FUEL
    return used[:, fuel][:, :, 5].mean(1), used[:, fuel][:, :, 9].mean(1), core


def test_the_limit_makes_the_axial_d_independent_of_the_mesh():
    (a, top_a, core), (b, top_b, _) = (_mean_axial_d(r) for r in (6, 12))
    (c, _, _), (d, _, _) = (_mean_axial_d(r, pipe=np.inf) for r in (6, 12))
    assert np.abs(b / a - 1).max() < 0.06 and np.abs(top_b / top_a - 1).max() < 0.06
    assert (d / c - 1).min() > 0.15                         # without the limit it grows in every group
    assert np.all(a < c)
    share = sum(core.pipe_share[m] * np.count_nonzero(core.material_map[..., 5] == m) for m in core.pipe_share)
    cells = np.count_nonzero(np.asarray(core.raster.material_map) == FUEL)
    pipes = sum(kind == "hp" for kind in core.pins.kind)
    area = core.grid.side ** 2 * np.sqrt(3.0) / 4.0
    assert abs(share * area / (pipes * np.pi * 0.97 ** 2) - 1) < 1e-6 and share < cells


def test_the_limit_is_a_third_of_the_pipe_and_never_below_the_graphite():
    core = _mean_axial_d(12)[2]
    limit, slots = hpmr_axial_diffusion_limit(core), np.asarray(core.material_map)
    pipe = next(m for m, share in core.pipe_share.items() if share == 1.0 and np.any(slots == m))
    graphite = next(m for m in core.materials if "graphite" in m.name and "blend" not in m.name)
    got = limit[:, slots == pipe][:, 0]
    np.testing.assert_allclose(got, np.maximum(PIPE_AXIAL_LIMIT, graphite.diffusion), rtol=1e-12)
    assert abs(PIPE_AXIAL_LIMIT - 0.97 * 2 / 3) < 1e-12 and got.min() < 1.0 < 5.0 < core.materials[pipe].diffusion.min()
