"""C5G7 3D extension builder (garnet.benchmarks.c5g7.build_c5g7_3d).

Geometry and configurations follow OpenMOC's c5g7-3d-{unrodded,rodded-A,
rodded-B}.py / lattices.py / surfaces.py (see the builder's comment); the
reference eigenvalues are those of Stimpson, Collins and Downar, NSE 185(2)
(2017), Tables IV, VI-X.

Negative controls (results/c5g7/negative_control_builder.py, 2026-12-02):
the unfolding without mirroring (the quarter tiled instead of reflected)
fails the symmetry and the quarter-core equivalence tests; rods placed in
the bottom slice instead of the top fail the rod-count test.
"""

import warnings

import numpy as np
import pytest

from garnet import Grid
from garnet.benchmarks.c5g7 import build_c5g7_2d, build_c5g7_3d

ROD = 6                                   # control-rod pin cell index in the 3D builder


@pytest.mark.parametrize("config,rods", [("unrodded", (0, 0, 0)),
                                         ("rodded-A", (0, 0, 24)),
                                         ("rodded-B", (0, 24, 72))])
def test_rods_and_fuel_per_slice_follow_the_configuration(config, rods):
    """Rod pin cells per fuel slice (bottom, middle, top) of the quarter core:
    24 guide tubes per assembly; the reflector carries rods over all four
    assemblies (96) and the four fission chambers, no fuel; the fuel pins of
    every slice are those of the 2D benchmark."""
    p = build_c5g7_3d(config, refine=1, dz=7.14, full_core=False)
    assert p.material_map.shape == (51, 51, 9)
    fuel2d = int((build_c5g7_2d(1).pin_map < 4).sum())
    for i in range(3):
        pm = p.pin_maps[2 * i]
        assert int((pm == ROD).sum()) == rods[i]
        assert int((pm < 4).sum()) == fuel2d
    for pm in p.pin_maps[6:]:
        assert int((pm == ROD).sum()) == 96
        assert int((pm < 4).sum()) == 0
        assert int((pm == 5).sum()) == 4                 # fission chambers


def test_full_core_unfolding_mirrors_the_quarter():
    q = build_c5g7_3d("rodded-B", refine=2, dz=7.14, full_core=False)
    f = build_c5g7_3d("rodded-B", refine=2, dz=7.14, full_core=True)
    mm, h = f.material_map, f.material_map.shape[0] // 2
    np.testing.assert_array_equal(mm, mm[::-1])
    np.testing.assert_array_equal(mm, mm[:, ::-1])
    np.testing.assert_array_equal(mm[h:, h:], q.material_map)
    assert f.grid.size[0] == pytest.approx(2 * 64.26)


def test_layer_height_must_divide_7_14_cm():
    with pytest.raises(ValueError):
        build_c5g7_3d("unrodded", dz=5.0)
    assert build_c5g7_3d("unrodded", refine=1, dz=3.57).nz == 18


def test_unfolded_full_core_matches_the_reflective_quarter_core():
    """One unrodded fuel plane, identical layers with reflective ends: the
    full-core Cartesian 2D/1D solve (vacuum all round) gives the k of the
    quarter core with reflective symmetry planes in garnet.sn (the same
    diamond differencing and quadrature, an independent solver).
    Two cells per pin, CMFD on one pin cell (2 x 2 cells): at one cell per
    pin diamond differencing leaves negative fluxes in the vacuum corners
    that even 2 x 2 pin blocks do not average out at the first outers; the
    drift there is undefined and the CMFD step is rejected (before the
    guard: NaN, LinAlgError, job 468354; before that every step rejected
    and no convergence, job 464846). At 2 cells per pin the pin-cell CMFD
    is accepted from the first outer (job 465154: residual 2.6e-2 -> 6.4e-4
    in 3 outers)."""
    from garnet.cart_2d1d import CartSN2D1DSolver
    from garnet.sn import SNTransportSolver
    q = build_c5g7_3d("unrodded", refine=2, dz=7.14, full_core=False)
    f = build_c5g7_3d("unrodded", refine=2, dz=7.14, full_core=True)
    nq = q.grid.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kq = SNTransportSolver(Grid((nq, nq, 1), (64.26, 64.26, 1.0)), q.materials,
                               q.material_map[:, :, :1], n_polar=1, n_azi=8,
                               bc=(("reflective", "vacuum"), ("reflective", "vacuum"))
                               ).solve(tol_k=1e-10, tol_source=1e-9).k_eff
        nf = f.grid.shape[0]
        s = CartSN2D1DSolver(Grid((nf, nf, 2), (2 * 64.26, 2 * 64.26, 14.28)), f.materials,
                             np.repeat(f.material_map[:, :, :1], 2, axis=2),
                             axial_bc="reflective", n_polar=1, n_azi=8, cmfd_coarsening=2)
        r = s.solve(tol_k=1e-10, tol_source=1e-9)
    assert r.converged
    assert r.k_eff == pytest.approx(kq, abs=1e-7)
    assert 1.0 < r.k_eff < 1.4                           # an assembled, critical-ish core
