"""k and all-drum worth of the 3-D HP-MR against the published values.

ANL/NEAMS-24/3, Table 3-4, drums in / out: Griffin 0.940171 / 1.044869 (worth
10,658 pcm), Serpent 0.935949 / 1.04130 (10,810 pcm). Until 2026-12-30 nothing
compared GARNET with them, and the former geometry (graphite in the centre, Be
around the drums) went unnoticed.
"""
import numpy as np
import pytest

from garnet import TriSNTransportSolver
from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins

GRIFFIN = np.array([0.940171, 1.044869])       # drums in, out
K_LIMIT_PCM, WORTH_LIMIT = 500.0, 0.03         # the maintainer's, 2026-12-30
ORDER = 1.7                                    # in the mesh width: 2-D, refine 8, 16, 24


def _worth(k):
    return 1e5 * (1.0 / k[0] - 1.0 / k[1])


def _agrees(coarse, fine, ratio=1.5):
    """k in / out of two meshes, extrapolated, against Griffin."""
    fine, coarse = np.asarray(fine), np.asarray(coarse)
    k = fine + (fine - coarse) / (ratio ** ORDER - 1.0)
    return (np.abs(k - GRIFFIN).max() < 1e-5 * K_LIMIT_PCM
            and abs(_worth(k) / _worth(GRIFFIN) - 1.0) < WORTH_LIMIT)


def test_the_limits_tell_the_two_geometries_apart():
    """The stored values (request 0248; former: job 1497721, refine 8 only) decide
    as they should. Former geometry: k at least 4,679 pcm and the worth 20 % off
    at refine 8; granted the published core's mesh change it still fails."""
    r8, r12 = np.array([0.957061, 1.061976]), np.array([0.950043, 1.054877])
    former = np.array([0.998837, 1.091661])
    assert _agrees(r8, r12)
    assert not _agrees(former, former + (r12 - r8))
    assert abs(_worth(former) / _worth(GRIFFIN) - 1.0) > 0.15


@pytest.mark.slow
def test_pin_resolved_sn_reproduces_griffin():
    """Corner S_N, P0 corrected for out-scatter, 2 x 12 angles, 20 layers, refine 8
    and 12, about 11 minutes on a GH200. Measured (request 0248), extrapolated:
    k +280 / +285 pcm, worth -0.5 %. Neither mesh alone meets the limit on k."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"no GPU: {exc}")
    k = {}
    for refine in (8, 12):
        k[refine] = []
        for angle in (0.0, 180.0):
            p, _ = build_hpmr3d_pins(refine, 20, angle, transport_correction="outscatter")
            r = TriSNTransportSolver(
                p.grid, p.materials, p.material_map, n_polar=2, n_azi=12, active=p.active,
                mix_material=p.mix_material, mix_weight=p.mix_weight,
                device="gpu").solve(tol_k=1e-6, tol_source=1e-5)
            assert r.converged
            k[refine].append(r.k_eff)
    assert _agrees(k[8], k[12]), k
