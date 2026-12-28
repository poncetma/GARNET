"""BIBLIS (2D vacuum) and IAEA (3D albedo) diffusion benchmarks.

These exercise the Robin/albedo boundary term and the active-cell mask for
non-rectangular cores. BIBLIS (default data = the published specification)
k and assembly powers are checked against the published PANIC reference, and
BIBLIS with FEMFFUSION's own cross sections (xs="femffusion") against
FEMFFUSION's converged FE3 k; IAEA-3D k and node powers against FEMFFUSION's
FE3 results. Mesh ladders and the stored GH200 IAEA ladder (r <= 28):
vv/verification/code-to-code/biblis-iaea/.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from garnet import DiffusionEigenSolver
from garnet.benchmarks import build_biblis, build_iaea
from garnet.benchmarks.biblis import K_FEMFFUSION as BIBLIS_K_FEMFFUSION
from garnet.benchmarks.biblis import K_PUBLISHED as BIBLIS_K_PUBLISHED
from garnet.benchmarks.biblis import K_REFERENCE as BIBLIS_K_REFERENCE
from garnet.benchmarks.biblis import (SIGMA_A2_MAT1_FEMFFUSION,
                                      SIGMA_A2_MAT1_PUBLISHED,
                                      assembly_power_published)
from garnet.benchmarks.iaea import K_FEMFFUSION_FE3 as IAEA_K_FEMFFUSION_FE3
from garnet.benchmarks.iaea import K_PUBLISHED as IAEA_K_PUBLISHED
from garnet.benchmarks.iaea import K_REFERENCE as IAEA_K_REFERENCE

TOL = dict(tol_k=1e-8, tol_source=1e-7)


def _solve(p):
    return DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                                active=p.active, mask_bc=p.mask_bc,
                                device="cpu").solve(**TOL)


def test_biblis_geometry():
    p = build_biblis(refine=2)
    assert p.grid.shape == (34, 34, 1)
    assert int(p.active.sum()) == 257 * 4        # matches FEMFFUSION active cells
    # Fully symmetric octagonal core.
    m = p.material_map[:, :, 0]
    assert np.array_equal(m, m[:, ::-1]) and np.array_equal(m, m.T)


def test_biblis_cross_section_options():
    # Default = published specification; "femffusion" differs from it in
    # material 1's thermal absorption only (FEMFFUSION's biblis.xsec digit swap).
    assert BIBLIS_K_REFERENCE == BIBLIS_K_PUBLISHED == 1.02511
    assert BIBLIS_K_FEMFFUSION == 1.025258
    pub, ff = build_biblis(1), build_biblis(1, xs="femffusion")
    assert pub.materials[1].sigma_a[1] == SIGMA_A2_MAT1_PUBLISHED == 0.0750580
    assert ff.materials[1].sigma_a[1] == SIGMA_A2_MAT1_FEMFFUSION == 0.0750058
    for i, (a, b) in enumerate(zip(pub.materials, ff.materials)):
        for f in ("diffusion", "sigma_a", "nu_sigma_f", "sigma_s", "chi"):
            x, y = np.asarray(getattr(a, f)), np.asarray(getattr(b, f))
            same = x == y
            if i == 1 and f == "sigma_a":
                assert same.tolist() == [True, False]
            else:
                assert same.all(), (i, f)
    with pytest.raises(ValueError):
        build_biblis(1, xs="xsec")


def test_biblis_femffusion_data_converges_to_femffusion_reference():
    # Like with like: FEMFFUSION's own cross sections (xs="femffusion") against
    # its extrapolated FE3 diffusion limit K_FEMFFUSION = 1.025258 +- 0.5 pcm.
    # The cell-centred FV error is +341 / +72.3 / +13.8 pcm at 2 / 4 / 8 cells
    # per assembly (second order from above), so the 8-cell mesh must sit
    # within 30 pcm and closer than the 4-cell one. Shown to fail with the old
    # 1.0287 constant, with a 0.3 % thermal-absorption error in one fuel, and
    # with the default (published) data, whose material-1 Sigma_a2 moves k by
    # -15.3 pcm (r = 8: -1.5 pcm, below zero). It cannot see boundary or
    # face-mean defects: the reflector screens the boundary (vacuum vs
    # reflective moves k by 3 pcm) and all compositions share nearly the same
    # D; tests/verification covers those.
    k = {c: _solve(build_biblis(refine=c, xs="femffusion")) for c in (4, 8)}
    assert all(r.converged for r in k.values())
    err = {c: k[c].k_eff - BIBLIS_K_FEMFFUSION for c in k}
    assert 0.0 < err[8] < 3e-4
    assert err[8] < err[4] / 3.0



# Published BIBLIS reference: k = 1.02511 and the octant assembly-power map of
# the analytic nodal code PANIC (4 x 4 nodes/assembly) as given in Cherezov et
# al., Ann. Nucl. Energy 206 (2024) 110575, Fig. 2 (see garnet.benchmarks.biblis).
# It uses the benchmark's material-1 Sigma_a2 = 0.0750580: the default data.
# Measured cell-centred FV errors (CPU, this file's TOL, re-measured
# 2026-12-04 with the published data as default): r -> (dk pcm vs
# 1.02511, max |dP| %, RMS dP %) over the 193 fuel assemblies. At r = 32 (37 s,
# not run here) they are +0.54 pcm, 0.116 %, 0.055 %: GARNET converges onto the
# published solution to within the reference's own 3-decimal rounding (<= 0.09 %).
BIBLIS_MEASURED = {8: (13.32, 0.721, 0.379), 16: (2.54, 0.344, 0.163)}
BIBLIS_K_BAND_PCM = 3.0   # 1/5 of the 15 pcm material-1 Sigma_a2 discrepancy
BIBLIS_MAX_BAND = 0.1     # %-points
BIBLIS_RMS_BAND = 0.05    # %-points


def _biblis_power_errors(r, reference=None, **build_kw):
    """(dk pcm vs K_PUBLISHED, max |dP| %, RMS dP %) for BIBLIS at r cells/assembly.

    Assembly power = nuSigma_f-weighted reaction rate per assembly (nu is 2.47
    in every fuel, so this is the fission power), normalised to mean 1 over the
    193 fuel assemblies, the reference's normalisation.
    """
    ref = BIBLIS_PUBLISHED_POWER if reference is None else reference
    p = build_biblis(refine=r, **build_kw)
    res = _solve(p)
    assert res.converged
    w = np.stack([np.asarray(m.nu_sigma_f) for m in p.materials])
    dens = np.einsum("g...,...g->...", res.flux_numpy, w[p.material_map])[:, :, 0]
    node = dens.reshape(17, r, 17, r).sum(axis=(1, 3))
    fuel = ~np.isnan(ref)
    node = node / node[fuel].mean()
    rel = (node[fuel] - ref[fuel]) / ref[fuel]
    return ((res.k_eff - BIBLIS_K_PUBLISHED) * 1e5, 100 * np.abs(rel).max(),
            100 * np.sqrt(np.mean(rel ** 2)))


BIBLIS_PUBLISHED_POWER = assembly_power_published()


def test_biblis_published_reference_map():
    ref = BIBLIS_PUBLISHED_POWER
    fuel = ~np.isnan(ref)
    base = build_biblis(1).material_map[:, :, 0]
    # The 193 reference positions are exactly the non-reflector cells of the map.
    assert int(fuel.sum()) == 193
    assert np.array_equal(fuel, (base > 0) & (base != 3))
    assert np.array_equal(ref[fuel], ref.T[fuel]) and np.array_equal(ref[fuel], ref[::-1][fuel])
    assert abs(ref[fuel].mean() - 1.0) < 2e-4             # 1.00012 (3-decimal rounding)


def test_biblis_keff_and_assembly_power_vs_published():
    """BIBLIS at r = 8 and 16 cells/assembly (~4 s on one CPU thread) against
    the published PANIC k and assembly powers, with the default (published)
    cross sections. Pins the measured FV error with bands well below the effect
    of a real defect, plus the convergence trend (errors drop >= 2x from r = 8
    to 16).

    Broken on purpose (k shift and power errors at r = 8 / 16; each fails):
    FEMFFUSION's material-1 Sigma_a2 0.0750058 in the default _XS (the data
    before 2026-12-04): dk 13.3 -> 28.6 / 2.5 -> 17.8 pcm, RMS 0.379 -> 0.443 /
    0.163 -> 0.257 %; reflector Sigma_a2 +2 %:
    -2.8 / -3.2 pcm, max 0.72 -> 0.93 / 0.34 -> 0.58 %; periphery fuel 4
    Sigma_tr1 +1 %: +10.8 pcm, max -> 1.03 / 0.71 %; centre assembly 1 -> 8:
    -32.7 pcm, max -> 16.4 %; reference map rolled one row: max -> 100 %; two
    adjacent reference entries swapped: max -> 13.4 / 13.1 %. Not visible (still
    passes): fuel-1 Sigma_tr2 +0.3 % (+0.03 pcm, +0.005 %-pt: all fuels share
    nearly the same D) and a transposed reference (the map is octant-symmetric).
    """
    res = {}
    for r in (8, 16):
        dk, pmax, prms = _biblis_power_errors(r)
        k_meas, max_meas, rms_meas = BIBLIS_MEASURED[r]
        assert abs(dk - k_meas) < BIBLIS_K_BAND_PCM, (r, dk)
        assert abs(pmax - max_meas) < BIBLIS_MAX_BAND, (r, pmax)
        assert abs(prms - rms_meas) < BIBLIS_RMS_BAND, (r, prms)
        res[r] = (dk, pmax, prms)
    assert 0.0 < res[16][0] < res[8][0] / 3.0
    assert res[16][1] < 0.6 * res[8][1] and res[16][2] < 0.6 * res[8][2]


def _iaea_errors(r):
    """k error (pcm) vs the FE3 limit and node-power errors (%) vs the FE3 map at r cells/node.

    Node power = nuSigma_f-weighted power density per 20 cm node, divided by the
    core-average density over all active cells (FEMFFUSION's normalisation, as in
    vv/verification/code-to-code/biblis-iaea/run_cases.py). The relative error is taken
    over the 3009 fuel nodes of the reference map; returns (dk, max, rms, per-node rel).
    """
    # layout="femffusion" (2026-12-16): the FE3 k and node map were solved on
    # FEMFFUSION's rod layout (top-reflector rod at (4, 11)); build_iaea now
    # defaults to the specification layout, (4, 12), which moves node
    # [z=17, 4, 11] by 2-7 %. IAEA_MEASURED is on the FEMFFUSION layout.
    p = build_iaea(refine=r, layout="femffusion")
    res = _solve(p)
    assert res.converged
    w = np.stack([np.asarray(m.nu_sigma_f) for m in p.materials])
    act = np.asarray(p.active)
    dens = np.where(act, np.einsum("g...,...g->...", res.flux_numpy, w[p.material_map]), 0.0)
    node = dens.reshape(17, r, 17, r, 19, r).sum(axis=(1, 3, 5))
    vol = act.reshape(17, r, 17, r, 19, r).sum(axis=(1, 3, 5))
    node = node / np.maximum(vol, 1) / (dens.sum() / act.sum())
    node = node.transpose(2, 0, 1)                    # [z][row][col], the reference layout
    fuel = IAEA_FE3_NODE_POWER > 1e-5
    rel = (node[fuel] - IAEA_FE3_NODE_POWER[fuel]) / IAEA_FE3_NODE_POWER[fuel]
    return ((res.k_eff - IAEA_K_FE3) * 1e5, 100 * np.abs(rel).max(),
            100 * np.sqrt(np.mean(rel ** 2)), rel)


def _load_iaea_fe3_map():
    ref = json.loads(IAEA_FE3_JSON.read_text())
    node = np.array([[[np.nan if v is None else v for v in row] for row in pl]
                     for pl in ref["node_power"]], float)          # [z][row][col]
    return ref["k"], node


# Reference choice (iaea.K_REFERENCE since 2026-12-05): the FEMFFUSION FE3
# limit 1.0290729 (+-0.1 pcm), not the published 1.02903 (iaea.K_PUBLISHED). The FE3 limit is the converged solution of this exact
# diffusion problem (same transcribed cross sections, albedo 0.4695), it is
# independently reproduced by GARNET's own GH200 mesh ladder (limit 1.0290729
# +- 0.8 pcm, r = 1..28), and it comes with the node-power map used below, so k
# and powers are checked against one consistent solution. The published 1.02903
# is rounded to 1 pcm and sits 4.3 pcm lower; that difference is below the
# 5 pcm bands here, so the tests cannot tell the two apart and do not try to.
IAEA_FE3_JSON = (Path(__file__).resolve().parents[2] / "vv" / "verification"
                 / "code-to-code" / "garnet-vs-femffusion" / "data" / "reference" / "iaea3d.json")
_k_json, IAEA_FE3_NODE_POWER = _load_iaea_fe3_map()
IAEA_K_FE3 = IAEA_K_FEMFFUSION_FE3
assert abs(_k_json - IAEA_K_FE3) < 1e-7


def test_iaea_reference_constants():
    # K_REFERENCE is the converged FE3 limit (decided 2026-12-05); the published
    # value is kept as K_PUBLISHED and is 4.3 pcm below it (not quite converged).
    assert IAEA_K_REFERENCE == IAEA_K_FEMFFUSION_FE3 == 1.0290729
    assert IAEA_K_PUBLISHED == 1.02903
    assert abs((IAEA_K_REFERENCE - IAEA_K_PUBLISHED) * 1e5 - 4.29) < 0.01

# Measured cell-centred FV errors (CPU, this file's solver tolerances; the
# stored GH200 ladder reproduces k to < 0.02 pcm and the power errors to
# < 0.01 %-pt): r -> (dk pcm, max |dP| %, RMS dP %).
IAEA_MEASURED = {1: (322.38, 33.46, 10.69), 2: (-1.44, 31.02, 11.98),
                 3: (-41.74, 25.02, 9.48), 4: (-41.12, 19.16, 7.17)}
K_BAND_PCM = 5.0      # 250x the CPU/GH200 reproducibility, ~1/8 of the r = 3..4 error
MAX_BAND = 0.5        # %-points on the max node-power error
RMS_BAND = 0.2        # %-points on the RMS node-power error


def test_iaea_geometry():
    p = build_iaea(refine=2)
    assert p.grid.shape == (34, 34, 38)
    assert int(p.active.sum()) == 241 * 19 * 8   # 241 active/plane, 19 planes, r^3
    assert IAEA_FE3_NODE_POWER.shape == (19, 17, 17)
    assert int((IAEA_FE3_NODE_POWER > 1e-5).sum()) == 3009


def _check_iaea_mesh(r):
    dk, pmax, prms, _ = _iaea_errors(r)
    k_meas, max_meas, rms_meas = IAEA_MEASURED[r]
    assert abs(dk - k_meas) < K_BAND_PCM, (r, dk)
    assert abs(pmax - max_meas) < MAX_BAND, (r, pmax)
    assert abs(prms - rms_meas) < RMS_BAND, (r, prms)
    return dk, pmax, prms


def test_iaea_keff_and_node_power_coarse_meshes():
    """IAEA-3D at r = 1, 2, 3 cells/node (5-10 s on one CPU thread).

    k alone at r = 2 is a poor check: the FV error crosses zero there by
    coincidence (+322 / -1.4 / -41.7 / -41.1 pcm at r = 1 / 2 / 3 / 4, then
    monotone from below: -27 pcm at r = 6, -1.7 at r = 28 on GH200) while node
    powers are still 31 % off; they fall below 1 % only at r >= 24. So the test
    pins the measured discretization error against the FE3 limit and the FE3
    node map at three meshes, which brackets the sign crossing, with bands
    far below the effect of a real defect. Broken on purpose (k error shift at
    r = 1/2/3 in pcm; power errors at r = 3): interior-fuel Sigma_a2 +0.3 %:
    -260/-264/-261 pcm, RMS 9.48 -> 8.03 %; rodded-fuel Sigma_a2 +1 %: -15/-21/-23
    pcm; exterior-fuel Sigma_tr1 +1 %: +8.6/+8.0/+8.0 pcm; reflector Sigma_a2
    +2 %: -2.9/-4.8/-6.2 pcm, max at r = 2 31.02 -> 31.67 %; one interior node
    -> rodded fuel: -31/-39/-40 pcm, max 25 -> 46 %; reference k swapped for the
    unconverged FE3 level-0 1.029138: -6.5 pcm; reference map flipped in z: max
    at r = 1 33.5 -> 329 %. Each of these fails the test. Not visible (the test
    still passes): the outer albedo 0.4695 -> 0.5 (0.3 pcm, screened by the
    reflector), an x-y transpose of the near-symmetric map (+0.09 %-pt), and the
    published 1.02903 in place of the FE3 limit (4.3 pcm).
    """
    res = {r: _check_iaea_mesh(r) for r in (1, 2, 3)}
    # Sign crossing between r = 1 and r = 3; powers converge from r = 2 to 3.
    assert res[1][0] > 300.0 and res[3][0] < -30.0
    assert res[3][1] < res[2][1] and res[3][2] < res[2][2]


def test_iaea_keff_and_node_power_r4():
    """r = 4 cells/node (0.29 M cells, ~12 s on one CPU thread at these
    tolerances): -41.1 pcm vs the FE3 limit, node powers 19.2 % max / 7.2 % RMS.
    Checks the trend from r = 2 (pinned by the test above): k leaves the
    coincidental crossing and the power errors drop ~1.6x. Broken on purpose at
    r = 4: exterior-fuel Sigma_tr1 +1 % moves k by +8.0 pcm (fails the 5 pcm
    band); reflector Sigma_a2 +2 % moves k by -7.1 pcm and the max power error
    by +1.0 %-pt (fails both).
    """
    dk4, max4, rms4 = _check_iaea_mesh(4)
    dk2, max2, rms2 = IAEA_MEASURED[2]
    assert dk4 < dk2 - 30.0
    assert max4 < 0.7 * max2 and rms4 < 0.7 * rms2


def test_boundary_barely_matters_for_reflected_iaea():
    # The thick reflector screens the outer boundary: k is nearly BC-independent.
    p = build_iaea(refine=1)
    kw = dict(active=p.active, device="cpu")
    k_alb = DiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                 bc=p.bc, mask_bc=p.mask_bc, **kw).solve(**TOL).k_eff
    k_ref = DiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                 bc="reflective", mask_bc="reflective", **kw).solve(**TOL).k_eff
    assert abs(k_alb - k_ref) < 5e-3
