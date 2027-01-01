"""GARNET's IAEA-3D and Langenbuch builders pose FEMFFUSION's own inputs.

The GARNET vs FEMFFUSION performance report runs FEMFFUSION on its example
inputs (examples/3D_IAEA, examples/3D_Langenbuch) and GARNET on its builders,
so the two must describe the same problem: identical cross sections, the same
material in every node, the same holes and the same boundary condition. The
FEMFFUSION node map is rebuilt from the .prm's Geometry_Points and the .xsec's
PLANE blocks (row 1 = lowest y, x fastest); GARNET's first array axis is
FEMFFUSION's y, so the GARNET map is the FEMFFUSION map transposed in plan -- a
mirror image across the diagonal, which leaves k unchanged and maps node
powers by the same transpose.
"""

import re

import numpy as np
import pytest

from garnet.benchmarks.iaea import ALBEDO, build_iaea
from garnet.benchmarks.langenbuch import build_langenbuch, rod_tip
from garnet.femffusion import read_xsec
from tests._femffusion import femffusion_path, requires_femffusion

IAEA = ("examples/3D_IAEA/IAEA_FE3.prm", "examples/3D_IAEA/IAEA.xsec")
LMW = ("examples/3D_Langenbuch/3D_Langenbuch_ds_fe2.prm",
       "examples/3D_Langenbuch/3D_Langenbuch.xsec",
       "examples/3D_Langenbuch/3D_Langenbuch.bar")


def _prm(path, key):
    text = open(path).read()
    return re.search(rf"^\s*set\s+{key}\s*=\s*(.+?)\s*$", text, re.M).group(1)


def _femffusion_map(prm, xsec):
    """Material id per node, [x, y, z], 0 = hole, from Geometry_Points + PLANE maps."""
    pts = [int(v) for v in _prm(prm, "Geometry_Points").split()]
    rows = list(zip(pts[0::2], pts[1::2]))
    nx = max(hi for _, hi in rows)
    xs = read_xsec(xsec)
    planes = []
    for plane in xs.core_map:
        a = np.zeros((nx, len(rows)), dtype=np.int64)
        for j, ((lo, hi), ids) in enumerate(zip(rows, plane)):
            assert len(ids) == hi - lo + 1
            a[lo - 1:hi, j] = ids
        planes.append(a)
    return xs, np.stack(planes, axis=2)


def _same_xs(garnet_mats, femffusion_mats):
    assert len(garnet_mats) == len(femffusion_mats)
    for g, f in zip(garnet_mats, femffusion_mats):
        np.testing.assert_allclose(g.diffusion, f.diffusion, rtol=1e-12)
        np.testing.assert_allclose(g.sigma_a, f.sigma_a, rtol=1e-12)
        np.testing.assert_allclose(g.nu_sigma_f, f.nu_sigma_f, rtol=1e-12)
        np.testing.assert_allclose(g.sigma_s, f.sigma_s, rtol=1e-12)


@requires_femffusion(*IAEA)
def test_iaea_builder_is_femffusions_input():
    prm, xsec = (femffusion_path(p) for p in IAEA)
    xs, fmap = _femffusion_map(prm, xsec)
    # layout="femffusion" (2026-12-16): build_iaea now defaults to the
    # specification rod layout; this test compares with FEMFFUSION's own map.
    p = build_iaea(1, layout="femffusion")
    _same_xs(p.materials[1:], xs.materials)
    assert np.array_equal(p.material_map, fmap.transpose(1, 0, 2))
    assert np.array_equal(p.active, fmap.transpose(1, 0, 2) > 0)
    # albedo (BC code 3) on all six faces, factor shared by both groups
    assert _prm(prm, "Boundary_Conditions").split() == ["3"] * 6
    assert [float(a) for a in _prm(prm, "Albedo_Factors").split()] == [ALBEDO, ALBEDO]
    assert p.bc == p.mask_bc == ALBEDO


def _apply_bars_static(fmap, bar_file, pitch_z=20.0):
    """FEMFFUSION's move_bars_static at t = 0: fully covered nodes take the bar material."""
    lines = [ln.split("#")[0].split() for ln in open(bar_file)]
    lines = [ln for ln in lines if ln]
    at = {ln[0]: n for n, ln in enumerate(lines)}
    ny = fmap.shape[1]
    conf = lines[at["Bank_Configuration"] + 1: at["Bank_Configuration"] + 1 + ny]
    top = float(lines[at["BarsTopPosition"]][1])
    banks = {}
    for ln in lines[at["Move_Banks"] + 1: at["Move_Banks"] + 1 + int(lines[at["Move_Banks"]][1])]:
        banks[int(ln[0])] = (int(ln[1]), float(ln[4]))        # material, h0
    out = fmap.copy()
    for j, row in enumerate(conf):
        xs_present = np.nonzero(fmap[:, j, 0] > 0)[0]
        for x, bank in zip(xs_present, (int(v) for v in row[1:])):
            if bank == 0:
                continue
            mat, h0 = banks[bank]
            for k in range(fmap.shape[2]):
                lo, hi = k * pitch_z, (k + 1) * pitch_z
                covered = max(0.0, min(hi, top) - max(lo, h0)) / pitch_z
                assert covered in (0.0, 1.0), "partly rodded node at t = 0"
                if covered == 1.0:
                    out[x, j, k] = mat
    return out


@requires_femffusion(*LMW)
def test_langenbuch_builder_is_femffusions_input():
    prm, xsec, bar = (femffusion_path(p) for p in LMW)
    xs, fmap = _femffusion_map(prm, xsec)
    fmap = _apply_bars_static(fmap, bar)
    p = build_langenbuch(1, excise_corners=True)
    mats, mmap = p.problem_at(0.0)
    _same_xs(mats[:len(xs.materials)], xs.materials)
    expect = fmap.transpose(1, 0, 2)
    assert np.array_equal(p.active, expect > 0)
    assert np.array_equal(np.where(p.active, mmap + 1, 0), expect)
    # bank 1 starts half inserted, bank 2 withdrawn, as the .bar file says
    assert rod_tip(1, 0.0) == 100.0 and rod_tip(2, 0.0) == 180.0
    assert _prm(prm, "Boundary_Conditions").split() == ["0"] * 6
    assert p.bc == p.mask_bc == "zero-flux"


def test_langenbuch_default_keeps_the_corner_reflector():
    p = build_langenbuch(1)
    assert p.active is None
    q = build_langenbuch(2, excise_corners=True)
    assert int((~q.active).sum()) == 4 * 2 * 2 * 20


@pytest.mark.parametrize("geometry, data", [("published", "prepared"), ("former", "prepared"),
                                            ("former", "library")])
def test_hpmr_export_and_garnet_pose_the_same_core(geometry, data, tmp_path, monkeypatch):
    """Every cell of tools/export_femffusion.py's GARNET core has the cross
    sections written for its hexagon and plane, read back from hpmr.xml. Broken on purpose:
    the published map with the former materials (2026-12-30 to 31) has a
    material number the list lacks; the reflectors exchanged differ."""
    import sys
    import xml.etree.ElementTree as ET
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    monkeypatch.delitem(sys.modules, "export_femffusion", raising=False)
    import export_femffusion as ff
    from assess_garnet_vs_femffusion import _hex_index_of_cells

    from garnet.benchmarks.hpmr import CENTRAL, DRUM_BE, DRUM_OUTSIDE_AREA_FRACTION
    core = ff.hpmr_core(2, 10, geometry, data=data)
    ff.export_hpmr(str(tmp_path), n_planes=10, dollars=0.0, geometry=geometry, data=data)
    mixes = {int(m.get("id")): m for m in ET.parse(tmp_path / "hpmr.xml").getroot().iter("mix")}
    assert len(mixes) == 550

    def numbers(mix, tag):
        return np.array(mix.find(tag).text.replace(";", " ").split(), dtype=float)
    tag = next(t for t in ("SigmaA", "Sigma_a", "SigmaTR", "Sigma_tr", "SigmaT")
               if mixes[0].find(t) is not None)
    of = {"SigmaA": lambda m: m.sigma_a, "Sigma_a": lambda m: m.sigma_a}.get(
        tag, lambda m: 1.0 / (3.0 * m.diffusion))
    hexagon = _hex_index_of_cells(core.raster)
    checked = set()
    for a, b, t in zip(*np.nonzero(hexagon >= 0)):
        for z in range(10):
            index = z * 55 + hexagon[a, b, t]
            material = core.materials[core.material_map[a, b, t, z]]
            np.testing.assert_allclose(numbers(mixes[index], tag), of(material), rtol=1e-6)
            checked.add(index)
    assert len(checked) == 550
    # the two geometries differ where they should
    air, drum = core.materials[CENTRAL], core.materials[DRUM_BE]
    plain = ff.hpmr_endfb8_builtin(three_d=True, geometry=geometry,
                                   prepared=data == "prepared")[DRUM_BE]
    share = 1.0 - drum.sigma_a[0] / plain.sigma_a[0]
    if geometry == "published":
        assert air.diffusion.min() > 20.0
        assert share == pytest.approx(DRUM_OUTSIDE_AREA_FRACTION, abs=0.01)
    else:
        assert air.diffusion.max() < 10.0 and share == 0.0


def test_the_hpmr_of_the_november_report_is_repeated(monkeypatch):
    """Former geometry with the library's own data gives the k of the November 2026 report
    (cpu-hpmr-wf-r2z30.json); with the prepared data k is 864 pcm lower."""
    import json
    import sys
    from pathlib import Path

    from garnet import TriDiffusionEigenSolver
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "tools"))
    monkeypatch.delitem(sys.modules, "export_femffusion", raising=False)
    import export_femffusion as ff
    record = next((root / "vv/verification/code-to-code/garnet-vs-femffusion/data/perf").glob(
        "*/cpu-hpmr-wf-r2z30.json"))
    p = ff.hpmr_core(2, 30, "former", data="library")
    r = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active, bc=p.bc,
                                mask_bc=p.mask_bc).solve(tol_k=1e-7, tol_source=1e-6, wielandt_shift=0.05)
    assert r.converged
    assert r.k_eff == pytest.approx(json.loads(record.read_text())["k"], abs=2e-7)
