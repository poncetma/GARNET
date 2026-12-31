"""The model-API examples in examples/api/ reproduce their V&V records (plan PE).

Each example runs at the size its record tabulates and must give the
record's number (same model, same tolerances), and the record's comparison
with its external reference must still hold. Each also runs broken on
purpose -- the ingredient the example demonstrates removed -- and must then
miss the record by far more than the tolerance.
"""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import garnet

ROOT = Path(__file__).resolve().parents[2]
VV = ROOT / "vv"


def _example(name):
    spec = importlib.util.spec_from_file_location(f"api_example_{name}",
                                                  ROOT / "examples" / "api" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(path):
    return json.loads((VV / path).read_text())


def test_reflected_slab_example_reproduces_its_record(monkeypatch):
    summary = _record("verification/analytic/reflected-slab/data/slab.json")["summary"]
    ex = _example("reflected_slab")
    out = ex.run(90)
    assert out["k"] == pytest.approx(summary["k_model"], abs=1e-9)
    assert out["k_exact"] == pytest.approx(summary["k_reflected"], abs=1e-12)
    assert abs(out["error_pcm"]) < 1.0                      # +0.44 pcm at 90 cells
    # Broken on purpose: the reflector shrunk to nothing (a bare core).
    real = ex.build_reflected_slab
    monkeypatch.setattr(ex, "build_reflected_slab",
                        lambda cells: real(cells, b=1e-3 * summary_reflector_width()))
    assert abs(ex.run(90)["k"] - summary["k_model"]) > 1e-3


def summary_reflector_width():
    from garnet.benchmarks.reflected_slab import REFLECTOR_WIDTH
    return REFLECTOR_WIDTH


@pytest.mark.parametrize("case", ["crit_slab", "slab_1m"])
def test_sp3_example_reproduces_its_record(case, monkeypatch):
    rec = _record("verification/analytic/sp3-semianalytic/data/ladders.json")["cases"][case]
    row = next(r for r in rec["rows"] if r["n"] == 50)
    ex = _example("sp3_semianalytic")
    out = ex.run(50, rec["size"])
    assert out["k"] == pytest.approx(row["k"], abs=1e-9)
    assert out["k_ref"] == pytest.approx(rec["k_ref"], abs=1e-12)
    # Broken on purpose: isotropic scattering (the P1-P3 moments ignored).
    real = ex.garnet.Model.steady

    def isotropic(self, *a, solver_kwargs=None, **kw):
        return real(self, *a, solver_kwargs={**(solver_kwargs or {}),
                                             "anisotropic_scattering": False}, **kw)

    monkeypatch.setattr(ex.garnet.Model, "steady", isotropic)
    assert abs(ex.run(50, rec["size"])["k"] - row["k"]) > 1e-4


def test_hpmr_drum_worth_example_reproduces_its_record(monkeypatch):
    curve = next(c for c in _record("verification/code-to-code/hpmr/data/worth.json")["curves"]
                 if c["absorber"] == "polar" and c["refine"] == 4)
    ex = _example("hpmr_drum_worth")
    out = ex.run(4, angles=(0.0, 90.0, 180.0))
    for angle in (0.0, 90.0, 180.0):
        assert out["k"][angle] == pytest.approx(curve["k"][curve["angles"].index(angle)], abs=1e-7)
    assert out["worth_pcm"][180.0] > 2000                      # 2649 pcm all drums out
    # Broken on purpose: the centroid-raster absorber instead of the polar mix
    # (record: drums-in k 1.01004 against 1.00179 at refine 4, 825 pcm).
    real = ex.hpmr_core
    monkeypatch.setattr(ex, "hpmr_core", lambda *a, **kw: real(*a, **{**kw, "absorber": "raster"}))
    broken = ex.run(4, angles=(0.0,))
    assert abs(broken["k"][0.0] - curve["k"][0]) > 1e-4


def _carreno_run(name):
    return _record(f"validation/carreno2024-sdpn/data/runs/{name}.json")["runs"][0]


def test_c5g7_homogenized_example_reproduces_its_record(monkeypatch):
    # The record's 1-cell-per-pin rows (volume-homogenized pin cells, Marshak
    # vacuum); SDP3 at 4 cells per pin takes ~7 min on one core (record: 414 s):
    # it runs on the GPU only, below.
    rows = {m: _carreno_run(f"c5g7-hom-{m.upper()}-marshak-s1") for m in ("sp3", "sdp3")}
    ex = _example("c5g7_sp3_sdp3")
    out = ex.run(1, pin_resolved=False)
    for m, row in rows.items():
        # the SP3 record is the dedicated block; the model's "sp3" is the
        # U-form since 2026-12-15, the same discretization converged on its
        # own. The record's outers stopped 7e-9 (SP3) and 3e-9 (SDP3) short of
        # the converged k; since 2026-12-29 they stop within 1.5e-9 of it
        assert out["k"][m] == pytest.approx(row["k"], abs=1e-8)
    # MCNP 1.18655: SP3 -42.8 pcm, SDP3 -6.7 pcm at this mesh (record,
    # tables/c5g7_homogenized.tex: -44 / -8 with zero flux; a cancellation, the
    # mesh limits are +196 / +223 pcm).
    assert out["k_mcnp"] == 1.18655
    assert abs(out["gap_pcm"]["sdp3"]) < abs(out["gap_pcm"]["sp3"]) < 60.0
    # Broken on purpose: the per-moment Robin vacuum instead of Marshak
    # (marshak_vacuum=False): -0.19 pcm (SP3), -0.27 pcm (SDP3).
    real = garnet.Model.steady

    def robin(self, *a, solver_kwargs=None, **kw):
        return real(self, *a, solver_kwargs={**(solver_kwargs or {}), "marshak_vacuum": False}, **kw)

    monkeypatch.setattr(garnet.Model, "steady", robin)
    broken = ex.run(1, pin_resolved=False)
    for m, row in rows.items():
        assert abs(broken["k"][m] - row["k"]) > 1e-6


@pytest.mark.slow
def test_c5g7_pin_resolved_sp3_example_reproduces_its_record():
    # ~45 s on one core.
    row = _carreno_run("c5g7-pin-SP3-marshak-s4")
    ladder = _record("validation/carreno2024-sdpn/data/summary.json")["c5g7"]["ladder"]["SP3"]
    out = _example("c5g7_sp3_sdp3").run(4, methods=("sp3",))
    # the record was regenerated on 2026-12-26 with the U-form "sp3" (it was
    # the removed dedicated SP3 block's k, 6.7e-9 higher; see its "note"). The
    # stopping test of 2026-12-29 moved k by 1.2e-9, nearer to the converged value
    # (tol_k 1e-11: 1.183755321178, the record 3.4e-9 below it). The limit
    # leaves room for that: 1e-3 pcm
    assert out["k"]["sp3"] == pytest.approx(row["k"], abs=1e-8)
    # MCNP: SP3 sits 279 pcm below it at 4 cells per pin and 399 pcm below in
    # the record's mesh limit (k falls as the pins are refined).
    limit_gap = (ladder["kinf"] - out["k_mcnp"]) * 1e5
    assert limit_gap - 10.0 < out["gap_pcm"]["sp3"] < 0.0
    assert -450.0 < limit_gap < -350.0


def _gpu_or_skip():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU device")
    except Exception as exc:                                # no CuPy or no runtime
        pytest.skip(f"GPU unavailable: {exc}")


def test_c5g7_pin_resolved_sdp3_example_reproduces_its_record_on_the_gpu():
    # GPU only: 414 s on one core, 67 s on a GH200 (record runs-gh200, same
    # k to 7e-16 and the same 106 outers and 22,254 inners as the CPU run).
    _gpu_or_skip()
    row = _record("validation/carreno2024-sdpn/data/runs-gh200/"
                  "c5g7-pin-SDP3-marshak-s4.json")["runs"][0]
    cpu = _carreno_run("c5g7-pin-SDP3-marshak-s4")
    ladder = _record("validation/carreno2024-sdpn/data/summary.json")["c5g7"]["ladder"]["SDP3"]
    out = _example("c5g7_sp3_sdp3").run(4, methods=("sdp3",), device="gpu")
    # Both solves stop at tol_k = 1e-9, along different paths (the model API
    # here, the record's own script there): measured 2.4e-9 apart on the
    # GH200 (2026-12-14). Robin instead of Marshak vacuum moves k by ~3e-6.
    assert out["k"]["sdp3"] == pytest.approx(row["k"], abs=5e-9)
    assert out["k"]["sdp3"] == pytest.approx(cpu["k"], abs=5e-9)
    # MCNP: SDP3 sits 194 pcm below it at 4 cells per pin and 411 pcm below
    # in the record's mesh limit (k falls as the pins are refined).
    limit_gap = (ladder["kinf"] - out["k_mcnp"]) * 1e5
    assert limit_gap - 10.0 < out["gap_pcm"]["sdp3"] < 0.0
    assert -450.0 < limit_gap < -350.0


@pytest.mark.slow
def test_c5g7_pin_resolved_example_needs_the_volume_mix(monkeypatch):
    # Broken on purpose: to_model() without the volume mix, so cut cells are
    # water (~27 s on one core at tol_k 1e-5): k 1.14667, -3707 pcm from the
    # record's 1.18376.
    row = _carreno_run("c5g7-pin-SP3-marshak-s4")
    ex = _example("c5g7_sp3_sdp3")
    real = ex.build_c5g7_2d
    monkeypatch.setattr(ex, "build_c5g7_2d", lambda *a, **kw: dataclasses.replace(
        real(*a, **kw), mix_material=None, mix_weight=None))
    broken = ex.run(4, methods=("sp3",), tol_k=1e-5)
    assert abs(broken["k"]["sp3"] - row["k"]) > 1e-2


def test_sn_absorber_block_example_reproduces_its_record(monkeypatch):
    rec = _record("verification/analytic/sn-transport/data/physics.json")
    ex = _example("sn_absorber_block")
    out = ex.run()
    for case in ("absorber_block", "diffusion_limit"):
        for name, k in out[case].items():
            assert k == pytest.approx(rec[case][name], abs=1e-9)
    # Diffusion limit: in a thick homogeneous square S_N 3x12 is -18.6 pcm
    # from diffusion. Next to the absorber diffusion is -3553 pcm below S_N
    # 2x8, SP3 +194 pcm above S_N 4x16.
    lim, blk = out["diffusion_limit"], out["absorber_block"]
    assert abs(lim["k_sn"] - lim["k_diffusion"]) < 25e-5
    assert blk["SN 2x8"] - blk["diffusion"] > 3000e-5
    assert abs(blk["SP3"] - blk["SN 4x16"]) < 300e-5
    # Broken on purpose (1): the quadrature dropped (SN() defaults, 3x12):
    # +198 pcm (2x8), -51 pcm (4x16).
    real_sn = ex.SN
    monkeypatch.setattr(ex, "SN", lambda **kw: real_sn())
    broken = ex.run()["absorber_block"]
    for name in ("SN 2x8", "SN 4x16"):
        assert abs(broken[name] - rec["absorber_block"][name]) > 1e-4
    # (2): S_N replaced by diffusion: -3553 pcm (2x8), -3803 pcm (4x16).
    monkeypatch.setattr(ex, "SN", real_sn)
    real = garnet.Model.steady

    def diffusion(self, method="diffusion", *a, transport=None, **kw):
        return real(self, "diffusion" if method == "sn" else method, *a, **kw)

    monkeypatch.setattr(garnet.Model, "steady", diffusion)
    broken = ex.run()["absorber_block"]
    for name in ("SN 2x8", "SN 4x16"):
        assert abs(broken[name] - rec["absorber_block"][name]) > 1e-2


def test_twigl_ramp_example_reproduces_its_record(monkeypatch):
    data = _record("verification/code-to-code/twigl-langenbuch/data/twigl.json")
    rec = next(r for r in data["model_api"] if r["perturbation"] == "ramp")
    ex = _example("twigl_ramp")
    out = ex.run(4)
    assert out["k0"] == pytest.approx(rec["k0"], abs=1e-9)
    # Measured against the record (2026-12-04): -1.0e-6 at 0.1 s, +2.2e-6 at 0.5 s.
    assert out["power"][0.1] == pytest.approx(rec["P01"], abs=1e-5)
    assert out["power"][0.5] == pytest.approx(rec["P05"], abs=1e-5)
    # Published (Hageman and Yasinsky): k -11 pcm; P 1.31 and 2.11, two decimals.
    assert abs(out["k0"] - data["k_ref"]) < 15e-5
    for t in (0.1, 0.5):
        assert out["power"][t] == pytest.approx(data["p_ref"]["ramp"][str(t)], abs=0.005)
    # Broken on purpose (1): the full insertion at once (a step): P(0.1 s) 2.0607, +0.75.
    final = ex.absorption_factor(0.2)
    monkeypatch.setattr(ex, "absorption_factor", lambda t: final if t > 0 else 1.0)
    assert abs(ex.run(4, t_end=0.1)["power"][0.1] - rec["P01"]) > 0.1
    # (2): half the delayed-neutron fraction: P(0.1 s) 1.7399, +0.43.
    monkeypatch.undo()
    k = ex.KINETICS
    monkeypatch.setattr(ex, "KINETICS", garnet.Kinetics(velocities=k.velocities,
                                                        beta=0.5 * np.asarray(k.beta), decay=k.decay))
    assert abs(ex.run(4, t_end=0.1)["power"][0.1] - rec["P01"]) > 0.1


def test_anl7416_8a1_example_reproduces_its_record(monkeypatch):
    data = _record("verification/code-to-code/anl7416-8a1/data/transient.json")
    rec = next(r for r in data["runs"]
               if r["refine"] == 2 and r["dt"] == 0.04 and r["scheme"] == "bdf2")
    static = next(r for r in _record("verification/code-to-code/anl7416-8a1/data/static.json")["rows"]
                  if r["refine"] == 2)
    ex = _example("anl7416_8a1")
    out = ex.run(2, 0.04)
    # the record stopped 6e-9 short of the converged k0 (2026-12-29)
    assert out["k0"] == pytest.approx(rec["k0"], abs=1e-8)
    # Measured against the record (2026-12-04): |dP| <= 4.3e-5 (at 3 s).
    for t, p in out["power"].items():
        assert p == pytest.approx(rec["at_ref"][str(t)], abs=1e-4)
    # The book: k0 +44 pcm from 0.866901; P +0.23 % from Exhibit A at 0.2 s,
    # +11.9 % at 4 s (record: +8.6 % mesh-converged, the reference codes'
    # vertex-centred scheme).
    assert (out["k0"] - out["k_ref"]) * 1e5 == pytest.approx(static["err_pcm"], abs=0.1)
    assert out["power"][0.2] == pytest.approx(data["p_ref"]["0.2"], rel=5e-3)
    assert 0.05 < out["power"][4.0] / data["p_ref"]["4.0"] - 1 < 0.15
    # Broken on purpose (1): backward Euler instead of BDF2 (same dt): +1.09e-2 at 1 s.
    real_tc = ex.TimeControl
    monkeypatch.setattr(ex, "TimeControl", lambda **kw: real_tc())
    broken = ex.run(2, 0.04, t_end=1.0)["power"]
    assert max(abs(p - rec["at_ref"][str(t)]) for t, p in broken.items()) > 5e-3
    # (2): the cross sections frozen at t = 0 (no ramp): P stays 1, -0.66 at 1 s.
    monkeypatch.undo()
    real = ex.build_anl8a1
    monkeypatch.setattr(ex, "build_anl8a1", lambda refine: real(refine=refine, perturbed=False))
    broken = ex.run(2, 0.04, t_end=1.0)["power"]
    assert abs(broken[1.0] - rec["at_ref"]["1.0"]) > 0.1
