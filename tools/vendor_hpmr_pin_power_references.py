"""Reduce pin-resolved HP-MR references into garnet/benchmarks/data.

    python tools/vendor_hpmr_pin_power_references.py net [OUT_DIR] [CACHE] [DEST]
    python tools/vendor_hpmr_pin_power_references.py diffusion SRC_DIR [DEST]
    python tools/vendor_hpmr_pin_power_references.py library [OUT_DIR] [DEST]
    python tools/vendor_hpmr_pin_power_references.py net-extend [OUT_DIR] [DEST]

``library`` and ``net-extend`` add the states 22.5, 45 and asym1 (Slurm jobs
638296 / 638295, 2026-12-07) to the 0/180 files, the 0/180 data unchanged;
``net-extend`` stores no zone data or SPH factors for them (``zone_states``).

Both read the per-state edits of tools/hpmr_pin_power_reference.py and write
the files of :func:`garnet.benchmarks.hpmr_core_pins.hpmr_pin_power_reference`.

``net``: OUT_DIR (default results/hpmr-pin-ref/out) holds
``sn-p2416_r16_a{0,180}_net.npz`` and ``sn-p2416_r16_net.json`` (Slurm job
535030); CACHE (default OUT_DIR/cache-net) the scalar flux of the same solves.
DEST defaults to garnet/benchmarks/data/hpmr_pin_power_sn_r16_net.npz
(``absorption="net"``).

``diffusion``: SRC_DIR holds ``diffusion-tco_r16_a{0,180,asym1}_library.npz``
from

    tools/hpmr_pin_power_reference.py --out SRC_DIR --refine 16 --angles 0,180 \
        --state asym1=0,180,180,180,180,180,90,180,180,180,180,180 \
        --method diffusion-tco --device cpu --absorption library

DEST defaults to garnet/benchmarks/data/hpmr_pin_power_diffusion_r16.npz
(``method="diffusion"``): pin and assembly powers, k and the per-drum angles,
copied unchanged.

``net`` keeps, per drum state (0 and 180 deg):

* the pin and assembly powers and k, copied unchanged (as for the library
  file, ``hpmr_pin_power_sn_r16.npz``);
* the per-group pin rates kappa*Sigma_f*phi over each compact's exact
  footprint (float32, the Kumar et al. 2026 Eq. 4 numerator), and the total
  fission production;
* the reference's assembly-zone data (``hpmr_assembly_zones`` of the
  pin-resolved raster, 35 zones): the flux-weighted zone constants collapsed
  from the out-scatter transport-corrected pin data (``pin_reference`` in
  tools/sph_hpmr_nodes.py, the convention of tools/assess_sph_form_functions.py),
  the zone fluxes and volumes;
* the fixed-k fuel-zone SPH factors of the refine-4 node raster
  (``node_model("raster:4")``, ``sph_correct(normalization="none",
  sph_regions=fuel zones, tol=1e-7)``), i.e. the generation step of
  tools/assess_sph_form_functions.py. They are a product of the workflow under
  test, not reference data; they are stored so a test can apply them with one
  coarse solve, and tests/verification/test_hpmr_assembly_pin_power.py checks
  that they still make the node model reproduce the reference zone rates.

The per-pin group fluxes and the full flux are not kept (the flux is 15 MB per
state).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from sph_hpmr_nodes import node_model, pin_reference  # noqa: E402

from garnet import sph_correct  # noqa: E402
from garnet.benchmarks.hpmr_core_pins import R_FUEL  # noqa: E402
from garnet.equivalence import zone_material_arrays  # noqa: E402

METHOD, REFINE, ANGLES, NODE = "sn-p2:4:16", 16, (0.0, 180.0), "raster:4"


def diffusion(args):
    """The pin-resolved diffusion reference (0, 180 and the per-drum states)."""
    src = args[0]
    dest = args[1] if len(args) > 1 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_diffusion_r16.npz")
    states = ("0", "180", "asym1")
    d = {s: dict(np.load(os.path.join(src, f"diffusion-tco_r16_a{s}_library.npz")))
         for s in states}
    for s in states:
        if not bool(d[s]["converged"]):
            raise SystemExit(f"state {s} did not converge")
        np.testing.assert_array_equal(d[s]["pin_xy"], d["0"]["pin_xy"])
    summary = json.load(open(os.path.join(src, "diffusion-tco_r16_library.json")))
    prov = summary["provenance"]
    provenance = (
        "Pin-resolved 2-D HP-MR DIFFUSION reference (not transport), library absorption. "
        "tools/hpmr_pin_power_reference.py --refine 16 --angles 0,180 --state "
        "asym1=0,180,180,180,180,180,90,180,180,180,180,180 --method diffusion-tco "
        "--device cpu --absorption library; geometry build_hpmr2d_pins(refine=16, "
        "mixing='exact', absorption='library', transport_correction='outscatter'), vendored "
        "11-group ENDF/B-8 data, volume-mixed (polar) B4C arc, vacuum boundary; "
        "TriDiffusionEigenSolver, tol_k 1e-8, tol_source 1e-7; host "
        f"{prov.get('host')}, {prov.get('date')}. "
        + "; ".join(f"k({s}) = {float(d[s]['k']):.7f}" for s in states)
        + ". Same pin and assembly edits as the S_N files; reduced by "
        "tools/vendor_hpmr_pin_power_references.py diffusion (copied unchanged).")
    np.savez_compressed(
        dest, states=np.array(states), angles=np.array([float(d[s]["angle"]) for s in states]),
        drum_angles=np.stack([d[s]["drum_angles"] for s in states]),
        method="diffusion-tco", refine=16, absorption="library",
        k=np.array([float(d[s]["k"]) for s in states]),
        pin_power=np.stack([d[s]["pin_power"] for s in states]),
        assembly_power=np.stack([d[s]["assembly_power"] for s in states]),
        pin_xy=d["0"]["pin_xy"], pin_assembly=d["0"]["pin_assembly"].astype(np.int16),
        provenance=provenance)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


def net(args):
    out_dir = args[0] if len(args) > 0 else os.path.join(REPO, "results", "hpmr-pin-ref", "out")
    cache = args[1] if len(args) > 1 else os.path.join(out_dir, "cache-net")
    dest = args[2] if len(args) > 2 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_sn_r16_net.npz")
    summary = json.load(open(os.path.join(out_dir, "sn-p2416_r16_net.json")))
    rec = {}
    for angle in ANGLES:
        e = dict(np.load(os.path.join(out_dir, f"sn-p2416_r16_a{angle:g}_net.npz")))
        ref = pin_reference(REFINE, METHOD, angle, False, "cpu", cache=cache)
        if abs(ref["k"] - float(e["k"])) > 1e-12:
            raise SystemExit(f"cache and edit differ at {angle:g} deg: {ref['k']} vs {e['k']}")
        # the edit's per-group rates are the pin_reference rates (same footprints, same table)
        if not np.allclose(ref["rate"], e["pin_rate_g"], rtol=1e-12, atol=0.0):
            raise SystemExit("pin rates of the edit and of pin_reference differ")
        pins, z = ref["pins"], ref["zones"]
        node = node_model(NODE, angle, "cpu", pins.xy[pins.fuel], R_FUEL)
        t0 = time.perf_counter()
        sph = sph_correct(ref["hm"], z.region_map, ref["rflux"], node["solve"],
                          normalization="none", k_ref=ref["k"], sph_regions=z.fuel,
                          tol=1e-7)
        print(f"{angle:g} deg: k {ref['k']:.7f}, SPH converged {sph.converged} in "
              f"{sph.iterations} solves, {time.perf_counter() - t0:.0f} s", flush=True)
        if not sph.converged:
            raise SystemExit("SPH did not converge")
        rec[angle] = dict(e=e, ref=ref, mu=sph.factors, zones=z,
                          hm=zone_material_arrays(ref["hm"]))

    a0 = rec[ANGLES[0]]
    names = a0["zones"].names
    for r in rec.values():
        if r["zones"].names != names:
            raise SystemExit("zone sets differ between the states")
    keys = sorted(a0["hm"])
    stack = {f"zone_{k}": np.stack([np.asarray(rec[a]["hm"][k]) for a in ANGLES])
             for k in keys}
    job = summary["provenance"].get("job")
    staging = summary["provenance"].get("staging", "")
    commit = staging.split("HEAD: ")[1].split()[0] if "HEAD: " in staging else "unknown"
    provenance = (
        "Pin-resolved 2-D HP-MR S_N reference, NET absorption (Sigma_t - sum Sigma_s0). "
        f"tools/hpmr_pin_power_reference.py --refine {REFINE} --angles 0,180 --method {METHOD} "
        "--device gpu --absorption net; geometry build_hpmr2d_pins(refine=16, mixing='exact', "
        "absorption='net', transport_correction=None), vendored 11-group ENDF/B-8 data, "
        "volume-mixed (polar) B4C arc, vacuum boundary; anisotropic tri-S_N (SCB), P2 "
        "scattering, 4 polar x 16 azimuthal. Slurm job "
        f"{job} (companion of the library job 535031), gmerlin7 GH200, source commit {commit}; "
        "the solves are identical to the SPH-audit cache garnet-sph-ref-net (dk 0, pin RMS 0). "
        f"k(0) = {rec[0.0]['ref']['k']:.7f}, k(180) = {rec[180.0]['ref']['k']:.7f}, "
        f"worth {summary.get('worth_pcm', float('nan')):.0f} pcm. Reduced by "
        "tools/vendor_hpmr_pin_power_references.py net: pin/assembly powers and k copied unchanged; "
        "per-group pin rates as float32; zone constants collapsed from the out-scatter "
        "transport-corrected pin data (tools/sph_hpmr_nodes.pin_reference); fixed-k "
        f"fuel-zone SPH factors of the {NODE} node (sph_correct normalization='none', "
        "tol 1e-7), computed on CPU " + time.strftime("%Y-%m-%d") + ".")
    np.savez_compressed(
        dest, angles=np.array(ANGLES), method=METHOD, refine=REFINE, absorption="net",
        k=np.array([rec[a]["ref"]["k"] for a in ANGLES]),
        pin_power=np.stack([rec[a]["e"]["pin_power"] for a in ANGLES]),
        assembly_power=np.stack([rec[a]["e"]["assembly_power"] for a in ANGLES]),
        pin_xy=a0["e"]["pin_xy"], pin_assembly=a0["e"]["pin_assembly"].astype(np.int16),
        pin_rate_g=np.stack([rec[a]["e"]["pin_rate_g"] for a in ANGLES]).astype(np.float32),
        production=np.array([float(rec[a]["e"]["production"]) for a in ANGLES]),
        zone_names=np.array(names), zone_fuel=np.asarray(a0["zones"].fuel),
        zone_flux=np.stack([rec[a]["ref"]["rflux"] for a in ANGLES]),
        zone_volume=np.stack([rec[a]["ref"]["rvol"] for a in ANGLES]),
        sph_node=NODE, sph_factors=np.stack([rec[a]["mu"] for a in ANGLES]),
        worth_pcm=float(summary.get("worth_pcm", np.nan)), provenance=provenance, **stack)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


NEW_STATES = ("22.5", "45", "asym1")
NEW_JOBS = {"library": "638296", "net": "638295"}


def _edit(out_dir, label, absorption):
    e = dict(np.load(os.path.join(out_dir, f"sn-p2416_r16_a{label}_{absorption}.npz")))
    if not bool(e["converged"]):
        raise SystemExit(f"{label} ({absorption}) did not converge")
    rate = e["pin_rate_g"].sum(axis=1)
    if not np.allclose(rate / rate.mean(), e["pin_power"], rtol=1e-10, atol=0.0):
        raise SystemExit(f"{label}: pin rates and pin powers disagree")
    return e


def _new_states_provenance(out_dir, absorption):
    summary = json.load(open(os.path.join(out_dir, f"sn-p2416_r16_{absorption}.json")))
    prov = summary["provenance"]
    staging = prov.get("staging", "")
    commit = staging.split("HEAD: ")[1].split()[0] if "HEAD: " in staging else "unknown"
    recs = summary["angles"]
    return (
        f" States 22.5, 45 and asym1 (drum angles "
        f"{','.join(f'{x:g}' for x in recs['asym1']['drum_angles'])}) added "
        f"{time.strftime('%Y-%m-%d')}: same tool, geometry, solver and tolerances "
        f"(--angles 22.5,45 --state asym1=...), Slurm job {prov.get('job')} "
        f"({prov.get('host')}, GH200, {prov.get('date')}), source commit {commit} "
        "(committed, clean tree); "
        + ", ".join(f"k({s}) = {recs[s]['k']:.7f} ({recs[s]['outers']} outers, "
                    f"{recs[s]['seconds']:.0f} s)" for s in NEW_STATES)
        + f". Reduced by tools/vendor_hpmr_pin_power_references.py "
        f"{'library' if absorption == 'library' else 'net-extend'} (copied unchanged; "
        "0 and 180 deg data unchanged).")


def library(args):
    """The library-absorption S_N file: 0/180 (job 535031) plus 22.5, 45, asym1."""
    out_dir = args[0] if len(args) > 0 else os.path.join(REPO, "results", "hpmr-pin-ref", "out")
    dest = args[1] if len(args) > 1 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_sn_r16.npz")
    old = dict(np.load(dest))
    if "states" in old:
        raise SystemExit(f"{dest} already has per-state labels; start from the 0/180 file")
    states = ("0", "180") + NEW_STATES
    new = {s: _edit(out_dir, s, "library") for s in NEW_STATES}
    for s in ("0", "180"):                     # the old states are the same solves
        e = _edit(out_dir, s, "library")
        i = ("0", "180").index(s)
        if e["k"] != old["k"][i] or not np.array_equal(e["pin_power"], old["pin_power"][i]):
            raise SystemExit(f"edit {s} differs from the vendored file")
    for e in new.values():
        np.testing.assert_array_equal(e["pin_xy"], old["pin_xy"])
        np.testing.assert_array_equal(e["pin_assembly"], old["pin_assembly"])
    angles = np.concatenate([old["angles"], [float(new[s]["angle"]) for s in NEW_STATES]])
    drums = np.concatenate([np.repeat(old["angles"][:, None], 12, axis=1),
                            np.stack([new[s]["drum_angles"] for s in NEW_STATES])])
    np.savez_compressed(
        dest, states=np.array(states), angles=angles, drum_angles=drums,
        k=np.concatenate([old["k"], [float(new[s]["k"]) for s in NEW_STATES]]),
        pin_power=np.concatenate([old["pin_power"],
                                  np.stack([new[s]["pin_power"] for s in NEW_STATES])]),
        assembly_power=np.concatenate([old["assembly_power"],
                                       np.stack([new[s]["assembly_power"] for s in NEW_STATES])]),
        pin_xy=old["pin_xy"], pin_assembly=old["pin_assembly"], refine=old["refine"],
        method=old["method"], absorption=old["absorption"], worth_pcm=old["worth_pcm"],
        provenance=str(old["provenance"]) + _new_states_provenance(out_dir, "library"))
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


def net_extend(args):
    """Append 22.5, 45 and asym1 (job 638295) to the net file: k, pin and
    assembly powers, per-group pin rates (float32), production. The zone data
    and fixed-k SPH factors stay those of 0 and 180 deg (``zone_states``)."""
    out_dir = args[0] if len(args) > 0 else os.path.join(REPO, "results", "hpmr-pin-ref", "out")
    dest = args[1] if len(args) > 1 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_sn_r16_net.npz")
    old = dict(np.load(dest))
    if "states" in old:
        raise SystemExit(f"{dest} already has per-state labels; start from the 0/180 file")
    new = {s: _edit(out_dir, s, "net") for s in NEW_STATES}
    for e in new.values():
        np.testing.assert_array_equal(e["pin_xy"], old["pin_xy"])
    per_state = dict(
        k=[float(new[s]["k"]) for s in NEW_STATES],
        pin_power=[new[s]["pin_power"] for s in NEW_STATES],
        assembly_power=[new[s]["assembly_power"] for s in NEW_STATES],
        pin_rate_g=[new[s]["pin_rate_g"].astype(np.float32) for s in NEW_STATES],
        production=[float(new[s]["production"]) for s in NEW_STATES])
    out = dict(old)
    for key, vals in per_state.items():
        out[key] = np.concatenate([old[key], np.array(vals, dtype=old[key].dtype)])
    out["states"] = np.array(("0", "180") + NEW_STATES)
    out["angles"] = np.concatenate([old["angles"], [float(new[s]["angle"]) for s in NEW_STATES]])
    out["drum_angles"] = np.concatenate([np.repeat(old["angles"][:, None], 12, axis=1),
                                         np.stack([new[s]["drum_angles"] for s in NEW_STATES])])
    out["zone_states"] = np.array(("0", "180"))
    out["provenance"] = (str(old["provenance"]) + _new_states_provenance(out_dir, "net")
                         + " Zone data and SPH factors: 0 and 180 deg only (zone_states).")
    np.savez_compressed(dest, **out)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


SPHDF_ANGLES = (0.0, 45.0, 180.0)


def sphdf(args):
    """SPH-DF tables (tools/assess_sph_df_tables.py generate) at 0, 45 and 180 deg
    into one file, float32 per angle, plus the node's zone map (fixed in space)."""
    from garnet.benchmarks.hpmr import hpmr_sphdf_geometry
    from garnet.equivalence import ZONE_KEYS

    tables = args[0]
    dest = args[1] if len(args) > 1 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_sphdf_tables_r16_net.npz")
    log = open(os.path.join(tables, "generate.log")).read() if os.path.exists(
        os.path.join(tables, "generate.log")) else ""
    out, names, bregs = {}, None, None
    for a in SPHDF_ANGLES:
        e = dict(np.load(os.path.join(tables, f"sphdf_{a:g}.npz")))
        if not bool(e["converged"]):
            raise SystemExit(f"table {a:g} did not converge")
        n = tuple(str(x) for x in e["names"])
        names = n if names is None else names
        bregs = list(e["bregs"]) if bregs is None else bregs
        if n != names or list(e["bregs"]) != bregs:
            raise SystemExit("zone names or boundary zones differ between the angles")
        for key in ZONE_KEYS + ("mu", "gamma", "form"):
            out[f"a{a:g}_{key}"] = e[key].astype(np.float32)
        out[f"a{a:g}_has_kf"] = e["has_kf"]
        for key in ("k", "k_ref", "residual"):
            out[f"a{a:g}_{key}"] = float(e[key])
        out[f"a{a:g}_iterations"] = int(e["iterations"])
    geo = hpmr_sphdf_geometry(n_sectors=8)
    maps = [np.asarray(geo(a)[0].region_map) for a in SPHDF_ANGLES]
    if any(not np.array_equal(maps[0], m) for m in maps[1:]):
        raise SystemExit("the node zone map moves with the drum angle")
    gen = [line for line in log.splitlines() if line.startswith("GENERATED")]
    provenance = (
        "SPH-DF tables of the 2-D HP-MR in drum angle (garnet.equivalence.SphDfTable "
        "entries) at 0, 45 and 180 deg. tools/assess_sph_df_tables.py generate "
        "ANGLES local:4:1:polar cpu CACHE TABLES with SPH_DRUM_SECTORS=8 SPH_OUTER_BE=1 "
        "SPH_SECTOR_ALIGN=1 (node: hpmr_sphdf_geometry(n_sectors=8), drum-band mesh refine 4 x 2, "
        "polar arc, 176 zones = per-hex zones, boundary hexes split inner/outer, each drum "
        "a core and 8 aligned ring sectors, absorber-free outer layers); reference: the "
        "net-absorption refine-16 sn-p2:4:16 solves of Slurm jobs 535030 (0, 180 deg) and "
        "638295 (45 deg) with their per-hex boundary currents (cache-net); sph_bcf_correct "
        "tol 1e-7. Generated on CPU (x86_64) " + time.strftime("%Y-%m-%d") + " after the "
        "drum_ring_sectors tie fix (_SECTOR_TIE): the GH200 tables of jobs 638297-638300 "
        "used the old, round-off-decided assignment of 48 boundary cells and are not "
        "reproducible on x86. Stored as float32 (zone constants, mu, gamma, form "
        "functions). Generation log: " + " | ".join(gen))
    np.savez_compressed(dest, angles=np.array(SPHDF_ANGLES), names=np.array(names),
                        bregs=np.array(bregs, dtype=np.int16),
                        region_map=maps[0].astype(np.int16), provenance=provenance, **out)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


if __name__ == "__main__":
    modes = {"net": net, "diffusion": diffusion, "library": library, "net-extend": net_extend,
             "sphdf": sphdf}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    modes[sys.argv[1]](sys.argv[2:])
