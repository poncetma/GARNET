"""Reduce pin-resolved HP-MR references into garnet/benchmarks/data.

    python tools/vendor_hpmr_pin_power_references.py library   EDITS [DEST]
    python tools/vendor_hpmr_pin_power_references.py diffusion EDITS [DEST]
    python tools/vendor_hpmr_pin_power_references.py net       EDITS CACHE [DEST]
    python tools/vendor_hpmr_pin_power_references.py sphdf     TABLES [DEST]

``library``, ``diffusion`` and ``net`` write the files of
:func:`garnet.benchmarks.hpmr_core_pins.hpmr_pin_power_reference` for the states
0, 22.5, 45, 180 and asym1. EDITS holds the per-state edits of

    tools/hpmr_pin_power_reference.py --out EDITS --refine 16 --angles 0,22.5,45,180 \
        --state asym1=0,180,180,180,180,180,90,180,180,180,180,180 --absorption ...

with ``--absorption library``, the same with ``--method diffusion-tco``, and
``--absorption net --cache CACHE``. k, pin and assembly powers are copied unchanged.

``net`` keeps, besides these:

* per state, the per-group pin rates kappa*Sigma_f*phi over each compact's exact
  footprint (float32, the Kumar et al. 2026 Eq. 4 numerator) and the total
  fission production;
* for 0 and 180 deg (``zone_states``) the reference's assembly-zone data
  (``hpmr_assembly_zones`` of the pin-resolved raster, 35 zones): the flux-weighted
  zone constants collapsed from the out-scatter transport-corrected pin data
  (``pin_reference`` in tools/sph_hpmr_nodes.py), the zone fluxes and volumes;
* for the same states the fixed-k fuel-zone SPH factors of the refine-4 node
  raster (``sph_correct(normalization="none", sph_regions=fuel zones, tol=1e-7)``).
  They are a product of the workflow under test, not reference data; they are
  stored so a test can apply them with one coarse solve, and
  tests/verification/test_hpmr_assembly_pin_power.py checks that they still make
  the node model reproduce the reference zone rates.

``sphdf``: TABLES holds ``sphdf_{0,45,180}.npz`` of tools/assess_sph_df_tables.py
generate on the node local:4:1:polar with the default zoning.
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

from garnet.benchmarks.hpmr import DEFAULT_GEOMETRY  # noqa: E402

METHOD, REFINE, NODE = "sn-p2:4:16", 16, "raster:4"
STATES = ("0", "22.5", "45", "180", "asym1")
ZONE_STATES = ("0", "180")
SPHDF_ANGLES = (0.0, 45.0, 180.0)


def _dest(args, i, name):
    return args[i] if len(args) > i else os.path.join(REPO, "garnet", "benchmarks", "data", name)


def _write(dest, **arrays):
    np.savez_compressed(dest, geometry=DEFAULT_GEOMETRY, **arrays)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


def _load(edits, prefix, absorption):
    """The edits of all states, checked, as the arrays common to the three files."""
    e = {s: dict(np.load(os.path.join(edits, f"{prefix}_r{REFINE}_a{s}_{absorption}.npz")))
         for s in STATES}
    for s, d in e.items():
        if not bool(d["converged"]):
            raise SystemExit(f"state {s} did not converge")
        rate = d["pin_rate_g"].sum(axis=1)
        if not np.allclose(rate / rate.mean(), d["pin_power"], rtol=1e-10, atol=0.0):
            raise SystemExit(f"state {s}: pin rates and pin powers disagree")
        np.testing.assert_array_equal(d["pin_xy"], e["0"]["pin_xy"])
        np.testing.assert_array_equal(d["pin_assembly"], e["0"]["pin_assembly"])
    summary = json.load(open(os.path.join(edits, f"{prefix}_r{REFINE}_{absorption}.json")))
    prov, recs = summary["provenance"], summary["angles"]
    lines = prov.get("staging", "").splitlines()
    k = np.array([float(e[s]["k"]) for s in STATES])
    worth = 1e5 * (1.0 / k[STATES.index("0")] - 1.0 / k[STATES.index("180")])
    arrays = dict(
        states=np.array(STATES), angles=np.array([float(e[s]["angle"]) for s in STATES]),
        drum_angles=np.stack([e[s]["drum_angles"] for s in STATES]),
        refine=REFINE, absorption=absorption, k=k, worth_pcm=worth,
        pin_power=np.stack([e[s]["pin_power"] for s in STATES]),
        assembly_power=np.stack([e[s]["assembly_power"] for s in STATES]),
        pin_xy=e["0"]["pin_xy"], pin_assembly=e["0"]["pin_assembly"].astype(np.int16))
    text = (f"Pin-resolved 2-D HP-MR, {DEFAULT_GEOMETRY} geometry, {absorption} absorption: "
            f"build_hpmr2d_pins(refine={REFINE}, mixing='exact'), vendored 11-group ENDF/B-8 "
            "data, volume-mixed (polar) B4C arc, vacuum boundary. "
            "tools/hpmr_pin_power_reference.py, method "
            f"{summary['method']}, tolerances {summary['tolerances']}, Slurm job "
            f"{prov.get('job')} ({prov.get('host')}, {prov.get('machine')}, {prov.get('date')}), "
            f"code {lines[0] if lines else 'unknown'}. asym1: drum angles "
            f"{','.join(f'{x:g}' for x in recs['asym1']['drum_angles'])}. "
            + ", ".join(f"k({s}) = {v:.7f}" for s, v in zip(STATES, k))
            + f"; worth {worth:.0f} pcm. Reduced by tools/vendor_hpmr_pin_power_references.py "
            f"on {time.strftime('%Y-%m-%d')}, k and powers copied unchanged.")
    return e, arrays, text


def library(args):
    """S_N P2, library absorption."""
    _, arrays, text = _load(args[0], "sn-p2416", "library")
    _write(_dest(args, 1, "hpmr_pin_power_sn_r16.npz"), method=METHOD, provenance=text, **arrays)


def diffusion(args):
    """Pin-resolved diffusion (not transport), library absorption."""
    _, arrays, text = _load(args[0], "diffusion-tco", "library")
    _write(_dest(args, 1, "hpmr_pin_power_diffusion_r16.npz"), method="diffusion-tco",
           provenance="DIFFUSION reference (not transport). " + text, **arrays)


def net(args):
    """S_N P2, net absorption, with pin rates, zone data and SPH factors."""
    from sph_hpmr_nodes import node_model, pin_reference

    from garnet import sph_correct
    from garnet.benchmarks.hpmr_core_pins import R_FUEL
    from garnet.equivalence import zone_material_arrays

    e, arrays, text = _load(args[0], "sn-p2416", "net")
    cache, rec = args[1], []
    for s in ZONE_STATES:
        ref = pin_reference(REFINE, METHOD, float(s), False, "cpu", cache=cache)
        if abs(ref["k"] - float(e[s]["k"])) > 1e-12:
            raise SystemExit(f"cache and edit differ at {s} deg: {ref['k']} vs {e[s]['k']}")
        if not np.allclose(ref["rate"], e[s]["pin_rate_g"], rtol=1e-12, atol=0.0):
            raise SystemExit("pin rates of the edit and of pin_reference differ")
        pins, z = ref["pins"], ref["zones"]
        node = node_model(NODE, float(s), "cpu", pins.xy[pins.fuel], R_FUEL)
        t0 = time.perf_counter()
        sph = sph_correct(ref["hm"], z.region_map, ref["rflux"], node["solve"],
                          normalization="none", k_ref=ref["k"], sph_regions=z.fuel, tol=1e-7)
        print(f"{s} deg: k {ref['k']:.7f}, SPH converged {sph.converged} in "
              f"{sph.iterations} solves, {time.perf_counter() - t0:.0f} s", flush=True)
        if not sph.converged:
            raise SystemExit("SPH did not converge")
        if rec and rec[0]["names"] != z.names:
            raise SystemExit("zone sets differ between the states")
        rec.append(dict(names=z.names, fuel=np.asarray(z.fuel), flux=ref["rflux"],
                        volume=ref["rvol"], mu=sph.factors, hm=zone_material_arrays(ref["hm"])))
    zones = {f"zone_{key}": np.stack([np.asarray(r["hm"][key]) for r in rec])
             for key in sorted(rec[0]["hm"])}
    _write(_dest(args, 2, "hpmr_pin_power_sn_r16_net.npz"), method=METHOD,
           pin_rate_g=np.stack([e[s]["pin_rate_g"] for s in STATES]).astype(np.float32),
           production=np.array([float(e[s]["production"]) for s in STATES]),
           zone_states=np.array(ZONE_STATES), zone_names=np.array(rec[0]["names"]),
           zone_fuel=rec[0]["fuel"], zone_flux=np.stack([r["flux"] for r in rec]),
           zone_volume=np.stack([r["volume"] for r in rec]),
           sph_node=NODE, sph_factors=np.stack([r["mu"] for r in rec]),
           provenance=text + " Pin rates as float32. Zone data (0 and 180 deg) collapsed from the "
           "out-scatter transport-corrected pin data; fixed-k fuel-zone SPH factors of the "
           f"{NODE} node (sph_correct normalization='none', tol 1e-7), computed on a CPU.",
           **arrays, **zones)


def sphdf(args):
    """SPH-DF tables at 0, 45 and 180 deg into one file, float32 per angle, plus
    the node's zone map (fixed in space)."""
    from garnet.benchmarks.hpmr import hpmr_sphdf_geometry
    from garnet.equivalence import ZONE_KEYS

    out, names, bregs = {}, None, None
    for a in SPHDF_ANGLES:
        e = dict(np.load(os.path.join(args[0], f"sphdf_{a:g}.npz")))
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
    zones = [hpmr_sphdf_geometry()(a)[0] for a in SPHDF_ANGLES]
    if tuple(zones[0].names) != names:
        raise SystemExit("the tables were not made with the default drum sectors")
    maps = [np.asarray(z.region_map) for z in zones]
    if any(not np.array_equal(maps[0], m) for m in maps[1:]):
        raise SystemExit("the node zone map moves with the drum angle")
    provenance = (
        f"SPH-DF tables of the 2-D HP-MR ({DEFAULT_GEOMETRY} geometry) in drum angle "
        "(garnet.equivalence.SphDfTable entries) at 0, 45 and 180 deg: "
        "tools/assess_sph_df_tables.py generate on local:4:1:polar, "
        f"{len(names)} zones; reference: the net-absorption refine-16 sn-p2:4:16 solves of "
        "tools/hpmr_reference_currents.py with their per-hex boundary currents; "
        f"sph_bcf_correct tol 1e-7. Reduced {time.strftime('%Y-%m-%d')}, stored as float32.")
    _write(_dest(args, 1, "hpmr_sphdf_tables_r16_net.npz"), angles=np.array(SPHDF_ANGLES),
           names=np.array(names), bregs=np.array(bregs, dtype=np.int16),
           region_map=maps[0].astype(np.int16), provenance=provenance, **out)


if __name__ == "__main__":
    modes = {"library": library, "diffusion": diffusion, "net": net, "sphdf": sphdf}
    if len(sys.argv) < 3 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    modes[sys.argv[1]](sys.argv[2:])
