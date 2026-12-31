"""Per-pin power reference of the 2-D pin-resolved HP-MR core, for a test.

    python tools/hpmr_pin_power_reference.py --out DIR [--refine 16]
        [--angles 0,180] [--method sn-p2:4:16] [--device gpu]
        [--absorption net] [--cache DIR] [--compare-cache DIR]
        [--state LABEL=A1,...,A12 ...]

Solves (or reuses from ``--cache``) the pin-resolved reference of
:mod:`tools.hpmr_pin_reference` -- :func:`garnet.benchmarks.hpmr_core_pins.
build_hpmr2d_pins` with the vendored 11-group ENDF/B-8 data, anisotropic S_N
by default -- and writes, per drum angle, the pin edits a test can compare
against:

    DIR/<method>_r<refine>_a<angle>_<absorption>.npz
        k, converged, outers, seconds, refine, angle, method, absorption,
        drum_angles (12,)      per-drum angles of the state (deg)
        pin_xy (1890, 2)       fuel-compact centres (raster frame, cm)
        pin_assembly (1890,)   index of the pin's fuel site in HPMR_FUEL_SITES
        pin_power (1890,)      kappa*Sigma_f*phi over the compact's exact
                               footprint, normalized to mean 1 over the pins
        pin_rate_g (1890, G)   the same per group, unnormalized (solve units)
        pin_flux_g (1890, G)   footprint-averaged scalar flux (solve units)
        assembly_power (30,)   kappa*Sigma_f*phi over each fuel hexagon, mean 1
        production             total nu*Sigma_f*phi*V (solve units), to scale
                               pin_rate_g / pin_flux_g to another solve
    DIR/<method>_r<refine>_<absorption>.json
        k per angle, worth, summary statistics, provenance, and the
        normalized pin and assembly powers as lists.

The pin and assembly edits are those of tools/compare_hpmr_pin_references.py
(the edits behind docs/qa/sph_audit_evidence/hpmr_pin_references_net*.out).

``--absorption``: "net" (default; Sigma_t - sum_g' Sigma_s0, keeps the Be
(n,2n) gain; the default of build_hpmr2d_pins and of every SPH-audit
reference since 2026-11-16) or "library" (the stored absorption, which is what
build_hpmr2d(materials=hpmr_materials_builtin(...)) and
build_hpmr_assembly2d use, i.e. the homogenized model of
tests/verification/test_hpmr_assembly_pin_power.py). Cache files do not
encode the absorption, so give each absorption its own ``--cache``.

``--state LABEL=A1,...,A12`` (repeatable) adds a state with one angle per drum
(``HPMR_DRUM_SITES`` order), written as ``..._a<LABEL>_<absorption>.npz``
with ``angle`` = NaN; e.g. ``asym1=0,180,180,180,180,180,90,180,180,180,180,180``
(drum 1 in, drum 7 at 90 deg, the rest out: no mirror or rotation symmetry
left, the state of the orientation check in
tests/verification/test_hpmr_assembly_pin_power.py). ``--angles ""`` runs
only the ``--state`` ones.

``--compare-cache``: an older cache of the same method and refine (e.g. the
SPH-audit one, /data/scratch/shared/poncet_m/garnet-sph-ref-net); when it
holds the same solve, the k difference and the pin-power RMS / max difference
against it go into the JSON (a reproducibility check, read only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import hpmr_pin_reference as ref  # noqa: E402  (tools/hpmr_pin_reference.py)

from garnet.benchmarks.hpmr import hpmr_assembly_zones  # noqa: E402
from garnet.benchmarks.hpmr_assembly import FUEL as FUEL_COMPACT  # noqa: E402
from garnet.benchmarks import hpmr_problem  # noqa: E402
from garnet.benchmarks.hpmr_core_pins import PIN_OFFSET, R_FUEL  # noqa: E402
from garnet.pin_power import footprint_flux, pin_footprints  # noqa: E402
from garnet.power import fission_energy_xs  # noqa: E402


def pin_edits(p, pins, flux):
    """Pin and assembly edits of one solve (host arrays)."""
    flux = np.asarray(flux, dtype=float)
    G = flux.shape[0]
    fuel = pins.fuel
    W = pin_footprints(p.raster, pins.xy[fuel], R_FUEL)
    area = np.asarray(W.sum(axis=1)).ravel()
    phi_pin = footprint_flux(W, flux)                              # (n, G) integrated
    table, key = fission_energy_xs(p.materials)
    rate_g = table[PIN_OFFSET + FUEL_COMPACT][None, :] * phi_pin   # (n, G)
    pin = rate_g.sum(axis=1)

    mm = np.asarray(p.material_map).reshape(-1)
    # the volume-mixed drum arc carries no fission, so the base material's
    # table is the cell's fission table everywhere (as in
    # tools/compare_hpmr_pin_references.py)
    dens = (table[mm].T * flux.reshape(G, -1)).sum(axis=0)
    z = hpmr_assembly_zones(p)
    zone = z.region_map.reshape(-1)
    assembly = np.bincount(zone, weights=dens * p.grid.cell_volume,
                           minlength=len(z.names))[z.fuel]
    nsf = np.array([np.asarray(m.nu_sigma_f, dtype=float) for m in p.materials])
    production = float(((nsf[mm].T * flux.reshape(G, -1)).sum(axis=0)
                        * p.grid.cell_volume).sum())
    return dict(pin_xy=pins.xy[fuel], pin_assembly=pins.assembly[fuel],
                pin_power=pin / pin.mean(), pin_rate_g=rate_g,
                pin_flux_g=phi_pin / area[:, None],
                assembly_power=assembly / assembly.mean(),
                production=production, power_xs=key)


def provenance():
    info = dict(date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=os.uname().nodename,
                machine=os.uname().machine, python=sys.version.split()[0],
                numpy=np.__version__, job=os.environ.get("SLURM_JOB_ID"))
    path = os.path.join(REPO, "PROVENANCE.txt")      # written by the staging script
    if os.path.exists(path):
        info["staging"] = open(path).read()
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refine", type=int, default=16)
    ap.add_argument("--angles", default="0,180")
    ap.add_argument("--method", default="sn-p2:4:16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--absorption", default="net", choices=("net", "library"))
    ap.add_argument("--cache", default=None,
                    help="solve cache (default OUT/cache-<absorption>)")
    ap.add_argument("--compare-cache", default=None)
    ap.add_argument("--state", action="append", default=[],
                    help="LABEL=A1,...,A12: a state with one angle per drum")
    a = ap.parse_args()

    # (key, per-drum angles): key is the angle for uniform states (file tag
    # f"{angle:g}", as before) and the label for per-drum ones
    states = [(float(x), np.full(12, float(x))) for x in a.angles.split(",") if x.strip()]
    for spec in a.state:
        label, _, values = spec.partition("=")
        drums = np.array([float(x) for x in values.split(",")])
        if not label or drums.shape != (12,):
            raise SystemExit(f"--state needs LABEL=12 comma-separated angles, got {spec!r}")
        states.append((label, drums))
    angles = [key for key, _ in states]
    cache = a.cache or os.path.join(a.out, f"cache-{a.absorption}")
    os.makedirs(a.out, exist_ok=True)
    tc = ref.parse(a.method)[1]
    tag = f"{ref.method_tag(a.method)}_r{a.refine}"
    print(f"pin power reference: refine {a.refine}, angles {angles}, method {a.method}, "
          f"absorption {a.absorption}, device {a.device}, cache {cache}", flush=True)

    summary = dict(method=a.method, refine=a.refine, absorption=a.absorption,
                   transport_correction=tc, device=a.device, cache=os.path.abspath(cache),
                   geometry="build_hpmr2d_pins(mixing='exact'), volume-mixed drum arc",
                   data="vendored g11 (hpmr_pin_xs_g11.npz, hpmr_core_xs_g11.npz)",
                   tolerances=ref.TOL_SN if a.method.startswith("sn") else ref.TOL,
                   provenance=provenance(), angles={})
    ks = []
    for angle, drums in states:
        t0 = time.perf_counter()
        p = hpmr_problem(a.refine, drums=drums, pins=True, transport_correction=tc,
                         absorption=a.absorption)
        pins = p.pins
        build_s = time.perf_counter() - t0
        r = ref.load_or_solve(a.refine, angle, a.method, a.device, cache, problem=p)
        e = pin_edits(p, pins, r["flux"])
        k = float(r["k"])
        if not isinstance(angle, str):
            ks.append(k)
        rec = dict(drum_angles=drums.tolist(), k=k, converged=bool(r["converged"]), outers=int(r["outers"]),
                   seconds=float(r["seconds"]), build_seconds=build_s,
                   n_pins=int(len(e["pin_power"])), power_xs=e["power_xs"],
                   production=e["production"],
                   pin_power_max=float(e["pin_power"].max()),
                   pin_power_min=float(e["pin_power"].min()),
                   assembly_power_max=float(e["assembly_power"].max()),
                   pin_power=e["pin_power"].round(8).tolist(),
                   assembly_power=e["assembly_power"].round(8).tolist())
        if a.compare_cache:
            old = ref.cache_path(a.compare_cache, a.method, a.refine, angle)
            if os.path.exists(old):
                d = np.load(old)
                o = pin_edits(p, pins, d["flux"])
                diff = e["pin_power"] / o["pin_power"] - 1.0
                rec["compare"] = dict(file=old, k=float(d["k"]),
                                      dk_pcm=1e5 * (k - float(d["k"])),
                                      pin_rms=float(np.sqrt((diff ** 2).mean())),
                                      pin_max=float(np.abs(diff).max()))
            else:
                rec["compare"] = dict(file=old, missing=True)
        name = ref.angle_tag(angle)
        npz = os.path.join(a.out, f"{tag}_a{name}_{a.absorption}.npz")
        np.savez(npz, k=k, converged=bool(r["converged"]), outers=int(r["outers"]),
                 seconds=float(r["seconds"]), refine=a.refine,
                 angle=np.nan if isinstance(angle, str) else angle, drum_angles=drums,
                 method=a.method, absorption=a.absorption,
                 **{key: e[key] for key in ("pin_xy", "pin_assembly", "pin_power",
                                            "pin_rate_g", "pin_flux_g",
                                            "assembly_power", "production")})
        summary["angles"][name] = rec
        print(f"RESULT state={name} k={k:.7f} converged={rec['converged']} "
              f"outers={rec['outers']} t={rec['seconds']:.0f}s pins={rec['n_pins']} "
              f"peak={rec['pin_power_max']:.4f} min={rec['pin_power_min']:.4f} "
              f"compare={rec.get('compare')} -> {npz}", flush=True)
    if len(ks) > 1:                    # first and last uniform state
        summary["worth_pcm"] = 1e5 * (1.0 / ks[0] - 1.0 / ks[-1])
    path = os.path.join(a.out, f"{tag}_{a.absorption}.json")
    with open(path, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
