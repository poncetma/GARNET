"""Scratch: the SPH-DF table checks along the test's path (SphDfTable.state ->
MeshDiffusionEigenSolver), from a table directory or the vendored file.

    python sphdf_eval2.py [TABLE_DIR | vendored]
"""
import json
import os
import sys
import time

import numpy as np

from garnet.benchmarks.hpmr import hpmr_sphdf_geometry
from garnet.benchmarks.hpmr_core_pins import (R_FUEL, hpmr_pin_layout,
                                              hpmr_pin_power_reference, hpmr_sphdf_table)
from garnet.equivalence import SphDfTable
from garnet.mesh import MeshDiffusionEigenSolver, MeshGrid
from garnet.pin_power import (footprint_flux, mesh_pin_footprints,
                              reconstruct_group_form_functions)
from garnet.power import fission_energy_xs

TOL = dict(tol_k=1e-10, tol_source=1e-9)
PINS = hpmr_pin_layout()
src = sys.argv[1] if len(sys.argv) > 1 else "vendored"
geo = hpmr_sphdf_geometry(n_sectors=8)   # the sectors of the tables read here
if src == "vendored":
    table, region_map, _ = hpmr_sphdf_table()
else:
    table = SphDfTable.load(src, geo, angles=[0.0, 45.0, 180.0])
_nodes = {}


def node(a):
    if a not in _nodes:
        q = geo.problem(a)
        W = mesh_pin_footprints(q.mesh, PINS.xy[PINS.fuel], R_FUEL)
        _nodes[a] = (q, W)
    return _nodes[a]


def score(a, st, form="state", ref=None):
    q, W = node(a)
    t = time.perf_counter()
    r = MeshDiffusionEigenSolver(MeshGrid(q.mesh, q.alpha_boundary), st.materials,
                                 st.region_map, mix_material=st.mix_region_map,
                                 mix_weight=st.mix_weight, bcf=st.bcf, device="cpu",
                                 linear_solver="gmres").solve(**TOL)
    dt = time.perf_counter() - t
    assert r.converged
    names = table.names
    first_fuel = min(i for i, n in enumerate(names) if n.startswith("fuel"))
    zp = first_fuel + PINS.assembly[PINS.fuel]
    tab, _ = fission_energy_xs(st.materials)
    phi = footprint_flux(W, r.flux_numpy)
    f = st.form if isinstance(form, str) else form
    pin = (tab[zp] * phi).sum(axis=1) if f is None else reconstruct_group_form_functions(f, zp, tab, phi)
    ref = ref or hpmr_pin_power_reference(a, absorption="net")
    rate = ref.pin_rate_g.sum(axis=1)
    e = (pin / pin.mean()) / (rate / rate.mean()) - 1.0
    asm, asm_r = pin.reshape(30, -1).sum(1), rate.reshape(30, -1).sum(1)
    ae = (asm / asm.mean()) / (asm_r / asm_r.mean()) - 1.0
    return dict(dk_pcm=1e5 * (r.k_eff - ref.k), asm=float(np.abs(ae).max()),
                rms=float(np.sqrt((e ** 2).mean())), max=float(np.abs(e).max()), s=dt), r, (zp, tab, phi)


def fmt(m):
    return (f"dk {m['dk_pcm']:+9.2f} pcm  asm {100*m['asm']:7.3f} %  rms {100*m['rms']:7.3f} %  "
            f"max {100*m['max']:8.3f} %  [{m['s']:.1f} s]")


out = {}
print("table names", len(table.names), "zone maps vs live:",
      [bool(np.array_equal(np.asarray(geo(a)[0].region_map), np.asarray(geo(0.0)[0].region_map)))
       for a in (22.5, 45.0, 180.0)])
if src == "vendored":
    print("stored region map equals live:", bool(np.array_equal(region_map, np.asarray(geo(0.0)[0].region_map))))
for a in (45.0, 0.0, 180.0):
    st = table.state(a)
    m, r, _ = score(a, st)
    out[f"own {a:g}"] = m
    print(f"own table {a:5.1f}: {fmt(m)}  (table k {st.k_table:.8f}, ref k {table.entries[a]['k_ref']:.8f}, solved {r.k_eff:.8f})", flush=True)
for a, (lo, hi) in {22.5: (0.0, 45.0), 45.0: (0.0, 180.0)}.items():
    sub = table.subset([lo, hi])
    st = sub.state(a)
    m, r, (zp, tab, phi) = score(a, st)
    out[f"{a:g} sphdf+form"] = m
    print(f"{a:5.1f} from {lo:g}/{hi:g} SPH-DF + form      {fmt(m)}", flush=True)
    m1, _, _ = score(a, st, form=None)
    m1["s"] = 0.0
    out[f"{a:g} sphdf f=1"] = m1
    print(f"{a:5.1f} from {lo:g}/{hi:g} SPH-DF, f = 1      {fmt(m1)}", flush=True)
    # no equivalence: interpolated constants, mu = 1, gamma = 1, f = 1
    st0 = sub.state(a)
    from garnet.equivalence import zone_materials
    st0.materials = zone_materials(sub.interpolate(a))
    st0.bcf = np.ones_like(st0.bcf)
    m0, _, _ = score(a, st0, form=None)
    out[f"{a:g} no equivalence"] = m0
    print(f"{a:5.1f} from {lo:g}/{hi:g} no equivalence     {fmt(m0)}", flush=True)
    # breaks
    if a == 45.0:
        stw = sub.state(180.0 - 45.0)                # w -> 1 - w: the table read at the mirrored angle
        stw.region_map, stw.mix_region_map, stw.mix_weight = st.region_map, st.mix_region_map, st.mix_weight
        mw, _, _ = score(a, stw)
        out[f"{a:g} BROKEN weight 1-w"] = mw
        print(f"{a:5.1f} BROKEN interpolation weight 1-w    {fmt(mw)}", flush=True)
    stn = sub.state(a)
    from garnet.sph import apply_sph_factors
    t = sub.interpolate(a)
    stn.materials = apply_sph_factors(zone_materials(t), sub.entries[lo]["mu"])
    bcf = np.ones_like(st.bcf)
    for b, reg in enumerate(sub.bregs):
        bcf[:, st.region_map == reg] = np.asarray(sub.entries[lo]["gamma"][b])[:, None]
    stn.bcf = bcf
    mn, _, _ = score(a, stn)
    out[f"{a:g} BROKEN factors of {lo:g}"] = mn
    print(f"{a:5.1f} BROKEN mu, gamma not interpolated ({lo:g}) {fmt(mn)}", flush=True)
    stl = sub.state(lo)
    stl.region_map, stl.mix_region_map, stl.mix_weight = st.region_map, st.mix_region_map, st.mix_weight
    ml, _, _ = score(a, stl)
    out[f"{a:g} BROKEN nearest table {lo:g}"] = ml
    print(f"{a:5.1f} BROKEN table of {lo:g} for everything {fmt(ml)}", flush=True)
    mg, _, _ = score(a, st, form=sub.entries[hi]["form"])
    mg["s"] = 0.0
    out[f"{a:g} BROKEN form of {hi:g}"] = mg
    print(f"{a:5.1f} BROKEN form functions of {hi:g}   {fmt(mg)}", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 f"sphdf_eval2_{'vendored' if src == 'vendored' else 'dir'}.json"), "w"),
          indent=1)
