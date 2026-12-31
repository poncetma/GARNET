"""HP-MR behavioural validation: geometry, drum worth, symmetry, mesh ladders,
3-D extrusion, local refinement, pin geometry and power maps.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [section ...]

Sections (default: all): absorber ladder2d worth symmetry threed unstructured3d
localrefine assembly powermap pinref orient kumar kumarasym. Each writes
data/<section>.json.

The 2-group cross sections are the placeholder set of garnet.benchmarks.hpmr
(behaviour, not absolute reactivity); the power-map section also uses the
vendored 11-group library, and pinref compares the reconstructed pin powers
with the committed pin-resolved S_N reference. Covers tests/benchmarks/test_hpmr.py,
test_hpmr_3d_mesh.py, test_local_refine.py and tests/verification/
test_drum_absorber.py, test_hpmr_assembly_pin_power.py, test_hpmr_zones.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import k_infinite  # noqa: E402
from garnet.benchmarks.hpmr import (DRUM_ABSORBER, DRUM_ABSORBER_INNER, DRUM_ARC_HALF_DEG,  # noqa: E402
                                    DRUM_RADIUS, FUEL, PITCH, _FUEL_SITES,
                                    _placeholder_materials, absorber_fraction_map,
                                    build_hpmr2d, build_hpmr3d, hpmr_locally_refined_mesh,
                                    hpmr_locally_refined_problem, hpmr_materials_builtin,
                                    hpmr_raster)
from garnet.drum_mesh import pure_absorber  # noqa: E402
from garnet.mesh import UnstructuredDiffusionSolver  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-8, tol_source=1e-7)
TOL3 = dict(tol_k=1e-7, tol_source=1e-6)
SECTOR = 0.5 * math.radians(2 * DRUM_ARC_HALF_DEG) * (DRUM_RADIUS ** 2 - DRUM_ABSORBER_INNER ** 2)


def solve(p, tol=TOL, **kw):
    with vv.Timer() as t:
        r = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                    mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                    mix_weight=p.mix_weight, device="cpu",
                                    axial_diffusion_limit=p.axial_diffusion_limit,
                                    **kw).solve(**tol)
    assert r.converged
    return r, t.s


def k2d(refine, angle, absorber="raster"):
    p = build_hpmr2d(refine=refine, drum_angle_deg=angle, absorber=absorber)
    r, s = solve(p)
    return r.k_eff, s, int(p.active.sum())


def worth_pcm(k_in, k_out):
    return (1.0 / k_in - 1.0 / k_out) * 1e5


def save(name, obj):
    R.save_json(f"{name}.json", dict(provenance=vv.provenance(), **obj))
    print(f"wrote data/{name}.json", flush=True)


# ---------------------------------------------------------------- sections
def absorber():
    """Absorber area: centroid raster vs exact polar fractions, 12 drums."""
    rows = []
    cell = lambda r: math.sqrt(3.0) / 4.0 * r.side ** 2  # noqa: E731
    for refine in (4, 6, 8, 12, 16, 24):
        for angle in (0.0, 45.0, 180.0):
            ang = np.full(12, angle)
            ras = hpmr_raster(refine, ang)
            a_raster = float((ras.material_map == DRUM_ABSORBER).sum() * cell(ras))
            pol = hpmr_raster(refine, ang, paint_absorber=False)
            a_polar = float(absorber_fraction_map(pol, ang).sum() * cell(pol))
            rows.append(dict(refine=refine, angle=angle, exact=12 * SECTOR, raster=a_raster,
                             polar=a_polar))
            print(f"  absorber r={refine} a={angle}: raster {a_raster / (12 * SECTOR) - 1:+.4f}"
                  f" polar {a_polar / (12 * SECTOR) - 1:+.1e}", flush=True)
    save("absorber", dict(rows=rows))


def ladder2d():
    """Drums-out/in k and all-drum worth against refinement, three absorber models."""
    rows = []
    for absorber, refines in (("raster", (4, 6, 8, 12, 16)), ("polar", (2, 4, 6, 8, 12, 16, 24)),
                              ("smeared", (2, 4, 8, 16))):
        for refine in refines:
            k_out, s_out, n = k2d(refine, 180.0, absorber)
            k_in, s_in, _ = k2d(refine, 0.0, absorber)
            rows.append(dict(absorber=absorber, refine=refine, cells=n, k_out=k_out, k_in=k_in,
                             worth_pcm=worth_pcm(k_in, k_out), seconds=s_out + s_in))
            print(f"  {absorber:8s} r={refine:2d} cells={n:6d} k_out={k_out:.6f} k_in={k_in:.6f}"
                  f" worth={rows[-1]['worth_pcm']:8.1f}  {s_out + s_in:6.1f}s", flush=True)
    save("ladder2d", dict(rows=rows))


def worth():
    """Worth curve against drum angle (all 12 drums together)."""
    angles = np.arange(0.0, 181.0, 10.0)
    curves = []
    for absorber, refine in (("raster", 4), ("polar", 4), ("raster", 8), ("polar", 8)):
        ks, secs = [], 0.0
        for a in angles:
            k, s, _ = k2d(refine, a, absorber)
            ks.append(k)
            secs += s
        curves.append(dict(absorber=absorber, refine=refine, angles=angles.tolist(), k=ks,
                           seconds=secs))
        print(f"  worth curve {absorber} r={refine}: {secs:.1f}s", flush=True)
    save("worth", dict(curves=curves))


def symmetry():
    """Single drum withdrawn (others inserted): each of the 12 drums in turn."""
    out = {}
    for absorber, refine in (("raster", 4), ("polar", 6)):
        ks = []
        for d in range(12):
            a = np.zeros(12)
            a[d] = 180.0
            ks.append(k2d(refine, a, absorber)[0])
        k_all_in = k2d(refine, 0.0, absorber)[0]
        k_scalar = k2d(refine, 90.0, absorber)[0]
        k_vector = k2d(refine, np.full(12, 90.0), absorber)[0]
        out[f"{absorber}_{refine}"] = dict(absorber=absorber, refine=refine, k_single=ks,
                                           k_all_in=k_all_in, broadcast_diff=abs(k_scalar - k_vector))
        print(f"  symmetry {absorber} r={refine}: spread {np.ptp(ks):.2e}", flush=True)
    save("symmetry", dict(cases=out))


def threed():
    """3-D extrusion: k, worth, axial profile symmetry; 2-D radial slice for comparison."""
    rows, profile = [], None
    for absorber, refine, nz in (("raster", 4, 10), ("polar", 4, 10), ("polar", 4, 20),
                                 ("polar", 6, 10), ("polar", 6, 20), ("polar", 8, 20)):
        res = {}
        for ang in (180.0, 0.0):
            p = build_hpmr3d(refine=refine, nz=nz, drum_angle_deg=ang, absorber=absorber)
            r, s = solve(p, TOL3)
            res[ang] = (p, r, s)
        p, r, _ = res[180.0]
        fuel = p.material_map == FUEL
        prof = (r.flux_numpy[1] * fuel).sum(axis=(0, 1, 2))
        lay = prof > 0
        pf = prof[lay]
        asym = float(np.max(np.abs(pf - pf[::-1])) / pf.max())
        k2 = k2d(refine, 180.0, absorber)[0]
        rows.append(dict(absorber=absorber, refine=refine, nz=nz, cells=int(p.active.sum()),
                         k_out=res[180.0][1].k_eff, k_in=res[0.0][1].k_eff,
                         worth_pcm=worth_pcm(res[0.0][1].k_eff, res[180.0][1].k_eff),
                         k2d_out=k2, axial_asym=asym, seconds=res[180.0][2] + res[0.0][2]))
        print(f"  3D {absorber} r={refine} nz={nz}: k_out={rows[-1]['k_out']:.6f} worth="
              f"{rows[-1]['worth_pcm']:.1f} asym={asym:.1e} {rows[-1]['seconds']:.1f}s", flush=True)
        if (absorber, refine, nz) == ("polar", 6, 20):
            dz = p.grid.dz
            zc = (np.arange(nz) + 0.5) * dz
            fast = (r.flux_numpy[0] * fuel).sum(axis=(0, 1, 2))
            profile = dict(z=zc.tolist(), thermal=prof.tolist(), fast=fast.tolist())
    save("threed", dict(rows=rows, profile=profile))


def unstructured3d():
    """Unstructured wedge mesh vs structured tri-prisms on the 3-D core (slow test)."""
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "benchmarks"))
    from test_hpmr_3d_mesh import _extrude_wedges  # noqa: E402
    from garnet.benchmarks.hpmr import TOTAL_HEIGHT
    from garnet.mesh import assemble_mesh_3d
    from garnet.pin_power import tri_cell_centroids
    from scipy.spatial import cKDTree
    refine, nz, angle = 4, 10, 180.0
    mesh2d, cmat2d, _, _ = hpmr_locally_refined_mesh(refine=refine, drum_angle_deg=angle,
                                                     refine_drums=False)
    c3, cells3, cm3 = _extrude_wedges(mesh2d.coords, mesh2d.cells, cmat2d, nz, TOTAL_HEIGHT)
    mesh3d = assemble_mesh_3d(c3, cells3, cm3)
    p = build_hpmr3d(refine=refine, drum_angle_deg=angle, nz=nz)
    # the core's axial limits, from the raster cell with the same centre; the
    # wedges of a triangle follow each other from the bottom up
    centres = tri_cell_centroids(p.raster).reshape(-1, 2)
    distance, at = cKDTree(centres).query(np.asarray(mesh2d.centroid)[:, :2])
    assert distance.max() < 1e-6 and np.unique(at).size == mesh2d.n_cells
    limit = p.axial_diffusion_limit
    limit = limit.reshape(len(limit), -1, nz)[:, at].reshape(len(limit), -1)
    with vv.Timer() as tu:
        ku = UnstructuredDiffusionSolver(mesh3d, p.materials, cm3, alpha_boundary=0.5,
                                         axial_diffusion_limit=limit, device="cpu").solve(**TOL3).k_eff
    r, ss = solve(p, TOL3)
    out = dict(refine=refine, nz=nz, cells_unstructured=int(mesh3d.n_cells),
               cells_structured=int(p.active.sum()), k_unstructured=ku, k_structured=r.k_eff,
               seconds_unstructured=tu.s, seconds_structured=ss)
    print(f"  unstructured3d: {out}", flush=True)
    save("unstructured3d", out)


def localrefine():
    """Hanging-node local refinement: conservation, consistency, drum worth, exact area."""
    fuel = _placeholder_materials()[1]
    homog = [fuel] * 6
    kinf = k_infinite(fuel)
    cons = []
    for refine_drums in (False, True):
        mesh, cm, mats, _ = hpmr_locally_refined_mesh(refine=3, drum_angle_deg=90.0,
                                                      refine_drums=refine_drums, materials=homog)
        k = UnstructuredDiffusionSolver(mesh, mats, cm, alpha_boundary=0.0, device="cpu").solve(
            tol_k=1e-10).k_eff
        cons.append(dict(refined=refine_drums, cells=int(mesh.n_cells), k=k, kinf=kinf))

    def kh(refine, refine_drums):
        mesh, cm, mats, alpha = hpmr_locally_refined_mesh(refine=refine, drum_angle_deg=90.0,
                                                          refine_drums=refine_drums, materials=homog)
        with vv.Timer() as t:
            k = UnstructuredDiffusionSolver(mesh, mats, cm, alpha, device="cpu").solve(
                tol_k=1e-10).k_eff
        return k, int(mesh.n_cells), t.s

    k_ref, n_ref, _ = kh(8, False)
    hang = []
    for refine in (2, 3, 4, 5, 6):
        for rd in (False, True):
            k, n, s = kh(refine, rd)
            hang.append(dict(refine=refine, refined=rd, cells=n, k=k, err_pcm=(k - k_ref) * 1e5,
                             seconds=s))
            print(f"  hanging r={refine} refined={rd}: err={(k - k_ref) * 1e5:+.2f} pcm", flush=True)

    wr = []
    for refine in (3, 4, 6):
        for rd in (False, True):
            ks = {}
            for ang in (0.0, 180.0):
                mesh, cm, mats, alpha = hpmr_locally_refined_mesh(refine=refine, drum_angle_deg=ang,
                                                                  refine_drums=rd)
                ks[ang] = UnstructuredDiffusionSolver(mesh, mats, cm, alpha, device="cpu").solve(
                    tol_k=1e-9).k_eff
            wr.append(dict(refine=refine, refined=rd, cells=int(mesh.n_cells), k_out=ks[180.0],
                           k_in=ks[0.0], worth_pcm=worth_pcm(ks[0.0], ks[180.0])))
            print(f"  local worth r={refine} refined={rd}: {wr[-1]['worth_pcm']:.1f}", flush=True)
    area = []
    for refine, levels, angle in ((3, 1, 0.0), (3, 2, 37.0), (4, 2, 37.0), (6, 1, 120.0)):
        p = pure_absorber(hpmr_locally_refined_problem(refine=refine, drum_angle_deg=angle,
                                                       levels=levels, absorber="polar"))
        a = float((p.mix_weight * p.mesh.area).sum())
        area.append(dict(refine=refine, levels=levels, angle=angle, area=a, exact=12 * SECTOR,
                         cells=int(p.mesh.n_cells)))
    save("localrefine", dict(conservation=cons, k_ref_uniform8=k_ref, cells_ref=n_ref,
                             hanging=hang, worth=wr, polar_area=area))


def assembly():
    """Pin-resolved assembly: documented vs analytic vs meshed volume fractions."""
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
    import test_hpmr_assembly_pin_power as tp
    from garnet.benchmarks.hpmr_assembly import (PIN_MATERIAL_NAMES, PIN_PITCH, R_FUEL, R_HP_SHELL,
                                                 build_hpmr_assembly2d, vtb_pin_lattice)
    exact = tp._analytic_fractions()
    meshed = []
    for refine in (2, 4, 8, 16):
        with vv.Timer() as t:
            p = build_hpmr_assembly2d(refine=refine)
        cf = p.cell_fractions.reshape(-1, len(PIN_MATERIAL_NAMES))
        meshed.append(dict(refine=refine, volume_fractions={k: float(v) for k, v in
                                                            p.volume_fractions.items()},
                           cell_fraction_means={n: float(cf[:, i].mean())
                                                for i, n in enumerate(PIN_MATERIAL_NAMES)},
                           seconds=t.s))
        print(f"  assembly r={refine}: {t.s:.1f}s", flush=True)
    xy, kinds = vtb_pin_lattice()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(d, np.inf)
    save("assembly", dict(documented=tp.DOC_FRACTIONS, analytic=exact, meshed=meshed,
                          min_pin_distance=float(d.min()), pin_pitch=PIN_PITCH,
                          min_allowed=R_HP_SHELL + R_FUEL,
                          n_pins={k: int((np.asarray(kinds) == k).sum()) for k in ("fuel", "mod", "hp")},
                          pins_xy=xy.tolist(), pins_kind=list(kinds)))


def powermap():
    """Cell fission-rate maps (placeholder 2 groups) and reconstructed pin powers (11 groups)."""
    from garnet.benchmarks.hpmr_assembly import vtb_pin_lattice
    from garnet.hexraster import hex_site_xy
    from garnet.pin_power import reconstruct_pin_powers
    maps = {}
    for ang in (180.0, 0.0):
        p = build_hpmr2d(refine=8, drum_angle_deg=ang, absorber="polar")
        r, s = solve(p)
        nsf = np.array([m.nu_sigma_f for m in p.materials])            # (M, G)
        fis = sum(nsf[p.material_map, g] * r.flux_numpy[g] for g in range(nsf.shape[1]))
        act = p.active
        idx = np.argwhere(act)
        verts = [p.raster.cell_vertices(a, b, t).tolist() for a, b, t in idx]
        val = fis[act]
        val = val / val[val > 0].mean()
        mats = p.material_map[act]
        maps[str(int(ang))] = dict(k=r.k_eff, verts=verts, power=val.tolist(), mat=mats.tolist(),
                                   seconds=s)
        print(f"  powermap angle={ang}: k={r.k_eff:.6f} {s:.1f}s", flush=True)
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_core_materials
    # the homogenized assembly (flat-flux mix of the six pin materials, library
    # absorption) as the fuel, as in test_hpmr_assembly_pin_power.py; before
    # 2026-12-04 this map filled every fuel hexagon with the bare fuel compact
    flat_mix = hpmr_pin_core_materials(absorption="library")[0][FUEL]
    core = build_hpmr2d(refine=6, drum_angle_deg=180.0, absorber="polar",
                        materials=hpmr_materials_builtin(flat_mix, transport_correction=None,
                                                         absorption="library"))
    r, s = solve(core)
    sites = np.array([hex_site_xy(Rr, C, PITCH) for Rr, C in _FUEL_SITES])
    centres, kinds = vtb_pin_lattice()
    power, xy = reconstruct_pin_powers(core.raster, r.flux_numpy, core.materials, core.material_map,
                                       sites, centres, np.ones(len(centres)), pin_kind=kinds,
                                       mix_material=core.mix_material, mix_weight=core.mix_weight,
                                       active=core.active)
    fuel = np.array([k == "fuel" for k in kinds])
    pw = power[:, fuel]
    pw = pw / pw.mean()
    tilt = (np.ptp(pw, axis=1) / pw.mean(axis=1)).tolist()
    print(f"  pin powers (11 groups) k={r.k_eff:.6f} {s:.1f}s max={pw.max():.3f}", flush=True)
    save("powermap", dict(cells=maps, pins=dict(k=r.k_eff, seconds=s, groups=core.materials[1].n_groups,
                                                xy=xy[:, fuel].reshape(-1, 2).tolist(),
                                                power=pw.ravel().tolist(), tilt=tilt,
                                                assembly_power=pw.mean(axis=1).tolist())))


def pinref():
    """11-group pin powers against the committed pin-resolved S_N reference.

    Reference: garnet.benchmarks.hpmr_core_pins.hpmr_pin_power_reference (refine 16,
    sn-p2:4:16, library absorption, GH200). Models: the refine-4
    homogenized diffusion core (polar arc, no SPH) with three fuel/form choices,
    reconstructed with reconstruct_pin_powers; the asserted one is that of
    tests/verification/test_hpmr_assembly_pin_power.py::test_pin_powers_against_sn_reference.
    """
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
    import test_hpmr_assembly_pin_power as tp
    from garnet.benchmarks.hpmr_assembly import build_hpmr_assembly2d, vtb_pin_lattice
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference
    with vv.Timer() as t:
        form, ownership = tp._lattice_form_functions()
    form_s = t.s
    _, kinds = vtb_pin_lattice()
    fuel = np.array([k == "fuel" for k in kinds])
    unity = np.where(fuel, 1.0, 0.0)
    compact = build_hpmr_assembly2d(refine=3).materials[1]
    names = ("rms", "max", "peak", "assembly")
    out = dict(form_seconds=form_s, form=form[fuel].tolist(), ownership=ownership[fuel].tolist(),
               bounds={f"{a:g}": dict(zip(names, b)) for a, b in tp.SN_REF_BOUNDS.items()},
               angles={})
    for angle in tp.SN_REF_ANGLES:
        ref = hpmr_pin_power_reference(angle)
        with vv.Timer() as t:
            core, flux = tp._homogenized_core_flux(angle)
        flat_s = t.s
        bare = build_hpmr2d(refine=4, drum_angle_deg=angle, absorber="polar",
                            materials=hpmr_materials_builtin(compact, transport_correction=None,
                                                             absorption="library"))
        rb, bare_s = solve(bare, dict(tol_k=1e-6, tol_source=1e-5))
        k_flat = float(np.asarray(solve(core, dict(tol_k=1e-6, tol_source=1e-5))[0].k_eff))
        models = {}
        for key, (c, f, fm) in dict(
                bare_unity=(bare, rb.flux_numpy, unity),
                flat_unity=(core, flux, unity),
                flat_lattice=(core, flux, form),
                flat_ownership=(core, flux, ownership)).items():
            pw = tp._reconstruct(c, f, fm)
            models[key] = dict(zip(names, tp._pin_errors(pw, ref)))
            if key == "flat_lattice":
                garnet = pw
        out["angles"][f"{angle:g}"] = dict(
            k_ref=ref.k, k_flat=k_flat, k_bare=float(rb.k_eff), seconds_flat=flat_s,
            seconds_bare=bare_s, models=models, xy=ref.pin_xy.tolist(),
            ref=ref.pin_power.tolist(), garnet=garnet.tolist(),
            assembly_ref=ref.assembly_power.tolist(),
            assembly_garnet=garnet.reshape(30, -1).mean(axis=1).tolist(),
            peak_pin=int(ref.pin_power.argmax()), provenance=ref.provenance)
        print(f"  pinref angle={angle:g}: " + "; ".join(
            f"{k} " + " ".join(f"{100 * v:.2f}" for v in m.values()) for k, m in models.items()),
            flush=True)
    save("pinref", out)


def orient():
    """Reconstruction orientation on a drum state without symmetry (asym1).

    Model: the refine-4 flat-mix core with the S_N lattice form function of
    pinref; reference: the pin-resolved refine-16 S_N solve at every state
    (hpmr_pin_power_reference(state), library absorption). The pin-resolved DIFFUSION solve (method="diffusion",
    the asym1 reference until 2026-12-07) is kept as a second column and
    compared with S_N. Defects: sampling at (-x, y), the pin vector reversed,
    the pins reversed within each assembly, the form function's pin order
    reversed, and the core flux of another drum state (all out). Mirrors
    test_hpmr_assembly_pin_power.py::test_pin_powers_asymmetric_state and
    test_orientation_defects_fail_on_the_asymmetric_state.
    """
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
    import test_hpmr_assembly_pin_power as tp
    from garnet.benchmarks.hpmr_core_pins import HPMR_DRUM_STATES, hpmr_pin_power_reference
    form, _ = tp._lattice_form_functions()
    names = ("rms", "max", "peak", "assembly")
    out = dict(bounds=dict(zip(names, tp.ASYM_BOUNDS)), states={})
    core180, flux180 = tp._homogenized_core_flux(180.0)
    for state in ("180", "0", "asym1"):
        drums = (np.array(HPMR_DRUM_STATES[state]) if state in HPMR_DRUM_STATES
                 else float(state))
        sn = hpmr_pin_power_reference(state if state in HPMR_DRUM_STATES else float(state))
        dref = hpmr_pin_power_reference(state, method="diffusion")
        with vv.Timer() as t:
            core, flux = tp._homogenized_core_flux(drums)
        rec = dict(k_sn_ref=sn.k, k_diffusion_ref=dref.k, seconds=t.s, models={},
                   diffusion_vs_sn=dict(zip(names, tp._pin_errors(dref.pin_power, sn))))
        variants = tp._orientation_variants(core, flux, form)
        if state == "asym1":
            variants["other drum state"] = tp._reconstruct(core180, flux180, form)
        for rname, ref in (("sn", sn), ("diffusion", dref)):
            for key, p in variants.items():
                rec["models"][f"{rname}:{key}"] = dict(zip(names, tp._pin_errors(p, ref)))
        out["states"][state] = rec
        print(f"  orient {state}: " + "; ".join(
            f"{k} {100 * m['rms']:.2f}/{100 * m['max']:.1f}" for k, m in rec["models"].items()
            if k.startswith("sn:")), flush=True)
    save("orient", out)


def kumarasym():
    """Kumar footprint path on asym1: 180-deg form functions applied to the
    asym1 node, against the asym1 net S_N reference, with the
    mirrored-frame and wrong-state defects of
    test_kumar_mirrored_footprints_fail_on_the_asymmetric_state."""
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
    import test_hpmr_assembly_pin_power as tp
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference
    from garnet.pin_power import group_form_functions, reconstruct_group_form_functions
    ref = hpmr_pin_power_reference("asym1", absorption="net")
    with vv.Timer() as t:
        s = tp._kumar_state(180.0)
        cases = {"model": tp._kumar_asym_pins(s),
                 "mirrored at application": tp._kumar_asym_pins(s, mirror_application=True),
                 "mirrored at generation and application":
                     tp._kumar_asym_pins(s, mirror_generation=True, mirror_application=True),
                 "mirrored at generation only": tp._kumar_asym_pins(s, mirror_generation=True)}
        f = group_form_functions(s["ref"].pin_rate_g, s["zone_of_pin"], s["table"], s["phi"])
        cases["node flux of the all-out state"] = reconstruct_group_form_functions(
            f, s["zone_of_pin"], s["table"], s["phi"])
    names = ("rms", "max", "assembly")
    out = dict(k_ref=ref.k, bounds=dict(zip(names, tp.KUMAR_ASYM_BOUNDS)), seconds=t.s,
               cases={k: dict(zip(names, tp._asym_errors(p, ref))) for k, p in cases.items()})
    for k, m in out["cases"].items():
        print(f"  kumarasym {k}: {100 * m['rms']:.2f} / {100 * m['max']:.1f} / "
              f"{100 * m['assembly']:.2f}", flush=True)
    save("kumarasym", out)


def kumar():
    """Per-group form functions + fixed-k fuel-zone SPH vs the net S_N reference.

    test_hpmr_assembly_pin_power.py Kumar section: SPH regression, generation
    identity (circular), hold-out by 120-deg symmetry, f = 1 shape, and the
    deliberate defects of test_kumar_broken_workflows.
    """
    sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
    import test_hpmr_assembly_pin_power as tp
    out = dict(holdout_bounds={f"{a:g}": b for a, b in tp.HOLDOUT_BOUNDS.items()},
               unity_bounds={f"{a:g}": b for a, b in tp.UNITY_BOUNDS.items()}, angles={})
    with vv.Timer() as t:
        states = {a: tp._kumar_state(a) for a in tp.KUMAR_ANGLES}
    out["seconds"] = t.s
    src, gen = tp._sector_source()
    for a, s in states.items():
        rate = s["ref"].pin_rate_g.sum(axis=1)
        out["angles"][f"{a:g}"] = dict(
            k_ref=s["ref"].k, dk=s["k"] - s["ref"].k, holdout=tp._holdout(s, src, gen),
            floor=tp._normalized_errors(rate[src], rate, ~gen), unity=tp._unity(s),
            broken={b: tp._broken_metrics(states, a, b, src, gen) for b in tp.KUMAR_BROKEN})
        print(f"  kumar {a:g}: holdout {out['angles'][f'{a:g}']['holdout']}, unity "
              f"{out['angles'][f'{a:g}']['unity']}", flush=True)
    save("kumar", out)


SECTIONS = dict(absorber=absorber, ladder2d=ladder2d, worth=worth, symmetry=symmetry, threed=threed,
                unstructured3d=unstructured3d, localrefine=localrefine, assembly=assembly,
                powermap=powermap, pinref=pinref, orient=orient, kumar=kumar,
                kumarasym=kumarasym)

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        print(f"== {name}", flush=True)
        SECTIONS[name]()
