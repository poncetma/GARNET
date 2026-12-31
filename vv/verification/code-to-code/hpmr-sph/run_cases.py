"""SPH equivalence: formulation checks on small colorsets and the HP-MR cases.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [section ...]

Sections (default: all): formulation hpmr sphdf table snhom. Each writes
data/<section>.json. The cases are those of tests/verification/test_sph.py,
test_sph_df.py, test_sphdf_table.py, test_hpmr_sn_homogenization.py and
tests/benchmarks/test_hpmr_sph.py, test_hpmr_sph_reference_families.py,
rerun to record the numbers the assertions only bound.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
sys.path.insert(0, str(HERE.parents[3] / "tests" / "validation"))
import vvtools as vv  # noqa: E402

from garnet import (DiffusionEigenSolver, Kinetics, SP3UEigenSolver,  # noqa: E402
                    flux_weighted_homogenize, region_average, sph_correct, sph_kinetics)
from garnet.sph import _scale_material  # noqa: E402

R = vv.Report(__file__)
PCM = 1e5


def save(name, obj):
    R.save_json(f"{name}.json", dict(provenance=vv.provenance(), **obj))
    print(f"wrote data/{name}.json", flush=True)


def fixture(f):
    """The plain function behind a pytest fixture."""
    for attr in ("__wrapped__", "_fixture_function", "__pytest_wrapped__"):
        g = getattr(f, attr, None)
        if g is not None:
            return getattr(g, "obj", g)
    return f._get_wrapped_function()


def res(out, k_ref, k_homog=None, **extra):
    d = dict(k_ref=k_ref, k_sph=out.k_eff, err_sph_pcm=(out.k_eff - k_ref) * PCM,
             converged=bool(out.converged), iterations=int(out.iterations),
             residual=float(out.residual), normalization=out.normalization,
             factors=np.asarray(out.factors).tolist())
    if k_homog is not None:
        d.update(k_homog=k_homog, err_homog_pcm=(k_homog - k_ref) * PCM)
    d.update(extra)
    return d


# ------------------------------------------------------------ formulation
def formulation():
    import test_sph as ts
    cases = {}

    # 1. reaction-rate preservation of the homogenization
    flux, mats, mmap, region, dV = ts._reference()
    hm, rflux, rvol = flux_weighted_homogenize(flux, mats, mmap, region, cell_volume=dV)
    phi, fmap = flux.reshape(2, -1), mmap.reshape(-1)
    worst = 0.0
    for i in range(2):
        cells = region.reshape(-1) == i
        for g in range(2):
            w = phi[g][cells] * dV
            for attr in ("sigma_a", "nu_sigma_f"):
                xs = np.array([getattr(m, attr) for m in mats])
                fine = (xs[fmap[cells], g] * w).sum()
                if fine > 0:
                    worst = max(worst, abs(getattr(hm[i], attr)[g] * rflux[i, g] * rvol[i] - fine) / fine)
    cases["rates"] = dict(max_rel_rate_error=worst)

    # 2. reflective assembly, SP3 -> diffusion, flux-volume SPH
    grid, mats, mmap, region, dV = ts._reflective_assembly()
    with vv.Timer() as t:
        ref = SP3UEigenSolver(grid, mats, material_map=mmap, bc="reflective", device="cpu").solve(
            tol_k=1e-11, tol_source=1e-10)
        hm, rflux, rvol = flux_weighted_homogenize(ref.flux_numpy, mats, mmap, region, cell_volume=dV)

        def coarse(materials):
            r = DiffusionEigenSolver(grid, materials, material_map=region, bc="reflective",
                                     device="cpu").solve(tol_k=1e-11, tol_source=1e-10)
            return region_average(r.flux_numpy, region), r.k_eff
        k_h = coarse(hm)[1]
        out = sph_correct(hm, region, rflux, coarse, region_volume=rvol, tol=1e-9)
    cases["assembly"] = res(out, ref.k_eff, k_h, seconds=t.s,
                            title="reflective assembly, SP$_3$ reference, flux-volume SPH")

    # 3. gauge: reflective colorset, per-group rescaling with D*mu vs D/mu
    grid, mats, mmap, region, dV, _ = ts._leaky_colorset(cuts=(12, 18))
    k_ref, hm, rflux, rvol, solve = ts._generation(grid, mats, mmap, region, dV, "reflective")
    out = sph_correct(hm, region, rflux, solve, region_volume=rvol, tol=1e-9)
    base_inv = solve([_scale_material(hm[i], out.factors[i], "inverse") for i in range(3)])[1]
    gauge = []
    for g in range(2):
        for c in (0.7, 1.3):
            gauge.append(dict(group=g + 1, scale=c,
                              dk_direct_pcm=(ts._k_after_scaling(hm, out.factors, solve, g, c)
                                             - out.k_eff) * PCM,
                              dk_inverse_pcm=(ts._k_after_scaling(hm, out.factors, solve, g, c,
                                                                  "inverse") - base_inv) * PCM))
    cases["gauge"] = res(out, k_ref, solve(hm)[1], gauge=gauge,
                         title="reflective colorset: per-group gauge")

    # 4. coarse node mesh (7.5 x 15 cm), reflective colorset
    from garnet import Grid
    cgrid = Grid(shape=(12, 2, 1), size=(90.0, 30.0, 1.0))
    cx = np.digitize((np.arange(12) + 0.5) * 7.5, [30.0, 45.0])
    cregion = np.broadcast_to(cx[:, None, None], (12, 2, 1)).astype(np.int64).copy()
    k_ref, hm, rflux, rvol, solve = ts._generation(grid, mats, mmap, region, dV, "reflective",
                                                   coarse=(cgrid, cregion, 7.5 * 15.0))
    out = sph_correct(hm, None, rflux, solve, region_volume=rvol, tol=1e-9)
    cases["nodemesh"] = res(out, k_ref, solve(hm)[1], title="reflective colorset on a 7.5 cm node mesh")

    # 5. vacuum colorset: normalized vs fixed-k (Newton, Anderson, JFNK)
    grid, mats, mmap, region, dV, bc = ts._leaky_colorset()
    k_ref, hm, rflux, rvol, solve = ts._generation(grid, mats, mmap, region, dV, bc)
    k_h = solve(hm)[1]
    norm = sph_correct(hm, region, rflux, solve, region_volume=rvol, tol=1e-9)
    fixed = sph_correct(hm, region, rflux, solve, normalization="none", k_ref=k_ref, tol=1e-9)
    jfnk = sph_correct(hm, region, rflux, solve, normalization="none", k_ref=k_ref, tol=1e-8,
                       method="jfnk")
    cases["vacuum_normalized"] = res(norm, k_ref, k_h, title="vacuum colorset, flux-volume normalized")
    cases["vacuum_fixedk"] = res(fixed, k_ref, k_h, title="vacuum colorset, fixed $k$, no normalization")
    cases["vacuum_fixedk_jfnk"] = res(jfnk, k_ref, k_h, title="same, JFNK",
                                      max_factor_diff=float(np.max(np.abs(jfnk.factors - fixed.factors))))

    # 6. infeasible: region at the vacuum face mixes stripe and fuel
    grid, mats, mmap, region, dV, bc = ts._leaky_colorset(cuts=(12, 18))
    k_ref, hm, rflux, _, solve = ts._generation(grid, mats, mmap, region, dV, bc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        floor = sph_correct(hm, region, rflux, solve, normalization="none", k_ref=k_ref, tol=1e-9)
    cases["floor"] = res(floor, k_ref, solve(hm)[1], title="vacuum colorset, mixed boundary region (no solution)")

    # 7. reflected slab: fuel-only correction on a node mesh
    grid, mats, mmap, region, dV, coarse_t = ts._reflected_slab()
    k_ref, hm, rflux, rvol, solve = ts._generation(grid, mats, mmap, region, dV, ts.VACUUM_X,
                                                   coarse=coarse_t)
    fuel = np.array([False, True, True, True, False])
    fk = sph_correct(hm, None, rflux, solve, normalization="none", k_ref=k_ref, sph_regions=fuel, tol=1e-9)
    fv = sph_correct(hm, None, rflux, solve, region_volume=rvol, sph_regions=fuel, tol=1e-9)
    k_h = solve(hm)[1]
    cases["slab_fixedk"] = res(fk, k_ref, k_h, title="reflected slab, fuel-only, fixed $k$")
    cases["slab_normalized"] = res(fv, k_ref, k_h, title="reflected slab, fuel-only, flux-volume")

    # 8. kinetics: generation time with v and with v/mu
    v = np.array([1.0e7, 3.0e5])
    grid, mats, mmap, region, dV, _ = ts._leaky_colorset(cuts=(12, 18))
    kw = dict(bc="reflective", device="cpu")

    def gen_time(g, materials, mat_map, inv_v):
        fwd = DiffusionEigenSolver(g, materials, material_map=mat_map, **kw).solve(**ts.TIGHT)
        adj = DiffusionEigenSolver(g, materials, material_map=mat_map, **kw).solve(adjoint=True, **ts.TIGHT)
        cells = np.asarray(mat_map).reshape(-1)
        chi = np.array([m.chi for m in materials])[cells].T
        nf = np.array([m.nu_sigma_f for m in materials])[cells].T
        F, A = fwd.flux_numpy.reshape(2, -1), adj.flux_numpy.reshape(2, -1)
        return (A * inv_v(cells) * F).sum() / ((A * chi).sum(0) * (nf * F).sum(0)).sum(), fwd

    lam_ref, fwd = gen_time(grid, mats, mmap, lambda c: (1 / v)[:, None])
    hm, rflux, rvol = flux_weighted_homogenize(fwd.flux_numpy, mats, mmap, region, cell_volume=dV)

    def solve(materials):
        r = DiffusionEigenSolver(cgrid, materials, material_map=cregion, **kw).solve(**ts.TIGHT)
        return region_average(r.flux_numpy, cregion, cell_volume=7.5 * 15.0), r.k_eff
    out = sph_correct(hm, None, rflux, solve, region_volume=rvol, tol=1e-9)
    kin = sph_kinetics(Kinetics(velocities=v, beta=[0.0065], decay=[0.08]), out.factors)
    lam_v, _ = gen_time(cgrid, out.corrected_materials, cregion, lambda c: (1 / v)[:, None])
    lam_mu, _ = gen_time(cgrid, out.corrected_materials, cregion, lambda c: (1 / kin.velocities[c]).T)
    cases["kinetics"] = dict(lambda_ref=lam_ref, ratio_v=lam_v / lam_ref, ratio_v_over_mu=lam_mu / lam_ref)
    for k, c in cases.items():
        print(f"  {k}: " + ", ".join(f"{a}={b:.4g}" for a, b in c.items() if isinstance(b, float)),
              flush=True)
    save("formulation", dict(cases=cases))


# ------------------------------------------------------------------ HP-MR
def hpmr():
    from garnet import (TriDiffusionEigenSolver, TriSDP1UEigenSolver, TriSDP2EigenSolver,
                        TriSP3UEigenSolver)
    from garnet.benchmarks import hpmr_problem
    from garnet.benchmarks.hpmr import (CENTRAL, DRUM_ABSORBER, DRUM_BE, FUEL, MATERIAL_NAMES,
                                        hpmr_material_regions)
    interior = (FUEL, CENTRAL, DRUM_BE, DRUM_ABSORBER)
    tight = dict(tol_k=1e-9, tol_source=1e-8)
    fams = dict(SP3=TriSP3UEigenSolver, SDP1=TriSDP1UEigenSolver, SDP2=TriSDP2EigenSolver)
    rows = []
    # polar (exact-area) absorber as in the tests since 2026-12-04; all three reference
    # families at refine 4, SP3 alone for the mesh ladder 6/8/12 (factors not mesh-converged)
    cases = [(4, 0.0), (4, 180.0)] + [(r, a) for r in (6, 8, 12) for a in (0.0, 180.0)]
    for refine, angle in cases:
        p, region = hpmr_material_regions(
            hpmr_problem(refine, drums=angle, data="placeholder"))
        common = dict(active=p.active, mask_bc=p.mask_bc)
        # exact-area arc: volume-mixed into the drum cells; the mix must reach the solvers, the
        # homogenization and the region averages (as in tests/benchmarks/test_hpmr_sph.py)
        mix = dict(mix_material=p.mix_material, mix_weight=p.mix_weight)
        dV = p.grid.cell_volume
        with vv.Timer() as td:
            dif = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, device="cpu",
                                          **common, **mix).solve(**tight)
        for fam, cls in fams.items():
            if refine != 4 and fam != "SP3":
                continue
            with vv.Timer() as tr:
                ref = cls(p.grid, p.materials, p.material_map, device="cpu", **common,
                          **mix).solve(**tight)
            hm, rflux, _ = flux_weighted_homogenize(ref.flux_numpy, p.materials, p.material_map, region,
                                                    cell_volume=dV, **mix)

            def coarse(materials):
                r = TriDiffusionEigenSolver(p.grid, materials, region, device="cpu", **common,
                                            **mix).solve(**tight)
                return region_average(r.flux_numpy, region, cell_volume=dV, **mix), r.k_eff
            with vv.Timer() as ts_:
                out = sph_correct(hm, region, rflux, coarse, normalization="none", k_ref=ref.k_eff,
                                  sph_regions=np.isin(np.arange(len(hm)), interior), tol=1e-7)
            rows.append(dict(refine=refine, angle=angle, family=fam, absorber="polar",
                             cells=int(p.active.sum()),
                             k_diff=dif.k_eff, seconds_diff=td.s, seconds_ref=tr.s, seconds_sph=ts_.s,
                             **res(out, ref.k_eff), err_diff_pcm=(dif.k_eff - ref.k_eff) * PCM))
            print(f"  r={refine} a={angle} {fam}: diff {rows[-1]['err_diff_pcm']:+.1f} sph "
                  f"{rows[-1]['err_sph_pcm']:+.2e} mu_abs_th={out.factors[DRUM_ABSORBER, -1]:.4f} "
                  f"{tr.s + ts_.s:.1f}s it={out.iterations}", flush=True)
    save("hpmr", dict(rows=rows, materials=list(MATERIAL_NAMES), interior=list(interior)))


# ----------------------------------------------------------------- SPH-DF
def sphdf():
    from garnet import sph_bcf_correct
    import test_sph_df as td
    with vv.Timer() as t:
        c = fixture(td.case)()
    fv = sph_correct(c["hm"], c["zones"].region_map, c["rflux"], c["solve"], region_volume=c["rvol"],
                     normalization="flux-volume", tol=1e-8)
    with vv.Timer() as t2:
        out = sph_bcf_correct(c["hm"], c["rflux"], c["Jref"], c["solve_bcf"], region_volume=c["rvol"],
                              tol=1e-8, max_iter=400)
    phi, k, leak = c["solve_bcf"](out.corrected_materials, out.bcf)
    cg = (c["rvol"][:, None] * c["rflux"]).sum(0) / (c["rvol"][:, None] * phi).sum(0)
    live = c["rflux"] > c["rflux"].max() * 1e-12
    rate_err = float(np.max(np.abs((out.factors * phi * cg)[live] / c["rflux"][live] - 1)))
    leak_err = float(np.max(np.abs(leak * cg / c["Jref"] - 1)))
    d = dict(k_ref=c["k"], k_fv=fv.k_eff, err_fv_pcm=(fv.k_eff - c["k"]) * PCM, fv_converged=bool(fv.converged),
             k_sphdf=k, err_sphdf_pcm=(k - c["k"]) * PCM, sphdf_converged=bool(out.converged),
             sphdf_iterations=int(out.iterations), max_rate_rel_err=rate_err, max_leak_rel_err=leak_err,
             n_zones=len(c["zones"].names), bcf=np.asarray(out.bcf).tolist(),
             factors=np.asarray(out.factors).tolist(), zone_names=list(c["zones"].names),
             seconds_setup=t.s, seconds_sphdf=t2.s)
    print(f"  sphdf: fv {d['err_fv_pcm']:+.2f} pcm, sph-df {d['err_sphdf_pcm']:+.2e} pcm, rates {rate_err:.1e}",
          flush=True)
    save("sphdf", d)


def table():
    import test_sphdf_table as tt
    with vv.Timer() as t:
        tab = fixture(tt.table)()
    a = tt.ANGLES[0]
    e = tab.entries[a]
    _, q, _, _, _, _ = tt._node(a)
    st = tab.state(a)
    k_ok = tt._solve(st, q).k_eff
    st.bcf = np.ones_like(st.bcf)
    k_broken = tt._solve(st, q).k_eff
    with vv.Timer() as t2:
        hold = tt._transient(tab, lambda t: tt.ANGLES[0], 0.1, 0.05)
        ramp = tt._transient(tab, lambda t: min(tt.ANGLES[0] + 100.0 * t, 30.0), 0.2, 0.025)
        step = tt._transient(tab, lambda t: tt.ANGLES[0] if t <= 0 else 30.0, 0.2, 0.025)
    d = dict(angles=list(tt.ANGLES), k_ref={str(x): tab.entries[x]["k_ref"] for x in tt.ANGLES},
             k_table={str(x): tab.entries[x]["k"] for x in tt.ANGLES},
             err_complete_pcm=(k_ok - e["k_ref"]) * PCM, err_no_bcf_pcm=(k_broken - e["k_ref"]) * PCM,
             hold_max_dev=float(np.max(np.abs(np.asarray(hold.power) - 1))),
             ramp=dict(t=np.asarray(ramp.times).tolist(), p=np.asarray(ramp.power).tolist()),
             step=dict(t=np.asarray(step.times).tolist(), p=np.asarray(step.power).tolist()),
             seconds_table=t.s, seconds_transients=t2.s)
    print(f"  table: complete {d['err_complete_pcm']:+.2e}, no bcf {d['err_no_bcf_pcm']:+.2f} pcm", flush=True)
    save("table", d)


def snhom():
    from garnet.benchmarks.hpmr import hpmr_sn_homogenization
    with vv.Timer() as t:
        ref = hpmr_sn_homogenization(refine=4, device="cpu")
    keys = {k: (v if isinstance(v, (int, float, str)) else None) for k, v in ref.items()}
    print(f"  snhom: k_inf={ref['k_inf']:.6f} {t.s:.1f}s keys={list(ref)}", flush=True)
    out = dict(k_inf=ref["k_inf"], seconds=t.s, keys=list(ref), scalars=keys)
    asm = ref.get("assembly")
    if asm is not None:
        out["assembly"] = dict(sigma_a=np.asarray(asm.sigma_a).tolist(),
                               nu_sigma_f=np.asarray(asm.nu_sigma_f).tolist(),
                               diffusion=np.asarray(asm.diffusion).tolist())
    vol = ref.get("assembly_volume_weighted") or ref.get("volume_weighted")
    if vol is not None:
        out["volume_weighted"] = dict(sigma_a=np.asarray(vol.sigma_a).tolist(),
                                      nu_sigma_f=np.asarray(vol.nu_sigma_f).tolist())
    for k in ("region_volumes", "region_volume", "pin_volumes", "composition"):
        if k in ref:
            out[k] = np.asarray(ref[k]).tolist() if not isinstance(ref[k], dict) else \
                {a: float(b) for a, b in ref[k].items()}
    save("snhom", out)


SECTIONS = dict(formulation=formulation, hpmr=hpmr, sphdf=sphdf, table=table, snhom=snhom)

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        print(f"== {name}", flush=True)
        SECTIONS[name]()
