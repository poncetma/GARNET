"""Temperature feedback, power edit and the coupled neutronics/thermal fixed
point: exact limits, convergence histories, conservation and transients.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py      # ~5 min on CPU

Covers tests/verification/test_feedback.py, test_feedback_mixed_cells.py,
test_thermal_mixed_cells.py, test_coupling.py, test_coupling_convergence.py,
test_power_density.py and test_kappa_consistency.py on the same problems.
Writes data/feedback.json, data/steady.json, data/slab.json,
data/transients.json, data/exact.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet.benchmarks import hpmr_problem  # noqa: E402
from garnet.benchmarks.hpmr_thermal import (AMBIENT_K, SINK_TEMPERATURE_K,  # noqa: E402
                                           build_hpmr_coupling, hpmr_drum_ramp)
from garnet.coupling import (CoupledSolver, coupled_map, coupled_transient,  # noqa: E402
                             neutronics_step, temperature_defect_pcm, thermal_step, uncoupled_k)
from garnet.feedback import ThermalFeedback, calibrate, measure_pcm_per_K  # noqa: E402
from tests.verification import test_coupling as tcp  # noqa: E402
from tests.verification import test_coupling_convergence as tcc  # noqa: E402
from tests.verification import test_feedback as tfb  # noqa: E402

R = vv.Report(__file__)
PROV = vv.provenance()

# ---------------------------------------------------------------- feedback
fac, shape = tfb._factory(*tfb._problem()), tfb._problem()[0].shape
KW = dict(t_cal=tfb.T_REF, dT=50.0, tol_k=1e-10, tol_source=1e-9)
fb = {}
with vv.Timer() as t:
    fb["linearity"] = [dict(c_d=c, pcm_per_K=measure_pcm_per_K(fac, shape, tfb._feedback(doppler=c), **KW))
                       for c in (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)]
fb["linearity_s"] = t.s
fb["probe_dT"] = [dict(dT=d, pcm_per_K=measure_pcm_per_K(fac, shape, tfb._feedback(doppler=1e-3),
                                                           t_cal=tfb.T_REF, dT=d, tol_k=1e-10,
                                                           tol_source=1e-9))
                  for d in (10.0, 25.0, 50.0, 100.0, 200.0)]
a_dop = measure_pcm_per_K(fac, shape, tfb._feedback(doppler=1e-3), **KW)
a_exp = measure_pcm_per_K(fac, shape, tfb._feedback(doppler=0.0, expansion=1e-4), **KW)
a_both = measure_pcm_per_K(fac, shape, tfb._feedback(doppler=1e-3, expansion=1e-4), **KW)
fb["additivity"] = dict(doppler=a_dop, expansion=a_exp, both=a_both)
cal = []
for target in (-0.5, -1.0, -2.5, -5.0):
    with vv.Timer() as t:
        c, measured = calibrate(fac, shape, tfb._feedback(), target_pcm_per_K=target, **KW)
    cal.append(dict(target=target, measured=measured, c_d=float(c.doppler[1, 0]),
                    c_d_reflector=float(c.doppler[0, 0]), seconds=t.s))
fb["calibration"] = cal
base = tfb._solve(*tfb._problem())
from garnet.feedback import uniform  # noqa: E402
at_ref = tfb._solve(*tfb._problem(), uniform(tfb._feedback(doppler=5e-2), shape, tfb.T_REF))
fb["at_reference_dk"] = abs(at_ref.k_eff - base.k_eff)
print("feedback:", fb["additivity"], [round(c["measured"], 4) for c in cal], flush=True)
R.save_json("feedback.json", dict(provenance=PROV, **fb))

# ------------------------------------------------- HP-MR coupled fixed point
p = tcp._problem()
steady = {}
for label, kw in (("Picard", dict(relaxation=1.0, anderson_depth=0)),
                  ("Picard, $\\omega=0.5$", dict(relaxation=0.5, anderson_depth=0)),
                  ("Anderson(5)", dict(relaxation=1.0, anderson_depth=5))):
    for warm in (False, True):
        res = CoupledSolver(tcp._ctx(p, warm_start=warm)).solve(tol=1e-9, **kw)
        th = res.thermal
        steady[f"{label}|{warm}"] = dict(
            method=label, warm_start=warm, k=res.k_eff, iterations=res.iterations,
            converged=res.converged, seconds=res.seconds, residual_history=res.residual_history,
            k_history=res.k_history, peak_T=res.peak_temperature,
            mean_fuel_T=float(np.mean(res.temperature[p.material_map == 1])),
            source_W=th.source_watts, sink_W=th.sink_watts, balance_residual=th.balance_residual)
        print(f"  HP-MR {label:20s} warm={warm} k={res.k_eff:.9f} it={res.iterations} "
              f"{res.seconds:.1f}s", flush=True)
ctx = tcp._ctx(p, warm_start=False)
ref = steady["Picard|False"]
k_cold = uncoupled_k(ctx, np.full(ctx.shape, AMBIENT_K))
k_iso = uncoupled_k(ctx)
limits = dict(total_power=ctx.total_power, k_cold=k_cold, k_isothermal_reference=k_iso,
              temperature_defect_pcm=temperature_defect_pcm(k_cold, ref["k"]))
n = len(p.materials)
inert = ThermalFeedback(t_ref=np.full(n, 800.0), doppler=np.zeros(n))
ctx0 = tcp._ctx(p, feedback=inert, warm_start=False)
r0 = CoupledSolver(ctx0).solve(tol=1e-9)
limits["zero_feedback"] = dict(k=r0.k_eff, k_uncoupled=uncoupled_k(ctx0), iterations=r0.iterations)
ctxz = tcp._ctx(p, power_w=0.0, warm_start=False)
rz = CoupledSolver(ctxz).solve(tol=1e-9)
fuel = p.material_map == 1
limits["zero_power"] = dict(iterations=rz.iterations, source_W=rz.thermal.source_watts,
                            sink_W=rz.thermal.sink_watts, balance_residual=rz.thermal.balance_residual,
                            T_min_fuel=float(rz.temperature[fuel].min()),
                            T_max_fuel=float(rz.temperature[fuel].max()),
                            T_sink=SINK_TEMPERATURE_K, T_ambient=AMBIENT_K,
                            k=rz.k_eff, k_uncoupled=uncoupled_k(ctxz, rz.temperature))
T0 = ctx.initial_temperature()
a, _ = coupled_map(T0, ctx)
b, _ = coupled_map(T0, ctx)
q, _ = neutronics_step(T0, ctx)
t_split, _ = thermal_step(q, ctx)
limits["map_repeat_maxdiff"] = float(np.max(np.abs(a - b)))
limits["halves_compose_maxdiff"] = float(np.max(np.abs(t_split - a)))
res_c = CoupledSolver(ctx).solve(tol=1e-9)
limits["final_T_field"] = res_c.temperature[..., 0].tolist()
limits["active"] = np.asarray(p.active)[..., 0].tolist() if hasattr(p, "active") and p.active is not None else None
limits["grid_shape"] = list(p.grid.shape)
R.save_json("steady.json", dict(provenance=PROV, runs=list(steady.values()), limits=limits))

# ------------------------------------------------------ 1D slab convergence
slab = []
for label, kw, tol in (("Picard, $\\omega=0.1$", dict(relaxation=0.1, max_iter=600), 1e-6),
                       ("Picard, $\\omega=0.5$", dict(relaxation=0.5, max_iter=600), 1e-6),
                       ("Picard, $\\omega=1$", dict(relaxation=1.0, max_iter=600), 1e-6),
                       ("Anderson(3), $\\omega=0.5$", dict(relaxation=0.5, anderson_depth=3,
                                                         max_iter=200), 1e-7)):
    c = tcc._ctx()
    res = CoupledSolver(c).solve(tol=tol, **kw)
    t_next, info = coupled_map(res.temperature, c)
    span = tcc._span(t_next)
    slab.append(dict(method=label, tol=tol, iterations=res.iterations, converged=res.converged,
                     seconds=res.seconds, k=res.k_eff, residual_history=[r / span for r in res.residual_history],
                     reapplied_residual=float(np.max(np.abs(t_next - res.temperature)) / span),
                     state_k_relerr=abs(info["neutronics"].k_eff - res.k_eff) / res.k_eff))
    print(f"  slab {label:28s} it={res.iterations} k={res.k_eff:.10f} reapplied={slab[-1]['reapplied_residual']:.2e}",
          flush=True)
# power edit follows expansion
beta = 2e-4
fbx = ThermalFeedback(t_ref=[300.0, 800.0], doppler=[0.0, 0.0], expansion=[0.0, beta])
c = tcc._ctx(fbx)
x = tcc.GRID.cell_centers(0).reshape(tcc.GRID.shape)
T = 800.0 + 300.0 * np.sin(np.pi * x / 80.0)
qx, rx = neutronics_step(T, c)
flux = np.asarray(rx.flux)
f = np.where(tcc.MMAP == 1, 1.0 - beta * (T - 800.0), 1.0)
kappa = np.stack([np.where(tcc.MMAP == 1, tcc.FUEL.kappa_fission[g], 0.0) for g in range(2)])
raw = (kappa * f * flux).sum(axis=0)
expected = raw * c.total_power / float(np.sum(raw * tcc.GRID.cell_volume))
static = (kappa * flux).sum(axis=0)
static *= c.total_power / float(np.sum(static * tcc.GRID.cell_volume))
power_edit = dict(x=x.ravel().tolist(), T=T.ravel().tolist(), q=np.asarray(qx).ravel().tolist(),
                  expected=expected.ravel().tolist(), static=static.ravel().tolist(),
                  max_relerr=float(np.max(np.abs(qx - expected)) / expected.max()),
                  shape_change=float(np.max(np.abs(static - qx)) / qx.max()))
R.save_json("slab.json", dict(provenance=PROV, runs=slab, power_edit=power_edit))

# ---------------------------------------------------------------- transients
tr = {}
with vv.Timer() as t:
    r = coupled_transient(tcp._ctx(p), t_end=2.0, dt=0.05, dt_thermal=0.25)
tr["hold"] = dict(times=r.times.tolist(), power=r.power.tolist(), peak_T=r.peak_temperature.tolist(),
                  mean_T=r.mean_temperature.tolist(), seconds=t.s,
                  max_power_dev=float(np.max(np.abs(r.power - 1.0))),
                  peak_T_ptp=float(np.ptp(r.peak_temperature)), mean_T_ptp=float(np.ptp(r.mean_temperature)))
print(f"  hold: max|P-1|={tr['hold']['max_power_dev']:.2e} {t.s:.1f}s", flush=True)
# zero-feedback coupled transient vs the plain transient
from garnet.transient import TransientSolver  # noqa: E402
from garnet.tri import TriGroupOperator  # noqa: E402
ctxi = tcp._ctx(p, feedback=inert)
pa = hpmr_drum_ramp(p, angle_from=180.0, angle_to=170.0, t_start=0.05, t_ramp=0.2, n_angles=5, refine=3)
with vv.Timer() as t:
    cpl = coupled_transient(ctxi, t_end=0.5, dt=0.05, problem_at=pa)
    plain = TransientSolver(p.grid, pa, p.kinetics, bc=p.bc, active=p.active, mask_bc=p.mask_bc,
                            mix_material=p.mix_material, mix_weight=p.mix_weight,
                            group_operator=TriGroupOperator, eig_solver=ctxi.solver_cls, precond_degree=1,
                            device="cpu").solve(t_end=0.5, dt=0.05, initial_steady=cpl.steady.neutronics,
                                                linsolve_kwargs={"check_every": 4})
tr["no_feedback"] = dict(times=cpl.times.tolist(), coupled=cpl.power.tolist(), plain=list(map(float, plain.power)),
                         max_rel_diff=float(np.max(np.abs(cpl.power - np.asarray(plain.power)) / np.asarray(plain.power))),
                         seconds=t.s)
print(f"  zero-feedback vs plain: {tr['no_feedback']['max_rel_diff']:.2e}", flush=True)
# drum withdrawal: feedback sign (light thermal mass), no feedback, real mass
p150 = tcp._problem(angle=150.0)
pa150 = hpmr_drum_ramp(p150, angle_from=150.0, angle_to=156.0, t_start=0.1, t_ramp=0.4, n_angles=7, refine=3)
n150 = len(p150.materials)
inert150 = ThermalFeedback(t_ref=np.full(n150, 800.0), doppler=np.zeros(n150))
for key, cx in (("light_feedback", tcp._light_thermal(tcp._ctx(p150))),
                ("light_no_feedback", tcp._light_thermal(tcp._ctx(p150, feedback=inert150))),
                ("real_mass", tcp._ctx(p150))):
    with vv.Timer() as t:
        rr = coupled_transient(cx, t_end=3.0, dt=0.05, dt_thermal=0.25, problem_at=pa150)
    tr[key] = dict(times=rr.times.tolist(), power=rr.power.tolist(), peak_T=rr.peak_temperature.tolist(),
                   mean_T=rr.mean_temperature.tolist(), seconds=t.s)
    print(f"  withdrawal {key}: P_end={rr.power[-1]:.4f} dTmean={rr.mean_temperature[-1] - rr.mean_temperature[0]:.3f} "
          f"{t.s:.1f}s", flush=True)
# thermal sub-stepping
pa154 = hpmr_drum_ramp(p150, angle_from=150.0, angle_to=154.0, t_start=0.1, t_ramp=0.4, n_angles=5, refine=3)
sub = []
for dtt in (0.05, 0.1, 0.25, 0.5):
    with vv.Timer() as t:
        rr = coupled_transient(tcp._ctx(p150), t_end=2.0, dt=0.05, dt_thermal=dtt, problem_at=pa154)
    sub.append(dict(dt_thermal=dtt, P_end=float(rr.power[-1]), meanT_end=float(rr.mean_temperature[-1]),
                    seconds=t.s))
tr["substep"] = sub
print("  substep:", [(s["dt_thermal"], round(s["P_end"], 6)) for s in sub], flush=True)
R.save_json("transients.json", dict(provenance=PROV, **tr))

# ------------------------------------------- exact identities (small cases)
from garnet.grid import Grid  # noqa: E402
from garnet.power import power_density  # noqa: E402
from garnet.thermal import ConductionSolver, ThermalMaterial  # noqa: E402
from tests.verification import test_power_density as tpd  # noqa: E402
from tests.verification import test_thermal_mixed_cells as ttm  # noqa: E402

ex = []


def add(name, value, ref, tol, kind="abs"):
    diff = abs(value - ref) if kind == "abs" else abs(value - ref) / abs(ref)
    ex.append(dict(name=name, value=float(value), ref=float(ref), diff=float(diff), tol=tol, kind=kind))


shp, mm, flx = tpd._problem()
g = Grid(shape=shp, size=(60.0, 50.0, 40.0))
qq = power_density(flx, tpd._mats(), mm, total_power=2.0e6, cell_volume=g.cell_volume)
add("power edit: $\\int q''' dV$ = rated power (2 MW)", np.sum(qq) * g.cell_volume, 2.0e6, 1e-12, "rel")
qa = power_density(flx, tpd._mats(), mm, total_power=1.0, cell_volume=3.0)
qb = power_density(1.37e5 * flx, tpd._mats(), mm, total_power=1.0, cell_volume=3.0)
add("power edit independent of flux scale (max rel.)", float(np.max(np.abs(qa - qb) / np.abs(qa).max())), 0.0, 1e-13)
fuel_a = ThermalMaterial(0.25, sink_coeff=0.02, sink_temperature=750.0)
s1 = ttm._one_cell([fuel_a, ThermalMaterial(0.9)], 0.5)
add("mixed cell, sink-free partner: $T = T_{\\rm sink}$ (K)", s1.solve(np.zeros((1, 1, 1))).temperature_numpy.item(),
    750.0, 1e-12, "rel")
a_m = ThermalMaterial(0.25, sink_coeff=0.02, sink_temperature=750.0)
b_m = ThermalMaterial(0.25, sink_coeff=0.06, sink_temperature=900.0)
w = 0.3
expct = ((1 - w) * 0.02 * 750.0 + w * 0.06 * 900.0) / ((1 - w) * 0.02 + w * 0.06)
s2 = ttm._one_cell([a_m, b_m], w)
add("two heat-pipe materials: $h$-weighted $T_{\\rm sink}$ (K)", s2.solve(np.zeros((1, 1, 1))).temperature_numpy.item(),
    expct, 1e-12, "rel")
r2 = s2.solve(np.full((1, 1, 1), 3.0))
add("same, $q=3$: sink power = source power (W)", r2.sink_watts, r2.source_watts, 1e-10, "rel")
gm = Grid(shape=(6, 1, 1), size=(6.0, 1.0, 1.0))
mats = [ThermalMaterial(0.3, sink_coeff=0.02, sink_temperature=700.0),
        ThermalMaterial(0.5, sink_coeff=0.05, sink_temperature=850.0), ThermalMaterial(0.9)]
cs = ConductionSolver(gm, mats, np.array([0, 0, 1, 1, 2, 2]).reshape(gm.shape),
                      mix_material=np.array([-1, 1, 2, -1, 0, -1]).reshape(gm.shape),
                      mix_weight=np.array([0.0, 0.4, 0.5, 0.0, 0.25, 0.0]).reshape(gm.shape), device="cpu")
rr = cs.solve(np.linspace(1.0, 2.0, 6).reshape(gm.shape))
add("mixed sinks in a conducting row: balance residual", rr.balance_residual, 0.0, 1e-10)
st = steady["Picard|False"]
add("HP-MR fixed point: thermal source = rated power (W)", st["source_W"], limits["total_power"], 1e-12, "rel")
add("HP-MR fixed point: energy-balance residual", st["balance_residual"], 0.0, 1e-10)
ks = [s["k"] for s in steady.values()]
add("HP-MR: Picard / relaxed / Anderson, cold / warm: spread in $k$", max(ks) - min(ks), 0.0, 2e-8)
add("HP-MR: zero feedback, coupled $k$ = isothermal $k$", limits["zero_feedback"]["k"],
    limits["zero_feedback"]["k_uncoupled"], 2e-8)
add("HP-MR: zero power, energy-balance residual", limits["zero_power"]["balance_residual"], 0.0, 1e-10)
add("HP-MR: zero power, $k$ = $k(T)$ uncoupled", limits["zero_power"]["k"], limits["zero_power"]["k_uncoupled"], 2e-8)
add("$G(T)$ is a pure function of $T$ (two calls, K)", limits["map_repeat_maxdiff"], 0.0, 0.0)
add("$G$ = thermal $\\circ$ neutronics (K)", limits["halves_compose_maxdiff"], 0.0, 0.0)
add("Doppler at $T_{\\rm ref}$ ($c_D = 0.05$): $|\\Delta k|$", fb["at_reference_dk"], 0.0, 2e-8)
add("slab: power edit with expansion vs independent edit (rel.)", power_edit["max_relerr"], 0.0, 1e-10)
R.save_json("exact.json", dict(provenance=PROV, identities=ex))
print("done")
