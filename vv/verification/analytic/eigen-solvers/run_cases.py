"""Cases behind the eigenvalue, Krylov, adjoint and SPN/SDPN-structure tests.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py     # ~10 min on one CPU core

Covers tests/verification/test_wielandt.py, test_solver_convergence.py,
test_preconditioner.py, test_linalg_krylov.py, test_adjoint.py,
test_sdpn_adjoint.py, test_perturbation.py, test_sdpn_symmetric.py,
test_spn_marshak.py, test_sdp1.py and test_sdpn_derivation.py.
Writes data/outer.json, data/inner.json, data/adjoint.json,
data/perturbation.json, data/structure.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import (CylindricalModel, DiffusionEigenSolver, Grid, Material, PWR_TWO_GROUP,  # noqa: E402
                    SDP1UEigenSolver, SDP2EigenSolver, SDP3EigenSolver, SP1EigenSolver,
                    SP3UEigenSolver, SP5EigenSolver, SP7EigenSolver, TransientSolver,
                    first_order_reactivity, k_infinite)
from garnet.backend import get_backend  # noqa: E402
from garnet.benchmarks import build_twigl  # noqa: E402
from garnet.benchmarks.biblis import build_biblis  # noqa: E402
from garnet.benchmarks.hpmr import _placeholder_materials  # noqa: E402
from garnet.benchmarks.iaea import build_iaea  # noqa: E402
from garnet.linalg import bicgstab, gmres, neumann_preconditioner, pcg  # noqa: E402
from garnet.operator import GroupOperator, SDPNGroupOperator  # noqa: E402
from garnet.solver import Fields, SDPNEigenSolver, SPNEigenSolver  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver, TriGrid  # noqa: E402
from tests.verification import test_linalg_krylov as tk  # noqa: E402
from tests.verification import test_perturbation as tp  # noqa: E402
from tests.verification import test_sdp1 as t1  # noqa: E402
from tests.verification import test_sdpn_adjoint as tsa  # noqa: E402
from tests.verification import test_sdpn_symmetric as tsy  # noqa: E402
from tests.verification import test_spn_marshak as tm  # noqa: E402
from tests.verification import test_wielandt as tw  # noqa: E402

R = vv.Report(__file__)
PROV = vv.provenance()


def log(*a):
    print(*a, flush=True)


def timed(fn):
    with vv.Timer() as t:
        r = fn()
    return r, t.s


def shape(r):
    phi = np.asarray(r.flux_numpy)
    return phi / np.linalg.norm(phi)


# ====================================================== 1. outer iteration
outer = dict(runs=[], histories={})


def rec(case, label, r, sec, ref=None, keep_history=None):
    d = dict(case=case, label=label, k=float(r.k_eff), converged=bool(r.converged),
             outers=int(r.outer_iterations), inners=int(r.inner_iterations),
             multigroup=int(getattr(r, "multigroup_iterations", 0)), seconds=sec)
    if ref is not None:
        d["dk"] = abs(float(r.k_eff) - float(ref.k_eff))
        d["dshape"] = float(np.max(np.abs(shape(r) - shape(ref))))
    outer["runs"].append(d)
    if keep_history:
        outer["histories"][keep_history] = dict(
            k=[float(x) for x in r.k_history], source=[float(x) for x in r.source_error_history],
            k_final=float(r.k_eff))
    log(f"  {case:34s} {label:28s} k={r.k_eff:.10f} outers={r.outer_iterations:5d} "
        f"mg={d['multigroup']:5d} {sec:6.1f}s dk={d.get('dk', 0):.1e}")
    return r


T = tw.TIGHT
p = build_iaea(1)


def iaea_solver(cls):
    return cls(p.grid, p.materials, p.material_map, bc=p.bc, active=p.active, mask_bc=p.mask_bc,
               device="cpu")


s = iaea_solver(DiffusionEigenSolver)
for adj in (False, True):
    tag = "adjoint" if adj else "forward"
    plain = rec(f"IAEA-3D diffusion, {tag}", "power + Anderson", *timed(lambda: s.solve(adjoint=adj, **T)),
                keep_history=f"iaea_{tag}_plain")
    for mode in ("fixed", "adaptive"):
        rec(f"IAEA-3D diffusion, {tag}", f"Wielandt 0.1, {mode}",
            *timed(lambda: s.solve(adjoint=adj, wielandt_shift=0.1, wielandt_mode=mode, **T)), ref=plain,
            keep_history=f"iaea_{tag}_{mode}")
for cls, nm in ((SP3UEigenSolver, "SP$_3$"), (SP5EigenSolver, "SP$_5$"), (SDP3EigenSolver, "SDP$_3$")):
    s = iaea_solver(cls)
    plain = rec(f"IAEA-3D {nm}", "power + Anderson", *timed(lambda: s.solve(**T)))
    rec(f"IAEA-3D {nm}", "Wielandt 0.1, fixed", *timed(lambda: s.solve(wielandt_shift=0.1, **T)), ref=plain)
    if cls is SDP3EigenSolver:
        rec(f"IAEA-3D {nm}", "adjoint, Wielandt 0.1", *timed(lambda: s.solve(adjoint=True, wielandt_shift=0.1,
                                                                          **T)), ref=plain)
grid, mats, mmap = tw._upscatter_core()
s = DiffusionEigenSolver(grid, mats, mmap, bc="vacuum", device="cpu")
ref = rec("3-group upscatter core", "power + Anderson, tight", *timed(lambda: s.solve(**T)),
          keep_history="up_plain_tight")
rec("3-group upscatter core", "power + Anderson, default tol", *timed(lambda: s.solve()), ref=ref,
    keep_history="up_plain_default")
for mode in ("fixed", "adaptive"):
    rec("3-group upscatter core", f"Wielandt 0.3 {mode}, default tol",
        *timed(lambda: s.solve(wielandt_shift=0.3, wielandt_mode=mode)), ref=ref,
        keep_history=f"up_{mode}_default")
    rec("3-group upscatter core", f"Wielandt 0.3 {mode}, tight",
        *timed(lambda: s.solve(wielandt_shift=0.3, wielandt_mode=mode, **T)), ref=ref)
g = TriGrid(shape=(8, 8, 2, 6), side=5.0, height=40.0)
mm = np.ones(g.shape, dtype=int)
mm[2:6, 2:6, :, 1:5] = 0
st = TriDiffusionEigenSolver(g, [tw.FUEL, tw.MODERATOR], mm, bc="vacuum", device="cpu")
for adj in (False, True):
    tag = "adjoint" if adj else "forward"
    plain = rec(f"upscatter, tri prisms, {tag}", "power + Anderson", *timed(lambda: st.solve(adjoint=adj, **T)))
    rec(f"upscatter, tri prisms, {tag}", "Wielandt 0.3, fixed",
        *timed(lambda: st.solve(adjoint=adj, wielandt_shift=0.3, **T)), ref=plain)
mat = Material(diffusion=[1.3], sigma_a=[0.030], nu_sigma_f=[0.035])


def cyl(**kw):
    return (CylindricalModel(radius=80.0, height=160.0, cells=(10, 20)).fill(mat)
            .set_boundary(r=("reflective", "zero-flux"), z="zero-flux").steady(device="cpu", **T, **kw))


plain = rec("r-z cylinder", "power + Anderson", *timed(cyl))
rec("r-z cylinder", "Wielandt 0.2, fixed", *timed(lambda: cyl(wielandt_shift=0.2)), ref=plain)
# Anderson depth
g = Grid(shape=(24, 24, 24), size=(100.0, 100.0, 100.0))
sd = DiffusionEigenSolver(g, PWR_TWO_GROUP, bc="vacuum", device="cpu")
tol = dict(tol_k=1e-9, tol_source=1e-8)
plain = rec("bare $24^3$ box, vacuum", "power (Anderson depth 1)",
            *timed(lambda: sd.solve(anderson_depth=1, **tol)), keep_history="box_depth1")
for depth in (2, 4, 8):
    rec("bare $24^3$ box, vacuum", f"Anderson depth {depth}", *timed(lambda: sd.solve(anderson_depth=depth, **tol)),
        ref=plain, keep_history=f"box_depth{depth}")
# SDP3 BIBLIS inner solver. FEMFFUSION's cross sections, named explicitly: the
# stored run (eedab93) predates the 2026-12-04 switch of the default to the
# published specification (material-1 Sigma_a2 0.0750580), so a rerun with the
# default would not reproduce its k.
pb = build_biblis(2, xs="femffusion")


def sdp3(**kw):
    return SDP3EigenSolver(pb.grid, pb.materials, pb.material_map, bc=pb.bc, active=pb.active,
                           mask_bc=pb.mask_bc, device="cpu", **kw)


ref = rec("BIBLIS SDP$_3$ (non-symmetric, FEMFFUSION data)", "GMRES, tight", *timed(lambda: sdp3(linear_solver="gmres").solve(
    tol_k=1e-9, tol_source=1e-8)))
rec("BIBLIS SDP$_3$ (non-symmetric, FEMFFUSION data)", "default (GMRES)", *timed(lambda: sdp3().solve(max_outer=200)), ref=ref)
rec("BIBLIS SDP$_3$ (non-symmetric, FEMFFUSION data)", "BiCGStab", *timed(lambda: sdp3(linear_solver="bicgstab").solve(
    max_outer=200)), ref=ref)
# error-bound stopping
g = Grid((60, 60, 1), (400.0, 400.0, 1.0))
s = DiffusionEigenSolver(g, PWR_TWO_GROUP, bc=("vacuum", "vacuum", "reflective"), device="cpu")
r_ref = s.solve(tol_k=1e-12, tol_source=1e-10, inner_rtol_floor=1e-13)
r_def, sec = timed(lambda: s.solve(anderson_depth=1))
outer["stop_on_error"] = dict(shape_error=float(np.linalg.norm(shape(r_def) - shape(r_ref))),
                              outers=r_def.outer_iterations, tol_source=1e-6, seconds=sec)
log("stop on error", outer["stop_on_error"])
R.save_json("outer.json", dict(provenance=PROV, **outer))

# ===================================================== 2. inner (Krylov) solvers
inner = dict(polyn=[], polyn_eigen=[], krylov=[], tol_sweep=[], sp7=[], eigen_cyl=[], transient={})
xp = get_backend("cpu")
GRID = Grid(shape=(32, 32, 32), size=(120.0, 120.0, 120.0))
f = Fields(xp, GRID, PWR_TWO_GROUP, None, np.float64)
op = GroupOperator(xp, GRID, f.diffusion[0], f.removal[0])
b = xp.ones(GRID.shape)
x0 = xp.zeros(GRID.shape)
(xj, itj), secj = timed(lambda: pcg(op.apply, b, x0, op.inv_diag, xp, rtol=1e-10))
inner["polyn"].append(dict(degree=0, iterations=itj, seconds=secj, dx=0.0))
for deg in (1, 2, 3, 4):
    M = neumann_preconditioner(op.apply, op.inv_diag, deg)
    (xq, it), sec = timed(lambda: pcg(op.apply, b, x0, op.inv_diag, xp, rtol=1e-10, precond=M))
    inner["polyn"].append(dict(degree=deg, iterations=it, seconds=sec,
                               dx=float(np.max(np.abs(xq - xj)) / np.max(np.abs(xj)))))
log("polyn", inner["polyn"])
for deg in (0, 1, 2, 3):
    r, sec = timed(lambda: DiffusionEigenSolver(GRID, PWR_TWO_GROUP, device="cpu", precond_degree=deg).solve(
        tol_k=1e-9, tol_source=1e-8))
    inner["polyn_eigen"].append(dict(degree=deg, k=r.k_eff, outers=r.outer_iterations,
                                     inners=r.inner_iterations, seconds=sec))
log("polyn eigen", inner["polyn_eigen"])
# SP7 damping
fuel = Material(name="f", diffusion=[1.4730, 0.3294], sigma_a=[0.0096, 0.0764], nu_sigma_f=[0.0067, 0.1241],
                sigma_s=[[0.0, 0.0161], [0, 0]], chi=[1.0, 0.0])
op7 = SP7EigenSolver(Grid((20, 20, 1), (40.0, 40.0, 1.0)), fuel, bc="vacuum", device="cpu").ops[1]
b7 = np.random.default_rng(1).standard_normal(op7.inv_diag.shape)
z7 = np.zeros_like(b7)
inner["sp7"].append(dict(label="Jacobi", iterations=pcg(op7.apply, b7, z7, op7.inv_diag, np, rtol=1e-8)[1]))
for degree in (1, 2, 3):
    for d in (None, "auto"):
        try:
            it = pcg(op7.apply, b7, z7, op7.inv_diag, np, rtol=1e-8, maxiter=2000,
                     precond=neumann_preconditioner(op7.apply, op7.inv_diag, degree, damping=d))[1]
        except RuntimeError:
            it = None
        inner["sp7"].append(dict(label=f"Neumann {degree}, damping {'auto' if d else 'none'}", iterations=it))
log("sp7", inner["sp7"])
# Krylov comparisons
opk, bk = tk._spd_stencil_system()
xcg, itcg = pcg(opk.apply, bk, np.zeros_like(bk), opk.inv_diag, np, rtol=1e-10)
inner["krylov"].append(dict(system="SPD stencil $12^3$", solver="CG", iterations=itcg, err=0.0))
for nm, sol in (("GMRES", gmres), ("BiCGStab", bicgstab)):
    x, it = sol(opk.apply, bk, np.zeros_like(bk), opk.inv_diag, np, rtol=1e-10)
    inner["krylov"].append(dict(system="SPD stencil $12^3$", solver=nm, iterations=it,
                                err=float(np.linalg.norm(x - xcg) / np.linalg.norm(xcg))))
    Mn = neumann_preconditioner(opk.apply, opk.inv_diag, 2)
    x, it = sol(opk.apply, bk, np.zeros_like(bk), opk.inv_diag, np, rtol=1e-10, precond=Mn)
    inner["krylov"].append(dict(system="SPD stencil $12^3$", solver=nm + " + Neumann 2", iterations=it,
                                err=float(np.linalg.norm(x - xcg) / np.linalg.norm(xcg))))
A, bn = tk._nonsymmetric_system()
idg = 1.0 / np.diag(A)
for nm, sol, kw in (("GMRES", gmres, {}), ("GMRES restart 5", gmres, dict(restart=5)),
                    ("BiCGStab", bicgstab, {})):
    x, it = sol(lambda v: A @ v, bn, np.zeros_like(bn), idg, np, rtol=1e-12, **kw)
    inner["krylov"].append(dict(system="random non-symmetric, $n=200$", solver=nm, iterations=it,
                                err=float(np.linalg.norm(A @ x - bn) / np.linalg.norm(bn))))
A, bc_ = tk._convection_dominated_system()
idg = 1.0 / np.diag(A)
try:
    pcg(lambda u: A @ u, bc_, np.zeros_like(bc_), idg, np, rtol=1e-10, maxiter=2000)
    cg_ok = True
except RuntimeError:
    cg_ok = False
inner["krylov"].append(dict(system="convection, Péclet 40, $n=64$", solver="CG", iterations=None,
                            err=None, note="diverges" if not cg_ok else "converged"))
for nm, sol, kw in (("BiCGStab", bicgstab, {}), ("GMRES full memory", gmres, dict(restart=len(bc_)))):
    x, it = sol(lambda u: A @ u, bc_, np.zeros_like(bc_), idg, np, rtol=1e-10, **kw)
    inner["krylov"].append(dict(system="convection, Péclet 40, $n=64$", solver=nm, iterations=it,
                                err=float(np.linalg.norm(A @ x - bc_) / np.linalg.norm(bc_))))
log("krylov", inner["krylov"])
# iterations against tolerance
for sysname, (Aop, bb, idd) in (
        ("SPD stencil", (opk.apply, bk, opk.inv_diag)),
        ("random non-symmetric", (lambda v, A_=tk._nonsymmetric_system()[0]: A_ @ v, tk._nonsymmetric_system()[1],
                                  1.0 / np.diag(tk._nonsymmetric_system()[0])))):
    for nm, sol in (("CG", pcg), ("GMRES", gmres), ("BiCGStab", bicgstab)):
        if nm == "CG" and sysname != "SPD stencil":
            continue
        for rt in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
            it = sol(Aop, bb, np.zeros_like(bb), idd, np, rtol=rt)[1]
            inner["tol_sweep"].append(dict(system=sysname, solver=nm, rtol=rt, iterations=it))
# eigen solver with each Krylov (r-z core)
fuelc = Material(diffusion=[1.3, 0.4], sigma_a=[0.011, 0.12], nu_sigma_f=[0.008, 0.17],
                 sigma_s=[[0.0, 0.025], [0.0, 0.0]])
reflc = Material(diffusion=[1.1, 0.35], sigma_a=[0.002, 0.03], nu_sigma_f=[0.0, 0.0],
                 sigma_s=[[0.0, 0.028], [0.0, 0.0]])
gc = Grid(shape=(16, 1, 20), size=(80.0, 1.0, 100.0), geometry="cylindrical")
mmc = np.zeros(gc.shape, dtype=np.int64)
mmc[10:] = 1
bcc = (("reflective", "zero-flux"), "reflective", "zero-flux")
for nm in ("cg", "gmres", "bicgstab"):
    r, sec = timed(lambda: DiffusionEigenSolver(gc, [fuelc, reflc], mmc, bc=bcc, device="cpu", precond_degree=2,
                                                linear_solver=nm).solve(tol_k=1e-9, tol_source=1e-8))
    inner["eigen_cyl"].append(dict(solver=nm, k=r.k_eff, outers=r.outer_iterations, inners=r.inner_iterations,
                                   seconds=sec))
log("eigen cyl", inner["eigen_cyl"])
prob = build_twigl(perturbation="step", refine=1)
pw = {}
for nm in ("cg", "gmres", "bicgstab"):
    s = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc, device="cpu", linear_solver=nm)
    res, sec = timed(lambda: s.solve(t_end=0.1, dt=5e-3))
    pw[nm] = np.asarray(res.power)
    inner["transient"][nm] = dict(seconds=sec, power=pw[nm].tolist(), times=np.asarray(res.times).tolist()
                                  if hasattr(res, "times") else None)
for nm in ("gmres", "bicgstab"):
    inner["transient"][nm]["max_rel_diff"] = float(np.max(np.abs(pw[nm] / pw["cg"] - 1)))
log("transient", {k: v.get("max_rel_diff") for k, v in inner["transient"].items()})
R.save_json("inner.json", dict(provenance=PROV, **inner))

# ============================================================== 3. adjoint
adj = dict(diffusion={}, dense=[], rz={})
GA = Grid(shape=(24, 24, 24), size=(80.0, 80.0, 80.0))
TA = dict(tol_k=1e-10, tol_source=1e-9)
fw = DiffusionEigenSolver(GA, PWR_TWO_GROUP, device="cpu").solve(**TA)
ad = DiffusionEigenSolver(GA, PWR_TWO_GROUP, device="cpu").solve(adjoint=True, **TA)
phi, star = fw.flux_numpy, ad.flux_numpy
adj["diffusion"] = dict(k_forward=fw.k_eff, k_adjoint=ad.k_eff, fwd_fast_over_thermal=float(phi[0].mean() /
                                                                                            phi[1].mean()),
                        adj_fast_over_thermal=float(star[0].mean() / star[1].mean()))
for name, cls, bc, kw in tsa.CASES:
    s = cls(tsa.GRID, [tsa.WATER, tsa.FUEL], material_map=tsa.MAP, bc=bc, device="cpu", **kw)
    with vv.Timer() as t:
        k_ref, imp = tsa._dense_reference(s)
        f_ = s.solve(**tsa.TIGHT)
        a_ = s.solve(adjoint=True, **tsa.TIGHT)
    err = float(np.abs(tsa._normalized(a_.flux_numpy) - tsa._normalized(imp)).max())
    adj["dense"].append(dict(case=name, k_dense=k_ref, k_forward=f_.k_eff, k_adjoint=a_.k_eff,
                             rel_fwd=abs(f_.k_eff / k_ref - 1), rel_adj=abs(a_.k_eff / k_ref - 1),
                             importance_err=err, seconds=t.s))
    log("dense", name, adj["dense"][-1]["rel_adj"], err)
grid = Grid(shape=(16, 1, 12), size=(60.0, 60.0, 80.0), geometry="cylindrical")
mmap = np.zeros(grid.shape, dtype=int)
mmap[:5] = 1
mats = [PWR_TWO_GROUP, tp._poison(PWR_TWO_GROUP, [0.0, 2e-3])]
a_sym = DiffusionEigenSolver(grid, mats, material_map=mmap, device="cpu").solve(adjoint=True, **TA)
a_div = DiffusionEigenSolver(grid, mats, material_map=mmap, device="cpu", symmetric_operator=False,
                             linear_solver="gmres").solve(adjoint=True, **TA)
ratio = a_div.flux_numpy / (grid.cylindrical_metrics()[0] * a_sym.flux_numpy)
adj["rz"] = dict(dk_rel=abs(a_div.k_eff / a_sym.k_eff - 1), ratio_spread=float(np.ptp(ratio) /
                                                                               np.abs(ratio).mean()))
log("rz", adj["rz"])
R.save_json("adjoint.json", dict(provenance=PROV, **adj))

# ========================================================= 4. perturbation
pert = dict(cartesian=[], rz=[], tri={})
TP = tp.TIGHT
ref = DiffusionEigenSolver(tp.GRID, PWR_TWO_GROUP, device="cpu")
fw = ref.solve(**TP)
ad = ref.solve(adjoint=True, **TP)
for eps in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
    ps = DiffusionEigenSolver(tp.GRID, tp._poison(PWR_TWO_GROUP, [0.0, eps]), device="cpu")
    ex = 1.0 / fw.k_eff - 1.0 / ps.solve(**TP).k_eff
    pt = first_order_reactivity(ref, fw, ad, ps)
    pert["cartesian"].append(dict(eps=eps, exact=ex, pt=pt))
log("pert cart", pert["cartesian"])
grid = Grid(shape=(20, 1, 20), size=(80.0, 80.0, 80.0), geometry="cylindrical")
inner_m = np.zeros(grid.shape, dtype=int)
inner_m[:6] = 1
ref = DiffusionEigenSolver(grid, [PWR_TWO_GROUP, PWR_TWO_GROUP], material_map=inner_m, device="cpu")
fw = ref.solve(**TP)
ad = ref.solve(adjoint=True, **TP)
pert["rz_zero"] = float(abs(first_order_reactivity(ref, fw, ad, ref)))
for eps in (1e-5, 1e-4, 1e-3, 1e-2):
    ps = DiffusionEigenSolver(grid, [PWR_TWO_GROUP, tp._poison(PWR_TWO_GROUP, [0.0, eps])], material_map=inner_m,
                              device="cpu")
    ex = 1.0 / fw.k_eff - 1.0 / ps.solve(**TP).k_eff
    pert["rz"].append(dict(eps=eps, exact=ex, pt=first_order_reactivity(ref, fw, ad, ps)))
log("pert rz", pert["rz"])
base = _placeholder_materials()
ref = tp._tri_hpmr(90.0)
fw = ref.solve(**TP)
ad = ref.solve(adjoint=True, **TP)
ps = tp._tri_hpmr(90.0, materials=[base[0], tp._poison(base[1], [0.0, 1e-3])] + base[2:])
ex = 1.0 / fw.k_eff - 1.0 / ps.solve(**TP).k_eff
pert["tri"]["weak"] = dict(exact=ex, pt=first_order_reactivity(ref, fw, ad, ps))
ref = tp._tri_hpmr(180.0)
fw = ref.solve(**TP)
ad = ref.solve(adjoint=True, **TP)
ps = tp._tri_hpmr(0.0)
ex = 1.0 / fw.k_eff - 1.0 / ps.solve(**TP).k_eff
pert["tri"]["drum"] = dict(exact=ex, pt=first_order_reactivity(ref, fw, ad, ps))
log("pert tri", pert["tri"])
R.save_json("perturbation.json", dict(provenance=PROV, **pert))

# ============================================= 5. SPN / SDPN operator structure
st_ = dict(identities=[], ladder=[])


def add(name, value, ref, tol, kind="k"):
    st_["identities"].append(dict(name=name, value=float(value), ref=float(ref),
                                  diff=abs(float(value) - float(ref)), tol=tol, kind=kind))
    log(f"  {name[:70]:70s} {abs(value - ref):.2e} / {tol:.0e}")


gS = Grid(shape=(6, 5, 1), size=(7.0, 6.0, 1.0))
D1, stt, rem = tsy._rand_fields(gS.shape)
bcS = (("reflective", "vacuum"), ("zero-flux", "vacuum"), "reflective")
for order in (1, 2):
    plain = SDPNGroupOperator(np, gS, D1, stt, rem, order=order, bc=bcS)
    sym = SDPNGroupOperator(np, gS, D1, stt, rem, order=order, bc=bcS, symmetrize=True)
    add(f"SDP{order} symmetrized block: $|\\langle v,Au\\rangle-\\langle u,Av\\rangle|$",
        abs(tsy._self_adjointness(sym, order + 1, gS.shape)), 0.0, 1e-10, kind="op")
    st_["identities"][-1]["plain_skew"] = abs(tsy._self_adjointness(plain, order + 1, gS.shape))
TT = tsy.TIGHT
gB, matsB, mmB, bcB = tsy._bl_problem()
for cls, nm in ((SDP2EigenSolver, "SDP$_2$"), (SDP3EigenSolver, "SDP$_3$")):
    ka = cls(gB, matsB, material_map=mmB, bc=bcB, device="cpu").solve(**TT).k_eff
    kp = cls(gB, matsB, material_map=mmB, bc=bcB, device="cpu", symmetrize=False,
             linear_solver="bicgstab").solve(**TT).k_eff
    add(f"{nm}: auto path = plain BiCGStab path", ka, kp, 2e-8)
gB, matsB, mmB, _ = tsy._bl_problem(30)
bcz = (("reflective", "zero-flux"), ("reflective", "zero-flux"), "reflective")
kp = SDP3EigenSolver(gB, matsB, material_map=mmB, bc=bcz, device="cpu", symmetrize=False).solve(**TT).k_eff
ks = SDP3EigenSolver(gB, matsB, material_map=mmB, bc=bcz, device="cpu", symmetrize=True).solve(**TT).k_eff
add("SDP$_3$ congruence + CG = plain (zero-flux faces)", ks, kp, 2e-8)
gm, mm_, bcm = tm._slab()
ku = SP3UEigenSolver(gm, [tm.WATER, tm.FUEL], material_map=mm_, bc=bcm, device="cpu").solve(
    **tm.TIGHT).k_eff
kpm = SP3UEigenSolver(gm, [tm.WATER, tm.FUEL], material_map=mm_, bc=bcm, device="cpu",
                      marshak_vacuum=False).solve(**tm.TIGHT).k_eff
st_["per_moment_robin_pcm"] = (kpm - ku) * 1e5
for cls, kw, nm in ((SP5EigenSolver, {"marshak_vacuum": True}, "SP$_5$"),
                    (SDP2EigenSolver, {"marshak_vacuum": True}, "SDP$_2$"), (SP3UEigenSolver, {}, "SP$_3$")):
    for ob in ("reflective", "vacuum"):
        small, mm_s, bc_s, big, mm_b, bc_b, active = tm._embedded(outer_bc=ob)
        kb = cls(small, [tm.WATER, tm.FUEL], mm_s, bc=bc_s, device="cpu", **kw).solve(**tm.TIGHT).k_eff
        km = cls(big, [tm.WATER, tm.FUEL], mm_b, bc=bc_b, active=active, mask_bc="vacuum", device="cpu",
                 **kw).solve(**tm.TIGHT).k_eff
        add(f"{nm} Marshak on mask faces = bare box ({ob} outer)", km, kb, 1e-8)
gh, mh, mmh = t1._hetero_slab()
gh4, mh4, mmh4 = t1._hetero_slab(cells_per_cm=4)
for bcx in ("zero-flux", "vacuum"):
    add(f"SP$_1$ = diffusion ({bcx})",
        SP1EigenSolver(gh4, mh4, material_map=mmh4, bc=bcx, device="cpu").solve(**t1.TIGHT).k_eff,
        DiffusionEigenSolver(gh4, mh4, material_map=mmh4, bc=bcx, device="cpu").solve(**t1.TIGHT).k_eff, 1e-8)
add("SP$_1$ Marshak = diffusion Robin vacuum",
    SP1EigenSolver(gh4, mh4, material_map=mmh4, bc="vacuum", marshak_vacuum=True, device="cpu").solve(
        **t1.TIGHT).k_eff,
    DiffusionEigenSolver(gh4, mh4, material_map=mmh4, bc="vacuum", device="cpu").solve(**t1.TIGHT).k_eff, 1e-8)
g8 = Grid(shape=(6, 6, 6), size=(90.0, 90.0, 90.0))
for cls, nm in ((SDP1UEigenSolver, "SDP$_1$"), (SDP2EigenSolver, "SDP$_2$"), (SDP3EigenSolver, "SDP$_3$"),
                (SP5EigenSolver, "SP$_5$"), (SP7EigenSolver, "SP$_7$")):
    add(f"{nm} reflective: $k = k_\\infty$", cls(g8, PWR_TWO_GROUP, bc="reflective", device="cpu").solve(
        **t1.TIGHT).k_eff, k_infinite(PWR_TWO_GROUP), 1e-6)
import scipy.linalg as sla  # noqa: E402
fuel1 = Material(name="fuel", diffusion=[1.0], sigma_a=[0.1], nu_sigma_f=[0.13], sigma_s=[[0.0]], chi=[1.0])
g12 = Grid(shape=(12, 1, 1), size=(20.0, 1.0, 1.0))
for base_, fam in ((SDPNEigenSolver, "SDP"), (SPNEigenSolver, "SP")):
    for order in (1, 2, 3):
        S = type("S", (base_,), {"_order": order})
        solv = S(g12, fuel1, bc="zero-flux", device="cpu")
        M = order + 1
        op_ = solv.ops[0]
        N = M * 12
        A = np.empty((N, N))
        for c in range(N):
            e_ = np.zeros(N)
            e_[c] = 1.0
            A[:, c] = np.asarray(op_.apply(e_.reshape(M, 12, 1, 1))).reshape(N)
        sw, pw_ = np.array(op_.src_weights), np.array(op_.phi0_weights)
        F = np.zeros((N, N))
        for cell in range(12):
            for i in range(M):
                for j in range(M):
                    F[i * 12 + cell, j * 12 + cell] = sw[i] * 0.13 * pw_[j]
        w = sla.eig(np.linalg.solve(A, F), right=False)
        w = w[np.abs(w.imag) < 1e-9].real
        lab = f"{fam}$_{{{2 * order + 1}}}$" if fam == "SP" else f"SDP$_{order}$"
        add(f"{lab} power iteration = dense generalized eigensolve",
            solv.solve(tol_k=1e-11, tol_source=1e-10).k_eff, float(np.max(w[w > 0])), 1e-6)
# angular ladder on the heterogeneous BWR slab (Rahnema & Nichita)
for cls, nm in ((DiffusionEigenSolver, "diffusion"), (SP3UEigenSolver, "SP$_3$"), (SDP1UEigenSolver, "SDP$_1$"),
                (SP5EigenSolver, "SP$_5$"), (SDP2EigenSolver, "SDP$_2$"), (SP7EigenSolver, "SP$_7$"),
                (SDP3EigenSolver, "SDP$_3$")):
    r, sec = timed(lambda: cls(gh, mh, material_map=mmh, bc="reflective", device="cpu").solve(**t1.TIGHT))
    st_["ladder"].append(dict(method=nm, k=r.k_eff, outers=r.outer_iterations, seconds=sec))
log("ladder", st_["ladder"])
R.save_json("structure.json", dict(provenance=PROV, **st_))
log("done")
