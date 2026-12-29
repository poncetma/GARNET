"""Cases behind the S_N transport verification tests, with numbers recorded.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py     # ~10 min on one CPU core

numba is optional; without it the spherical S_N sweeps are pure Python and
this takes much longer. Covers tests/verification/test_sn.py, test_sn_dsa.py,
test_sphere_sn.py, test_tri_sn.py, test_tri_sn_prism_scb.py,
test_tri_sn_adjoint.py, test_hybrid_sn.py and test_hybrid_tri_sn.py.
Writes data/sphere.json, data/axial_scb.json, data/inplane.json,
data/invariants.json, data/physics.json, data/acceleration.json,
data/adjoint.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import (DiffusionEigenSolver, Grid, HybridSNDiffusionSolver, Material,  # noqa: E402
                    SNTransportSolver, SP3UEigenSolver, k_infinite, quadrature_2d)
from garnet.benchmarks.sood import PROBLEMS, sood_material  # noqa: E402
from garnet.hybrid_tri_sn import HybridTriSNDiffusionSolver  # noqa: E402
from garnet.sphere_sn import SphereSNSolver  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver, TriGrid  # noqa: E402
from garnet.tri_sn import TriSNTransportSolver, sn_effective_kinetics  # noqa: E402
from tests.verification import test_hybrid_sn as th  # noqa: E402
from tests.verification import test_hybrid_tri_sn as tht  # noqa: E402
from tests.verification import test_sn_dsa as tdsa  # noqa: E402
from tests.verification import test_tri_sn_adjoint as tadj  # noqa: E402

R = vv.Report(__file__)
PROV = vv.provenance()
try:
    import numba  # noqa: F401
    PROV["numba"] = numba.__version__
except ImportError:
    PROV["numba"] = None


def log(*a):
    print(*a, flush=True)


# ===================================================== 1. spherical S_N, LA-13511
def sphere_k(number, n_mu, shells, order=None, alpha_zero=False):
    p = PROBLEMS[number]
    m = sood_material(p.material, p.order if order is None else order)
    s = SphereSNSolver(np.linspace(0.0, p.rc, shells + 1)[1:], m, n_mu=n_mu)
    if alpha_zero:
        s.alpha[:] = 0.0
    with vv.Timer() as t:
        r = s.solve()
    assert r.converged
    return r.k_eff, s, r, t.s


sph = dict(problems=[], shell_ladder=[], controls=[])
for num in (14, 24, 41, 43, 55):
    p = PROBLEMS[num]
    row = dict(number=num, material=p.material, order=p.order, rc=p.rc, groups=None, k={}, seconds={})
    for n_mu in (32, 64, 128):
        k, s, r, sec = sphere_k(num, n_mu, 400)
        row["k"][n_mu] = k
        row["seconds"][n_mu] = sec
        row["groups"] = int(np.asarray(r.flux).shape[0])
    row["extrapolated"] = row["k"][128] + (row["k"][128] - row["k"][64]) / 3.0
    sph["problems"].append(row)
    log("sphere", num, {n: f"{(k - 1) * 1e5:+.3f}" for n, k in row["k"].items()},
        f"ext {(row['extrapolated'] - 1) * 1e5:+.3f} pcm")
for shells in (25, 50, 100, 200, 400, 800):
    k, _, _, sec = sphere_k(14, 128, shells)
    sph["shell_ladder"].append(dict(shells=shells, h=PROBLEMS[14].rc / shells, k=k, seconds=sec))
k, s, r, _ = sphere_k(14, 128, 800)
p14 = PROBLEMS[14]
rc = np.concatenate(([0.0], s.radii))
mid = 0.5 * (rc[:-1] + rc[1:])
f = np.asarray(r.flux)[0]
centre = np.polyval(np.polyfit(mid[:6], f[:6], 2), 0.0)
surface = np.polyval(np.polyfit(mid[-6:], f[-6:], 2), p14.rc)
got = [np.interp(x * p14.rc, mid, f) if x < 1.0 else surface for x in p14.flux_positions]
sph["flux14"] = dict(positions=list(p14.flux_positions), reference=list(p14.flux[0]),
                     garnet=(np.array(got) / centre).tolist(),
                     profile_r=mid.tolist(), profile=(f / centre).tolist())
for label, kw in (("angular redistribution dropped ($\\alpha=0$), problem 14",
                   dict(number=14, n_mu=64, shells=200, alpha_zero=True)),
                  ("P$_1$ moment dropped, problem 43", dict(number=43, n_mu=64, shells=200, order=0)),
                  ("S$_8$ instead of S$_{64}$, problem 14", dict(number=14, n_mu=8, shells=200))):
    k, _, _, sec = sphere_k(**kw)
    sph["controls"].append(dict(label=label, k=k, seconds=sec))
    log("control", label, f"{(k - 1) * 1e5:+.1f} pcm")
R.save_json("sphere.json", dict(provenance=PROV, **sph))


# ============================================ 2. corner balance in z (prism SCB)
def slab_z(nz, axial_corners=2, number=2):
    p = PROBLEMS[number]
    grid = TriGrid(shape=(2, 2, 2, nz), side=1.0, height=2.0 * p.rc)
    with vv.Timer() as t:
        k = TriSNTransportSolver(grid, [sood_material(p.material, p.order)], n_polar=32,
                                 n_azi=8 if p.order > 1 else 4, bc=("periodic", "vacuum"),
                                 scheme="scb", engine="lu", device="cpu", scattering_order=p.order,
                                 axial_corners=axial_corners).solve(tol_k=1e-11, tol_source=1e-10).k_eff
    return k, t.s


ax = []
for corners in (2, 1):
    rows = []
    for nz in (25, 50, 100, 200):
        k, sec = slab_z(nz, corners)
        rows.append(dict(nz=nz, dz=2 * PROBLEMS[2].rc / nz, k=k, seconds=sec))
        log("slab z", corners, nz, f"{(k - 1) * 1e5:+.2f}", f"{sec:.1f}s")
    ax.append(dict(axial_corners=corners, rows=rows))
R.save_json("axial_scb.json", dict(provenance=PROV, problem=2, rc=PROBLEMS[2].rc, quadrature="S64 x 4 az",
                                   ladders=ax))

# ============================================ 3. in-plane step vs SCB, tri S_N
SMOOTH = Material(diffusion=[1.0], sigma_a=[0.05], nu_sigma_f=[0.07], sigma_s=[[0.0]], name="smooth")


def tile_k(scheme, nrc):
    g = TriGrid(shape=(nrc, nrc, 2), side=12.0 / nrc)
    with vv.Timer() as t:
        k = TriSNTransportSolver(g, SMOOTH, n_polar=2, n_azi=8, bc="vacuum", scheme=scheme).solve(
            tol_k=1e-10, tol_source=1e-9).k_eff
    return k, t.s


k_ref, sec_ref = tile_k("scb", 96)
log("tile ref", k_ref, sec_ref)
inpl = dict(reference=dict(scheme="scb", nrc=96, k=k_ref, seconds=sec_ref), rows=[])
for scheme in ("step", "scb"):
    for nrc in (4, 8, 16, 32, 48):
        k, sec = tile_k(scheme, nrc)
        inpl["rows"].append(dict(scheme=scheme, nrc=nrc, h=12.0 / nrc, k=k, seconds=sec))
        log("tile", scheme, nrc, f"{(k - k_ref) * 1e5:+.2f}")
R.save_json("inplane.json", dict(provenance=PROV, tile_cm=12.0, quadrature="2 polar x 8 az", **inpl))

# ============================================================ 4. invariants
inv = []


def add(name, value, ref, tol):
    inv.append(dict(name=name, value=float(value), ref=float(ref), diff=abs(float(value) - float(ref)),
                    tol=tol))
    log(f"  {name[:70]:70s} {abs(value - ref):.2e} / {tol:.0e}")


mu, eta, w = quadrature_2d(3, 12)
add("product quadrature: $\\sum w = 1$", w.sum(), 1.0, 1e-12)
add("product quadrature: $\\langle\\mu^2\\rangle = 1/3$", np.sum(w * mu * mu), 1 / 3, 1e-12)
add("product quadrature: $\\langle\\mu\\eta\\rangle = 0$", np.sum(w * mu * eta), 0.0, 1e-12)
M1 = Material(diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.025], sigma_s=[[0.0]], name="m1")
M2 = Material(diffusion=[1.4, 0.4], sigma_a=[0.01, 0.10], nu_sigma_f=[0.007, 0.13],
              sigma_s=[[0.0, 0.018], [0.0, 0.0]], chi=[1.0, 0.0], name="m2")
TT = dict(tol_k=1e-9, tol_source=1e-9)
for mat, lab in ((M1, "1 group"), (M2, "2 groups")):
    r = SNTransportSolver(Grid((8, 8, 1), (16.0, 16.0, 1.0)), mat, n_polar=2, n_azi=8,
                          bc="reflective").solve(**TT)
    add(f"Cartesian S$_N$ reflective, {lab}: $k=k_\\infty$", r.k_eff, k_infinite(mat), 2e-5)
for acc, kw in (("DSA", dict(acceleration="dsa")), ("CMFD", dict(outer_acceleration="cmfd"))):
    r = SNTransportSolver(Grid((8, 8, 1), (16.0, 16.0, 1.0)), M2, n_polar=2, n_azi=8, bc="reflective",
                          **kw).solve(**TT)
    add(f"Cartesian S$_N$ reflective + {acc}: $k=k_\\infty$", r.k_eff, k_infinite(M2), 2e-5)
for scheme in ("step", "scb"):
    for mat, lab in ((M1, "1 group"), (M2, "2 groups")):
        r = TriSNTransportSolver(TriGrid((6, 6, 2), side=3.0), mat, n_polar=2, n_azi=8, bc="periodic",
                                 scheme=scheme).solve(**TT)
        add(f"tri S$_N$ periodic 2D, {scheme}, {lab}: $k=k_\\infty$", r.k_eff, k_infinite(mat), 2e-6)
    r = TriSNTransportSolver(TriGrid((6, 6, 2, 4), side=3.0, height=8.0), M1, n_polar=2, n_azi=8,
                             bc="periodic", scheme=scheme).solve(**TT)
    add(f"tri S$_N$ periodic 3D prisms, {scheme}: $k=k_\\infty$", r.k_eff, k_infinite(M1), 2e-6)
m = sood_material("Ua", 0)
g = TriGrid(shape=(6, 6, 2, 3), side=1.0, height=3.0)
act = np.ones(g.shape, bool)
act[0, :] = act[:, 0] = False
ks = [TriSNTransportSolver(g, [m], active=act, n_polar=2, n_azi=8, bc=("periodic", "periodic"),
                           scheme="scb", engine="lu", device="cpu", axial_corners=a).solve(
    tol_k=1e-11, tol_source=1e-10).k_eff for a in (1, 2)]
add("prism SCB flat in $z$: 3 corners = 6 corners", ks[1], ks[0], 1e-13)
# sweeps: wavefront vs rows, levels vs LU
rng = np.random.default_rng(7)
nx, ny = 7, 5
grid = Grid(shape=(nx, ny, 1), size=(7.0, 6.0, 1.0))
fuel = Material(diffusion=[1.1, 0.4], sigma_a=[0.012, 0.1], nu_sigma_f=[0.026, 0.1],
                sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
absb = Material(diffusion=[0.9, 0.3], sigma_a=[0.20, 0.3], nu_sigma_f=[0.0, 0.0],
                sigma_s=[[0.0, 0.01], [0.0, 0.0]])
mmap = rng.integers(0, 2, size=(nx, ny, 1))
kw = dict(material_map=mmap, n_polar=2, n_azi=8, bc="vacuum")
s_wf = SNTransportSolver(grid, [fuel, absb], **kw)
s_rw = SNTransportSolver(grid, [fuel, absb], sweep="rows", **kw)
q = rng.random((nx, ny))
inc = s_wf._zero_inc()
for fc in inc:
    inc[fc] = rng.random(inc[fc].shape)
dmax = max(np.max(np.abs(s_wf._sweep(q, s_wf.st[gg], inc)[0] - s_rw._sweep(q, s_rw.st[gg], inc)[0]))
           for gg in range(2))
add("Cartesian wavefront sweep = row sweep (max $|\\Delta\\phi|$)", dmax, 0.0, 1e-12)
rng = np.random.default_rng(5)
mmapt = rng.integers(0, 2, size=(8, 8, 2))
active = np.ones((8, 8, 2), bool)
active[0, :3, :] = False
for scheme in ("step", "scb"):
    kwt = dict(material_map=mmapt, active=active, n_polar=2, n_azi=8, bc="vacuum", scheme=scheme)
    ka = TriSNTransportSolver(TriGrid((8, 8, 2), side=1.5), [fuel, absb], engine="lu", **kwt).solve(
        tol_k=1e-8, tol_source=1e-7).k_eff
    kb = TriSNTransportSolver(TriGrid((8, 8, 2), side=1.5), [fuel, absb], engine="levels", **kwt).solve(
        tol_k=1e-8, tol_source=1e-7).k_eff
    add(f"tri S$_N$ 2D levels engine = LU engine, {scheme}", kb, ka, 1e-10)
    g3 = TriGrid(shape=(5, 5, 2, 4), side=3.0, height=16.0)
    k3 = [TriSNTransportSolver(g3, M1, n_polar=2, n_azi=4, bc="vacuum", scheme=scheme, engine=e).solve(
        tol_k=1e-8, tol_source=1e-7).k_eff for e in ("lu", "levels")]
    add(f"tri S$_N$ 3D levels engine = LU engine, {scheme}", k3[1], k3[0], 1e-10)
# hybrid limits
gH, matsH, mmapH, _ = th._problem()
nH = gH.shape[0]
add("Cartesian hybrid, empty S$_N$ mask = diffusion", th._khyb(gH, matsH, mmapH, np.zeros((nH, nH), bool)),
    th._kd(DiffusionEigenSolver, gH, matsH, mmapH), 1e-6)
add("Cartesian hybrid, full S$_N$ mask = S$_N$", th._khyb(gH, matsH, mmapH, np.ones((nH, nH), bool)),
    th._ksn(gH, matsH, mmapH), 1e-6)
gT, mmT, acT, _ = tht._problem()
add("tri hybrid, empty mask = tri diffusion", tht._khyb(gT, mmT, acT, np.zeros(gT.shape, bool)),
    tht._kdiff(gT, mmT, acT), 1e-6)
add("tri hybrid, full mask = tri S$_N$ (SCB)", tht._khyb(gT, mmT, acT, acT.copy()), tht._ksn(gT, mmT, acT),
    1e-6)
R.save_json("invariants.json", dict(provenance=PROV, invariants=inv))

# ==================================================== 5. physics comparisons
phys = dict()
BC3 = (("vacuum", "vacuum"), ("vacuum", "vacuum"), "reflective")
n = 12
g = Grid(shape=(n, n, 1), size=(48.0, 48.0, 1.0))
mthick = Material(diffusion=[1.0 / 3.0], sigma_a=[0.2], nu_sigma_f=[0.26], sigma_s=[[0.0]])
kd = DiffusionEigenSolver(g, [mthick], material_map=np.zeros((n, n, 1), int), bc=BC3,
                          device="cpu").solve(tol_k=1e-9, tol_source=1e-8).k_eff
ksn = SNTransportSolver(g, mthick, n_polar=3, n_azi=12, bc="vacuum").solve(tol_k=1e-9,
                                                                          tol_source=1e-8).k_eff
phys["diffusion_limit"] = dict(k_diffusion=kd, k_sn=ksn)
log("diffusion limit", (ksn - kd) * 1e5)
n = 40
g = Grid(shape=(n, n, 1), size=(40.0, 40.0, 1.0))
fuelA = Material(diffusion=[1.1], sigma_a=[0.012], nu_sigma_f=[0.026], sigma_s=[[0.0]], name="fuel")
absA = Material(diffusion=[0.9], sigma_a=[0.20], nu_sigma_f=[0.0], sigma_s=[[0.0]], name="absorber")
mm = np.zeros((n, n, 1), int)
mm[16:24, 16:24, 0] = 1
out = {}
for lab, cls in (("diffusion", DiffusionEigenSolver), ("SP3", SP3UEigenSolver)):
    out[lab] = cls(g, [fuelA, absA], material_map=mm, bc=BC3, device="cpu").solve(
        tol_k=1e-9, tol_source=1e-8).k_eff
for nq in ((2, 8), (4, 16)):
    out[f"SN {nq[0]}x{nq[1]}"] = SNTransportSolver(g, [fuelA, absA], material_map=mm, n_polar=nq[0],
                                                  n_azi=nq[1], bc="vacuum").solve(
        tol_k=1e-9, tol_source=1e-8).k_eff
phys["absorber_block"] = out
log("absorber", out)
worth = []
for sa in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
    gg, mats, mmp, drum = th._problem(sigma_a=sa)
    worth.append(dict(sigma_a=sa, k_diffusion=th._kd(DiffusionEigenSolver, gg, mats, mmp),
                      k_sn=th._ksn(gg, mats, mmp), k_hybrid=th._khyb(gg, mats, mmp, drum)))
    log("drum", worth[-1])
phys["cartesian_drum"] = worth
gT, mmT, acT, drT = tht._problem()
phys["tri_drum"] = dict(k_diffusion=tht._kdiff(gT, mmT, acT), k_sn=tht._ksn(gT, mmT, acT),
                        k_hybrid=tht._khyb(gT, mmT, acT, drT))
log("tri drum", phys["tri_drum"])
R.save_json("physics.json", dict(provenance=PROV, **phys))

# ======================================================= 6. acceleration
acc = []


def rec(group, label, r, ref_k, sec, sweeps=None):
    d = dict(group=group, label=label, k=float(r.k_eff), converged=bool(r.converged),
             outers=int(r.outer_iterations), sweeps=int(sweeps if sweeps is not None else
                                                       getattr(r, "n_sweeps", 0)),
             dk=abs(float(r.k_eff) - ref_k) if ref_k is not None else 0.0, seconds=sec,
             k_history=[float(x) for x in getattr(r, "k_history", [])])
    acc.append(d)
    log(f"  {group:38s} {label:14s} k={d['k']:.8f} outers={d['outers']:4d} sweeps={d['sweeps']:6d} "
        f"{sec:6.1f}s")
    return d


def timed(fn):
    with vv.Timer() as t:
        r = fn()
    return r, t.s


grid, mats, mm = tdsa._absorber_problem(20)
kw = dict(material_map=mm, n_polar=2, n_azi=8, bc="vacuum")
ref = None
for a in ("dsa", "si", "gmres", "dsa-gmres"):
    r, s = timed(lambda: SNTransportSolver(grid, mats, acceleration=a, **kw).solve(tol_k=1e-8,
                                                                                 tol_source=1e-7))
    ref = r.k_eff if ref is None else ref
    rec("Cartesian absorber tile, $c<0.1$", a, r, ref, s)
grid = Grid(shape=(24, 24, 1), size=(24.0, 24.0, 1.0))
mc = Material(diffusion=[1.0 / 3.0], sigma_a=[0.03], nu_sigma_f=[0.04], sigma_s=[[0.0]])
ref = None
for a in ("dsa", "si"):
    r, s = timed(lambda: SNTransportSolver(grid, mc, acceleration=a, n_polar=2, n_azi=8, bc="vacuum",
                                           outer_acceleration="power").solve(tol_k=1e-7, tol_source=1e-6))
    ref = r.k_eff if ref is None else ref
    rec("Cartesian $c=0.97$, power outers", a, r, ref, s)
grid, mats, mm = tdsa._absorber_problem(48)
ref = None
for o in ("power", "cmfd"):
    r, s = timed(lambda: SNTransportSolver(grid, mats, material_map=mm, n_polar=2, n_azi=8, bc="vacuum",
                                           outer_acceleration=o).solve(tol_k=1e-9, tol_source=1e-8))
    ref = r.k_eff if ref is None else ref
    rec("Cartesian absorber $48^2$, outer", o, r, ref, s)
soft = Material(diffusion=[1.4, 0.4], sigma_a=[0.005, 0.015], nu_sigma_f=[0.004, 0.02],
                sigma_s=[[0.0, 0.025], [0.0, 0.0]], chi=[1.0, 0.0], name="soft")
gs = TriGrid(shape=(10, 10, 2), side=2.4)
for scheme in ("step", "scb"):
    ref = None
    for a in ("dsa", "si", "gmres", "dsa-gmres"):
        r, s = timed(lambda: TriSNTransportSolver(gs, soft, n_polar=2, n_azi=8, bc="vacuum", scheme=scheme,
                                                  acceleration=a, outer_acceleration="power").solve(
            tol_k=1e-7, tol_source=1e-6))
        ref = r.k_eff if ref is None else ref
        rec(f"tri 2D soft tile, {scheme}, power outers", a, r, ref, s)
    ref = None
    for o in ("power", "cmfd"):
        r, s = timed(lambda: TriSNTransportSolver(gs, soft, n_polar=2, n_azi=8, bc="vacuum", scheme=scheme,
                                                  outer_acceleration=o).solve(tol_k=1e-9, tol_source=1e-8))
        ref = r.k_eff if ref is None else ref
        rec(f"tri 2D soft tile, {scheme}, outer", o, r, ref, s)
g3 = TriGrid(shape=(3, 3, 2, 6), side=3.0, height=36.0)
ref = None
for a in ("dsa", "si"):
    r, s = timed(lambda: TriSNTransportSolver(g3, M1, acceleration=a, n_polar=2, n_azi=4, bc="vacuum").solve(
        tol_k=1e-8, tol_source=1e-7, max_outer=2000))
    ref = r.k_eff if ref is None else ref
    rec("tri 3D prisms, step", a, r, ref, s)
g3 = TriGrid(shape=(8, 8, 2, 6), side=3.0, height=18.0)
for scheme in ("step", "scb"):
    ref = None
    for o in ("power", "cmfd"):
        r, s = timed(lambda: TriSNTransportSolver(g3, M1, outer_acceleration=o, n_polar=2, n_azi=4,
                                                  bc="vacuum", scheme=scheme).solve(
            tol_k=1e-9, tol_source=1e-8, max_outer=500))
        ref = r.k_eff if ref is None else ref
        rec(f"tri 3D prisms, {scheme}, outer", o, r, ref, s)
# hybrid coupling
n = 24
grid = Grid(shape=(n, n, 1), size=(24.0, 24.0, 1.0))
mm = np.zeros((n, n, 1), int)
mm[9:14, 9:14, 0] = 1
mask = mm[:, :, 0] == 1
ref = None
for c in ("schwarz", "krylov"):
    h = HybridSNDiffusionSolver(grid, [fuelA, absA], material_map=mm, sn_mask=mask, n_polar=2, n_azi=8,
                                bc="vacuum", coupling=c)
    r, s = timed(lambda: h.solve(tol_k=1e-7, tol_source=1e-6))
    ref = r.k_eff if ref is None else ref
    rec("Cartesian hybrid, interface coupling", c, r, ref, s, sweeps=sum(b["sn"]._sweep_count for b in h.boxes))
ref = None
for c in ("schwarz", "krylov"):
    h = HybridTriSNDiffusionSolver(gT, [tht.FUEL, tht.ABSB], mmT, sn_mask=drT, active=acT, mask_bc="vacuum",
                                   coupling=c, **tht.QUAD)
    r, s = timed(lambda: h.solve(**tht.TIGHT))
    ref = r.k_eff if ref is None else ref
    rec("tri hybrid, interface coupling", c, r, ref, s, sweeps=h.sn._sweep_count)
R.save_json("acceleration.json", dict(provenance=PROV, runs=acc))

# ================================================================ 7. adjoint
adj = dict(eigen=[], self_adjoint=[], perturbation=[], broken=[], kinetics={})
for scheme in ("step", "scb"):
    for order in (0, 2):
        (sf, rf), sec_f = timed(lambda: tadj._solve([tadj._fuel(), tadj.REFL, tadj.ABS], False, scheme, order))
        (sa, ra), sec_a = timed(lambda: tadj._solve([tadj._fuel(), tadj.REFL, tadj.ABS], True, scheme, order))
        fl, al = np.asarray(rf.flux), np.asarray(ra.flux)
        adj["eigen"].append(dict(scheme=scheme, order=order, k_forward=rf.k_eff, k_adjoint=ra.k_eff,
                                 flux_shape_diff=float(np.abs(al / al.max() - fl / fl.max()).max()),
                                 outers_forward=rf.outer_iterations, outers_adjoint=ra.outer_iterations,
                                 seconds_forward=sec_f, seconds_adjoint=sec_a))
        log("adjoint", scheme, order, (ra.k_eff - rf.k_eff))
mats1 = [tadj._one_group("f", 0.6, 0.45, 0.15, 0.03, 0.18), tadj._one_group("r", 0.8, 0.77, 0.4, 0.1, 0.0)]
gA, mmA, _, _, acA = tadj._geometry()
for scheme, engine, order in (("step", "lu", 0), ("step", "levels", 2), ("scb", "lu", 2), ("scb", "levels", 0)):
    # an identity of the step scheme and of the cell form of SCB: the corner form's adjoint
    # is its exact transpose too, but the mean of three corners on the faces is not
    # symmetric, so its flux equals the forward one only in the limit of fine cells
    kwa = dict(n_polar=2, n_azi=8, scheme=scheme, engine=engine, scattering_order=order, active=acA,
               **({"scb_form": "cell"} if scheme == "scb" else {}))
    rf = TriSNTransportSolver(gA, mats1, np.minimum(mmA, 1), **kwa).solve(**tadj.TIGHT)
    ra = TriSNTransportSolver(gA, mats1, np.minimum(mmA, 1), adjoint=True, **kwa).solve(**tadj.TIGHT)
    fv, av = np.asarray(rf.flux)[0][acA], np.asarray(ra.flux)[0][acA]
    adj["self_adjoint"].append(dict(scheme=scheme, engine=engine, order=order, dk=abs(ra.k_eff - rf.k_eff),
                                    flux_rel=float(np.max(np.abs(av / av.sum() / (fv / fv.sum()) - 1)))))
sf, rf = tadj._base("step", False)
sa, ra = tadj._base("step", True)
G = sf.G
phi = [np.asarray(rf.flux[gq]).reshape(-1) for gq in range(G)]
adjf = [np.asarray(ra.flux[gq]).reshape(-1) for gq in range(G)]
lam = 1.0 / rf.k_eff
fission = sum(sf.nsf[gq].reshape(-1) * phi[gq] for gq in range(G))
denom = sum((adjf[gq] * sf.chi[gq].reshape(-1) * fission).sum() for gq in range(G))
for case, pert in tadj.PERTURBATIONS.items():
    for eps in (1e-2, 1e-3, 1e-4):
        scaled = {kk: {i: eps * v for i, v in dd.items()} for kk, dd in pert.items()}
        sp, rp = tadj._solve([tadj._fuel(**scaled), tadj.REFL, tadj.ABS], False, "step")
        dS = 0.0
        for gt in range(G):
            a_ = (sp.ss_self[gt] - sf.ss_self[gt]).reshape(-1) * phi[gt]
            for gf in range(G):
                if gf != gt:
                    new = 0.0 if sp.scatter[gf][gt] is None else sp.scatter[gf][gt]
                    old = 0.0 if sf.scatter[gf][gt] is None else sf.scatter[gf][gt]
                    a_ = a_ + np.asarray(new - old).reshape(-1) * phi[gf]
            dS += (adjf[gt] * a_).sum()
        dfis = sum((sp.nsf[gq] - sf.nsf[gq]).reshape(-1) * phi[gq] for gq in range(G))
        dF = sum((adjf[gq] * sf.chi[gq].reshape(-1) * dfis).sum() for gq in range(G))
        pred = -(dS + lam * dF) / denom
        direct = 1.0 / rp.k_eff - lam
        adj["perturbation"].append(dict(case=case, eps=eps, predicted=float(pred), direct=float(direct),
                                        rel_err=float(abs(pred - direct) / abs(direct))))
        log("pert", case, eps, adj["perturbation"][-1]["rel_err"])
rf_k = rf.k_eff
orig = TriSNTransportSolver._make_adjoint
for kind in ("no transposition", "P0 transposed only", "fission not swapped"):
    TriSNTransportSolver._make_adjoint = tadj._broken(kind)
    try:
        _, rb = tadj._solve([tadj._fuel(), tadj.REFL, tadj.ABS], True)
    finally:
        TriSNTransportSolver._make_adjoint = orig
    adj["broken"].append(dict(kind=kind, dk_pcm=(rb.k_eff - rf_k) * 1e5))
    log("broken", kind, adj["broken"][-1]["dk_pcm"])
p = sn_effective_kinetics(sf, rf, sa, ra, tadj.KIN)
p0 = sn_effective_kinetics(sf, rf, sa, ra, tadj.KIN, angular=False)
eps = 10.0
k_up, k_dn = (tadj._solve([tadj._with(mq, eps_v=sg * eps) for mq in (tadj._fuel(), tadj.REFL, tadj.ABS)],
                          False)[1].k_eff for sg in (1.0, -1.0))
exact = rf.k_eff * (1.0 / k_up - 1.0 / k_dn) / (2.0 * eps)
adj["kinetics"] = dict(beta_eff=p.beta_total, beta=float(tadj.BETA.sum()), Lambda_angular=p.generation_time,
                       Lambda_P0=p0.generation_time, Lambda_direct=exact)
log("kinetics", adj["kinetics"])
R.save_json("adjoint.json", dict(provenance=PROV, **adj))
log("done")
