"""TWIGL 2D and Langenbuch/LMW 3D kinetics cases behind the validation tests.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [twigl] [langenbuch]   # ~10 min CPU

Covers tests/benchmarks/test_twigl_langenbuch.py and test_model_twigl.py,
extended to mesh and time-step ladders. Writes data/twigl.json and
data/langenbuch.json (power histories, k0, CPU time, inner iterations).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver, TransientSolver  # noqa: E402
from garnet.benchmarks import build_langenbuch, build_twigl  # noqa: E402
from garnet.benchmarks.langenbuch import PEAK_REFERENCE  # noqa: E402
from garnet.benchmarks.twigl import K_REFERENCE, P_REFERENCE  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-10, tol_source=1e-9)
STUDIES = set(sys.argv[1:]) or {"twigl", "langenbuch"}


def march(prob, t_end, dt, scheme, keep_every=1, **kw):
    with vv.Timer() as t:
        r = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc, device="cpu",
                            **kw).solve(t_end=t_end, dt=dt, time_scheme=scheme)
    return dict(k0=float(r.k0), times=r.times[::keep_every].tolist(),
                power=r.power[::keep_every].tolist(), t_full=r.times.tolist(), p_full=r.power.tolist(),
                inners=int(r.total_inner_iterations), seconds=t.s, steps=len(r.times) - 1)


def at(rec, tt):
    t, p = np.asarray(rec["t_full"]), np.asarray(rec["p_full"])
    return float(p[np.argmin(np.abs(t - tt))])


def strip(rec):
    """Keep the thinned history only (data size)."""
    return {k: v for k, v in rec.items() if k not in ("t_full", "p_full")}


# ------------------------------------------------------------------ TWIGL
if "twigl" in STUDIES:
    static = []
    for c in (1, 2, 4, 8, 16):
        p = build_twigl("step", refine=c)
        mats, mmap = p.problem_at(0.0)
        with vv.Timer() as t:
            r = DiffusionEigenSolver(p.grid, mats, mmap, bc=p.bc, device="cpu").solve(**TOL)
        static.append(dict(c=c, h=8.0 / c, k=r.k_eff, err_pcm=(r.k_eff - K_REFERENCE) * 1e5,
                           seconds=t.s))
        print(f"static c={c:2d} k={r.k_eff:.6f} err={static[-1]['err_pcm']:+.2f} pcm", flush=True)

    mesh = []          # BDF2, dt = 2 ms, mesh ladder
    for pert in ("step", "ramp"):
        for c in (1, 2, 4, 8):
            rec = march(build_twigl(pert, refine=c), 0.5, 2e-3, "bdf2", keep_every=5)
            rec.update(perturbation=pert, c=c, dt=2e-3, scheme="bdf2",
                       P01=at(rec, 0.1), P05=at(rec, 0.5))
            print(f"mesh {pert} c={c} P01={rec['P01']:.4f} P05={rec['P05']:.4f} "
                  f"{rec['seconds']:.1f}s", flush=True)
            mesh.append(strip(rec))

    dtlad = []         # c = 2, BE and BDF2, dt ladder, against a fine BDF2 reference
    ref = {}
    for pert in ("step", "ramp"):
        rr = march(build_twigl(pert, refine=2), 0.5, 2.5e-4, "bdf2")
        ref[pert] = dict(dt=2.5e-4, seconds=rr["seconds"], P01=at(rr, 0.1), P05=at(rr, 0.5))
        grid_t = np.round(np.arange(0.02, 0.5001, 0.02), 6)
        ref_p = np.array([at(rr, x) for x in grid_t])
        print(f"dtref {pert} P01={ref[pert]['P01']:.6f} {rr['seconds']:.1f}s", flush=True)
        for scheme in ("backward-euler", "bdf2"):
            for dt in (2e-2, 1e-2, 5e-3, 2.5e-3, 1.25e-3):
                rec = march(build_twigl(pert, refine=2), 0.5, dt, scheme)
                p = np.array([at(rec, x) for x in grid_t])
                dtlad.append(dict(perturbation=pert, scheme=scheme, dt=dt, seconds=rec["seconds"],
                                  inners=rec["inners"], P01=at(rec, 0.1), P05=at(rec, 0.5),
                                  max_rel_err=float(np.max(np.abs(p / ref_p - 1)))))
                print(f"  {pert} {scheme} dt={dt:g} maxrel={dtlad[-1]['max_rel_err']:.2e} "
                      f"{rec['seconds']:.1f}s", flush=True)

    # Model API path of test_model_twigl.py (r = 4, dt = 5 ms, backward Euler)
    from tests.benchmarks import test_model_twigl as tm  # noqa: E402
    from garnet import Material  # noqa: E402
    api = []
    for kind in ("step", "ramp"):
        model, blanket, seed = tm._twigl(4)

        def materials_at(t, kind=kind, blanket=blanket, seed=seed):
            f = (0.976667 if (kind == "step" and t > 0) else 1.0 - 0.11667 * min(max(t, 0.0), 0.2))
            return [blanket, seed, Material(name="pert", **{**tm._SEED, "sigma_a": [0.010, 0.150 * round(f, 12)]})]

        with vv.Timer() as t:
            res = model.transient(t_end=0.5, dt=0.005, materials_at=materials_at)
        tt = np.asarray(res.times)
        api.append(dict(perturbation=kind, P01=float(res.power[np.argmin(np.abs(tt - 0.1))]),
                        P05=float(res.power[np.argmin(np.abs(tt - 0.5))]), k0=float(res.k0),
                        seconds=t.s))
        print(f"api {kind} {api[-1]}", flush=True)

    R.save_json("twigl.json", dict(provenance=vv.provenance(), k_ref=K_REFERENCE, p_ref=P_REFERENCE,
                                   static=static, mesh=mesh, dt_ladder=dtlad, dt_reference=ref,
                                   model_api=api))

# ------------------------------------------------------------- Langenbuch
if "langenbuch" in STUDIES:
    fem = __import__("json").loads((HERE.parent / "garnet-vs-femffusion" / "data" / "reference"
                                    / "langenbuch3d.json").read_text())
    static = []
    for refine in (1, 2, 4):
        p = build_langenbuch(refine=refine, excise_corners=True)
        mats, mmap = p.problem_at(0.0)
        with vv.Timer() as t:
            r = DiffusionEigenSolver(p.grid, mats, mmap, bc=p.bc, active=p.active, mask_bc=p.mask_bc,
                                     device="cpu").solve(**TOL)
        static.append(dict(refine=refine, h=20.0 / refine, k=r.k_eff,
                           err_pcm=(r.k_eff - fem["k"]) * 1e5, seconds=t.s))
        print(f"lmw static r={refine} k={r.k_eff:.6f} err={static[-1]['err_pcm']:+.1f} {t.s:.1f}s",
              flush=True)
    trans = []
    for refine, dt in ((1, 0.5), (1, 0.25), (1, 0.1), (2, 0.25)):
        p = build_langenbuch(refine=refine)
        rec = march(p, 60.0, dt, "bdf2", keep_every=max(1, int(round(0.5 / dt))))
        tt, pp = np.asarray(rec["t_full"]), np.asarray(rec["p_full"])
        i = int(np.argmax(pp))
        rec.update(refine=refine, dt=dt, scheme="bdf2", t_peak=float(tt[i]), p_peak=float(pp[i]),
                   p_end=float(pp[-1]))
        print(f"lmw r={refine} dt={dt} peak {rec['p_peak']:.4f} at {rec['t_peak']:.2f}s "
              f"{rec['seconds']:.1f}s", flush=True)
        trans.append(strip(rec))
    R.save_json("langenbuch.json", dict(provenance=vv.provenance(), femffusion=dict(
        k=fem["k"], uncertainty_pcm=fem["uncertainty_pcm"], source=fem["source"]),
        peak_reference=dict(t=PEAK_REFERENCE[0], p=PEAK_REFERENCE[1]), static=static, transient=trans))
print("done")
