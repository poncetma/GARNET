"""Full-length C5G7-TD traces: one case, s cells per pin, fixed dt, to t_end.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_full.py <case> [s=2] [dt=0.01] [t_end=10]

The configuration of the planned GPU ladder
(`python examples/c5g7_td.py <case> 2 gpu --t-end 10 --dt 0.01`), run on CPU.
Writes data/full/<case>_s<s>_dt<dt>.json (trace, per-step fission-source
sweeps, inners, wall seconds, provenance), one file per run so partial
progress survives. Verbose per-step lines go to stdout (redirect to a log).
Self-convergence evidence only: no published C5G7-TD trace is stored.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet import TransientSolver  # noqa: E402
from garnet.benchmarks import build_c5g7_td  # noqa: E402

case = sys.argv[1]
s = int(sys.argv[2]) if len(sys.argv) > 2 else 2
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0

R = vv.Report(__file__)
prob = build_c5g7_td(case, refine=s)
nx, ny, _ = prob.grid.shape
print(f"C5G7-TD {case} s={s} ({nx}x{ny}x7) dt={dt} t_end={t_end}", flush=True)
with vv.Timer() as tm:
    res = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc, device="cpu",
                          mix_material=prob.mix_material, mix_weight=prob.mix_weight).solve(
        t_end=t_end, dt=dt, verbose=True)
print(res, flush=True)
out = dict(provenance=vv.provenance(), case=case, cells_per_pin=s, cells=[int(nx), int(ny)], dt=dt,
           t_end=t_end, tol_step=1e-6, time_scheme=res.time_scheme, k0=float(res.k0),
           steady_k=float(res.steady.k_eff), times=res.times.tolist(), power=res.power.tolist(),
           step_iterations=[int(i) for i in res.step_iterations],
           inners=int(res.total_inner_iterations), solve_seconds=float(res.solve_seconds),
           wall_seconds=tm.s)
(R.data / "full").mkdir(exist_ok=True)
R.save_json(f"full/{case}_s{s}_dt{dt:g}.json", out)
print(f"RESULT {case} s={s} dt={dt:g} P_end={res.power[-1]:.6f} P_min={res.power.min():.6f} "
      f"inners={res.total_inner_iterations} wall={tm.s:.0f}s", flush=True)
