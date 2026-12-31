"""Overhead of the model API against the raw solver call it wraps (plan PP).

For each case the model path (``problem.to_model().steady(...)``) and the raw
path (the solver class on the same arrays) run with the same tolerances; the
script reports the best of ``--repeat`` wall times, the overhead, the part of
it spent building the result (report, diagnostics, copies), and checks that
k and flux agree bit for bit.

    python tools/assess_api_overhead.py [--device cpu] [--size small|large] [--repeat 3]

Writes one JSON line per row (prefix ``ROW``) and a table. Accuracy and cost
are reported together, as the benchmark protocol asks.

``--interleave`` alternates raw and model calls within each repeat (and
swaps which goes first every repeat), so slow drift of a shared node does not
land on one side; ``--cases`` keeps the rows whose "name size" contains one
of the given strings. Every row also checks that the model path hands the
solver the same inputs as the raw path (dtype, shape and memory layout of
every array argument and material cross section) and takes the same
iterations ("inputs" and "its" columns).
"""

import argparse
import inspect
import json
import time

import numpy as np

from garnet import DiffusionEigenSolver, HexLattice, Material, PWR_TWO_GROUP
from garnet.backend import get_backend, synchronize
from garnet.benchmarks.c5g7 import build_c5g7_2d
from garnet.benchmarks.hpmr import build_hpmr2d, build_hpmr3d
from garnet.mesh import UnstructuredDiffusionSolver
from garnet.solver import _PowerIterationSolver
from garnet.tri import TriDiffusionEigenSolver

REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]
SIZES = {"small": dict(c5g7=[2, 4], hpmr=[4, 8], hpmr3d=[(2, 20)], mesh=[4, 8], lattice=[4, 8]),
         "large": dict(c5g7=[8, 16], hpmr=[16, 32], hpmr3d=[(4, 40), (8, 40)],
                       mesh=[16, 32], lattice=[16, 32])}


def _lattice(refine):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in CORNERS:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 30.0)
    return lat


def cases(size, device):
    """(name, size label, cells, model_call, raw_call) per row; each call
    returns an object with k_eff and a flux."""
    sz = SIZES[size]
    for s in sz["c5g7"]:
        p = build_c5g7_2d(refine=s, pin_resolved=True)
        model = p.to_model()
        yield ("C5G7 pin-resolved, Model", f"{s} cells/pin", p.grid.n_cells if hasattr(p.grid, "n_cells")
               else int(np.prod(p.grid.shape)),
               lambda m=model: m.steady(device=device, **TOL),
               lambda p=p: DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                                                mix_material=p.mix_material, mix_weight=p.mix_weight,
                                                device=device).solve(**TOL))
    for r in sz["hpmr"]:
        p = build_hpmr2d(refine=r, drum_angle_deg=30.0, absorber="polar")
        core = p.to_model()
        yield ("HP-MR 2-D, TriReactor", f"refine {r}", int(p.active.sum()),
               lambda c=core: c.steady(device=device, **TOL),
               lambda p=p: _tri_raw(p, device))
    for r, nz in sz["hpmr3d"]:
        p = build_hpmr3d(refine=r, nz=nz, drum_angle_deg=30.0, absorber="polar")
        core = p.to_model()
        yield ("HP-MR 3-D, TriReactor", f"refine {r}, nz {nz}", int(p.active.sum()),
               lambda c=core: c.steady(device=device, **TOL),
               lambda p=p: _tri_raw(p, device))
    for r in sz["mesh"]:
        q = _lattice(r).build_mesh(levels=1)
        mm = q.to_model()
        yield ("drum-band mesh, MeshModel", f"refine {r}, levels 1", q.mesh.n_cells,
               lambda m=mm: m.steady(device=device, **TOL),
               lambda q=q: UnstructuredDiffusionSolver(q.mesh, *q.solver_materials(),
                                                       alpha_boundary=q.alpha_boundary,
                                                       device=device).solve(**TOL))
    for r in sz["lattice"]:
        lat = _lattice(r)
        built = lat.build()
        # The lattice keeps its last raster and drum mix: a repeated steady()
        # reuses them; "cold" clears them first (a new lattice, or the cost of
        # a full rebuild).
        yield ("HexLattice.steady (cached)", f"refine {r}", int(built.active.sum()),
               lambda lat=lat: lat.steady(device=device, **TOL),
               lambda b=built: _tri_raw(b, device))
        yield ("HexLattice.steady (cold)", f"refine {r}", int(built.active.sum()),
               lambda lat=lat: (lat._cache.clear(), lat.steady(device=device, **TOL))[1],
               lambda b=built: _tri_raw(b, device))


def _tri_raw(p, device):
    return TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                   mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                   mix_weight=p.mix_weight, device=device,
                                   axial_diffusion_limit=p.axial_diffusion_limit).solve(**TOL)


def best_time(call, repeat, xp):
    best, out = np.inf, None
    for _ in range(repeat):
        synchronize(xp)
        t0 = time.perf_counter()
        out = call()
        synchronize(xp)
        best = min(best, time.perf_counter() - t0)
    return best, out


def interleaved_times(raw_call, model_call, repeat, xp):
    """Best raw and model times with the calls alternated (raw first on even
    repeats, model first on odd ones)."""
    best = {"raw": (np.inf, None), "model": (np.inf, None)}
    for i in range(repeat):
        order = [("raw", raw_call), ("model", model_call)]
        for side, call in (order if i % 2 == 0 else order[::-1]):
            t, out = best_time(call, 1, xp)
            if t < best[side][0]:
                best[side] = (t, out)
    return best["raw"], best["model"]


def _describe(value):
    """What the solver sees of one argument: dtype, shape and layout of arrays
    (and of every material cross section), the type of anything else."""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.flags.c_contiguous,
                value.flags.f_contiguous)
    if isinstance(value, Material):
        return ("material",) + tuple(
            (f, np.asarray(getattr(value, f)).dtype.str, np.asarray(getattr(value, f)).shape)
            for f in ("diffusion", "sigma_a", "nu_sigma_f", "chi", "sigma_s")
            if getattr(value, f, None) is not None)
    if isinstance(value, (list, tuple)):
        return tuple(_describe(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _describe(v)) for k, v in value.items()))
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return type(value).__name__


class InputRecorder:
    """Records the arguments of every eigen-solver construction, bound to
    parameter names (so positional and keyword spellings compare equal): the
    power-iteration base class every Cartesian and triangular eigen solver
    initialises through, and the unstructured solver."""

    def __init__(self):
        self.calls = []
        self.side = None
        self._saved = []
        for cls in (_PowerIterationSolver, UnstructuredDiffusionSolver):
            original = cls.__init__
            signature = inspect.signature(original)

            def wrapped(obj, *a, _original=original, _signature=signature, **k):
                bound = _signature.bind(obj, *a, **k)
                bound.apply_defaults()
                self.calls.append((self.side, type(obj).__name__, {
                    name: _describe(v) for name, v in bound.arguments.items() if name != "self"}))
                return _original(obj, *a, **k)
            self._saved.append((cls, original))
            cls.__init__ = wrapped

    def tagged(self, side, call):
        """``call`` with its solver constructions recorded under ``side``."""
        def run():
            self.side = side
            return call()
        return run

    def same_inputs(self):
        """True when every raw and every model construction saw identical
        inputs (and there was at least one of each); then clears the record."""
        seen = {"raw": set(), "model": set()}
        for side, cls, arguments in self.calls:
            seen[side].add(repr((cls, arguments)))
        self.calls = []
        return bool(seen["raw"]) and seen["raw"] == seen["model"], seen


def result_time(result, repeat):
    """Time to rebuild the result object alone, from the raw solver result."""
    model = result.model
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        model._wrap_result(result.raw, result.method) if hasattr(model, "_wrap_result") else None
        best = min(best, time.perf_counter() - t0)
    return best if hasattr(model, "_wrap_result") else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", default="small", choices=sorted(SIZES))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--interleave", action="store_true",
                    help="alternate raw and model calls within each repeat")
    ap.add_argument("--cases", nargs="*", default=None,
                    help="keep rows whose 'name size' contains one of these strings")
    args = ap.parse_args()
    xp = get_backend(args.device)
    recorder = InputRecorder()
    print(f"{'case':30} {'size':18} {'cells':>9} {'raw s':>8} {'model s':>8} "
          f"{'overhead':>14} {'result s':>9} {'dk':>8} {'flux':>8} {'inputs':>7} {'its':>5}")
    for name, label, cells, model_call, raw_call in cases(args.size, args.device):
        if args.cases and not any(c in f"{name} {label}" for c in args.cases):
            continue
        raw_call, model_call = recorder.tagged("raw", raw_call), recorder.tagged("model", model_call)
        if args.interleave:
            (t_raw, raw), (t_mod, res) = interleaved_times(raw_call, model_call, args.repeat, xp)
        else:
            t_raw, raw = best_time(raw_call, args.repeat, xp)
            t_mod, res = best_time(model_call, args.repeat, xp)
        same_inputs, seen = recorder.same_inputs()
        same_its = (raw.outer_iterations, raw.inner_iterations) == (
            res.outer_iterations, res.inner_iterations)
        t_res = result_time(res, args.repeat)
        raw_flux = np.asarray(raw.flux_numpy if hasattr(raw, "flux_numpy") else raw.flux)
        dk = abs(res.k_eff - raw.k_eff)
        dflux = float(np.abs(res.flux.reshape(-1) - raw_flux.reshape(-1)).max()
                      / np.abs(raw_flux).max())
        over = t_mod - t_raw
        row = dict(case=name, size=label, cells=cells, device=args.device, raw_s=t_raw,
                   model_s=t_mod, overhead_s=over, overhead_pct=100 * over / t_raw,
                   result_s=t_res, dk=dk, dflux_rel=dflux, k=res.k_eff,
                   same_inputs=same_inputs, same_iterations=same_its,
                   interleaved=args.interleave, repeat=args.repeat)
        if not same_inputs:
            row["raw_inputs"], row["model_inputs"] = sorted(seen["raw"]), sorted(seen["model"])
        print("ROW " + json.dumps(row))
        print(f"{name:30} {label:18} {cells:>9,} {t_raw:>8.3f} {t_mod:>8.3f} "
              f"{over:>+7.3f} {100 * over / t_raw:>+5.1f}% {t_res:>9.4f} {dk:>8.1e} {dflux:>8.1e} "
              f"{'same' if same_inputs else 'DIFF':>7} {'same' if same_its else 'DIFF':>5}",
              flush=True)


TOL = dict(tol_k=1e-8, tol_source=1e-7)

if __name__ == "__main__":
    main()
