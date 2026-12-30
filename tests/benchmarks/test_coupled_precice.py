"""The preCICE coupling against the internal one.

Run these in the environment that has pyprecice (they skip elsewhere):

    conda run -n garnet-precice python -m pytest tests/benchmarks/test_coupled_precice.py

Three tiers, in increasing strength and decreasing sharpness:

* **the mapping is the identity** -- what crosses preCICE must be bit-exact.
  Both participants define the same vertex set, so nearest-neighbour maps every
  vertex to itself at distance zero. Asserted exactly, because anything else
  means the two processes built different meshes, and preCICE will not say so:
  it will map each vertex to a nearby wrong cell and the coupling silently
  becomes a smoother.
* **the same fixed-point iteration** -- with preCICE's constant relaxation and
  the internal driver's ``relaxation=`` set to the same value, the two are the
  same map from the same start, so they must agree ITERATE BY ITERATE, not just
  at the end. Two different iterations can share a fixed point; only a lockstep
  comparison localizes a discrepancy to the step where it appears.
* **the same fixed point under different accelerators** -- IQN-ILS against
  Anderson. Here only the converged answer is comparable, and the interesting
  number besides is the iteration count.
"""

import csv
import os
import subprocess
import sys
import time

import numpy as np
import pytest

precice = pytest.importorskip("precice")

from garnet.benchmarks.hpmr import build_hpmr2d
from garnet.benchmarks.hpmr_thermal import build_hpmr_coupling
from garnet.coupling import CoupledSolver

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(REPO, "examples", "precice")
REFINE, DRUM_DEG = 3, 180.0
RELAXATION = 0.5          # must equal the value in precice-config.xml


def run_participants(tmp_path, config="precice-config.xml", extra=(), timeout=900,
                     refine=REFINE):
    """Launch both participants and return their per-iteration traces."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [EXAMPLES, REPO] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    common = ["--refine", str(refine), "--drum-deg", str(DRUM_DEG),
              "--groups", "2", "--config", os.path.join(EXAMPLES, config),
              *extra]
    # to files: a pipe nobody reads blocks the participant after 64 kB, and the
    # other one then waits for it
    procs, logs = {}, {name: tmp_path / f"{name}.log" for name in ("neutronics", "thermal")}
    for name, path in logs.items():
        with open(path, "w") as log:
            procs[name] = subprocess.Popen(
                [sys.executable, os.path.join(EXAMPLES, f"{name}.py"),
                 "--csv", f"{name}.csv", *common],
                cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT)
    end = time.monotonic() + timeout
    try:
        for proc in procs.values():
            proc.wait(timeout=max(0.0, end - time.monotonic()))
    except subprocess.TimeoutExpired:                      # pragma: no cover
        for proc in procs.values():
            proc.kill()
            proc.wait()
        pytest.fail(f"not finished after {timeout} s\n" + "\n".join(
            f"{name}:\n{path.read_text()[-3000:]}" for name, path in logs.items()))
    out = {name: path.read_text() for name, path in logs.items()}
    for name, proc in procs.items():
        assert proc.returncode == 0, f"{name} failed:\n{out[name]}"

    traces = {"workdir": str(tmp_path)}
    for name in procs:
        with open(os.path.join(tmp_path, f"{name}.csv")) as fh:
            traces[name] = list(csv.DictReader(fh))
    assert traces["neutronics"], "no iterations recorded"
    # 200 is max-iterations: the convergence limits are below what the solves hold
    assert len(traces["neutronics"]) < 60
    return traces


def internal_run(refine=REFINE, nz=0, **solve_kwargs):
    if nz:
        from garnet.benchmarks.hpmr import build_hpmr3d
        p = build_hpmr3d(refine=refine, nz=nz, drum_angle_deg=DRUM_DEG,
                         absorber="polar")
    else:
        p = build_hpmr2d(refine=refine, drum_angle_deg=DRUM_DEG, absorber="polar")
    ctx = build_hpmr_coupling(p, warm_start=False)
    return CoupledSolver(ctx).solve(**solve_kwargs)


def recording_internal_run(monkeypatch, **kwargs):
    """``internal_run``, also returning, per coupling iteration, the peak of the
    temperature the neutronics was evaluated at and the peak of the
    conduction response G(T) -- the two quantities the participants' traces
    record as the neutronics and the thermal ``T_max``."""
    import garnet.coupling as coupling

    original = coupling.coupled_map
    peaks = []

    def recording(temperature, ctx):
        t_new, info = original(temperature, ctx)
        peaks.append((float(np.max(temperature)), float(np.max(t_new))))
        return t_new, info

    monkeypatch.setattr(coupling, "coupled_map", recording)
    result = internal_run(**kwargs)
    return result, np.array(peaks)


def write_lockstep_record(traces, internal, peaks, record, label):
    """Write both couplings' per-iteration histories next to the participants'
    traces (``lockstep.csv``) and the worst differences into the junit record
    (testsuite properties ``<label>_*``), so the lockstep agreement can be
    audited from the kept output and not only from a pass/fail."""
    rows, thermal = traces["neutronics"], traces["thermal"]
    k_p = np.array([float(r["k_eff"]) for r in rows])
    k_i = np.array(internal.k_history, dtype=float)
    tin_p = np.array([float(r["T_max"]) for r in rows])
    tout_p = np.array([float(r["T_max"]) for r in thermal])
    path = os.path.join(traces["workdir"], "lockstep.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iteration", "k_precice", "k_internal", "dk",
                    "T_max_in_precice", "T_max_in_internal",
                    "T_max_out_precice", "T_max_out_internal"])
        n = min(len(k_p), len(k_i), len(peaks))
        for j in range(n):
            w.writerow([j + 1, f"{k_p[j]:.12f}", f"{k_i[j]:.15f}",
                        f"{k_i[j] - k_p[j]:.3e}",
                        f"{tin_p[j]:.9f}", f"{peaks[j, 0]:.12f}",
                        f"{tout_p[j]:.9f}", f"{peaks[j, 1]:.12f}"])
    n = min(len(k_p), len(k_i), len(peaks))
    dk = np.abs(k_i[:n] - k_p[:n])
    dt_in = np.abs(peaks[:n, 0] - tin_p[:n])
    dt_out = np.abs(peaks[:n, 1] - tout_p[:n])
    record(f"{label}_record", path)
    record(f"{label}_iterations", f"precice {len(k_p)}, internal {len(k_i)}")
    record(f"{label}_max_dk", f"{dk.max():.3e}")
    record(f"{label}_max_dTmax_in_K", f"{dt_in.max():.3e}")
    record(f"{label}_max_dTmax_out_K", f"{dt_out.max():.3e}")
    print(f"lockstep record {path}: max|dk| {dk.max():.3e}, "
          f"max|dT_max| in {dt_in.max():.3e} K, out {dt_out.max():.3e} K")
    return dk, dt_in, dt_out


#: Lockstep tolerance on the peak temperatures, K. The traces print T to 1e-9 K
#: and both sides apply omega*G + (1-omega)*T in double precision (preCICE in
#: C++, the internal driver in numpy); measured agreement (WSL CPU, 2026-12-04,
#: 2-D and 3-D, 33 iterations each): <= 4.9e-10 K, the CSV rounding, with
#: |dk| <= 4.9e-13. The k check sees a uniform offset dT added to G(T) only as
#: dk = 2.05e-5 dT/K, so it passes any offset below 4.9e-6 K; 1e-6 K on the
#: peaks is 2000x the measured agreement and catches what k cannot.
#: Broken on purpose (internal driver rerun against the kept traces): G(T)
#: offset +1e-5 K fails k 2x and T 10x, +1e-6 K fails T only (1.0x), +1e-7 K
#: passes both; relaxation 0.501 instead of 0.5 fails k 119x, T 140-20000x;
#: evaluated and response peaks swapped (an off-by-one between the neutronics
#: and thermal T_max) fails T 2e7x with k unchanged.
T_LOCKSTEP_K = 1e-6


@pytest.fixture(scope="module")
def constant_relaxation_run(tmp_path_factory):
    return run_participants(tmp_path_factory.mktemp("precice_const"))


def test_the_mapping_across_precice_is_exact(constant_relaxation_run):
    """Power written by the neutronics == power read by the thermal side, to
    the last bit, at every iteration."""
    n = constant_relaxation_run["neutronics"]
    t = constant_relaxation_run["thermal"]
    assert len(n) == len(t)
    written = [row["power_max"] for row in n]
    read = [row["power_max"] for row in t]
    assert written == read


def test_both_participants_see_the_same_iteration_count(constant_relaxation_run):
    n, t = constant_relaxation_run["neutronics"], constant_relaxation_run["thermal"]
    assert [r["iteration"] for r in n] == [r["iteration"] for r in t]


def test_lockstep_with_the_internal_driver(constant_relaxation_run, monkeypatch,
                                          record_testsuite_property):
    """The sharp one: same relaxation, same start, same Gauss-Seidel order, so
    the two couplings must walk the same path and not merely reach the same
    end. Compared iterate by iterate: k, the peak of the temperature each
    neutronics solve was evaluated at (the relaxed iterate), and the peak of
    the conduction response G(T) (the thermal participant's output)."""
    traces = constant_relaxation_run
    rows = traces["neutronics"]
    n_iter = len(rows)
    internal, peaks = recording_internal_run(
        monkeypatch, tol=0.0, max_iter=n_iter, relaxation=RELAXATION,
        anderson_depth=0)
    dk, dt_in, dt_out = write_lockstep_record(traces, internal, peaks,
                                              record_testsuite_property, "lockstep_2d")
    assert len(internal.k_history) == n_iter
    assert len(traces["thermal"]) == n_iter

    # Tolerance set by the inner eigen solve, not by the coupling: both sides
    # converge k only to tol_k, so agreement below that is not meaningful.
    assert dk.max() < 1e-10, f"worst at iteration {int(dk.argmax()) + 1}: {dk.max():.3e}"
    # The path must actually move, or matching it would prove nothing.
    assert np.ptp(peaks[:, 0]) > 1.0
    assert dt_in.max() < T_LOCKSTEP_K, (
        f"evaluated T_max: worst at iteration {int(dt_in.argmax()) + 1}: "
        f"{dt_in.max():.3e} K")
    assert dt_out.max() < T_LOCKSTEP_K, (
        f"G(T) T_max: worst at iteration {int(dt_out.argmax()) + 1}: "
        f"{dt_out.max():.3e} K")


def test_the_energy_balance_holds_in_the_external_coupling(constant_relaxation_run):
    """The conduction solver's exact invariant must survive being driven from
    another process -- i.e. the power that crossed preCICE is the power that
    was actually deposited."""
    for row in constant_relaxation_run["thermal"]:
        assert float(row["balance"]) < 1e-10
    last = constant_relaxation_run["thermal"][-1]
    p = build_hpmr2d(refine=REFINE, drum_angle_deg=DRUM_DEG, absorber="polar")
    ctx = build_hpmr_coupling(p)
    assert float(last["source_watts"]) == pytest.approx(ctx.total_power, rel=1e-9)


def test_quasi_newton_reaches_the_same_fixed_point(tmp_path):
    """IQN-ILS takes a different path, so only the destination is comparable --
    and it must be the same destination, much sooner."""
    traces = run_participants(tmp_path, config="precice-config-iqnils.xml")
    rows = traces["neutronics"]
    k_qn = float(rows[-1]["k_eff"])

    internal = internal_run(tol=1e-9, anderson_depth=5)
    assert internal.converged
    assert k_qn == pytest.approx(internal.k_eff, abs=2e-8)

    t_qn = float(traces["thermal"][-1]["T_max"])
    assert t_qn == pytest.approx(internal.peak_temperature, abs=1e-4)

    constant = internal_run(tol=1e-9, relaxation=RELAXATION, anderson_depth=0)
    assert len(rows) < constant.iterations


@pytest.mark.slow
def test_lockstep_on_the_extruded_core(tmp_path, monkeypatch, record_testsuite_property):
    """The same lockstep check in 3D, where the coupling mesh carries a z
    coordinate and the config is dimensions="3". Coarse (refine 2, nz 10,
    2-group) so it stays a structural test rather than a physics run."""
    traces = run_participants(tmp_path, config="precice-config-3d.xml",
                              extra=["--nz", "10"], refine=2, timeout=1800)
    rows = traces["neutronics"]
    internal, peaks = recording_internal_run(
        monkeypatch, refine=2, nz=10, tol=0.0, max_iter=len(rows),
        relaxation=RELAXATION, anderson_depth=0)
    dk, dt_in, dt_out = write_lockstep_record(traces, internal, peaks,
                                              record_testsuite_property, "lockstep_3d")
    assert len(internal.k_history) == len(rows)
    assert dk.max() < 1e-10, f"worst at iteration {int(dk.argmax()) + 1}"
    assert dt_in.max() < T_LOCKSTEP_K and dt_out.max() < T_LOCKSTEP_K, (
        f"T_max: {dt_in.max():.3e} K in, {dt_out.max():.3e} K out")
    assert [r["power_max"] for r in rows] == [r["power_max"] for r in traces["thermal"]]
