"""Model API P5 (2026-12-08): branch alignment.

* ``stepper()`` returns the checkpointable stepper of ``transient()``
  (diffusion, SP_N/SDP_N, S_N); stepping it equals ``transient()`` bit for
  bit (a stepper that drops ``time=`` misses by 2e-2), and a restore (in memory, or from bytes into a fresh stepper) gives
  the bit-identical state of never having taken the discarded step.
* ``precice_participant`` / ``moose_app`` wrap that stepper in the coupling
  adapters on the model's cells: an implicit coupling that repeats every
  window ends on the plain march; a MOOSE backup/restore repeats a solve
  exactly. Broken on purpose: an adapter that ignores the read-checkpoint
  marches past its windows.
* ``CouplingContext.warm_state`` / ``restore_warm_state`` replace the private
  fields the preCICE example used.
* ``steady(method="sn-2d1d", transport=SN2D1D(...))`` on an extruded
  TriReactor and a 3-D Model equals the hand-built 2D/1D solvers; laws they
  cannot represent raise.

The S_N and 2D/1D cases run on GARNET_TEST_DEVICE (a GH200 job sets "gpu").
On a GPU the model and the hand-built call are the same solver on the same
arrays, but atomic additions make two GPU runs differ at round-off, and the
outer iteration carries that difference up to its stopping tolerance: the
2D/1D fluxes differed by up to 4.4e-9 relative (GH200 job 688058, k
identical to 1e-9). On a GPU the comparison is therefore to the solver's
source tolerance (1e-7) instead of bit for bit; the broken variants miss by
more than 1000 pcm.
"""

import os

import numpy as np
import pytest

from garnet import (SN, SN2D1D, AdaptiveBDF, AdaptiveFTM, CartSN2D1DSolver, HexLattice,
                    Kinetics,
                    Material, Model,
                    PWR_TWO_GROUP, ThermalMaterial, TimeControl, TriSN2D1DSolver)
from garnet.backend import asnumpy
from garnet.coupling_backends import CellFieldMap, fission_rate_density

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
FUEL = PWR_TWO_GROUP
HOT = FUEL.replace(sigma_a=FUEL.sigma_a * [1.0, 0.998])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
STEP = dict(tol_step=1e-10)
DT = 0.01
TOL = dict(tol_k=1e-8, tol_source=1e-7)


def _same(a, b):
    a, b = np.asarray(asnumpy(a)), np.asarray(asnumpy(b))
    if DEVICE == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=TOL["tol_source"],
                                   atol=1e-12 * np.abs(b).max())


def _same_tri(a, b):
    """_same for the triangular 2D/1D path, which is not deterministic on the
    CPU: two builds in one process differ by up to 4e-12 on an AMD Zen 5
    (issue #6) and 9e-10 on Grace; bit-equal on an Intel x86 and on the GPU.
    Compared to 1e-9 on every platform; the source is open
    (docs/model_api_expansion_plan.md, T7 notes)."""
    a, b = np.asarray(asnumpy(a)), np.asarray(asnumpy(b))
    rtol = 1e-9 if DEVICE == "cpu" else TOL["tol_source"]     # the GPU: as _same
    np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-12 * np.abs(b).max())


def _hot(t):
    return {FUEL.name: HOT} if t > 0 else {}


def _model():
    return (Model(size=(40.0, 40.0), cells=(8, 8)).fill(REFL)
            .add_box(FUEL, x=(0, 25), y=(0, 25)).set_boundary("vacuum").set_kinetics(KIN))


def _lattice_core():
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .set_kinetics(KIN).build())


CASES = {
    "diffusion-be": (_model, dict(method="diffusion"), "cpu"),
    "diffusion-bdf2": (_model, dict(method="diffusion", time=TimeControl(scheme="bdf2")), "cpu"),
    "sp3": (_model, dict(method="sp3"), "cpu"),
    "sdp3": (_model, dict(method="sdp3"), "cpu"),
    "sdp1": (_model, dict(method="sdp1"), "cpu"),
    "sn-tri": (_lattice_core, dict(method="sn", transport=SN(n_polar=2, n_azi=4)), DEVICE),
}


# ------------------------------------------------------------------ steppers
@pytest.mark.parametrize("case", list(CASES))
def test_stepping_the_stepper_is_the_transient(case):
    make, kw, device = CASES[case]
    model = make()
    whole = model.transient(3 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)
    stepper = model.stepper(3 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)
    assert stepper.time == 0.0
    for _ in range(3):
        stepper.advance(DT)
    result = stepper.result()
    _same(result.times, whole.times)
    _same(result.power, whole.power)
    assert whole.power[-1] > 1.01                        # the step does something


@pytest.mark.parametrize("case", ["diffusion-bdf2", "sdp3", "sn-tri"])
def test_rollback_and_restart_from_bytes_are_exact(case):
    make, kw, device = CASES[case]
    model = make()

    def fresh():
        return model.stepper(4 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)

    stepper = fresh()
    stepper.advance(DT)
    stepper.advance(DT)
    snapshot, data = stepper.save_state(), stepper.state_to_bytes()
    stepper.advance(DT)
    taken = np.array(stepper.result().power)
    stepper.restore_state(snapshot)
    assert stepper.time == pytest.approx(2 * DT)
    stepper.advance(DT)
    np.testing.assert_array_equal(stepper.result().power, taken)
    restarted = fresh()
    restarted.restore_state(restarted.state_from_bytes(data))
    restarted.advance(DT)
    np.testing.assert_array_equal(restarted.result().power, taken)
    # Broken on purpose: advancing again without the restore is another state.
    stepper.advance(DT)
    assert len(stepper.result().power) == len(taken) + 1


def test_stepper_inputs_reach_the_materials():
    model = _model()

    def materials(t, inputs):
        hot = t > 0 and float(np.mean(inputs.get("temperature", [0.0]))) > 500.0
        return {FUEL.name: HOT} if hot else {}

    stepper = model.stepper(3 * DT, DT, materials_at=materials, with_inputs=True,
                            device="cpu", **STEP)
    stepper.set_input("temperature", np.full(model.grid.shape, 600.0))
    for _ in range(3):
        stepper.advance(DT)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device="cpu", **STEP)
    np.testing.assert_array_equal(stepper.result().power, whole.power)
    with pytest.raises(ValueError, match="materials_at"):
        model.stepper(DT, DT, at=lambda t: None, with_inputs=True)


@pytest.mark.parametrize("kw,error,match", [
    (dict(method="sn", time=TimeControl(adaptive=AdaptiveFTM())), NotImplementedError,
     "FTM"),
    (dict(method="sp3", time=TimeControl(scheme="bdf3", startup="graded")), ValueError,
     "stepper.restart"),
    (dict(initial_steady=object()), TypeError, "solver Result"),
    (dict(time_scheme="bdf2"), TypeError, "TimeControl"),
])
def test_stepper_refusals(kw, error, match):
    with pytest.raises(error, match=match):
        _model().stepper(DT, DT, materials_at=_hot, device="cpu", **kw)


# ------------------------------------------- stepper parity (2026-12-10)
# Every method's stepper takes adaptive BDF windows and initial_steady (the
# transport steppers refused both, sdp1 had none).
ADAPTIVE = TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-4))
WINDOWED = {
    "sp3": (_model, dict(method="sp3"), "cpu"),
    "sdp1": (_model, dict(method="sdp1"), "cpu"),
    "sn-tri": (_lattice_core, dict(method="sn", transport=SN(n_polar=2, n_azi=4)), DEVICE),
}


def _windowed(case, n=3):
    make, kw, device = WINDOWED[case]
    model = make()
    stepper = model.stepper(n * DT, DT, materials_at=_hot, device=device, time=ADAPTIVE,
                            **kw, **STEP)
    return model, stepper


@pytest.mark.parametrize("case", list(WINDOWED))
def test_adaptive_window_stepper_is_the_transient_with_restarts_at_the_windows(case):
    """advance(DT) is a coupling window: the controller's steps inside it,
    the BDF history restarted at each window start. So three windows equal
    transient() with events at the window ends -- the same steps, orders,
    rejections and power, bit for bit; several steps per window."""
    model, stepper = _windowed(case)
    for _ in range(3):
        stepper.advance(DT)
    assert stepper.time == pytest.approx(3 * DT, abs=1e-15)
    got = stepper.result()
    make, kw, device = WINDOWED[case]
    whole = model.transient(3 * DT, DT, materials_at=_hot, device=device, time=ADAPTIVE,
                            event_times=[DT, 2 * DT], **kw, **STEP).raw
    _same(got.times, whole.times)
    _same(got.power, whole.power)
    assert got.rejected_steps == whole.rejected_steps
    assert list(got.time_orders) == list(whole.time_orders)
    assert len(got.times) > 3 + 1                       # adaptive steps inside windows
    assert whole.power[-1] > 1.01
    # Broken on purpose: windows without the restart are another march.
    _, plain = _windowed(case)
    plain.restart_windows = False
    for _ in range(3):
        plain.advance(DT)
    assert list(plain.result().time_orders) != list(got.time_orders)


@pytest.mark.parametrize("case", ["sp3", "sn-tri"])
def test_adaptive_window_rollback_and_bytes_restart_are_exact(case, monkeypatch):
    """A window's checkpoint holds the controller's state (next width,
    rejection streak, histories, diagnostics) with the stepper's: restore and
    redo, or restart a fresh stepper from the bytes, and the march is the
    uninterrupted one. Broken on purpose: a checkpoint without the
    controller's state misses."""
    _, ref = _windowed(case)
    for _ in range(3):
        ref.advance(DT)
    taken = np.array(ref.result().power)
    _, stepper = _windowed(case)
    stepper.advance(DT)
    snapshot, data = stepper.save_state(), stepper.state_to_bytes()
    stepper.advance(DT)                                  # a window to discard
    stepper.restore_state(snapshot)
    stepper.advance(DT)
    stepper.advance(DT)
    np.testing.assert_array_equal(stepper.result().power, taken)
    _, fresh = _windowed(case)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(DT)
    fresh.advance(DT)
    np.testing.assert_array_equal(fresh.result().power, taken)
    from garnet.time_march import AdaptiveMarch
    monkeypatch.setattr(AdaptiveMarch, "_STATE", ())
    _, broken = _windowed(case)
    broken.advance(DT)
    snapshot = broken.save_state()
    broken.advance(DT)
    broken.restore_state(snapshot)
    broken.advance(DT)
    broken.advance(DT)
    assert not np.array_equal(np.array(broken.result().power), taken)


@pytest.mark.parametrize("method", ["diffusion", "sp3"])
def test_stepper_starts_from_initial_steady(method):
    """initial_steady for every stepper, checked as transient() checks it:
    the stepper started from a steady result equals transient() started from
    it, bit for bit; one of another problem is refused."""
    model = _model()
    steady = model.steady(method, device="cpu", keep_solver=True, **TOL)
    stepper = model.stepper(3 * DT, DT, materials_at=_hot, device="cpu", method=method,
                            initial_steady=steady, **STEP)
    for _ in range(3):
        stepper.advance(DT)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device="cpu", method=method,
                            initial_steady=steady, **STEP)
    np.testing.assert_array_equal(stepper.result().power, whole.power)
    other = model.with_materials({FUEL.name: HOT}).steady(method, device="cpu",
                                                          keep_solver=True, **TOL)
    with pytest.raises(ValueError, match="time-zero"):
        model.stepper(3 * DT, DT, materials_at=_hot, device="cpu", method=method,
                      initial_steady=other, **STEP)


# ------------------------------ self-contained checkpoints (2026-12-10)
# A MOOSE-GARNET disk restart restored a checkpoint onto a fresh stepper
# initialized from other temperatures and continued another transient: k0 (the
# t = 0 eigenvalue every step divides the fission source by) and the other
# initialize()-derived state were not in the checkpoint. They are now; the
# bytes carry a format number and a problem fingerprint.
RESTART = {
    "diffusion-bdf2": (_model, dict(method="diffusion", time=TimeControl(scheme="bdf2")), "cpu"),
    "diffusion-adaptive": (_model, dict(method="diffusion", time=ADAPTIVE), "cpu"),
    "sp3": (_model, dict(method="sp3", time=TimeControl(scheme="bdf2")), "cpu"),
    "sp3-adaptive": (_model, dict(method="sp3", time=ADAPTIVE), "cpu"),
    "sn-tri": (_lattice_core, dict(method="sn", transport=SN(n_polar=2, n_azi=4)), DEVICE),
}


def _temperature_feedback(start_temperature):
    """materials_at(t, inputs): fuel absorption follows the "temperature"
    input; before any input arrives (the t = 0 steady state of initialize())
    the fuel sits at ``start_temperature``. The same Material objects while
    the temperature is unchanged."""
    cache = {}

    def materials(t, inputs):
        temperature = (float(np.mean(inputs["temperature"])) if "temperature" in inputs
                       else start_temperature)
        if temperature not in cache:
            scale = 1.0 + 4e-5 * (temperature - 600.0)
            cache[temperature] = {FUEL.name: FUEL.replace(sigma_a=FUEL.sigma_a * [1.0, scale])}
        return cache[temperature]
    return materials


def _coupled(case, start_temperature, dt=DT, n=4):
    make, kw, device = RESTART[case]
    model = make()
    stepper = model.stepper(n * DT, dt, materials_at=_temperature_feedback(start_temperature),
                            with_inputs=True, device=device, **kw, **STEP)
    return model, stepper


def _window(stepper, temperature):
    stepper.set_input("temperature", np.full(stepper_shape(stepper), temperature))
    stepper.advance(DT)


def stepper_shape(stepper):
    return tuple(stepper.solver.grid.shape)


@pytest.mark.parametrize("case", list(RESTART))
def test_checkpoint_restores_onto_a_stepper_initialized_from_other_inputs(case):
    """Two windows, the bytes, two more windows: the uninterrupted march. A
    fresh stepper initialized at another temperature (and, adaptive, another
    first width) restores the bytes and continues: the same power trace, bit
    for bit (on a GPU to rounding: another solver object adds up in another
    order, 9e-15) -- its own k0 replaced by the saved one."""
    temperatures = (700.0, 720.0, 690.0, 710.0)
    _, first = _coupled(case, 600.0)
    for temperature in temperatures[:2]:
        _window(first, temperature)
    data = first.state_to_bytes()
    for temperature in temperatures[2:]:
        _window(first, temperature)
    taken = np.array(first.result().power)
    k0 = first.result().k0
    adaptive = "adaptive" in case
    _, fresh = _coupled(case, 650.0, dt=DT / 2 if adaptive else DT)
    assert fresh.result().k0 != k0                 # initialized from other inputs
    fresh.restore_state(fresh.state_from_bytes(data))
    for temperature in temperatures[2:]:
        _window(fresh, temperature)
    rtol = 0.0 if RESTART[case][2] == "cpu" else 1e-13
    np.testing.assert_allclose(np.array(fresh.result().power), taken, rtol=rtol, atol=0)
    assert fresh.result().k0 == k0


@pytest.mark.parametrize("case", ["sp3", "sn-tri"])
def test_broken_checkpoint_without_k0_continues_another_transient(case, monkeypatch):
    """Broken on purpose -- the reported bug: a checkpoint without k0
    restored onto a stepper initialized at another temperature continues
    with the replacement's k0, and the power trace parts."""
    from garnet.kinetics_stepper import KineticsStepper
    temperatures = (700.0, 720.0, 690.0, 710.0)
    _, first = _coupled(case, 600.0)
    for temperature in temperatures[:2]:
        _window(first, temperature)
    data = first.state_to_bytes()
    for temperature in temperatures[2:]:
        _window(first, temperature)
    taken = np.array(first.result().power)
    _, fresh = _coupled(case, 650.0)
    stepper_cls = type(getattr(fresh, "inner", fresh))
    keys = tuple(k for k in stepper_cls._STATE_KEYS if k != "k0")
    assert issubclass(stepper_cls, KineticsStepper) and len(keys) < len(stepper_cls._STATE_KEYS)
    monkeypatch.setattr(stepper_cls, "_STATE_KEYS", keys)
    fresh.restore_state(fresh.state_from_bytes(data))
    for temperature in temperatures[2:]:
        _window(fresh, temperature)
    assert np.max(np.abs(np.array(fresh.result().power) / taken - 1)) > 1e-9


def test_checkpoint_bytes_of_another_problem_or_format_are_refused():
    """The header: bytes of another stepper or method, and bytes without a
    header (before format 1), are refused, naming what differs."""
    import pickle
    _, diffusion = _coupled("diffusion-bdf2", 600.0)
    _, sp3 = _coupled("sp3", 600.0)
    with pytest.raises(ValueError, match="another problem"):   # first field: adaptive
        sp3.state_from_bytes(diffusion.state_to_bytes())
    sdp3 = _model().stepper(4 * DT, DT, materials_at=_hot, device="cpu", method="sdp3",
                            time=TimeControl(scheme="bdf2"), **STEP)
    with pytest.raises(ValueError, match="another problem: order"):
        sdp3.state_from_bytes(sp3.state_to_bytes())
    with pytest.raises(ValueError, match="header"):
        sp3.state_from_bytes(pickle.dumps({"_t": 0.0}))


# --------------------------------------------------------- coupling adapters
class TwoPassParticipant:
    """A serial-implicit preCICE stand-in that repeats every window once: the
    first pass ends with a read-checkpoint, the second is accepted. It
    hands out a uniform temperature and keeps what it is written."""

    def __init__(self, window, n_windows, dims, temperature=600.0):
        self.window, self.n_windows, self.dims = window, n_windows, dims
        self.temperature, self.written = temperature, []

    def get_mesh_dimensions(self, mesh):
        return self.dims

    def set_mesh_vertices(self, mesh, coords):
        self.n = len(coords)
        return np.arange(self.n)

    def requires_initial_data(self):
        return False

    def initialize(self):
        self.w, self.passes = 0, 0
        self._write, self._read, self._complete = True, False, False

    def is_coupling_ongoing(self):
        return self.w < self.n_windows

    def requires_writing_checkpoint(self):
        out, self._write = self._write, False
        return out

    def requires_reading_checkpoint(self):
        return self._read

    def is_time_window_complete(self):
        return self._complete

    def get_max_time_step_size(self):
        return self.window

    def read_data(self, mesh, name, ids, dt):
        return np.full(self.n, self.temperature)

    def write_data(self, mesh, name, ids, values):
        self.written.append(np.array(values, dtype=float))

    def advance(self, dt):
        self.passes += 1
        if self.passes == 1:
            self._read, self._complete = True, False
        else:
            self.passes, self._read, self._complete = 0, False, True
            self._write, self.w = True, self.w + 1

    def finalize(self):
        pass


def _materials(t, inputs):
    hot = t > 0 and float(np.mean(inputs.get("temperature", [0.0]))) > 500.0
    return {FUEL.name: HOT} if hot else {}


def _precice(broken=False):
    model = _model()
    stepper = model.stepper(3 * DT, DT, materials_at=_materials, with_inputs=True,
                            device="cpu", **STEP)
    fake = TwoPassParticipant(DT, 3, model.field_map().dim)
    adapter = model.precice_participant(fake, stepper, mesh="Neutronics-Mesh",
                                        reads={"Temperature": "temperature"})
    if broken:                               # the read-checkpoint ignored
        adapter.controller.restore = lambda label="window": None
    windows = adapter.run()
    return model, stepper, fake, windows


def test_precice_participant_repeats_windows_and_ends_on_the_plain_march():
    model, stepper, fake, windows = _precice()
    assert [w.iterations for w in windows] == [2, 2, 2]
    assert stepper.time == pytest.approx(3 * DT)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device="cpu", **STEP)
    np.testing.assert_array_equal(stepper.result().power, whole.power)
    # what it wrote last is the fission rate density on the model's cells
    np.testing.assert_array_equal(fake.written[-1],
                                  model.field_map().gather(fission_rate_density(stepper)))
    assert isinstance(model.field_map(), CellFieldMap) and fake.n == 64


def test_broken_adapter_without_restore_marches_past_its_windows():
    _, stepper, _, _ = _precice(broken=True)
    assert stepper.time == pytest.approx(6 * DT)


def test_moose_app_backup_and_restore_repeat_a_solve():
    model = _model()
    stepper = model.stepper(2 * DT, DT, materials_at=_materials, with_inputs=True,
                            device="cpu", **STEP)
    app = model.moose_app(stepper, fields_in={"temperature": "temperature"},
                          fields_out={"power": fission_rate_density})
    app.initial_setup()
    hot = np.full(app.field_map.n, 600.0)
    backup = app.backup()
    app.sync_to_app("temperature", hot)
    app.external_solve(DT)
    first = app.sync_from_app("power")
    app.restore(backup)
    assert app.time == 0.0
    app.sync_to_app("temperature", hot)
    app.external_solve(DT)
    np.testing.assert_array_equal(app.sync_from_app("power"), first)
    with pytest.raises(TypeError, match="stepper"):
        model.moose_app(object())
    other = Model(size=(40.0, 40.0), cells=(4, 4)).fill(FUEL).set_kinetics(KIN)
    with pytest.raises(ValueError, match="grid"):
        other.moose_app(stepper)


def test_warm_state_is_public():
    from garnet.coupling import CoupledSolver
    reactor = (HexLattice(pitch=10.0, refine=1).set_disk(1, FUEL).set_ring(2, REFL).build())
    reactor.configure_thermal(
        {FUEL.name: ThermalMaterial(conductivity=0.25, sink_coeff=0.02, sink_temperature=600.0,
                                    heat_capacity=2.5),
         REFL.name: ThermalMaterial(conductivity=0.35, heat_capacity=2.0)},
        total_power=1.0e4, ambient_temperature=600.0)
    ctx = reactor.coupling_context(device="cpu")
    assert ctx.warm_state() == (None, 1.0)
    CoupledSolver(ctx).solve()
    snapshot = ctx.warm_state()
    assert snapshot[0] is not None and snapshot[1] != 1.0
    ctx.reset_state()
    assert ctx.warm_state() == (None, 1.0)
    ctx.restore_warm_state(snapshot)
    assert ctx.warm_state()[0] is snapshot[0] and ctx.warm_state()[1] == snapshot[1]
    example = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "precice",
                           "neutronics.py")
    text = open(example).read()
    assert "ctx._state" not in text and "ctx.warm_state()" in text


# ---------------------------------------------------------------------- 2D/1D
QUAD = SN2D1D(n_polar=2, n_azi=4)


def _extruded(boundary="vacuum"):
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .extrude(40.0, 4, boundary=boundary).build())


def _cartesian3d():
    return (Model(size=(40.0, 40.0, 40.0), cells=(8, 8, 4)).fill(REFL)
            .add_box(FUEL, x=(10, 30), y=(10, 30), z=(10, 30)).set_boundary("vacuum"))


def test_tri_2d1d_is_the_hand_built_solver():
    reactor = _extruded()
    result = reactor.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    raw = TriSN2D1DSolver(reactor.grid, reactor.materials, reactor.material_map,
                          active=reactor.active, axial_bc="vacuum", n_polar=2, n_azi=4,
                          device=DEVICE).solve(**TOL)
    assert result.method == "sn-2d1d" and raw.n_sweeps > 0
    # the sweep count follows the iterates: not compared (issue #6)
    _same_tri(result.k_eff, raw.k_eff)
    _same_tri(result.flux, np.asarray(asnumpy(raw.flux)).reshape(result.flux.shape))
    # Broken on purpose: reflective axial faces instead of the model's vacuum.
    reflected = _extruded("reflective").steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    assert abs(1 / reflected.k_eff - 1 / raw.k_eff) * 1e5 > 1000
    # the axial closure passes through
    sp3 = reactor.steady("sn-2d1d", device=DEVICE, transport=SN2D1D(n_polar=2, n_azi=4,
                                                                     axial="sp3"), **TOL)
    raw_sp3 = TriSN2D1DSolver(reactor.grid, reactor.materials, reactor.material_map,
                              active=reactor.active, axial_bc="vacuum", n_polar=2, n_azi=4,
                              axial_solver="sp3", device=DEVICE).solve(**TOL)
    _same_tri(sp3.k_eff, raw_sp3.k_eff)
    assert sp3.k_eff != result.k_eff


def test_cartesian_2d1d_is_the_hand_built_solver():
    model = _cartesian3d()
    result = model.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    raw = CartSN2D1DSolver(model.grid, model.materials, model._map,
                           axial_bc=("vacuum", "vacuum"), n_polar=2, n_azi=4,
                           device=DEVICE).solve(**TOL)
    _same(result.k_eff, raw.k_eff)
    _same(result.flux, np.asarray(asnumpy(raw.flux)).reshape(result.flux.shape))
    reflected = _cartesian3d().set_boundary(x="vacuum", y="vacuum", z="reflective")
    k_reflected = reflected.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL).k_eff
    assert abs(1 / k_reflected - 1 / raw.k_eff) * 1e5 > 1000


@pytest.mark.parametrize("make,kw,error,match", [
    (lambda: _cartesian3d(), dict(transport=SN(n_polar=2, n_azi=4)), TypeError, "SN2D1D"),
    (lambda: _cartesian3d(), dict(adjoint=True), NotImplementedError, "adjoint"),
    (lambda: _cartesian3d().set_boundary(x="reflective", y="vacuum", z="vacuum"), {},
     ValueError, "vacuum radial"),
    (lambda: _cartesian3d(), dict(transport=SN2D1D(scattering_order=1)), NotImplementedError,
     "isotropic"),
    (lambda: _cartesian3d(), dict(transport=SN2D1D(scheme="scb")), ValueError, "diamond"),
    (lambda: _cartesian3d(), dict(transport_region=FUEL.name), TypeError, "transport_region"),
    (lambda: _cartesian3d(), dict(solver_kwargs={"n_polar": 4}), ValueError, "SN"),
    (lambda: Model(size=(40.0, 40.0), cells=(4, 4)).fill(FUEL), {}, ValueError, "3-D"),
    (lambda: HexLattice(pitch=10.0, refine=1).set_disk(1, FUEL).build(), {}, ValueError,
     "extruded"),
])
def test_2d1d_refusals(make, kw, error, match):
    kw = dict(kw)
    transport = kw.pop("transport", QUAD)
    with pytest.raises(error, match=match):
        make().steady("sn-2d1d", device="cpu", transport=transport, **kw)


def test_sn2d1d_options_are_validated():
    with pytest.raises(ValueError, match="axial"):
        SN2D1D(axial="nodal")
    with pytest.raises(ValueError, match="n_polar"):
        SN2D1D(n_polar=0)
    assert SN2D1D(axial="sdp1", axial_discretization="nodal").solver_options() == dict(
        n_polar=3, n_azi=12, axial_solver="sdp1", axial_discretization="nodal")


@pytest.mark.parametrize("make", [_extruded, _cartesian3d], ids=["tri", "cartesian"])
def test_2d1d_stepper_is_the_transient_in_the_grid_layout(make):
    """stepper(method="sn-2d1d") is the 2D/1D transient's own stepper
    (2026-12-10; it used to be built as an SP_N stepper). Stepping equals
    transient(), and its flux, fission rate density and result are in the
    grid layout the coupling map indexes: the density has the grid's shape,
    sums to the power and is gathered by field_map(). Broken on purpose: the
    march's own stacked-plane source is not that field (triangles: another
    size, the gap rows; Cartesian: another cell order)."""
    model = make().set_kinetics(KIN)
    kw = dict(method="sn-2d1d", transport=QUAD, tol_step=1e-8)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device=DEVICE, **kw)
    stepper = model.stepper(3 * DT, DT, materials_at=_hot, device=DEVICE, **kw)
    for _ in range(3):
        stepper.advance(DT)
    result = stepper.result()
    same = _same_tri if make is _extruded else _same      # issue #6
    _same(result.times, whole.times)
    same(result.power, whole.power)
    same(result.flux, whole.raw.flux)
    assert whole.power[-1] > 1.01                        # the step does something
    shape = tuple(model.grid.shape)
    density = np.asarray(asnumpy(stepper.fission_rate_density()))
    assert density.shape == shape and stepper.flux[0].shape == shape
    assert density.sum() == pytest.approx(stepper.power, rel=1e-12)
    values = model.field_map().gather(density)
    assert values.size == model.field_map().n and values.max() > 0
    stacked = np.asarray(asnumpy(stepper._S)).reshape(-1)
    assert stacked.size != density.size or not np.array_equal(stacked, density.reshape(-1))


@pytest.mark.parametrize("axial", ["diffusion", "sdp1"])
@pytest.mark.parametrize("make", [_extruded, _cartesian3d], ids=["tri", "cartesian"])
def test_2d1d_nodal_checkpoint_continues_the_saved_march(make, axial):
    """The nodal axial closure carries a drift, nodal source moments and a
    flux copy from step to step, on the 2D/1D engine; the stepper's
    checkpoint holds them, so a rollback over discarded steps and a restore
    of the bytes onto a fresh stepper both continue the saved march bit for
    bit, as the finite-difference closure does. Without them
    (SN2D1DTransientStepper._MARCH_KEYS as SNTransientStepper's, 2026-12-11)
    the next step refitted the drift from the discarded steps' closure, or
    the fresh stepper's t = 0 one: the rollback missed the power by 5.3e-3
    (tri) and 5.3e-3 (Cartesian) with axial diffusion, 8.8e-3 and 8.0e-3
    with SDP1. With them: 0 on Cartesian planes, 6e-11 and 1e-10 on
    triangular ones, where two uninterrupted marches of two builds already
    differ by 4e-12 on the same machine."""
    model = make().set_kinetics(KIN)
    nodal = SN2D1D(n_polar=2, n_azi=4, axial=axial, axial_discretization="nodal")

    def stepper():
        return model.stepper(5 * DT, DT, materials_at=_hot, device=DEVICE, method="sn-2d1d",
                             transport=nodal, tol_step=1e-8)

    def end(march):
        result = march.result()
        return np.asarray(result.power), np.asarray(asnumpy(result.flux))

    whole = stepper()
    for _ in range(5):
        whole.advance(DT)
    power, flux = end(whole)
    assert power[-1] > 1.01 and abs(power[-1] / power[2] - 1) > 1e-3     # still moving after step 2

    first = stepper()
    for _ in range(2):
        first.advance(DT)
    snapshot, data = first.save_state(), first.state_to_bytes()
    for _ in range(2):                                   # discarded
        first.advance(DT)
    first.restore_state(snapshot)
    fresh = stepper()
    fresh.restore_state(fresh.state_from_bytes(data))
    # Cartesian planes: bit for bit on the CPU. Two builds of the triangular
    # planes differ at round-off on some CPUs, so 1e-9 there. On the GPU two
    # uninterrupted Cartesian marches already differ by 2.2e-9 from the first
    # step (GH200, 2026-12-14), so the file's GPU tolerance; the missing
    # checkpoint keys missed by 5.3e-3, 5e4 times that.
    if DEVICE != "cpu":
        rtol = TOL["tol_source"]
    else:
        rtol = 0.0 if make is _cartesian3d else 1e-9
    for name, march in (("rollback", first), ("fresh stepper", fresh)):
        for _ in range(3):
            march.advance(DT)
        p, f = end(march)
        np.testing.assert_allclose(p, power, rtol=rtol, atol=0, err_msg=name)
        np.testing.assert_allclose(f, flux, rtol=rtol, atol=rtol * np.max(flux), err_msg=name)
