"""Fields saved during a transient (garnet.FieldWriter) and the views after it.

The files are read back by the parser of test_postprocess, which shares
nothing with the writer. Each check was run against the defects its docstring
names (2026-12-30), with the misses given there.
"""

import csv
import json
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import garnet
from garnet import (AdaptiveBDF, FeedbackSpec, FieldWriter, Kinetics, QuasiStatic, ThermalMaterial,
                    TimeControl, transient_view)
from test_postprocess import B4C, CASES, FUEL, HOT, REFL, hexes, measure, read_vtu

KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.004, 0.003], decay=[0.08, 0.8])
RUN = dict(t_end=0.006, dt=0.002, device="cpu")


def ramp(t):
    """The fuel's thermal production rises after the first step."""
    more = [1.0, 1.0 + 5.0 * min(max(t - 0.002, 0.0), 0.004)]
    return {"fuel": FUEL.replace(nu_sigma_f=FUEL.nu_sigma_f * more,
                                 kappa_fission=FUEL.kappa_fission * more)}


def production(f, materials):
    """Fission neutrons per second of a file, from the materials given by name."""
    xs = np.array([materials[n].nu_sigma_f for n in f["material_names"]])
    cell = xs[f["material"]]
    if "mix_material" in f:
        w = f["absorber_fraction"][:, None]
        cell = (1.0 - w) * cell + w * xs[np.maximum(f["mix_material"], 0)]
    return sum((cell[:, g] * f[f"flux_g{g}"]) @ f["volume"] for g in range(2))


def index(path):
    """[(time, file name)] of a .pvd file."""
    sets = ET.parse(path).getroot().findall("Collection/DataSet")
    return [(float(s.get("timestep")), s.get("file")) for s in sets]


@pytest.mark.parametrize("name, method", [
    ("3-D", "diffusion"), ("3-D", "sp3"), ("3-D", "sn-2d1d"), ("2-D", "sn"), ("2-D", "sdp2"),
    ("r-z", "diffusion"), ("prisms", "diffusion"), ("prisms", "sdp1"), ("hexagons", "sn"),
    ("hanging prisms", "diffusion"), ("hanging squares", "sn"), ("hanging squares", "sp3")])
def test_the_files_follow_the_power_and_leave_it_alone(name, method, tmp_path):
    """Production and power of every saved state against the solver's P(t),
    with the fuel's cross sections of that time; the history to the last bit
    that of a run without the writer.
    Broken on purpose (against 1e-9): the materials of t = 0 in every state miss
    the production by up to 1.3 %, the flux scaled to 1 in every state by the
    change of P (30 % on "prisms"), a power density that does not follow P the
    same; an index with step numbers for times, or without its last file or
    t = 0, fails too, and so does a writer that touches a material."""
    model = CASES[name]().set_kinetics(KIN)
    plain = model.transient(materials_at=ramp, method=method, **RUN)
    writer = FieldWriter(tmp_path / "run.pvd", total_power=2e3, dtype=np.float64)
    result = model.transient(materials_at=ramp, method=method, on_step=writer, **RUN)
    np.testing.assert_array_equal(result.power, plain.power)
    assert np.ptp(result.power) > 1e-3 and result.k0 == plain.k0
    times, files = zip(*index(tmp_path / "run.pvd"))
    assert times == tuple(result.times) and [p.name for _, p in writer.saved] == list(files)
    base = {m.name: m for m in (HOT, REFL, B4C, REFL.replace(name="void"))}
    for t, power, file in zip(times, result.power, files):
        f = read_vtu(tmp_path / file)
        assert (f["time"], f["relative_power"]) == (t, power)
        assert production(f, {**base, **ramp(t)}) == pytest.approx(power, rel=1e-9)
        assert f["power_density"] @ f["volume"] == pytest.approx(2e3 * power, rel=1e-12)
    last = transient_view(result, total_power=2e3).final
    np.testing.assert_allclose(f["flux_g1"], last.flux[1][last.active], rtol=1e-9)
    np.testing.assert_allclose(f["power_density"], last.power_density()[last.active], rtol=1e-9)


@pytest.mark.parametrize("mesh", [False, True], ids=["raster", "hanging nodes"])
def test_a_turning_drum_turns_in_the_files(mesh, tmp_path):
    """The arc of the drum at (-12, 0) points to the azimuth of its angle (40
    degrees at the end, from 160 at t = 0, inwards) and keeps its area, in the mesh too.
    Broken on purpose: with the mixing of t = 0 the azimuth stays at 160 and
    misses by 40 degrees a step (tolerance 4: whole triangles are weighed)."""
    def angle(t):
        return 160.0 - 2e4 * t
    cache = {}

    def core(t):
        if t not in cache:
            lattice = hexes(refine=3).set_drum_angle((0, -1), angle(t))
            cache[t] = lattice.refine_mesh("drums") if mesh else lattice.build()
        return cache[t]

    def at(t):
        m = core(t)
        return m._materials, m._cellmat, m._mix_material, m._mix_weight
    model = core(0.0).set_kinetics(KIN)
    writer = FieldWriter(tmp_path / "run.pvd", dtype=np.float64)
    result = model.transient(on_step=writer, **RUN, **(dict(at=at) if mesh else dict(state_at=core)))
    area = np.radians(110.0) / 2.0 * (5.5**2 - 4.0**2)
    for t, path in writer.saved:
        f = read_vtu(path)
        weight = f["absorber_fraction"] * f["volume"]
        assert weight.sum() == pytest.approx(area, rel=1e-9)
        d = weight @ measure(f)[1][:, :2] / area - (-12.0, 0.0)
        off = np.degrees(np.arctan2(d[1], d[0])) - angle(t)
        assert abs((off + 180.0) % 360.0 - 180.0) < 4.0
    final = transient_view(result).final
    assert (final.absorber_fraction() * final.volumes)[final.active] == pytest.approx(weight)


def test_the_chosen_steps(tmp_path):
    """``every`` counts steps from t = 0, ``times`` takes the first step at or
    after each; the grid of steps is the solver's. The adaptive march, with
    its rejected trials, keeps its steps too. Broken on purpose: taking the
    step before a chosen time gives 0.002 for 0.004, counting from the first
    step loses 0.008 and 0.016."""
    model = CASES["2-D"]().set_kinetics(KIN)
    run = dict(materials_at=ramp, t_end=0.02, dt=0.002, device="cpu")
    every = FieldWriter(tmp_path / "a.pvd", every=4, fields="flux", groups=[1])
    times = FieldWriter(tmp_path / "b.pvd", times=[0.003, 0.0035, 0.01, 0.02])
    power = [model.transient(on_step=w, **run).power for w in (None, every, times)]
    np.testing.assert_array_equal(power[0], power[1])
    np.testing.assert_array_equal(power[0], power[2])
    assert [t for t, _ in index(tmp_path / "a.pvd")] == pytest.approx([0.0, 0.008, 0.016])
    assert [t for t, _ in index(tmp_path / "b.pvd")] == pytest.approx([0.004, 0.01, 0.02])
    assert every.saved[1][1].name == "a_000004.vtu"
    f = read_vtu(every.saved[1][1])
    assert "flux_g1" in f and not {"flux_g0", "power_density", "material"} & set(f)
    run["time"] = TimeControl(adaptive=AdaptiveBDF(rtol=1e-3))
    run["materials_at"] = lambda t: {} if t <= 0.01 else {
        "fuel": FUEL.replace(nu_sigma_f=FUEL.nu_sigma_f * (1.0 + 0.4 * (t - 0.01)))}
    writer = FieldWriter(tmp_path / "c.pvd")
    plain, result = model.transient(**run), model.transient(on_step=writer, **run)
    assert result.raw.rejected_steps > 0
    np.testing.assert_array_equal(plain.times, result.times)
    np.testing.assert_array_equal(plain.power, result.power)
    assert [t for t, _ in index(tmp_path / "c.pvd")] == result.times.tolist()


def coupled_core():
    model = CASES["prisms"]().set_kinetics(KIN)
    solid = ThermalMaterial(0.25, heat_capacity=2.0, sink_coeff=0.02, sink_temperature=700.0)
    return model.configure_thermal(
        {m.name: solid for m in model.materials}, total_power=4e4, ambient_temperature=600.0,
        feedback={n: FeedbackSpec(800.0, doppler=[2e-3, 0.0], expansion=1e-4)
                  for n in ("fuel", "hot fuel")})


def test_a_coupled_run(tmp_path):
    """Temperatures and power of the saved states of a coupled run, whose
    feedback also moves the fission cross sections.
    Broken on purpose: the temperature of the step before misses by 0.3 K, the
    power density without the feedback by 0.9 %, the flux scaled without it
    by 0.4 % of the production (against 1e-6)."""
    model = coupled_core()
    run = dict(t_end=0.8, dt=0.2, device="cpu", materials_at=lambda t: {
        "fuel": FUEL.replace(sigma_a=FUEL.sigma_a * [1.0, 1.0 - 0.004 * (t > 0)])})
    plain = model.coupled_transient(**run)
    writer = FieldWriter(tmp_path / "run.pvd", dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # the fission rate must match P(t)
        result = model.coupled_transient(on_step=writer, **run)
    np.testing.assert_array_equal(plain.power, result.power)
    np.testing.assert_array_equal(plain.temperature, result.temperature)
    assert np.ptp(result.peak_temperature) > 1.0
    view = transient_view(result)
    active = model.active
    np.testing.assert_allclose(view.initial.power_density(), result.steady.power_density, rtol=1e-6)
    for i, (t, path) in enumerate(writer.saved):
        f = read_vtu(path)
        assert f["power_density"] @ f["volume"] == pytest.approx(4e4 * result.power[i], rel=1e-12)
        hot = np.isin(f["material"], [i for i, m in enumerate(model.materials)
                                      if "fuel" in m.name])
        assert f["temperature"][hot].max() == pytest.approx(result.peak_temperature[i], rel=1e-9)
        # the step was solved at the temperature of the state before it
        solved = f["temperature"] if i == 0 else before
        density = np.where(hot, 1.0 - 1e-4 * (solved - 800.0), 1.0)
        rate = production(dict(f, volume=f["volume"] * density), {m.name: m for m in model.materials})
        assert rate == pytest.approx(result.power[i], rel=1e-6)
        before = f["temperature"]
    np.testing.assert_array_equal(f["temperature"], result.temperature[active])
    np.testing.assert_allclose(f["power_density"], view.final.power_density()[active], rtol=1e-9)
    assert view.history["power_W"][0] == 4e4 and "peak_temperature_K" in view.history


def test_precursors_and_tables(tmp_path):
    """At equilibrium C_i = beta_i F / (lambda_i k0) in the final state; the
    dictionary, JSON and CSV hold the history and both states. Broken on
    purpose: precursors in the solver's units miss by 26 times, a history
    shifted by one step fails."""
    model = CASES["prisms"]().set_kinetics(KIN)
    result = model.transient(t_end=0.004, dt=0.002, device="cpu")
    view = transient_view(result, total_power=5e3)
    last = view.final
    fission = sum(np.array([m.nu_sigma_f for m in last.materials])[last.material_map][..., g]
                  * np.where(last.mix_material >= 0, 1.0 - last.mix_weight, 1.0) * last.flux[g]
                  for g in range(2))
    for i in range(2):
        want = KIN.beta[i] / KIN.decay[i] * fission / result.k0
        np.testing.assert_allclose(last.precursors[i], want, atol=1e-6 * want.max())
    f = read_vtu(last.to_vtk(tmp_path / "a", ["precursors"], dtype=np.float64))
    np.testing.assert_array_equal(f["precursors_1"], last.precursors[1][last.active])
    result = model.transient(materials_at=ramp, **RUN)
    view = transient_view(result, total_power=5e3)
    out = view.basic_results()
    assert json.loads(view.to_json(tmp_path / "a.json").read_text()) == out
    assert result.basic_results(5e3)["history"] == out["history"]
    with open(view.to_csv(tmp_path / "a.csv"), newline="") as file:
        rows = list(csv.DictReader(file))
    assert [float(r["power"]) for r in rows] == result.power.tolist()
    assert [float(r["power_W"]) for r in rows] == (5e3 * result.power).tolist()
    assert out["work"]["steps"] == 3 and out["peak_power"] == result.power.max()
    for state, power in ((out["initial"], 1.0), (out["final"], result.power[-1])):
        for table in ("materials", "layers", "assemblies"):
            assert sum(r["power_fraction"] for r in state[table]) == pytest.approx(1.0)
            assert sum(r["power_W"] for r in state[table]) == pytest.approx(5e3 * power)
        assert "balance" not in state and state["power"] == pytest.approx(power)


def test_quasi_static_runs_have_a_view_but_no_writer(tmp_path):
    model = CASES["2-D"]().set_kinetics(KIN)
    run = dict(materials_at=ramp, t_end=0.008, dt=0.001, device="cpu",
               time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.002)))
    view = transient_view(model.transient(**run), total_power=10.0)
    assert view.quasistatic and "reactivity_pcm" in view.history
    q = view.final.power_density() * view.final.volumes
    assert q.sum() == pytest.approx(10.0 * view.power[-1])
    full = transient_view(model.transient(**dict(run, time=None))).final
    np.testing.assert_allclose(view.final.flux, full.flux, rtol=3e-3)
    with pytest.raises(ValueError, match="quasi-static"):
        model.transient(on_step=FieldWriter(tmp_path / "a.pvd"), **run)
    core = coupled_core()
    with pytest.raises(ValueError, match="quasi-static"):
        core.coupled_transient(0.4, 0.1, device="cpu", on_step=FieldWriter(tmp_path / "a.pvd"),
                               time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.2)))


def test_what_the_writer_refuses(tmp_path):
    for bad in (dict(every=0), dict(every=2, times=[1.0]), dict(times=[-1.0]),
                dict(fields="moments"), dict(fields=["precursors"]), dict(dtype=np.float16)):
        with pytest.raises(ValueError):
            FieldWriter(tmp_path / "a.pvd", **bad)
    with pytest.raises(ValueError, match="pvd"):
        FieldWriter(tmp_path / "a.vtu")
    model = CASES["2-D"]().set_kinetics(KIN)
    with pytest.raises(ValueError, match="beyond the end"):
        model.transient(on_step=FieldWriter(tmp_path / "a.pvd", times=[1.0]), **RUN)
    with pytest.raises(ValueError, match="xs_update_at"):
        model.transient(on_step=FieldWriter(tmp_path / "a.pvd"),
                        solver_kwargs=dict(xs_update_at=lambda t: None), **RUN)
    stepper = model.stepper(0.004, 0.002, device="cpu",
                            solver_kwargs=dict(on_step=FieldWriter(tmp_path / "a.pvd")))
    with pytest.raises(RuntimeError, match="stepper"):
        stepper.advance(0.002)
    with pytest.raises(ValueError, match="temperature"):
        model.transient(on_step=FieldWriter(tmp_path / "a.pvd", fields="temperature"), **RUN)
    with pytest.raises(TypeError, match="transient_view"):
        garnet.steady_view(model.transient(**RUN))
    with pytest.raises(TypeError, match="steady_view"):
        transient_view(model.steady(device="cpu"))


def test_pyvista_opens_the_index(tmp_path):
    pyvista = pytest.importorskip("pyvista")
    model = CASES["prisms"]().set_kinetics(KIN)
    writer = FieldWriter(tmp_path / "run.pvd")
    result = model.transient(materials_at=ramp, on_step=writer, **RUN)
    reader = pyvista.get_reader(tmp_path / "run.pvd")
    assert reader.time_values == result.times.tolist()
    reader.set_active_time_value(result.times[2])
    grid = reader.read()[0]
    assert grid.cell_data["power_density"] @ grid.cell_data["volume"] == pytest.approx(
        result.power[2], rel=1e-5)


def test_a_run_nobody_views_asks_no_extra_problem():
    """The problem function is called for the end state by a view of it only
    (once per run whatever happened before 2026-12-31)."""
    from garnet import Kinetics, Material, Model
    fuel = Material(name="fuel", diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.03])
    model = Model(size=(60.0, 60.0), cells=(6, 6)).fill(fuel).set_boundary("vacuum")
    asked = []

    def materials_at(t):
        asked.append(float(t))
        return [fuel]
    kinetics = Kinetics(velocities=[1e6], beta=[0.0065], decay=[0.08])
    result = model.transient(0.02, 0.01, kinetics, materials_at=materials_at, device="cpu")
    during = len(asked)
    result.power, result.flux, result.summary()
    assert len(asked) == during
    garnet.transient_view(result).final
    assert len(asked) == during + 1 and asked[-1] == pytest.approx(0.02)
