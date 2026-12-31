"""Postprocessing of transients: the power history and the fields in time.

:func:`transient_view` gives every transient result the same attributes, the
history as a table and the initial and final states as steady views.
:class:`FieldWriter` saves the fields during a run: pass it as ``on_step``::

    writer = garnet.FieldWriter("run/ramp.pvd", every=10, total_power=2e6)
    result = model.transient(0.5, 1e-3, at=problem_at, on_step=writer)
    garnet.transient_view(result, total_power=2e6).to_csv("run/ramp.csv")

Every saved state has the materials, volume mixing and power density of its
own time. Its flux is in units of the initial state, whose fission neutrons
are one per second; its production, and its power density, follow P(t).
"""

from __future__ import annotations

import csv
import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import quoteattr

import numpy as np

from .backend import asnumpy
from .model import TransientModelResult
from .postprocess import SteadyView, _plain
from .problem_state import normalize_problem

STATE_FIELDS = ("flux", "power", "material", "absorber", "temperature", "precursors")


def _host(fields, shape):
    """Per-group (per-family) fields of any backend as one host array."""
    return np.stack([np.asarray(asnumpy(f), float).reshape(shape) for f in fields])


def _cell_shape(model):
    return (model.mesh.n_cells,) if hasattr(model, "mesh") else tuple(model.grid.shape)


def _state_result(model, problem, flux, method, k0, device=""):
    """A :class:`~garnet.ReactorResult` of ``model`` with the problem and flux
    of another time."""
    materials, material_map, mix, weight = normalize_problem(problem).arrays
    materials = list(materials) if isinstance(materials, (list, tuple)) else [materials]
    host = [None if x is None else np.asarray(asnumpy(x)).reshape(flux.shape[1:])
            for x in (material_map, mix, weight)]
    if host[0] is None:
        host[0] = np.zeros(flux.shape[1:], np.int64)
    raw = SimpleNamespace(k_eff=k0, converged=True, outer_iterations=0, inner_iterations=0,
                          solve_seconds=0.0, device=device, flux_numpy=flux)
    return model._wrap_result(raw, method, problem=(materials, *host))


def _production(view):
    """Fission neutrons produced per second by the view's flux."""
    return sum(row[2] for row in view._fission_result()._material_stats)


class StateView(SteadyView):
    """The state of a transient at one time: a :class:`~garnet.SteadyView`
    without a balance (a transient has none) and with

    time, power : s, and P(t) relative to P(0) = 1.
    flux : scaled so that its fission production is P(t); 1 per second at t = 0.
    temperature : (*cells) in K, of a coupled run, or None.
    precursors : (families, *cells) per cm3, in the units of the flux, or None.
    """

    _FIELDS = STATE_FIELDS

    def __init__(self, result, time, power, *, total_power=None, temperature=None,
                 precursors=None, fission_scale=None):
        super().__init__(result)
        self.time, self.power, self.total_power = float(time), float(power), total_power
        self.k0 = self.k_eff
        self.temperature, self.precursors = temperature, precursors
        self._fission_scale = fission_scale

    def power_density(self, total_power=None):
        """W/cm3 at ``total_power`` W in the modelled domain at t = 0 (default
        that of the view); without it, per cm3 for P(0) = 1. Its integral
        follows P(t)."""
        initial = self.total_power if total_power is None else total_power
        return super().power_density(self.power * (1.0 if initial is None else initial))

    def flux_scale(self, normalization="solver"):
        """1: the flux is scaled already."""
        if normalization != "solver":
            raise ValueError("the flux of a transient follows P(t); it takes no normalization")
        return 1.0

    def moments(self):
        raise ValueError("a transient hands out no angular moments")

    def angular_moments(self, order=2, *, tolerance=None):
        self.moments()

    def basic_results(self, total_power=None, *, pins=None):
        """:meth:`garnet.SteadyView.basic_results` of this time, the power
        shares of P(t); ``total_power`` in W at t = 0."""
        initial = self.total_power if total_power is None else total_power
        now = None if initial is None else self.power * initial
        out = super().basic_results(now, pins=pins)
        for key in ("k_eff", "reactivity_pcm", "converged", "adjoint", "balance", "device",
                    "outer_iterations", "inner_iterations", "sweeps", "solve_seconds"):
            out.pop(key, None)
        return _plain(dict(time_s=self.time, power=self.power, k0=self.k0, **out))

    def _add_power(self, out, total_power, volumes, pins):
        # the tables hold shares of the power of this time
        kept, self.power, self.total_power = (self.power, self.total_power), 1.0, None
        try:
            super()._add_power(out, total_power, volumes, pins)
        finally:
            self.power, self.total_power = kept

    def _vtk_info(self, scale):
        out = dict(time=self.time, relative_power=self.power, method=self.method,
                   geometry=self.geometry, flux_units="fission neutrons at t = 0: 1 per second")
        return dict(out, k0=self.k0) if np.isfinite(self.k0) else out   # known after the run

    def _vtk_data(self, fields, groups, total_power, normalization, dtype):
        if fields is None:
            fields = ["flux", "power", "material"]
            fields += [] if self.mix_material is None else ["absorber"]
            fields += [] if self.temperature is None else ["temperature"]
        fields = [fields] if isinstance(fields, str) else list(fields)
        initial = self.total_power if total_power is None else total_power
        data, info = super()._vtk_data(fields, groups, initial if "power" in fields else None,
                                       normalization, dtype)
        if "power" in fields:
            info["initial_power"] = info.pop("total_power")
        for name in ("temperature", "precursors"):
            if name in fields and getattr(self, name) is None:
                raise ValueError(f"this state has no {name!r}")
        if "temperature" in fields:
            data["temperature"] = self.temperature[self.active].astype(dtype)
        if "precursors" in fields:
            for i, c in enumerate(self.precursors):
                data[f"precursors_{i}"] = c[self.active].astype(dtype)
        return data, info

    def to_vtk(self, path, fields=None, groups=None, *, total_power=None, dtype=np.float32):
        """:meth:`garnet.SteadyView.to_vtk` with ``total_power`` in W at t = 0
        and the fields :data:`STATE_FIELDS` (the precursors only when named)."""
        return super().to_vtk(path, fields, groups, total_power=total_power,
                              normalization="solver", dtype=dtype)

    def to_pyvista(self, fields=None, groups=None, **options):
        """The file of :meth:`to_vtk` as a ``pyvista.UnstructuredGrid``."""
        return super().to_pyvista(fields, groups, **options)


def _feedback_scale(context, problem, temperature):
    """(G, *cells) ratio of the feedback at ``temperature`` on the fission
    cross sections of ``problem``, as the coupled power edit takes it."""
    from .coupling import _feedback_hook, _fission_scale
    from .solver import Fields
    materials, material_map, mix, weight = problem
    fields = Fields(np, context.grid, materials, material_map, np.float64, mix_material=mix,
                    mix_weight=weight, xs_update=_feedback_hook(context, temperature))
    return np.asarray(_fission_scale(fields))


# --------------------------------------------------------------- during a run
class FieldWriter:
    """Saves fields during a transient: one ``.vtu`` per saved time and a
    ``.pvd`` index that ParaView opens as an animation.

    path : the index, ``ramp.pvd``; the states go beside it as
        ``ramp_000000.vtu`` (the number of the step). An older run's files of
        the same names are overwritten.
    every : save t = 0 and every ``every``-th accepted step (default 1).
        A quasi-static run is saved at its shape updates only, and ``every``
        counts those.
    times : instead, save the first accepted step (shape update) at or after
        each of these times (s). The steps are not changed to meet them: give a time that
        must be met exactly as a step end (``event_times``, or the widths).
    fields, groups, dtype : as in :meth:`StateView.to_vtk`. The moments and,
        during a run, the precursors are not handed out by the solvers.
    total_power : W in the modelled domain at t = 0, for the power density in
        W/cm3 (a coupled run has its own); without it the power density
        integrates to P(t)/P(0).

    Pass it as ``on_step`` to ``transient`` of any model, with any method, or
    to ``coupled_transient``. The march is not touched: the power history is
    the same to the last bit. ``xs_update_at`` raises. A writer serves one run
    at a time, and ``saved`` lists what it wrote, ``(time, path)``.

    Quasi-static runs: the flux saved is P(t) times the shape that the driver
    accepted at t, under the materials and the temperature of t. Between two
    updates the driver has no shape of the core at that time (IQS interpolates
    integral parameters, the adiabatic method keeps the old shape), so
    nothing is saved there. Rejected and repeated intervals leave no file.
    """

    def __init__(self, path, *, every=None, times=None, fields=None, groups=None,
                 total_power=None, dtype=np.float32):
        self.path = Path(path)
        if self.path.suffix != ".pvd":
            raise ValueError(f"the index is a .pvd file, not {self.path.name!r}")
        if every is not None and times is not None:
            raise ValueError("give every= or times=, not both")
        every = 1 if every is None else every
        if isinstance(every, bool) or int(every) != every or every < 1:
            raise ValueError("every must be a positive number of steps")
        self.every = int(every)
        self.times = None if times is None else np.unique(np.asarray(times, float))
        if self.times is not None and (not self.times.size or not np.all(np.isfinite(self.times))
                                       or self.times[0] < 0.0):
            raise ValueError("times must be finite and not negative")
        fields = [fields] if isinstance(fields, str) else fields
        allowed = [f for f in STATE_FIELDS if f != "precursors"]
        wrong = [f for f in fields or () if f not in allowed]
        if wrong:
            raise ValueError(f"a transient run cannot save {wrong}; choose from {allowed}")
        if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64")
        self.fields, self.groups, self.dtype = fields, groups, dtype
        self.total_power = total_power
        self.saved = []
        self._model = None

    # ---- called by the model ---------------------------------------------
    def _start(self, model, problem_at, t_end, method):
        """Attach to a run; returns ``problem_at`` watched, so that a saved
        state has the very problem its step was solved with."""
        if self.times is not None and self.times[-1] > float(t_end) * (1.0 + 1e-12):
            raise ValueError(f"times beyond the end of the run ({float(t_end):g} s)")
        self._model, self._method = model, method
        self._problem_at = problem_at or model._transient_problem()
        self._seen, self._step, self._number = {}, 0, 0
        self._unit = self._cells = self._context = self._last_temperature = None
        self._due = None if self.times is None else list(self.times)
        self.saved = []
        self._save_initial = self._is_due(0.0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_index()
        if problem_at is None:                         # a coupled run without a driver
            return None

        def watched(t):
            problem = self._seen[float(t)] = problem_at(t)
            return problem
        return watched

    def begin_coupled(self, context, steady):
        """Called by :func:`garnet.coupling.coupled_transient` with its t = 0 state."""
        if self._model is None:
            raise RuntimeError(self._UNATTACHED)
        self._context = context
        self._last_temperature = np.asarray(asnumpy(steady.temperature), float)
        if self.total_power is None:
            self.total_power = context.total_power
        elif not np.isclose(self.total_power, context.total_power, rtol=1e-12):
            raise ValueError(f"total_power {self.total_power:g} W is not that of the coupled "
                             f"run, {context.total_power:g} W")

    _UNATTACHED = ("a FieldWriter works as on_step= of model.transient or "
                   "model.coupled_transient; a stepper or a low-level solver does not tell it "
                   "the model")

    def _is_due(self, t):
        if self._due is None:
            return self._step % self.every == 0
        reached = [x for x in self._due if x <= t + 1e-12 * max(1.0, abs(t))]
        self._due = self._due[len(reached):]
        return bool(reached)

    def _check_shapes(self, options):
        """Called by the model with the options of a quasi-static run."""
        if self.times is not None and not options.get("shape_on_final", True):
            raise ValueError("times= with shape_on_final=False: the last shape update may come "
                             "before a chosen time")

    def at_shape(self, number, t, flux, power, temperature, shape_temperature):
        """Called by :mod:`garnet.quasistatic` at an accepted shape update, the
        end of fine step ``number``; ``shape_temperature`` is that of the
        shape's operator."""
        if self._context is not None:
            self._last_temperature = np.asarray(asnumpy(shape_temperature), float)
        self(t, flux, power, None if self._context is None else temperature, number=number)

    def __call__(self, t, flux, power, temperature=None, *, number=None):
        """The ``on_step`` observer: one accepted step."""
        if self._model is None:
            raise RuntimeError(self._UNATTACHED)
        t = float(t)
        self._step += 1
        self._number = self._step if number is None else number    # in the file's name
        problem = self._seen.get(t)
        self._seen = {time: p for time, p in self._seen.items() if time >= t}
        if self._is_due(t):
            if problem is None:                        # a step that never asked at its end
                problem = self._problem_at(t)
            self._save(t, flux, float(power), problem, temperature)
        if temperature is not None:
            self._last_temperature = np.array(asnumpy(temperature), float)   # of the next step

    def _save(self, t, flux, power, problem, temperature):
        flux = _host(flux, _cell_shape(self._model))
        problem = normalize_problem(problem).arrays
        result = _state_result(self._model, problem, flux, self._method, float("nan"))
        view = StateView(result, t, power, total_power=self.total_power)
        view._cells = self._cells
        if self._context is not None:
            # the step was solved at the temperature of the step before
            view._fission_scale = _feedback_scale(self._context, problem,
                                                  self._last_temperature)
        unit = power / _production(view)
        if self._unit is None:
            self._unit = unit                          # one factor for the whole run
        elif abs(unit / self._unit - 1.0) > 1e-3:
            warnings.warn(f"at t = {t:g} s the fission rate of the saved state is off the "
                          f"solver's power by {unit / self._unit - 1.0:+.2e}: does problem_at "
                          "return the same problem for the same time?", RuntimeWarning,
                          stacklevel=3)
        if self._context is not None:
            view.temperature = np.array(asnumpy(temperature), float)
            view._fission_scale = _feedback_scale(self._context, problem, view.temperature)
        self._write(view, self._unit, self._number)

    def _write(self, view, unit, step):
        view.result.flux = view.flux = view.flux * unit
        view.result._report_values = None
        path = self.path.with_name(f"{self.path.stem}_{step:06d}.vtu")
        view.to_vtk(path, self.fields, self.groups, dtype=self.dtype)
        self._cells = view.cells
        self.saved.append((view.time, path))
        self.saved.sort()
        self._write_index()

    def _write_index(self):
        lines = [f'<DataSet timestep="{time!r}" part="0" file={quoteattr(path.name)}/>\n'
                 for time, path in self.saved]
        text = ('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
                + "".join(lines) + "</Collection>\n</VTKFile>\n")
        part = self.path.with_suffix(".pvd.part")      # never half an index
        part.write_text(text)
        os.replace(part, self.path)

    def _finish(self, result):
        """The t = 0 state, which no ``on_step`` sees; detaches the writer."""
        try:
            if self._save_initial:
                self._write(transient_view(result, total_power=self.total_power).initial, 1.0, 0)
        finally:
            self._model = self._problem_at = self._context = None
            self._seen, self._cells, self._last_temperature = {}, None, None
        return result


# --------------------------------------------------------------- after the run
def transient_view(result, model=None, *, total_power=None):
    """The :class:`TransientView` of a transient's result.

    result : what ``transient`` (any method, quasi-static included) or
        ``coupled_transient`` of a model returned.
    model : only for a :class:`~garnet.coupling.CoupledTransientResult` of
        :func:`garnet.coupling.coupled_transient` called by hand; the final
        state then has the model's own materials.
    total_power : W in the modelled domain at t = 0; a coupled run has its own.
    """
    if hasattr(result, "k_eff") or not (hasattr(result, "times") and hasattr(result, "power")):
        raise TypeError(f"{type(result).__name__} is not the result of a transient"
                        + ("; a steady one goes to garnet.steady_view"
                           if hasattr(result, "k_eff") else ""))
    return TransientView(result, model, total_power=total_power)


class TransientView:
    """The same attributes for every transient result (:func:`transient_view`).

    result : the result behind the view, unchanged.
    times, power : the accepted steps from t = 0, P(t) relative to P(0) = 1.
    k0, method, device, solve_seconds, time_scheme : of the run.
    work : the counts the method has: steps, outer (or sweep) and inner
        iterations, rejected steps, operator rebuilds.
    history : {column: (n_steps + 1,)}: ``time_s``, ``power``, ``power_W``
        with ``total_power``, and where the result has them
        ``peak_temperature_K``, ``mean_temperature_K``, and of quasi-static
        runs ``reactivity_pcm`` and ``amplitude``.
    initial, final : the :class:`StateView` at both ends. The final one holds
        the precursors, except of quasi-static runs.
    """

    def __init__(self, result, model=None, *, total_power=None):
        self.result = result
        self.coupled = not isinstance(result, TransientModelResult)
        raw = result if self.coupled else result.raw
        self._raw = raw
        self.model = getattr(result, "_model" if self.coupled else "model", None) or model
        if self.model is None:
            raise ValueError("this result does not know its model: pass model=")
        context_power = (self.model._thermal_config or {}).get("total_power") if (
            self.coupled and getattr(self.model, "_thermal_config", None)) else None
        self.total_power = context_power if total_power is None else total_power
        self.times, self.power = np.asarray(result.times), np.asarray(result.power)
        self.k0 = float(result.k0)
        self.method = "diffusion" if self.coupled else result.method
        self.quasistatic = hasattr(raw, "rho")
        self.device = result.device
        self.solve_seconds = float(raw.seconds if hasattr(raw, "seconds") else raw.solve_seconds)
        self.time_scheme = raw.time_scheme
        iterations = list(getattr(raw, "step_iterations", None) or ())
        self.work = {"steps": len(self.times) - 1, "rejected_steps": 0}
        for name, value in (
                ("iterations", sum(iterations) if iterations else None),
                ("inner_iterations", getattr(raw, "total_inner_iterations", None)),
                ("rejected_steps", getattr(raw, "rejected_steps", None)),
                ("operator_rebuilds", getattr(raw, "operator_rebuilds", None))):
            if value is not None:
                self.work[name] = int(value)
        self.history = {"time_s": self.times, "power": self.power}
        if self.total_power is not None:
            self.history["power_W"] = self.power * self.total_power
        for column, name, unit in (
                ("peak_temperature_K", "peak_temperature", 1.0),
                ("mean_temperature_K", "mean_temperature", 1.0),
                ("reactivity_pcm", "rho", 1e5), ("amplitude", "amplitude", 1.0)):
            values = getattr(raw, name, None)
            if values is not None and np.shape(values) == self.times.shape \
                    and np.all(np.isfinite(values)):
                self.history[column] = np.asarray(values, float) * unit
        self._states = {}

    def _state(self, time, power, problem, flux, temperature=None, precursors=None):
        model, scale = self.model, None
        flux = _host(flux, _cell_shape(model))
        problem = normalize_problem(problem).arrays
        if temperature is not None:
            temperature = np.asarray(asnumpy(temperature), float)
            scale = _feedback_scale(model.coupling_context(device="cpu"), problem, temperature)
        view = StateView(_state_result(model, problem, flux, self.method, self.k0), time, power,
                         total_power=self.total_power, temperature=temperature,
                         fission_scale=scale)
        unit = power / _production(view)
        view.result.flux = view.flux = flux * unit
        view.result._report_values = None
        if precursors is not None:
            view.precursors = _host(precursors, _cell_shape(model)) * unit
        return view

    @property
    def initial(self):
        """The state at t = 0 (its steady view with k and balance:
        ``garnet.steady_view(result.steady)`` of a neutron transient)."""
        if "initial" not in self._states:
            if self.coupled:
                steady = self.result.steady
                problem = self.model._transient_problem()(0.0)
                view = self._state(0.0, 1.0, problem, steady.neutronics.flux, steady.temperature)
            else:
                steady = self.result.steady
                problem = (steady._materials, steady._material_map, steady._mix_material,
                           steady._mix_weight)
                view = self._state(0.0, 1.0, problem, steady.flux)
            self._states["initial"] = view
        return self._states["initial"]

    @property
    def final(self):
        """The state at the end, with the materials of that time."""
        if "final" not in self._states:
            result = self.result
            if not self.coupled and result.steady._external_xs:
                raise ValueError("the final state's power needs the cross sections that "
                                 "xs_update_at changed: the result does not hold them")
            problem_at = getattr(result, "_problem_at", None) or self.model._transient_problem()
            problem = problem_at(float(self.times[-1]))
            self._states["final"] = self._state(
                self.times[-1], self.power[-1], problem, result.flux,
                result.temperature if self.coupled else None,
                None if self.quasistatic else getattr(self._raw, "precursors", None))
        return self._states["final"]

    def basic_results(self):
        """The run as a dictionary of plain Python values: ``k0``, ``method``,
        ``work``, the peak and final power, the ``history`` by column and the
        ``initial`` and ``final`` states (:meth:`StateView.basic_results`;
        ``final`` is None after ``xs_update_at``)."""
        peak = int(np.argmax(self.power))
        lost = not self.coupled and self.result.steady._external_xs
        return _plain(dict(
            k0=self.k0, method=self.method, quasistatic=self.quasistatic, coupled=self.coupled,
            device=str(self.device), time_scheme=self.time_scheme,
            solve_seconds=self.solve_seconds, work=self.work, total_power_W=self.total_power,
            peak_power=self.power[peak], peak_time_s=self.times[peak],
            final_power=self.power[-1], final_time_s=self.times[-1], history=self.history,
            initial=self.initial.basic_results(),
            final=None if lost else self.final.basic_results()))

    def to_json(self, path):
        """Write :meth:`basic_results` as JSON; returns the path."""
        path = Path(path)
        path.write_text(json.dumps(self.basic_results(), indent=1, allow_nan=False) + "\n")
        return path

    def to_csv(self, path):
        """Write the ``history``, one row per step (the states have their own
        ``to_csv``); returns the path."""
        path = Path(path)
        with open(path, "w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(self.history)
            writer.writerows(zip(*(column.tolist() for column in self.history.values())))
        return path
