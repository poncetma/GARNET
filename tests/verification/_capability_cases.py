"""Tiny probe cases for the capability registry (garnet.capabilities).

One probe per registry feature, run on a tiny model of one registry model
kind through the public model API. A probe returns a short info string when
the capability runs and passes its sanity checks, raises ``AssertionError``
when it runs but a check fails, and lets the library's own exception through
when the code refuses. ``run_cell(kind, method, feature)`` builds a fresh
model and runs one probe.

The toy data, the geometries and most probes are copied from the 2026-12-15
review's ``results/code-review-2026-12-15/capability_sweep.py`` (git-ignored,
so not imported): two groups, one precursor family (two for the per-family
spectrum), a few cells, four 5 ms steps.

Differences from the sweep: the Cartesian base models have vacuum faces
everywhere (the hybrid S_N needs one law; the per-face probe sets mixed
laws), the volume-mix probes build a mixed model per kind
(``Model.from_grid(mix_material=...)``, a HexLattice drum, a drum-band mesh),
and there are probes for the analysis features (worth, effective kinetics,
SPH, noise), boundaries, anisotropic scattering and the stepper's refusals.
"""

from __future__ import annotations

import os

import numpy as np

T_END = 0.02            # s, four fixed steps
DT = 0.005
T_EVENT = 0.005         # the perturbation starts after this time (a step end)
T_OFF = 0.0075          # an event that is not on the fixed grid
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
DRIFT_LIMIT = 1e-6      # unperturbed transient: max |P - 1|
WIDTHS = [0.005, 0.0025, 0.0025, 0.01]
DRUM_SITE = (2, -1)

#: the registry's model kinds and the sweep geometry each is probed on
KIND_GEOMETRY = {"Model-2d": "cart2d", "Model-3d": "cart3d", "CylindricalModel": "rz",
                 "TriReactor-2d": "tri2d", "TriReactor-3d": "tri3d", "MeshModel": "mesh"}
#: the volume-mixed variant of each kind
KIND_MIX_GEOMETRY = {"Model-2d": "cart2d_mix", "Model-3d": "cart3d_mix",
                     "CylindricalModel": "rz_mix", "TriReactor-2d": "tri2d_drum",
                     "TriReactor-3d": "tri3d_drum", "MeshModel": "mesh_drum"}


def device():
    """The device of the GPU cells (GARNET_TEST_DEVICE, as the GH200 jobs set)."""
    return os.environ.get("GARNET_TEST_DEVICE", "cpu")


# ----------------------------------------------------------------------------- toy data
class Toy:
    """The materials and kinetics of every case (two groups)."""

    def __init__(self):
        from garnet import Kinetics, Material
        self.fuel = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                             nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                             chi=[1.0, 0.0])
        # +0.6 % thermal absorption: a negative step after T_EVENT
        self.fuel_hot = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.0805],
                                 nu_sigma_f=[0.006, 0.13],
                                 sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
        self.refl = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                             nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
        self.absorber = Material(name="absorber", diffusion=[1.0, 0.3], sigma_a=[0.02, 0.5],
                                 nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
        self.kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                                 chi_delayed=[1.0, 0.0])
        # two families, one delayed spectrum per family
        self.kinetics_families = Kinetics(velocities=[1e7, 2e5], beta=[0.003, 0.0035],
                                          decay=[0.05, 0.5],
                                          chi_delayed=[[1.0, 0.0], [0.9, 0.1]])

    def per_material(self, materials):
        """Per-material kinetics equal to the global ones in the fuel, beta 0
        elsewhere: the same physics, so the same power trace."""
        from garnet import Kinetics
        rows = len(materials)
        beta = np.array([[0.0065] if m.name == "fuel" else [0.0] for m in materials])
        return Kinetics(velocities=np.tile([1e7, 2e5], (rows, 1)), beta=beta,
                        decay=[0.08], chi_delayed=[1.0, 0.0])

    def materials_at(self, t):
        return {"fuel": self.fuel_hot} if t > T_EVENT else {}

    def materials_at_off(self, t):
        return {"fuel": self.fuel_hot} if t > T_OFF else {}

    @staticmethod
    def anisotropic(m):
        """``m`` with a true total and P0/P1 scattering moments (P1 = P0 / 10)."""
        from dataclasses import replace
        total = 1.0 / (3.0 * np.asarray(m.diffusion, float))
        p0 = np.array(m.sigma_s, float)
        np.fill_diagonal(p0, 0.0)
        p0[np.diag_indices(len(total))] = total - np.asarray(m.sigma_a, float) - p0.sum(axis=1)
        return replace(m, total=total, sigma_s_moments=np.stack([p0, 0.1 * p0]))


# ----------------------------------------------------------------------------- geometry
def _mix_arrays(shape, fuel_mask, n_materials, absorber_index):
    """A volume mix: 30 % absorber in the fuel cells of ``fuel_mask``."""
    mix = np.full(shape, -1, dtype=np.int64)
    weight = np.zeros(shape)
    mix[fuel_mask] = absorber_index
    weight[fuel_mask] = 0.3
    return mix, weight


def build_geometry(key, toy):
    """(model, lattice or None, description); a fresh model per case."""
    from garnet import CylindricalModel, HexLattice, MeshModel, Model
    fuel, refl, absorber, kin = toy.fuel, toy.refl, toy.absorber, toy.kinetics
    if key in ("cart2d", "cart2d_faces"):
        m = (Model(size=(40.0, 40.0), cells=(4, 4)).fill(refl)
             .add_box(fuel, x=(0, 30), y=(0, 30)).set_boundary("vacuum"))
        if key == "cart2d_faces":
            m.set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"))
        return m.set_kinetics(kin), None, "Model 2-D, 4x4 cells"
    if key in ("cart3d", "cart3d_faces", "cart3d_axial"):
        m = (Model(size=(40.0, 40.0, 40.0), cells=(3, 3, 3)).fill(refl)
             .add_box(fuel, x=(0, 30), y=(0, 30)).set_boundary("vacuum"))
        if key == "cart3d_faces":
            m.set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"),
                           z=("reflective", "vacuum"))
        if key == "cart3d_axial":
            m.set_boundary(z=("reflective", "vacuum"))
        return m.set_kinetics(kin), None, "Model 3-D, 3x3x3 cells, fuel columns"
    if key in ("rz", "rz_faces"):
        m = CylindricalModel(40.0, 40.0, (4, 4)).fill(refl).add_box(fuel, r=(0, 30), z=(0, 30))
        if key == "rz_faces":
            m.set_boundary(z=("reflective", "vacuum"))
        return m.set_kinetics(kin), None, "CylindricalModel r-z, 4x4 cells"
    if key in ("cart2d_mix", "cart3d_mix", "rz_mix"):
        base = {"cart2d_mix": "cart2d", "cart3d_mix": "cart3d", "rz_mix": "rz"}[key]
        model, _, what = build_geometry(base, toy)
        materials = list(model.materials) + [absorber]
        names = [m.name for m in materials]
        cells = np.asarray(model._map).reshape(model.grid.shape)
        mix, weight = _mix_arrays(model.grid.shape, cells == names.index("fuel"),
                                  len(materials), names.index("absorber"))
        bc = model._full_bc()
        out = Model.from_grid(model.grid, materials, cells, bc=bc, mix_material=mix,
                              mix_weight=weight)
        return out.set_kinetics(kin), None, what + ", 30 % absorber blended in the fuel"
    if key in ("mesh3d", "mesh3d_mix"):
        # 2D/1D: one quarter of the plane refined, so with hanging nodes
        base, _, what = build_geometry("cart3d" + key[len("mesh3d"):], toy)
        return base.refine(lambda c: (c[0] < 20) & (c[1] < 20)), None, what + ", refined"
    if key in ("mesh", "mesh_faces"):
        from garnet.mesh import assemble_mesh
        n, h = 4, 10.0
        coords = np.array([(i * h, j * h) for j in range(n + 1) for i in range(n + 1)], float)
        cells = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                  (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)]
        m = (MeshModel(assemble_mesh(coords, cells, [1] * len(cells))).fill(refl)
             .add_box(fuel, x=(0, 30), y=(0, 30)).set_boundary("vacuum"))
        if key == "mesh_faces":
            m.set_boundary(("reflective", "vacuum"))
        return m.set_kinetics(kin), None, "MeshModel, 4x4 quads"
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, fuel)
    if key.endswith("_drum"):
        lattice.set_drum(DRUM_SITE, refl, absorber, 2.0, 4.0, 120.0, angle_deg=0.0)
    if key == "mesh_drum":
        m = lattice.build_mesh(levels=1).to_model()
        return m.set_kinetics(kin), lattice, "MeshModel from HexLattice.build_mesh (drum band)"
    if key.startswith("tri3d"):
        lattice.extrude(20.0, 2)
    lattice.set_kinetics(kin)
    model = lattice.build()
    if key == "tri2d_faces":
        model.set_boundary(("reflective", "vacuum"))
    if key == "tri3d_faces":
        model.set_boundary(z=("reflective", "vacuum"))
    what = ("TriReactor 3-D prisms, 2 layers" if key.startswith("tri3d")
            else "TriReactor 2-D") + (", rotating drum (volume mix)"
                                      if key.endswith("_drum") else "")
    return model, lattice, what


# ----------------------------------------------------------------------------- context
class Ctx:
    """One case's model (built fresh) and the calls of its method."""

    def __init__(self, toy, geometry, method, dev="cpu"):
        self.toy, self.geometry, self.method, self.device = toy, geometry, method, dev
        self.model, self.lattice, self.what = build_geometry(geometry, toy)
        self.is_mesh = geometry.startswith("mesh")
        self.is_tri = geometry.startswith("tri")
        self.is_3d = geometry.startswith(("cart3d", "tri3d", "mesh3d"))

    def tkw(self, steady=False, **sn):
        """Transport settings for the S_N methods (tiny quadratures); with
        ``sn`` settings (e.g. scattering_order) an SN object for every method,
        which the non-S_N methods refuse."""
        from garnet import SN, SN2D1D
        if sn and self.method not in ("sn", "sn-2d1d", "hybrid-sn"):
            return dict(transport=SN(n_polar=1, n_azi=4, **sn))
        if self.method == "sn":
            return dict(transport=SN(n_polar=1, n_azi=4, **sn))
        if self.method == "sn-2d1d":
            return dict(transport=SN2D1D(n_polar=1, n_azi=4, **sn))
        if self.method == "hybrid-sn":
            out = dict(transport=SN(n_polar=1, n_azi=4, **sn))
            if steady:
                out["transport_region"] = ["fuel"]
            return out
        return {}

    def steady(self, model=None, **kw):
        model = self.model if model is None else model
        args = dict(device=self.device, tol_k=1e-10, tol_source=1e-9)
        args.update(self.tkw(steady=True))
        args.update(kw)
        return model.steady(self.method, **args)

    def transient(self, t_end=T_END, dt=DT, model=None, **kw):
        model = self.model if model is None else model
        args = dict(device=self.device, method=self.method)
        args.update(self.tkw())
        args.update(kw)
        return model.transient(t_end, dt, **args)

    def stepper(self, t_end=T_END, dt=DT, **kw):
        args = dict(device=self.device, method=self.method)
        args.update(self.tkw())
        args.update(kw)
        return self.model.stepper(t_end, dt, **args)

    def grid_shape(self):
        if self.is_mesh:
            return (self.model.mesh.n_cells,)
        return tuple(self.model.grid.shape)


def _power(r):
    return np.asarray(r.power, dtype=float)


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _record(r, t_end=T_END, scheme=None):
    """The per-step record every method's result carries."""
    raw = getattr(r, "raw", r)
    times = np.asarray(r.times, dtype=float)
    n = times.size - 1
    _check(abs(times[-1] - t_end) <= 1e-12 * max(1.0, t_end), f"last time {times[-1]!r}")
    _check(np.all(np.isfinite(_power(r))), "power not finite")
    name = getattr(raw, "time_scheme", None)
    _check(name is not None, "no time_scheme")
    _check(scheme is None or name == scheme, f"time_scheme {name!r}, asked {scheme!r}")
    for field in ("time_orders", "step_widths", "step_iterations"):
        value = getattr(raw, field, None)
        _check(value is not None and len(value) == n, f"{field} missing or not one per step")


def _pert(ctx, time_control=None, **kw):
    return ctx.transient(materials_at=ctx.toy.materials_at, time=time_control, **kw)


def _cached(ctx, key, make):
    cache = ctx.__dict__.setdefault("_cache", {})
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _be(ctx):
    return _cached(ctx, "be", lambda: _pert(ctx))


def _differs(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape != b.shape or bool(np.max(np.abs(a - b)) > tol)


def _rebuilt(ctx, geometry):
    """``ctx`` on another geometry (same method and device)."""
    return Ctx(ctx.toy, geometry, ctx.method, ctx.device)


# ----------------------------------------------------------------------------- steady
def p_steady(ctx):
    r = ctx.steady()
    _check(r.converged and np.isfinite(r.k_eff), "not converged")
    _check(getattr(r, "method", ctx.method) == ctx.method, f"result.method {r.method!r}")
    return f"k={r.k_eff:.8f}"


def p_adjoint(ctx):
    fwd = ctx.steady()
    adj = ctx.steady(adjoint=True)
    rel = abs(adj.k_eff - fwd.k_eff) / fwd.k_eff
    _check(rel < 1e-6, f"adjoint k differs from forward by {rel:.1e}")
    _check(getattr(adj, "adjoint", True) is True, "result not flagged adjoint")
    return f"k_adj={adj.k_eff:.8f}"


def p_per_face_boundaries(ctx, partial=False):
    """Different laws on different faces of one model. Partial cells (2D/1D,
    prisms) probe the axial faces only."""
    face = {"cart2d": "cart2d_faces", "cart3d": "cart3d_faces", "rz": "rz_faces",
            "tri2d": "tri2d_faces", "tri3d": "tri3d_faces", "mesh": "mesh_faces",
            "mesh3d": "mesh_faces"}
    key = face[ctx.geometry]
    if partial and ctx.geometry == "cart3d":
        key = "cart3d_axial"
    other = _rebuilt(ctx, key)
    r = other.steady()
    _check(r.converged, "not converged")
    base = ctx.steady()
    _check(abs(r.k_eff - base.k_eff) > 1e-8, "the per-face laws had no effect on k")
    return f"k={r.k_eff:.8f} (all vacuum {base.k_eff:.8f})"


def _beside(where):
    """Triangles of the plane with an edge on the triangles ``where``."""
    from garnet.tri_sn import _EDGES
    out = np.zeros_like(where)
    for t, di, dj, tn, _n in _EDGES:
        for i, j in np.argwhere(where[:, :, tn]):
            if 0 <= i - di < where.shape[0] and 0 <= j - dj < where.shape[1]:
                out[i - di, j - dj, t] = True
    return out


def p_cavity(ctx, partial=False):
    """The central hexagon as an empty channel by free flight: k moves in
    diffusion; the other methods keep k, they mesh it. MeshModel: the prisms
    with one fuel hexagon refined."""
    from garnet.hexraster import cell_sites
    on_mesh = ctx.geometry.startswith("mesh")
    model = _rebuilt(ctx, "tri3d" if on_mesh else ctx.geometry).model
    where = np.zeros(1, bool)
    if getattr(model, "raster", None) is not None:
        R, C = cell_sites(model.raster, 10.0)
        where = (R == 0) & (C == 0)
    plain = model
    if on_mesh:
        far = np.broadcast_to(((R == 1) & (C == 0))[..., None], model.grid.shape).copy()
        near = where
        for _ in range(3):                             # not beside the wall's cells: orthogonal there
            near = near | _beside(near)
        far &= ~np.broadcast_to(near[..., None], far.shape)
        plain = model.refine(far)
        where = np.broadcast_to(where[..., None], model.grid.shape).reshape(-1)[plain.parent]
        model = plain.with_materials({})
    model.set_cavity(where)
    r, base = ctx.steady(model=model), (ctx.steady(model=plain) if on_mesh else ctx.steady())
    _check(r.converged, "not converged")
    moved = abs(r.k_eff - base.k_eff) > 1e-6
    _check(moved == (ctx.method not in ("sn", "sn-2d1d")), f"k {r.k_eff:.8f} with the cavity, {base.k_eff:.8f} without")
    return f"k={r.k_eff:.8f} (meshed {base.k_eff:.8f})"


def p_volume_mix(ctx):
    """Steady solve of a volume-mixed model of this kind."""
    mixed = _rebuilt(ctx, _mix_geometry(ctx.geometry))
    model = mixed.model
    mix = getattr(model, "mix_material", None)
    mix = getattr(model, "_mix_material", None) if mix is None else mix
    _check(mix is not None and np.any(np.asarray(mix) >= 0), "the probe model has no mix")
    r = mixed.steady()
    _check(r.converged and np.isfinite(r.k_eff), "not converged")
    return f"k={r.k_eff:.8f}"


def p_volume_mix_transient(ctx):
    """A transient on the volume-mixed model: a drum rotation on the drum
    lattices, a material step on the other kinds."""
    mixed = _rebuilt(ctx, _mix_geometry(ctx.geometry))
    if mixed.lattice is not None and not mixed.is_mesh:
        lattice, states = mixed.lattice, {}

        def state_at(t):
            angle = 0.0 if t <= T_EVENT else 30.0
            if angle not in states:
                lattice.set_drum_angle(DRUM_SITE, angle)
                states[angle] = lattice.build()
            return states[angle]
        r = mixed.transient(state_at=state_at)
        p = _power(r)
        _check(p[-1] > 1.0 + 1e-6, f"P(end)={p[-1]:.6g}: withdrawing the drum should raise P")
        return f"P_end={p[-1]:.6f} (drum rotation)"
    r = _pert(mixed)
    p = _power(r)
    _check(0.0 < p[-1] < 1.0, f"P(end)={p[-1]:.4g}")
    return f"P_end={p[-1]:.6f}"


def p_anisotropic_scattering(ctx):
    """Steady solve with SN(scattering_order=1) on P1 data."""
    model = ctx.model.with_materials({m.name: Toy.anisotropic(m) for m in ctx.model.materials
                                      if m.name in ("fuel", "refl")})
    r = ctx.steady(model=model, **ctx.tkw(steady=True, scattering_order=1))
    _check(r.converged, "not converged")
    return f"k={r.k_eff:.8f}"


def p_anisotropic_transient(ctx):
    """A null transient with SN(scattering_order=1) on P1 data."""
    model = ctx.model.with_materials({m.name: Toy.anisotropic(m) for m in ctx.model.materials
                                      if m.name in ("fuel", "refl")})
    r = ctx.transient(model=model, **ctx.tkw(scattering_order=1))
    drift = float(np.max(np.abs(_power(r) - 1.0)))
    _check(drift < 1e-4, f"null transient drifts by {drift:.1e}")
    return f"drift={drift:.1e}"


# ----------------------------------------------------------------------------- transient
def p_transient(ctx):
    """Unperturbed fixed-step backward-Euler transient from the eigenstate."""
    r = ctx.transient(steady_kwargs=TIGHT, tol_step=1e-9)
    drift = float(np.max(np.abs(_power(r) - 1.0)))
    _record(r, T_END, "backward-euler")
    _check(drift <= DRIFT_LIMIT, f"unperturbed power drifts by {drift:.1e}")
    _check(getattr(r, "method", ctx.method) == ctx.method, f"result.method {r.method!r}")
    return f"drift={drift:.1e} k0={float(r.k0):.8f}"


def _scheme(ctx, name, label, order=None, weight=None):
    from garnet import TimeControl
    r = _pert(ctx, TimeControl(scheme=name, weight=weight))
    _record(r, T_END, label)
    orders = list(getattr(r.raw, "time_orders", []) or [])
    if order is not None:
        expect = [min(i + 1, order) for i in range(len(orders))]
        _check(orders == expect, f"time_orders {orders}, expected {expect}")
    _check(_differs(_power(r), _power(_be(ctx))), f"{label} equals backward Euler")
    return f"{label} P_end={_power(r)[-1]:.6f}"


def p_scheme_be(ctx):
    r = _be(ctx)
    _record(r, T_END, "backward-euler")
    p = _power(r)
    _check(0.0 < p[-1] < 1.0, f"P(end)={p[-1]:.4g}: a negative step should lower the power")
    return f"P_end={p[-1]:.6f}"


def p_scheme_bdf(ctx):
    """BDF2 and BDF6 (BDF3-BDF5 share the code path)."""
    return "; ".join(_scheme(ctx, f"bdf{q}", f"bdf{q}", q) for q in (2, 6))


def p_scheme_cn(ctx):
    return _scheme(ctx, "crank-nicolson", "crank-nicolson")


def p_scheme_theta(ctx):
    return _scheme(ctx, "theta", "theta(0.7)", weight=0.7)


def p_scheme_ftm(ctx):
    from garnet import TimeControl
    r = _pert(ctx, TimeControl(scheme="ftm-bdf2"))
    _record(r, T_END, "ftm-bdf2")
    return f"P_end={_power(r)[-1]:.6f}"


def p_width_list(ctx):
    """An explicit list of widths, under BDF2 and Crank-Nicolson."""
    from garnet import TimeControl
    out = []
    for scheme in ("bdf2", "crank-nicolson"):
        r = _pert(ctx, TimeControl(scheme=scheme), dt=list(WIDTHS))
        _record(r, T_END, scheme)
        widths = list(getattr(r.raw, "step_widths", []) or [])
        _check(np.allclose(widths, WIDTHS, rtol=0, atol=1e-15), f"step_widths {widths}")
        out.append(f"{scheme} P_end={_power(r)[-1]:.6f}")
    return "; ".join(out)


def p_graded_start(ctx):
    from garnet import TimeControl
    graded = _pert(ctx, TimeControl(scheme="bdf3", startup="graded"))
    _record(graded, T_END, "bdf3")
    n_g = len(graded.times) - 1
    _check(n_g > 4, f"startup='graded' took {n_g} steps, as the uniform start")
    return f"steps={n_g}"


def _event_check(r):
    times = np.asarray(r.times, float)
    hit = np.flatnonzero(times == T_OFF)
    _check(hit.size == 1, f"no step ends exactly on the event {T_OFF}")
    orders = list(getattr(r.raw, "time_orders", []) or [])
    i = int(hit[0])
    _check(i >= len(orders) or orders[i] == 1, "the step leaving the event is not order 1")
    return orders


def p_events(ctx):
    from garnet import TimeControl
    r = ctx.transient(materials_at=ctx.toy.materials_at_off, event_times=[T_OFF],
                      time=TimeControl(scheme="bdf2"))
    _record(r, T_END, "bdf2")
    return f"orders={_event_check(r)}"


def p_events_graded(ctx):
    from garnet import TimeControl
    kw = dict(materials_at=ctx.toy.materials_at_off, event_times=[T_OFF],
              time=TimeControl(scheme="bdf3", startup="graded"))
    r = ctx.transient(**kw)
    _record(r, T_END, "bdf3")
    return f"steps={len(r.times) - 1} orders={_event_check(r)}"


def _adaptive(**kw):
    from garnet import AdaptiveBDF, TimeControl
    return TimeControl(scheme="bdf3", adaptive=AdaptiveBDF(rtol=1e-2, automatic_order=True),
                       **kw)


def _adaptive_check(r):
    _record(r, T_END, "bdf3")
    n = len(r.times) - 1
    for field in ("local_errors", "next_time_orders"):
        value = getattr(r.raw, field, None)
        _check(value is not None and len(value) == n, f"{field} not one per step")
    for field in ("rejected_times", "rejected_step_widths", "rejected_errors"):
        _check(getattr(r.raw, field, None) is not None, f"no {field}")


def p_adaptive_bdf(ctx):
    r = _pert(ctx, _adaptive())
    _adaptive_check(r)
    return f"steps={len(r.times) - 1}"


def p_adaptive_events(ctx):
    r = ctx.transient(materials_at=ctx.toy.materials_at_off, event_times=[T_OFF],
                      time=_adaptive())
    _adaptive_check(r)
    _check(np.any(np.asarray(r.times) == T_OFF), f"no step ends exactly on {T_OFF}")
    return f"steps={len(r.times) - 1}"


def p_adaptive_ftm(ctx):
    from garnet import AdaptiveFTM, TimeControl
    r = _pert(ctx, TimeControl(adaptive=AdaptiveFTM(rtol=1e-2)))
    _record(r, T_END, "ftm-bdf2")
    return f"steps={len(r.times) - 1}"


def p_graded_adaptive(ctx):
    """A graded start with adaptive control: refused by every method."""
    r = _pert(ctx, _adaptive(startup="graded"))
    raise AssertionError(f"startup='graded' accepted with adaptive control "
                         f"({len(r.times) - 1} steps)")


def p_on_step(ctx):
    """on_step after each accepted step, never at t = 0, grid-layout copies."""
    calls = []

    def hook(t, flux, power):
        calls.append(float(t))
        try:
            flux[0][...] = 0.0      # a private copy: no effect on the march
        except (TypeError, ValueError):
            flux[0][:] = 0.0
    r = _pert(ctx, on_step=hook)
    _check(0.0 not in calls, "on_step called at t = 0")
    _check(len(calls) == len(r.times) - 1, f"{len(calls)} calls for {len(r.times) - 1} steps")
    # 2D/1D: two identical marches differ in the last digits on the GH200's
    # aarch64 CPU (this cell failed at 1e-12 there, full run of 2026-12-26;
    # bit for bit on x86-64), and the march's own arrays handed instead of
    # copies move P by 2.5e-7 (TriReactor-3d, CPU)
    tol = 1e-10 if ctx.method == "sn-2d1d" else 1e-12
    _check(not _differs(_power(r), _power(_be(ctx)), tol),
           "zeroing the flux handed to on_step changed the march")
    return f"calls={len(calls)}"


def p_initial_steady(ctx):
    st = ctx.steady(keep_solver=True)
    r = ctx.transient(initial_steady=st)
    _check(float(r.k0) == float(st.k_eff), f"k0 {r.k0!r} != initial_steady k {st.k_eff!r}")
    return f"k0={float(r.k0):.8f}"


def p_per_material_kinetics(ctx):
    model = ctx.model.with_materials({})
    model.set_kinetics(ctx.toy.per_material(model.materials))
    r = ctx.transient(model=model, materials_at=ctx.toy.materials_at)
    diff = float(np.max(np.abs(_power(r) - _power(_be(ctx)))))
    _check(diff < 1e-6, f"per-material kinetics equal to the global ones change P by {diff:.1e}")
    return f"max|dP|={diff:.1e}"


def p_chi_per_family(ctx):
    model = ctx.model.with_materials({})
    model.set_kinetics(ctx.toy.kinetics_families)
    r = ctx.transient(model=model, materials_at=ctx.toy.materials_at)
    _record(r, T_END)
    return f"P_end={_power(r)[-1]:.6f}"


def _flow(ctx):
    """A PrecursorFlow on the model's grid (the sweep's)."""
    from garnet import ExternalLoop, PrecursorFlow
    if ctx.is_mesh:
        grid = ctx.model._mesh_grid()[0]
        return PrecursorFlow(grid, np.zeros((3, ctx.model.mesh.n_cells)))
    grid = ctx.model.grid
    velocity = np.zeros((3,) + tuple(grid.shape))
    names = [m.name for m in ctx.model.materials]
    if ctx.is_tri:
        fluid = (ctx.model.material_map == names.index("fuel")) & ctx.model.active
        velocity[2 if ctx.is_3d else 0][fluid] = 20.0
        loop = ExternalLoop(transit_time=1.0) if ctx.is_3d else None
        return PrecursorFlow(grid, velocity, fluid=fluid, loop=loop)
    if ctx.geometry.startswith("cart3d"):
        fluid = np.asarray(ctx.model._map).reshape(grid.shape) == names.index("fuel")
        velocity[2][fluid] = 20.0
        return PrecursorFlow(grid, velocity, fluid=fluid, loop=ExternalLoop(transit_time=1.0))
    velocity[1 if ctx.geometry.startswith("cart2d") else 2] = 20.0
    return PrecursorFlow(grid, velocity, loop=ExternalLoop(transit_time=1.0))


def p_precursor_flow(ctx):
    r = ctx.transient(solver_kwargs=dict(precursor_flow=_flow(ctx)), steady_kwargs=TIGHT,
                      tol_step=1e-9)
    drift = float(np.max(np.abs(_power(r) - 1.0)))
    _record(r, T_END)
    _check(drift <= DRIFT_LIMIT, f"unperturbed transient with flow drifts by {drift:.1e}")
    return f"k0={float(r.k0):.8f} drift={drift:.1e}"


def p_state_at(ctx):
    """state_at (cached models) and at= (raw arrays) equal materials_at."""
    hot = ctx.model.with_materials({"fuel": ctx.toy.fuel_hot})
    r = ctx.transient(state_at=lambda t: hot if t > T_EVENT else ctx.model)
    diff = float(np.max(np.abs(_power(r) - _power(_be(ctx)))))
    _check(diff < 1e-9, f"state_at differs from materials_at by {diff:.1e}")
    return f"max|dP|={diff:.1e}"


# ----------------------------------------------------------------------------- stepper
def _stepper(ctx, time_control, **kw):
    return ctx.stepper(materials_at=ctx.toy.materials_at, time=time_control, **kw)


def p_stepper(ctx):
    """Four fixed BDF2 steps equal transient() with the same widths."""
    from garnet import TimeControl
    stepper = _stepper(ctx, TimeControl(scheme="bdf2"))
    for _ in range(4):
        stepper.advance(DT)
    ref = _pert(ctx, TimeControl(scheme="bdf2"))
    mine = np.asarray(stepper.result().power, float)
    _record(stepper.result(), T_END, "bdf2")
    _check(not _differs(mine, _power(ref)), "stepper power differs from transient()")
    return f"P_end={mine[-1]:.6f}"


def p_stepper_widths(ctx):
    """A host changing the width under BDF2 and Crank-Nicolson."""
    from garnet import TimeControl
    out = []
    for scheme in ("bdf2", "crank-nicolson"):
        stepper = _stepper(ctx, TimeControl(scheme=scheme))
        for w in WIDTHS:
            stepper.advance(w)
        _check(abs(stepper.time - T_END) < 1e-12, f"time {stepper.time}")
        out.append(f"{scheme} P={stepper.power:.6f}")
    return "; ".join(out)


def p_stepper_adaptive(ctx):
    from garnet import AdaptiveBDF, TimeControl
    stepper = _stepper(ctx, TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-2)))
    stepper.advance(0.01)
    stepper.advance(0.01)
    r = stepper.result()
    _check(abs(stepper.time - T_END) < 1e-12, f"time {stepper.time}")
    _check(getattr(r, "local_errors", None) is not None, "no local_errors")
    return f"steps={len(r.times) - 1}"


def p_stepper_adaptive_ftm(ctx):
    from garnet import AdaptiveFTM, TimeControl
    stepper = _stepper(ctx, TimeControl(adaptive=AdaptiveFTM(rtol=1e-2)))
    stepper.advance(0.01)
    stepper.advance(0.01)
    _check(abs(stepper.time - T_END) < 1e-12, f"time {stepper.time}")
    return f"P={stepper.power:.6f}"


def p_stepper_restart(ctx):
    from garnet import TimeControl
    stepper = _stepper(ctx, TimeControl(scheme="bdf2"))
    stepper.advance(DT)
    stepper.advance(DT)
    stepper.restart()
    stepper.advance(DT)
    stepper.advance(DT)
    orders = list(getattr(stepper.result(), "time_orders", []) or [])
    _check(len(orders) == 4 and orders[2] == 1, f"time_orders {orders}")
    return f"orders={orders}"


def p_checkpoint(ctx):
    from garnet import TimeControl
    def make():
        return _stepper(ctx, TimeControl(scheme="bdf2"))
    ref = make()
    ref.advance(DT)
    ref.advance(DT)
    blob = ref.state_to_bytes()
    ref.advance(DT)
    ref.advance(DT)
    fresh = make()
    fresh.restore_state(fresh.state_from_bytes(blob))
    fresh.advance(DT)
    fresh.advance(DT)
    _check(fresh.power == ref.power, f"restored march differs by {abs(fresh.power - ref.power)}")
    return f"bytes={len(blob)}"


def p_stepper_graded(ctx):
    """A graded start in a stepper: the host chooses the widths (refused)."""
    from garnet import TimeControl
    _stepper(ctx, TimeControl(scheme="bdf3", startup="graded"))
    raise AssertionError("a graded start was accepted by stepper()")


# ----------------------------------------------------------------------------- quasi-static
def _qs(ctx, shape_dt=0.01, method="iqs", scheme=None, **kw):
    from garnet import QuasiStatic, TimeControl
    tc = TimeControl(scheme=scheme, quasistatic=QuasiStatic(shape_dt=shape_dt, method=method))
    return ctx.transient(materials_at=ctx.toy.materials_at, time=tc, **kw)


def _qs_check(ctx, r):
    _check(getattr(r, "method", None) == ctx.method, f"result.method {r.method!r}")
    _check(getattr(r.steady, "method", None) == ctx.method, "result.steady.method")
    for field in ("time_scheme", "time_orders", "step_iterations", "step_widths"):
        _check(hasattr(r.raw, field), f"quasi-static result lacks {field}")
    _check(np.all(np.isfinite(_power(r))), "power not finite")


def p_quasistatic(ctx):
    r = _qs(ctx)
    _qs_check(ctx, r)
    return f"P_end={_power(r)[-1]:.6f}"


def p_quasistatic_adiabatic(ctx):
    r = _qs(ctx, method="adiabatic")
    _qs_check(ctx, r)
    return f"P_end={_power(r)[-1]:.6f}"


def p_quasistatic_scheme(ctx):
    r = _qs(ctx, scheme="bdf2")
    _qs_check(ctx, r)
    _check(_differs(_power(r), _power(_qs(ctx))), "scheme='bdf2' had no effect")
    return f"P_end={_power(r)[-1]:.6f}"


def p_quasistatic_initial_steady(ctx):
    st = ctx.steady(keep_solver=True)
    r = _qs(ctx, initial_steady=st)
    _qs_check(ctx, r)
    _check(float(r.k0) == float(st.k_eff), "k0 is not the initial_steady k")
    return f"k0={float(r.k0):.8f}"


def p_quasistatic_events(ctx):
    """event_times in a quasi-static march (refused: full-transient setting)."""
    r = _qs(ctx, event_times=[T_OFF])
    raise AssertionError(f"event_times accepted by the quasi-static march "
                         f"(P_end={_power(r)[-1]:.6f})")


def p_quasistatic_width_list(ctx):
    """A list of widths in a quasi-static march (refused: one fixed dt)."""
    r = _qs(ctx, dt=list(WIDTHS))
    raise AssertionError(f"a width list accepted by the quasi-static march "
                         f"(P_end={_power(r)[-1]:.6f})")


# ----------------------------------------------------------------------------- coupled
def _thermal(ctx):
    from garnet.thermal import ThermalMaterial
    spec = {}
    for m in ctx.model.materials:
        if m.name == "void":
            continue
        spec[m.name] = (ThermalMaterial(conductivity=0.25, sink_coeff=0.02,
                                        sink_temperature=600.0, heat_capacity=2.5)
                        if m.name == "fuel" else
                        ThermalMaterial(conductivity=0.35, heat_capacity=2.0))
    ctx.model.configure_thermal(spec, total_power=1.0e4, ambient_temperature=600.0)


def _method_kw(ctx):
    return {} if ctx.method == "diffusion" else {"method": ctx.method}


def p_coupled_steady(ctx):
    _thermal(ctx)
    r = ctx.model.coupled_steady(device=ctx.device, **_method_kw(ctx))
    k = float(getattr(r, "k_eff", np.nan))
    _check(np.isfinite(k), "k not finite")
    return f"k={k:.8f}"


def p_coupled_transient(ctx):
    _thermal(ctx)
    r = ctx.model.coupled_transient(T_END, DT, device=ctx.device,
                                    materials_at=ctx.toy.materials_at, **_method_kw(ctx))
    p = np.asarray(r.power, float)
    _check(np.all(np.isfinite(p)), "power not finite")
    return f"P_end={p[-1]:.6f}"


def p_coupled_quasistatic(ctx):
    from garnet import QuasiStatic, TimeControl
    _thermal(ctx)
    r = ctx.model.coupled_transient(
        T_END, DT, device=ctx.device, materials_at=ctx.toy.materials_at,
        time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)), **_method_kw(ctx))
    p = np.asarray(r.power, float)
    _check(np.all(np.isfinite(p)), "power not finite")
    return f"P_end={p[-1]:.6f}"


# ----------------------------------------------------------------------------- analysis
def p_effective_kinetics(ctx):
    fwd = ctx.steady(keep_solver=True)
    adj = ctx.steady(adjoint=True, keep_solver=True)
    ek = fwd.effective_kinetics(adj)
    beta = float(np.sum(ek.beta_eff)) if hasattr(ek, "beta_eff") else float(ek.beta_total)
    _check(0.0 < beta < 0.02, f"beta_eff {beta}")
    return f"beta_eff={beta:.6f}"


def p_reactivity_worth(ctx):
    fwd = ctx.steady()
    adj = ctx.steady(adjoint=True)
    hot = ctx.model.with_materials({"fuel": ctx.toy.fuel_hot})
    w = ctx.model.reactivity_worth(hot, forward=fwd, adjoint=adj)
    _check(np.isfinite(w.first_order_pcm) and w.first_order_pcm < 0.0,
           f"worth {w.first_order_pcm}")
    return f"worth={w.first_order_pcm:.3f} pcm"


def _sph_problem(ctx):
    reference = ctx.model.steady("diffusion", device=ctx.device, tol_k=1e-10, tol_source=1e-9)
    regions = np.asarray(ctx.model.material_map)
    return reference, regions


def p_sph(ctx):
    """Plain SPH of the model against its own diffusion solve (factors 1),
    the coarse model solved by ``method``."""
    reference, regions = _sph_problem(ctx)
    out = ctx.model.sph(reference, regions, method=ctx.method, device=ctx.device,
                        normalization="none")
    _check(out.converged, "SPH did not converge")
    return f"iterations={out.iterations}"


def p_sph_df(ctx):
    """SPH-DF on the regions owning the exposed faces."""
    reference, regions = _sph_problem(ctx)
    names = [m.name for m in ctx.model.materials]
    out = ctx.model.sph(reference, regions, method=ctx.method, device=ctx.device,
                        boundary_regions=[names.index("fuel")])
    _check(out.converged, "SPH-DF did not converge")
    return f"iterations={out.iterations}"


def p_noise(ctx):
    from garnet import NoiseSource
    source = {"fuel": NoiseSource(d_sigma_a=[0.0, 1e-4])}
    r = ctx.model.noise(1.0, source, angular=ctx.method, device=ctx.device)
    d = np.asarray(r.d_flux[1]) if hasattr(r, "d_flux") else None
    _check(d is None or np.all(np.isfinite(d)), "noise not finite")
    return "noise solved"


def p_gpu(ctx, partial=False):
    """Steady and an unperturbed transient on the GPU (GARNET_TEST_DEVICE=gpu);
    partial cells (and the steady-only hybrid) the steady solve only."""
    if ctx.device != "gpu":
        raise RuntimeError("the gpu cells run with GARNET_TEST_DEVICE=gpu")
    info = p_steady(ctx)
    if ctx.method != "hybrid-sn" and not partial:
        info += "; " + p_transient(ctx)
    return info


PROBES = {name[2:]: fn for name, fn in dict(globals()).items()
          if name.startswith("p_") and callable(fn)}
#: probes that take ``partial=True`` (their restricted variant for "partial" cells)
PARTIAL_PROBES = ("per_face_boundaries", "cavity", "gpu")


def _mix_geometry(geometry):
    if geometry == "mesh3d":
        return "mesh3d_mix"
    return KIND_MIX_GEOMETRY[_kind_of_geometry(geometry)]


def _kind_of_geometry(geometry):
    for kind, key in KIND_GEOMETRY.items():
        if geometry == key or geometry.startswith(key + "_"):
            return kind
    raise KeyError(geometry)


_TOY = None


def toy():
    global _TOY
    if _TOY is None:
        _TOY = Toy()
    return _TOY


def run_cell(kind, method, feature, *, partial=False, dev=None):
    """Run one probe on a fresh tiny model of ``kind``; its info string."""
    dev = ("cpu" if feature != "gpu" else device()) if dev is None else dev
    geometry = KIND_GEOMETRY[kind]
    if (kind, method) == ("MeshModel", "sn-2d1d"):
        geometry = "mesh3d"
    ctx = Ctx(toy(), geometry, method, dev)
    probe = PROBES[feature]
    if feature in PARTIAL_PROBES:
        return probe(ctx, partial=partial)
    return probe(ctx)
