"""Angular moments of an S_N or 2D/1D solve (:meth:`garnet.SteadyView.angular_moments`):
one more sweep per group with the solver's own converged source."""

from __future__ import annotations

import math

import numpy as np

from ._qs_shapes import _cell_ordinates, _isotropic_sources, eigen_psi
from .backend import asnumpy
from .capabilities import Unsupported
from .linalg import gmres

DEFINITION = (
    "cell averages of integral R(Omega) psi dOmega, psi normalised so that R = 1 gives the "
    "scalar flux. current: R = (Omega_x, Omega_y, Omega_z). R20 = (3 Omega_z^2 - 1) / 2, "
    "R2c1 = sqrt(3) Omega_x Omega_z, R2s1 = sqrt(3) Omega_y Omega_z, "
    "R2c2 = sqrt(3)/2 (Omega_x^2 - Omega_y^2), R2s2 = sqrt(3) Omega_x Omega_y; "
    "x, y, z are the axes of this file. Not the phi2 of an SP_N solve.")

SOURCE_2D1D = ("current x, y and R2c2, R2s2: planar S_N; current z: axial solver, the mean "
               "of the cell's two face currents; R20, R2c1, R2s1: not defined by 2D/1D")


def harmonics(omega, order):
    """(names, l, R) of the real spherical harmonics l = 0 .. ``order`` at the
    directions ``omega`` (M, 3), R (J, M): Schmidt semi-normalised,
    P_l(O . O') = sum_k R_lk(O) R_lk(O'), polar axis z, without the
    Condon-Shortley sign, so that R1c1, R1s1, R10 are Omega_x, Omega_y, Omega_z."""
    from scipy.special import lpmv
    x, y, z = np.asarray(omega, float).T
    azimuth, names, ls, rows = np.arctan2(y, x), [], [], []
    for l in range(order + 1):
        names.append(f"R{l}0")
        ls += [l] * (2 * l + 1)
        rows.append(lpmv(0, l, z))
        for k in range(1, l + 1):
            size = (-1) ** k * math.sqrt(2.0 * math.factorial(l - k) / math.factorial(l + k))
            p = size * lpmv(k, l, z)
            names += [f"R{l}c{k}", f"R{l}s{k}"]
            rows += [p * np.cos(k * azimuth), p * np.sin(k * azimuth)]
    return names, np.array(ls), np.array(rows)


def _weights(solver, axes, order):
    """(names, w R) at the ordinates of ``solver``; ``axes`` (2 or 3, 3) are
    its axes in the frame of the file. A 2-D set holds one hemisphere for
    both: R is then the mean over the two."""
    plane = [np.asarray(asnumpy(a), float) for a in (solver.mu, solver.eta)]
    axes = np.asarray(axes, float)
    normal = np.cross(axes[0], axes[1])
    if getattr(solver, "is3d", False) and not getattr(solver, "planar", False):
        sides = [np.asarray(asnumpy(solver.xi), float)]
    else:
        up = np.sqrt(np.maximum(0.0, 1.0 - plane[0] ** 2 - plane[1] ** 2))
        sides = [up, -up]
    w = np.asarray(asnumpy(solver.w), float)
    parts = [harmonics(np.outer(plane[0], axes[0]) + np.outer(plane[1], axes[1])
                       + np.outer(z, normal), order) for z in sides]
    names, ls = parts[0][:2]
    R = np.mean([p[2] for p in parts], axis=0)
    if order > 2:
        full = np.concatenate([p[2] for p in parts], axis=1)
        gram = (full * np.tile(w / len(sides), len(sides))) @ full.T
        error = np.abs(gram - np.diag(1.0 / (2.0 * ls + 1.0))).max()
        if error > 1e-8:
            raise ValueError(f"the ordinates of this solve do not resolve the moments of order "
                             f"{order} (error {error:.1e}): solve with more of them")
    return names, R * w


def _by_cell(xp, engine, Rw, psi):
    """(J, N) moments, host, of an angular flux in the layout of a structured engine."""
    f, cells = _cell_ordinates(engine, psi)
    values = (xp.asarray(Rw) @ f.reshape(f.shape[0], -1)).reshape(len(Rw), *f.shape[1:])
    values = asnumpy(values.mean(axis=2))
    if cells is None:
        return values
    out = np.zeros((len(Rw), int(np.prod(engine.grid.shape))))
    out[:, np.asarray(asnumpy(cells))] = values
    return out


def _triangular(solver, flux, k, Rw):
    """Triangular S_N."""
    xp = np if solver.engine == "lu" else solver.xp
    for psi in eigen_psi(xp, solver, flux, k):
        yield _by_cell(xp, solver, Rw, psi)


def _cartesian(solver, flux, k, Rw):
    """Cartesian S_N. The flux that mirrors send back is solved for by GMRES,
    a few sweeps: repeated reflection is slow between two facing mirrors, where
    diamond difference hardly damps ordinates along them."""
    s, xp = solver, solver.xp

    def back(q, g, v=None):
        out = s._sweep(q, xp.asarray(s.st[g]), s._zero_inc() if v is None else s._unflat_inc(v))[1]
        return s._flat_inc(s._reflect(out))
    for g, (_, source) in enumerate(_isotropic_sources(xp, s, flux, k)):
        q, incoming = source.reshape(s.nx, s.ny), s._zero_inc()
        if s._reflective:
            b, none = back(q, g), xp.zeros_like(q)
            v, _ = gmres(lambda x: x - back(none, g, x), b, b.copy(), None, np, rtol=1e-12,
                         atol=0.0, maxiter=400, precond=lambda r: r, restart=40,
                         raise_on_fail=False)
            incoming = s._unflat_inc(v)
        psi = s._sweep_transient(q, xp.asarray(s.st[g]), incoming, None)[2]
        yield _by_cell(xp, s, Rw, psi)


def _mesh(solver, k, Rw):
    """S_N on an unstructured mesh, and the planes of 2D/1D on one (whose
    within-group source has the axial leakage in it)."""
    s, phi, home = solver, solver.point_flux, solver.home

    def points(x):
        return np.asarray(x).reshape(-1)[home]
    fission = sum(points(s.nsf[g]) * phi[g] for g in range(s.G)) / k
    for g in range(s.G):
        q = points(s.chi[g]) * fission + s._within(g, phi[g])
        for gf in range(s.G):
            if gf != g and s.scatter[gf][g] is not None:
                q = q + points(s.scatter[gf][g]) * phi[gf]
        psi = s._sweep(g, q, s._incoming[g], keep_psi=True)[-1]
        xp = np if s.engine == "lu" else s.xp
        values = asnumpy(xp.asarray(Rw) @ psi)               # per unknown: cell or corner
        if s.engine == "levels":
            values = values[:, s._levels.pad]
        yield np.stack([np.bincount(s.cell, weights=v * s.volume, minlength=s.N)
                        for v in values]) / s.grid.cell_volume


def _layered(solver, flux, k, Rw):
    """The planes of the structured 2D/1D solvers, all in one planar engine;
    the axial leakage joins the isotropic source, corner by corner where the
    solve has it so."""
    from .sn2d1d_stepper import _cartesian_sweep, _cartesian_sweep_fused
    from .sn import _QUADS
    s, p = solver, solver.planar
    cartesian = not hasattr(p, "scheme")
    xp = p.xp if p.engine == "levels" else np
    stacked = [xp.asarray(s.to_stacked(f).reshape(-1)) for f in flux]
    held = getattr(p, "_last_moments", None)
    if p._aniso and not p._corner:
        p._last_moments = [s.to_stacked(m) for m in s.last_moments]
    try:
        for g, (_, source) in enumerate(_isotropic_sources(xp, p, stacked, k)):
            source = source + s._neighbour_coupling(g, xp)(stacked[g])
            if not cartesian:
                other = s._corner_couple(g)(p._cphi[g]) if p._corner else None
                values = _by_cell(xp, p, Rw, p.steady_psi(g, source, other=other))
            elif p._wavefront_engine() == "fused":           # (M, nz, nx ny)
                psi = _cartesian_sweep_fused(p, g, source)[1]
                values = asnumpy(xp.asarray(Rw) @ psi.reshape(p.M, -1))
            else:                                            # by quadrant, along its sweep
                psi, values = _cartesian_sweep(p, g, source)[1], 0.0
                for q, (fx, fy) in enumerate(_QUADS):
                    part = xp.asarray(Rw[:, p._qsel[q]]) @ psi[q].reshape(p.M // 4, -1)
                    part = part.reshape(-1, p.nz, p.nx, p.ny)
                    values = values + part[:, :, ::(1 if fx else -1), ::(1 if fy else -1)]
                values = asnumpy(values).reshape(len(Rw), -1)
            yield s.from_stacked(values).reshape(len(Rw), -1)
    finally:
        if p._aniso and not p._corner:
            p._last_moments = held


def _axial_current(solver, flux):
    """(G, *cells) J_z of a structured 2D/1D solve: the mean of the two face
    currents of its axial operator."""
    s, axial = solver, solver.axial
    columns = np.stack([s.to_stacked(f).reshape(-1)[s._cols] for f in flux])
    if s.axial_sp3 is not None:
        faces = s.axial_sp3.currents(columns)
    else:
        faces = axial.currents(columns)
        if s.axial_nodal is not None:
            # the operator with the drift D^ of the last nodal solve: the
            # coefficients of J in its bands (axial_nodal.drift_bands)
            if s.nz < 2:
                raise Unsupported("the axial current of the nodal closure needs two layers")
            leak = np.stack([(s._axial_matrix(g, s._drift_cur[g])
                              @ s.to_stacked(flux[g]).reshape(-1))[s._cols] for g in range(s.G)])
            for g in range(s.G):
                _, lower, upper = s._drift_cur[g]
                faces[g, :, 1:-1] += (upper * axial.widths[:-1] * columns[g][:, 1:]
                                      - lower * axial.widths[1:] * columns[g][:, :-1])
            net = leak * axial.widths                        # J_top - J_bottom of every cell
            faces[..., 0] = faces[..., 1] - net[..., 0]
            faces[..., -1] = faces[..., -2] + net[..., -1]
    out = np.zeros((s.G, s.planar.N))
    out[:, s._cols] = 0.5 * (faces[..., :-1] + faces[..., 1:])
    return np.stack([s.from_stacked(x) for x in out])


def _mesh_axial_current(solver, flux):
    """(G, cells) J_z of 2D/1D on a mesh, as :func:`_axial_current`."""
    s, grid = solver, solver.grid
    _, _, inner, ends, drift, end_drift = s._axial_data()
    a, b = grid.face_owner[s._up], grid.face_neighbor[s._up]
    c = grid.boundary_owner[s._ends]
    area = grid.cell_volume / np.asarray(s.layers.height)[s.layers.layer]
    out = []
    for g, p in enumerate(flux):
        J = (inner[g] * (p[a] - p[b]) + drift[g] * (p[a] + p[b])) * s._rise    # upwards, times area
        Jb = (ends[g] + end_drift[g]) * p[c] * s._end_rise
        total = sum(np.bincount(at, weights=x, minlength=s.N)
                    for at, x in ((a, J), (b, J), (c, Jb)))
        out.append(0.5 * total / area)
    return np.stack(out)


def angular_moments(solver, flux, k, order=2, tolerance=1e-5):
    """{name: (G, *cells)} of a converged solve, ``current`` (G, 3, *cells), and
    the largest difference between the zeroth moment of the sweeps and
    ``flux`` over the group's largest flux (:meth:`garnet.SteadyView.angular_moments`)."""
    from .mesh_2d1d import MeshSN2D1DSolver
    from .mesh_sn import MeshSNTransportSolver
    from .sn import SNTransportSolver
    from .sn_2d1d import TriSN2D1DSolver
    from .tri_sn import TriSNTransportSolver
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError("order must be a positive integer")
    order, planes = int(order), isinstance(solver, (TriSN2D1DSolver, MeshSN2D1DSolver))
    if planes and order > 2:
        raise ValueError("2D/1D defines the moments up to order 2 only")
    engine = solver.planar if isinstance(solver, TriSN2D1DSolver) else solver
    axes = np.eye(3)[:2]
    if isinstance(engine, TriSNTransportSolver):
        # the solver counts its azimuth from the lattice's column direction, 30
        # degrees from the x axis of the core and of the file (TriRaster)
        axes = np.array([[math.sqrt(0.75), 0.5, 0.0], [-0.5, math.sqrt(0.75), 0.0]])
    elif isinstance(engine, MeshSNTransportSolver) and engine.mesh.plane_frame is not None:
        axes = engine.mesh.plane_frame[1]
    names, Rw = _weights(engine, axes, order)
    flux = np.asarray(flux, float)
    if isinstance(solver, MeshSNTransportSolver):
        if getattr(solver, "point_flux", None) is None:
            raise ValueError("the solver has no converged state")
        swept = _mesh(solver, k, Rw)
    elif planes:
        swept = _layered(solver, flux, k, Rw)
    elif isinstance(solver, SNTransportSolver):
        swept = _cartesian(solver, flux, k, Rw)
    elif isinstance(solver, TriSNTransportSolver):
        swept = _triangular(solver, flux, k, Rw)
    else:
        raise TypeError(f"{type(solver).__name__} is not an S_N or 2D/1D solver")
    values = np.stack(list(swept)).reshape((len(flux), len(names)) + flux.shape[1:])
    if getattr(engine, "_corner", False):
        engine._cfield_cache.clear()
    off = max(float(np.abs(v[0] - f).max() / np.abs(f).max()) for v, f in zip(values, flux))
    if not off <= tolerance:
        raise ValueError(f"one sweep of the solver's source gives a scalar flux {off:.1e} off the "
                         f"result (allowed: {tolerance:.1e}): the solve was not converged, or "
                         "the solver was used for another one since")
    out = {name: values[:, j] for j, name in enumerate(names) if name[1] != "0"}
    out = {"current": np.stack([out.pop("R1c1"), out.pop("R1s1"), out.pop("R10")], axis=1), **out}
    if planes:
        J = (_mesh_axial_current if isinstance(solver, MeshSN2D1DSolver) else _axial_current)
        out["current"][:, 2] = J(solver, flux)
        for name in ("R20", "R2c1", "R2s1"):
            out.pop(name, None)
    else:
        # odd in the direction normal to a 2-D core: zero whatever the flux
        for name, row in zip(names, Rw):
            if name in out and np.abs(row).max() < 1e-14:
                del out[name]
    return out, off
