"""Analysis workflows on model results (model-API overhaul P3).

Thin wrappers: each takes a model or a :class:`~garnet.model.ReactorResult`,
builds the arrays or solvers the low-level function needs from it, and calls
that function unchanged. The solvers are rebuilt from the model (cheap next
to a solve) rather than kept, except where the low-level function reads the
state of the solve itself (S_N effective kinetics: ``keep_solver=True``).
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .backend import asnumpy
from .capabilities import Unsupported, refuse


# ------------------------------------------------------------------ results
@dataclass(frozen=True)
class ReactivityWorth:
    """Reactivity of a perturbation, in pcm.

    first_order_pcm : first-order perturbation theory, <phi*, (dF/k - dA) phi>
                      / <phi*, F' phi> (:func:`garnet.perturbation.first_order_reactivity`).
    exact_pcm       : 1/k - 1/k' from two eigenvalue solves, or ``None`` when
                      not asked for (``exact=False``).
    """

    first_order_pcm: float
    exact_pcm: float | None = None


@dataclass(frozen=True)
class Homogenized:
    """Flux-volume weighted region constants of a solved reactor.

    materials     : one homogenized :class:`~garnet.Material` per region; with
                    the fine materials' scattering moments and true total, or
                    transport-corrected (``homogenize(...,
                    transport_correction=...)``).
    region_flux   : (R, G) volume-average scalar flux per region.
    region_volume : (R,) volume per region.
    """

    materials: list
    region_flux: np.ndarray
    region_volume: np.ndarray


@dataclass(frozen=True)
class DrumWorth:
    """k and worth of a drum-angle sweep; worth relative to the first angle."""

    angles: np.ndarray
    k_eff: np.ndarray
    worth_pcm: np.ndarray


@dataclass(frozen=True)
class CriticalAngle:
    """Drum angle at which k equals the target, and the k found there.

    coupled : the :class:`garnet.coupling.CoupledResult` at that angle for a
              coupled search (``critical_angle(coupled=True)``), else None.
    """

    angle_deg: float
    k_eff: float
    evaluations: int
    coupled: object = None


@dataclass(frozen=True)
class DetectorReading:
    """A noise detector's reading: ``value`` = sum of response_g * delta-phi_g
    * V over its cells (complex), ``static`` the same with phi_0."""

    value: complex
    static: float

    @property
    def relative(self) -> complex:
        """delta-R / R_0, the fractional detector noise."""
        return self.value / self.static


# ------------------------------------------------------------------ helpers
def _device_of(raw):
    flux = raw.flux[0] if isinstance(raw.flux, (list, tuple)) else raw.flux
    return "cpu" if isinstance(flux, np.ndarray) else "gpu"


def _require_converged(result, where):
    """The worth and drum workflows read k from their own solves: an
    unconverged one is no k (``where`` names the solve)."""
    if not result.converged:
        raise RuntimeError(f"the {result.method} solve did not converge {where} "
                           f"({result.outer_iterations} outer iterations, k = "
                           f"{result.k_eff:.6f}): raise max_outer (a steady() keyword)")


def _same_value(a, b):
    """Equality of two solver options: arrays by value, containers item by
    item, anything else (a callable such as xs_update) by identity or ==."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if any(hasattr(v, "__array__") or hasattr(v, "__cuda_array_interface__") for v in (a, b)):
        from .backend import asnumpy
        try:
            x, y = np.asarray(asnumpy(a)), np.asarray(asnumpy(b))
        except (TypeError, ValueError):
            return False
        return x.shape == y.shape and bool(np.array_equal(x, y))
    if a is b:
        return True
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _solve_options(result):
    """The solver_kwargs ``result`` was solved with (empty for none)."""
    return getattr(result, "_solver_kwargs", None) or {}


def _check_pair(forward, adjoint, model):
    from .model import ReactorResult
    for name, result, want_adjoint in (("forward", forward, False), ("adjoint", adjoint, True)):
        if not isinstance(result, ReactorResult):
            raise TypeError(f"{name} must be a result of this model's steady()")
        if result.model is not model:
            raise ValueError(f"{name} was solved on a different model")
        if bool(result.adjoint) != want_adjoint:
            raise ValueError(f"{name} must be a{'n adjoint' if want_adjoint else ' forward'} solve")
    if forward.method != adjoint.method:
        raise ValueError(f"forward ({forward.method}) and adjoint ({adjoint.method}) "
                         "use different methods")
    # An unconverged solve is no eigenpair; the plain adjoint often needs more
    # outer iterations than the forward solve at the same tolerances.
    for name, result in (("forward", forward), ("adjoint", adjoint)):
        if not result.converged:
            raise ValueError(f"the {name} solve did not converge ({result.outer_iterations} "
                             "outer iterations): solve it again with a larger max_outer, "
                             f"steady(..., max_outer=...), and pass the converged {name}")
    # The pair weights one operator, rebuilt with the forward's options: an
    # adjoint of another operator (bcf, DF, ADF, xs_update) is no adjoint of it.
    if not _same_value(_solve_options(forward), _solve_options(adjoint)):
        raise ValueError("the forward and adjoint solves used different solver_kwargs "
                         f"(forward: {sorted(_solve_options(forward))}, adjoint: "
                         f"{sorted(_solve_options(adjoint))}): solve both with the same ones")


def _boundary_key(model):
    """Everything that fixes the boundary of a model's problem."""
    from .model import MeshModel
    from .stencil import normalize_bc, normalize_tri_bc
    if isinstance(model, MeshModel):
        return model.grid.boundary_conditions
    if hasattr(model, "mask_bc"):                       # TriReactor: its law may be "periodic"
        return (normalize_tri_bc(model.bc), model.mask_bc, model.active.tobytes())
    return normalize_bc(model._full_bc())


def _same_problem_shape(model, other):
    if type(other) is not type(model):
        raise TypeError(f"the perturbed model must be a {type(model).__name__}")
    if getattr(model, "mesh", None) is not getattr(other, "mesh", None) or (
            getattr(model, "mesh", None) is None and other.grid != model.grid):
        raise ValueError("the perturbed model must be on the same grid")
    if _boundary_key(model) != _boundary_key(other):
        raise ValueError("the perturbed model must keep the boundary conditions")


# ------------------------------------------------------------------ P3 calls
def reactivity_worth(model, perturbed, forward=None, adjoint=None, exact=False,
                     device="auto", tol_k=1e-8, tol_source=1e-7):
    from .perturbation import first_order_reactivity
    _same_problem_shape(model, perturbed)
    if forward is None:
        forward = model.steady(device=device, tol_k=tol_k, tol_source=tol_source)
    options = _solve_options(forward)
    if adjoint is None:
        # on the forward's device, with its options: device="auto" solved it
        # on the GPU when the forward was a CPU solve, and the pair then
        # mixed NumPy and CuPy arrays (TypeError, GH200 full run 2026-12-26)
        on = _device_of(forward.raw) if forward.method == "diffusion" else device
        adjoint = model.steady(device=on, adjoint=True, tol_k=tol_k, tol_source=tol_source,
                               solver_kwargs=options or None)
    _check_pair(forward, adjoint, model)
    if forward.method != "diffusion":
        refuse(model, forward.method, "reactivity_worth")
    # Both operators with the options of the solves (review 2.2, 2026-12-15:
    # rebuilt without them, a null perturbation read 2,578-28,632 pcm; with
    # bcf = 0.6 on a 2-ring hex lattice -1,480 pcm, measured 2026-12-16).
    dev = _device_of(forward.raw)
    reference = model._eigen_solver("diffusion", dev, options or None)
    changed = perturbed._eigen_solver("diffusion", dev, options or None)
    rho = first_order_reactivity(reference, forward.raw, adjoint.raw, changed)
    exact_pcm = None
    if exact:
        solved = perturbed.steady(device=device, tol_k=tol_k, tol_source=tol_source,
                                  solver_kwargs=options or None)
        _require_converged(solved, "for the perturbed model (exact=True)")
        exact_pcm = (1.0 / forward.k_eff - 1.0 / solved.k_eff) * 1e5
    return ReactivityWorth(float(rho) * 1e5, exact_pcm)


def effective_kinetics(forward, adjoint, kinetics=None):
    from .quasistatic import project_effective_kinetics
    model = forward.model
    _check_pair(forward, adjoint, model)
    kinetics = model.kinetics if kinetics is None else kinetics
    if kinetics is None:
        raise ValueError("no kinetics: set_kinetics() on the model or pass kinetics=")
    if forward.method == "sn":
        from .tri_sn import TriSNTransportSolver, sn_effective_kinetics
        if forward.solver is None or adjoint.solver is None:
            raise ValueError("S_N effective kinetics rebuilds the angular flux of both "
                             "solves: run them with steady(..., keep_solver=True)")
        if not isinstance(forward.solver, TriSNTransportSolver):
            # the triangular engine's angular adjoint (a Cartesian S_N
            # result has no adjoint to pair with)
            refuse(model, "sn", "effective_kinetics",
                   otherwise="S_N effective kinetics needs the triangular engine")
        return sn_effective_kinetics(forward.solver, forward.raw, adjoint.solver, adjoint.raw,
                                     kinetics)
    if forward.method != "diffusion":
        refuse(model, forward.method, "effective_kinetics")
    if not hasattr(model, "_eigen_solver"):
        refuse(model, "diffusion", "effective_kinetics",
               otherwise=f"{type(model).__name__} has no effective kinetics")
    # the operator of the solves, their options included (review 2.2)
    solver = model._eigen_solver("diffusion", _device_of(forward.raw),
                                 _solve_options(forward) or None)
    # the fluxes with k: the forward solver of a mesh returns no solver.Result, and its flux on
    # the host where the adjoint's is on the device
    flux, importance = (solver.xp.asarray(asnumpy(r.raw.flux)) for r in (forward, adjoint))
    return project_effective_kinetics(solver, flux, importance, kinetics, k0=forward.k_eff)


def _forward_only(result, what):
    """Refuse an adjoint result where ``what`` reads the flux, as
    :meth:`ReactorResult.power_density` does: an importance is not a flux."""
    if result.adjoint:
        raise ValueError(f"{what} requires a forward flux, not an adjoint importance")


def _raster_of(result):
    raster = getattr(result.model, "raster", None)
    if raster is None:
        raise ValueError("pin powers need the raster of a HexLattice/benchmark reactor; "
                         "this model has none")
    return raster


def pin_powers(result, sites, pin_centres, form, pin_kind=None, layer=None):
    from .pin_power import reconstruct_pin_powers
    _forward_only(result, "pin-power reconstruction")
    return reconstruct_pin_powers(
        _raster_of(result), result.flux, list(result._materials), result._material_map,
        np.asarray(sites, float), np.asarray(pin_centres, float), np.asarray(form, float),
        pin_kind=pin_kind, mix_material=result._mix_material, mix_weight=result._mix_weight,
        active=result._active, layer=layer)


def power_at(result, points, layer=None):
    from .pin_power import sample_power_shape
    _forward_only(result, "power_at")
    return sample_power_shape(
        _raster_of(result), result.flux, list(result._materials), result._material_map,
        np.asarray(points, float), mix_material=result._mix_material,
        mix_weight=result._mix_weight, active=result._active, layer=layer)


def _region_cells(result, regions):
    """Active-cell views: (flux (G, n), map (n,), volumes (n,), mix pair, regions (n,))."""
    shape = result.flux.shape[1:]
    regions = np.asarray(regions)
    if regions.size != int(np.prod(shape)) or not np.issubdtype(regions.dtype, np.integer):
        raise ValueError(f"regions must be an integer map with one entry per cell {shape}")
    act = result._active.reshape(-1)
    regions = regions.reshape(-1)[act]
    if regions.min() < 0:
        raise ValueError("every active cell needs a region index >= 0")
    present = np.unique(regions)
    if present.size != regions.max() + 1:
        missing = sorted(set(range(int(regions.max()) + 1)) - set(present.tolist()))
        raise ValueError(f"regions {missing} have no active cell")
    flux = result.flux.reshape(result.n_groups, -1)[:, act]
    mmap = np.asarray(result._material_map).reshape(-1)[act]
    vol = result.cell_volumes.reshape(-1)[act]
    mix = (None, None) if result._mix_material is None else (
        np.asarray(result._mix_material).reshape(-1)[act],
        np.asarray(result._mix_weight).reshape(-1)[act])
    return flux, mmap, vol, mix, regions


def homogenize(result, regions, transport_correction=None):
    """Flux-volume weighted region constants (:class:`Homogenized`). Scattering
    moments of the fine materials are kept (collapsed like the P0 matrix),
    with the true total; ``transport_correction="outscatter"`` or
    ``"diagonal"`` returns transport-corrected constants instead (total and
    D from Sigma_tr, no moments: :func:`garnet.sph.flux_weighted_homogenize`)."""
    from .sph import flux_weighted_homogenize
    _forward_only(result, "homogenization")
    flux, mmap, vol, (mix, weight), reg = _region_cells(result, regions)
    mats, rflux, rvol = flux_weighted_homogenize(
        flux, list(result._materials), mmap, reg, cell_volume=vol,
        mix_material=mix, mix_weight=weight,
        mix_region_map=None if mix is None else reg,
        transport_correction=transport_correction)
    return Homogenized(list(mats), np.asarray(rflux), np.asarray(rvol))


def region_flux(result, regions):
    from .sph import region_average
    _forward_only(result, "region_flux")
    flux, _, vol, _, reg = _region_cells(result, regions)
    return np.asarray(region_average(flux, reg, cell_volume=vol))


def _require_converged_reference(reference):
    """An unconverged reference has no region rates to reproduce."""
    if not reference.converged:
        raise ValueError(f"the SPH reference did not converge ({reference.outer_iterations} "
                         "outer iterations): its region rates are not those of a solution; "
                         "solve it again with a larger max_outer")


def _sph_problem(coarse, reference, reference_regions):
    """The SPH regions of ``coarse`` and the solver inputs, one row per coarse material.

    Region i is the active cells of coarse material i (the coarse material map
    is the region map); ``reference_regions`` maps the reference's cells to the
    same numbers. A material that fills no active cell (the void outside a
    HexLattice build) is no region: it gets no reference flux, which the SPH
    solvers read as an entry frozen at mu = 1. Returns ``(filled, regions,
    materials, region_flux (M, G), region_volume (M,))``: the materials that
    fill an active cell (ascending), the coarse map renumbered onto them
    (homogenize and region_flux need every region on an active cell) and the
    homogenized constants, the coarse material's own where it is no region.
    """
    from .equivalence import ZoneReference
    if isinstance(reference, ZoneReference):
        regions = np.asarray(coarse.material_map).reshape(-1)
        zones = np.unique(regions)
        if len(reference.materials) != len(coarse.materials) or not np.array_equal(zones, np.arange(len(reference.materials))):
            raise ValueError("the coarse model needs one material per zone of the reference: with_zones(regions, reference)")
        volume = np.bincount(regions, weights=np.asarray(coarse.grid.cell_volume).reshape(-1) * np.ones(regions.size))
        return zones, regions, list(reference.materials), np.asarray(reference.flux), volume
    _forward_only(reference, "an SPH reference")
    _require_converged_reference(reference)
    shape = tuple(coarse.grid.shape)
    mmap = np.asarray(coarse.material_map).reshape(shape)
    act = getattr(coarse, "active", None)                    # TriReactor
    act = np.ones(shape, bool) if act is None else np.asarray(act, bool).reshape(shape)
    mix, weight = coarse.mix_material, coarse.mix_weight
    if mix is not None and np.any(act & (np.asarray(mix).reshape(shape) >= 0)
                                  & (np.asarray(weight).reshape(shape) > 0.0)):
        raise ValueError("the coarse model blends a second material into some cells "
                         "(mix_material, e.g. a drum's absorber arc); SPH needs one material "
                         "per region, and the homogenized region already holds the blend: "
                         "build the coarse model without it")
    filled = np.unique(mmap[act])
    ref = np.asarray(reference_regions)
    cells = reference.flux.shape[1:]
    if ref.size != int(np.prod(cells)) or not np.issubdtype(ref.dtype, np.integer):
        raise ValueError(f"reference_regions must be an integer map with one entry per cell "
                         f"{cells}")
    ref, ref_act = ref.reshape(-1), reference._active.reshape(-1)
    used = np.unique(ref[ref_act])
    if not np.array_equal(used, filled):
        raise ValueError(f"reference_regions puts active cells in regions {used.tolist()}, the "
                         f"coarse materials {filled.tolist()} fill active cells: one coarse "
                         "material per region (region i is the active cells of material i)")

    def renumber(regions, active):
        out = np.zeros(regions.shape, dtype=np.int64)
        out[active] = np.searchsorted(filled, regions[active])
        return out

    hom = reference.homogenize(renumber(ref, ref_act))
    materials = list(coarse.materials)
    for row, i in enumerate(filled):
        materials[i] = hom.materials[row]
    flux = np.zeros((len(materials), hom.region_flux.shape[1]))
    # The solvers check that every volume is positive but never read the
    # volume of a frozen entry: a material that is no region gets 1.
    volume = np.ones(len(materials))
    flux[filled], volume[filled] = hom.region_flux, hom.region_volume
    return filled, renumber(mmap, act), materials, flux, volume


def _warn_unless_converged(out, what, stacklevel):
    """Factors that missed the tolerance: ``out.model`` raises (see
    :class:`garnet.sph.SphResult`), ``out.best_model`` keeps the best factors
    found; say so at the call too."""
    if not out.converged:
        warnings.warn(f"{what} did not converge (residual {out.residual:.3g} after "
                      f"{out.iterations} coarse solves): out.model raises, out.best_model "
                      "carries the best factors found, not a solution. Raise max_iter, or "
                      "see garnet.sph for when no solution exists", RuntimeWarning,
                      stacklevel=stacklevel)


# sph() and sph_df() take a diffusion coarse model only (review 4,
# 2026-12-15: sph(method="sp3") used to run and return SP3 "factors"); what
# the corrected materials and factors assume of the coarse solver is the
# registry's reason (garnet.capabilities, the "sph" cells).


# Plain SPH where SPH-DF is not the default: the eigenvalue fixed at the
# reference (Laboure et al. 2019 Sec. 3.2; Griffin). Measured 2026-12-16 on a
# 2-D Cartesian quarter core (100x100 reference, 10x10 / 20x20 nodes, vacuum
# edge): flux-volume -74.3 / -21.0 pcm, "none" 0.0000 pcm; reflective, both
# 0.0000 pcm ("none" converges there too, 76-93 coarse solves).
_DEFAULT_NORMALIZATION = "none"


def _exposed_regions(coarse):
    """The coarse materials owning an exposed face that leaks (vacuum or an
    albedo > 0; an edge off the lattice or facing an inactive cell), from the
    operator's own boundary term (:func:`garnet.tri.tri_boundary_leakage` at
    unit flux). ``None`` where it does not apply: not a 2-D TriReactor, or a
    periodic lattice (no boundary leakage on wrap faces)."""
    from .model import MeshModel, TriReactor
    from .tri import tri_boundary_leakage
    if isinstance(coarse, MeshModel):
        grid = coarse.grid
        return np.unique(coarse.material_map[grid.boundary_owner[grid.boundary_alpha > 0.0]]).tolist()
    if not isinstance(coarse, TriReactor) or coarse.is_3d:
        return None
    solver = coarse._eigen_solver("diffusion", "cpu", None)
    mmap = np.asarray(coarse.material_map)
    try:
        leak = tri_boundary_leakage(solver.ops[0], np.ones(mmap.shape), mmap,
                                    len(coarse.materials), coarse.active)
    except NotImplementedError:
        return None
    return [int(i) for i in np.flatnonzero(leak > 0.0)]


def _default_boundary_regions(coarse, reference):
    """The default SPH (maintainer decision 2026-12-16): SPH-DF on a 2-D
    TriReactor whose edge leaks, with the regions owning an exposed face as
    boundary regions -- returned here -- and ``None`` (plain SPH,
    normalization="none" with k_ref the reference k) everywhere else,
    including references SPH-DF cannot read boundary currents from."""
    from .model import MeshModel, TriReactor
    if isinstance(coarse, MeshModel) and coarse.mesh.centroid.shape[1] == 3:
        # every zone that reaches an end face needs an inner and an outer part, which a
        # 3-D core's zones seldom have: SPH-DF then has no solution
        return None
    exposed = _exposed_regions(coarse)
    if not exposed:
        return None
    model = reference.model
    if isinstance(coarse, MeshModel) != isinstance(model, MeshModel):
        return None
    if not isinstance(model, MeshModel) and (not isinstance(model, TriReactor) or model.is_3d):
        return None
    if reference.method == "sn" and reference.solver is None:
        raise ValueError("the default SPH on a 2-D TriReactor or a MeshModel with a vacuum or albedo "
                         "edge is SPH-DF, which reads the boundary currents of an S_N reference from "
                         "its solver: solve it with steady('sn', keep_solver=True), or choose "
                         "plain SPH with normalization='none' (k_ref = the reference k) or "
                         "'flux-volume'")
    if reference.method not in ("diffusion", "sn"):
        return None
    return exposed


def sph(coarse, reference, reference_regions, method="diffusion", device="auto",
        tol_k=1e-9, tol_source=1e-8, boundary_regions=None, **options):
    """SPH factors that make ``coarse`` reproduce ``reference``'s region rates.

    The coarse model holds one material per region, region i being the active
    cells of material i (its material map is the region map); the reference
    result is collapsed onto ``reference_regions`` (same numbering). A material
    that fills no active cell (the void outside a HexLattice build) is no
    region and keeps factor 1, so ``factors`` and ``corrected_materials`` have
    one row per coarse material. The coarse model is solved by diffusion only
    (another ``method`` raises: the corrected materials, the normalization
    and the boundary factors are those of the diffusion equation) and may not
    blend materials into a cell (mix_material): the homogenized region holds
    the blend already.

    Which SPH, when neither ``boundary_regions`` nor ``normalization`` is
    given (maintainer decision 2026-12-16; measured on a 2-ring hex lattice
    with a vacuum edge: no correction -103 pcm, flux-volume SPH +237 pcm,
    SPH-DF 0.0000 pcm):

    * a 2-D TriReactor or MeshModel whose edge leaks (vacuum or albedo) -- SPH-DF
      (:func:`sph_df`), the boundary regions being the regions that own an
      exposed face; it needs a diffusion reference or an S_N one solved with
      ``keep_solver=True``;
    * everywhere else (other models, reflective or periodic lattices, an
      SP_N/SDP_N reference) -- plain SPH with ``normalization="none"`` and
      ``k_ref`` the reference k (:func:`garnet.sph.sph_correct`).

    ``normalization="flux-volume"`` or ``"none"`` asks for plain SPH
    explicitly (``k_ref`` defaults to the reference k for "none");
    ``boundary_regions`` asks for SPH-DF on those regions. Factors that miss
    the tolerance raise a RuntimeWarning, and then ``out.model`` raises
    (``out.best_model`` holds the best factors found). ``out.model`` carries
    what a solve of it needs: after SPH-DF its boundary factors, applied by
    ``out.model.steady()`` unless ``solver_kwargs={"bcf": ...}`` overrides
    them (``{"bcf": None}`` solves without); ``out.solver_kwargs`` records
    them (``{"bcf": out.bcf_field}`` after SPH-DF, ``{}`` after plain SPH).
    """
    if method != "diffusion":
        refuse(coarse, method, "sph" if boundary_regions is None else "sph_df",
               otherwise=f"SPH corrects a diffusion coarse model, not {method!r}")
    if boundary_regions is None and "normalization" not in options:
        boundary_regions = _default_boundary_regions(coarse, reference)
    if boundary_regions is not None:
        if "normalization" in options or "k_ref" in options:
            raise ValueError("SPH-DF (boundary_regions) is flux-volume normalized with its "
                             "boundary factors; normalization= and k_ref= choose plain SPH: "
                             "pass one or the other")
        return sph_df(coarse, reference, reference_regions, boundary_regions, method,
                      device, tol_k, tol_source, **options)
    from .sph import sph_correct
    options.setdefault("normalization", _DEFAULT_NORMALIZATION)
    if options["normalization"] == "none" and options.get("k_ref") is None:
        options["k_ref"] = reference.k_eff
    filled, regions, materials, ref_flux, volume = _sph_problem(coarse, reference,
                                                                reference_regions)

    from .model import MeshModel
    last, base = dict(initial_flux=None, k_guess=1.0) if isinstance(coarse, MeshModel) else {}, materials

    def solve(materials):
        r = _walled_by(coarse.with_materials(list(materials)), coarse, base, ref_flux).steady(method, device, tol_k=tol_k,
                                                          tol_source=tol_source, **last)
        if last:                                                          # warm start
            last.update(initial_flux=r.flux, k_guess=r.k_eff)
        flux = np.zeros(ref_flux.shape)
        flux[filled] = region_flux(r, regions)
        return flux, r.k_eff

    out = sph_correct(materials, None, ref_flux, solve, region_volume=volume, **options)
    out.model = _walled_by(coarse.with_materials(list(out.corrected_materials)), coarse, base, ref_flux)
    out.solver_kwargs = {}
    _warn_unless_converged(out, "SPH", stacklevel=4)
    return out


def _walled_by(model, coarse, materials, region_flux):
    """``model``, the coarse model with SPH-corrected materials, with its streaming cavity seeing the true flux: the
    factors of the cells at the wall, one per group, their mean weighted with area and reference flux. The
    channel keeps its own absorption, whatever factor its cells' zone has."""
    if getattr(coarse, "cavity", None) is None:
        return model
    cavity, cells = coarse.cavity, np.asarray(coarse.material_map).reshape(-1)[coarse.cavity.index]
    corrected = list(model.materials)
    mu = np.array([np.asarray(corrected[c].sigma_t) / np.asarray(materials[c].sigma_t) for c in cells])
    weight = np.asarray(cavity.area)[:, None] * np.asarray(region_flux)[cells]
    model.cavity = cavity.with_wall_factors((weight * mu).sum(0) / weight.sum(0))
    model._cavity_own = False
    return model


def _reference_boundary_current(reference, regions, boundary):
    """(B, G) outgoing current of ``reference`` through the vacuum boundary of
    each region in ``boundary``, in the normalization of ``reference.flux``."""
    from .equivalence import ZoneReference
    from .model import MeshModel, TriReactor
    from .tri import TriDiffusionEigenSolver, tri_boundary_leakage
    if isinstance(reference, ZoneReference):
        return np.array([reference.current[b] for b in boundary])
    model = reference.model
    mesh = isinstance(model, MeshModel)
    if not mesh and (not isinstance(model, TriReactor) or model.is_3d):
        raise Unsupported("SPH-DF boundary currents need a 2-D TriReactor or a MeshModel reference")
    regions = np.asarray(regions).reshape(model.grid.shape)
    if reference.method == "sn":
        if reference.solver is None:
            raise ValueError("an S_N reference needs its solver for the boundary currents: "
                             "solve it with steady('sn', keep_solver=True)")
        _, bnd = reference.solver.region_partial_currents(reference.raw, regions)
        G = reference.n_groups
        return np.array([bnd[b][:, 0] if b in bnd else np.zeros(G) for b in boundary])
    if reference.method != "diffusion":
        raise Unsupported("SPH-DF boundary currents are available for diffusion and S_N "
                          f"references, not {reference.method!r}")
    if mesh:
        solved = model.with_materials(list(reference._materials))
        solver = solved._forward_solver("cpu", _solve_options(reference) or None)
        count = int(regions.max()) + 1
        return np.array([solver.boundary_leakage(g, reference.flux[g], regions, count)[boundary]
                         for g in range(reference.n_groups)]).T
    # the operators of the solved state (the result's frozen copies, its
    # solver_kwargs: a bcf or df reference leaks through its own boundary
    # law, review 2.2), not of a model edited since
    from ._model_support import solver_options
    solver = TriDiffusionEigenSolver(
        model.grid, list(reference._materials), reference._material_map,
        **solver_options(dict(active=reference._active, mask_bc=model.mask_bc, bc=model.bc,
                              mix_material=reference._mix_material,
                              mix_weight=reference._mix_weight, device="cpu"),
                         _solve_options(reference)))
    count = int(regions.max()) + 1
    return np.array([tri_boundary_leakage(solver.ops[g], reference.flux[g], regions, count,
                                          reference._active)[boundary]
                     for g in range(reference.n_groups)]).T


def sph_df(coarse, reference, reference_regions, boundary_regions, method="diffusion",
           device="auto", tol_k=1e-9, tol_source=1e-8, **options):
    """SPH factors plus boundary discontinuity factors (Laboure et al. 2019,
    :func:`garnet.sph.sph_bcf_correct`) for a 2-D TriReactor or a MeshModel coarse model.
    Regions as in :func:`sph` (a material that fills no active cell is none);
    ``boundary_regions`` are coarse material indices. Factors that miss the
    tolerance raise a RuntimeWarning and ``out.model`` raises
    (``out.best_model``). ``follow={region: leader}`` and ``streaming={region:
    boundary region}`` are for air gaps (:func:`garnet.sph.sph_bcf_correct`,
    :func:`garnet.equivalence.arc_drum_zones`). The corrected model reproduces k with its boundary
    factors only; ``out.model`` carries them (``out.solver_kwargs`` records
    them as ``{"bcf": out.bcf_field}``), so ``out.model.steady()`` applies
    them."""
    from .model import MeshModel, TriReactor
    from .sph import sph_bcf_correct
    from .tri import tri_boundary_leakage
    mesh = isinstance(coarse, MeshModel)
    if not mesh and (not isinstance(coarse, TriReactor) or coarse.is_3d):
        refuse(coarse, "diffusion", "sph_df",
               otherwise="SPH-DF needs a 2-D TriReactor or a MeshModel coarse model (the boundary factor law "
                         "of the triangular diffusion operator)")
    if method != "diffusion":
        refuse(coarse, method, "sph_df",
               otherwise=f"SPH-DF corrects a diffusion coarse model, not {method!r}")
    filled, compact, materials, ref_flux, volume = _sph_problem(coarse, reference,
                                                                reference_regions)
    count = len(materials)
    boundary = [int(b) for b in boundary_regions]
    if not boundary or len(set(boundary)) != len(boundary) \
            or not set(boundary) <= set(filled.tolist()):
        raise ValueError(f"boundary_regions must be distinct region indices in [0, {count}) "
                         "whose material fills an active cell")
    if options.get("streaming"):                # boundary regions -> their position in the list
        unknown = set(options["streaming"].values()) - set(boundary)
        if unknown:
            raise ValueError(f"streaming names regions {sorted(unknown)} that are no boundary regions")
        options["streaming"] = {a: boundary.index(b) for a, b in options["streaming"].items()}
    regions = np.asarray(coarse.material_map)
    j_ref = _reference_boundary_current(reference, reference_regions, boundary)
    groups = coarse.n_groups

    def bcf_field(gamma):
        field = np.ones((groups,) + regions.shape)
        for b, region in enumerate(boundary):
            field[:, regions == region] = np.asarray(gamma[b], float)[:, None]
        return field

    last, base = dict(initial_flux=None, k_guess=1.0), materials

    def solve_mesh(materials, gamma):
        model = _walled_by(coarse.with_materials(list(materials)), coarse, base, ref_flux)
        make = model._forward_solver if not model._takes_shift() else functools.partial(model._eigen_solver, "diffusion")
        solver = make(device, {"bcf": bcf_field(gamma)})
        raw = solver.solve(tol_k=tol_k, tol_source=tol_source, **last)      # warm start
        result = model._wrap_result(raw)
        last.update(initial_flux=result.flux, k_guess=raw.k_eff)
        leak = np.array([solver.boundary_leakage(g, result.flux[g], regions, count)[boundary]
                         for g in range(groups)]).T
        flux = np.zeros(ref_flux.shape)
        flux[filled] = region_flux(result, compact)
        return flux, raw.k_eff, leak

    def solve(materials, gamma):
        model = coarse.with_materials(list(materials))
        solver = model._eigen_solver("diffusion", device, {"bcf": bcf_field(gamma)})
        result = model._wrap_result(solver.solve(tol_k=tol_k, tol_source=tol_source))
        leak = np.array([tri_boundary_leakage(solver.ops[g], result.flux[g], regions, count,
                                              coarse.active)[boundary]
                         for g in range(groups)]).T
        flux = np.zeros(ref_flux.shape)
        flux[filled] = region_flux(result, compact)
        return flux, result.k_eff, leak

    out = sph_bcf_correct(materials, ref_flux, j_ref, solve_mesh if mesh else solve,
                          region_volume=volume, **options)
    out.model = _walled_by(coarse.with_materials(list(out.corrected_materials)), coarse, base, ref_flux)
    out.boundary_regions = boundary
    out.bcf_field = bcf_field(out.bcf)
    out.solver_kwargs = {"bcf": out.bcf_field}
    _warn_unless_converged(out, "SPH-DF", stacklevel=5)
    return out


def noise_source(model, source):
    """A NoiseSource on the grid from a NoiseSource or {material name: NoiseSource}."""
    from .noise import NoiseSource
    if isinstance(source, NoiseSource):
        return source
    if not isinstance(source, Mapping):
        raise TypeError("source must be a NoiseSource or {material name: NoiseSource}")
    names = [m.name for m in model.materials]
    cells = np.asarray(model._noise_map()).reshape(model.grid.shape)
    groups = model.n_groups
    total = dict(d_sigma_a=[None] * groups, d_nu_sigma_f=[None] * groups,
                 d_sigma_s=[[None] * groups for _ in range(groups)])
    for name, part in source.items():
        if name not in names:
            raise ValueError(f"noise source names no material: {name!r}; materials: {names}")
        if not isinstance(part, NoiseSource):
            raise TypeError(f"source[{name!r}] must be a NoiseSource")
        where = (cells == names.index(name)).astype(float)
        if not where.any():
            raise ValueError(f"material {name!r} fills no cell")

        def add(acc, value):
            if value is None:
                return acc
            if np.ndim(value) != 0:
                raise ValueError("per-material noise sources take scalar entries; "
                                 "pass a grid-shaped NoiseSource for spatial detail")
            field = complex(value) * where
            return field if acc is None else acc + field

        for key in ("d_sigma_a", "d_nu_sigma_f"):
            values = getattr(part, key)
            if values is not None:
                for g, v in enumerate(values):
                    total[key][g] = add(total[key][g], v)
        if part.d_sigma_s is not None:
            for g, row in enumerate(part.d_sigma_s):
                for gf, v in enumerate(row):
                    total["d_sigma_s"][g][gf] = add(total["d_sigma_s"][g][gf], v)
    return NoiseSource(**total)


def _cell_volumes(grid):
    """Per-cell volumes in grid shape (uniform grids: the one cell volume)."""
    volumes = getattr(grid, "cell_volumes", None)
    if volumes is not None:
        return np.broadcast_to(np.asarray(volumes, float), tuple(grid.shape))
    return np.full(tuple(grid.shape), float(grid.cell_volume))


def detector_readings(model, result, detectors):
    """{name: DetectorReading} of ``detectors`` ({name: Detector}) on a NoiseResult."""
    from ._model_transport import transport_mask
    from .backend import asnumpy
    from .options import Detector
    if not isinstance(detectors, Mapping):
        raise TypeError("detectors must be {name: garnet.Detector}")
    shape = tuple(model.grid.shape)
    volumes = _cell_volumes(model.grid)
    d_flux = [np.asarray(asnumpy(x)).reshape(shape) for x in result.d_flux]
    flux0 = [np.asarray(asnumpy(x), float).reshape(shape) for x in result.flux0]
    out = {}
    for name, det in detectors.items():
        if not isinstance(det, Detector):
            raise TypeError(f"detectors[{name!r}] must be a garnet.Detector")
        if len(det.response) != len(d_flux):
            raise ValueError(f"detector {name!r} has {len(det.response)} response groups, "
                             f"the model {len(d_flux)}")
        where = det.where if isinstance(det.where, np.ndarray) else list(det.where)
        mask = transport_mask(where, model.materials, model._noise_map(), shape,
                              what=f"detector {name!r}")
        weight = volumes * mask
        value = sum(r * np.sum(d * weight) for r, d in zip(det.response, d_flux))
        static = sum(r * np.sum(f * weight) for r, f in zip(det.response, flux0))
        out[name] = DetectorReading(complex(value), float(static))
    return out


# The static-solve settings the noise solver takes; it builds its static and
# noise operators itself, so any other steady() option (bcf, df, adf,
# xs_update, ...) would be dropped (review 2.2, 2026-12-15): refused instead.
_NOISE_OPTIONS = ("dtype", "precond_degree", "marshak_vacuum")


def noise(model, omega, source, angular="diffusion", device="auto", detectors=None,
          solver_kwargs=None, **solve_kw):
    from ._model_support import solver_options
    from .noise import NoiseSolver
    if model.kinetics is None:
        raise ValueError("noise needs kinetics: call set_kinetics() first")
    options = dict(solver_kwargs or {})
    dropped = sorted(set(options) - set(_NOISE_OPTIONS))
    if dropped:
        raise Unsupported(f"noise cannot apply solver_kwargs {dropped}: the noise solver "
                          "builds its static and noise operators without them (it takes "
                          f"{list(_NOISE_OPTIONS)})")
    solver = NoiseSolver(model.grid, model.materials, model._noise_map(),
                         kinetics=model.kinetics, angular=angular,
                         **solver_options(dict(model._noise_geometry(), device=device),
                                          options))
    result = solver.solve(source=noise_source(model, source), omega=omega, **solve_kw)
    if detectors is not None:
        result.detectors = detector_readings(model, result, detectors)
    return result


# -------------------------------------------------------------- drum sweeps
def _all_drums(lattice, drums):
    sites = list(lattice._drums) if drums is None else [tuple(rc) for rc in drums]
    if not sites:
        raise ValueError("the lattice has no control drum (set_drum)")
    unknown = [rc for rc in sites if rc not in lattice._drums]
    if unknown:
        raise KeyError(f"no drum at {unknown}")
    return sites


def drum_worth(lattice, angles, drums=None, method="diffusion", device="auto",
               tol_k=1e-8, tol_source=1e-7, **solve_kw):
    sites = _all_drums(lattice, drums)
    saved = {rc: lattice._drums[rc]["angle_deg"] for rc in sites}
    angles = list(angles)        # read twice (sweep, result): a generator would be spent
    if not angles:
        raise ValueError("drum_worth needs at least one angle (the worth is relative "
                         "to the first)")
    k = []
    try:
        for angle in angles:
            for rc in sites:
                lattice.set_drum_angle(rc, angle)
            solved = lattice.build().steady(method, device, tol_k=tol_k, tol_source=tol_source,
                                            **solve_kw)
            _require_converged(solved, f"at {float(angle):.4f} deg")
            k.append(solved.k_eff)
    finally:
        for rc, angle in saved.items():
            lattice.set_drum_angle(rc, angle)
    k = np.asarray(k)
    return DrumWorth(np.asarray(angles, float), k, (1.0 / k[0] - 1.0 / k) * 1e5)


def critical_angle(lattice, bracket=(0.0, 180.0), target_k=1.0, drums=None,
                   method="diffusion", device="auto", tol_angle=1e-3, tol_k=None,
                   tol_source=None, coupled=False, **solve_kw):
    from scipy.optimize import brentq
    sites = _all_drums(lattice, drums)
    saved = {rc: lattice._drums[rc]["angle_deg"] for rc in sites}
    seen, states = {}, {}
    if coupled is not True and coupled is not False:
        raise TypeError("coupled must be True or False")
    if coupled:
        if method != "diffusion":
            raise ValueError("the coupled search solves the diffusion coupling context, "
                             f"not {method!r}")
        if lattice._thermal is None:
            raise ValueError("a coupled search needs the lattice's thermal set-up: call "
                             "HexLattice.configure_thermal() first")
        eigen = {k: v for k, v in (("tol_k", tol_k), ("tol_source", tol_source))
                 if v is not None}
        overrides = {} if not eigen else dict(
            eigen_kwargs=dict(lattice._thermal.get("eigen_kwargs") or
                              {"tol_k": 1e-9, "tol_source": 1e-8}, **eigen))
    else:
        tol_k = 1e-9 if tol_k is None else tol_k
        tol_source = 1e-8 if tol_source is None else tol_source

    def excess(angle):
        for rc in sites:
            lattice.set_drum_angle(rc, angle)
        reactor = lattice.build()
        if coupled:
            states[angle] = reactor.coupled_steady(device=device, context_kwargs=overrides,
                                                   **solve_kw)
            if not states[angle].converged:
                raise RuntimeError(f"coupled solve did not converge at {angle:.4f} deg")
            seen[angle] = states[angle].k_eff
        else:
            solved = reactor.steady(method, device, tol_k=tol_k, tol_source=tol_source,
                                    **solve_kw)
            _require_converged(solved, f"at {float(angle):.4f} deg")
            seen[angle] = solved.k_eff
        return seen[angle] - target_k

    try:
        lo, hi = (float(a) for a in bracket)
        f_lo, f_hi = excess(lo), excess(hi)
        if f_lo * f_hi > 0.0:
            raise ValueError(f"k - {target_k} has the same sign at {lo} and {hi} deg "
                             f"(k = {seen[lo]:.6f}, {seen[hi]:.6f}): no critical angle between")
        angle = brentq(excess, lo, hi, xtol=tol_angle)
        k = seen[angle] if angle in seen else excess(angle) + target_k
    finally:
        for rc, a in saved.items():
            lattice.set_drum_angle(rc, a)
    return CriticalAngle(float(angle), float(k), len(seen), states.get(angle))
