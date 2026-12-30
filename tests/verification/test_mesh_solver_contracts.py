"""Contracts of the mesh discontinuity factors and mesh SP_N/SDP_N solvers
(contributor PR 4) fixed on the staging branch integrate/prs-2026-12
(2026-12-11), each with the failure it guards against:

* factors generated from a fine reference reproduce it on the coarse mesh;
* a bare skewed ``Mesh`` is corrected, as ``UnstructuredDiffusionSolver``
  corrects it, and the moment solvers refuse it;
* the mesh SP_N/SDP_N defaults (coupled Marshak vacuum) equal the Cartesian
  solvers' defaults;
* ``boundary_df`` and equal interior factors keep the non-orthogonal
  correction; ``inf`` means zero flux per face too;
* a transient refuses an eigen solver with factors it would not carry, and
  the frozen reference loop keeps the mesh's own boundary classes.
"""

from functools import partial

import numpy as np
import pytest

from garnet import (Grid, Kinetics, Material, MeshDiffusionEigenSolver, MeshGrid,
                    MeshGroupOperator, MeshSDPNEigenSolver, MeshSP3EigenSolver,
                    MeshSPNEigenSolver, TransientSolver, UnstructuredDiffusionSolver,
                    assemble_mesh)
from garnet.reference.diffusion_loop import TransientSolver as FrozenLoop
from garnet.solver import SDPNEigenSolver, SPNEigenSolver

from test_equivalence import lattice
from test_mesh_moments import materials, rectangles
from test_mesh_skewed import MAT, _ZERO_FLUX, _diagonal_cut_square

TIGHT = dict(tol_k=1e-12, tol_source=1e-11)


# ---- factors from a fine reference reproduce it (generalized equivalence) ----
FUEL = Material([1.4, .4], [.012, .1], [.008, .15], [[0, .02], [0, 0]], [1, 0])
MOD = Material([1.6, .25], [.0006, .02], [0, 0], [[0, .035], [0, 0]], [1, 0])
ABSORBER = Material([1.1, .3], [.02, .3], [.004, .05], [[0, .015], [0, 0]], [1, 0])


def _strip(edges, height=1.0):
    coords = np.array([(x, y) for x in edges for y in (0., height)])
    cells = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(edges) - 1)]
    return assemble_mesh(coords, cells, [0] * len(cells))


def _equivalence(swap=False, factors=True):
    """A heterogeneous 2-group slab (five regions of six fine cells, unequal
    widths, vacuum at x = 0, reflective elsewhere) homogenized per region by
    flux-volume weighting. The face factors are the fine trace over each
    side's homogeneous trace with the fine current; the boundary factor the
    same at the vacuum face. Returns (k_ref, k_coarse, fine region fluxes,
    coarse region fluxes)."""
    G, per, widths = 2, 6, [3., 2., 4., 2.5, 3.5]
    region_mats = [FUEL, MOD, ABSORBER, FUEL, MOD]
    edges = [0.]
    for w in widths:
        edges += list(edges[-1] + np.linspace(0, w, per + 1)[1:])
    edges = np.array(edges)
    fine = _strip(edges)
    mats = [FUEL, MOD, ABSORBER]
    cm = np.array([[id(x) for x in mats].index(id(m)) if c % 3 else 1
                   for m in region_mats for c in range(per)])
    vacuum = lambda mesh: ["vacuum" if (S == 1. and o == 0) else "reflective"  # noqa: E731
                           for o, S, d in mesh.bfaces]
    ref = MeshDiffusionEigenSolver(fine, mats, cm, boundary_conditions=vacuum(fine),
                                   device="cpu").solve(**TIGHT)
    phi = np.asarray(ref.flux).reshape(G, -1)
    V = fine.area
    region = np.repeat(np.arange(len(widths)), per)
    D = np.array([[mats[m].diffusion[g] for m in cm] for g in range(G)])
    hom, Phi = [], np.zeros((G, len(widths)))
    for r in range(len(widths)):
        cells = np.flatnonzero(region == r)
        weight = phi[:, cells] * V[cells]
        total = weight.sum(1)
        Phi[:, r] = total / V[cells].sum()

        def average(attr):
            return np.array([sum(getattr(mats[cm[c]], attr)[g] * phi[g, c] * V[c] for c in cells)
                             for g in range(G)]) / total
        scatter = np.array([[sum(mats[cm[c]].sigma_s[g, h] * phi[g, c] * V[c] for c in cells)
                             / total[g] for h in range(G)] for g in range(G)])
        hom.append(Material(average("diffusion"), average("sigma_a"), average("nu_sigma_f"),
                            scatter, FUEL.chi))
    width = np.diff(edges)
    coarse = _strip(np.r_[0., np.cumsum(widths)])
    Dh = np.array([[m.diffusion[g] for m in hom] for g in range(G)])
    face_df = np.ones((G, len(coarse.faces), 2))
    for k, (i, j, S, _) in enumerate(coarse.faces):
        a, b = (i + 1) * per - 1, (i + 1) * per            # the fine cells either side
        di, dj = width[a] / 2, width[b] / 2
        trace = (D[:, a] / di * phi[:, a] + D[:, b] / dj * phi[:, b]) / (D[:, a] / di + D[:, b] / dj)
        current = (phi[:, a] - phi[:, b]) / (di / D[:, a] + dj / D[:, b])
        face_df[:, k, 0] = trace / (Phi[:, i] - current * (widths[i] / 2) / Dh[:, i])
        face_df[:, k, 1] = trace / (Phi[:, j] + current * (widths[j] / 2) / Dh[:, j])
    boundary_df = np.ones((G, len(coarse.bfaces)))
    for b, (o, S, d) in enumerate(coarse.bfaces):
        if S == 1. and o == 0:
            dfine = width[0] / 2
            trace = (D[:, 0] / dfine * phi[:, 0]) / (D[:, 0] / dfine + .5)
            boundary_df[:, b] = trace / (Phi[:, 0] - .5 * trace * d / Dh[:, 0])
    if swap:
        face_df = face_df[..., ::-1].copy()
    kw = dict(face_df=face_df, boundary_df=boundary_df) if factors else {}
    res = MeshDiffusionEigenSolver(coarse, hom, list(range(len(widths))),
                                   boundary_conditions=vacuum(coarse), device="cpu", **kw).solve(**TIGHT)
    return ref.k_eff, res.k_eff, Phi, np.asarray(res.flux).reshape(G, -1)


def test_factors_from_a_fine_reference_reproduce_it_on_the_coarse_mesh():
    """Generalized equivalence: the coarse solve with the generated face and
    boundary factors reproduces the fine k and region fluxes. Without factors
    it is ~1500 pcm off; with the two sides swapped (a convention error)
    ~1400 pcm off."""
    k_ref, k, Phi, flux = _equivalence()
    assert k == pytest.approx(k_ref, rel=1e-8)
    np.testing.assert_allclose(flux / flux[0, 0], Phi / Phi[0, 0], rtol=1e-7)
    for broken in (dict(factors=False), dict(swap=True)):
        k_ref, k_broken, _, _ = _equivalence(**broken)
        assert abs(k_broken / k_ref - 1) > 5e-3, broken


# ---- a bare skewed Mesh is corrected; the moment solvers refuse it --------------
def test_a_bare_skewed_mesh_is_corrected_like_the_unstructured_solver():
    mesh = _diagonal_cut_square(8, perturb=0.3)
    cm = np.zeros(mesh.n_cells, int)
    reference = UnstructuredDiffusionSolver(mesh, [MAT], cm, alpha_boundary=_ZERO_FLUX,
                                            device="cpu").solve(**TIGHT).k_eff
    bare = MeshDiffusionEigenSolver(mesh, [MAT], cm, boundary_conditions=_ZERO_FLUX,
                                    device="cpu")
    assert bare.grid.nonorthogonal                            # corrected, GMRES by default
    assert bare.solve(**TIGHT).k_eff == pytest.approx(reference, rel=1e-8)
    plain = MeshDiffusionEigenSolver(MeshGrid(mesh, _ZERO_FLUX, nonorthogonal_correction=False),
                                     [MAT], cm, device="cpu").solve(**TIGHT).k_eff
    assert abs(plain / reference - 1) > 1e-3                 # the plain scheme misses
    # the moment solvers too: SP1 is diffusion
    for grid, k in ((mesh, reference),
                    (MeshGrid(mesh, _ZERO_FLUX, nonorthogonal_correction=False), plain)):
        sp1 = MeshSPNEigenSolver(grid, [MAT], cm, order=0, boundary_conditions=_ZERO_FLUX,
                                 device="cpu")
        assert sp1.solve(**TIGHT).k_eff == pytest.approx(k, rel=1e-8)


# ---- mesh SP_N/SDP_N defaults equal the Cartesian defaults ----------------------
@pytest.mark.parametrize("family,order", [("spn", 1), ("sdpn", 1), ("spn", 2), ("sdpn", 3)])
def test_mesh_moment_defaults_equal_the_cartesian_defaults(family, order):
    """Default settings (no marshak_vacuum, no symmetrize) on a leaky slab:
    the mesh solvers take the coupled Marshak vacuum as the Cartesian ones
    do. Before, the mesh default was the per-moment Robin term: SP3 27 pcm,
    SDP1 393 pcm away from the Cartesian default."""
    n, width, height = 3, 2., 4.
    mesh = rectangles([width] * n, height)
    specs = ["vacuum" if S == height else "reflective" for owner, S, d in mesh.bfaces]
    mesh_cls, cart_cls = ((MeshSPNEigenSolver, SPNEigenSolver) if family == "spn"
                          else (MeshSDPNEigenSolver, SDPNEigenSolver))
    m = mesh_cls(mesh, materials(), [0, 1, 0], order=order, boundary_conditions=specs,
                 device="cpu")
    cart = type("OrderSolver", (cart_cls,), {"_order": order})(
        Grid((n, 1, 1), (n * width, height, 1)), materials(),
        material_map=np.array([0, 1, 0]).reshape(n, 1, 1),
        bc=("vacuum", "reflective", "reflective"), device="cpu")
    assert m.marshak_vacuum and cart.marshak_vacuum
    mr, cr = [s.solve(tol_k=1e-9, tol_source=1e-8) for s in (m, cart)]
    assert abs(mr.k_eff - cr.k_eff) < 2e-8


# ---- factors that keep the non-orthogonal correction; per-face inf -------------
def test_boundary_factors_and_equal_face_factors_keep_the_correction():
    """boundary_df multiplies the Robin coefficient exactly as bcf does, and
    equal factors on both sides cancel in the face weight: both are accepted
    with the non-orthogonal correction and give the same operator. Unequal
    interior factors are still refused there."""
    mesh = _diagonal_cut_square(6, perturb=0.3)
    grid = MeshGrid(mesh, "vacuum")
    assert grid.nonorthogonal
    rng = np.random.default_rng(3)
    D, removal = rng.uniform(.5, 1.5, mesh.n_cells), rng.uniform(.05, .2, mesh.n_cells)
    phi = rng.uniform(.5, 2., mesh.n_cells)
    owners = np.array([int(o) for o, S, d in mesh.bfaces])
    bcf = rng.uniform(.5, 2., mesh.n_cells)
    by_bcf = MeshGroupOperator(np, grid, D, removal, bcf=bcf)
    by_face = MeshGroupOperator(np, grid, D, removal, boundary_df=bcf[owners])
    np.testing.assert_allclose(by_face.apply(phi), by_bcf.apply(phi), rtol=1e-13, atol=1e-13)
    plain = MeshGroupOperator(np, grid, D, removal)
    equal = MeshGroupOperator(np, grid, D, removal,
                              face_df=np.full((len(mesh.faces), 2), 1.3))
    np.testing.assert_allclose(equal.apply(phi), plain.apply(phi), rtol=1e-13, atol=1e-13)
    unequal = np.ones((len(mesh.faces), 2))
    unequal[:, 1] = 1.3
    with pytest.raises(ValueError, match="unequal"):
        MeshGroupOperator(np, grid, D, removal, face_df=unequal)


def test_infinite_coefficient_means_zero_flux_per_face_too():
    mesh = rectangles()
    faces = len(mesh.bfaces)
    assert (MeshGrid(mesh, [np.inf] * faces).boundary_conditions
            == MeshGrid(mesh, "zero-flux").boundary_conditions)


# ---- transients: factors refused; the frozen loop keeps the mesh boundary -------
KIN = Kinetics(velocities=[1.25e7, 2.5e5], beta=[0.0065], decay=[0.0784])


def _mesh_problem():
    q = lattice(4).build_mesh(levels=0)
    hot = [m.replace(sigma_a=m.sigma_a * [1.0, 1.002]) for m in q.materials]

    def problem_at(t):
        return (list(q.materials) if t <= 0 else hot, q.cell_material,
                q.mix_material, q.mix_weight, None)
    return q, problem_at


def test_a_transient_refuses_an_eigen_solver_with_mesh_factors():
    """The step operators carry bcf (problem_at) but not face_df/boundary_df:
    a transient from such a steady state would step without its factors."""
    q, problem_at = _mesh_problem()
    factors = np.full((2, len(q.mesh.faces), 2), 1.2)
    for cls in (TransientSolver, FrozenLoop):
        solver = cls(MeshGrid(q.mesh, q.alpha_boundary), problem_at, KIN,
                     group_operator=MeshGroupOperator,
                     eig_solver=partial(MeshDiffusionEigenSolver, face_df=factors),
                     device="cpu", linear_solver="gmres")
        with pytest.raises(NotImplementedError, match="face_df is steady-only"):
            solver.solve(0.02, 0.01, tol_step=1e-10)


def test_the_frozen_reference_loop_keeps_the_mesh_boundary_classes():
    """The frozen loop (garnet.reference.diffusion_loop) on a mesh grid equals
    the live transient bit for bit. Before the guard it passed its zero-flux
    default bc on and overrode the mesh's own boundary classes."""
    q, problem_at = _mesh_problem()
    runs = [cls(MeshGrid(q.mesh, q.alpha_boundary), problem_at, KIN,
                group_operator=MeshGroupOperator, eig_solver=MeshDiffusionEigenSolver,
                device="cpu", linear_solver="gmres").solve(
                    0.04, 0.02, tol_step=1e-10, step_solver="fixed-point",
                    steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10))
            for cls in (TransientSolver, FrozenLoop)]
    np.testing.assert_array_equal(runs[0].power, runs[1].power)
    assert runs[0].k0 == runs[1].k0
