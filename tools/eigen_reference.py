"""Reference answers of every steady k-eigenvalue loop, for the move to one driver.

    python tools/eigen_reference.py record OUT.npz [--device cpu|gpu] [--only TEXT] [--shared]
    python tools/eigen_reference.py compare A.npz B.npz [--rtol R | --rounding]

Each case is a small problem that reaches one branch of an outer loop (warm
start, adjoint, Wielandt shift, rejected or stalled CMFD, no convergence,
high dominance ratio, ...). Recorded per case: the k of every outer, the
source error of every outer where the loop reports it, the flux, and the
iteration counts. ``compare`` asks for identical bits and prints the first
outer that differs; both files must come from the same machine, since numpy
and BLAS differ between machines in the last digits. ``--rtol`` compares k
and flux to a tolerance and only reports the counts; ``--rounding`` asks for
the same iteration to rounding: equal counts, every k to 1e-10, flux to 1e-8.

``checks`` in a case names the branch it must have taken: recording fails if
the case no longer reaches it.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from garnet import (DiffusionEigenSolver, Grid, Material, MeshDiffusionEigenSolver,  # noqa: E402
                    SDP1UEigenSolver, SDP2EigenSolver, SDP3EigenSolver, SP3UEigenSolver,
                    TriDiffusionEigenSolver, TriSP3UEigenSolver, assemble_mesh)
from garnet.backend import asnumpy  # noqa: E402
from garnet.mesh import UnstructuredDiffusionSolver  # noqa: E402
from garnet.mesh_sn import MeshSNTransportSolver  # noqa: E402
from garnet.sn import SNTransportSolver  # noqa: E402
from garnet.solver import _PowerIterationSolver  # noqa: E402
from garnet.sn_2d1d import TriSN2D1DSolver  # noqa: E402
from garnet.tri import TriGrid  # noqa: E402
from garnet.tri_sn import TriSNTransportSolver  # noqa: E402

# the solvers that can run on the shared driver
SHARED = (_PowerIterationSolver, UnstructuredDiffusionSolver, SNTransportSolver,
          MeshSNTransportSolver, TriSNTransportSolver, TriSN2D1DSolver)
CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


# ------------------------------------------------------------------ materials
def _material(name, st, s0, s1, nsf, chi):
    s0, st = np.array(s0, float), np.array(st, float)
    return Material(name=name, diffusion=1.0 / (3.0 * st), sigma_a=st - s0.sum(axis=1),
                    nu_sigma_f=nsf, sigma_s=s0, chi=chi, total=st,
                    sigma_s_moments=np.array([s0, s1]))


# three groups, with upscatter (group batching on the GPU needs three)
FUEL = _material("fuel", [0.30, 0.55, 0.90],
                 [[0.20, 0.06, 0.010], [0.0, 0.40, 0.09], [0.0, 0.02, 0.70]],
                 [[0.06, 0.010, 0.001], [0.0, 0.10, 0.015], [0.0, 0.004, 0.12]],
                 [0.008, 0.02, 0.15], [0.8, 0.2, 0.0])
WATER = _material("water", [0.35, 0.60, 0.95],
                  [[0.24, 0.10, 0.004], [0.0, 0.48, 0.11], [0.0, 0.05, 0.89]],
                  [[0.12, 0.03, 0.001], [0.0, 0.20, 0.03], [0.0, 0.02, 0.30]],
                  [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
MATERIALS = [FUEL, WATER]
TIGHT = dict(tol_k=1e-9, tol_source=1e-8)


def _grid(n=10, nz=1, h=3.0):
    """Fuel, with water in the outer cells of three sides (no symmetry)."""
    cells = np.zeros((n, n, nz), int)
    cells[:, :1], cells[:, -2:], cells[-2:] = 1, 1, 1
    if nz > 1:
        cells[..., -1] = 1
    return Grid(shape=(n, n, nz), size=(n * h, n * h, nz * h)), cells


def _tri(n=8, nz=None, side=4.0):
    shape = (n, n, 2) if nz is None else (n, n, 2, nz)
    cells = np.zeros(shape, int)
    cells[:, :1], cells[:, -2:], cells[-1:] = 1, 1, 1
    if nz:
        cells[..., -1] = 1
    return TriGrid(shape=shape, side=side, height=10.0 if nz else 1.0), cells


def _mesh(n=7, width=28.0):
    """A square of distorted triangles (non-orthogonal faces)."""
    x = np.linspace(0.0, width, n + 1)
    X, Y = np.meshgrid(x, x)
    inside = (X > 0) & (X < width) & (Y > 0) & (Y < width)
    X = X + inside * 0.5 * np.sin(3.0 * Y)
    Y = Y + inside * 0.5 * np.sin(2.0 * X)
    points = np.column_stack([X.ravel(), Y.ravel()])
    p = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = p[:-1, :-1].ravel(), p[:-1, 1:].ravel(), p[1:, 1:].ravel(), p[1:, :-1].ravel()
    cells = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    mesh = assemble_mesh(points, [list(map(int, row)) for row in cells],
                         np.zeros(len(cells), int))
    centre = np.asarray(mesh.centroid)
    return mesh, ((centre[:, 0] > width - 8.0) | (centre[:, 1] > width - 8.0)).astype(int)


def _slab(solver=DiffusionEigenSolver, cells=90, **kw):
    """One group, 360 cm: dominance ratio 0.988."""
    fuel = Material(name="slab", diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.0205], chi=[1.0])
    return solver(Grid(shape=(cells, 1, 1), size=(360.0, 1.0, 1.0)), [fuel],
                  bc=("vacuum", "vacuum", "reflective", "reflective", "reflective",
                      "reflective"), **kw)


def _drift(source, xp=np):
    """A moving-fuel hook that stays in the fissile cells: the first group
    loses up to 0.6 % of its emission, more in some cells than in others."""
    wave = 1.0 + xp.sin(xp.arange(source.size, dtype=float)).reshape(source.shape)
    return [-0.003 * wave * source, 0.0, 0.0]


def _reject(owner, name, calls, accepted=2):
    """Make owner.name report a rejected CMFD at the given calls (1, 2, ...)."""
    original, count = getattr(owner, name), [0]

    def wrapped(*args, **kw):
        out = list(original(*args, **kw))
        count[0] += 1
        if count[0] in calls:
            out[accepted] = False
            if name == "_cmfd_update":              # returns the swept fluxes then
                out[0] = args[0]
        return tuple(out)
    setattr(owner, name, wrapped)
    return count


# ------------------------------------------------------ diffusion, SP_N, SDP_N
def _diffusion(solver, device, solve=None, n=10, nz=1, dtype=np.float64, **kw):
    grid, cells = _grid(n, nz)
    s = solver(grid, MATERIALS, cells, bc=kw.pop("bc", "vacuum"), device=device, dtype=dtype, **kw)
    return s, s.solve(**{**TIGHT, **(solve or {})})


def _family(name, solver, **kw):
    CASES[name] = lambda device: _diffusion(solver, device, **{
        k: dict(v) if isinstance(v, dict) else v for k, v in kw.items()})


_family("diffusion_2d", DiffusionEigenSolver)
_family("diffusion_3d", DiffusionEigenSolver, nz=6)
_family("diffusion_neumann_gmres", DiffusionEigenSolver, precond_degree=2, linear_solver="gmres")
_family("diffusion_bicgstab", DiffusionEigenSolver, linear_solver="bicgstab")
_family("diffusion_power", DiffusionEigenSolver, solve=dict(anderson_depth=1))
_family("diffusion_depth3_k_guess", DiffusionEigenSolver, solve=dict(anderson_depth=3, k_guess=0.7))
_family("diffusion_adjoint", DiffusionEigenSolver, solve=dict(adjoint=True))
_family("diffusion_float32", DiffusionEigenSolver, dtype=np.float32,
        solve=dict(tol_k=1e-6, tol_source=1e-5, inner_rtol_floor=1e-6))
_family("diffusion_wielandt", DiffusionEigenSolver, solve=dict(wielandt_shift=0.1))
_family("diffusion_wielandt_adaptive", DiffusionEigenSolver,
        solve=dict(wielandt_shift=0.1, wielandt_mode="adaptive", anderson_depth=1))
_family("diffusion_wielandt_adjoint", DiffusionEigenSolver,
        solve=dict(wielandt_shift=0.1, adjoint=True))
_family("diffusion_wielandt_reanchored", DiffusionEigenSolver,
        solve=dict(wielandt_shift=0.02, k_guess=0.3))
_family("diffusion_cmfd", DiffusionEigenSolver, nz=6, solve=dict(cmfd=dict(blocks=(3, 2, 2))))
_family("diffusion_cmfd_wielandt", DiffusionEigenSolver, nz=6,
        solve=dict(cmfd=dict(blocks=(3, 2, 2)), wielandt_shift=0.1))
_family("diffusion_max_outer", DiffusionEigenSolver, solve=dict(max_outer=4))
_family("sp3", SP3UEigenSolver)
_family("sp3_adjoint", SP3UEigenSolver, solve=dict(adjoint=True))
_family("sp3_wielandt", SP3UEigenSolver, solve=dict(wielandt_shift=0.1))
_family("sdp1_robin", SDP1UEigenSolver, marshak_vacuum=False)
_family("sdp2", SDP2EigenSolver)
_family("sdp2_adjoint", SDP2EigenSolver, solve=dict(adjoint=True))
_family("sdp3", SDP3EigenSolver)
_family("sdp2_float32", SDP2EigenSolver, dtype=np.float32,
        solve=dict(tol_k=1e-6, tol_source=1e-5, inner_rtol_floor=1e-6))


@case
def diffusion_adf(device):
    grid, cells = _grid(8)
    faces = []
    for axis in range(3):
        shape = list(grid.shape)
        shape[axis] -= 1
        faces.append((np.full((3, *shape), 1.03), np.full((3, *shape), 0.98)))
    s = DiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device, adf=faces,
                             linear_solver="gmres")
    return s, s.solve(**TIGHT)


@case
def diffusion_adf_adjoint(device):
    s, _ = diffusion_adf(device)
    return s, s.solve(adjoint=True, **TIGHT)


@case
def diffusion_warm_start(device):
    """state0 and k_guess of a nearby problem, plain and accelerated."""
    s, first = _diffusion(DiffusionEigenSolver, device)
    grid, cells = _grid()
    changed = Material(name="fuel", diffusion=FUEL.diffusion, sigma_a=FUEL.sigma_a,
                       nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.001, sigma_s=FUEL.sigma_s,
                       chi=FUEL.chi, total=FUEL.total)
    t = DiffusionEigenSolver(grid, [changed, WATER], cells, bc="vacuum", device=device)
    return t, t.solve(state0=s.state, k_guess=first.k_eff, **TIGHT)


@case
def diffusion_warm_start_power(device):
    """The first small steps of a warm start must not stop plain power."""
    s = _slab(device=device)
    r = s.solve(**TIGHT)
    warm = [x * (1.0 + 1e-6 * s.xp.arange(x.size).reshape(x.shape)) for x in s.state]
    return s, s.solve(state0=warm, k_guess=r.k_eff, anderson_depth=1, tol_k=1e-7, tol_source=1e-6)


@case
def diffusion_warm_start_small_change(device):
    """The flux before a 1e-5 change of nuSigma_f on a third of the slab:
    plain power's first steps are far below the tolerance."""
    s = _slab(device=device)
    r = s.solve(**TIGHT)
    mats = [Material(name="slab", diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.0205 * f],
                     chi=[1.0]) for f in (1.0, 1.0 + 1e-5)]
    cells = np.zeros((90, 1, 1), int)
    cells[:30] = 1
    t = DiffusionEigenSolver(s.grid, mats, cells, device=device,
                             bc=("vacuum", "vacuum") + ("reflective",) * 4)
    return t, t.solve(state0=s.state, k_guess=r.k_eff, anderson_depth=1, tol_k=1e-7,
                      tol_source=1e-6)


def _warm_shift(device, state, **solve):
    grid, cells = _grid()
    s = DiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)
    start = [s.xp.asarray(x) for x in state(grid, cells)]
    return s, s.solve(state0=start, **{**TIGHT, **solve})


@case
def diffusion_wielandt_low_start(device):
    """Flux in one corner cell of the fuel first: the first k is too low, and
    the fixed shift is set again as k climbs past it."""
    def corner(grid, cells):
        x = np.full(grid.shape, 1e-6)
        x[0, 1] = 1.0
        return [x] * 3
    return _warm_shift(device, corner, wielandt_shift=0.02)


@case
def diffusion_wielandt_warm_start(device):
    """The Anderson pair of the first, unshifted outer must be dropped."""
    s, r = _diffusion(DiffusionEigenSolver, device)
    flux = asnumpy(r.flux)
    wave = 1.0 + 0.3 * np.sin(np.arange(flux[0].size)).reshape(flux[0].shape)
    return _warm_shift(device, lambda grid, cells: list(flux * wave), wielandt_shift=0.1,
                       k_guess=r.k_eff)


@case
def sdp1_float32_defaults(device):
    """GMRES asked for less than float32 resolves on small cells."""
    grid, cells = _grid(20, h=0.5)
    s = SDP1UEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device, dtype=np.float32)
    return s, s.solve()


@case
def diffusion_dominance(device):
    s = _slab(device=device)
    return s, s.solve(**TIGHT)


@case
def diffusion_dominance_power(device):
    s = _slab(device=device)
    return s, s.solve(anderson_depth=1, **TIGHT)


@case
def diffusion_noisy_inner(device):
    """Inner solves with an error Anderson cannot extrapolate: the safeguard
    tightens them, and then falls back to plain power."""
    grid, cells = _grid()
    s = DiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)
    original, count = s._linsolve, [0]

    def noisy(apply_A, b, x0, inv_diag, xp, **kw):
        x, n = original(apply_A, b, x0, inv_diag, xp, **kw)
        count[0] += 1
        wave = xp.sin(xp.arange(x.size, dtype=x.dtype) * (1.0 + count[0] % 7)).reshape(x.shape)
        return x * (1.0 + 2e-6 * wave), n
    s._linsolve = noisy
    return s, s.solve(max_outer=60, **TIGHT)


@case
def diffusion_drift(device):
    """The moving-fuel hook: extra emission from the fission source."""
    grid, cells = _grid()
    s = DiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)

    def hook(source):
        shifted = 0.5 * (source + s.xp.roll(source, 1, axis=0))
        return [0.006 * (shifted - source), 0.0, 0.0]
    s.delayed_drift = hook
    return s, s.solve(**TIGHT)


@case
def diffusion_cmfd_rejected(device):
    from garnet._diffusion_cmfd import DiffusionCoarseCMFD
    grid, cells = _grid(10, 6)
    s = DiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)
    original = DiffusionCoarseCMFD.update
    try:
        count = _reject(DiffusionCoarseCMFD, "update", (2, 3, 5))
        r = s.solve(cmfd=dict(blocks=(3, 2, 2)), **TIGHT)
    finally:
        DiffusionCoarseCMFD.update = original
    assert count[0] >= 5
    return s, r


@case
def rz_diffusion(device, **solve):
    """Cylindrical (r, 1, z) cells: the source is weighted in every row."""
    cells = np.zeros((10, 1, 8), int)
    cells[-3:], cells[..., -2:] = 1, 1
    s = DiffusionEigenSolver(Grid(shape=(10, 1, 8), size=(30.0, 1.0, 32.0), geometry="cylindrical"),
                             MATERIALS, cells, bc="vacuum", device=device)
    return s, s.solve(**TIGHT, **solve)


@case
def rz_diffusion_wielandt(device):
    return rz_diffusion(device, wielandt_shift=0.1)


@case
def tri_diffusion(device):
    grid, cells = _tri()
    s = TriDiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)
    return s, s.solve(**TIGHT)


@case
def tri_diffusion_masked(device):
    grid, cells = _tri(nz=4)
    active = np.ones(grid.shape, bool)
    active[:, -1] = False
    s = TriDiffusionEigenSolver(grid, MATERIALS, cells, bc="vacuum", active=active, device=device)
    return s, s.solve(**TIGHT)


@case
def tri_sp3(device):
    grid, cells = _tri()
    s = TriSP3UEigenSolver(grid, MATERIALS, cells, bc="vacuum", device=device)
    return s, s.solve(**TIGHT)


@case
def mesh_diffusion(device):
    """Cell volumes as weights of the integrals."""
    mesh, cells = _mesh()
    s = MeshDiffusionEigenSolver(mesh, MATERIALS, cells, bc="vacuum", device=device,
                                 linear_solver="gmres")
    return s, s.solve(**TIGHT)


# ----------------------------------------------------- Gmsh-mesh diffusion loop
def _unstructured(device, solve=None, **kw):
    mesh, cells = _mesh()
    s = UnstructuredDiffusionSolver(mesh, MATERIALS, cells, device=device, **kw)
    return s, s.solve(**{**TIGHT, **(solve or {})})


@case
def gmsh(device):
    return _unstructured(device)


@case
def gmsh_power(device):
    return _unstructured(device, dict(anderson_depth=1))


@case
def gmsh_orthogonal(device):
    return _unstructured(device, nonorthogonal_correction=False)


@case
def gmsh_warm_start(device):
    _, first = _unstructured(device)
    return _unstructured(device, dict(flux0=first.flux * 1.3, k_guess=first.k_eff))


@case
def gmsh_max_outer(device):
    return _unstructured(device, dict(max_outer=4))


# -------------------------------------------------------------- Cartesian S_N
QUAD = dict(n_polar=2, n_azi=8)


def _sn(device, n=8, solve=None, reject=(), nz=1, **kw):
    grid, cells = _grid(n, nz)
    kw = {"bc": "vacuum", **QUAD, **kw}
    s = SNTransportSolver(grid, MATERIALS, cells, device=device, **kw)
    if reject:
        count = _reject(s, "_cmfd_update", reject)
    r = s.solve(**{**TIGHT, **(solve or {})})
    assert not reject or count[0] >= max(reject)
    return s, r


@case
def sn(device):
    return _sn(device)


@case
def sn_reflective(device):
    return _sn(device, bc=("reflective", "vacuum") * 2 + ("reflective",) * 2)


@case
def sn_power(device):
    return _sn(device, outer_acceleration="power")


@case
def sn_coarse(device):
    return _sn(device, cmfd_coarsening=2)


@case
def sn_rejected(device):
    return _sn(device, reject=(2, 3, 4, 6))


@case
def sn_coarse_rejected(device):
    return _sn(device, cmfd_coarsening=2, reject=(3, 5))


@case
def sn_max_outer(device):
    return _sn(device, solve=dict(max_outer=3))


@case
def sn_drift(device):
    grid, cells = _grid(8)
    s = SNTransportSolver(grid, MATERIALS, cells, bc="vacuum", device=device,
                          outer_acceleration="power", **QUAD)
    s.delayed_drift = lambda source: _drift(source, s.xp)
    return s, s.solve(**TIGHT)


@case
def sn_stalled(device):
    """Optically thick cells: the CMFD cycles and is switched off."""
    st, c = 20.0, 0.3
    thick = Material(name="m", diffusion=[1 / (3 * st)], sigma_a=[(1 - c) * st],
                     nu_sigma_f=[1.2 * (1 - c) * st], sigma_s=[[c * st]], chi=[1.0], total=[st])
    s = SNTransportSolver(Grid(shape=(3, 3, 1), size=(3.0, 3.0, 1.0)), thick, bc="vacuum",
                          device=device, **QUAD)
    r = s.solve(tol_k=1e-8, tol_source=1e-7, max_outer=150)
    assert s.cmfd_switched_off is not None
    return s, r


def _one_group(k_inf=1.05):
    st, c = 1.0, 0.98
    return Material(name="one", diffusion=[1 / (3 * st)], sigma_a=[(1 - c) * st],
                    nu_sigma_f=[k_inf * (1 - c) * st], sigma_s=[[c * st]], chi=[1.0],
                    total=[st])


SLAB = ("vacuum", "vacuum") + ("reflective",) * 4
LOOSE = dict(tol_k=1e-6, tol_source=1e-5, max_outer=80)


@case
def sn_dominance(device):
    """80 mean free paths, one group: high dominance ratio, with the CMFD."""
    s = SNTransportSolver(Grid(shape=(40, 1, 1), size=(80.0, 1.0, 1.0)), _one_group(), bc=SLAB,
                          device=device, **QUAD)
    return s, s.solve(**TIGHT)


@case
def sn_dominance_power(device):
    """The same without the CMFD: where the plain outers stop is recorded."""
    s = SNTransportSolver(Grid(shape=(40, 1, 1), size=(80.0, 1.0, 1.0)), _one_group(), bc=SLAB,
                          outer_acceleration="power", device=device, **QUAD)
    return s, s.solve(**LOOSE)


# ------------------------------------------------------------------- mesh S_N
def _mesh_sn(device, solve=None, reject=(), **kw):
    mesh, cells = _mesh()
    s = MeshSNTransportSolver(mesh, MATERIALS, cells, bc="vacuum", device=device, **QUAD, **kw)
    if reject:
        count = _reject(s, "_cmfd", reject)
    r = s.solve(**{**TIGHT, **(solve or {})})
    assert not reject or count[0] >= max(reject)
    return s, r


@case
def mesh_sn(device):
    return _mesh_sn(device)


@case
def mesh_sn_step(device):
    return _mesh_sn(device, scheme="step")


@case
def mesh_sn_step_power(device):
    return _mesh_sn(device, scheme="step", outer_acceleration="power")


@case
def mesh_sn_adjoint(device):
    return _mesh_sn(device, adjoint=True)


@case
def mesh_sn_blocks(device):
    return _mesh_sn(device, cmfd_cells=4)


@case
def mesh_sn_rejected(device):
    return _mesh_sn(device, reject=(2, 3, 5))


@case
def mesh_sn_step_rejected(device):
    return _mesh_sn(device, scheme="step", reject=(2, 3, 5))


@case
def mesh_sn_warm_start(device):
    _, first = _mesh_sn(device)
    return _mesh_sn(device, dict(phi0=first.flux))


# ------------------------------------------------------------- triangular S_N
def _tri_sn(device, solve=None, nz=None, n=6, drift=False, **kw):
    grid, cells = _tri(n, nz)
    s = TriSNTransportSolver(grid, MATERIALS, cells, bc="vacuum", device=device,
                             **{**QUAD, **kw})
    if drift:
        s.delayed_drift = lambda source: _drift(np.asarray(asnumpy(source)))
    return s, s.solve(**{**TIGHT, **(solve or {})})


def _tri_family(name, **kw):
    CASES[name] = lambda device: _tri_sn(device, **{
        k: dict(v) if isinstance(v, dict) else v for k, v in kw.items()})


_tri_family("tri_sn")
_tri_family("tri_sn_cell", scb_form="cell")
_tri_family("tri_sn_step", scheme="step")
_tri_family("tri_sn_power", outer_acceleration="power")
_tri_family("tri_sn_cell_power", scb_form="cell", outer_acceleration="power")
_tri_family("tri_sn_adjoint", adjoint=True)
_tri_family("tri_sn_cell_adjoint", scb_form="cell", adjoint=True)
_tri_family("tri_sn_p1", scattering_order=1)
_tri_family("tri_sn_cell_p1", scb_form="cell", scattering_order=1)
_tri_family("tri_sn_wielandt", cmfd_eigen="wielandt")
_tri_family("tri_sn_cell_wielandt", scb_form="cell", cmfd_eigen="wielandt")
_tri_family("tri_sn_coarse", cmfd_coarsening=2)
_tri_family("tri_sn_cell_coarse_p1", scb_form="cell", cmfd_coarsening=2, scattering_order=1)
_tri_family("tri_sn_prism", nz=3, n=5)
_tri_family("tri_sn_prism_cell", nz=3, n=5, scb_form="cell")
_tri_family("tri_sn_prism_cell_p1", nz=3, n=5, scb_form="cell", scattering_order=1)
_tri_family("tri_sn_prism_step", nz=3, n=5, scheme="step")
_tri_family("tri_sn_drift", drift=True, outer_acceleration="power")
_tri_family("tri_sn_cell_drift", drift=True, scb_form="cell", outer_acceleration="power")
_tri_family("tri_sn_max_outer", solve=dict(max_outer=3))


@case
def tri_sn_warm_start(device):
    _, first = _tri_sn(device)
    return _tri_sn(device, dict(phi0=first.flux * 1.3))


def _tri_rejected(device, form):
    """The per-cell CMFD power iteration reports no convergence at some outers."""
    import garnet.tri_sn as module
    original = module._cmfd_power
    try:
        count = _reject(module, "_cmfd_power", (2, 3, 5))
        out = _tri_sn(device, scb_form=form)
    finally:
        module._cmfd_power = original
    assert count[0] >= 5
    return out


@case
def tri_sn_rejected(device):
    return _tri_rejected(device, "corner")


@case
def tri_sn_cell_rejected(device):
    return _tri_rejected(device, "cell")


@case
def tri_sn_wielandt_retried(device):
    """A failed shifted CMFD solve is repeated with ten times the shift."""
    grid, cells = _tri(6)
    s = TriSNTransportSolver(grid, MATERIALS, cells, bc="vacuum", device=device,
                             cmfd_eigen="wielandt", **QUAD)
    _reject(s._wielandt_cmfd(), "eigensolve", (2, 4, 5))
    r = s.solve(**TIGHT)
    assert s.cmfd_retries >= 2
    return s, r


# ---------------------------------------------------------------------- 2D/1D
def _prism(device, solve=None, reject=(), drift=False, **kw):
    grid, cells = _tri(5, 4)
    s = TriSN2D1DSolver(grid, MATERIALS, cells, device=device, **{**QUAD, **kw})
    if drift:
        s.delayed_drift = lambda source: _drift(np.asarray(asnumpy(source)))
    if reject:
        count = _reject(s, "_cmfd_step", reject)
    r = s.solve(**{**TIGHT, **(solve or {})})
    assert not reject or count[0] >= 5
    return s, r


def _prism_family(name, **kw):
    CASES[name] = lambda device: _prism(device, **{
        k: dict(v) if isinstance(v, dict) else v for k, v in kw.items()})


_prism_family("prism")
_prism_family("prism_cell", scb_form="cell")
_prism_family("prism_krylov", inner="krylov")
_prism_family("prism_cell_krylov_p1", scb_form="cell", inner="krylov", scattering_order=1)
_prism_family("prism_sweep", inner="sweep")
_prism_family("prism_cell_sweep", scb_form="cell", inner="sweep")
_prism_family("prism_lagged", scb_form="cell", axial_coupling="lagged", solve=dict(relaxation=0.7))
_prism_family("prism_nodal", axial_solver="sp3", axial_discretization="nodal")
_prism_family("prism_nodal_updates", axial_solver="sp3", axial_discretization="nodal",
              nodal_updates=2)
_prism_family("prism_drift_relaxed", axial_solver="sp3", axial_discretization="nodal",
              axial_drift_relaxation=0.65)
# diverges (k = inf after some 100 outers; the cell form converges in 24): its start only
_prism_family("prism_corner_lagged", axial_coupling="lagged",
              solve=dict(relaxation=0.7, max_outer=12))
_prism_family("prism_cell_lagged_p1", scb_form="cell", axial_coupling="lagged",
              scattering_order=1, solve=dict(relaxation=0.7))
_prism_family("prism_cell_sweep_p1", scb_form="cell", inner="sweep", scattering_order=1)
_prism_family("prism_drift", drift=True)
_prism_family("prism_coarse", cmfd_coarsening=2)
_prism_family("prism_rejected", reject=(2, 3, 5))
_prism_family("prism_sweep_rejected", inner="sweep", reject=(2, 3, 5))
# call 2 is the second nodal pass of outer 1, call 5 the first one of outer 3
_prism_family("prism_nodal_updates_rejected", axial_solver="sp3", axial_discretization="nodal",
              nodal_updates=2, reject=(2, 5))
_prism_family("prism_nodal_updates_relaxed", axial_solver="sp3", axial_discretization="nodal",
              nodal_updates=2, axial_drift_relaxation=0.65)
_prism_family("prism_always_rejected", scb_form="cell", reject=tuple(range(1, 41)),
              solve=dict(max_outer=40))
_prism_family("prism_max_outer", solve=dict(max_outer=3))


# ------------------------------------------------------------- record, compare
COUNTS = ("outer_iterations", "inner_iterations", "n_sweeps", "multigroup_iterations",
          "cmfd_iterations", "cmfd_failures", "converged")
FLAGS = ("cmfd_switched_off", "cmfd_undefined_drift", "cmfd_retries", "drift_relaxation_switches")


def record(path, device, only):
    data = {}
    names = [n for n in CASES if only in n]
    for name in names:
        t0 = time.perf_counter()
        solver, r = CASES[name](device)
        counts = {c: getattr(r, c) for c in COUNTS if getattr(r, c, None) is not None}
        counts.update({c: getattr(solver, c) for c in FLAGS
                       if getattr(solver, c, None) is not None})
        data[name + "|k"] = np.array([float(x) for x in r.k_history])
        errors = getattr(r, "source_error_history", None)
        if errors is not None:
            data[name + "|error"] = np.array(errors, float)
        data[name + "|flux"] = asnumpy(r.flux)
        data[name + "|counts"] = np.array(sorted(f"{a}={int(b)}" for a, b in counts.items()))
        print(f"{name:32s} k = {float(r.k_eff):.9f}  " + "  ".join(data[name + "|counts"])
              + f"  {time.perf_counter() - t0:.1f} s", flush=True)
    np.savez_compressed(path, **data)
    print(f"{len(names)} cases in {path}")


def compare(first, second, rtol, rounding=False):
    a, b = np.load(first), np.load(second)
    bad = 0
    names = sorted({key.split("|")[0] for key in (*a.files, *b.files)})
    for name in names:
        notes = []
        for part in ("k", "error", "flux", "counts"):
            key = f"{name}|{part}"
            if (key in a.files) != (key in b.files):
                notes.append(f"{part} missing in one file")
                continue
            if key not in a.files:
                continue
            x, y = a[key], b[key]
            if part == "counts":
                if not np.array_equal(x, y):
                    changed = sorted(set(x) ^ set(y))
                    notes.append(("" if rtol is None else "(info) ") + "counts " + " ".join(changed))
            elif rounding:
                limit = 1e-8 if part == "flux" else 1e-10
                if x.shape != y.shape:
                    notes.append(f"{part} of another length")
                elif part != "error" and not np.allclose(x, y, rtol=0, atol=limit * abs(x).max()):
                    notes.append(f"{part} by {abs(x - y).max() / abs(x).max():.1e}")
            elif rtol is not None:
                if part == "k":
                    x, y = x[-1:], y[-1:]
                if part != "error" and not np.allclose(x, y, rtol=rtol, atol=rtol * abs(x).max()):
                    notes.append(f"{part} beyond {rtol:g}")
            elif x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                if part != "flux":
                    n = min(len(x), len(y))
                    differs = np.flatnonzero(x[:n] != y[:n])
                    where = differs[0] + 1 if differs.size else n + 1
                    notes.append(f"{part} from outer {where}")
                else:
                    gap = (abs(x - y).max() / abs(x).max() if x.shape == y.shape else np.inf)
                    notes.append(f"flux by {gap:.1e}")
        failed = [n for n in notes if not n.startswith("(info)")]
        bad += bool(failed)
        if notes:
            print(f"{'DIFFERS' if failed else 'same   '} {name}: " + "; ".join(notes))
    print(f"{len(names) - bad} of {len(names)} cases "
          + ("identical" if rtol is None else f"within {rtol:g}"))
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("record")
    p.add_argument("out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--only", default="")
    p.add_argument("--shared", action="store_true",
                   help="with the shared driver (garnet._eigen_driver) where it is available")
    p = sub.add_parser("compare")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--rtol", type=float)
    p.add_argument("--rounding", action="store_true")
    args = parser.parse_args()
    if args.command == "record":
        warnings.simplefilter("ignore", DeprecationWarning)
        if args.shared:
            for engine in SHARED:
                engine._shared_eigen_driver = True
        record(args.out, args.device, args.only)
    else:
        sys.exit(1 if compare(args.first, args.second, args.rtol, args.rounding) else 0)
