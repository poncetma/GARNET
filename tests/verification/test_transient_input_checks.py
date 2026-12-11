"""Inputs a transient cannot honour are refused where they are given, with the
message of the path that does support them, instead of failing later with a
NumPy error or being dropped.

Each test failed before its check was added (2026-12-11, upstream 199dac6):

* 2D/1D transient with per-material kinetics: ``TypeError: only 0-dimensional
  arrays can be converted to Python scalars`` from garnet/sn_stepper.py (beta
  at construction; velocities and chi_delayed after the steady solve).
* ``on_step`` given directly and in ``solver_kwargs``: every path but
  diffusion ran and called only the direct one (3 calls against 0); a
  non-callable ``on_step`` failed after the steady solve with ``'int' object
  is not callable`` on the S_N, 2D/1D and mesh paths.
* per-face mesh boundary entries: ``None`` raised ``ufunc 'isinf' not
  supported``, ``[0.5, 0.5]`` "truth value of an array ... is ambiguous",
  and ``Fraction(1, 2)``, valid before 45704f2, raised the ufunc error.
* ``TimeControl(startup="graded")`` with quasi-static transport shapes ran
  with the uniform start-up (bitwise the same power as ``"uniform"``), and an
  unknown start-up name ran as well.
"""

from fractions import Fraction

import numpy as np
import pytest

import test_model_mesh_kinetics as MK
import test_qs_shapes as Q
import test_sn2d1d_transient as T2D
import test_transient_tri_sn_levels as TS
from garnet import (SN, SN2D1D, Grid, HexLattice, Kinetics, MeshGrid, Model, QuasiStatic,
                    TimeControl)
from garnet.sn2d1d_stepper import TransientSN2D1DSolver
from garnet.stencil import face_alpha
from test_mesh_moments import rectangles

DEVICE = "cpu"


# ------------------------------------------------ 2D/1D transient: kinetics
V = [1.0e7, 3.0e5]
PER_MATERIAL = {
    "beta (M, I)": Kinetics(velocities=V, beta=[[0.0030, 0.0035], [0.0030, 0.0035]],
                            decay=[0.08, 0.5]),
    "beta (M, 1)": Kinetics(velocities=V, beta=[[0.0065], [0.0065]], decay=[0.08]),
    "velocities (M, G)": Kinetics(velocities=[V, V], beta=[0.0065], decay=[0.08]),
}
PER_FAMILY_CHI = Kinetics(velocities=V, beta=[0.0030, 0.0035], decay=[0.08, 0.5],
                          chi_delayed=[[1.0, 0.0], [0.9, 0.1]])


def _cart_2d1d():
    grid = Grid(shape=(5, 4, T2D.CART_NZ), size=(7.5, 6.0, T2D.CART_NZ * 1.5))
    layers = np.repeat(T2D.CART_RADIAL[..., None], T2D.CART_NZ, axis=2)
    return grid, [T2D.FUEL.replace(name="fuel"), T2D.ABSORBER.replace(name="absorber")], layers


@pytest.mark.parametrize("kinetics, message", [
    *[(kin, "supports only global kinetics data") for kin in PER_MATERIAL.values()],
    (PER_FAMILY_CHI, "single shared chi_delayed"),
], ids=[*PER_MATERIAL, "chi_delayed (I, G)"])
def test_2d1d_transient_refuses_kinetics_its_march_lacks(kinetics, message):
    """As TransientSNSolver, whose stepper it marches with: by hand and from
    the model, before anything is solved."""
    grid, materials, layers = _cart_2d1d()
    with pytest.raises(NotImplementedError, match="TransientSN2D1DSolver.*" + message):
        TransientSN2D1DSolver(grid, lambda t: (materials, layers), kinetics,
                              axial_bc="vacuum", n_polar=2, n_azi=8, device=DEVICE)
    model = Model.from_grid(grid, materials, layers, bc="vacuum", kinetics=kinetics)
    with pytest.raises(NotImplementedError, match="TransientSN2D1DSolver.*" + message):
        model.transient(2 * T2D.DT, T2D.DT, method="sn-2d1d", device=DEVICE,
                        transport=SN2D1D(n_polar=2, n_azi=8))


# ------------------------------------------------------- on_step, every path
def _transient_case(path):
    """(model, t_end, dt, keywords) of a two-step transient on ``path``."""
    if path in ("diffusion", "sp3"):
        grid, mats, mmap = Q._core("cartesian")
        hot = mats[0].replace(name="hot", sigma_a=[0.010, 0.0795])
        model = Model.from_grid(grid, mats, mmap, bc=Q.BC, kinetics=Q.KIN)
        return model, 5e-3, 2.5e-3, dict(
            materials_at=lambda t: {"fuel": hot} if t > 0 else {}, method=path,
            steady_kwargs=Q.EIG, device=DEVICE)
    if path == "sn":
        grid = Grid(shape=(8, 8, 1), size=(12.0, 12.0, 1.0))
        mmap = np.zeros(grid.shape, int)
        mmap[:2] = 1
        mmap[:, :2] = 1
        model = Model.from_grid(grid, TS.BASE, mmap, bc="vacuum", kinetics=TS.KIN)
        return model, 0.02, 0.01, dict(
            materials_at=lambda t: {"fuel": TS.FUEL_UP} if t > 0 else {}, method="sn",
            transport=SN(n_polar=2, n_azi=8), steady_kwargs=TS.STEADY, device=DEVICE)
    if path == "sn-2d1d":
        grid, materials, layers = _cart_2d1d()
        model = Model.from_grid(grid, materials, layers, bc="vacuum", kinetics=T2D.KIN)
        return model, 2 * T2D.DT, T2D.DT, dict(
            method="sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=8),
            materials_at=lambda t: {"fuel": T2D.HOT} if t > 0 else {}, device=DEVICE,
            steady_kwargs=T2D.STEADY)
    lattice = HexLattice(pitch=10.0, refine=4).set_disk(1, MK.FUEL).set_ring(2, MK.REFL)
    for rc in [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]:
        lattice.set_drum(rc, MK.REFL, MK.ABS, 3.5, 4.5, 90.0, 30.0)
    model = lattice.build_mesh(levels=1).to_model().set_kinetics(MK.KIN)
    return model, 0.02, 0.01, dict(materials_at=MK._absorber_down, device=DEVICE,
                                   steady_kwargs=MK.TIGHT)


PATHS = ["diffusion", "sp3", "sn", "sn-2d1d", "mesh"]


@pytest.mark.parametrize("path", PATHS)
def test_on_step_is_given_once_and_callable(path):
    """Both routes at once raise on every path, and a non-callable one raises
    by either route (in transient() itself, before a solver is built)."""
    model, t_end, dt, kw = _transient_case(path)
    with pytest.raises(ValueError, match="on_step was supplied both directly and in solver_kwargs"):
        model.transient(t_end, dt, on_step=lambda *a: None,
                        solver_kwargs={"on_step": lambda *a: None}, **kw)
    with pytest.raises(TypeError, match="on_step must be callable"):
        model.transient(t_end, dt, on_step=3, **kw)
    with pytest.raises(TypeError, match="on_step must be callable"):
        model.transient(t_end, dt, solver_kwargs={"on_step": 3}, **kw)


@pytest.mark.parametrize("path", PATHS)
def test_on_step_in_solver_kwargs_alone_is_called(path):
    """The route through solver_kwargs still works on its own."""
    model, t_end, dt, kw = _transient_case(path)
    calls = []
    model.transient(t_end, dt, solver_kwargs={"on_step": lambda t, flux, power: calls.append(t)},
                    **kw)
    assert len(calls) >= 2 and calls[-1] == pytest.approx(t_end)


# --------------------------------------------------- mesh boundary, per face
def _per_face(entry):
    mesh = rectangles()
    return MeshGrid(mesh, "vacuum").classify_boundary([entry] + ["vacuum"] * (len(mesh.bfaces) - 1))


@pytest.mark.parametrize("entry", [None, {}, ["vacuum"], [0.5, 0.5], (0.5, 0.5), [], [np.inf],
                                   b"vacuum", True, "bogus"],
                         ids=repr)
def test_invalid_per_face_boundary_entry_is_named(entry):
    with pytest.raises(ValueError, match="unknown bc"):
        _per_face(entry)


def test_real_per_face_boundary_entries_keep_their_meaning():
    """inf is zero flux (the reason the entries are inspected); any other real
    number is an albedo coefficient, whatever its type."""
    assert _per_face(np.inf)[0] == _per_face(float("inf"))[0] == "zero-flux"
    for half in (0.5, np.float32(0.5), Fraction(1, 2)):
        assert face_alpha(_per_face(half)[0]) == 0.5
    for bad in (-1.0, float("nan"), -np.inf):
        with pytest.raises(ValueError, match="albedo coefficient must be finite"):
            _per_face(bad)


# ------------------------------------- quasi-static transport: BDF start-up
def _quasistatic(method, startup, scheme="bdf3"):
    model, t_end, dt, kw = _transient_case("sn" if method == "sn" else "sp3")
    kw["method"] = method
    time = TimeControl(scheme=scheme, startup=startup, quasistatic=QuasiStatic(shape_dt=2 * dt))
    return model.transient(4 * dt, dt, time=time, iqs_substeps=4, **kw)


@pytest.mark.parametrize("method", ["sp3", "sdp3", "sn"])
def test_quasistatic_transport_refuses_a_graded_startup(method):
    """The transport shape correctors march uniform substeps; the graded
    start-up is the diffusion corrector's."""
    with pytest.raises(NotImplementedError, match="graded start-up"):
        _quasistatic(method, "graded")
    with pytest.raises(ValueError, match="startup must be 'uniform' or 'graded'"):
        _quasistatic(method, "bogus")


def test_quasistatic_transport_runs_with_the_uniform_startup():
    """The named default still runs (and is what None selects)."""
    named, default = _quasistatic("sp3", "uniform"), _quasistatic("sp3", None)
    np.testing.assert_array_equal(named.power, default.power)
    assert named.power[-1] > 1.0
