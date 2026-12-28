"""One way to do each thing in the model API (overhaul P0, 2026-12-07).

* ``steady()`` is the solve on every model class. The old spellings
  (``run()``, ``result.reactor``, ``HexLattice.build(samples=...)``,
  ``MeshModel.steady(device)`` with the device first, the
  ``set_kinetics`` component keywords, ``quasistatic_transient()``) were
  deprecated in P0/P4 and removed on 2026-12-08: they no longer exist or
  they raise, naming the replacement.
* Bad input fails where it is given (``set_boundary``, ``set_kinetics``,
  a reserved material name, a misspelt solve keyword), not later inside a
  solve. Each validation test also runs the deliberately broken variant (the
  check disabled) and records where the error then surfaced.
"""

import numpy as np
import pytest

import garnet.model as gm
from garnet import HexLattice, Kinetics, Material, MeshModel, Model, PWR_TWO_GROUP
from garnet.mesh import assemble_mesh_3d
from garnet import QuasiStatic, TimeControl

TOL = dict(tol_k=1e-9, tol_source=1e-8)
FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])


def _model():
    return (Model(size=(60.0, 60.0), cells=(12, 12)).fill(REFL)
            .add_box(FUEL, x=(10, 50), y=(10, 50)).set_boundary("vacuum"))


def _lattice():
    return (HexLattice(pitch=18.0, refine=1).set_disk(1, REFL)
            .set_site((0, 0), FUEL).set_boundary("vacuum"))


def _mesh_model(n=4, L=60.0):
    dx = L / n
    nid, coords = {}, []

    def gid(i, j, k):
        if (i, j, k) not in nid:
            nid[(i, j, k)] = len(coords)
            coords.append((i * dx, j * dx, k * dx))
        return nid[(i, j, k)]

    cells = [(gid(i, j, k), gid(i + 1, j, k), gid(i + 1, j + 1, k), gid(i, j + 1, k),
              gid(i, j, k + 1), gid(i + 1, j, k + 1), gid(i + 1, j + 1, k + 1),
              gid(i, j + 1, k + 1))
             for i in range(n) for j in range(n) for k in range(n)]
    mesh = assemble_mesh_3d(coords, cells, [0] * len(cells))
    return MeshModel(mesh).fill(FUEL).set_boundary("vacuum")


# ------------------------------------------------------------ one spelling
@pytest.mark.parametrize("make", [_model, _mesh_model, lambda: _lattice().build(), _lattice],
                         ids=["Model", "MeshModel", "TriReactor", "HexLattice"])
def test_run_was_removed(make):
    model = make()
    assert not hasattr(model, "run")
    assert model.steady(device="cpu", **TOL).converged


@pytest.mark.parametrize("make", [_model, _mesh_model, lambda: _lattice().build()],
                         ids=["Model", "MeshModel", "TriReactor"])
def test_every_steady_result_refers_back_to_its_model(make):
    model = make()
    result = model.steady(device="cpu", **TOL)
    assert result.model is model
    assert not hasattr(result, "reactor")                 # removed spelling


def test_transient_result_refers_back_to_its_model():
    reactor = _lattice().set_kinetics(KIN).build()
    result = reactor.transient(t_end=0.02, dt=0.02, device="cpu")
    assert result.model is reactor
    assert not hasattr(result, "reactor")


def test_meshmodel_takes_the_method_first():
    mm = _mesh_model()
    k = mm.steady("diffusion", "cpu", **TOL).k_eff
    with pytest.raises(TypeError, match="method first"):
        mm.steady("cpu", **TOL)
    with pytest.raises(ValueError, match="not available on unstructured meshes"):
        mm.steady("hybrid-sn", device="cpu")
    # the adjoint exists since P4 (the exact transpose; test_model_mesh_kinetics.py)
    assert mm.steady(adjoint=True, device="cpu", **TOL).k_eff == pytest.approx(k, abs=1e-8)


def test_build_samples_was_removed():
    lattice = _lattice()
    with pytest.raises(TypeError, match="samples"):
        lattice.build(samples=3)
    with pytest.raises(TypeError):
        lattice.build(3)                       # name is keyword-only: no silent reuse
    assert lattice.build(name="core").name == "core"


def test_boundary_conditions_is_public_and_what_the_solver_gets():
    model = _model()
    assert model.boundary_conditions == model._full_bc()
    assert model.boundary_conditions[2] == "reflective"         # collapsed z axis


# ---------------------------------------------------- validate where given
def test_lattice_boundary_is_validated_when_set(monkeypatch):
    with pytest.raises(ValueError, match="invalid HexLattice edge boundary 'garbage'"):
        _lattice().set_boundary("garbage")
    # Broken on purpose: without the check the bad name is stored, build()
    # succeeds, and the error appears only inside steady() -- the API-audit
    # finding D7 ("could not convert string to float").
    monkeypatch.setattr(gm, "_scalar_face_bc", lambda spec, owner: 0.0)
    reactor = _lattice().set_boundary("garbage").build()
    with pytest.raises((ValueError, TypeError)):
        reactor.steady(device="cpu", **TOL)


def test_lattice_kinetics_group_count_is_checked_when_set(monkeypatch):
    one_group = Kinetics(velocities=[2.0e5], beta=[0.0065], decay=[0.08])
    with pytest.raises(ValueError, match="needs 2 velocities"):
        _lattice().set_kinetics(one_group)
    # Broken on purpose: unchecked, the mismatch is found only at build().
    real = gm.checked_kinetics
    monkeypatch.setattr(gm, "checked_kinetics", lambda k, g, **kw: k)
    lattice = _lattice().set_kinetics(one_group)
    monkeypatch.setattr(gm, "checked_kinetics", real)
    with pytest.raises(ValueError, match="needs 2 velocities"):
        lattice.build()


def test_material_named_void_is_rejected():
    void_fuel = Material(name="void", diffusion=FUEL.diffusion, sigma_a=FUEL.sigma_a,
                         nu_sigma_f=FUEL.nu_sigma_f, sigma_s=FUEL.sigma_s)
    lattice = HexLattice(pitch=18.0, refine=1).set_site((0, 0), void_fuel)
    with pytest.raises(ValueError, match="'void' is reserved"):
        lattice.build()


def test_misspelt_solve_keywords_fail_before_any_solver_is_built(monkeypatch):
    model = _model()
    with pytest.raises(TypeError, match=r"steady\(\) got unexpected keyword argument\(s\) \['tol_k_typo'\]"):
        model.steady(device="cpu", tol_k_typo=1e-9)
    reactor = _lattice().set_kinetics(KIN).build()
    built = []
    monkeypatch.setattr(gm.TransientSolver, "__init__",
                        lambda self, *a, **k: built.append(1) or (_ for _ in ()).throw(AssertionError))
    with pytest.raises(TypeError, match=r"\['tol_stpe'\]"):
        reactor.transient(t_end=0.02, dt=0.02, device="cpu", tol_stpe=1e-6)
    assert not built                       # rejected before construction
    # Broken on purpose: without the check the transient solver is constructed
    # first (the expensive part on a real core) and the typo fails afterwards.
    monkeypatch.setattr(gm, "_check_keywords", lambda *a: None)
    with pytest.raises(AssertionError):
        reactor.transient(t_end=0.02, dt=0.02, device="cpu", tol_stpe=1e-6)
    assert built == [1]


def test_trireactor_set_boundary_matches_a_lattice_built_with_it():
    reflected = _lattice().set_boundary("reflective").build()
    k_ref = reflected.steady(device="cpu", **TOL).k_eff
    reactor = _lattice().build()                      # vacuum edge
    k_vac = reactor.steady(device="cpu", **TOL).k_eff
    assert reactor.set_boundary("reflective") is reactor
    assert reactor.steady(device="cpu", **TOL).k_eff == pytest.approx(k_ref, abs=1e-12)
    assert k_ref - k_vac > 0.01           # the edge law matters here: +1503 pcm
    with pytest.raises(ValueError, match="core-edge"):
        reactor.set_boundary("garbage")
    with pytest.raises(ValueError, match="3-D"):
        reactor.set_boundary(z="vacuum")


def test_quasistatic_transient_was_removed():
    """``quasistatic_transient()`` folded into ``coupled_transient(quasistatic=True)``."""
    from garnet import ThermalMaterial
    reactor = _lattice().set_kinetics(KIN).build()
    reactor.configure_thermal(
        {"fuel": ThermalMaterial(conductivity=0.25, sink_coeff=0.02, sink_temperature=650.0,
                                 heat_capacity=2.5, name="fuel solid"),
         "refl": ThermalMaterial(conductivity=0.35, heat_capacity=2.0, name="refl solid")},
        total_power=100.0, thermal_mask_bc=0.01, ambient_temperature=400.0)
    assert not hasattr(reactor, "quasistatic_transient")
    new = reactor.coupled_transient(0.04, 0.02,
                                    time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.04)),
                                    dt_thermal=0.04, device="cpu")
    assert np.all(np.isfinite(new.power))
    with pytest.raises(TypeError, match="quasi-static marching"):
        reactor.coupled_transient(0.04, 0.02, shape_dt=0.04, device="cpu")


@pytest.mark.parametrize("make", [_model, lambda: _lattice().build(), _lattice],
                         ids=["Model", "TriReactor", "HexLattice"])
def test_kinetics_components_were_removed(make):
    with pytest.raises(TypeError):
        make().set_kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
    new = make().set_kinetics(KIN)
    held = lambda m: getattr(m, "kinetics", None) or m._kinetics      # HexLattice keeps _kinetics
    assert held(new) is KIN
    with pytest.raises(TypeError, match="Kinetics object"):
        make().set_kinetics([1.0e7, 3.0e5])
