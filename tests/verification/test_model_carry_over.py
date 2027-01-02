"""What a model carries into its copies: with_materials, refine and build, and the members the
model classes share (docs/model_api_overhaul_plan.md, steps 4 and 5)."""

import numpy as np
import pytest

from garnet import HexLattice, Material, MeshModel, Model, TriReactor, Unsupported
from garnet.benchmarks import hpmr_core
from garnet.blend import blend_materials

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.01, 0.08], nu_sigma_f=[0.007, 0.14],
                sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])


def _near(c):
    return np.hypot(c[0] - 60.0, c[1] - 60.0) < 15.0


def _thicker(material):
    return material.replace(sigma_a=1.5 * np.asarray(material.sigma_a))


@pytest.fixture(scope="module", params=[None, 10])
def core(request):
    return hpmr_core(2 if request.param is None else 1, layers=request.param, data="endfb8")


def _rims(model):
    return model._drum_rims if isinstance(model, MeshModel) else model.drum_rims


@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("name", ["drum_be", "drum_absorber", "central"])
def test_a_replaced_material_reaches_its_rim_blends(core, mesh, name):
    """Until 2027-01-01 the blends kept the former material: 50 % more absorption in the absorber
    changed k by 0.0 pcm at refine 2. Broken on purpose: replace_materials alone."""
    model = core.refine(_near) if mesh else core
    rims = _rims(model)
    names = [m.name for m in model.materials]
    number = names.index(name)
    new = _thicker(model.materials[number])
    out = model.with_materials({name: new})
    assert out.materials[number] is new
    touched = 0
    for pair, y in rims.outside_share.items():
        for blend in (pair, pair + 1):
            parts = (int(rims.slot[blend]), rims.outside_id)
            want = blend_materials([out.materials[i] for i in parts], [1.0 - y, y])
            np.testing.assert_allclose(out.materials[blend].sigma_a, want.sigma_a, rtol=1e-12)
            np.testing.assert_allclose(out.materials[blend].diffusion, want.diffusion, rtol=1e-12)
            assert out.materials[blend].name == names[blend]
            if number in parts:
                touched += 1
            else:
                assert out.materials[blend] is model.materials[blend]
    assert touched                          # "central" is the air around the drums
    assert model.materials[number] is not new                      # the source is untouched


def test_the_absorber_of_the_drums_changes_k():
    core = hpmr_core(2, data="endfb8")
    absorber = next(m for m in core.materials if m.name == "drum_absorber")
    k = core.steady(device="cpu").k_eff
    dk = 1e5 * (core.with_materials({"drum_absorber": _thicker(absorber)}).steady(device="cpu").k_eff - k)
    assert dk < -50.0


def test_a_blend_given_by_name_and_a_full_list_are_kept(core):
    pair = next(iter(core.drum_rims.outside_share))
    body = int(core.drum_rims.slot[pair])
    own, new = _thicker(core.materials[pair]), _thicker(core.materials[body])
    out = core.with_materials({core.materials[pair].name: own, core.materials[body].name: new})
    assert out.materials[pair] is own
    values = list(core.materials)
    values[body] = new
    assert core.with_materials(values).materials == values


def test_copies_keep_the_core_data(core):
    """Broken on purpose: a line of TriReactor.with_materials left out."""
    def kept(model):
        return {n for n in ("axial_diffusion_limit", "cavity", "lattice_pitch", "kinetics", "drum_rims",
                            "material_slot", "raster") if getattr(model, n, None) is not None}
    source = kept(core)
    assert {"kinetics", "lattice_pitch", "drum_rims", "material_slot"} <= source
    if core.is_3d:
        assert {"axial_diffusion_limit", "cavity"} <= source
    assert kept(core.with_materials({})) == source
    mesh = core.refine(_near)
    for model in (mesh, mesh.with_materials({})):
        assert source - kept(model) <= {"drum_rims", "material_slot", "raster"}    # a mesh has _drum_rims
        assert model._drum_rims is not None
        assert model.lattice_pitch == core.lattice_pitch


@pytest.mark.parametrize("kind", ["cartesian", "triangular"])
def test_an_sph_corrected_model_is_not_refined(kind, core):
    """refine() dropped the boundary factors and the guard against other methods, and kept the
    corrected materials: a wrong k without a word."""
    if kind == "cartesian":
        model = Model(size=(40, 40), cells=(8, 8)).fill(FUEL).set_boundary("vacuum")
    else:
        model = core.with_materials({})
    model.refine(_near if kind == "triangular" else None)
    model._sph_corrected = True
    with pytest.raises(Unsupported, match="SPH"):
        model.refine(_near if kind == "triangular" else None)


def test_the_models_share_their_read_only_members(core):
    mesh = core.refine(_near)
    for model in (core, mesh):
        assert model.n_groups == 11
        assert model.mix_material.shape == model.material_map.shape == model.mix_weight.shape
    mesh.mix_weight[...] = 2.0                                       # a copy
    assert mesh.mix_weight.max() <= 1.0
    assert core.boundary_conditions == core.steady(device="cpu", tol_k=1e-3,
                                                   tol_source=1e-2).boundary_conditions
    assert len(mesh.boundary_conditions) == len(mesh.mesh.bfaces)
    assert len(mesh.field_map().coords) == mesh.mesh.n_cells            # a mesh couples too (2027-01-01)
    with pytest.raises(ValueError, match="configure_thermal"):
        mesh.coupling_context()
    with pytest.raises(Unsupported):                                    # but has no velocity hand-shake
        mesh.face_geometry()


def test_a_lattice_points_to_the_built_reactor():
    lattice = HexLattice(10.0, refine=2)
    with pytest.raises(AttributeError, match=r"lattice.build\(\).transient"):
        lattice.transient
    with pytest.raises(AttributeError, match="no attribute 'transiennt'"):
        lattice.transiennt
    assert not hasattr(lattice, "_something")
    import copy
    import pickle
    assert copy.deepcopy(lattice).pitch == pickle.loads(pickle.dumps(lattice)).pitch == 10.0
    assert isinstance(hpmr_core(1, data="endfb8"), TriReactor)
