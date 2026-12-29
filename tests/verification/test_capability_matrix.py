"""The capability registry (garnet/capabilities.py) against the code.

Every registry cell ``(model kind, method, feature)`` is checked on a tiny
case of ``_capability_cases.py`` (the 2026-12-15 review's capability sweep,
copied): a ``"yes"`` cell runs and passes its probe's sanity checks, a
``"partial"`` cell runs its restricted form, and a ``"no"`` cell raises the
exception class the registry records (``cell.raises``). Since Wave 4 step 2
(2026-12-16) every refusal of a cell goes through
:func:`garnet.capabilities.require` / :func:`~garnet.capabilities.refuse`:
``cell.raises`` is ``("NotImplementedError",)`` for every "no" cell, and such
a cell must raise :class:`garnet.capabilities.Unsupported` whose message
carries the cell's registry reason (so the gate that fired is the one the
registry's first-match rule names). A refusal must come from inside the
package, so a bug in a probe cannot pass for a refusal.

Default suite: the registry's structure, the generated docs tables being up
to date, ``require``/``capability``/``model_kind``, and a representative
subset of 104 cells (one "yes", one "partial" and one "no" cell per feature,
plus the kinds and methods that choice misses): with
test_stepper_protocols.py, 182 passed and 7 xfailed in 168 s after the
import (3 min 41 s wall on the network mount, 2026-12-16, after Wave 4
step 2); the first SPH solve of a process takes ~25 s of that. ``-m slow``:
every CPU cell (3,168 cells: 3168 passed, 66 GPU cells skipped in 618 s
after the import, 11 min 20 s wall, 2026-12-16, after Wave 4 step 2); the
GPU cells
(feature ``"gpu"``) run with ``GARNET_TEST_DEVICE=gpu`` and ``-m slow`` and
are skipped otherwise.

Breaks applied on purpose (2026-12-16, each in a scratch process; every one
made the named test fail, then was reverted; B7-B12 by Wave 4 step 2):

B1  registry: Model-2d / sp3 / per_material_kinetics flipped to "yes"
    -> test_cell_fast[...per_material_kinetics...] fails (NotImplementedError
    from transient.py: the cell refuses).
B2  registry: TriReactor-2d / diffusion / sph_df flipped to "no"
    -> test_cell_fast fails (DID NOT RAISE: the cell runs).
B3  registry: a "no" cell's raises changed from ValueError to TypeError
    (graded_adaptive) -> test_cell_fast fails (the ValueError is not caught).
B4  probe broken (p_transient checks the drift against 1e-30)
    -> every "yes" transient cell of the subset fails with AssertionError.
B5  docs/_generated/capabilities.md edited by hand (one "yes" -> "no")
    -> test_generated_tables_are_current fails.
B6  require() returning for a "no" cell -> test_require_raises_the_reason
    fails.
B7  _model_transport._cartesian_sn_checks raising its old ad-hoc
    NotImplementedError("Cartesian S_N has no adjoint; use a TriReactor")
    (instead of refuse()) -> check_cell fails for Model-2d / hybrid-sn and
    Model-2d / sn adjoint ("not a capabilities.Unsupported"; for sn the old
    text equals the reason, so the class check is what catches it).
B8  require() raising a bare NotImplementedError("no") -> check_cell fails
    (not an Unsupported) and test_require_raises_the_reason fails (regex).
B9  the TriReactor-2d per-face rule moved after the sn-2d1d rule -> check_cell
    of TriReactor-2d / sn-2d1d / per_face_boundaries fails (the set_boundary
    refusal fires first, with the per-face reason, not the registry's).
B10 refuse() returning for a "yes" cell -> test_refuse_always_raises fails.
B11 Unsupported without its ValueError/TypeError bases -> test_unsupported_class
    fails.
B12 model_kind() mapping every Cartesian Grid to "Model-3d" ->
    test_model_kind_of_instances fails.
(B7-B12 run 2026-12-16 in one scratch process calling this module's
functions with the defect monkeypatched in memory, reverted after each.)
"""

from __future__ import annotations

import builtins
import os
import traceback
from pathlib import Path

import pytest

from garnet import capabilities as caps

import _capability_cases as cc

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "docs" / "_generated" / "capabilities.md"

#: kinds and methods in the order the fast subset prefers (cheap first)
_KIND_ORDER = ("Model-2d", "TriReactor-2d", "CylindricalModel", "Model-3d", "TriReactor-3d",
               "MeshModel")
_METHOD_ORDER = ("diffusion", "sp3", "sdp1", "sn", "sn-2d1d", "sp1", "sdp2", "hybrid-sn",
                 "sp5", "sp7", "sdp3")
#: cells kept out of the fast subset (slow in a fresh process: plain SPH on the
#: 4x4 Cartesian model takes ~40 s the first time)
_SLOW_CELLS = {("Model-2d", "diffusion", "sph")}


def _cpu_cells():
    return [c for c in caps.REGISTRY.values() if c.feature != "gpu"]


def _fast_cells():
    """One "yes", one "partial" and one "no" cell per feature, cheapest first,
    plus one cell of every model kind and method that the choice missed."""
    order = {k: i for i, k in enumerate(_KIND_ORDER)}
    morder = {m: i for i, m in enumerate(_METHOD_ORDER)}
    ranked = sorted(_cpu_cells(), key=lambda c: (order[c.model], morder[c.method]))
    chosen = {}
    for c in ranked:
        if (c.model, c.method, c.feature) in _SLOW_CELLS:
            continue
        chosen.setdefault((c.feature, c.status), c)
    picked = list(chosen.values())
    for attr, values in (("model", caps.MODEL_KINDS), ("method", caps.METHODS)):
        for value in values:
            if not any(getattr(c, attr) == value and c.status == "yes" for c in picked):
                extra = next((c for c in ranked if getattr(c, attr) == value
                              and c.status == "yes" and c.feature == "transient"), None)
                if extra is not None:
                    picked.append(extra)
    return sorted(picked, key=lambda c: (c.feature, c.status, c.model, c.method))


def _id(cell):
    return f"{cell.model}-{cell.method}-{cell.feature}-{cell.status}"


def _exception_classes(names):
    return tuple(getattr(builtins, name) for name in names)


def _raised_inside_garnet(error):
    """A refusal comes from the package."""
    frames = traceback.extract_tb(error.__traceback__)
    return any(f"{os.sep}garnet{os.sep}" in f.filename for f in frames)


def check_cell(cell):
    """Run one registry cell; fail unless the code does what the cell says."""
    if cell.status == "no":
        expected = _exception_classes(cell.raises)
        with pytest.raises(expected) as caught:
            info = cc.run_cell(cell.model, cell.method, cell.feature)
            pytest.fail(f"registry says no ({cell.reason}) but the cell ran: {info}")
        assert _raised_inside_garnet(caught.value), (
            f"the refusal {caught.value!r} did not come from garnet (a probe bug?)")
        if cell.raises == ("NotImplementedError",):
            # routed through the registry: its class and its reason
            assert isinstance(caught.value, caps.Unsupported), (
                f"{caught.value!r} is not a capabilities.Unsupported (a refusal that does "
                f"not go through require()/refuse())")
            assert cell.reason in str(caught.value), (
                f"the refusal says {str(caught.value)!r}, the registry's reason for this "
                f"cell is {cell.reason!r} (another gate fired first, or an ad-hoc message)")
            assert caught.value.cell is not None and caught.value.cell.status == "no"
        return caught.value
    return cc.run_cell(cell.model, cell.method, cell.feature,
                       partial=cell.status == "partial")


# ----------------------------------------------------------------------------- registry
def test_registry_is_the_full_product_with_valid_entries():
    assert len(caps.REGISTRY) == (len(caps.MODEL_KINDS) * len(caps.METHODS)
                                  * len(caps.FEATURES))
    for key, cell in caps.REGISTRY.items():
        assert key == (cell.model, cell.method, cell.feature)
        assert cell.status in caps.STATUSES
        if cell.status == "no":
            assert cell.reason, key
            assert cell.raises and all(hasattr(builtins, n) for n in cell.raises), key
        if cell.status == "partial":
            assert cell.reason, key
        assert cell.gpu_pending == (cell.feature == "gpu"), key
    # every feature has a probe
    assert set(caps.FEATURES) <= set(cc.PROBES)


def test_require_raises_the_reason():
    no = caps.capability("Model-2d", "sp3", "per_material_kinetics")
    assert no.status == "no"
    with pytest.raises(NotImplementedError, match="per-material kinetics") as caught:
        caps.require("Model-2d", "sp3", "per_material_kinetics")
    assert type(caught.value) is caps.Unsupported and caught.value.cell is no
    assert str(caught.value) == f"{no.reason} (see {no.docs})"
    assert caps.require("Model-2d", "diffusion", "per_material_kinetics").status == "yes"
    partial = caps.require("TriReactor-3d", "diffusion", "per_face_boundaries")
    assert partial.status == "partial"
    with pytest.raises(KeyError):
        caps.capability("Model-2d", "sp4", "steady")
    with pytest.raises(KeyError):
        caps.capability("Model-2d", "sp3", "no-such-feature")


def test_unsupported_class():
    """One class for every refusal: a NotImplementedError, and (compatibility
    with the ValueError/TypeError refusals of before) a ValueError and a
    TypeError; exported as garnet.Unsupported."""
    import garnet
    assert garnet.Unsupported is caps.Unsupported
    error = caps.Unsupported("x")
    for base in (NotImplementedError, ValueError, TypeError):
        assert isinstance(error, base)
    assert error.cell is None and str(error) == "x"
    with pytest.raises(ValueError):
        caps.require("MeshModel", "hybrid-sn", "steady")
    with pytest.raises(TypeError):
        caps.require("Model-2d", "diffusion", "anisotropic_scattering")


def test_refuse_always_raises():
    """refuse(): the reason of a "no" cell; a cell the registry does not mark
    "no" still refuses (naming the disagreement); ``otherwise`` for an object
    or method outside the registry."""
    with pytest.raises(caps.Unsupported, match="per-material kinetics"):
        caps.refuse("Model-2d", "sp3", "per_material_kinetics")
    with pytest.raises(caps.Unsupported, match="registry error") as caught:
        caps.refuse("Model-2d", "diffusion", "per_material_kinetics")
    assert caught.value.cell.status == "yes"
    with pytest.raises(caps.Unsupported, match="^outside$"):
        caps.refuse(object(), "sp3", "steady", otherwise="outside")
    with pytest.raises(caps.Unsupported, match="^outside$"):
        caps.refuse("Model-2d", "sp9", "steady", otherwise="outside")
    with pytest.raises(KeyError):
        caps.refuse("Model-2d", "sp9", "steady")


def test_model_kind_of_instances():
    toy = cc.toy()
    expect = {"cart2d": "Model-2d", "cart3d": "Model-3d", "rz": "CylindricalModel",
              "tri2d": "TriReactor-2d", "tri3d": "TriReactor-3d", "mesh": "MeshModel"}
    for geometry, kind in expect.items():
        model, lattice, _ = cc.build_geometry(geometry, toy)
        assert caps.model_kind(model) == kind
        if lattice is not None:
            assert caps.model_kind(lattice) == kind
        # the solver layer's stand-in: the model's grid
        grid = model._mesh_grid()[0] if geometry == "mesh" else model.grid
        assert caps.model_kind(grid) == kind
    tri3d = cc.build_geometry("tri3d", toy)[0]
    assert caps.capability(tri3d, "sn", "gpu").status == "yes"          # since 2026-12-26
    assert caps.capability(tri3d, "diffusion", "per_face_boundaries").status == "partial"


def test_generated_tables_are_current():
    """docs/_generated/capabilities.md is tools/capability_tables.py's output."""
    assert GENERATED.read_text() == caps.markdown_tables(), (
        "regenerate: python tools/capability_tables.py")


# ----------------------------------------------------------------------------- cells
@pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")
@pytest.mark.parametrize("cell", _fast_cells(), ids=_id)
def test_cell_fast(cell):
    check_cell(cell)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")    # deprecated, still tested
@pytest.mark.parametrize("cell", _cpu_cells(), ids=_id)
def test_cell(cell):
    check_cell(cell)


@pytest.mark.slow
@pytest.mark.parametrize("cell", [c for c in caps.REGISTRY.values() if c.feature == "gpu"],
                         ids=_id)
def test_gpu_cell(cell):
    if cc.device() != "gpu":
        pytest.skip("GPU cells run with GARNET_TEST_DEVICE=gpu (the 2026-12-26 GH200 run)")
    check_cell(cell)
