"""One resolution name, ``refine=``, in the benchmark builders.

The former names (cells_per_pin, cells_per_8cm, ...) are aliases that warn.
Builders whose argument is a cell count of the whole domain (``cells=``) are
not multipliers and keep it. Broken on purpose: an alias whose value is
dropped builds the default mesh and fails ``test_the_old_name_...``.
"""

import inspect
import warnings

import numpy as np
import pytest

import garnet.benchmarks as benchmarks
from garnet.benchmarks import biblis, c5g7, c5g7_td, iaea, takeda, twigl
from garnet.benchmarks._arguments import renamed_argument

# (builder, former name, value that is not the default, other arguments)
RENAMED = [
    (twigl.build_twigl, "cells_per_8cm", 1, {}),
    (takeda.build_takeda1, "n_per_5cm", 2, {}),
    (takeda.build_takeda1_cartesian, "cells_per_5cm", 1, {}),
    (c5g7.build_c5g7_2d, "cells_per_pin", 1, {}),
    (c5g7.build_c5g7_3d, "cells_per_pin", 1, dict(dz=7.14, full_core=False)),
    (c5g7_td.build_c5g7_td, "cells_per_pin", 1, {}),
    (biblis.build_biblis, "cells_per_assembly", 2, {}),
    (iaea.build_iaea, "cells_per_node", 2, {}),
]
IDS = [case[0].__name__ for case in RENAMED]


@pytest.mark.parametrize("build, old, value, kw", RENAMED, ids=IDS)
def test_the_old_name_warns_and_builds_the_same_mesh(build, old, value, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new, default = build(refine=value, **kw), build(**kw)
    with pytest.warns(DeprecationWarning, match=rf"{old}=.*use refine=") as record:
        former = build(**{old: value}, **kw)
    assert record[0].filename == __file__                 # points at the caller
    assert former.grid.shape == new.grid.shape != default.grid.shape
    np.testing.assert_array_equal(np.asarray(former.material_map), np.asarray(new.material_map))


@pytest.mark.parametrize("build, old, value, kw", RENAMED, ids=IDS)
def test_both_names_are_refused(build, old, value, kw):
    with pytest.raises(TypeError, match="deprecated name"):
        build(refine=value, **{old: value}, **kw)


def test_a_positional_value_and_the_old_name_are_refused():
    with pytest.raises(TypeError, match="deprecated name"):
        biblis.build_biblis(2, cells_per_assembly=2)


def test_no_builder_has_another_multiplier_name():
    """Every ``build_*`` of garnet.benchmarks, new ones included."""
    found = []
    for name in dir(benchmarks):
        function = getattr(benchmarks, name)
        if name.startswith("build_") and inspect.isfunction(function):
            found.append(name)
            others = [p for p in inspect.signature(function).parameters
                      if p.startswith(("cells_per", "n_per"))]
            assert not others, (name, others)
    assert len(found) > 8


def test_the_signature_check_sees_an_old_name():
    @renamed_argument("cells_per_pin")
    def build(refine=1):
        return refine
    assert list(inspect.signature(build).parameters) == ["refine"]
    with pytest.warns(DeprecationWarning):
        assert build(cells_per_pin=3) == 3
