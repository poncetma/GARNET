"""The S_N, 2D/1D and hybrid engines default to ``device="auto"``.

"auto" is a GPU where there is one, except with an option that exists only on
the CPU. A machine with a GPU is imitated by patching what "auto" resolves to:
without CuPy the engine then fails to load it, which shows where it was going.

Broken on purpose (2026-12-28): see the end of each docstring.
"""

import inspect

import numpy as np
import pytest

from garnet import (Grid, HybridSNDiffusionSolver, HybridTriSNDiffusionSolver, Kinetics,
                    Material, SNTransportSolver, TransientSNSolver, TriGrid,
                    TriSNTransportSolver, backend, resolve_device)
from garnet.cart_2d1d import CartSN2D1DSolver
from garnet.sn2d1d_stepper import TransientSN2D1DSolver
from garnet.sn_2d1d import TriSN2D1DSolver

# the hybrids are deprecated (2026-12-29) and still tested; the full runs make
# every DeprecationWarning an error
pytestmark = pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")

MAT = Material(name="f", diffusion=[1.0], sigma_a=[0.1], nu_sigma_f=[0.12],
               sigma_s=[[0.2]], total=[0.3])
KIN = Kinetics(velocities=[1e6], beta=[0.0065], decay=[0.08])
Q = dict(n_polar=1, n_azi=4)
CART, TRI = Grid(shape=(4, 4, 1), size=(8.0, 8.0, 1.0)), TriGrid((3, 3, 2), 2.0)
CART3, TRI3 = Grid(shape=(4, 4, 2), size=(8.0, 8.0, 4.0)), TriGrid((3, 3, 2, 2), 2.0, height=4.0)


def _corner(grid):
    mask = np.zeros(grid.shape, bool)
    mask[1:3, 1:3] = True
    return mask


def _transient(cls, grid, **kw):
    return cls(grid, lambda t: ([MAT], np.zeros(grid.shape, int)), KIN, **Q, **kw)


BUILD = {
    "sn": lambda **k: SNTransportSolver(CART, [MAT], **Q, **k),
    "tri-sn": lambda **k: TriSNTransportSolver(TRI, [MAT], **Q, **k),
    "tri-2d1d": lambda **k: TriSN2D1DSolver(TRI3, [MAT], **Q, **k),
    "cart-2d1d": lambda **k: CartSN2D1DSolver(CART3, [MAT], **Q, **k),
    "hybrid": lambda **k: HybridSNDiffusionSolver(CART, [MAT], sn_mask=_corner(CART)[..., 0],
                                                  **Q, **k),
    "hybrid-tri": lambda **k: HybridTriSNDiffusionSolver(TRI, [MAT], sn_mask=_corner(TRI),
                                                         **Q, **k),
    "transient-sn": lambda **k: _transient(TransientSNSolver, CART, **k),
    "transient-tri": lambda **k: _transient(TransientSNSolver, TRI,
                                            engine_cls=TriSNTransportSolver, **k),
    "transient-2d1d": lambda **k: _transient(TransientSN2D1DSolver, TRI3, **k),
}


def _xp(solver):
    for inner in (solver, getattr(solver, "planar", None), getattr(solver, "sn", None),
                  solver.boxes[0]["sn"] if getattr(solver, "boxes", None) else None):
        if getattr(inner, "xp", None) is not None:
            return inner.xp
    raise AssertionError("no array module found")


def test_resolve_device(monkeypatch):
    for auto in ("cpu", "gpu"):
        monkeypatch.setattr(backend, "_auto_device", lambda: auto)
        assert resolve_device() == resolve_device("AUTO") == auto
        assert resolve_device("auto", cpu_only=True) == "cpu"
        assert resolve_device("CPU") == "cpu"
        # an explicit request is never overridden: the solver refuses it
        assert resolve_device("gpu", cpu_only=True) == "gpu"


@pytest.mark.parametrize("name", BUILD)
def test_the_default_device_follows_auto(name, monkeypatch):
    """No GPU: the CPU. A GPU: the engine goes there. (Break: the former
    default "cpu" builds a NumPy engine in the second half.)"""
    assert _xp(BUILD[name]()) is np
    monkeypatch.setattr(backend, "_auto_device", lambda: "gpu")
    assert _xp(BUILD[name](device="cpu")) is np
    try:
        solver = BUILD[name]()
    except (ImportError, RuntimeError):         # sent to a GPU this machine lacks
        return
    assert _xp(solver) is not np


@pytest.mark.parametrize("name, options", [
    ("sn", dict(sweep="rows")),
    ("tri-sn", dict(engine="lu")),
    ("tri-sn", dict(bc="periodic")),
    ("tri-2d1d", dict(engine="lu")),
    ("hybrid-tri", dict(engine="lu")),
    ("hybrid-tri", dict(coupling="schwarz")),
    ("transient-tri", dict(engine="lu")),
    ("transient-2d1d", dict(engine="lu")),
])
def test_cpu_only_options_keep_the_cpu(name, options, monkeypatch):
    """On a machine with a GPU these ran on the CPU by default and still do.
    (Break: without ``cpu_only`` every case goes to the GPU.)"""
    monkeypatch.setattr(backend, "_auto_device", lambda: "gpu")
    assert _xp(BUILD[name](**options)) is np


def test_auto_without_a_gpu_equals_cpu():
    """``sweep="fused"`` is ignored by the CPU's LU planes. The choice compared
    the raw device name with "cpu", so "auto" on a machine without a GPU asked
    the LU engine for the fused sweep and raised."""
    kw = dict(sweep="fused")
    k = [BUILD["tri-2d1d"](device=d, **kw).solve(tol_k=1e-9).k_eff for d in ("cpu", "auto")]
    assert k[0] == k[1]


def test_no_engine_signature_says_cpu():
    for cls in (SNTransportSolver, TriSNTransportSolver, TriSN2D1DSolver, CartSN2D1DSolver,
                HybridSNDiffusionSolver, HybridTriSNDiffusionSolver, TransientSNSolver):
        default = inspect.signature(cls.__init__).parameters.get("device")
        assert default is None or default.default == "auto", cls.__name__


def test_the_default_sweep_follows_the_device(monkeypatch):
    """sweep="auto" is "fused" for the levels engine on a GPU, "levels" on the
    CPU (2026-12-30: 1.4 to 5.5 times faster on whole corner-form cases). The
    GPU is imitated by an array module that is not NumPy's own object.
    (Break: the former default "levels" fails the second half.)"""
    import types
    from garnet import tri_sn
    from garnet.sn2d1d_stepper import _PLANAR_DEFAULTS
    assert _PLANAR_DEFAULTS["sweep"] == "auto"           # the 2D/1D transient's planes
    build = {"tri-sn": lambda s: s, "tri-2d1d": lambda s: s.planar}
    for name, inner in build.items():
        for engine in ("lu", "levels"):
            assert inner(BUILD[name](engine=engine, device="cpu")).sweep == "levels", name
    other = types.ModuleType("not_numpy")
    other.__dict__.update({k: v for k, v in np.__dict__.items() if not k.startswith("__")})
    monkeypatch.setattr(tri_sn, "get_backend", lambda device: other)
    for name, inner in build.items():
        assert inner(BUILD[name](engine="levels", device="cpu")).sweep == "fused", name
        assert inner(BUILD[name](engine="levels", device="cpu", sweep="levels")).sweep == "levels"
    with pytest.raises(ValueError, match="'auto', 'levels' or 'fused'"):
        BUILD["tri-sn"](sweep="wavefront")
