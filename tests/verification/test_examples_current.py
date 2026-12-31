"""Keep runnable examples aligned with the current checkout and public API."""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def example_sources():
    return sorted(EXAMPLES.rglob("*.py"))


def test_example_sources_compile_and_have_no_checkout_paths():
    forbidden = ("claude-tests", "ai-tests", "wsl.localhost", "/home/",
                 "PYTHONPATH=.", "from examples.")
    for path in example_sources():
        text = path.read_text()
        compile(text, str(path), "exec")
        assert not any(value in text for value in forbidden), path


def test_example_garnet_imports_resolve_against_current_api():
    for path in example_sources():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "garnet" or alias.name.startswith("garnet."):
                        importlib.import_module(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                if module_name == "garnet" or module_name.startswith("garnet."):
                    module = importlib.import_module(module_name)
                    for alias in node.names:
                        if alias.name != "*":
                            assert not alias.name.startswith("_"), (
                                path, module_name, alias.name
                            )
                            # a name of the module, or one of its submodules
                            # (``from garnet.benchmarks import twigl``), which a
                            # package exposes only once something imported it
                            assert (hasattr(module, alias.name)
                                    or importlib.util.find_spec(
                                        f"{module_name}.{alias.name}") is not None), (
                                path, module_name, alias.name
                            )


def test_cross_example_import_works_from_documented_entry_point():
    result = subprocess.run(
        [sys.executable, "examples/hpmr_adaptive_coupled_benchmark.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        # a cold import from a shared filesystem took 9 s and more
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_hpmr_example_metadata_is_public_and_immutable():
    from garnet.benchmarks import (HPMR_BE_SITES, HPMR_DRUM_SITES,
                                  HPMR_FUEL_SITES,
                                  hpmr_placeholder_materials)

    assert isinstance(HPMR_FUEL_SITES, tuple) and len(HPMR_FUEL_SITES) == 30
    assert isinstance(HPMR_BE_SITES, tuple) and len(HPMR_BE_SITES) == 12
    assert isinstance(HPMR_DRUM_SITES, tuple) and len(HPMR_DRUM_SITES) == 12
    assert len(hpmr_placeholder_materials()) == 6


def test_hpmr_drum_trajectories_build_on_the_published_core():
    """The core's list ends with drum-rim blends that its builder adds itself:
    passing the whole list back in raised a ValueError (2026-12-30 to 31)."""
    import sys

    import numpy as np

    from garnet.benchmarks.hpmr import build_hpmr2d
    sys.path.insert(0, str(EXAMPLES))
    try:
        from hpmr_bdf_cpu_benchmark import _trajectory_frames
    finally:
        sys.path.remove(str(EXAMPLES))
    core = build_hpmr2d(refine=2, drum_angle_deg=150.0, absorber="polar", samples=6)
    frames = _trajectory_frames(core, 2, 3)
    assert np.array_equal(frames[0][0], core.mix_material)
    assert np.allclose(frames[0][1], core.mix_weight) and not np.allclose(frames[2][1], core.mix_weight)
