"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _transport_auto_device_is_the_cpu(monkeypatch):
    """In the tests, ``device="auto"`` of a directly built S_N, 2D/1D or
    hybrid engine means the CPU, on a GPU node too: those tests were written
    for the CPU engines (LU factors, host arrays, private methods), and the
    GPU ones name their device. The diffusion, SP_N and SDP_N solvers do not
    use this hook. ``test_device_default.py`` checks the real default."""
    from garnet import backend
    monkeypatch.setattr(backend, "_auto_device", lambda: "cpu")
