"""The CUDA version of the gas sweep kernel against the Pyccel one.

The kernel is run on the host (Pyccel) and on the device (CUDA) with the same
arguments and the results compared. Skipped without CuPy and a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    import cupy as _cupy
except Exception as exc:  # pragma: no cover - depends on the environment
    pytest.skip(f"needs CuPy and a CUDA GPU: {exc}", allow_module_level=True)
if not hasattr(_cupy.cuda, "is_available") or not _cupy.cuda.is_available():
    pytest.skip("needs a real CuPy and CUDA GPU", allow_module_level=True)
import cupy as cp  # noqa: E402

from gasdynamics.kernels.gas_sweep import kernel as gas_sweep  # noqa: E402

GAMMA = 5.0 / 3.0


def _lines(seed=2):
    """Primitive variables of 7 lines of 12 cells, in normal form, some supersonic."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(6, 12, 7))
    q[0] = rng.uniform(0.5, 2.0, (12, 7))
    q[1] = rng.uniform(0.0, 0.3, (12, 7))
    q[5] = rng.uniform(0.5, 1.0, (12, 7))
    q[2, :, 3] += 20.0  # supersonic both ways along the line
    q[2, :, 5] -= 20.0
    return q


@pytest.mark.parametrize("limiter", range(4))
def test_gas_sweep_matches_the_host(limiter):
    q = _lines()
    host = np.full((6, 9, 7), np.nan)
    gas_sweep(q, limiter, GAMMA, host)
    device = cp.full((6, 9, 7), np.nan)
    gas_sweep(*[cp.asarray(q)], limiter, GAMMA, device)
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("limiter", range(4))
def test_gas_sweep_with_zero_metal_matches_the_host(limiter):
    q = _lines()
    q[1] = 0.0
    host = np.full((6, 9, 7), np.nan)
    gas_sweep(q, limiter, GAMMA, host)
    device = cp.full((6, 9, 7), np.nan)
    gas_sweep(*[cp.asarray(q)], limiter, GAMMA, device)
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("limiter", range(4))
def test_gas_sweep_with_a_one_cell_line_matches_the_host(limiter):
    rng = np.random.default_rng(4)
    q = rng.normal(size=(6, 5, 7))
    q[0] = rng.uniform(0.5, 2.0, (5, 7))
    q[1] = rng.uniform(0.0, 0.3, (5, 7))
    q[5] = rng.uniform(0.5, 1.0, (5, 7))
    q[2, 2, 3] += 20.0
    host = np.full((6, 2, 7), np.nan)
    gas_sweep(q, limiter, GAMMA, host)
    device = cp.full((6, 2, 7), np.nan)
    gas_sweep(*[cp.asarray(q)], limiter, GAMMA, device)
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-12, atol=1e-11)
