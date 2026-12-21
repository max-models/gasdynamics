"""GasDynamics with its work buffers and kernels on the GPU.

The hierarchy's fields stay NumPy (patchwork exchanges, refluxes and restricts them
on the host); the per-patch buffers, the gas sweep kernel and the stable-step
reduction run on the device. Skipped without CuPy.
"""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

try:
    import cupy as _cupy
except Exception as exc:  # pragma: no cover - depends on the environment
    pytest.skip(f"needs CuPy and a CUDA GPU: {exc}", allow_module_level=True)
if not hasattr(_cupy.cuda, "is_available") or not _cupy.cuda.is_available():
    pytest.skip("needs a real CuPy and CUDA GPU", allow_module_level=True)
import cupy as cp  # noqa: E402
from patchwork import AMRHierarchy  # noqa: E402

from gasdynamics import (  # noqa: E402
    Boundary,
    GasDynamics,
    IonExchange,
    ThermalRelaxation,
    VolumeSource,
)


def _compare(host: GasDynamics, device: GasDynamics) -> None:
    reference, result = host.state(), device.state()
    for name in (
        "gas_density",
        "metal_density",
        "u",
        "v",
        "w",
        "pressure",
        "temperature",
        "gas_number",
        "metal_number",
    ):
        expected = getattr(reference, name)
        np.testing.assert_allclose(
            getattr(result, name),
            expected,
            rtol=1e-12,
            atol=1e-12 * np.max(np.abs(expected)),
        )


def _gas(backend: str | None) -> GasDynamics:
    """A 2D gas with walls, a reservoir, diffusion, sources, exchange and cooling."""
    model = GasDynamics.uniform(
        0.01,
        24,
        cells_y=6,
        width=0.004,
        diffusion=2.0,
        thermal_conductivity=0.05,
        boundaries={
            "x_lower": Boundary.wall(
                500.0,
                accommodation=0.7,
                gas_return_flux=1e21,
                metal_flux=np.linspace(1e21, 2e21, 6),
                metal_energy=5.0,
                metal_sticking=0.3,
            ),
            "x_upper": Boundary.inflow(1.0, 300.0),
        },
        backend=backend,
    )
    model.set_uniform(1.0, 300.0, metal_fraction=0.05)
    model.sources.append(
        VolumeSource("metal", 1e22, temperature=1000.0, velocity=(20.0, 5.0))
    )
    model.sinks["gas"] = 5e21
    model.sink_frequencies["metal"] = lambda x, y: 2e3 * (1.0 + x / 0.01)
    model.exchange.append(
        IonExchange("gas", 1e4, ion_velocity=(0.0, 50.0), ion_temperature=900.0)
    )
    model.relaxation.append(ThermalRelaxation(3e3, 350.0))
    return model


def _zero_metal(backend: str | None) -> GasDynamics:
    """A 2D box with one cell across y and no metal in the gas."""
    model = GasDynamics.uniform(
        0.01,
        16,
        cells_y=1,
        width=0.004,
        periodic=(False, True),
        gas_mass=1.0,
        metal_mass=1.0,
        backend=backend,
    )
    model.set_state(
        lambda x, y: 1.0 + 0.2 * np.sin(2.0 * np.pi * x / 0.01),
        metal_density=0.0,
        u=1.0,
        pressure=1.0,
    )
    return model


def _refined(backend: str | None) -> GasDynamics:
    mesh = AMRHierarchy((16,), ((0.0, 1.0),), periodic=(True,))
    mesh.add_patch(1, ((4, 12),))
    model = GasDynamics(mesh, gas_mass=1.0, metal_mass=1.0, backend=backend)
    model.set_state(
        lambda x: 1.0 + 0.2 * np.sin(2.0 * np.pi * x),
        metal_density=0.05,
        u=1.0,
        pressure=1.0,
    )
    return model


def test_a_gas_run_on_the_gpu_matches_the_host():
    host, device = _gas(None), _gas("cupy")
    dt = host.stable_step()
    assert device.stable_step() == pytest.approx(dt, rel=1e-12, abs=0.0)
    for _ in range(3):
        assert host.step(dt) == device.step(dt)
    _compare(host, device)
    for name, value in host.budget.items():
        assert device.budget[name] == pytest.approx(value, rel=1e-12, abs=0.0)


def test_the_buffers_are_on_the_device_and_the_fields_on_the_host():
    model = _gas("cupy")
    model.step()
    patch = model.hierarchy.local_patches[0]
    work = model._buffers(patch)
    assert isinstance(work["prim"], cp.ndarray)
    assert isinstance(work["fluxes"][0], cp.ndarray)
    assert isinstance(work["change"], cp.ndarray)
    assert isinstance(patch.field(model.names["gas"]).local, np.ndarray)


def test_zero_metal_and_one_cell_across_matches_the_host():
    host, device = _zero_metal(None), _zero_metal("cupy")
    for _ in range(5):
        dt = host.step()
        assert device.step(dt) == dt
    _compare(host, device)


def test_a_refined_gas_on_the_gpu_matches_the_host():
    host, device = _refined(None), _refined("cupy")
    for _ in range(5):
        dt = host.step()
        assert device.step(dt) == dt
    _compare(host, device)
    for name, value in host.totals().items():
        assert device.totals()[name] == pytest.approx(value, rel=1e-12, abs=0.0)


def test_an_unknown_backend_is_refused():
    with pytest.raises(ValueError, match="backend is 'numpy' or 'cupy'"):
        GasDynamics.uniform(1.0, 8, backend="metal")


def test_the_default_backend_is_the_active_one():
    model = GasDynamics.uniform(1.0, 8)
    assert model.backend == xp.get_backend()


def test_the_active_cupy_backend_runs_the_default_and_explicit_backends():
    with xp.use_backend("cupy"):
        device = _gas(None)
        assert device.backend == "cupy"
        patch = device.hierarchy.local_patches[0]
        assert isinstance(patch.field(device.names["gas"]).local, np.ndarray)
        dt = device.stable_step()
        device.step(dt)
        assert isinstance(device._buffers(patch)["prim"], cp.ndarray)
        reference = _gas("numpy")
        assert reference.backend == "numpy"
        reference.step(dt)
        _compare(reference, device)
        for name, value in reference.totals().items():
            assert device.totals()[name] == pytest.approx(value, rel=1e-12, abs=0.0)
