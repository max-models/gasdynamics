"""Quantities and strings with units at the boundary of the gas model."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
from plasmacoll.constants import BOLTZMANN, ELEMENTARY_CHARGE

from gasdynamics import GasDynamics
from gasdynamics import model as gd

KELVIN_IN_EV = BOLTZMANN / ELEMENTARY_CHARGE


def test_binary_diffusion_takes_arrays_and_quantities():
    mass = gd.ARGON_MASS
    plain = gd.binary_diffusion(mass, mass, 3.6e-10, np.array([300.0, 600.0]), 1.0)
    quantity = gd.binary_diffusion(
        "39.948 u", mass * u.kg, "0.36 nm", [300, 600] * u.K, "7.5 mTorr"
    )
    assert quantity == pytest.approx(plain, rel=1e-3)


def test_gas_dynamics_setup():
    model = GasDynamics.uniform(
        "5 cm",
        8,
        width=1 * u.cm,
        cells_y=2,
        metal_mass="47.867 u",
        diffusion="1 cm2/s",
    )
    assert np.ravel(model.hierarchy.bounds) == pytest.approx([0.0, 0.05, 0.0, 0.01])
    assert model.diffusion == pytest.approx(1e-4)
    model.set_uniform("1 Pa", "300 K")
    uniform = model.state()
    model.set_state(uniform.gas_density * u.kg / u.m**3, pressure="1 Pa")
    assert np.allclose(model.state().pressure, uniform.pressure)
    state = model.run("1 ns")
    assert state.time == pytest.approx(1e-9)
    with pytest.raises(ValueError, match="thermal_conductivity"):
        GasDynamics.uniform(0.05, 8, thermal_conductivity="1 W")


def test_gas_dynamics_closures():
    wall = gd.Boundary.wall(
        "300 K",
        gas_return_flux="1e16 cm^-2 s^-1",
        metal_flux=np.ones(3) * 1e20 / (u.m**2 * u.s),
        metal_energy="5 eV",
    )
    assert wall.temperature == 300.0
    assert wall.gas_return_flux == pytest.approx(1e20)
    assert isinstance(wall.metal_flux, np.ndarray)
    inflow = gd.Boundary.inflow("7.5 mTorr", 0.025 * u.eV)
    assert inflow.pressure == pytest.approx(1.0, rel=1e-3)
    assert inflow.temperature == pytest.approx(0.025 / KELVIN_IN_EV)
    source = gd.VolumeSource("metal", "1e14 cm^-3 s^-1", "0.5 eV", ["1 km/s", "0 m/s"])
    assert source.rate == pytest.approx(1e20)
    assert source.velocity == pytest.approx((1e3, 0.0, 0.0))
    exchange = gd.IonExchange("gas", "1 kHz", ion_velocity=[1e3, 0.0] * u.m / u.s)
    assert exchange.frequency == pytest.approx(1e3)
    assert exchange.ion_velocity == pytest.approx((1e3, 0.0, 0.0))
    velocity = (np.ones(3), 0.0)
    assert gd.IonExchange("gas", 1.0, velocity).ion_velocity[0] is velocity[0]
    relaxation = gd.ThermalRelaxation("1e4 1/s", "0.03 eV")
    assert relaxation.temperature == pytest.approx(0.03 / KELVIN_IN_EV)
    with pytest.raises(ValueError, match="metal_energy"):
        gd.Boundary.wall(metal_energy="5 m")
