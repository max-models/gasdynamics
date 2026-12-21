"""The gas model's edges: zero metal on a positive gas, and vacuum refused."""

import numpy as np
import pytest

from gasdynamics import GasDynamics


def test_zero_metal_on_a_positive_gas_is_allowed():
    model = GasDynamics.uniform(0.01, 8, periodic=(True,))
    model.set_state(1.0, 0.0, pressure=1.0)
    state = model.state()
    assert np.all(state.metal_number == 0.0)
    assert np.all(state.gas_number > 0.0)


def test_vacuum_is_rejected():
    model = GasDynamics.uniform(0.01, 8, periodic=(True,))
    with pytest.raises(ValueError, match="sum > 0"):
        model.set_state(0.0, 0.0, pressure=1.0)
