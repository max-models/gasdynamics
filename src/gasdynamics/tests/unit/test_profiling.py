"""The scope-profiler regions: off by default, recorded when the tag is enabled."""

from __future__ import annotations

import pytest
import scope_profiler as sp

from gasdynamics import GasDynamics


@pytest.fixture(autouse=True)
def fresh_profiler(monkeypatch):
    """No profiling state leaks into or out of a test."""
    monkeypatch.delenv("SCOPE_PROFILER_ENABLE_TAGS", raising=False)
    sp.reset()
    yield
    sp.reset()


def model() -> GasDynamics:
    gas = GasDynamics.uniform(0.01, 8, periodic=(True,))
    gas.set_uniform(1.0, 300.0)
    return gas


def recorded_regions(**setup) -> list[str]:
    sp.setup(output=None, **setup)
    assert model().steady_state(max_time=1e-6) is not None
    results = sp.finalize(verbose=False, return_results=True)
    return [n for n in results.region_names if n.startswith("gasdynamics.")]


def test_regions_are_off_by_default():
    assert recorded_regions() == []


def test_enabling_the_tag_records_the_regions():
    assert "gasdynamics.GasDynamics.steady_state" in recorded_regions(
        enable_tags=["gasdynamics"]
    )


@pytest.mark.parametrize("enable_tags", [[], ["gasdynamics"]])
def test_a_warning_from_a_region_points_at_the_caller(enable_tags):
    sp.setup(output=None, enable_tags=enable_tags)
    gas = model()
    with pytest.warns(RuntimeWarning, match="max_time") as record:
        gas.steady_state(max_time=0.0)
    sp.finalize(verbose=False)
    assert record[0].filename == __file__


def test_the_opt_in_tag_is_registered():
    from gasdynamics._profiling import PROFILE_TAGS

    assert "gasdynamics" in PROFILE_TAGS
