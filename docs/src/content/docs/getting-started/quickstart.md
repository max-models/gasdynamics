---
title: Quickstart
description: The sputter wind in one dimension with gasdynamics.
---

First, ensure that `gasdynamics` is [installed](/gasdynamics/getting-started/installation/).

## The sputter wind

A target at `x = 0` emits `1e22` cold metal atoms per m² and s into 2 cm of argon at 1 Pa,
refilled from a reservoir at the far end:

```python
from gasdynamics import Boundary, GasDynamics

wind = GasDynamics.uniform(
    0.02,  # length in m
    40,  # cells
    diffusion=0.3,  # m^2/s
    thermal_conductivity=0.02,  # W/(m K)
    boundaries={
        "x_lower": Boundary.wall(300.0, metal_flux=1e22, metal_energy=0.05),
        "x_upper": Boundary.inflow(1.0, 300.0),  # pressure in Pa, temperature in K
    },
)
wind.set_uniform(1.0, 300.0)
state = wind.run(1e-4)  # seconds
print(state.gas_number[0])  # argon density at the target, m^-3
dataset = wind.dataset()  # every field as a labelled xarray dataset
```

Settings take plain numbers in SI units, or astropy quantities and strings such as `"1 Pa"`.
See the [API reference](/gasdynamics/api/gasdynamics/) for every class and function.

## Profiling

gasdynamics's coarse operations are [scope-profiler](https://github.com/max-models/scope-profiler)
regions (`gasdynamics.main` here), tagged with the opt-in tag `gasdynamics`: they are
off by default and cost a fraction of a microsecond per call. A code that profiles itself with
scope-profiler turns them on with the tag:

```python
import scope_profiler as sp

sp.setup(enable_tags=["gasdynamics"])
```

or without editing the code, with `SCOPE_PROFILER_ENABLE_TAGS=gasdynamics`,
`scope-profiler run --enable-tag gasdynamics` or `enable_tags = ["gasdynamics"]` in the
TOML configuration. New regions use `@sp.profile("gasdynamics.<name>", tags=PROFILE_TAGS)`
with `PROFILE_TAGS` from the package's `_profiling` module.
