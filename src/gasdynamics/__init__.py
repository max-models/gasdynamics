"""A compressible neutral-gas model with species diffusion, on patchwork meshes.

`GasDynamics` is a two-species gas (a background gas such as argon and a second species
such as sputtered metal) with one velocity and one temperature: the Euler equations with
HLLC fluxes and MUSCL reconstruction, species diffusion, heat conduction, thermal
relaxation to walls, and the sources a plasma model hands it (`VolumeSource`,
`IonExchange`). It runs in one, two or three dimensions on the patches of a
`patchwork.AMRHierarchy`, refined or not, with compiled sweep kernels. The gas knows
nothing about the plasma: boundaries and sources are plain inputs.

The solves, time steps and runs carry scope-profiler regions tagged ``"gasdynamics"``,
an opt-in tag: they record nothing unless an application enables it, e.g. with
``scope_profiler.setup(enable_tags=["gasdynamics"])``.
"""

from importlib.metadata import PackageNotFoundError, version

import scope_profiler as sp

from gasdynamics._profiling import PROFILE_TAGS
from gasdynamics.limiters import LIMITER_CODES, LIMITERS
from gasdynamics.model import (
    ARGON_MASS,
    Boundary,
    GasDynamics,
    GasState,
    IonExchange,
    ThermalRelaxation,
    VolumeSource,
    binary_diffusion,
)

try:
    __version__ = version("gasdynamics")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "ARGON_MASS",
    "LIMITERS",
    "LIMITER_CODES",
    "Boundary",
    "GasDynamics",
    "GasState",
    "IonExchange",
    "ThermalRelaxation",
    "VolumeSource",
    "binary_diffusion",
]

# The decorated functions pick the tag up, so registering after the imports is in time.
sp.register_opt_in_tag(*PROFILE_TAGS)
