# gasdynamics


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/gasdynamics/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/gasdynamics/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/gasdynamics/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/gasdynamics/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/gasdynamics/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/gasdynamics/)
[![codecov](https://codecov.io/gh/max-models/gasdynamics/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/gasdynamics)
[![PyPI](https://img.shields.io/pypi/v/gasdynamics.png)](https://pypi.org/project/gasdynamics/)
[![Python](https://img.shields.io/pypi/pyversions/gasdynamics.png)](https://pypi.org/project/gasdynamics/)

A compressible neutral-gas model with species diffusion, on patchwork
meshes.

`GasDynamics` is the neutral gas of a sputtering magnetron: a background
gas (argon) and a second species (the sputtered metal) with one velocity
and one temperature, in one, two or three dimensions on the patches of a
patchwork hierarchy, refined or not.

- Euler equations with HLLC fluxes and MUSCL reconstruction (minmod, van
  Leer, MC), compiled sweep kernels with NumPy fallbacks, and a stable
  time step.
- Species diffusion, heat conduction and thermal relaxation to walls.
- The sputter wind from a wall (a flux of atoms with an energy), a
  reservoir that refills the gas, and the sources and sinks of a plasma
  model (`VolumeSource`, `IonExchange`) are plain inputs: the gas knows
  nothing about the plasma.
- A budget that closes to round-off, results as labelled xarray
  datasets.

``` python
from gasdynamics import Boundary, GasDynamics

wind = GasDynamics.uniform(
    0.02,
    40,
    diffusion=0.3,
    thermal_conductivity=0.02,
    boundaries={
        "x_lower": Boundary.wall(300.0, metal_flux=1e22, metal_energy=0.05),
        "x_upper": Boundary.inflow(1.0, 300.0),
    },
)
wind.set_uniform(1.0, 300.0)
state = wind.run(1e-4)
```

Documentation: <https://max-models.github.io/gasdynamics/>

## Install

With [uv](https://docs.astral.sh/uv/):

``` bash
uv add gasdynamics            # in a project
make install                  # in a clone: uv sync --extra dev, plus the pre-commit hooks
```

The `pyccel` extra compiles the sweep kernels; the `test`, `docs` and
`dev` extras install the test runner, the documentation tooling and the
linters.

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
```

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
complete Python scripts in `examples/` published with their plots, and
the API reference generated from the docstrings. It needs Node 22 or
newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make docs-dev         # live preview at http://localhost:4321/gasdynamics/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/): `make readme`.

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml` and `src/gasdynamics/__init__.py`, and add the release
notes to `CHANGELOG.md`. The push to `main` creates a GitHub release
with a `vX.Y.Z` tag and publishes the package to PyPI with trusted
publishing (OIDC); see the [publishing
tutorial](https://max-models.github.io/gasdynamics/development/publishing/).
