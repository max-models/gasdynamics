---
title: Installation
description: Create a Python environment and install gasdynamics.
---

Install the package and its requirements with uv:

```bash
uv sync
```

In another project, add it with `uv add gasdynamics`. The compiled sweep kernels need
[Pyccel](https://pyccel.github.io/pyccel/) and a Fortran compiler; without them the NumPy
versions of the kernels run, with the same results.

## Optional extras

| Extra    | Installs                                                  |
| -------- | --------------------------------------------------------- |
| `pyccel` | Pyccel, for the compiled kernels                          |
| `test`   | `pytest`, `coverage` and what the tests need              |
| `docs`   | the notebook runner and griffe for the API reference      |
| `dev`    | formatters and linters, plus the `test` and `docs` extras |

```bash
uv sync --extra dev
```
