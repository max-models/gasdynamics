# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- The units helpers now come from the plasma-params package (`plasma_params.units`).

### Added

- `GasDynamics(..., backend="cupy")`: the per-patch work buffers, the `gas_sweep` kernel
  and the stable-step reduction on the device, through cunumpy's dispatch. The fields
  stay NumPy because patchwork exchanges their halos, refluxes and restricts them on the
  host; each patch is copied in and its conserved change out per stage. The implicit
  diffusion and heat conduction stay on the host (`patchwork.CellOperator`). A gas run
  on the device agrees with the host one to 1e-12; by default the backend is the active
  cunumpy one, so existing runs are unchanged.
- First version: the compressible two-species neutral-gas model `GasDynamics` of the former
  carafe package, with its sweep kernels, limiters, tests and docs.
