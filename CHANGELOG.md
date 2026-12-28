# Changelog

All notable changes to `procrustics` are recorded here.

## [0.15.0] - 2026-12-20

### Added

- Excited-state root following by transition-vector overlap, with stable
  `ReasonId` and status reporting and scale-safe overlap contractions.

## [0.14.0] - 2026-12-20

### Added

- VPT2 and GVPT2 anharmonic vibrational analysis with Fermi and
  Darling-Dennison resonance handling.

## [0.13.0] - 2026-12-18

### Added

- Harmonic normal-mode analysis, semi-numerical cubic and quartic force
  constants, and RRHO thermochemistry with optional quasi-RRHO entropy.

## [0.12.0] - 2026-12-18

### Added

- Caller-supplied symmetry operations, with closure and invariance checks,
  projected gradients and steps, and symmetry diagnostics in the result.

## [0.11.0] - 2026-12-18

### Changed

- Reworked the internal metric algebra, including the projected trial metric,
  delocalised gradients, and the best-point back-transformation report.

## [0.10.0] - 2026-12-18

### Added

- Frozen atoms and geometric distance, angle and dihedral constraints on the
  RFO minimisation paths.

## [0.9.0] - 2026-12-18

### Added

- Cartesian L-BFGS minimisation with Liu-Nocedal scaling, Armijo line search,
  the Lindh preconditioner and the v1 convergence profiles and step records.

## [0.8.0] - 2026-12-14

### Added

- Translation-rotation internal coordinates (TRIC) as the default coordinate
  system, with linear-bend pairs, fragment rotation coordinates, rotation
  second derivatives and the long water-cluster gates.

## [0.7.0] - 2026-12-13

### Added

- The v1 optimisation vocabulary: convergence profiles, reason table, step
  records, constraints, symmetry records and model-Hessian options.

## [0.6.0] - 2026-12-13

### Added

- Symmetric eigenproblem solver by Householder tridiagonalisation and QL
  iteration, with a defined failure response.

## [0.5.0] - 2026-12-13

### Added

- Transition-state search by following a negative mode from a supplied or
  finite-difference Hessian.

## [0.4.0] - 2026-12-13

### Added

- Central-difference Hessian wrapper for gradient-only surfaces.

## [0.3.0] - 2026-12-13

### Added

- Restricted-step rational-function optimisation (RFO) and BFGS minimisation
  over redundant internal coordinates, with the analytic model-surface
  oracles and CMake consumer package.
