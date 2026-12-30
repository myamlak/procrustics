# Changelog

All notable changes to `procrustics` are recorded here.

## [Unreleased]

### Changed

- Document the minimum compiler versions and the atom-index convention, and
  complete the citations for the RFO, Lindh and Blondel-Karplus algorithms.
- Clarify that geomeTRIC's Non-AI condition attaches to the generated test
  oracle tables, and move the Doxygen pin to 1.19.0 for the search fix.

## [0.16.0] - 2026-12-28

### Added

- `Status::kAllocationFailure` and `Reason::kAllocationFailure`: allocation
  failures (`std::bad_alloc` and `std::length_error`) are caught at every public
  boundary and returned as values; the coordinate value methods have
  Status-carrying overloads that report the failure.
- `BackTransformOutcome` and `BackTransformReport::outcome` distinguish
  convergence, acceptance above the 1e-10 target but below the documented
  1e-6 ceiling, and the first-order fallback.
- `CITATION.cff`, `CHANGELOG.md`, and the full Wang-Song citation for the
  default TRIC coordinates.

### Changed

- The `Reason` vocabulary (`Reason`, `ReasonId`, `kReasonTableVersion`,
  `StatusOf`) lives in `status.hpp`; `root_following.hpp`, `vpt2.hpp` and
  `thermochemistry.hpp` no longer include `optimizer.hpp`. A compile check now
  builds every public header on its own.
- `SecondDerivative` validates the primitive index and geometry and refuses
  coincident atoms, near-linear angles, collinear dihedrals and mismatched
  geometries with `Status::kInvalidArgument` instead of returning non-finite
  numbers.
- The convergence-profile documentation marks every absolute energy-change
  bar as a library addition, completes the Blondel-Karplus, Coutsias, Lindh
  and Liu-Nocedal citations, and clarifies the atomic-number and constraint
  atom-list preconditions.

### Fixed

- CholeskyQR returns failure when the orthogonality defect remains above
  1e-10 after its second pass, and the rotation near-identity factor comment
  gives the correct `8/15` second derivative.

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
