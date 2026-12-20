# procrustics {#mainpage}

A standalone C++23 library for molecular geometry optimisation: internal
coordinates, restricted-step minimisation, Cartesian L-BFGS, constraints,
first-order saddle searches, finite-difference surfaces, harmonic analysis,
thermochemistry, vibrational perturbation theory and excited-state root
following.

The library is independent of any electronic-structure program. It knows
only the surface seam declared here: a caller supplies energies, gradients
and Hessians at Cartesian geometries through a `procrustics::Surface`, and
every algorithm in the library works over that seam. A program that computes
those quantities adapts itself in one thin class; the library never depends
on it.

## What it provides

- **Internal coordinates** — redundant primitive internal coordinates (bonds
  from the covalent-radius rule plus auxiliary inter-fragment bonds, valence
  angles with a smooth linear-bend pair above 175°, dihedrals), explicit bond
  lists, translation-rotation internal coordinates (TRIC), the Wilson B matrix,
  the metric, the back-transformation and analytic second derivatives.
- **Geometry optimisation** — restricted-step rational function optimisation
  (RFO) with BFGS updates in TRIC, redundant or Cartesian coordinates; named
  convergence profiles; Lindh or unit model Hessians; an initial Cartesian
  Hessian on the RFO paths; frozen atoms and distance, angle and dihedral
  constraints on the RFO minima; Cartesian L-BFGS with frozen atoms masked, an
  Armijo line search with cubic backtracking and an opt-in Lindh preconditioner;
  and first-order transition-state searches.
- **Symmetry** — caller-supplied point-group operations checked for closure,
  start symmetrisation, gradient and step projection, constraint and frozen
  image checks, and the frame and correction record.
- **Finite-difference surfaces** — central differences of another surface's
  gradients, marked `HessianSource::kFiniteDifference` and counted in
  `InnerGradientCalls()`.
- **Harmonic analysis and anharmonic constants** — mass-weighted projection of
  a Cartesian Hessian into frequencies, normal modes, principal moments and
  rotational constants, and semi-numerical cubic and semi-diagonal quartic
  force constants from surface Hessians along the normal modes.
- **Thermochemistry** — RRHO partition functions for nonlinear, linear and
  monatomic species with a symmetry number, electronic degeneracy, 1 bar
  default pressure and optional quasi-RRHO vibrational entropy.
- **VPT2 and GVPT2** — deperturbed second-order vibrational perturbation
  theory with Coriolis coupling about the principal axes, Fermi resonance
  detection and deperturbation, and variational polyad diagonalisation of Fermi
  and Darling-Dennison resonances.
- **Excited-state root following** — maximum normalized overlap tracking of a
  transition vector across geometries under a caller-supplied metric, with a
  named lost-root reason.

Intrinsic reaction coordinate following is not part of this release.

## Units and layout

Cartesian coordinates are in Bohr, atom-major: entry 3*i + d is direction d
of atom i, and the caller's atom order is never permuted. Energies are in
Hartree, gradients in Hartree/Bohr, Hessians in Hartree/Bohr^2, distances in
Bohr and angles in radians.

## Migrating from 0.14.0

Version 0.15.0 adds `procrustics/root_following.hpp`, the new reason
`Reason::kRootLost` and reason table version 4. See the README's migration
section for details.

## Migrating from 0.13.0

Version 0.14.0 adds `procrustics/vpt2.hpp`, the `HarmonicData::principalAxes`
and `CubicQuarticResult::quarticSemiDiagonal` fields, the reasons
`Reason::kVpt2NotMinimum` and `Reason::kVpt2DegenerateModes`, and reason table
version 3. See the README's migration section for details.

## Migrating from 0.12.0

Version 0.13.0 adds `procrustics/harmonic.hpp` and
`procrustics/thermochemistry.hpp`, the new reason `Reason::kThermoImaginaryMode`
and reason table version 2. See the README's migration section for details.

## Migrating from 0.11.0

Version 0.12.0 adds the symmetry seam: `SymmetryOperation`,
`OptimizerOptions::symmetry` and `symmetryTolerance`, and the symmetry and
frame record fields of `OptimizationResult`. See the README's migration
section for the full list.

## Migrating from 0.10.0

Version 0.11.0 removes `InternalMetric::generalisedInverse` (use
`InternalCoordinates::ApplyGeneralisedInverse` for its action,
`ToInternalGradient` for the internal gradient, or `ComputeMetric` from a
Wilson B matrix), changes `BackTransformReport::iterations` to count fresh
metric evaluations, inserts new public fields in `BackTransformReport` and
`StepRecord`, and chooses the `C = B^T B` metric route automatically when the
primitive count exceeds 3N. See the README's migration section for the full
list.

## Groups

@defgroup procrustics-core Core interface
@brief Error-as-value status, request masks and the surface seam.

@defgroup procrustics-coordinates Internal coordinates
@brief Redundant and translation-rotation internal coordinates, the Wilson B
matrix, the metric, the back-transformation and second derivatives.

@defgroup procrustics-optimizer Geometry optimisation
@brief The RFO and L-BFGS optimisers, constraints, transition-state searches,
finite-difference surfaces, convergence profiles and result records.

@defgroup procrustics-vibrations Harmonic analysis and force constants
@brief Mass-weighted normal modes, frequencies, rotational constants,
semi-numerical cubic and quartic force constants, VPT2 and GVPT2.

@defgroup procrustics-thermochemistry Thermochemistry
@brief RRHO partition functions, standard thermodynamic functions, symmetry
numbers and the optional quasi-RRHO vibrational entropy.

@defgroup procrustics-root-following Excited-state root following
@brief Maximum-overlap root tracking across geometries, with named lost-root
reporting.

## Versioning

Semantic Versioning, with the version identifier in `CMakeLists.txt` and the
`Doxyfile`, checked for agreement in CI. Within a major version the public
signatures, units and conventions are stable; an incompatible change is a
minor bump in 0.x with a migration note.
