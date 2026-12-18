# procrustics

A standalone C++23 library for molecular geometry optimisation. It provides the
coordinate systems, optimisers, transition-state searches and finite-difference
surfaces a geometry optimisation needs, without depending on any
electronic-structure program: the caller supplies energies, gradients and
Hessians through one seam, and the library computes coordinates, steps and
records from them.

The library knows only the `procrustics::Surface` interface. A host program
adapts itself in a single thin class; the library never depends on it. Units
and layout are fixed at every entry point: Cartesian coordinates in Bohr,
energies in Hartree, gradients in Hartree/Bohr, Hessians in Hartree/Bohr²,
atom-major ordering (entry `3*i + d` is direction `d` of atom `i`), and the
caller's atom order is never permuted.

## What it provides

- **Internal coordinates** — redundant primitive internal coordinates (bonds
  from the covalent-radius rule, auxiliary inter-fragment bonds, valence angles
  with a smooth linear-bend pair above 175°, dihedrals), with the Wilson
  B matrix, the metric and the back-transformation; and
  translation–rotation internal coordinates (TRIC), which add per-fragment
  rigid-body coordinates on top of the valence primitives. The step coordinate
  system is `Coordinates::kTric` (default), `kRedundantInternal` or
  `kCartesian`, and `kCartesianLbfgs` selects the Cartesian L-BFGS path.
- **Geometry optimisation** — restricted-step rational function optimisation
  (RFO) with BFGS updates and trust-radius control; frozen atoms and distance,
  angle and dihedral constraints on the RFO paths; Cartesian L-BFGS
  (`kCartesianLbfgs`, the two-loop recursion with an Armijo line search, the
  Liu–Nocedal scaling and an optional Lindh preconditioner) with frozen atoms
  masked from the step; minima and first-order transition-state searches (the
  latter from a start Hessian with a negative eigenvalue, or a
  finite-difference Hessian built from the surface's gradients when none is
  supplied); named convergence profiles (loose, default, tight, very tight or
  custom) and a complete optimisation record (`OptimizationResult`) with
  per-step data, reasons and counters.
- **Finite-difference surfaces** — `FiniteDifferenceSurface` wraps a surface
  that answers energies and gradients and serves second derivatives by
  central differences of the gradient with a configurable step.

The current release covers coordinates and optimisation. Vibrational analysis
(frequencies, thermochemistry and vibrational perturbation theory) is not yet
part of this library.

## Build and test

Requirements: CMake 3.25 or newer and a C++23 compiler (MSVC, GCC, or Clang).
There are no dependencies beyond the standard library. The test suite fetches
GoogleTest 1.17.0 through CMake's FetchContent, so the first configure needs
network access.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Please run the suite in Debug as well before opening a pull request. With
Doxygen installed, `cmake --build build --target procrustics-docs` builds the
API reference and fails on any warning. The long gates (the SPC/Fw
water-cluster rows) are built with `-DPROCRUSTICS_LONG_TESTS=ON` and run in
the nightly workflow.

## Install and consume

```sh
cmake --install build --prefix <prefix>
```

A consumer then finds the package with `find_package(procrustics REQUIRED)`
and links `procrustics::procrustics`. The CMake package also works when the
tree is vendored with `add_subdirectory`; the test suite is off by default in
that case. `tools/consumer` is a worked example, built against an installed
prefix in CI.

## Contributing

See `CONTRIBUTING.md` for the ground rules (errors as values, implement from
the published algorithm, state the evidence, do not weaken a gate) and the
style rules.

## Licence

BSD-3-Clause — see `LICENSE`. The rotation oracle tables in the test suite are
generated with geomeTRIC — see `THIRD_PARTY_NOTICES.md`.
