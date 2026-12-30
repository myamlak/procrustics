# procrustics {#mainpage}

A standalone C++23 library for working with molecular potential-energy
surfaces: geometry optimisation, transition-state searches, harmonic and
anharmonic vibrational analysis, thermochemistry and excited-state root
following. It does not run electronic structure itself: you adapt your energy,
gradient and Hessian code to one small interface, `procrustics::Surface`, and
the library works on top of it. There are no dependencies beyond the standard
library, and no knowledge of basis sets, wavefunctions or SCF programs.

## Getting started

Requirements: CMake 3.25 or newer and a C++23 compiler: GCC 12+, Clang 16+
(or Apple Clang 15+), or MSVC 19.33+ (Visual Studio 2022 17.3+).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Install and consume with CMake:

```sh
cmake --install build --prefix <prefix>
```

```cmake
find_package(procrustics REQUIRED)
target_link_libraries(myapp PRIVATE procrustics::procrustics)
```

The README has a full first-optimisation walkthrough and worked guide snippets;
this page summarises the modules and the conventions they share.

## The Surface interface

Implement `procrustics::Surface::Evaluate(coordinates, request, point, message)`.
The geometry is 3N Cartesian coordinates in Bohr, atom-major. `request` is a
mask of `Request::kEnergy`, `kGradient` and `kHessian`; fill `point.energy`,
`point.gradient`, `point.hessian` and `point.fulfilled` for what you produced,
set `point.converged`, and return a `Status`. A surface may keep a warm start
between calls, so `Evaluate` is not `const`. The library never reorders atoms.

```cpp
procrustics::OptimizerOptions options;
const procrustics::OptimizationResult result =
    procrustics::Optimize(surface, start, atoms, options);
if (result.status != procrustics::Status::kOk) {
  // result.reason, result.message
}
```

## Modules

@ref procrustics-core — status, request masks and the `Surface` interface.

@ref procrustics-coordinates — redundant and translation-rotation internal
coordinates (the default TRIC set follows L.-P. Wang and C. Song, J. Chem.
Phys. 144, 214108 (2016), doi:10.1063/1.4952956), the Wilson B matrix, the
metric, the back-transformation and analytic second derivatives.

@ref procrustics-optimizer — `Optimize`: RFO minimisation and transition-state
searches in TRIC, redundant-internal or Cartesian coordinates, Cartesian
L-BFGS, convergence profiles, constraints, symmetry projection, finite-
difference Hessians and result records.

@ref procrustics-vibrations — harmonic analysis, principal moments and
rotational constants, semi-numerical cubic and quartic force constants, and
VPT2/GVPT2.

@ref procrustics-thermochemistry — RRHO partition functions, entropy,
enthalpy, internal and Gibbs energies, heat capacities and optional quasi-RRHO
vibrational entropy.

@ref procrustics-root-following — maximum-overlap tracking of an excited-state
transition vector across geometries, with a named lost-root reason.

## Conventions

Cartesian coordinates are in Bohr, atom-major: entry `3*i + d` is direction
`d` of atom `i`. Energies are in Hartree, gradients in Hartree/Bohr, Hessians
in Hartree/Bohr² (row-major), masses in u, distances in Bohr, angles in radians
and frequencies in cm⁻¹.

Errors are values: no function throws across the library boundary. Allocation
failures are caught at every public entry point and reported as
`Status::kAllocationFailure`. Fallible calls return a `Status`, or a result
struct that carries one, and write an explanation into the caller's message;
result objects also carry a `Reason`, with a stable id from `ReasonId()`.

## API groups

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

## Scope

The library covers coordinates, optimisation, finite-difference surfaces,
harmonic analysis, semi-numerical cubic and quartic force constants, ideal-gas
thermochemistry and VPT2/GVPT2 anharmonic corrections, and excited-state root
following. Intrinsic reaction-coordinate following is not included.
