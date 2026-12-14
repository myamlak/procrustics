# procrustics

A standalone C++23 library for molecular geometry optimisation and vibrational
analysis: redundant internal and translation–rotation–internal coordinates,
minimisers and transition-state searches, finite-difference surfaces,
thermochemistry and vibrational perturbation theory.

The library is independent of any electronic-structure program. Every
algorithm works over one seam, `procrustics::Surface`: a caller supplies
energies, gradients and Hessians at Cartesian geometries, and the library
computes coordinates, steps, modes and constants from them. A host program
adapts itself in a single thin class; the library never depends on it.

Units and layout are fixed at every entry point: Cartesian coordinates in
Bohr, energies in Hartree, atom-major ordering (entry 3*i + d is direction d
of atom i), and the caller's atom order is never permuted.

## Build and test

Requirements: CMake 3.25 or newer and a C++23 compiler (MSVC, GCC, or
Clang). No dependencies beyond the standard library. The test suite fetches
GoogleTest 1.17.0 through CMake's FetchContent, so the first configure needs
network access.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Please run the suite in Debug as well before opening a pull request, and
build the API reference with `cmake --build build --target procrustics-docs`
(the Doxygen gate fails on any warning). The long gates (the SPC/Fw
water-cluster rows) are built with `-DPROCRUSTICS_LONG_TESTS=ON` and run in
the nightly workflow.

## Install and consume

```sh
cmake --install build --prefix <prefix>
```

A consumer then finds the package with `find_package(procrustics 0.1
REQUIRED)` and links `procrustics::procrustics`. The CMake package also works
when the tree is vendored with `add_subdirectory`; the test suite is off by
default in that case. `tools/consumer` is a worked example, built against an
installed prefix in CI.

## Scope

Version 0.1 is the interface and package bootstrap: the error-as-value status
type and the surface seam. Coordinates, minimisers, thermochemistry,
finite-difference surfaces, transition-state searches and the VPT2 engine
follow before the releases the host program consumes.

## Licence

BSD-3-Clause — see [LICENSE](LICENSE). The rotation oracle tables in the test
suite are generated with geomeTRIC — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
