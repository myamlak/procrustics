# Contributing to procrustics

Thanks for considering a contribution. Read this whole file before opening a
pull request — a few of the rules here are unusual, and they exist because
this library is a numerical artifact whose numbers are its contract.

## What this project is

A standalone C++23 library for molecular geometry optimisation: internal
coordinates, restricted-step and L-BFGS minimisation, constraints,
transition-state searches and finite-difference surfaces. It knows only one
thing about the program that uses it: the `procrustics::Surface` seam through
which energies, gradients and Hessians arrive at Cartesian geometries. It has
no dependencies beyond the standard library, and it deliberately does not know
about basis sets, density matrices, wavefunctions or self-consistent fields.

## Ground rules

1. **Errors are values.** No function throws across the library boundary.
   Fallible entry points return a `procrustics::Status` and write an
   explanation into the caller-supplied message. A surface translates its own
   error codes at its own boundary.
2. **Implement from the published algorithm.** A new method lands with the
   citation of the paper it implements (in the code comment and in the pull
   request), not with a description invented along the way. A paper's
   equations are re-derived and checked, never transcribed unread.
3. **State your evidence.** Every pull request says, in numbers, what was
   measured and what verified the change: a finite-difference agreement, an
   oracle's known value, an iteration count, a tolerance that now holds. An
   addition with no stated evidence will be asked for one.
4. **Do not weaken a test or a gate.** The Doxygen gate, the value tests and
   the oracles are the reasons the numbers can be trusted. If a change makes
   one go red, the change is the suspect — not the check.
5. **One feature pull request at a time**, plus one maintenance change that
   moves no number and no public signature. A version bump accompanies each
   feature pull request.
6. **Releases are annotated, immutable tags.** A published tag is never
   moved. The version identifier lives in `CMakeLists.txt` and the
   `Doxyfile`, and CI checks that the two agree.
7. **Small, reviewable changes.** One logical change per pull request.

## Build and test

Requirements: CMake 3.25 or newer, and a C++23 compiler (MSVC, GCC, or Clang).
No vcpkg, no submodules. The test suite fetches GoogleTest 1.17.0 through
CMake's FetchContent, so the first configure needs network access.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Please run the suite in Debug as well before opening a pull request.

The long gates (the SPC/Fw water-cluster rows) are not part of the default
suite: configure with `-DPROCRUSTICS_LONG_TESTS=ON` to build them, and the
nightly workflow runs them.

## Style rules

- **Units and layout are part of the interface.** Cartesian coordinates in
  Bohr, energies in Hartree, gradients in Hartree/Bohr, Hessians in
  Hartree/Bohr^2, atom-major (entry 3*i + d is direction d of atom i). A
  change to a unit or an ordering is an incompatible change, not a pull
  request.
- **Naming:** PascalCase types and functions, camelCase variables,
  `_camelCase` private members, kPascalCase constants and enums, short
  lowercase namespaces. No snake_case anywhere.
- **Formatting:** [.clang-format](.clang-format) is not advisory. Run
  clang-format on your changes; do not edit the config to suit a change.
- **Headers:** `#pragma once`; Doxygen `///` on every public declaration, with
  `\param` and `\returns`, and an `\ingroup` naming the documented group it
  belongs to. The Doxygen build gates on warnings (see below).
- **Errors:** no exceptions in the library. Fallible construction and
  evaluation return `procrustics::Status`; consumers translate the values at
  their own boundary.
- **Raw arrays:** coordinate and tensor data cross the interface as
  `std::span`; dense matrices are flat `std::vector<double>` with a stated
  row-major shape; raw arrays only where an ABI mandates them.
- **Comments:** brief, self-contained, why-focused. Cite published work by its
  citation, never an internal document.

## Tests

- Every new method lands with an oracle test against a model surface whose
  answer is known in closed form, and with a finite-difference check where a
  derivative is exercised.
- Numerical expectations belong in the test with the reasoning that produced
  them, not as a magic constant.
- The model-surface oracles (Rosenbrock, Müller–Brown, Lennard-Jones
  clusters, a Morse triatomic, a quadratic saddle and a separable Morse sum)
  are the suite's reference mathematics; a change to one is a change to every
  gate that uses it and needs its own evidence.

## The Doxygen gate

`cmake --build build --target procrustics-docs` builds the API reference and
fails on any Doxygen warning. What it catches is a misspelled or missing
`\param`, an undocumented struct member, and an undocumented class or enum.
What it does **not** catch is a public function with no doc comment and no
`\ingroup` — such a function belongs to no documented group, so there is
nothing to warn about. Put every public entry in a documented group and the
gap closes.

## What never goes in

- References to the development repository this code was cut from or to any
  other private repository: internal paths, decision numbers, stage or track
  names, person-specific notes.
- Attribution to a tool, assistant or workflow in a commit message or a pull
  request.
- Vendored code, or third-party code without its licence recorded.

## License

BSD-3-Clause — see [LICENSE](LICENSE). By contributing, you agree your
contribution is licensed under the same terms.

## Versioning

The project follows Semantic Versioning; the version identifier lives in
`CMakeLists.txt` and the `Doxyfile`, and is checked for agreement in CI.

- **MAJOR** — an incompatible public API change (removal, rename, signature,
  layout, namespace), a changed unit or domain, or a change to the stability
  promise below.
- **MINOR** — an incompatible change while the major version is 0, or
  additive public API. A 0.x minor bump is the migration point: consumers
  adapt, the release note says how.
- **PATCH** — no intended public-API or numerical change.

Within a minor version, public function signatures, units, and layout are
stable. Exact bitwise output is **not** promised across releases: it depends
on the compiler, the flags, and the build configuration. Pin the release tag
if you need reproducibility.

## Getting help

Open an issue for questions, bug reports, or proposals to extend the
interface. The maintainer reviews and merges every change to `main`.
