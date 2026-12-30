# procrustics

A standalone C++23 library for working with molecular potential-energy
surfaces: geometry optimisation, transition-state searches, harmonic and
anharmonic vibrational analysis, thermochemistry and excited-state root
following. The library does not run electronic structure itself. You provide
energies, gradients and Hessians through one small interface,
`procrustics::Surface`, and every algorithm in the library works on top of it.

There are no dependencies beyond the standard library, and no knowledge of
basis sets, wavefunctions or SCF programs.

## What it offers

| Task | Header | Main entry points |
| --- | --- | --- |
| Internal coordinates and metrics | `procrustics/coordinates.hpp` | `InternalCoordinates`, `ComputeMetric` |
| Geometry optimisation and saddle searches | `procrustics/optimizer.hpp` | `Optimize`, `OptimizerOptions` |
| Constraints and point-group symmetry | `procrustics/optimizer.hpp` | `Constraint`, `SymmetryOperation` |
| Hessians from gradient finite differences | `procrustics/finite_difference.hpp` | `FiniteDifferenceSurface` |
| Harmonic analysis and force constants | `procrustics/harmonic.hpp` | `ComputeHarmonicData`, `ComputeCubicQuarticForceConstants` |
| Ideal-gas thermochemistry (RRHO) | `procrustics/thermochemistry.hpp` | `ComputeThermochemistry` |
| VPT2 and GVPT2 anharmonic corrections | `procrustics/vpt2.hpp` | `ComputeVpt2` |
| Excited-state root following | `procrustics/root_following.hpp` | `FollowRoot` |

Full API reference: <https://myamlak.github.io/procrustics/>.

## Requirements and build

You need CMake 3.25 or newer and a C++23 compiler: GCC 12+, Clang 16+ (or
Apple Clang 15+), or MSVC 19.33+ (Visual Studio 2022 17.3+).

```sh
git clone https://github.com/myamlak/procrustics.git
cd procrustics
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The test suite fetches GoogleTest 1.17.0 with CMake's FetchContent, so the
first configure needs network access. The long SPC/Fw water-cluster gates are
enabled with `-DPROCRUSTICS_LONG_TESTS=ON` and run nightly. With Doxygen
installed, `cmake --build build --target procrustics-docs` builds the API
reference and fails on any warning.

### Using it from CMake

Install the package and locate it with `find_package`:

```sh
cmake --install build --prefix <prefix>
```

```cmake
find_package(procrustics REQUIRED)
target_link_libraries(myapp PRIVATE procrustics::procrustics)
```

The target carries C++23 and its own include directory. The tree also works
when vendored with `add_subdirectory` or FetchContent; tests are off by default
in that case. `tools/consumer` is a complete worked example built against an
installed prefix in CI.

## Your first optimisation

Implement the `Surface` interface and call `Optimize`. This example minimises
a Morse diatomic; replace `MorseSurface` with an adapter around your own energy
and gradient code for real chemistry.

```cpp
#include "procrustics/optimizer.hpp"

#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

class MorseSurface final : public procrustics::Surface {
 public:
  procrustics::Status Evaluate(std::span<const double> coordinates,
                               procrustics::Request request,
                               procrustics::SurfacePoint& point,
                               std::string& message) override {
    point = procrustics::SurfacePoint{};
    message.clear();
    if (coordinates.size() != 6) {
      message = "this surface holds two atoms";
      return procrustics::Status::kInvalidArgument;
    }
    if (!procrustics::HasRequest(request, procrustics::Request::kEnergy)) {
      message = "this surface serves energies and gradients";
      return procrustics::Status::kUnsupported;
    }
    const double dx = coordinates[3] - coordinates[0];
    const double dy = coordinates[4] - coordinates[1];
    const double dz = coordinates[5] - coordinates[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    constexpr double kD = 0.5;   // dissociation energy, Hartree
    constexpr double kA = 1.0;   // width, Bohr^-1
    constexpr double kR0 = 1.4;  // equilibrium distance, Bohr
    const double decay = std::exp(-kA * (r - kR0));
    point.energy = kD * (1.0 - decay) * (1.0 - decay) - kD;
    point.fulfilled = procrustics::Request::kEnergy;
    point.converged = true;
    if (procrustics::HasRequest(request, procrustics::Request::kGradient)) {
      const double radial = 2.0 * kD * kA * decay * (1.0 - decay) / r;
      point.gradient = {-radial * dx, -radial * dy, -radial * dz,
                        radial * dx,  radial * dy,  radial * dz};
      point.fulfilled = point.fulfilled | procrustics::Request::kGradient;
    }
    return procrustics::Status::kOk;
  }
};

int main() {
  MorseSurface surface;
  const std::vector<double> start = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  const std::vector<int> atoms = {1, 1};
  procrustics::OptimizerOptions options;
  const procrustics::OptimizationResult result =
      procrustics::Optimize(surface, start, atoms, options);
  if (result.status != procrustics::Status::kOk) {
    std::printf("optimisation failed: %s\n", result.message.c_str());
    return 1;
  }
  const double dx = result.coordinates[3] - result.coordinates[0];
  const double dy = result.coordinates[4] - result.coordinates[1];
  const double dz = result.coordinates[5] - result.coordinates[2];
  const double bond = std::sqrt(dx * dx + dy * dy + dz * dz);
  std::printf("%s: energy %.10f Eh, bond %.10f Bohr, %zu steps\n",
              procrustics::StatusName(result.status), result.energy, bond,
              result.trajectory.size() - 1);
  return 0;
}
```

It prints:

```text
ok: energy -0.5000000000 Eh, bond 1.3999999981 Bohr, 6 steps
```

## The `Surface` interface

`procrustics::Surface` is the only thing the library knows about your
program. Each call receives a Cartesian geometry in Bohr, a `Request` mask and
a `SurfacePoint` to fill:

- `point.energy` is always set on success, in Hartree.
- `point.gradient` is filled when `Request::kGradient` was asked for and the
  surface produced it, in Hartree/Bohr.
- `point.hessian` is filled when `Request::kHessian` was asked for and the
  surface produced it, in Hartree/Bohr², row-major.
- `point.fulfilled` records what was actually produced; `point.converged`
  must be true for the numbers to be used.
- `message` carries the explanation for any non-`kOk` status.

A surface may keep a warm start or cache between calls, so `Evaluate` is not
`const`. Coordinates are atom-major: `coordinates[3*i + d]` is direction `d`
of atom `i`, and the library never reorders your atoms.

## Guides

A typical calculation runs in stages: optimise a geometry, obtain a Hessian
(analytic from your surface or built by `FiniteDifferenceSurface`), run
harmonic analysis, then optionally thermochemistry or semi-numerical force
constants and VPT2. Every entry point uses the same `Surface` and `Status`
conventions described above.

### Geometry optimisation

`Optimize` returns an `OptimizationResult` containing the final geometry,
energy, gradient, constraint forces, the full step trajectory and counters.

```cpp
procrustics::OptimizerOptions options;
// Defaults: TRIC coordinates, minimisation, tight profile, Lindh model Hessian.
const auto result = procrustics::Optimize(surface, start, atoms, options);
if (result.status != procrustics::Status::kOk) {
  // result.reason is the named failure; ReasonId(result.reason) is its stable id.
  std::printf("%s: %s\n", procrustics::ReasonId(result.reason),
              result.message.c_str());
}
```

Useful choices in `OptimizerOptions`:

- `coordinates`: `kTric` (default), `kRedundantInternal`, `kCartesian`, or
  `kCartesianLbfgs` for Cartesian L-BFGS.
- `profile`: `kLoose`, `kDefault`, `kTight` (default), `kVeryTight`, or
  `kCustom` with `custom` criteria filled in.
- `modelHessian`: `kLindh` (default) or `kUnit`; or supply an analytic
  `initialHessian`.
- `target = Target::kTransitionState` for a first-order saddle search. A
  transition-state search follows a negative mode from `initialHessian`, or
  builds a finite-difference Hessian from the surface's gradients if none is
  supplied.

### Constraints and symmetry

Constraints are available on the RFO minimisation paths
(`ConstraintKind::kFrozenAtom`, `kDistance`, `kAngle`, `kDihedral`):

```cpp
procrustics::Constraint bond;
bond.kind = procrustics::ConstraintKind::kDistance;
bond.atoms = {0, 1, 0, 0};
bond.target = 1.4;  // Bohr
options.constraints.push_back(bond);
```

Frozen atoms and geometric constraints are supported on RFO minimisations;
Cartesian L-BFGS supports frozen atoms only, and transition-state searches
refuse constraints. Symmetry operations go in `options.symmetry`
(`SymmetryOperation{rotation, permutation}`, where `rotation` is a row-major
3x3 matrix and `permutation` the atom map); the library checks closure
and invariance, projects gradients and steps, and records the result.

### Finite-difference Hessians

Wrap any surface that answers gradients in `FiniteDifferenceSurface` to get
central-difference Hessians:

```cpp
procrustics::FiniteDifferenceSurface fd(surface);  // default step 1e-3 Bohr
procrustics::SurfacePoint point;
std::string message;
const auto status = fd.Evaluate(
    coordinates,
    procrustics::Request::kEnergy | procrustics::Request::kGradient |
        procrustics::Request::kHessian,
    point, message);
```

A Hessian costs one centre evaluation plus two gradient evaluations per
Cartesian coordinate; `fd.InnerGradientCalls()` counts the inner surface's
gradient-producing evaluations (one per passed-through gradient request, one
centre plus 2x3N per Hessian). The Hessian is marked `HessianSource::kFiniteDifference`.

### Harmonic analysis and thermochemistry

`ComputeHarmonicData` takes a Cartesian Hessian and atomic masses (in u) and
returns frequencies, normal modes, principal moments and rotational
constants:

```cpp
procrustics::HarmonicData harmonic;
std::string message;
if (procrustics::ComputeHarmonicData(coordinates, masses, point.hessian,
                                     harmonic, message) !=
    procrustics::Status::kOk) {
  std::printf("harmonic analysis failed: %s\n", message.c_str());
}

procrustics::ThermochemistryOptions thermoOptions;
thermoOptions.temperature = 298.15;  // K; pressure defaults to 1 bar
const procrustics::ThermochemistryResult thermo =
    procrustics::ComputeThermochemistry(harmonic, point.energy, thermoOptions);
if (thermo.status == procrustics::Status::kOk) {
  std::printf("G = %.10f Eh, S = %.4f J/(mol K)\n",
              thermo.gibbsFreeEnergy, thermo.entropy);
}
```

`thermoOptions` also carries `symmetryNumber`, `electronicDegeneracy` and the
optional `quasiRrho` entropy treatment. An imaginary mode is refused with
`Reason::kThermoImaginaryMode`.

### Anharmonic constants, VPT2 and GVPT2

Second-order vibrational perturbation theory (VPT2) corrects harmonic
frequencies for anharmonicity; GVPT2 treats near-resonant states
variationally. The cubic and semi-diagonal quartic force constants come from
Hessians at small displacements along the normal modes:

```cpp
procrustics::CubicQuarticOptions fcOptions;
procrustics::CubicQuarticResult forceConstants;
if (procrustics::ComputeCubicQuarticForceConstants(
        fd, coordinates, harmonic, fcOptions, forceConstants, message) !=
    procrustics::Status::kOk) {
  std::printf("force constants failed: %s\n", message.c_str());
}

procrustics::Vpt2Options vpt2Options;
vpt2Options.variational = true;  // GVPT2; false gives deperturbed VPT2
const procrustics::Vpt2Result vpt2 =
    procrustics::ComputeVpt2(harmonic, forceConstants, vpt2Options);
```

`vpt2.fundamentals`, `vpt2.overtones`, `vpt2.combinations` and
`vpt2.resonances` carry the final values and detected resonances. Degenerate
frequencies are refused with `Reason::kVpt2DegenerateModes`; any imaginary or
non-positive harmonic frequency is refused with `Reason::kVpt2NotMinimum`.

### Excited-state root following

`FollowRoot` selects the candidate transition vector with the largest
normalised absolute overlap with the previous vector, independent of energy
order:

```cpp
const std::vector<double> previous = {/* N components */};
const std::vector<double> candidates = {/* 2 * N components, row-major */};
const std::size_t candidateCount = 2;
const procrustics::RootFollowingResult followed =
    procrustics::FollowRoot(previous, candidates, candidateCount, /*metric*/ {});
if (followed.status == procrustics::Status::kNotConverged &&
    followed.reason == procrustics::Reason::kRootLost) {
  // followed.overlaps and followed.selected describe the best candidate.
}
```

An empty metric means the identity; pass a symmetric row-major N×N metric to
use transition-vector weights. The default overlap threshold is 0.5 and can be
changed in `RootFollowingOptions::overlapThreshold`.

### Internal coordinates directly

Most users only choose `Coordinates` in `OptimizerOptions`. If you need the
coordinate layer itself, `procrustics/coordinates.hpp` exposes
`InternalCoordinates` (redundant or translation-rotation internal coordinates)
and `ComputeMetric`, including the Wilson B matrix, the metric, the
back-transformation and analytic second derivatives. The default TRIC
coordinates follow L.-P. Wang and C. Song, "Geometry optimization made simple
with translation and rotation coordinates", J. Chem. Phys. 144, 214108 (2016),
doi:10.1063/1.4952956.

## Units and conventions

| Quantity | Unit |
| --- | --- |
| Cartesian coordinates | Bohr, atom-major (`3*i + d`) |
| Energy | Hartree |
| Gradient | Hartree/Bohr |
| Hessian | Hartree/Bohr², row-major |
| Masses | u |
| Distances | Bohr |
| Angles | radians |
| Frequencies | cm⁻¹ (signed; negative means imaginary) |

Atom indices are zero-based positions in the caller's atom order.
`Constraint::atoms`, `OptimizerOptions::bonds` and
`SymmetryOperation::permutation` store them as 32-bit unsigned integers;
`Optimize`'s `atomicNumbers` holds one signed atomic number per atom, not an
index, and the internal coordinate records use `std::size_t` for the same
positions.

## Errors and results

The library never throws across its boundary. Allocation failures
(`std::bad_alloc` and `std::length_error`) are caught at every public entry
point and returned as `Status::kAllocationFailure` with an `"out of memory"`
message. Fallible calls return a `procrustics::Status` (`kOk`,
`kInvalidArgument`, `kNotConverged`, `kSurfaceFailed`, `kUnsupported`,
`kAllocationFailure`), or a result struct that carries one, and write a
human-readable explanation into `message`. Optimiser, thermochemistry, VPT2 and
root-following results also carry a `Reason`; `ReasonId(reason)` returns its
stable id and `StatusOf(reason)` its status class. The value-returning
coordinate convenience methods return an empty value on allocation failure;
their Status-carrying overloads report the condition and message.

## Scope

The library covers coordinates, optimisation, finite-difference surfaces,
harmonic analysis, semi-numerical cubic and quartic force constants, RRHO
thermochemistry, VPT2/GVPT2 and excited-state root following. Intrinsic
reaction-coordinate following is not included.

## Contributing and licence

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the build, style and test rules.
BSD-3-Clause — see [`LICENSE`](LICENSE). The rotation oracle tables in the test
suite are generated with geomeTRIC — see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
