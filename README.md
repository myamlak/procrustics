# procrustics

A standalone C++23 library for molecular geometry optimisation: internal
coordinates, restricted-step minimisation, Cartesian L-BFGS and first-order
saddle searches. It knows only one thing about the program that uses it: the
`procrustics::Surface` seam through which energies, gradients and Hessians
arrive at Cartesian geometries. There are no dependencies beyond the standard
library, and it deliberately does not know about basis sets, density matrices
or wavefunctions.

- **Internal coordinates** — redundant primitive internals: bonds from the
  covalent-radius rule plus auxiliary inter-fragment bonds, valence angles
  with a smooth linear-bend pair above 175°, and dihedrals.
  Translation-rotation internal coordinates (TRIC) add per-fragment rigid-body
  coordinates on top of the valence primitives. The builder takes an explicit
  bond list; the library exposes the Wilson B matrix, the metric, the
  back-transformation and analytic second derivatives for the initial-Hessian
  transform. The step coordinate system is `Coordinates::kTric` (the default),
  `kRedundantInternal`, `kCartesian` or `kCartesianLbfgs`.
- **Optimisation** — restricted-step rational function optimisation (RFO) with
  BFGS updates in TRIC, redundant internal or Cartesian coordinates; named
  convergence profiles (loose, default, tight, very tight or custom; tight is
  the default); Lindh or unit model Hessians (Lindh is the default); and an
  initial Cartesian Hessian on the RFO paths. Cartesian L-BFGS adds
  Liu–Nocedal scaling, an Armijo line search with cubic backtracking, frozen
  atoms masked from the step and an opt-in Lindh preconditioner. Minima and
  first-order transition states (`Target::kTransitionState`) are both served;
  a transition-state search follows a negative curvature from the start
  Hessian, or from a finite-difference Hessian built from the surface's
  gradients when none is supplied.
- **Constraints** — frozen atoms and distance, angle and dihedral constraints
  on the RFO minima. A dependent, infeasible or degenerate constraint set ends
  the run with a named reason; the result carries the constraint forces. A
  transition-state search refuses constraints, and L-BFGS serves frozen atoms
  only.
- **Symmetry** — caller-supplied point-group operations (a 3×3 rotation and an
  atom permutation each, the identity included). The library checks closure and
  the start geometry's invariance, projects gradients and Cartesian steps onto
  the invariant subspace, checks that the operations map frozen atoms and
  constraints onto themselves, and records the start displacement, the
  Euclidean norm of the gradient asymmetry, step corrections, group order and
  best-fit frame drift.
- **Finite-difference surfaces** — `FiniteDifferenceSurface` wraps a surface
  that answers energies and gradients and serves a Hessian by central
  differences of its gradients (step `1e-3` Bohr by default), marked with
  `HessianSource::kFiniteDifference` and counted in `InnerGradientCalls()`.
- **Harmonic analysis and anharmonic force constants** — `ComputeHarmonicData`
  mass-weights and projects a Cartesian Hessian, returning signed frequencies,
  normal modes, principal moments and rotational constants for bent, linear
  and monatomic species. `ComputeCubicQuarticForceConstants` differentiates
  surface Hessians along the normal modes for the cubic tensor and the
  semi-diagonal quartic force constants.
- **Thermochemistry** — `ComputeThermochemistry` evaluates RRHO partition
  functions for nonlinear, linear and monatomic species at 1 bar by default,
  with a caller-supplied symmetry number and electronic degeneracy, returning
  entropy, enthalpy, internal energy, Gibbs free energy and heat capacities.
  The entropic quasi-RRHO treatment of low-frequency modes is optional, and an
  imaginary mode is refused with a named reason.
- **Vibrational perturbation theory** — `ComputeVpt2` evaluates second-order
  vibrational perturbation theory (VPT2) from the harmonic data and cubic and
  semi-diagonal quartic force constants: the anharmonicity matrix and constant
  term, deperturbed fundamentals, overtones and binary combinations, and the
  anharmonic zero-point energy, with equilibrium Coriolis coupling about the
  principal axes. Fermi type 1 and type 2 resonances are tested with Martin's
  window and K criterion and removed from the sums. Turning the variational
  switch on diagonalises the detected Fermi and Darling-Dennison 1-1 and 2-2
  resonances in polyads (GVPT2). Thresholds are recorded in the result,
  linear-rotor Watson handling is explicit, and degenerate frequencies are
  refused with a named reason.
- **Excited-state root following** — `FollowRoot` tracks a state across
  geometries by the maximum normalized absolute overlap of its transition
  vector under a caller-supplied metric, selecting the candidate regardless of
  energy order. It returns every overlap and the selected candidate, and
  reports a lost root, whose best overlap is below the threshold, with a named
  reason.

**Full API documentation: <https://myamlak.github.io/procrustics/>**

## Quick start

```sh
git clone https://github.com/myamlak/procrustics.git
cd procrustics
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Requirements: CMake 3.25 or newer and a C++23 compiler (MSVC, GCC or Clang).
The test suite fetches GoogleTest 1.17.0 through CMake's FetchContent, so the
first configure needs network access. With Doxygen installed,
`cmake --build build --target procrustics-docs` builds the API reference and
fails on any warning. The long gates (the SPC/Fw water-cluster rows) are built
with `-DPROCRUSTICS_LONG_TESTS=ON` and run in the nightly workflow.

## Using the library

Implement the surface seam, then call `Optimize`. This example minimises a
Morse diatomic; the surface answers energy and gradient, and the library
supplies the coordinates, model Hessian and step control.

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

Coordinates are Cartesian in Bohr, atom-major (entry `3*i + d` is direction
`d` of atom `i`), and the caller's atom order is never permuted. Energies are
in Hartree, gradients in Hartree/Bohr, Hessians in Hartree/Bohr², distances
in Bohr and angles in radians.

The result carries `status`, `reason`, `message`, the final `coordinates`,
`energy` and `gradient`, `constraintForces`, the full `trajectory` of
`StepRecord` entries, the directional test, `notes` counters and the
`surfaceCalls` count. Every `Reason` has a stable id from `ReasonId()`.

## Consuming it from CMake

Install the package and use `find_package`:

```sh
cmake --install build --prefix <prefix>
```

```cmake
find_package(procrustics REQUIRED)
target_link_libraries(myapp PRIVATE procrustics::procrustics)
```

The target requires C++23 and carries its own include directory. The tree also
works when vendored with `add_subdirectory` or FetchContent; the test suite is
off by default in that case. `tools/consumer` is a worked example, built
against an installed prefix in CI.

## Current scope

This release covers coordinates, optimisation, finite-difference surfaces,
harmonic analysis, semi-numerical cubic and quartic force constants, RRHO
thermochemistry, vibrational perturbation theory (VPT2 and GVPT2) and
excited-state root following. Intrinsic reaction coordinate following is not
part of this release.

## Migrating from 0.14.0

Version 0.15.0 adds `procrustics/root_following.hpp` (`FollowRoot`,
`RootFollowingOptions`, `RootFollowingResult`) and appends `Reason::kRootLost`
(value 20, id `procrustics.v1.root.lost`, status `kNotConverged`), so
`kReasonTableVersion` becomes 4. Existing enum values and signatures are
unchanged.

## Migrating from 0.13.0

Version 0.14.0 adds `procrustics/vpt2.hpp`: `ComputeVpt2`, `Vpt2Options`,
`Vpt2Result`, `Vpt2Resonance` and `Vpt2ResonanceKind`. `HarmonicData` gains
`principalAxes`, the orthonormal principal-axis rows (inserted before
`rotationalConstants`), and `CubicQuarticResult` gains `quarticSemiDiagonal`,
the full semi-diagonal quartic tensor Phi_a b c c (appended; `ComputeVpt2`
requires it). Two reasons are appended to `Reason`: `kVpt2NotMinimum` (value
18, id `procrustics.v1.vpt2.not-minimum`, status `kInvalidArgument`) and
`kVpt2DegenerateModes` (value 19, id `procrustics.v1.vpt2.degenerate-modes`,
status `kUnsupported`); `kReasonTableVersion` becomes 3. Existing enum values
and signatures are unchanged, but positional aggregate initialisation of
`HarmonicData` or `CubicQuarticResult` needs updating.

## Migrating from 0.12.0

Version 0.13.0 adds two headers, `procrustics/harmonic.hpp` and
`procrustics/thermochemistry.hpp`. A new reason is appended to `Reason` as
`kThermoImaginaryMode` (value 17, id `procrustics.v1.thermo.imaginary-mode`,
status `kInvalidArgument`), and `kReasonTableVersion` becomes 2. Existing
enum values and signatures are unchanged.

## Migrating from 0.11.0

Version 0.12.0 adds the symmetry seam: `SymmetryOperation`,
`OptimizerOptions::symmetry` and `OptimizerOptions::symmetryTolerance`, and the
result fields `symmetryStartDisplacement`, `symmetryStartGradientAsymmetry`,
`symmetryMaxStepCorrection`, `symmetryGroupOrder`, `symmetryClosed`,
`finalRotationAngle` and `finalTranslation`. New fields are inserted mid-struct
in `OptimizerOptions`, so positional aggregate initialisation needs updating.

## Migrating from 0.10.0

Version 0.11.0 reworks the internal-coordinate metric algebra and makes these
incompatible changes:

- `InternalMetric::generalisedInverse` is removed; the generalised inverse is
  never stored. Use `InternalCoordinates::ApplyGeneralisedInverse` for its
  action, `ToInternalGradient` for `G^- B g`, or `ComputeMetric` to build the
  metric quantities from a Wilson B matrix.
- `BackTransformReport::iterations` now counts fresh metric evaluations, not
  loop iterations; `innerIterations`, `refactors` and `nearCut` are added.
- New public fields are inserted mid-struct in `BackTransformReport` and
  `StepRecord`; positional aggregate initialisation needs updating.
- Metrics choose the `C = B^T B` route automatically when the primitive count
  exceeds 3N, with the `G = B B^T` route otherwise; `MetricRoute` selects or
  reports the route, and `InternalMetric::nearCut` and
  `StepRecord::metricNearCut` flag a near-cut rank.
- `ToDelocalisedGradient`, the seven-argument `BackTransform` returning the
  trial metric, `ReferenceGeneration`, and the optimizer step fields
  `backTransformInnerIterations`, `backTransformRefactors`, `metricBuilds`,
  `metricRoute`, `metricNearCut` and `algebraSeconds` are added.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the ground rules (errors as
values, implement from the published algorithm, state the evidence, do not
weaken a gate) and the style rules.

## Licence

BSD-3-Clause — see [`LICENSE`](LICENSE). The rotation oracle tables in the
test suite are generated with geomeTRIC — see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
