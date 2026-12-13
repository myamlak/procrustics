#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

/// \file
/// Geometry optimisation: the minimiser, its convergence profiles and its
/// result records.
/// \ingroup procrustics-optimizer

namespace procrustics {

/// The coordinate system the minimiser steps in.
/// \ingroup procrustics-optimizer
enum class CoordinateSystem : std::uint8_t {
  /// Cartesian steps with the rigid-body motions projected out.
  kCartesian = 0,
  /// Delocalised redundant internal coordinates (the design's default for
  /// molecules).
  kRedundantInternal = 1,
  /// Translation-rotation internal coordinates; not served yet.
  kTric = 2,
};

/// What the optimiser is looking for.
/// \ingroup procrustics-optimizer
enum class Target : std::uint8_t {
  /// A minimum: every curvature positive.
  kMinimum = 0,
  /// A first-order saddle: one curvature negative, the rest positive. The
  /// search needs a start Hessian with a negative eigenvalue to follow; when
  /// the caller supplies none, a finite-difference Hessian is built from the
  /// surface's gradients.
  kTransitionState = 1,
};

/// A convergence profile: the bars that end an optimisation.
///
/// Forces are measured on the rigid-body-projected Cartesian gradient, steps
/// on the Cartesian step, so the same bars judge every coordinate system.
/// A point whose largest force is a hundred times below its bar ends the run
/// even when the step and energy tests have not passed, so a converged
/// optimisation does not take an extra step because the last one was large.
/// \ingroup procrustics-optimizer
struct OptimizationProfile {
  /// Largest component of the projected Cartesian gradient, Eh/Bohr.
  double maxForce = 0.0;
  /// Root-mean-square of the projected Cartesian gradient, Eh/Bohr.
  double rmsForce = 0.0;
  /// Largest Cartesian step component, Bohr.
  double maxStep = 0.0;
  /// Root-mean-square Cartesian step, Bohr.
  double rmsStep = 0.0;
  /// Absolute energy change of the last step, Hartree.
  double energyChange = 0.0;
};

/// The normal profile: Gaussian's `Tight` bars. The middle of the three
/// profiles the consumer offers (loose, normal, tight); not the library's
/// default, which is the tight profile.
/// \returns The normal profile.
/// \ingroup procrustics-optimizer
OptimizationProfile NormalProfile() noexcept;

/// The tight profile: Gaussian's `VeryTight` bars. The library's default
/// (OptimizerOptions::profile), because an optimisation is nearly always
/// followed by a frequency run and the harmonic projection needs a
/// stationary point.
/// \returns The tight profile.
/// \ingroup procrustics-optimizer
OptimizationProfile TightProfile() noexcept;

/// Why an optimisation ended without converging.
/// \ingroup procrustics-optimizer
enum class FailureReason : std::uint8_t {
  /// Converged; no failure.
  kNone = 0,
  /// The iteration budget was spent.
  kStepLimit,
  /// The trust radius reached its floor with a surface whose gradient a
  /// finite-difference check finds consistent: the model cannot proceed.
  kTrustCollapse,
  /// The step kept failing near the floor and a central difference of the
  /// energy along the step disagrees with the gradient: the surface is the
  /// problem, not the model.
  kSurfaceGradientInconsistent,
  /// The surface refused to converge at the geometries the optimiser needed.
  kSurfaceNotConverged,
  /// The surface failed outright.
  kSurfaceFailed,
  /// The surface did not produce the gradient the optimiser asked for.
  kUnsupportedRequest,
  /// The start point cannot support the requested search: a transition-state
  /// search needs a negative curvature to follow, and this start has none.
  kInvalidStart,
  /// A step's eigen-decomposition did not converge on finite inputs: the QL
  /// iteration spent its budget, which finite data cannot do without an
  /// overflow, so this is the library's own numerical failure.
  kEigenFailure,
};

/// One row per point the optimiser evaluated and stepped from.
///
/// A row carries the point's energy and convergence measurements and the step
/// taken from it. A rejected attempt has no row of its own: the rejection is
/// marked on the row it started from (rejected true), with the trial's
/// predicted and actual energy changes, and the retry continues from that same
/// point at a smaller trust radius. The back-transformation fields say how the
/// step was realised in Cartesian coordinates.
/// \ingroup procrustics-optimizer
struct OptimizationStep {
  /// Energy at the point, Hartree.
  double energy = 0.0;
  /// Largest projected Cartesian gradient component, Eh/Bohr.
  double maxForce = 0.0;
  /// Root-mean-square projected Cartesian gradient, Eh/Bohr.
  double rmsForce = 0.0;
  /// Largest Cartesian step component of the last accepted step, Bohr.
  double maxStep = 0.0;
  /// Root-mean-square Cartesian step of the last accepted step, Bohr.
  double rmsStep = 0.0;
  /// The trust radius at the point, in the step coordinate's norm.
  double trustRadius = 0.0;
  /// The energy change the model predicted for the step taken from this
  /// point, Hartree.
  double predictedChange = 0.0;
  /// The energy change the step taken from this point produced, Hartree; on a
  /// rejected attempt, the trial's change.
  double actualChange = 0.0;
  /// Whether the step taken from this point was rejected and retaken at a
  /// smaller trust radius; predictedChange and actualChange then describe the
  /// rejected trial.
  bool rejected = false;
  /// Whether the Hessian update was skipped (the curvature pair failed the
  /// positivity test).
  bool updateSkipped = false;
  /// Internal steps: the back-transformation's iterations.
  std::size_t backTransformIterations = 0;
  /// Internal steps: the projected residual the back-transformation reached.
  double backTransformResidual = 0.0;
  /// Internal steps: whether the back-transformation fell back to its first
  /// order step.
  bool backTransformFallback = false;
  /// The surface's own identifier for the point, copied from the evaluation.
  std::uint64_t fingerprint = 0;
  /// Where the Hessian used at this point came from.
  HessianSource hessianSource = HessianSource::kModel;
  /// Negative eigenvalues of the model Hessian in the step basis.
  std::size_t negativeEigenvalues = 0;
  /// Transition-state searches: the ascending-eigenvalue index of the mode
  /// the step climbed; unused for minimisation.
  std::size_t followedMode = 0;
};

/// The outcome of one optimisation. A failure is a value with a reason and a
/// message, not an exception: the history is the diagnosis.
/// \ingroup procrustics-optimizer
struct OptimizationResult {
  /// Status::kOk when converged; kNotConverged (step limit, trust collapse)
  /// or kSurfaceFailed (the surface's own failure) otherwise; kInvalidArgument
  /// and kUnsupported for a refused call.
  Status status = Status::kOk;
  /// The failure reason; kNone when converged.
  FailureReason reason = FailureReason::kNone;
  /// A human-readable explanation on a non-ok status.
  std::string message;
  /// The final coordinates, in the caller's atom order.
  std::vector<double> coordinates;
  /// Energy at the final point, Hartree.
  double energy = 0.0;
  /// Every step the optimiser took, accepted and rejected, in order.
  std::vector<OptimizationStep> trajectory;
  /// The counted cost: every Surface::Evaluate call on the caller's surface.
  /// A transition-state search that differentiates its own start Hessian
  /// calls the surface far more often than it steps, and those inner
  /// gradient evaluations are part of the count.
  std::size_t surfaceCalls = 0;
};

/// What the minimiser may be told to do.
/// \ingroup procrustics-optimizer
struct OptimizerOptions {
  /// The coordinate system to step in.
  CoordinateSystem coordinates = CoordinateSystem::kRedundantInternal;
  /// The stationary point to find.
  Target target = Target::kMinimum;
  /// The convergence bars.
  OptimizationProfile profile = TightProfile();
  /// The iteration budget.
  std::size_t maxIterations = 200;
  /// The initial trust radius, in the step coordinate's norm.
  double trustRadius = 0.3;
  /// An initial Cartesian Hessian, 3N x 3N row-major in Eh/Bohr^2; empty
  /// means the internal model Hessian (or the identity in Cartesian steps).
  std::vector<double> initialHessian;
};

/// Minimises a surface from a start geometry.
///
/// Restricted-step rational function optimisation (RFO) with BFGS updates in
/// delocalised redundant internal coordinates by default, and the same step
/// with the rigid-body motions projected out in Cartesian coordinates. The
/// convergence test is on the projected Cartesian gradient and the Cartesian
/// step, so the result is coordinate-system independent.
///
/// \param surface What answers energies and gradients. It is evaluated at the
/// start and once per trial step; a trial whose computation did not converge
/// is rejected, the trust radius shrinks, and the retry is recorded, until
/// the retry floor is reached.
/// \param start The start geometry, 3N Cartesian coordinates in Bohr, in the
/// caller's atom order.
/// \param atomicNumbers One atomic number per atom, at least one.
/// \param options The step controls.
/// \returns The result: the status, the reason, the final geometry, the
/// energy and the full trajectory.
/// \ingroup procrustics-optimizer
OptimizationResult Optimize(Surface& surface, std::span<const double> start,
                            std::span<const int> atomicNumbers, const OptimizerOptions& options);

}  // namespace procrustics
