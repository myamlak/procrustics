#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "procrustics/coordinates.hpp"
#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

/// \file
/// Geometry optimisation: the public vocabulary of v1 - coordinates, profiles,
/// invariance, reasons and records - and the entry point.
/// \ingroup procrustics-optimizer

namespace procrustics {

/// The coordinate system the optimiser steps in.
/// \ingroup procrustics-optimizer
enum class Coordinates : std::uint8_t {
  /// Translation-rotation internal coordinates, the default: per-fragment
  /// rigid-body coordinates on top of the valence primitives.
  kTric = 0,
  /// Delocalised redundant internal coordinates with inter-fragment bonds:
  /// kept as the control arm and for continuity.
  kRedundantInternal = 1,
  /// Cartesian steps with the rigid-body motions projected out.
  kCartesian = 2,
  /// Cartesian L-BFGS: the two-loop recursion with the Liu-Nocedal scaling,
  /// an Armijo line search with cubic backtracking, and frozen atoms masked.
  kCartesianLbfgs = 3,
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

/// A convergence profile name. The bars themselves are CriteriaFor's.
/// \ingroup procrustics-optimizer
enum class Profile : std::uint8_t {
  kLoose = 0, ///< Gaussian's loose set; its |dE| bar is 2.5e-5 (Gaussian's set has none).
  kDefault = 1, ///< The Gaussian-default bars.
  kTight = 2, ///< The library's default: an optimisation is nearly always followed by a frequency run.
  kVeryTight = 3, ///< The tightest of the named sets.
  kCustom = 4, ///< Read from OptimizerOptions::custom; never valid as a bare name.
};

/// A convergence profile: the bars that end an optimisation.
///
/// Forces are measured on the rigid-body-projected Cartesian gradient, steps
/// on the Cartesian step, so the same bars judge every coordinate system.
/// A point whose largest force is a hundred times below its bar ends the run
/// even when the step and energy tests have not passed, so a converged
/// optimisation does not take an extra step because the last one was large.
/// \ingroup procrustics-optimizer
struct Criteria {
  double maxForce = 0.0; ///< Largest component of the projected Cartesian gradient, Eh/Bohr.
  double rmsForce = 0.0; ///< Root-mean-square of the projected Cartesian gradient, Eh/Bohr.
  double maxStep = 0.0; ///< Largest Cartesian step component, Bohr.
  double rmsStep = 0.0; ///< Root-mean-square Cartesian step, Bohr.
  double energyChange = 0.0; ///< Absolute energy change of the last step, Hartree.
};

/// The bars of a named profile, in Eh/Bohr, Bohr and Eh.
///
/// | Profile | max F | RMS F | max step | RMS step | abs dE |
/// | --- | --- | --- | --- | --- | --- |
/// | kLoose | 2.5e-3 | 1.7e-3 | 1.0e-2 | 6.7e-3 | 2.5e-5 |
/// | kDefault | 4.5e-4 | 3.0e-4 | 1.8e-3 | 1.2e-3 | 1e-6 |
/// | kTight | 1.5e-5 | 1.0e-5 | 6.0e-5 | 4.0e-5 | 1e-8 |
/// | kVeryTight | 2.0e-6 | 1.0e-6 | 6.0e-6 | 4.0e-6 | 1e-10 |
///
/// \param profile The profile; kCustom returns zero bars, because the caller's
/// bars live in OptimizerOptions::custom and never in a name.
/// \returns The bars.
/// \ingroup procrustics-optimizer
Criteria CriteriaFor(Profile profile) noexcept;

/// Whether the surface is invariant under rigid-body motions.
/// \ingroup procrustics-optimizer
enum class Invariance : std::uint8_t {
  /// The energy and gradients are unchanged by translation and rotation (a
  /// molecule in free space): the projection is applied.
  kRigidBody = 0,
  /// The surface is not invariant (a model function of the coordinates as
  /// given): the projection is not applied, which only Cartesian steps allow.
  kNone = 1,
};

/// Which model Hessian a minimisation starts from.
/// \ingroup procrustics-optimizer
enum class ModelHessianKind : std::uint8_t {
  kLindh = 0, ///< The Lindh 1995 model rows over the primitive set; in
              ///< Cartesian steps the Cartesian-primitive constant, 0.05.
  kUnit = 1, ///< The kind-free model: bond 0.5, angle and linear bend 0.2,
             ///< dihedral 0.1, Cartesian and rigid-body coordinates 1.0.
};

/// Which preconditioner the L-BFGS path applies to its directions.
/// \ingroup procrustics-optimizer
enum class LbfgsPreconditioner : std::uint8_t {
  /// The identity with the Liu-Nocedal scaling, the default.
  kNone = 0,
  /// The Lindh Cartesian model Hessian plus 1e-4 I, opt-in: measured slower
  /// than the identity on water clusters.
  kLindh = 1,
};

/// The kinds of constraint a caller can impose.
/// \ingroup procrustics-optimizer
enum class ConstraintKind : std::uint8_t {
  /// A frozen atom: its three Cartesian coordinates stay at the start values.
  kFrozenAtom = 0,
  /// A distance between two atoms, in Bohr.
  kDistance = 1,
  /// An angle over three atoms (the second is the centre), in radians.
  kAngle = 2,
  /// A dihedral over four atoms, in radians.
  kDihedral = 3,
};

/// One constraint: a frozen atom or a geometric target.
/// \ingroup procrustics-optimizer
struct Constraint {
  /// What kind of constraint this is.
  ConstraintKind kind = ConstraintKind::kDistance;
  /// The atoms it involves: one for kFrozenAtom, two, three or four by kind.
  std::array<std::uint32_t, 4> atoms{};
  /// The target, in Bohr or radians; ignored for kFrozenAtom, whose target is
  /// the start position.
  double target = 0.0;
};

/// One caller-supplied symmetry operation.
///
/// The caller supplies the operations of the full point group, the identity
/// included; the library never finds a group, an axis or a permutation. The
/// rotation is row-major 3x3, proper or improper, about the origin; the
/// permutation has one entry per atom and is fixed by the convention
/// R x_i = x_{permutation[i]} at the symmetric geometry.
/// \ingroup procrustics-optimizer
struct SymmetryOperation {
  /// The 3x3 matrix, row-major.
  std::array<double, 9> rotation{};
  /// Atom permutation: R x_i = x_{permutation[i]} at the symmetric geometry.
  std::vector<std::uint32_t> permutation;
};

/// The failure reason: the coarse Status class, a Reason and a stable id.
///
/// Values are never renumbered or reused; new ones are appended. The id is
/// `procrustics.v\<major>.\<area>.\<name>` and is never renamed within a major
/// version. kReasonTableVersion pins the table: a change fails the table test
/// unless the version is bumped in the same change.
/// \ingroup procrustics-optimizer
enum class Reason : std::uint16_t {
  kNone = 0, ///< Converged; no failure.
  kStepLimit = 1, ///< The iteration budget was spent.
  kTrustCollapse = 2, ///< Three consecutive rejected steps that reached the trust radius,
                      ///< with the radius at its floor and a consistent gradient.
  kGradientInconsistent = 3, ///< The gradient disagrees with a central difference of the energy.
  kSurfaceNotConverged = 4, ///< The surface did not converge at successive trial points.
  kSurfaceError = 5, ///< The surface failed, or did not produce what it promised.
  kStartNotConverged = 6, ///< The surface did not converge at the start geometry.
  kConstraintDependent = 7, ///< The constraint set is linearly dependent.
  kConstraintInfeasible = 8, ///< The constraints cannot be met from this geometry.
  kConstraintDegenerate = 9, ///< A constraint is undefined at this geometry.
  kSymmetryInconsistent = 10, ///< The caller's operations and the geometry disagree.
  kNonInvariantInternals = 11, ///< Internal coordinates were asked for on a non-invariant surface.
  kTransitionStateUnsupported = 12, ///< Reserved for numbering stability; never emitted
                                    ///< (the transition-state search is served).
  kConstraintsUnsupported = 13, ///< Constraints were passed to a path that does not serve them.
  kInvalidInput = 14, ///< Sizes, atoms or options are inconsistent.
  kInvalidStart = 15, ///< The start point cannot support the search (no curvature to follow).
  kEigenFailure = 16, ///< A step's eigen-decomposition did not converge on finite inputs.
  kThermoImaginaryMode = 17, ///< Thermochemistry was asked for a geometry with an imaginary mode.
  kVpt2NotMinimum = 18, ///< VPT2 was asked for a geometry with an imaginary mode.
  kVpt2DegenerateModes = 19, ///< VPT2 was asked for degenerate vibrational modes.
  kRootLost = 20, ///< Root following found no candidate above the overlap threshold.
};

/// The stable id of a reason: procrustics.v1.\<area>.\<name>, or an empty string
/// for kNone.
/// \param reason The reason.
/// \returns The id; never null.
/// \ingroup procrustics-optimizer
[[nodiscard]] const char* ReasonId(Reason reason) noexcept;

/// The table version the ids belong to.
/// \ingroup procrustics-optimizer
inline constexpr std::uint32_t kReasonTableVersion = 4;

/// The Status class a reason reports.
/// \param reason The reason.
/// \returns The coarse status.
/// \ingroup procrustics-optimizer
[[nodiscard]] Status StatusOf(Reason reason) noexcept;

/// The two-energy directional check's numbers, filled on the failure path.
/// \ingroup procrustics-optimizer
struct DirectionalTest {
  double analytic = 0.0; ///< g . p, Eh/Bohr.
  double centralDifference = 0.0; ///< The central difference of the energy along p, Eh/Bohr.
  double step = 1e-3; ///< The displacement of the deciding stencil, Bohr: 1e-3, or 1e-4
                      ///< when the coarser stencil's truncation was too large to judge.
  bool consistent = false; ///< Whether the two agree; true also when the surface could not
                           ///< answer the diagnostic energy evaluations (the numbers stay zero).
};

/// Non-fatal events counted in the record; never a Reason. Counters a release
/// does not yet drive stay zero.
/// \ingroup procrustics-optimizer
struct Notes {
  std::uint32_t backTransformFallbacks = 0; ///< Steps that fell back to first order.
  std::uint32_t rejectedSteps = 0; ///< Trial points rejected by the ratio test.
  std::uint32_t skippedUpdates = 0; ///< Hessian updates skipped by the curvature test.
  std::uint32_t gradientOnlySteps = 0; ///< Steps judged below the energy-noise floor.
  std::uint32_t hessianRefusals = 0; ///< Hessian requests the surface refused by name.
  std::uint32_t coordinateRebuilds = 0; ///< Coordinate-set rebuilds.
  std::uint32_t symmetryCorrectionsAbove1e6 = 0; ///< Steps a symmetry projection moved above 1e-6.
};

/// One row per point the optimiser evaluated and stepped from.
///
/// A row carries the point's energy and convergence measurements and the step
/// taken from it. On the RFO paths a rejected attempt has no row of its own:
/// the rejection is marked on the row it started from (rejected true), with
/// the trial's predicted and actual energy changes, and the retry continues
/// from that same point at a smaller trust radius. On the L-BFGS path each
/// trial point of the line search that fails the Armijo test is a row of its
/// own with rejected true and the trial point's energy, and the predicted
/// field is the linear model decrease at that trial. The back-transformation
/// fields say how the step was realised in Cartesian coordinates.
/// \ingroup procrustics-optimizer
struct StepRecord {
  double energy = 0.0; ///< Energy at the point, Hartree.
  double maxForce = 0.0; ///< Largest projected Cartesian gradient component, Eh/Bohr.
  double rmsForce = 0.0; ///< Root-mean-square projected Cartesian gradient, Eh/Bohr.
  double maxStep = 0.0; ///< Largest Cartesian step component of the last accepted step, Bohr.
  double rmsStep = 0.0; ///< Root-mean-square Cartesian step of the last accepted step, Bohr.
  double trustRadius = 0.0; ///< The trust radius at the point, in the step coordinate's norm.
  double predicted = 0.0; ///< The energy change the model predicted for the step, Hartree.
  double actual = 0.0; ///< The energy change the step produced, Hartree; on a rejected
                        ///< attempt, the trial's change.
  double constraintResidual = 0.0; ///< The largest constraint residual; 0 without constraints.
  double symmetryCorrection = 0.0; ///< The largest correction the symmetry projection made to
                                   ///< the step from this point, Bohr.
  bool rejected = false; ///< The step taken from this point was rejected and retaken.
  bool updateSkipped = false; ///< The Hessian update was skipped (the curvature pair failed).
  bool gradientOnly = false; ///< The ratio test was skipped below the energy-noise floor.
  bool backTransformFallback = false; ///< The back-transformation fell back to first order.
  /// Fresh metric evaluations the back-transformation made (its refactor and
  /// acceptance checks).
  std::uint32_t backTransformIterations = 0;
  /// Frozen-metric moves inside the back-transformation.
  std::uint32_t backTransformInnerIterations = 0;
  /// Fresh metric rebuilds inside the back-transformation beyond the deciding
  /// check (iterations - 1).
  std::uint32_t backTransformRefactors = 0;
  double backTransformResidual = 0.0; ///< The projected residual the back-transformation reached.
  /// Metric eigen-decompositions charged to this step: the loop head when it
  /// missed the cache plus the back-transformation's fresh evaluations.
  std::uint32_t metricBuilds = 0;
  /// Which algebra the step's metric used; kAuto where no metric is involved.
  MetricRoute metricRoute = MetricRoute::kAuto;
  /// True when the loop-head metric or any metric the back-transformation
  /// evaluated had an eigenvalue within (1 +/- 1e-6) of the rank cut.
  bool metricNearCut = false;
  /// Wall time spent in the step's internal-coordinate algebra: metric builds,
  /// the delocalised Hessian product and the back-transformation.
  double algebraSeconds = 0.0;
  std::uint32_t rank = 0; ///< The step basis's rank, where a metric defines one.
  std::uint64_t fingerprint = 0; ///< The surface's own identifier for the point.
  HessianSource hessianSource = HessianSource::kModel; ///< Where the Hessian used here came from.
  std::size_t negativeEigenvalues = 0; ///< Negative eigenvalues of the model Hessian.
  std::size_t followedMode = 0; ///< Transition-state searches: the mode the step climbed.
};

/// The outcome of one optimisation. A failure is a value with a reason and a
/// message, not an exception: the history is the diagnosis.
/// \ingroup procrustics-optimizer
struct OptimizationResult {
  Status status = Status::kOk; ///< The coarse class; StatusOf(reason) when a reason is set.
  Reason reason = Reason::kNone; ///< Why the run ended; kNone when converged.
  std::string message; ///< A human-readable explanation on a non-ok status.
  std::vector<double> coordinates; ///< The final coordinates, in the caller's atom order.
  double energy = 0.0; ///< Energy at the final point, Hartree.
  std::vector<double> gradient; ///< The gradient at the final point, where the surface gave one.
  /// The Lagrange multiplier of each scalar constraint equation,
  /// lambda = (A A^T)^-1 A g: three per frozen atom (x, y, z) and one per
  /// distance, angle or dihedral, in the order of the constraints and their
  /// atoms. Empty without constraints.
  std::vector<double> constraintForces;
  std::vector<StepRecord> trajectory; ///< Every step, accepted and rejected, in order.
  DirectionalTest directional; ///< Filled on the failure path only.
  Notes notes; ///< The non-fatal event counters.
  /// The counted cost: every Surface::Evaluate call on the caller's surface.
  std::size_t surfaceCalls = 0;
  /// Largest coordinate move of the start symmetrisation, Bohr; 0 without
  /// symmetry operations.
  double symmetryStartDisplacement = 0.0;
  /// Euclidean norm of g - P g at the start gradient, where P is the symmetry
  /// projector; 0 without symmetry operations.
  double symmetryStartGradientAsymmetry = 0.0;
  /// Largest correction the step projections made over the run, Bohr; 0
  /// without symmetry operations.
  double symmetryMaxStepCorrection = 0.0;
  /// The number of symmetry operations supplied; 0 without symmetry.
  std::size_t symmetryGroupOrder = 0;
  /// Whether the supplied operations closed under composition; true without
  /// symmetry or when they close.
  bool symmetryClosed = true;
  /// The angle in radians of the best-fit proper rotation of the final
  /// geometry onto the start geometry (unweighted Kabsch).
  double finalRotationAngle = 0.0;
  /// The translation, Bohr, of the best-fit rigid motion R x + t of the final
  /// geometry onto the start geometry (unweighted Kabsch); empty when there is
  /// no geometry to compare.
  std::vector<double> finalTranslation;
};

/// What the minimiser may be told to do.
/// \ingroup procrustics-optimizer
struct OptimizerOptions {
  /// The coordinate system to step in.
  Coordinates coordinates = Coordinates::kTric;
  /// The stationary point to find.
  Target target = Target::kMinimum;
  /// The convergence profile; kCustom reads custom.
  Profile profile = Profile::kTight;
  /// The bars read when profile is kCustom.
  Criteria custom{};
  /// Whether the surface is invariant under rigid-body motions.
  Invariance invariance = Invariance::kRigidBody;
  /// Which model Hessian an RFO minimisation starts from when the caller
  /// supplies none; the L-BFGS path starts from the scaled identity or its
  /// preconditioner instead.
  ModelHessianKind modelHessian = ModelHessianKind::kLindh;
  /// An initial Cartesian Hessian, 3N x 3N row-major in Eh/Bohr^2, for the
  /// RFO paths; the L-BFGS path refuses one with Reason::kInvalidInput. Empty
  /// means the model Hessian: kLindh gives the Lindh rows in internal
  /// coordinates and 0.05 I in Cartesian steps, kUnit the kind-free model
  /// (the identity in Cartesian steps).
  std::vector<double> initialHessian;
  /// Explicit bond list for the internal coordinate sets, as (atom, atom)
  /// pairs; empty means the covalent-radius rule. With a bond list and an
  /// empty atomic-number list (a surface with no elements), the unit model
  /// Hessian is used.
  std::vector<std::array<std::uint32_t, 2>> bonds;
  /// The constraints, served on the RFO paths: frozen atoms, distances,
  /// angles and dihedrals. The L-BFGS path serves frozen atoms only, by
  /// masking the gradient and the step; a geometric constraint there, and any
  /// constraint on a transition-state search, is refused with
  /// Reason::kConstraintsUnsupported.
  std::vector<Constraint> constraints;
  /// The caller's symmetry operations, the identity included; empty means no
  /// symmetry. The library checks closure and the start's invariance, projects
  /// every gradient and every Cartesian step onto the invariant subspace, and
  /// checks that the operations map frozen atoms to frozen atoms and each
  /// constraint to a constraint of the same kind and target. The same seam is
  /// applied on the L-BFGS path.
  std::vector<SymmetryOperation> symmetry;
  /// The largest move of a start geometry under the symmetry projection before
  /// the run is refused with Reason::kSymmetryInconsistent, in Bohr.
  double symmetryTolerance = 0.1;
  /// The preconditioner of the L-BFGS path; unused elsewhere.
  LbfgsPreconditioner lbfgsPreconditioner = LbfgsPreconditioner::kNone;
  /// The iteration budget.
  std::size_t maxIterations = 200;
  /// The initial trust radius, in the step coordinate's norm; RFO paths only.
  double trustRadius = 0.3;
  /// The largest trust radius the rules may grow to.
  double maxTrustRadius = 1.0;
  /// The smallest trust radius the rules may shrink to.
  double minTrustRadius = 1e-3;
  /// The largest constraint residual, Bohr or radian, a converged run
  /// accepts; RFO paths only.
  double constraintTolerance = 1e-8;
  /// The relative energy-noise floor: below energyNoise * max(1, |E|) of
  /// predicted change, the ratio test is skipped (a gradient-only step).
  double energyNoise = 1e-12;
  /// L-BFGS's memory; read only when the coordinates ask for it.
  std::size_t lbfgsMemory = 20;
};

/// Minimises a surface from a start geometry.
///
/// Restricted-step rational function optimisation (RFO) with BFGS updates in
/// delocalised redundant internal coordinates by default, and the same step
/// with the rigid-body motions projected out in Cartesian coordinates. On
/// request, Cartesian L-BFGS runs instead: the two-loop recursion with memory
/// m, the Liu-Nocedal scaling and an Armijo line search with cubic
/// backtracking. The convergence test is on the projected Cartesian gradient
/// and the Cartesian step, so the result is coordinate-system independent.
///
/// A ratio-test rejection counts towards Reason::kTrustCollapse only when the
/// step reached the trust radius: a radius the step does not touch cannot be
/// the reason the step failed. Three consecutive such rejections with the
/// radius at its floor end the run in that reason; a rejection of a step
/// inside the radius restarts the count.
///
/// Constraints are served on the RFO minima. A constraint whose coordinate
/// the set lacks is appended to it, the step is taken in the subspace that
/// moves no constraint to first order after a capped correction step towards
/// the constraint manifold, frozen atoms are snapped to their start positions,
/// and convergence requires the gradient projected off the constraint Jacobian
/// rows and the rigid-body modes to meet the profile together with the largest
/// constraint residual within constraintTolerance. A dependent constraint set
/// is refused at entry with Reason::kConstraintDependent, including a
/// geometric constraint whose atoms are all frozen (its row is a combination
/// of the frozen Cartesian rows); a dihedral constraint at a linear angle is
/// refused with Reason::kConstraintDegenerate at entry, and a trial geometry
/// that would carry it there ends the run in the same reason. A singular Gram
/// matrix during the run above a 1e-6 residual, or a residual that stalls, is
/// reported as Reason::kConstraintInfeasible.
///
/// Symmetry operations are checked for closure and a valid permutation at
/// entry; the start geometry is symmetrised and refused with
/// Reason::kSymmetryInconsistent when the symmetrisation moves it by more than
/// symmetryTolerance, the frozen and constraint sets must map onto themselves
/// under every operation, and the start gradient asymmetry ||g - P g|| is
/// refused in the same reason above 1e-6 of the gradient norm plus 1e-10.
/// Every gradient and every Cartesian step is projected onto the invariant
/// subspace; the start displacement, the Euclidean norm of the start gradient
/// asymmetry, the largest step correction, the group order, the closure flag
/// and the best-fit rigid motion of the final geometry relative to the start
/// are recorded.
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
