#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "procrustics/status.hpp"

/// \file
/// Redundant primitive internal coordinates: construction, values, the Wilson
/// B matrix, the metric and the back-transformation.
/// \ingroup procrustics-coordinates

namespace procrustics {

/// The kinds of primitive internal coordinate.
///
/// The set follows H. Peng, G. Ayala, B. Schlegel and M. Frisch, J. Comput.
/// Chem. 17, 49 (1996) and V. Bakken and T. Helgaker, J. Chem. Phys. 117,
/// 9160 (2002): every bond the
/// covalent-radius rule recognises, one auxiliary bond between each pair of
/// fragments, every valence angle (with a pair of smooth linear-bend
/// coordinates replacing an angle above 175 degrees), and every dihedral about
/// a bond. Out-of-plane coordinates are not built; the dihedrals already span
/// planar centres in the redundant set.
/// \ingroup procrustics-coordinates
enum class PrimitiveKind : std::uint8_t {
  /// A bond length, in Bohr.
  kBond = 0,
  /// An auxiliary bond length connecting two fragments, in Bohr.
  kInterFragmentBond,
  /// A valence angle, in radians.
  kAngle,
  /// The first component of a linear-bend pair, e_1 . (u + v).
  kLinearBendX,
  /// The second component of a linear-bend pair, e_2 . (u + v).
  kLinearBendY,
  /// A dihedral angle, in radians, wrapped into (-pi, pi].
  kDihedral,
  /// One Cartesian component of a one-atom fragment.
  kCartesian,
  /// One component of a fragment's centroid (a translation).
  kTranslation,
  /// One component of a fragment's rotation vector (the exponential map of the
  /// best-fit quaternion, scaled by the fragment's RMS radius).
  kRotation,
  /// One of the two axis components of a linear fragment.
  kLinearRotation,
};

/// One primitive internal coordinate.
/// \ingroup procrustics-coordinates
struct Primitive {
  /// The kind of coordinate.
  PrimitiveKind kind = PrimitiveKind::kBond;
  /// The atoms it involves; unused trailing entries are zero. A bond uses
  /// two, an angle and a linear bend three (i-j-k with j the centre), a
  /// dihedral four. A Cartesian component stores the component then the atom
  /// in entries 0 and 1; a translation or rotation stores the component in
  /// entry 0 (its fragment atoms live beside the primitive); a linear axis
  /// coordinate stores the component then the two end atoms.
  std::array<std::size_t, 4> atoms{};
  /// For a linear bend, the fixed perpendicular direction e the component
  /// projects onto; zero for every other kind. For a linear-fragment axis
  /// coordinate, the fixed perpendicular the axis is projected on.
  std::array<double, 3> reference{};
  /// The scale of a Cartesian, translation, rotation or axis coordinate:
  /// 1 for the first two, the fragment's RMS radius for the last two, which
  /// turns radians into Bohr. 1 for every valence kind.
  double weight = 1.0;
};

/// A primitive the coordinate set must contain.
///
/// The constrained optimiser passes its constrained coordinates here. A bond,
/// angle or dihedral is matched to an existing primitive of the same value
/// (the atom order reversed counts as the same) and reused; a Cartesian
/// component (kCartesian, direction 0..2 in entry 0 and the atom in entry 1)
/// is matched to an existing Cartesian primitive. A primitive with no match is
/// appended to the set.
/// \ingroup procrustics-coordinates
struct RequiredPrimitive {
  /// The kind to make sure the set has.
  PrimitiveKind kind = PrimitiveKind::kBond;
  /// The atoms, as a Primitive stores them: two for a bond, three for an
  /// angle, four for a dihedral; for kCartesian the direction in entry 0 and
  /// the atom in entry 1.
  std::array<std::size_t, 4> atoms{};
};

/// What kind of primitive set to build, and the connectivity it uses.
/// \ingroup procrustics-coordinates
struct CoordinateOptions {
  /// True for the translation-rotation internal coordinates: per-fragment
  /// rigid-body coordinates on top of the valence primitives, and no
  /// inter-fragment bonds.
  bool tric = false;
  /// An explicit bond list, as (atom, atom) pairs; empty means the
  /// covalent-radius rule.
  std::span<const std::array<std::uint32_t, 2>> bonds{};
  /// True to build the Cartesian primitive set: the three Cartesian
  /// components of every atom and nothing else. The constrained optimiser
  /// uses it for Cartesian runs with constraints, appending the constraint
  /// primitives through required. tric and bonds are then not read.
  bool cartesian = false;
  /// Primitives the set must contain in addition to its own; see
  /// RequiredPrimitive.
  std::span<const RequiredPrimitive> required{};
};

/// How a back-transformation ended.
/// \ingroup procrustics-coordinates
enum class BackTransformOutcome : std::uint8_t {
  /// A fresh projected residual reached below 1e-10.
  kConverged = 0,
  /// No fresh point reached 1e-10, but the best candidate (the start
  /// geometry or a fresh-evaluated iterate) had projected residual below
  /// 1e-6; the returned geometry is that best candidate.
  kAcceptedAboveTolerance = 1,
  /// No candidate reached 1e-6; the first-order step was returned instead.
  kFirstOrderFallback = 2,
};

/// What one back-transformation did.
/// \ingroup procrustics-coordinates
struct BackTransformReport {
  /// Fresh metric evaluations made during the iteration (the refactor checks
  /// and the accepting check).
  std::size_t iterations = 0;
  /// Frozen-metric moves taken between the fresh evaluations.
  std::size_t innerIterations = 0;
  /// Fresh metric evaluations that did not accept the point: the rebuilds
  /// that continued the iteration.
  std::size_t refactors = 0;
  /// The projected residual ||B B^T G^- (q_target - q(x))||, the quantity the
  /// iteration drives below its tolerance. The raw residual is generally
  /// non-zero in a redundant set and is recorded only.
  double projectedResidual = 0.0;
  /// The raw residual ||q(x) - q_target|| at the returned geometry.
  double rawResidual = 0.0;
  /// How the iteration ended; agrees with fellBackToFirstOrder and the
  /// residuals above.
  BackTransformOutcome outcome = BackTransformOutcome::kConverged;
  /// True when outcome is kFirstOrderFallback: the first-order step was taken
  /// instead of a converged or accepted point; treat it as approximate.
  bool fellBackToFirstOrder = false;
  /// True when the start metric or any fresh metric inside the iteration had
  /// an eigenvalue within (1 +/- 1e-6) of the rank cut.
  bool nearCut = false;
};

/// Which algebra computes a metric.
/// \ingroup procrustics-coordinates
enum class MetricRoute : std::uint8_t {
  /// Chosen by the primitive count: C when nPrim > 3N, G otherwise.
  kAuto = 0,
  /// The direct G = B B^T route (the smaller matrix when nPrim <= 3N).
  kG = 1,
  /// The C = B^T B route (the smaller matrix when nPrim > 3N): the active
  /// eigenvalues and eigenvectors are C's, the delocalised basis is
  /// reconstructed as B V Lambda^-1/2 and re-orthonormalised by CholeskyQR.
  kC = 2,
};

/// The metric quantities of one geometry.
///
/// Matrices are flat and row-major: wilsonB is nPrim x 3N, cartesianBasis is
/// 3N x activeCount (V: the active eigenvectors of C = B^T B),
/// eigenvalues holds the active Lambda and delocalised is nPrim x activeCount
/// (U: an orthonormal basis of the range of B, Baker 1996's delocalised
/// basis). The generalised inverse is never stored; its action is
/// ApplyGeneralisedInverse's.
/// \ingroup procrustics-coordinates
struct InternalMetric {
  /// The Wilson B matrix, nPrim x 3N, row-major.
  std::vector<double> wilsonB;
  /// The active eigenvectors V of C = B^T B, 3N x activeCount, row-major;
  /// column k belongs to eigenvalues[k] and the columns are orthonormal.
  std::vector<double> cartesianBasis;
  /// The active eigenvalues Lambda of C = B^T B (equivalently of G = B B^T),
  /// ascending, all above the 1e-8 relative cut.
  std::vector<double> eigenvalues;
  /// The delocalised basis U (Baker 1996), nPrim x activeCount, row-major,
  /// orthonormal to roundoff.
  std::vector<double> delocalised;
  /// The number of columns of delocalised: the rank of G under its relative
  /// eigenvalue cut.
  std::size_t activeCount = 0;
  /// The route that produced the metric: kG or kC.
  MetricRoute route = MetricRoute::kAuto;
  /// True when an eigenvalue sits within (1 +/- 1e-6) of the cut: the rank
  /// is not determined there.
  bool nearCut = false;
};

/// Computes the metric quantities of a Wilson B matrix.
///
/// The route is the one Metric uses: kAuto picks kC when nPrim > 3N and kG
/// otherwise. On the kC route the delocalised basis is reconstructed from the
/// C eigenvectors and re-orthonormalised by CholeskyQR; on kG it is
/// orthonormal already. The generalised inverse is not formed.
///
/// \param wilsonB The Wilson B matrix, nPrim x cartesianCount, row-major.
/// \param cartesianCount 3N, the number of columns of B.
/// \param metric Receives the metric quantities on success.
/// \param message Receives an explanation on a non-ok status.
/// \param route Which algebra to use.
/// \returns Status::kOk; Status::kNotConverged when the eigen-decomposition
/// does not converge or the C route's Cholesky factorisation or
/// orthonormalisation of the delocalised basis fails; Status::kInvalidArgument
/// for a zero Cartesian dimension, a size that is not a multiple of it, or a
/// non-finite matrix; Status::kAllocationFailure on an allocation failure.
/// \ingroup procrustics-coordinates
Status ComputeMetric(std::span<const double> wilsonB, std::size_t cartesianCount,
                     InternalMetric& metric, std::string& message,
                     MetricRoute route = MetricRoute::kAuto);

/// Redundant primitive internal coordinates for one connectivity.
///
/// The primitive set is built once from a start geometry and should be
/// rebuilt when a bond forms or breaks. Every value, derivative and metric is
/// evaluated at the geometry the caller passes.
///
/// Coordinates are Cartesian, in Bohr, atom-major: entry 3*i + d is direction
/// d of atom i, and the caller's atom order is preserved everywhere.
/// \ingroup procrustics-coordinates
class InternalCoordinates {
 public:
  /// Builds the primitive set and connectivity for one geometry.
  ///
  /// The connectivity rule is the family's: atoms i and j are bonded when
  /// their distance is at most the sum of their single-bond covalent radii
  /// plus 0.3 Angstrom. Disconnected fragments are joined by the closest pair
  /// of atoms between them, repeated until the graph is connected; those
  /// auxiliary bonds are marked PrimitiveKind::kInterFragmentBond.
  ///
  /// \param atomicNumbers One atomic number per atom, at least one.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param coordinatesOut Receives the primitive set on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk on success; Status::kInvalidArgument when the sizes
  /// disagree or an atom coincides with another; Status::kUnsupported when an
  /// element has no covalent radius in the library's table.
  static Status Create(std::span<const int> atomicNumbers, std::span<const double> coordinates,
                       InternalCoordinates& coordinatesOut, std::string& message);

  /// Builds the primitive set with the given options: the redundant set, or
  /// the translation-rotation set, and an explicit bond list when supplied.
  ///
  /// \param atomicNumbers One atomic number per atom, at least one.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param options The set to build and its connectivity.
  /// \param coordinatesOut Receives the primitive set on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns As the four-argument overload. A TRIC set with a rotation
  /// primitive stores the fragment's reference geometry, which
  /// RefreshReferences moves to the current geometry.
  static Status Create(std::span<const int> atomicNumbers, std::span<const double> coordinates,
                       const CoordinateOptions& options, InternalCoordinates& coordinatesOut,
                       std::string& message);

  /// Moves every rotation primitive's reference geometry to the current one.
  ///
  /// The exponential map is smooth near identity, so the optimiser resets the
  /// reference at the start of every step; the coordinate is then well defined
  /// throughout the step that uses it. Because the reference moves with every
  /// accepted geometry, the chart changes from step to step: a curvature pair
  /// is formed in the chart of the step that produced it, and the updated
  /// Hessian carries over to the next chart by that approximation. Each call
  /// bumps ReferenceGeneration. The void overload reports no failure and
  /// leaves the references unchanged on allocation failure; use the
  /// Status-returning overload when the failure must be observed.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  void RefreshReferences(std::span<const double> coordinates);

  /// Moves every rotation primitive's reference geometry to the current one,
  /// reporting allocation failure.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk, or Status::kAllocationFailure without changing the
  /// references or bumping the generation.
  Status RefreshReferences(std::span<const double> coordinates, std::string& message);

  /// A counter that changes whenever the rotation references change: bumped
  /// by RefreshReferences and by Create. A cached metric is valid only while
  /// the generation matches.
  /// \returns The current generation.
  std::uint64_t ReferenceGeneration() const noexcept;

  /// The fragment atoms of a rigid-body primitive (translation or rotation),
  /// in caller order; empty for every other kind.
  /// \param primitive The primitive index.
  /// \returns The atom list.
  std::span<const std::size_t> RigidAtoms(std::size_t primitive) const noexcept;

  /// Whether the set's linear classification no longer describes the
  /// geometry: an angle that was linear at build has dropped below 174
  /// degrees, or one that was bent has risen above 176. The caller rebuilds
  /// the set (and its Hessian) when this fires.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \returns Whether a rebuild is due.
  bool NeedsRebuild(std::span<const double> coordinates) const;

  /// A primitive's analytic second Cartesian derivatives at a geometry: the
  /// 3N x 3N matrix of d2q_r / dx_ia dx_jb, row-major over the caller's
  /// atom-major order.
  ///
  /// Every kind is carried: a valence kind evaluates its value expression in
  /// second-order dual numbers, a rotation differentiates the 4x4 Coutsias
  /// eigenproblem to second order, a linear axis coordinate has its closed
  /// form, and the Cartesian and translation coordinates are linear, so their
  /// second derivative is zero. The matrix feeds the K term of the
  /// initial-Hessian transform. A rotation primitive returns zero when the
  /// 4x4 eigenproblem fails; in practice that takes a non-finite geometry,
  /// which the solvers refuse beforehand.
  ///
  /// The geometry is validated before evaluation: the primitive index must
  /// name a primitive in the set, coordinates must be finite with length 3N,
  /// and a primitive whose defining atoms coincide (distance at most 1e-12
  /// Bohr), an angle with |sin(angle)| at most 1e-8, a dihedral with a
  /// collinear flank (projected length at most 1e-8 Bohr), or a linear axis
  /// of length at most 1e-12 Bohr has a singular second derivative and is
  /// refused with Status::kInvalidArgument.
  /// \param primitive The primitive index.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param second Receives the 3N x 3N matrix on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk, Status::kInvalidArgument for an out-of-range
  /// primitive, a mismatched or non-finite geometry, or a singular geometry,
  /// or Status::kAllocationFailure.
  Status SecondDerivative(std::size_t primitive, std::span<const double> coordinates,
                          std::vector<double>& second, std::string& message) const;

  /// The convenience overload of SecondDerivative; returns an empty vector on
  /// failure (a singular geometry, an out-of-range primitive or an allocation
  /// failure). Use the Status overload for the explanation.
  /// \param primitive The primitive index.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \returns The 3N x 3N matrix, or an empty vector on failure.
  std::vector<double> SecondDerivative(std::size_t primitive,
                                       std::span<const double> coordinates) const;

  /// The number of atoms.
  /// \returns The atom count the coordinates were built for.
  std::size_t AtomCount() const noexcept;

  /// The number of primitive coordinates.
  /// \returns The size of the primitive set.
  std::size_t PrimitiveCount() const noexcept;

  /// The primitive set.
  /// \returns A view of the primitives, in construction order.
  std::span<const Primitive> Primitives() const noexcept;

  /// The primitive values at one geometry.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param values Receives the value of every primitive, in primitive order.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk or Status::kAllocationFailure.
  Status Values(std::span<const double> coordinates, std::vector<double>& values,
                std::string& message) const;

  /// The convenience overload of Values; returns an empty vector on
  /// allocation failure.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \returns The value of every primitive, in primitive order.
  std::vector<double> Values(std::span<const double> coordinates) const;

  /// The difference to - from, with dihedral differences wrapped into
  /// (-pi, pi].
  /// \param to The later values.
  /// \param from The earlier values.
  /// \param difference Receives the wrapped difference vector.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk or Status::kAllocationFailure.
  Status Difference(std::span<const double> to, std::span<const double> from,
                    std::vector<double>& difference, std::string& message) const;

  /// The convenience overload of Difference; returns an empty vector on
  /// allocation failure.
  /// \param to The later values.
  /// \param from The earlier values.
  /// \returns The wrapped difference vector.
  std::vector<double> Difference(std::span<const double> to,
                                 std::span<const double> from) const;

  /// The metric quantities at one geometry.
  ///
  /// A non-finite geometry is refused rather than propagated into the
  /// eigen-decomposition, and a finite geometry whose metric defeats the
  /// eigensolver's iteration budget is a numerical breakdown reported as
  /// such. The route is chosen by the primitive count unless one is given.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param metric Receives the Wilson B matrix and the metric quantities on
  /// success.
  /// \param message Receives an explanation on a non-ok status.
  /// \param route Which algebra to use; kAuto picks C when nPrim > 3N.
  /// \returns Status::kOk; Status::kInvalidArgument when a coordinate is not
  /// finite; Status::kNotConverged when the metric's eigen-decomposition does
  /// not converge or the C route's Cholesky factorisation or orthonormalisation
  /// fails; Status::kAllocationFailure on an allocation failure.
  Status Metric(std::span<const double> coordinates, InternalMetric& metric,
                std::string& message, MetricRoute route = MetricRoute::kAuto) const;

  /// The internal gradient g_q = G^- B g_x = B (C^+ g_x), in factored form.
  /// \param metric The metric at the same geometry.
  /// \param cartesianGradient The Cartesian gradient, 3N values.
  /// \param internalGradient Receives the nPrim values in primitive space.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk or Status::kAllocationFailure.
  Status ToInternalGradient(const InternalMetric& metric,
                            std::span<const double> cartesianGradient,
                            std::vector<double>& internalGradient, std::string& message) const;

  /// The convenience overload of ToInternalGradient; returns an empty vector
  /// on allocation failure.
  /// \param metric The metric at the same geometry.
  /// \param cartesianGradient The Cartesian gradient, 3N values.
  /// \returns The internal gradient, nPrim values (in primitive space).
  std::vector<double> ToInternalGradient(const InternalMetric& metric,
                                         std::span<const double> cartesianGradient) const;

  /// The internal gradient in the delocalised basis, g_d = U^T g_q with the
  /// stored basis U (the C route's re-orthonormalised basis, not the raw
  /// B V Lambda^-1/2 reconstruction).
  /// \param metric The metric at the same geometry.
  /// \param cartesianGradient The Cartesian gradient, 3N values.
  /// \param gradient Receives the activeCount values.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk or Status::kAllocationFailure.
  Status ToDelocalisedGradient(const InternalMetric& metric,
                               std::span<const double> cartesianGradient,
                               std::vector<double>& gradient, std::string& message) const;

  /// The convenience overload of ToDelocalisedGradient; returns an empty
  /// vector on allocation failure.
  /// \param metric The metric at the same geometry.
  /// \param cartesianGradient The Cartesian gradient, 3N values.
  /// \returns The delocalised gradient, activeCount values.
  std::vector<double> ToDelocalisedGradient(const InternalMetric& metric,
                                            std::span<const double> cartesianGradient) const;

  /// The action of the generalised inverse on a primitive-space vector:
  /// G^- v = B C^+ C^+ B^T v, in factored form. The entries scale with the
  /// inverse eigenvalues; for a unit vector e_j the result is column j of G^-.
  /// \param metric The metric at the same geometry.
  /// \param vector The primitive-space vector, nPrim values.
  /// \param result Receives the nPrim values.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk or Status::kAllocationFailure.
  Status ApplyGeneralisedInverse(const InternalMetric& metric,
                                 std::span<const double> vector, std::vector<double>& result,
                                 std::string& message) const;

  /// The convenience overload of ApplyGeneralisedInverse; returns an empty
  /// vector on allocation failure.
  /// \param metric The metric at the same geometry.
  /// \param vector The primitive-space vector, nPrim values.
  /// \returns G^- vector, nPrim values.
  std::vector<double> ApplyGeneralisedInverse(const InternalMetric& metric,
                                              std::span<const double> vector) const;

  /// Transforms an internal step into Cartesian coordinates: the fixed-point
  /// iteration x_{k+1} = x_k + C^+ B^T (q_target - q(x_k)), started from the
  /// metric at the start geometry and refactored when the frozen projected
  /// residual stalls, falls below the tolerance, or has run three frozen
  /// moves. Every acceptance is decided by a fresh metric: the outcome is
  /// kConverged when the fresh projected residual is below 1e-10,
  /// kAcceptedAboveTolerance when the best candidate (the start geometry or
  /// a fresh-evaluated iterate) is below 1e-6 without reaching 1e-10, and
  /// kFirstOrderFallback when no candidate is below 1e-6.
  /// \param coordinates The geometry the step starts from, 3N values.
  /// \param internalStep The desired internal displacement, nPrim values.
  /// \param report Receives the counters and both residuals.
  /// \param out Receives the new Cartesian coordinates on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk; Status::kInvalidArgument for a non-finite input;
  /// otherwise the status of the metric evaluation that failed inside the
  /// iteration (its message travels with it); Status::kAllocationFailure on
  /// allocation failure.
  Status BackTransform(std::span<const double> coordinates,
                       std::span<const double> internalStep, BackTransformReport& report,
                       std::vector<double>& out, std::string& message) const;

  /// The back-transformation given the metric at \p coordinates, returning
  /// the metric of the returned point.
  ///
  /// \param coordinates The geometry the step starts from, 3N values.
  /// \param internalStep The desired internal displacement, nPrim values.
  /// \param startMetric The metric at \p coordinates.
  /// \param report Receives the counters and both residuals.
  /// \param out Receives the new Cartesian coordinates on success.
  /// \param outMetric Receives the metric at \p out on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns As the five-argument overload.
  Status BackTransform(std::span<const double> coordinates,
                       std::span<const double> internalStep,
                       const InternalMetric& startMetric, BackTransformReport& report,
                       std::vector<double>& out, InternalMetric& outMetric,
                       std::string& message) const;

 private:
  std::vector<int> atomicNumbers_;
  std::vector<Primitive> primitives_;
  /// Parallel to primitives_: the fragment atoms of a translation or rotation
  /// primitive, empty otherwise.
  std::vector<std::vector<std::size_t>> rigidAtoms_;
  /// Parallel to primitives_: the reference geometry of a rotation primitive
  /// (fragment atoms x 3, centred), empty otherwise.
  std::vector<std::vector<double>> rotationReferences_;
  /// Bumped whenever the rotation references change (RefreshReferences and
  /// Create).
  std::uint64_t referenceGeneration_ = 0;
};

}  // namespace procrustics
