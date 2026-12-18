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
/// The set follows Peng (1996) and Bakken and Helgaker (2002): every bond the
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

/// What one back-transformation did.
/// \ingroup procrustics-coordinates
struct BackTransformReport {
  /// Iterations taken.
  std::size_t iterations = 0;
  /// The projected residual ||B B^T G^- (q_target - q(x))||, the quantity the
  /// iteration drives below its tolerance. The raw residual is generally
  /// non-zero in a redundant set and is recorded only.
  double projectedResidual = 0.0;
  /// The raw residual ||q(x) - q_target|| at the returned geometry.
  double rawResidual = 0.0;
  /// True when the iteration did not converge and the first-order step was
  /// taken instead; the caller should treat the step as approximate.
  bool fellBackToFirstOrder = false;
};

/// The metric quantities of one geometry.
///
/// Matrices are flat and row-major: wilsonB is nPrim x 3N, generalisedInverse
/// is nPrim x nPrim, and delocalised is nPrim x activeCount (each column an
/// eigenvector of G = B B^T with a non-zero eigenvalue).
/// \ingroup procrustics-coordinates
struct InternalMetric {
  /// The Wilson B matrix, nPrim x 3N, row-major.
  std::vector<double> wilsonB;
  /// The generalised inverse of G = B B^T, nPrim x nPrim, row-major.
  std::vector<double> generalisedInverse;
  /// The delocalised basis U (Baker 1996), nPrim x activeCount, row-major.
  std::vector<double> delocalised;
  /// The number of columns of delocalised: the rank of G under its relative
  /// eigenvalue cut.
  std::size_t activeCount = 0;
};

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
  /// Hessian carries over to the next chart by that approximation.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  void RefreshReferences(std::span<const double> coordinates);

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
  /// \param primitive The primitive index.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \returns The 3N x 3N matrix.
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
  /// \returns The value of every primitive, in primitive order.
  std::vector<double> Values(std::span<const double> coordinates) const;

  /// The difference to - from, with dihedral differences wrapped into
  /// (-pi, pi].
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
  /// such.
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param metric Receives B, G^- and the delocalised basis on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk; Status::kInvalidArgument when a coordinate is not
  /// finite; Status::kNotConverged when the metric's eigen-decomposition does
  /// not converge.
  Status Metric(std::span<const double> coordinates, InternalMetric& metric,
                std::string& message) const;

  /// The internal gradient g_q = G^- B g_x.
  /// \param metric The metric at the same geometry.
  /// \param cartesianGradient The Cartesian gradient, 3N values.
  /// \returns The internal gradient, nPrim values (in primitive space).
  std::vector<double> ToInternalGradient(const InternalMetric& metric,
                                         std::span<const double> cartesianGradient) const;

  /// Transforms an internal step into Cartesian coordinates, iterating
  /// x_{k+1} = x_k + B^T G^- (q_target - q(x_k)) until the projected residual
  /// is below 1e-10 or the fallback rule fires.
  /// \param coordinates The geometry the step starts from, 3N values.
  /// \param internalStep The desired internal displacement, nPrim values.
  /// \param report Receives the iteration count and both residuals.
  /// \param out Receives the new Cartesian coordinates on success.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk; Status::kInvalidArgument for a non-finite input;
  /// otherwise the status of the metric evaluation that failed inside the
  /// iteration (its message travels with it).
  Status BackTransform(std::span<const double> coordinates,
                       std::span<const double> internalStep, BackTransformReport& report,
                       std::vector<double>& out, std::string& message) const;

 private:
  std::vector<int> atomicNumbers_;
  std::vector<Primitive> primitives_;
  /// Parallel to primitives_: the fragment atoms of a translation or rotation
  /// primitive, empty otherwise.
  std::vector<std::vector<std::size_t>> rigidAtoms_;
  /// Parallel to primitives_: the reference geometry of a rotation primitive
  /// (fragment atoms x 3, centred), empty otherwise.
  std::vector<std::vector<double>> rotationReferences_;
};

}  // namespace procrustics
