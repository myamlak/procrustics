#pragma once

#include <cstdint>

/// \file
/// Status and request types shared by every entry point of the library.
/// \ingroup procrustics-core

namespace procrustics {

/// The outcome of one library call.
///
/// Errors are values: no function in this library throws across its boundary.
/// Allocation failures (std::bad_alloc and std::length_error) are caught at
/// every public boundary and reported as Status::kAllocationFailure, with an
/// "out of memory" message where a message is supplied. Other failures carry
/// their explanation in the caller-supplied message beside the status. A
/// surface translates its own error codes into these values at its own
/// boundary, so the library never shares an error type with a caller.
/// \ingroup procrustics-core
enum class Status : std::uint8_t {
  /// The call did what was asked. What a surface actually produced is stated
  /// separately in SurfacePoint::fulfilled.
  kOk = 0,
  /// The arguments were inconsistent: sizes that must agree did not, an
  /// empty request asked for nothing, or a constraint named an atom that
  /// does not exist.
  kInvalidArgument,
  /// The optimiser used its iterations without meeting the convergence
  /// criteria. This is the optimiser's own status; it is never used for a
  /// surface that failed to converge.
  kNotConverged,
  /// The surface reported a failure, or reported numbers that must not be
  /// used (SurfacePoint::converged is false at a geometry the optimiser
  /// needs). The message names the cause.
  kSurfaceFailed,
  /// A request this build refuses by name: asking a surface for a quantity
  /// it does not serve, or asking for an element, coordinate set or
  /// operation this release does not support.
  kUnsupported,
  /// An allocation failed while carrying out the call: std::bad_alloc or
  /// std::length_error was caught at the public boundary.
  kAllocationFailure,
};

/// A static human-readable name for a status, for records and messages.
/// \param status The status to name.
/// \returns A string literal naming \p status; never null.
/// \ingroup procrustics-core
[[nodiscard]] const char* StatusName(Status status) noexcept;

/// What one evaluation asks a surface to produce, as a bit mask.
///
/// A caller combines the flags with operator| and tests the mask with
/// HasRequest. The same type reports what an implementation actually
/// produced (SurfacePoint::fulfilled), so a caller can tell "not requested"
/// from "requested and dropped".
/// \ingroup procrustics-core
enum class Request : std::uint8_t {
  /// The empty request; refused at an entry point.
  kNone = 0,
  /// The electronic energy, in Hartree.
  kEnergy = 1,
  /// The Cartesian gradient, 3N values in Hartree/Bohr.
  kGradient = 2,
  /// The Cartesian Hessian, 3N x 3N values in Hartree/Bohr^2.
  kHessian = 4,
};

/// The union of two requests.
/// \param left One request mask.
/// \param right The other request mask.
/// \returns The mask asking for everything either operand asks for.
/// \ingroup procrustics-core
[[nodiscard]] constexpr Request operator|(Request left, Request right) noexcept {
  // The union of two enumerators is not itself an enumerator; a bit mask is
  // what this type is, and the cast is the same one every masked enum needs.
  return static_cast<Request>(static_cast<std::uint8_t>(left) |
                              static_cast<std::uint8_t>(right));
}

/// The intersection of two requests.
/// \param left One request mask.
/// \param right The other request mask.
/// \returns The mask asking only for what both operands ask for.
/// \ingroup procrustics-core
[[nodiscard]] constexpr Request operator&(Request left, Request right) noexcept {
  return static_cast<Request>(static_cast<std::uint8_t>(left) &
                              static_cast<std::uint8_t>(right));
}

/// Tests whether a request mask includes one flag.
/// \param request The mask to test.
/// \param flag The flag to look for.
/// \returns True when \p request includes \p flag.
/// \ingroup procrustics-core
[[nodiscard]] constexpr bool HasRequest(Request request, Request flag) noexcept {
  return (static_cast<std::uint8_t>(request) & static_cast<std::uint8_t>(flag)) != 0U;
}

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
  kAllocationFailure = 21, ///< An allocation failed while carrying out the call.
};

/// The stable id of a reason: procrustics.v1.\<area>.\<name>, or an empty string
/// for kNone.
/// \param reason The reason.
/// \returns The id; never null.
/// \ingroup procrustics-optimizer
[[nodiscard]] const char* ReasonId(Reason reason) noexcept;

/// The table version the ids belong to.
/// \ingroup procrustics-optimizer
inline constexpr std::uint32_t kReasonTableVersion = 5;

/// The Status class a reason reports.
/// \param reason The reason.
/// \returns The coarse status.
/// \ingroup procrustics-optimizer
[[nodiscard]] Status StatusOf(Reason reason) noexcept;

}  // namespace procrustics
