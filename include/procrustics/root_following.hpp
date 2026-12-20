#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "procrustics/optimizer.hpp"
#include "procrustics/status.hpp"

/// \file
/// Excited-state root following by transition-vector overlap.
/// \ingroup procrustics-root-following

namespace procrustics {

/// Options for FollowRoot.
/// \ingroup procrustics-root-following
struct RootFollowingOptions {
  /// Minimum normalized absolute overlap for a candidate to be accepted, in
  /// [0, 1]. A best overlap below this value loses the tracked root.
  double overlapThreshold = 0.5;
};

/// The result of FollowRoot.
///
/// The overlaps are absolute normalized overlaps
/// |x_old^T S x_new| / sqrt((x_old^T S x_old)(x_new^T S x_new)), clamped to
/// [0, 1] for round-off, for a symmetric positive-semidefinite metric S. They
/// reduce to |<x_old|S|x_new>| when both vectors are normalized under S.
/// \ingroup procrustics-root-following
struct RootFollowingResult {
  Status status = Status::kOk; ///< The coarse class; StatusOf(reason) when a reason is set.
  Reason reason = Reason::kNone; ///< Why the call failed; kNone on success.
  std::string message; ///< A human-readable explanation on a non-ok status.
  /// The zero-based index of the selected candidate. On kRootLost it names the
  /// best candidate, whose overlap is below the threshold.
  std::size_t selected = 0;
  /// The normalized absolute overlap of the selected candidate, in [0, 1].
  double overlap = 0.0;
  /// The normalized absolute overlaps of all candidates, one per candidate.
  /// Empty when the inputs are refused; filled on kOk and kRootLost.
  std::vector<double> overlaps;
};

/// Follows one excited state across geometries by the overlap of its
/// transition vector.
///
/// Given the previous geometry's transition vector and the candidate transition
/// vectors at the new geometry, the helper evaluates the absolute normalized
/// overlap of every candidate with the previous vector under the supplied
/// metric and selects the largest. This is the maximum-overlap root-following
/// rule used in excited-state optimisation and finite-difference work (Furche
/// and Ahlrichs, J. Chem. Phys. 117, 7433 (2002)): the candidate index is not
/// tied to the energy ordering, so a crossing that reorders the states keeps
/// the tracked state.
///
/// The vectors are flat row-major arrays: previous has length N (the AO or
/// other transition-vector dimension), candidates has shape {candidateCount,
/// N} with candidate i starting at i*N. `overlapMetric` is the N x N metric S,
/// row-major; an empty span means the identity. Positive semidefiniteness of S
/// is the caller's precondition and is not tested; every vector and the metric
/// must be finite, the metric must be symmetric within 1e-8 of its largest
/// magnitude, and every vector must have a positive S-norm. Each vector and
/// the metric are scaled by their largest magnitudes before contraction, so
/// finite vectors at extreme scales do not overflow or underflow. A candidate
/// is accepted when its overlap is at least options.overlapThreshold (default
/// 0.5). When every overlap is below the threshold the root is lost: the call
/// returns Status::kNotConverged with Reason::kRootLost, still filling overlaps
/// and the best candidate's index and overlap for diagnosis. Ties keep the
/// lowest candidate index.
///
/// \param previous The transition vector at the previous geometry, length N.
/// \param candidates The candidate transition vectors, row-major
/// {candidateCount, N}.
/// \param candidateCount The number of candidate rows; at least one.
/// \param overlapMetric The symmetric metric S, N x N row-major, or empty for
/// the identity.
/// \param options The overlap threshold.
/// \returns The selected candidate and overlaps; status kOk on success,
/// kNotConverged with Reason::kRootLost when no candidate reaches the
/// threshold, or kInvalidArgument with Reason::kInvalidInput for inconsistent
/// or non-finite inputs.
/// \ingroup procrustics-root-following
RootFollowingResult FollowRoot(std::span<const double> previous,
                               std::span<const double> candidates,
                               std::size_t candidateCount,
                               std::span<const double> overlapMetric,
                               RootFollowingOptions options = {});

}  // namespace procrustics
