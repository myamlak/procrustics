#include "procrustics/root_following.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "allocation_guard.hpp"

namespace procrustics {

namespace {

RootFollowingResult Failure(Status status, Reason reason, std::string message) {
  RootFollowingResult result;
  result.status = status;
  result.reason = reason;
  result.message = std::move(message);
  return result;
}

bool AllFinite(std::span<const double> values) {
  for (double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

double MaxMagnitude(const double* values, std::size_t count) {
  double largest = 0.0;
  for (std::size_t index = 0; index < count; ++index) {
    largest = std::max(largest, std::abs(values[index]));
  }
  return largest;
}

}  // namespace

RootFollowingResult FollowRoot(std::span<const double> previous,
                               std::span<const double> candidates,
                               std::size_t candidateCount,
                               std::span<const double> overlapMetric,
                               RootFollowingOptions options) {
  return detail::GuardAllocation(nullptr, [&]() {
  const std::size_t dimension = previous.size();
  if (dimension == 0 || candidateCount == 0 ||
      candidates.size() % candidateCount != 0 ||
      candidates.size() / candidateCount != dimension) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the previous vector and at least one candidate of the same "
                   "length are required");
  }
  if (!std::isfinite(options.overlapThreshold) || options.overlapThreshold < 0.0 ||
      options.overlapThreshold > 1.0) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the overlap threshold must be finite and in [0, 1]");
  }
  if (!AllFinite(previous) || !AllFinite(candidates)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the transition vectors must be finite");
  }
  std::vector<double> scaledMetric;
  if (!overlapMetric.empty()) {
    if (overlapMetric.size() != dimension * dimension) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: the overlap metric must have shape {N, N}");
    }
    if (!AllFinite(overlapMetric)) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: the overlap metric must be finite");
    }
    const double metricScale = MaxMagnitude(overlapMetric.data(), overlapMetric.size());
    scaledMetric.assign(overlapMetric.size(), 0.0);
    if (metricScale > 0.0) {
      for (std::size_t index = 0; index < overlapMetric.size(); ++index) {
        scaledMetric[index] = overlapMetric[index] / metricScale;
      }
    }
    double asymmetry = 0.0;
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        asymmetry = std::max(asymmetry,
                             std::abs(scaledMetric[i * dimension + j] -
                                      scaledMetric[j * dimension + i]));
      }
    }
    if (asymmetry > 1e-8) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: the overlap metric is not symmetric");
    }
  }

  const auto quadratic = [&](const double* vector) {
    if (overlapMetric.empty()) {
      double sum = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        sum += vector[i] * vector[i];
      }
      return sum;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < dimension; ++i) {
      double row = 0.0;
      for (std::size_t j = 0; j < dimension; ++j) {
        row += scaledMetric[i * dimension + j] * vector[j];
      }
      sum += vector[i] * row;
    }
    return sum;
  };
  const auto inner = [&](const double* left, const double* right) {
    if (overlapMetric.empty()) {
      double sum = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        sum += left[i] * right[i];
      }
      return sum;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < dimension; ++i) {
      double row = 0.0;
      for (std::size_t j = 0; j < dimension; ++j) {
        row += scaledMetric[i * dimension + j] * right[j];
      }
      sum += left[i] * row;
    }
    return sum;
  };

  // Scaling each vector and the metric by its largest magnitude makes every
  // contraction bounded while leaving the normalized overlap unchanged.
  const double previousScale = MaxMagnitude(previous.data(), dimension);
  if (previousScale == 0.0) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the previous transition vector is zero");
  }
  std::vector<double> scaledPrevious(dimension, 0.0);
  for (std::size_t i = 0; i < dimension; ++i) {
    scaledPrevious[i] = previous[i] / previousScale;
  }
  const double previousNorm = quadratic(scaledPrevious.data());
  if (!std::isfinite(previousNorm)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the previous transition vector norm is not finite");
  }
  if (!(previousNorm > 0.0)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "root following: the previous transition vector has non-positive S-norm");
  }

  std::vector<double> scaledCandidate(dimension, 0.0);
  std::vector<double> overlaps;
  overlaps.reserve(candidateCount);
  for (std::size_t candidate = 0; candidate < candidateCount; ++candidate) {
    const double* vector = candidates.data() + candidate * dimension;
    const double scale = MaxMagnitude(vector, dimension);
    if (scale == 0.0) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: candidate " + std::to_string(candidate) + " is zero");
    }
    for (std::size_t i = 0; i < dimension; ++i) {
      scaledCandidate[i] = vector[i] / scale;
    }
    const double norm = quadratic(scaledCandidate.data());
    if (!std::isfinite(norm)) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: candidate " + std::to_string(candidate) +
                         " norm is not finite");
    }
    if (!(norm > 0.0)) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: candidate " + std::to_string(candidate) +
                         " has non-positive S-norm");
    }
    const double denominator = std::sqrt(previousNorm * norm);
    const double overlap =
        std::abs(inner(scaledPrevious.data(), scaledCandidate.data())) / denominator;
    if (!std::isfinite(overlap)) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "root following: an overlap is not finite");
    }
    overlaps.push_back(std::min(1.0, overlap));
  }

  std::size_t best = 0;
  double bestOverlap = -1.0;
  for (std::size_t candidate = 0; candidate < candidateCount; ++candidate) {
    if (overlaps[candidate] > bestOverlap) {
      bestOverlap = overlaps[candidate];
      best = candidate;
    }
  }

  RootFollowingResult result;
  result.selected = best;
  result.overlap = bestOverlap;
  result.overlaps = std::move(overlaps);
  if (bestOverlap < options.overlapThreshold) {
    result.status = Status::kNotConverged;
    result.reason = Reason::kRootLost;
    result.message = "root following: best overlap " + std::to_string(bestOverlap) +
                     " is below the threshold " + std::to_string(options.overlapThreshold);
  }
  return result;
  });
}

}  // namespace procrustics
