// Excited-state root following by transition-vector overlap: model-crossing
// oracle, metric and normalization gates, threshold controls and refusals.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "procrustics/optimizer.hpp"
#include "procrustics/root_following.hpp"

namespace procrustics {
namespace {

void ExpectOverlap(double actual, double expected, double tolerance = 1e-12) {
  EXPECT_NEAR(actual, expected, tolerance) << "actual " << actual << " expected " << expected;
}

void ExpectInputFailure(const std::vector<double>& previous,
                        const std::vector<double>& candidates,
                        std::size_t candidateCount,
                        const std::vector<double>& metric,
                        RootFollowingOptions options,
                        const char* text) {
  const RootFollowingResult result =
      FollowRoot(previous, candidates, candidateCount, metric, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kInvalidInput);
  EXPECT_NE(result.message.find(text), std::string::npos) << result.message;
  EXPECT_TRUE(result.overlaps.empty());
}

/// An analytic two-state crossing oracle: two fixed diabatic transition
/// vectors with energies E0(x) = x and E1(x) = -x in the symmetric positive
/// definite AO metric S = [[1, 0.3], [0.3, 1]]. At every x the candidates are
/// returned in ascending energy order, so the state index flips at x = 0
/// while the diabatic vector does not.
class ModelCrossingOracle {
 public:
  static constexpr std::size_t kDimension = 2;
  static constexpr std::array<double, 4> kMetric = {1.0, 0.3, 0.3, 1.0};

  static std::vector<double> DiabaticVector(std::size_t state) {
    return state == 0 ? std::vector<double>{2.0, 0.0} : std::vector<double>{0.0, 3.0};
  }

  static double DiabaticEnergy(std::size_t state, double x) {
    return state == 0 ? x : -x;
  }

  /// Row-major candidate vectors at x, ordered by ascending energy; the
  /// matching energies are written to \p energies.
  static std::vector<double> Candidates(double x, std::vector<double>* energies = nullptr) {
    const bool firstIsState0 = DiabaticEnergy(0, x) <= DiabaticEnergy(1, x);
    const std::size_t first = firstIsState0 ? 0 : 1;
    const std::size_t second = 1 - first;
    std::vector<double> candidates;
    const std::vector<double> v0 = DiabaticVector(first);
    const std::vector<double> v1 = DiabaticVector(second);
    candidates.insert(candidates.end(), v0.begin(), v0.end());
    candidates.insert(candidates.end(), v1.begin(), v1.end());
    if (energies != nullptr) {
      energies->assign({DiabaticEnergy(first, x), DiabaticEnergy(second, x)});
    }
    return candidates;
  }
};

TEST(RootFollowing, ModelCrossingFollowsTheDiabaticState) {
  const std::vector<double> metricValues(ModelCrossingOracle::kMetric.begin(),
                                         ModelCrossingOracle::kMetric.end());
  std::vector<double> previous = ModelCrossingOracle::DiabaticVector(0);
  RootFollowingOptions options;
  double previousEnergy = 0.0;
  bool crossed = false;
  for (const double x : {-2.0, -1.0, -0.5, 0.5, 1.0, 2.0}) {
    std::vector<double> energies;
    const std::vector<double> candidates = ModelCrossingOracle::Candidates(x, &energies);
    const RootFollowingResult result =
        FollowRoot(previous, candidates, 2, metricValues, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    ASSERT_EQ(result.reason, Reason::kNone);
    ASSERT_EQ(result.overlaps.size(), 2U);
    EXPECT_EQ(result.selected, x < 0.0 ? 0U : 1U);
    ExpectOverlap(result.overlap, 1.0);
    ExpectOverlap(result.overlaps[result.selected], 1.0);
    ExpectOverlap(result.overlaps[1 - result.selected], 0.3);
    const std::ptrdiff_t start = static_cast<std::ptrdiff_t>(
        result.selected * ModelCrossingOracle::kDimension);
    previous.assign(candidates.begin() + start,
                    candidates.begin() + start +
                        static_cast<std::ptrdiff_t>(ModelCrossingOracle::kDimension));
    // The tracked vector is always the u0 diabatic vector; its energy is x.
    EXPECT_NEAR(previous[0], 2.0, 1e-14);
    EXPECT_NEAR(previous[1], 0.0, 1e-14);
    EXPECT_NEAR(energies[result.selected], ModelCrossingOracle::DiabaticEnergy(0, x), 1e-14);
    if (x > 0.0) {
      crossed = true;
      EXPECT_GT(energies[result.selected], energies[1 - result.selected]);
    }
  }
  EXPECT_TRUE(crossed);
}

TEST(RootFollowing, ModelCrossingRefusesWhenTheRootIsLost) {
  std::vector<double> metricValues(ModelCrossingOracle::kMetric.begin(),
                                    ModelCrossingOracle::kMetric.end());
  const std::vector<double> previous = ModelCrossingOracle::DiabaticVector(0);
  // Only the orthogonal diabatic state and its negative remain: the best
  // normalized overlap is |0.3|/1 = 0.3, below the default 0.5.
  const std::vector<double> lost = {-0.0, -3.0, 0.0, 3.0};
  RootFollowingOptions options;
  const RootFollowingResult refused =
      FollowRoot(previous, lost, 2, metricValues, options);
  EXPECT_EQ(refused.status, Status::kNotConverged);
  EXPECT_EQ(refused.reason, Reason::kRootLost);
  EXPECT_STREQ(ReasonId(refused.reason), "procrustics.v1.root.lost");
  EXPECT_NE(refused.message.find("below"), std::string::npos) << refused.message;
  ASSERT_EQ(refused.overlaps.size(), 2U);
  ExpectOverlap(refused.overlaps[0], 0.3);
  ExpectOverlap(refused.overlaps[1], 0.3);
  EXPECT_EQ(refused.selected, 0U);
  ExpectOverlap(refused.overlap, 0.3);

  // The threshold is a control: lowering it below 0.3 accepts the same
  // candidates and still takes the first of the tied overlaps.
  RootFollowingOptions lowered;
  lowered.overlapThreshold = 0.25;
  const RootFollowingResult accepted =
      FollowRoot(previous, lost, 2, metricValues, lowered);
  EXPECT_EQ(accepted.status, Status::kOk);
  EXPECT_EQ(accepted.reason, Reason::kNone);
  EXPECT_EQ(accepted.selected, 0U);
  ExpectOverlap(accepted.overlap, 0.3);
  EXPECT_EQ(accepted.overlaps, refused.overlaps);
}

TEST(RootFollowing, OverlapUsesTheMetricAndNormalizesTheVectors) {
  // S = [[1, 0.9], [0.9, 1]] is positive definite. The Euclidean dot of
  // (2, 0) with (0, 3), or with (0, 0.5), is zero, but their S-overlap is
  // 0.9 after normalization and is independent of either vector's scale.
  const std::vector<double> metric = {1.0, 0.9, 0.9, 1.0};
  const std::vector<double> previous = {2.0, 0.0};
  const std::vector<double> candidates = {0.0, 3.0, 0.0, 0.5};
  RootFollowingOptions options;
  const RootFollowingResult result = FollowRoot(previous, candidates, 2, metric, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(result.selected, 0U);
  ExpectOverlap(result.overlap, 0.9);
  ASSERT_EQ(result.overlaps.size(), 2U);
  ExpectOverlap(result.overlaps[0], 0.9);
  ExpectOverlap(result.overlaps[1], 0.9);

  // With the identity metric the same candidate pair gives overlap zero and
  // the root is lost; scaling the previous vector does not change the result.
  const std::vector<double> scaled = {6.0, 0.0};
  const RootFollowingResult identity =
      FollowRoot(scaled, candidates, 2, {}, options);
  EXPECT_EQ(identity.status, Status::kNotConverged);
  EXPECT_EQ(identity.reason, Reason::kRootLost);
  ExpectOverlap(identity.overlaps[0], 0.0);
  ExpectOverlap(identity.overlaps[1], 0.0);

  // The overlap is an absolute value: an opposite-phase copy of the tracked
  // vector is accepted with the same overlap.
  const std::vector<double> phaseFlip = {-2.0, 0.0, 0.0, 3.0};
  const RootFollowingResult flipped =
      FollowRoot(previous, phaseFlip, 2, {}, options);
  ASSERT_EQ(flipped.status, Status::kOk) << flipped.message;
  EXPECT_EQ(flipped.selected, 0U);
  ExpectOverlap(flipped.overlap, 1.0);
  ExpectOverlap(flipped.overlaps[1], 0.0);
}

TEST(RootFollowing, ThresholdIsInclusiveAndTiesKeepTheFirstCandidate) {
  RootFollowingOptions options;
  const std::vector<double> previous = {1.0, 0.0};
  // Unit vectors at cosines 0.6 and 0.4 from the previous vector.
  const std::vector<double> candidates = {0.6, 0.8, 0.4, std::sqrt(1.0 - 0.16)};
  const RootFollowingResult accepted = FollowRoot(previous, candidates, 2, {}, options);
  ASSERT_EQ(accepted.status, Status::kOk) << accepted.message;
  EXPECT_EQ(accepted.selected, 0U);
  ExpectOverlap(accepted.overlap, 0.6);
  ExpectOverlap(accepted.overlaps[1], 0.4);

  RootFollowingOptions strict;
  strict.overlapThreshold = 0.61;
  const RootFollowingResult refused = FollowRoot(previous, candidates, 2, {}, strict);
  EXPECT_EQ(refused.status, Status::kNotConverged);
  EXPECT_EQ(refused.reason, Reason::kRootLost);
  ExpectOverlap(refused.overlap, 0.6);

  // A candidate exactly at the threshold is accepted: the rule is "below the
  // threshold loses the root", and one ulp above it refuses.
  const std::vector<double> boundary = {0.5, std::sqrt(0.75)};
  const RootFollowingResult measured =
      FollowRoot(previous, boundary, 1, {}, RootFollowingOptions{0.0});
  ASSERT_EQ(measured.status, Status::kOk) << measured.message;
  ExpectOverlap(measured.overlap, 0.5);
  RootFollowingOptions defaultOptions;
  defaultOptions.overlapThreshold = measured.overlap;
  const RootFollowingResult atBoundary =
      FollowRoot(previous, boundary, 1, {}, defaultOptions);
  ASSERT_EQ(atBoundary.status, Status::kOk) << atBoundary.message;
  ExpectOverlap(atBoundary.overlap, 0.5);
  RootFollowingOptions above = defaultOptions;
  above.overlapThreshold = std::nextafter(measured.overlap, 1.0);
  const RootFollowingResult justBelow =
      FollowRoot(previous, boundary, 1, {}, above);
  EXPECT_EQ(justBelow.status, Status::kNotConverged);
  EXPECT_EQ(justBelow.reason, Reason::kRootLost);
}

TEST(RootFollowing, RefusesInconsistentInputs) {
  const std::vector<double> metric = {1.0, 0.0, 0.0, 1.0};
  RootFollowingOptions options;
  ExpectInputFailure({}, {1.0, 0.0}, 1, {}, options, "previous vector");
  ExpectInputFailure({1.0, 0.0}, {}, 0, {}, options, "at least one candidate");
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0, 0.0}, 2, {}, options, "candidate");
  ExpectInputFailure({1.0, 0.0}, {1.0}, 1, {}, options, "candidate");

  RootFollowingOptions negative;
  negative.overlapThreshold = -0.1;
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {}, negative, "threshold");
  RootFollowingOptions tooLarge;
  tooLarge.overlapThreshold = 1.1;
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {}, tooLarge, "threshold");
  RootFollowingOptions notFinite;
  notFinite.overlapThreshold = std::numeric_limits<double>::quiet_NaN();
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {}, notFinite, "threshold");

  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {1.0, 0.0, 0.0}, options, "metric");
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {1.0, 0.2, 0.0, 1.0}, options,
                     "not symmetric");
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1,
                     {1.0, 0.0, 0.0, std::numeric_limits<double>::infinity()}, options,
                     "finite");
  ExpectInputFailure({std::numeric_limits<double>::quiet_NaN(), 0.0}, {1.0, 0.0}, 1, {},
                     options, "finite");
  ExpectInputFailure({1.0, 0.0}, {std::numeric_limits<double>::infinity(), 0.0}, 1, {},
                     options, "finite");
  ExpectInputFailure({0.0, 0.0}, {1.0, 0.0}, 1, {}, options, "is zero");
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, 2, {}, options,
                     "candidate 1 is zero");
  ExpectInputFailure({1.0, 0.0}, {1.0, 0.0}, 1, {0.0, 0.0, 0.0, 0.0}, options,
                     "non-positive S-norm");
}

TEST(RootFollowing, ExtremeScalesDoNotOverflowOrUnderflow) {
  RootFollowingOptions options;
  // Large and tiny vectors with the identity metric: old squaring overflowed
  // 1e200^2 and underflowed 1e-200^2 to zero.
  for (const double scale : {1e200, 1e-200}) {
    const std::vector<double> previous = {scale, 0.0};
    const std::vector<double> candidates = {scale, 0.0, 0.0, scale};
    const RootFollowingResult result =
        FollowRoot(previous, candidates, 2, {}, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_EQ(result.selected, 0U);
    ExpectOverlap(result.overlap, 1.0);
    ASSERT_EQ(result.overlaps.size(), 2U);
    ExpectOverlap(result.overlaps[0], 1.0);
    ExpectOverlap(result.overlaps[1], 0.0);
  }

  // Mixed scales: a 1e200 previous vector against 1e-200 candidates.
  const std::vector<double> mixedPrevious = {1e200, 0.0};
  const std::vector<double> mixedCandidates = {1e-200, 0.0, 0.0, 1e-200};
  const RootFollowingResult mixed =
      FollowRoot(mixedPrevious, mixedCandidates, 2, {}, options);
  ASSERT_EQ(mixed.status, Status::kOk) << mixed.message;
  EXPECT_EQ(mixed.selected, 0U);
  ExpectOverlap(mixed.overlap, 1.0);

  // A large metric with tiny previous and large candidates (and the reverse
  // metric scale) still gives the 0.9 overlap from the normalized metric.
  const std::vector<double> tinyPrevious = {2e-200, 0.0};
  const std::vector<double> hugeCandidates = {0.0, 3e200, 0.0, 0.5e200};
  for (const double metricScale : {1e200, 1e-200}) {
    const std::vector<double> metric = {metricScale, 0.9 * metricScale,
                                        0.9 * metricScale, metricScale};
    const RootFollowingResult large =
        FollowRoot(tinyPrevious, hugeCandidates, 2, metric, options);
    ASSERT_EQ(large.status, Status::kOk) << large.message;
    EXPECT_EQ(large.selected, 0U);
    ExpectOverlap(large.overlap, 0.9);
    ExpectOverlap(large.overlaps[1], 0.9);
  }
}

}  // namespace
}  // namespace procrustics
