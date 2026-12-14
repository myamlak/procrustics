// The gate-surface contract: every test force field's analytic gradient
// against central differences of its energy, and its exact minimum where it
// has a closed form.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "force_fields.hpp"

namespace procrustics::testing {
namespace {

std::vector<double> EnergyGradient(Surface& surface, std::span<const double> x) {
  SurfacePoint point;
  std::string message;
  EXPECT_EQ(surface.Evaluate(x, Request::kEnergy | Request::kGradient, point, message),
            Status::kOk)
      << message;
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kGradient));
  return point.gradient;
}

void ExpectAnalyticGradient(Surface& surface, std::span<const double> x, double tolerance) {
  const std::vector<double> analytic = EnergyGradient(surface, x);
  constexpr double kStep = 1e-5;
  double largest = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    std::vector<double> plus(x.begin(), x.end());
    std::vector<double> minus(x.begin(), x.end());
    plus[i] += kStep;
    minus[i] -= kStep;
    SurfacePoint pointPlus;
    SurfacePoint pointMinus;
    std::string message;
    ASSERT_EQ(surface.Evaluate(plus, Request::kEnergy, pointPlus, message), Status::kOk);
    ASSERT_EQ(surface.Evaluate(minus, Request::kEnergy, pointMinus, message), Status::kOk);
    const double difference = (pointPlus.energy - pointMinus.energy) / (2.0 * kStep);
    largest = std::max(largest, std::abs(difference - analytic[i]));
  }
  EXPECT_LE(largest, tolerance);
}

TEST(ForceFields, GradientsMatchFiniteDifferences) {
  {
    ValenceForceField water = WaterForceField();
    std::vector<double> start = WaterStart();
    for (double& value : start) {
      value *= 1.07;
    }
    start[0] += 0.11;
    ExpectAnalyticGradient(water, start, 1e-8);
  }
  {
    ValenceForceField benzene = BenzeneForceField();
    ExpectAnalyticGradient(benzene, BenzeneStart(), 1e-6);
  }
  {
    SpcFwCluster cluster(2);
    std::vector<double> start = SpcFwStart(2, 2);
    start[0] += 0.21;
    start[10] -= 0.17;
    ExpectAnalyticGradient(cluster, start, 1e-6);
  }
}

TEST(ForceFields, WaterForceFieldMinimumIsZero) {
  ValenceForceField water = WaterForceField();
  const double r0 = 1.81;
  const double theta = 104.5 * std::numbers::pi / 180.0;
  const double s = std::sin(0.5 * theta);
  const double c = std::cos(0.5 * theta);
  const std::vector<double> x = {0.0, 0.0, 0.0, r0 * s, r0 * c, 0.0, -r0 * s, r0 * c, 0.0};
  SurfacePoint point;
  std::string message;
  ASSERT_EQ(water.Evaluate(x, Request::kEnergy | Request::kGradient, point, message), Status::kOk);
  EXPECT_NEAR(point.energy, 0.0, 1e-14);
  for (double value : point.gradient) {
    EXPECT_NEAR(value, 0.0, 1e-13);
  }
}

TEST(ForceFields, BenzeneForceFieldMinimumIsStationary) {
  ValenceForceField benzene = BenzeneForceField();
  const std::vector<double> x = BenzeneExact();
  SurfacePoint point;
  std::string message;
  ASSERT_EQ(benzene.Evaluate(x, Request::kEnergy | Request::kGradient, point, message),
            Status::kOk);
  // Six C-C and six C-H Morse bonds, each at its well depth.
  EXPECT_NEAR(point.energy, -2.04, 1e-12);
  double largest = 0.0;
  for (double value : point.gradient) {
    largest = std::max(largest, std::abs(value));
  }
  EXPECT_LE(largest, 1e-11);
}

}  // namespace
}  // namespace procrustics::testing
