#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "model_surfaces.hpp"
#include "procrustics/finite_difference.hpp"

namespace procrustics {
namespace {

/// A model surface exposed as a Surface over a 3N-atom geometry.
class ModelAdapter final : public Surface {
 public:
  ModelAdapter(const testing::ModelSurface& model, std::size_t dimension)
      : model_(model), dimension_(dimension) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    point = SurfacePoint{};
    message.clear();
    if (coordinates.size() != dimension_) {
      message = "the coordinate count does not match the atom count";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "the empty request asks for nothing";
      return Status::kInvalidArgument;
    }
    const std::vector<double> reduced(coordinates.begin(),
                                      coordinates.begin() +
                                          static_cast<std::ptrdiff_t>(model_.Dimension()));
    const testing::OraclePoint evaluated = model_.Evaluate(reduced);
    point.energy = evaluated.energy;
    point.converged = true;
    point.fulfilled = request & Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient.assign(dimension_, 0.0);
      for (std::size_t i = 0; i < model_.Dimension(); ++i) {
        point.gradient[i] = evaluated.gradient[i];
      }
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      point.hessian.assign(dimension_ * dimension_, 0.0);
      for (std::size_t i = 0; i < model_.Dimension(); ++i) {
        for (std::size_t j = 0; j < model_.Dimension(); ++j) {
          point.hessian[i * dimension_ + j] = evaluated.hessian[i * model_.Dimension() + j];
        }
      }
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

 private:
  const testing::ModelSurface& model_;
  std::size_t dimension_;
};

/// A surface that produces only an energy, to test the gradient requirement.
class EnergyOnlySurface final : public Surface {
 public:
  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    point = SurfacePoint{};
    message.clear();
    if (request == Request::kNone) {
      message = "the empty request asks for nothing";
      return Status::kInvalidArgument;
    }
    point.energy = static_cast<double>(coordinates.size());
    point.converged = true;
    point.fulfilled = request & Request::kEnergy;
    return Status::kOk;
  }
};

/// A deterministic displacement of a point.
std::vector<double> Displaced(std::span<const double> x, double amount) {
  std::vector<double> result(x.begin(), x.end());
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] += (i % 2 == 0 ? amount : -0.5 * amount);
  }
  return result;
}

/// Scientific notation with enough digits for a recorded difference.
std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

double RelativeDifference(std::span<const double> left, std::span<const double> right) {
  double largest = 1.0;
  double difference = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    largest = std::max({largest, std::abs(left[i]), std::abs(right[i])});
    difference = std::max(difference, std::abs(left[i] - right[i]));
  }
  return difference / largest;
}

/// The FD Hessian against the model's analytic Hessian at a displaced point.
double ExpectHessianMatches(const testing::ModelSurface& model, std::span<const double> at,
                          double tolerance, const char* name, double step = 1e-3) {
  ModelAdapter inner(model, at.size());
  FiniteDifferenceSurface surface(inner, step);
  SurfacePoint point;
  std::string message;
  const Status status =
      surface.Evaluate(at, Request::kEnergy | Request::kGradient | Request::kHessian, point,
                       message);
  EXPECT_EQ(status, Status::kOk) << name << ": " << message;
  if (status != Status::kOk) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  EXPECT_EQ(point.hessian.size(), at.size() * at.size()) << name;
  if (point.hessian.size() != at.size() * at.size()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  EXPECT_EQ(point.hessianSource, HessianSource::kFiniteDifference) << name;
  const testing::OraclePoint analytic = model.Evaluate(std::span<const double>(
      at.begin(), at.begin() + static_cast<std::ptrdiff_t>(model.Dimension())));
  const double difference = RelativeDifference(point.hessian, analytic.hessian);
  EXPECT_LT(difference, tolerance) << name;
  EXPECT_EQ(surface.InnerGradientCalls(), 1U + 2U * at.size()) << name;
  return difference;
}

TEST(FiniteDifferenceSurface, MatchesTheAnalyticHessians) {
  {
    const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
    const std::vector<double> at = Displaced(morse.ReferenceGeometry(), 0.05);
    const double difference = ExpectHessianMatches(morse, at, 5e-5, "morse");
    if (HasFailure()) {
      return;
    }
    RecordProperty("hessian_morse", Scientific(difference));
  }
  {
    const testing::SeparableMorseSurface separable(
        std::array<double, 3>{16.0 * 1822.888486217313, 1822.888486217313, 1822.888486217313},
        std::array<double, 9>{0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 1.8 * std::cos(1.823869),
                              1.8 * std::sin(1.823869), 0.0},
        std::array<double, 3>{0.2, 0.15, 0.1}, std::array<double, 3>{1.0, 1.2, 0.9});
    const std::vector<double> at = Displaced(separable.ReferenceGeometry(), 0.02);
    // Atomic masses amplify a Cartesian step into a mode step of
    // sqrt(m) * h, so this mass-weighted surface takes its own step.
    const double difference = ExpectHessianMatches(separable, at, 5e-5, "separable", 1e-5);
    if (HasFailure()) {
      return;
    }
    RecordProperty("hessian_separable", Scientific(difference));
  }
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
    const std::vector<double> at = Displaced(cluster.Positions(), 0.02);
    const double difference = ExpectHessianMatches(cluster, at, 5e-5, "lj7");
    if (HasFailure()) {
      return;
    }
    RecordProperty("hessian_lj7", Scientific(difference));
  }
}

TEST(FiniteDifferenceSurface, AQuadraticBondSurfaceIsDifferentiatedAccurately) {
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  const std::vector<double> at = Displaced(saddle.ReferenceGeometry(), 0.03);
  // The energy is quadratic in the bond lengths, not in Cartesian
  // coordinates, so the third derivative does not vanish identically; 1e-5 is
  // the honest bar at the default step.
  const double difference = ExpectHessianMatches(saddle, at, 1e-5, "quadratic");
  if (HasFailure()) {
    return;
  }
  RecordProperty("hessian_quadratic", Scientific(difference));
}

TEST(FiniteDifferenceSurface, EnergyAndGradientPassThrough) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter inner(morse, 9);
  FiniteDifferenceSurface surface(inner);
  const std::vector<double> at = Displaced(morse.ReferenceGeometry(), 0.02);
  SurfacePoint innerPoint;
  std::string message;
  ASSERT_EQ(inner.Evaluate(at, Request::kEnergy | Request::kGradient, innerPoint, message),
            Status::kOk);
  SurfacePoint point;
  ASSERT_EQ(surface.Evaluate(at, Request::kEnergy | Request::kGradient, point, message),
            Status::kOk);
  EXPECT_EQ(point.energy, innerPoint.energy);
  EXPECT_EQ(point.gradient, innerPoint.gradient);
  EXPECT_TRUE(point.hessian.empty());
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kGradient));
  EXPECT_FALSE(HasRequest(point.fulfilled, Request::kHessian));
  EXPECT_EQ(surface.InnerGradientCalls(), 1U);
}

TEST(FiniteDifferenceSurface, ASurfaceWithoutGradientsCannotServeAHessian) {
  EnergyOnlySurface inner;
  FiniteDifferenceSurface surface(inner);
  const std::vector<double> at = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  EXPECT_EQ(surface.Evaluate(at, Request::kHessian, point, message), Status::kUnsupported);
  EXPECT_FALSE(message.empty());
}

}  // namespace
}  // namespace procrustics
