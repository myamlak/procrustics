#include <cstdint>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "allocation_guard.hpp"
#include "procrustics/coordinates.hpp"
#include "procrustics/finite_difference.hpp"
#include "procrustics/optimizer.hpp"
#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

namespace procrustics {
namespace {

class ThrowingSurface final : public Surface {
 public:
  explicit ThrowingSurface(bool lengthError) : _lengthError(lengthError) {}

  Status Evaluate(std::span<const double>, Request, SurfacePoint&, std::string&) override {
    if (_lengthError) {
      throw std::length_error("injected length error");
    }
    throw std::bad_alloc();
  }

 private:
  bool _lengthError;
};

struct GuardedResult {
  Status status = Status::kOk;
  Reason reason = Reason::kNone;
  std::string message;
};

TEST(Contract, AllocationFailureHasItsOwnStatusAndName) {
  EXPECT_STREQ(StatusName(Status::kAllocationFailure), "allocation failed");
  EXPECT_EQ(static_cast<std::uint8_t>(Status::kAllocationFailure), 5);
}

TEST(Contract, GuardAllocationTranslatesBothAllocationExceptions) {
  std::string message = "unchanged";
  const Status badAlloc = detail::GuardAllocation(&message, [&]() -> Status {
    throw std::bad_alloc();
  });
  EXPECT_EQ(badAlloc, Status::kAllocationFailure);
  EXPECT_EQ(message, "out of memory");

  message = "unchanged";
  const GuardedResult lengthError = detail::GuardAllocation(nullptr, [&]() {
    throw std::length_error("injected");
    return GuardedResult{};
  });
  EXPECT_EQ(lengthError.status, Status::kAllocationFailure);
  EXPECT_EQ(lengthError.reason, Reason::kAllocationFailure);
  EXPECT_EQ(lengthError.message, "out of memory");
}

TEST(Contract, OptimizeReportsSurfaceAllocationFailuresAsValues) {
  const std::vector<double> start = {0.0, 0.0, 0.0, 0.0, 0.0, 1.4};
  const std::vector<int> atoms = {1, 1};
  OptimizerOptions options;
  for (const bool lengthError : {false, true}) {
    ThrowingSurface surface(lengthError);
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    EXPECT_EQ(result.status, Status::kAllocationFailure);
    EXPECT_EQ(result.reason, Reason::kAllocationFailure);
    EXPECT_EQ(result.message, "out of memory");
  }
}

TEST(Contract, FiniteDifferenceSurfaceReportsInnerAllocationFailuresAsValues) {
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, 1.4};
  for (const bool lengthError : {false, true}) {
    ThrowingSurface inner(lengthError);
    FiniteDifferenceSurface surface(inner);
    SurfacePoint point;
    std::string message;
    EXPECT_EQ(surface.Evaluate(coordinates, Request::kEnergy | Request::kGradient, point, message),
              Status::kAllocationFailure);
    EXPECT_EQ(message, "out of memory");
  }
}

TEST(Contract, CoordinateStatusOverloadsMatchTheConvenienceOverloads) {
  const std::vector<int> atoms = {1, 1};
  const std::vector<double> geometry = {0.0, 0.0, 0.0, 0.0, 0.0, 1.4};
  InternalCoordinates coordinates;
  std::string message;
  ASSERT_EQ(InternalCoordinates::Create(atoms, geometry, coordinates, message), Status::kOk)
      << message;

  std::vector<double> values;
  ASSERT_EQ(coordinates.Values(geometry, values, message), Status::kOk) << message;
  EXPECT_EQ(values, coordinates.Values(geometry));

  std::vector<double> difference;
  ASSERT_EQ(coordinates.Difference(values, values, difference, message), Status::kOk) << message;
  EXPECT_EQ(difference, coordinates.Difference(values, values));

  std::vector<double> second;
  const std::size_t primitiveCount = coordinates.PrimitiveCount();
  ASSERT_GT(primitiveCount, 0U);
  ASSERT_EQ(coordinates.SecondDerivative(0, geometry, second, message), Status::kOk) << message;
  EXPECT_EQ(second, coordinates.SecondDerivative(0, geometry));

  InternalMetric metric;
  ASSERT_EQ(coordinates.Metric(geometry, metric, message), Status::kOk) << message;
  const std::vector<double> cartesianGradient = {0.1, 0.2, 0.3, -0.1, -0.2, -0.3};
  std::vector<double> internal;
  ASSERT_EQ(coordinates.ToInternalGradient(metric, cartesianGradient, internal, message),
            Status::kOk)
      << message;
  EXPECT_EQ(internal, coordinates.ToInternalGradient(metric, cartesianGradient));

  std::vector<double> delocalised;
  ASSERT_EQ(coordinates.ToDelocalisedGradient(metric, cartesianGradient, delocalised, message),
            Status::kOk)
      << message;
  EXPECT_EQ(delocalised, coordinates.ToDelocalisedGradient(metric, cartesianGradient));

  std::vector<double> inverse;
  ASSERT_EQ(coordinates.ApplyGeneralisedInverse(metric, values, inverse, message), Status::kOk)
      << message;
  EXPECT_EQ(inverse, coordinates.ApplyGeneralisedInverse(metric, values));

  const std::uint64_t before = coordinates.ReferenceGeneration();
  ASSERT_EQ(coordinates.RefreshReferences(geometry, message), Status::kOk) << message;
  EXPECT_EQ(coordinates.ReferenceGeneration(), before + 1);
  coordinates.RefreshReferences(geometry);
  EXPECT_EQ(coordinates.ReferenceGeneration(), before + 2);
}

}  // namespace
}  // namespace procrustics
