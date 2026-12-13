#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

namespace procrustics {
namespace {

/// A surface with fixed results, used to pin the documented contract of the
/// interface before any implementation depends on it.
class FakeSurface final : public Surface {
 public:
  /// \param atomCount Atoms the surface accepts.
  /// \param servesHessian Whether the surface produces second derivatives.
  FakeSurface(std::size_t atomCount, bool servesHessian)
      : dimension_(3 * atomCount), servesHessian_(servesHessian) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    ++calls;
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
    if (request == Request::kHessian && !servesHessian_) {
      message = "this surface has no Hessian";
      return Status::kUnsupported;
    }
    point.energy = -1.0;
    point.converged = true;
    point.fulfilled = request & Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient.assign(dimension_, 0.5);
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian) && servesHessian_) {
      point.hessian.assign(dimension_ * dimension_, 0.25);
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    point.fingerprint = 42;
    return Status::kOk;
  }

  std::size_t calls = 0;

 private:
  std::size_t dimension_;
  bool servesHessian_;
};

}  // namespace

TEST(Status, EveryEnumeratorHasADistinctName) {
  const std::array<Status, 5> statuses = {Status::kOk, Status::kInvalidArgument,
                                          Status::kNotConverged, Status::kSurfaceFailed,
                                          Status::kUnsupported};
  for (Status status : statuses) {
    ASSERT_NE(StatusName(status), nullptr);
    EXPECT_GT(std::strlen(StatusName(status)), 0U);
  }
  for (std::size_t i = 0; i < statuses.size(); ++i) {
    for (std::size_t j = i + 1; j < statuses.size(); ++j) {
      EXPECT_STRNE(StatusName(statuses[i]), StatusName(statuses[j]));
    }
  }
}

TEST(Request, FlagsCombineAndTest) {
  const Request both = Request::kEnergy | Request::kGradient;
  EXPECT_TRUE(HasRequest(both, Request::kEnergy));
  EXPECT_TRUE(HasRequest(both, Request::kGradient));
  EXPECT_FALSE(HasRequest(both, Request::kHessian));
  EXPECT_EQ(both & Request::kGradient, Request::kGradient);
  EXPECT_EQ(both & Request::kHessian, Request::kNone);
  EXPECT_EQ(both | Request::kNone, both);
}

TEST(SurfaceContract, ProducesWhatItCanWhenEverythingIsServed) {
  FakeSurface surface(2, true);
  const std::array<double, 6> coordinates = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  const Status status = surface.Evaluate(
      coordinates, Request::kEnergy | Request::kGradient | Request::kHessian, point, message);
  ASSERT_EQ(status, Status::kOk);
  EXPECT_TRUE(message.empty());
  EXPECT_TRUE(point.converged);
  EXPECT_EQ(point.gradient.size(), 6U);
  EXPECT_EQ(point.hessian.size(), 36U);
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kEnergy));
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kGradient));
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kHessian));
  EXPECT_EQ(point.hessianSource, HessianSource::kAnalytic);
  EXPECT_EQ(point.fingerprint, 42U);
  EXPECT_EQ(surface.calls, 1U);
}

TEST(SurfaceContract, MissingHessianKeepsTheGradientAndRecordsWhatWasProduced) {
  FakeSurface surface(2, false);
  const std::array<double, 6> coordinates = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  const Status status =
      surface.Evaluate(coordinates, Request::kEnergy | Request::kGradient | Request::kHessian,
                       point, message);
  ASSERT_EQ(status, Status::kOk);
  EXPECT_TRUE(point.converged);
  EXPECT_EQ(point.gradient.size(), 6U);
  EXPECT_TRUE(point.hessian.empty());
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kEnergy));
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kGradient));
  EXPECT_FALSE(HasRequest(point.fulfilled, Request::kHessian));
}

TEST(SurfaceContract, HessianOnlyOnASurfaceWithoutOneIsUnsupported) {
  FakeSurface surface(2, false);
  const std::array<double, 6> coordinates = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  const Status status = surface.Evaluate(coordinates, Request::kHessian, point, message);
  EXPECT_EQ(status, Status::kUnsupported);
  EXPECT_FALSE(message.empty());
}

TEST(SurfaceContract, EmptyRequestIsRefused) {
  FakeSurface surface(2, true);
  const std::array<double, 6> coordinates = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  const Status status = surface.Evaluate(coordinates, Request::kNone, point, message);
  EXPECT_EQ(status, Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());
}

TEST(SurfaceContract, WrongCoordinateCountIsRefused) {
  FakeSurface surface(2, true);
  const std::array<double, 3> coordinates = {0.0, 0.0, 0.0};
  SurfacePoint point;
  std::string message;
  const Status status = surface.Evaluate(coordinates, Request::kEnergy, point, message);
  EXPECT_EQ(status, Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());
}

}  // namespace procrustics
