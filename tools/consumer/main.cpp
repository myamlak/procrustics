// The out-of-tree consumer probe: it uses the installed procrustics package
// through its public headers only, implements the surface seam the way an
// electronic-structure program would, and checks that an evaluation made
// through the interface carries the values the contract promises.

#include <array>
#include <cstdio>
#include <span>
#include <string>

#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

namespace {

/// A surface with a constant energy and a linear gradient: the smallest
/// thing that exercises every public type at once.
class LinearSurface final : public procrustics::Surface {
 public:
  procrustics::Status Evaluate(std::span<const double> coordinates,
                               procrustics::Request request, procrustics::SurfacePoint& point,
                               std::string& message) override {
    point = procrustics::SurfacePoint{};
    message.clear();
    if (coordinates.size() != 3) {
      message = "this surface holds one atom";
      return procrustics::Status::kInvalidArgument;
    }
    if (request == procrustics::Request::kNone) {
      message = "the empty request asks for nothing";
      return procrustics::Status::kInvalidArgument;
    }
    point.energy = coordinates[0];
    point.converged = true;
    point.fulfilled = request & procrustics::Request::kEnergy;
    if (procrustics::HasRequest(request, procrustics::Request::kGradient)) {
      point.gradient = {1.0, 0.0, 0.0};
      point.fulfilled = point.fulfilled | procrustics::Request::kGradient;
    }
    if (procrustics::HasRequest(request, procrustics::Request::kHessian)) {
      point.hessian.assign(9, 0.0);
      point.fulfilled = point.fulfilled | procrustics::Request::kHessian;
      point.hessianSource = procrustics::HessianSource::kAnalytic;
    }
    return procrustics::Status::kOk;
  }
};

}  // namespace

int main() {
  LinearSurface surface;
  const std::array<double, 3> coordinates = {2.0, 0.0, 0.0};
  procrustics::SurfacePoint point;
  std::string message;
  const procrustics::Status status = surface.Evaluate(
      coordinates,
      procrustics::Request::kEnergy | procrustics::Request::kGradient,
      point, message);
  if (status != procrustics::Status::kOk || !point.converged) {
    std::fprintf(stderr, "procrustics consumer failed: %s\n", message.c_str());
    return 1;
  }
  if (!procrustics::HasRequest(point.fulfilled, procrustics::Request::kGradient) ||
      point.gradient.size() != 3 || point.energy != 2.0) {
    std::fprintf(stderr, "procrustics consumer received an incomplete point\n");
    return 1;
  }
  std::printf("%s energy %.17g gradient %.17g\n", procrustics::StatusName(status), point.energy,
              point.gradient[0]);
  return 0;
}
