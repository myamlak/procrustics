#include "procrustics/finite_difference.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "allocation_guard.hpp"

namespace procrustics {

FiniteDifferenceSurface::FiniteDifferenceSurface(Surface& inner, double step)
    : _inner(inner), _step(step) {}

std::size_t FiniteDifferenceSurface::InnerGradientCalls() const noexcept {
  return _gradientCalls;
}

double FiniteDifferenceSurface::Step() const noexcept { return _step; }

Status FiniteDifferenceSurface::Evaluate(std::span<const double> coordinates, Request request,
                                         SurfacePoint& point, std::string& message) {
  return detail::GuardAllocation(&message, [&]() -> Status {
  if (_step <= 0.0) {
    message = "finite-difference surface: the step must be positive";
    return Status::kInvalidArgument;
  }
  if (!HasRequest(request, Request::kHessian)) {
    if (HasRequest(request, Request::kGradient)) {
      ++_gradientCalls;
    }
    return _inner.Evaluate(coordinates, request, point, message);
  }

  // The centre evaluation serves the energy, the requested gradient and the
  // converged flag; the Hessian's columns come from displaced gradients.
  ++_gradientCalls;
  SurfacePoint centre;
  std::string centreMessage;
  const Status centreStatus =
      _inner.Evaluate(coordinates, Request::kEnergy | Request::kGradient, centre, centreMessage);
  if (centreStatus != Status::kOk) {
    message = centreMessage;
    return centreStatus;
  }
  if (!HasRequest(centre.fulfilled, Request::kGradient) ||
      centre.gradient.size() != coordinates.size()) {
    message = "finite-difference surface: the inner surface did not produce a gradient";
    return Status::kUnsupported;
  }
  if (!centre.converged) {
    message = "finite-difference surface: the inner surface did not converge at the centre";
    point = centre;
    point.converged = false;
    point.fulfilled = centre.fulfilled & request;
    point.hessian.clear();
    return Status::kOk;
  }

  const std::size_t dimension = coordinates.size();
  std::vector<double> hessian(dimension * dimension, 0.0);
  std::vector<double> displaced(coordinates.begin(), coordinates.end());
  bool converged = true;
  for (std::size_t j = 0; j < dimension; ++j) {
    displaced[j] += _step;
    ++_gradientCalls;
    SurfacePoint plus;
    std::string plusMessage;
    const Status plusStatus = _inner.Evaluate(displaced, Request::kGradient, plus, plusMessage);
    displaced[j] -= 2.0 * _step;
    ++_gradientCalls;
    SurfacePoint minus;
    std::string minusMessage;
    const Status minusStatus = _inner.Evaluate(displaced, Request::kGradient, minus, minusMessage);
    displaced[j] += _step;
    if (plusStatus != Status::kOk) {
      message = plusMessage;
      return plusStatus;
    }
    if (minusStatus != Status::kOk) {
      message = minusMessage;
      return minusStatus;
    }
    if (!HasRequest(plus.fulfilled, Request::kGradient) ||
        !HasRequest(minus.fulfilled, Request::kGradient) ||
        plus.gradient.size() != dimension || minus.gradient.size() != dimension) {
      message = "finite-difference surface: a displaced evaluation did not produce a gradient";
      return Status::kUnsupported;
    }
    if (!plus.converged || !minus.converged) {
      converged = false;
    }
    for (std::size_t i = 0; i < dimension; ++i) {
      hessian[i * dimension + j] = (plus.gradient[i] - minus.gradient[i]) / (2.0 * _step);
    }
  }

  // The Hessian of a scalar field is symmetric; averaging against rounding
  // makes the wrapper's output exactly symmetric.
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = i + 1; j < dimension; ++j) {
      const double average =
          0.5 * (hessian[i * dimension + j] + hessian[j * dimension + i]);
      hessian[i * dimension + j] = average;
      hessian[j * dimension + i] = average;
    }
  }

  point = SurfacePoint{};
  point.energy = centre.energy;
  point.converged = converged;
  point.fingerprint = centre.fingerprint;
  point.fulfilled = request & Request::kEnergy;
  point.fulfilled = point.fulfilled | Request::kHessian;
  point.hessian = std::move(hessian);
  point.hessianSource = HessianSource::kFiniteDifference;
  if (HasRequest(request, Request::kGradient)) {
    point.gradient = centre.gradient;
    point.fulfilled = point.fulfilled | Request::kGradient;
  }
  return Status::kOk;
  });
}

}  // namespace procrustics
