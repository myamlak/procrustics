#pragma once

#include <cstddef>
#include <span>
#include <string>

#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

/// \file
/// A surface that serves Hessians by finite differences of another surface's
/// gradients.
/// \ingroup procrustics-optimizer

namespace procrustics {

/// Wraps a surface that answers energies and gradients and adds second
/// derivatives by central differences of the gradient.
///
/// Every request without a Hessian is passed to the inner surface unchanged,
/// so the wrapper never changes a number it does not have to. A Hessian
/// request costs one centre evaluation plus two gradient evaluations per
/// Cartesian coordinate (2 x 3N); the energy and gradient of the returned
/// point are the inner surface's own at the centre, so the point is the same
/// number the inner surface would have given.
///
/// The step is in Bohr; 1e-3 is the design's default, at which a Hessian from
/// gradients agrees with the analytic one to a few 1e-5 of the largest matrix
/// element on the smooth model surfaces. A displaced evaluation that fails
/// returns its status; one that does not converge returns the point with
/// converged false, whose numbers the caller must not use.
/// \ingroup procrustics-optimizer
class FiniteDifferenceSurface final : public Surface {
 public:
  /// \param inner The surface that answers energy and gradient. It must
  /// outlive the wrapper.
  /// \param step The central-difference step, in Bohr; must be positive.
  explicit FiniteDifferenceSurface(Surface& inner, double step = 1e-3);

  /// Evaluates the request; a Hessian is differentiated from the inner
  /// surface's gradients and marked with HessianSource::kFiniteDifference.
  ///
  /// \param coordinates 3N Cartesian coordinates in Bohr.
  /// \param request Which results to produce; the empty request is refused.
  /// \param point Receives the results.
  /// \param message Receives an explanation on a non-ok status.
  /// \returns Status::kOk when the results were produced; the inner surface's
  /// status when a passed-through request or a displaced evaluation fails;
  /// Status::kUnsupported when a Hessian is requested and the inner surface
  /// does not produce gradients; Status::kInvalidArgument when the step is
  /// not positive.
  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override;

  /// The inner surface's gradient-producing evaluations spent so far: one per
  /// passed-through gradient request, and one centre plus 2 x 3N per Hessian.
  /// \returns The count.
  std::size_t InnerGradientCalls() const noexcept;

  /// The central-difference step, in Bohr.
  /// \returns The step.
  double Step() const noexcept;

 private:
  Surface& _inner;
  double _step;
  std::size_t _gradientCalls = 0;
};

}  // namespace procrustics
