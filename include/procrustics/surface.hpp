#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "procrustics/status.hpp"

/// \file
/// The surface seam: what an optimiser asks of whatever computes energies.
/// \ingroup procrustics-core

namespace procrustics {

/// Where a Hessian came from.
///
/// Carried as data rather than left to prose so that a record can state the
/// provenance of every Hessian an optimisation used.
/// \ingroup procrustics-core
enum class HessianSource : std::uint8_t {
  /// A second derivative evaluated directly by the surface.
  kAnalytic = 0,
  /// A finite difference of gradients the surface itself evaluated.
  kFiniteDifference = 1,
  /// A model Hessian, or the optimiser's own updated Hessian.
  kModel = 2,
};

/// What one evaluation produced at one geometry.
///
/// Units and layout, the same at every entry point of the library:
/// - Coordinates are Cartesian, in Bohr, atom-major: entry 3*i + d is
///   direction d of atom i, and the caller's atom order is never permuted.
/// - The energy is in Hartree, the gradient in Hartree/Bohr and the Hessian
///   in Hartree/Bohr^2.
/// - The gradient holds 3N values; the Hessian holds 3N x 3N values,
///   row-major.
///
/// Which results are present is stated twice on purpose: a field carries
/// values exactly when it was asked for and produced, and fulfilled names
/// what the implementation actually returned, so a caller can tell "not
/// requested" from "requested and dropped".
/// \ingroup procrustics-core
struct SurfacePoint {
  /// Electronic energy in Hartree.
  double energy = 0.0;
  /// Gradient in Hartree/Bohr, 3N values, atom-major; empty unless the
  /// request asked for it and the implementation produced it.
  std::vector<double> gradient;
  /// Hessian in Hartree/Bohr^2, 3N x 3N values, row-major, atom-major; empty
  /// unless the request asked for it and the implementation produced it.
  std::vector<double> hessian;
  /// Which of the requested results this evaluation produced.
  Request fulfilled = Request::kNone;
  /// Whether the underlying computation converged at this geometry. A
  /// geometry whose computation did not converge carries numbers that must
  /// not be used; an implementation may leave the numeric fields empty in
  /// that case.
  bool converged = false;
  /// The surface's own identifier for the state this evaluation belongs to.
  /// Opaque to the library: an implementation that keeps state (a warm
  /// started wavefunction, a cached displacement) fills it so that records
  /// can attribute a point; the optimiser copies it into its step records
  /// and never interprets it. A stateless surface leaves it zero.
  std::uint64_t fingerprint = 0;
  /// Where the Hessian came from, when fulfilled includes Request::kHessian.
  HessianSource hessianSource = HessianSource::kModel;
};

/// The seam between the optimiser and whatever computes energies.
///
/// The optimiser knows exactly this much: it can ask for an energy, a
/// gradient and a Hessian at a Cartesian geometry. It never learns whether
/// what answers is a model function, a finite-difference wrapper or an
/// electronic-structure program, and it shares no type with any of them
/// beyond this header.
///
/// An implementation that owns state (orbitals, a warm start, previous
/// solutions) warm-starts each evaluation from it, which is why Evaluate is
/// not const.
/// \ingroup procrustics-core
class Surface {
 public:
  /// Required for an interface held and destroyed through a base pointer.
  virtual ~Surface() = default;

  /// Evaluates the requested results at one geometry.
  ///
  /// \param coordinates Cartesian coordinates in Bohr, atom-major, 3N
  /// values. The size must agree with the surface's atom count.
  /// \param request Which results to produce; the empty request is refused.
  /// \param point Receives the results. The energy is always present when
  /// the call returns Status::kOk; a requested quantity the implementation
  /// refused is absent from both the field and SurfacePoint::fulfilled.
  /// \param message Receives a human-readable explanation on a non-ok
  /// status, and may carry a non-fatal note on Status::kOk. The caller
  /// supplies it and it is overwritten, never appended to.
  /// \returns Status::kOk when the implementation produced what it could
  /// (its fulfilled field names exactly what that was); Status::kUnsupported
  /// when it refuses the whole request by name (for example a Hessian-only
  /// request on a surface with no second derivatives), in which case the
  /// point is unspecified; Status::kInvalidArgument when the coordinates do
  /// not match the surface's atom count; Status::kSurfaceFailed when the
  /// computation failed.
  virtual Status Evaluate(std::span<const double> coordinates, Request request,
                          SurfacePoint& point, std::string& message) = 0;
};

}  // namespace procrustics
