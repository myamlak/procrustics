#include "procrustics/status.hpp"

namespace procrustics {

const char* StatusName(Status status) noexcept {
  switch (status) {
    case Status::kOk:
      return "ok";
    case Status::kInvalidArgument:
      return "invalid argument";
    case Status::kNotConverged:
      return "not converged";
    case Status::kSurfaceFailed:
      return "surface failed";
    case Status::kUnsupported:
      return "unsupported";
    case Status::kAllocationFailure:
      return "allocation failed";
  }
  return "unknown";
}

const char* ReasonId(Reason reason) noexcept {
  switch (reason) {
    case Reason::kNone:
      return "";
    case Reason::kStepLimit:
      return "procrustics.v1.minimize.step-limit";
    case Reason::kTrustCollapse:
      return "procrustics.v1.minimize.trust-collapse";
    case Reason::kGradientInconsistent:
      return "procrustics.v1.surface.gradient-inconsistent";
    case Reason::kSurfaceNotConverged:
      return "procrustics.v1.surface.not-converged";
    case Reason::kSurfaceError:
      return "procrustics.v1.surface.error";
    case Reason::kStartNotConverged:
      return "procrustics.v1.surface.start-not-converged";
    case Reason::kConstraintDependent:
      return "procrustics.v1.constraint.dependent";
    case Reason::kConstraintInfeasible:
      return "procrustics.v1.constraint.infeasible";
    case Reason::kConstraintDegenerate:
      return "procrustics.v1.constraint.degenerate";
    case Reason::kSymmetryInconsistent:
      return "procrustics.v1.symmetry.inconsistent";
    case Reason::kNonInvariantInternals:
      return "procrustics.v1.coordinates.non-invariant";
    case Reason::kTransitionStateUnsupported:
      return "procrustics.v1.target.transition-state";
    case Reason::kConstraintsUnsupported:
      return "procrustics.v1.lbfgs.constraints";
    case Reason::kInvalidInput:
      return "procrustics.v1.input.invalid";
    case Reason::kInvalidStart:
      return "procrustics.v1.minimize.invalid-start";
    case Reason::kEigenFailure:
      return "procrustics.v1.minimize.eigen-failure";
    case Reason::kThermoImaginaryMode:
      return "procrustics.v1.thermo.imaginary-mode";
    case Reason::kVpt2NotMinimum:
      return "procrustics.v1.vpt2.not-minimum";
    case Reason::kVpt2DegenerateModes:
      return "procrustics.v1.vpt2.degenerate-modes";
    case Reason::kRootLost:
      return "procrustics.v1.root.lost";
    case Reason::kAllocationFailure:
      return "procrustics.v1.memory.allocation-failure";
  }
  return "";
}

Status StatusOf(Reason reason) noexcept {
  switch (reason) {
    case Reason::kNone:
      return Status::kOk;
    case Reason::kStepLimit:
    case Reason::kTrustCollapse:
    case Reason::kEigenFailure:
    case Reason::kRootLost:
      return Status::kNotConverged;
    case Reason::kAllocationFailure:
      return Status::kAllocationFailure;
    case Reason::kGradientInconsistent:
    case Reason::kSurfaceNotConverged:
    case Reason::kSurfaceError:
    case Reason::kStartNotConverged:
      return Status::kSurfaceFailed;
    case Reason::kConstraintDependent:
    case Reason::kConstraintInfeasible:
    case Reason::kConstraintDegenerate:
    case Reason::kSymmetryInconsistent:
    case Reason::kNonInvariantInternals:
    case Reason::kInvalidInput:
    case Reason::kInvalidStart:
    case Reason::kThermoImaginaryMode:
    case Reason::kVpt2NotMinimum:
      return Status::kInvalidArgument;
    case Reason::kVpt2DegenerateModes:
      return Status::kUnsupported;
    case Reason::kTransitionStateUnsupported:
    case Reason::kConstraintsUnsupported:
      return Status::kUnsupported;
  }
  return Status::kOk;
}

}  // namespace procrustics
