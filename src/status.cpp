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
  }
  return "unknown";
}

}  // namespace procrustics
