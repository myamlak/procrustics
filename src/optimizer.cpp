#include "procrustics/optimizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "procrustics/coordinates.hpp"
#include "procrustics/finite_difference.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {

Criteria CriteriaFor(Profile profile) noexcept {
  switch (profile) {
    case Profile::kLoose:
      return Criteria{2.5e-3, 1.7e-3, 1.0e-2, 6.7e-3, 2.5e-5};
    case Profile::kDefault:
      return Criteria{4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3, 1e-6};
    case Profile::kTight:
      return Criteria{1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5, 1e-8};
    case Profile::kVeryTight:
      return Criteria{2.0e-6, 1.0e-6, 6.0e-6, 4.0e-6, 1e-10};
    case Profile::kCustom:
      return Criteria{};
  }
  return Criteria{};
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
      return Status::kNotConverged;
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
      return Status::kInvalidArgument;
    case Reason::kTransitionStateUnsupported:
    case Reason::kConstraintsUnsupported:
      return Status::kUnsupported;
  }
  return Status::kOk;
}

namespace {

// --- The rigid-body projector ----------------------------------------------

/// Three translations and up to three rotations about the centroid, as an
/// orthonormal set; a degree of freedom the geometry does not have (the
/// rotation of one atom, one of the two of a linear molecule) is dropped.
class RigidProjector {
 public:
  explicit RigidProjector(std::span<const double> coordinates) {
    const std::size_t atoms = coordinates.size() / 3;
    std::vector<double> centroid(3, 0.0);
    for (std::size_t a = 0; a < atoms; ++a) {
      for (std::size_t d = 0; d < 3; ++d) {
        centroid[d] += coordinates[3 * a + d];
      }
    }
    for (double& value : centroid) {
      value /= static_cast<double>(atoms);
    }
    for (std::size_t d = 0; d < 3; ++d) {
      std::vector<double> translation(coordinates.size(), 0.0);
      for (std::size_t a = 0; a < atoms; ++a) {
        translation[3 * a + d] = 1.0;
      }
      OrthonormaliseAgainst(translation);
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const std::size_t u = (axis + 1) % 3;
      const std::size_t v = (axis + 2) % 3;
      std::vector<double> rotation(coordinates.size(), 0.0);
      for (std::size_t a = 0; a < atoms; ++a) {
        const double ru = coordinates[3 * a + u] - centroid[u];
        const double rv = coordinates[3 * a + v] - centroid[v];
        rotation[3 * a + u] = -rv;
        rotation[3 * a + v] = ru;
      }
      OrthonormaliseAgainst(rotation);
    }
  }

  /// Removes the rigid-body components of a 3N vector in place.
  void Project(std::span<double> vector) const {
    for (const auto& axis : basis_) {
      double projection = 0.0;
      for (std::size_t i = 0; i < vector.size(); ++i) {
        projection += axis[i] * vector[i];
      }
      for (std::size_t i = 0; i < vector.size(); ++i) {
        vector[i] -= projection * axis[i];
      }
    }
  }

  /// The number of rigid-body degrees of freedom removed.
  std::size_t Count() const noexcept { return basis_.size(); }

 private:
  void OrthonormaliseAgainst(std::vector<double>& candidate) {
    for (const auto& axis : basis_) {
      double projection = 0.0;
      for (std::size_t i = 0; i < candidate.size(); ++i) {
        projection += axis[i] * candidate[i];
      }
      for (std::size_t i = 0; i < candidate.size(); ++i) {
        candidate[i] -= projection * axis[i];
      }
    }
    double norm = 0.0;
    for (double value : candidate) {
      norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm < 1e-8) {
      return;
    }
    for (double& value : candidate) {
      value /= norm;
    }
    basis_.push_back(std::move(candidate));
  }

  std::vector<std::vector<double>> basis_;
};

// --- The Lindh model Hessian ------------------------------------------------

int LindhRow(int atomicNumber) { return atomicNumber <= 2 ? 0 : (atomicNumber <= 10 ? 1 : 2); }

constexpr double kLindhAlpha[3][3] = {{1.0, 0.3949, 0.3949},
                                      {0.3949, 0.28, 0.28},
                                      {0.3949, 0.28, 0.28}};
constexpr double kLindhReference[3][3] = {{1.35, 2.10, 2.53},
                                          {2.10, 2.87, 3.40},
                                          {2.53, 3.40, 3.40}};

double LindhDamping(int left, int right, double distanceSquared) {
  const int row = LindhRow(left);
  const int column = LindhRow(right);
  return std::exp(kLindhAlpha[row][column] *
                  (kLindhReference[row][column] * kLindhReference[row][column] - distanceSquared));
}

double DistanceSquared(std::span<const double> positions, std::size_t i, std::size_t j) {
  const double dx = positions[3 * i + 0] - positions[3 * j + 0];
  const double dy = positions[3 * i + 1] - positions[3 * j + 1];
  const double dz = positions[3 * i + 2] - positions[3 * j + 2];
  return dx * dx + dy * dy + dz * dz;
}

/// The kind-free model Hessian (the design's kUnit) in primitive space: bond
/// 0.5, angle and linear bend 0.2, dihedral 0.1, and the Cartesian and
/// rigid-body coordinates 1.0, Eh/Bohr^2 on the diagonal. The constants are
/// the v1 model's; the design's prose gives the rigid coordinates the 0.05 of
/// the Lindh model, but the LJ gates are measured with 1.0.
std::vector<double> UnitModelHessian(const InternalCoordinates& coordinates) {
  const std::size_t n = coordinates.PrimitiveCount();
  std::vector<double> hessian(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double bar = 1.0;
    switch (coordinates.Primitives()[i].kind) {
      case PrimitiveKind::kBond:
      case PrimitiveKind::kInterFragmentBond:
        bar = 0.5;
        break;
      case PrimitiveKind::kAngle:
      case PrimitiveKind::kLinearBendX:
      case PrimitiveKind::kLinearBendY:
        bar = 0.2;
        break;
      case PrimitiveKind::kDihedral:
        bar = 0.1;
        break;
      case PrimitiveKind::kCartesian:
      case PrimitiveKind::kTranslation:
      case PrimitiveKind::kRotation:
      case PrimitiveKind::kLinearRotation:
        bar = 1.0;
        break;
    }
    hessian[i * n + i] = bar;
  }
  return hessian;
}

std::vector<double> ModelHessian(const InternalCoordinates& coordinates,
                                 std::span<const int> atomicNumbers,
                                 std::span<const double> positions) {
  const std::size_t n = coordinates.PrimitiveCount();
  std::vector<double> constants(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    const Primitive& primitive = coordinates.Primitives()[r];
    const auto& atoms = primitive.atoms;
    double constant = 0.0;
    switch (primitive.kind) {
      case PrimitiveKind::kBond:
      case PrimitiveKind::kInterFragmentBond: {
        constant = 0.45 * LindhDamping(atomicNumbers[atoms[0]], atomicNumbers[atoms[1]],
                                       DistanceSquared(positions, atoms[0], atoms[1]));
        if (primitive.kind == PrimitiveKind::kInterFragmentBond) {
          constant = std::max(constant, 0.02);
        }
        constant = std::max(constant, 1e-3);
        break;
      }
      case PrimitiveKind::kAngle:
      case PrimitiveKind::kLinearBendX:
      case PrimitiveKind::kLinearBendY: {
        constant = 0.15 * LindhDamping(atomicNumbers[atoms[0]], atomicNumbers[atoms[1]],
                                       DistanceSquared(positions, atoms[0], atoms[1])) *
                   LindhDamping(atomicNumbers[atoms[1]], atomicNumbers[atoms[2]],
                                DistanceSquared(positions, atoms[1], atoms[2]));
        constant = std::max(constant, 1e-3);
        break;
      }
      case PrimitiveKind::kDihedral: {
        constant = 0.005 * LindhDamping(atomicNumbers[atoms[0]], atomicNumbers[atoms[1]],
                                        DistanceSquared(positions, atoms[0], atoms[1])) *
                   LindhDamping(atomicNumbers[atoms[1]], atomicNumbers[atoms[2]],
                                DistanceSquared(positions, atoms[1], atoms[2])) *
                   LindhDamping(atomicNumbers[atoms[2]], atomicNumbers[atoms[3]],
                                DistanceSquared(positions, atoms[2], atoms[3]));
        constant = std::max(constant, 5e-4);
        break;
      }
      case PrimitiveKind::kCartesian:
      case PrimitiveKind::kTranslation:
      case PrimitiveKind::kRotation:
      case PrimitiveKind::kLinearRotation: {
        // The design's constant for the rigid-body coordinates.
        constant = 0.05;
        break;
      }
    }
    constants[r] = constant;
  }
  std::vector<double> hessian(n * n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    hessian[r * n + r] = constants[r];
  }
  return hessian;
}

// --- Small dense algebra ----------------------------------------------------

double Dot(std::span<const double> left, std::span<const double> right) {
  double sum = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    sum += left[i] * right[i];
  }
  return sum;
}

double NormOf(std::span<const double> vector) { return std::sqrt(Dot(vector, vector)); }

struct RfoStep {
  std::vector<double> step;
  double predicted = 0.0;
  std::size_t negative = 0;
  bool ok = true;  ///< Every eigen-decomposition it rests on converged.
};

/// The restricted-step rational function optimisation step.
///
/// The step is the lowest eigenvector of the augmented Hessian [[H, g], [g^T,
/// 0]], scaled by its last component; when that step exceeds the trust radius
/// it is replaced by s(lambda) = -V (f / (w - lambda)) with lambda below the
/// lowest eigenvalue, bisected until |s(lambda)| equals the radius.
RfoStep RestrictedStep(const std::vector<double>& hessian, const std::vector<double>& gradient,
                       std::size_t n, double radius) {
  RfoStep out;
  out.step.assign(n, 0.0);
  if (n == 0) {
    return out;
  }
  std::vector<double> matrix = hessian;
  std::vector<double> eigenvalues;
  std::vector<double> eigenvectors;
  if (!internal::SymmetricEigen(matrix, n, eigenvalues, eigenvectors)) {
    out.ok = false;
    return out;
  }
  for (double eigenvalue : eigenvalues) {
    if (eigenvalue < 0.0) {
      ++out.negative;
    }
  }
  std::vector<double> projectedGradient(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      sum += eigenvectors[i * n + k] * gradient[i];
    }
    projectedGradient[k] = sum;
  }

  std::vector<double> step(n, 0.0);
  const std::size_t augmented = n + 1;
  std::vector<double> augmentedMatrix(augmented * augmented, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      augmentedMatrix[i * augmented + j] = hessian[i * n + j];
    }
    augmentedMatrix[i * augmented + n] = gradient[i];
    augmentedMatrix[n * augmented + i] = gradient[i];
  }
  std::vector<double> augmentedValues;
  std::vector<double> augmentedVectors;
  if (!internal::SymmetricEigen(augmentedMatrix, augmented, augmentedValues, augmentedVectors)) {
    out.ok = false;
    return out;
  }
  const double last = augmentedVectors[n * augmented + 0];
  if (std::abs(last) > 1e-300) {
    for (std::size_t i = 0; i < n; ++i) {
      step[i] = augmentedVectors[i * augmented + 0] / last;
    }
  }

  if (NormOf(step) <= radius) {
    out.step = std::move(step);
  } else {
    double low = -1e6;
    double high = std::min(eigenvalues[0], 0.0) - 1e-12;
    for (int iteration = 0; iteration < 200; ++iteration) {
      const double middle = 0.5 * (low + high);
      double norm = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        const double coefficient = projectedGradient[k] / (eigenvalues[k] - middle);
        norm += coefficient * coefficient;
      }
      if (std::sqrt(norm) > radius) {
        high = middle;
      } else {
        low = middle;
      }
    }
    std::vector<double> coefficients(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      coefficients[k] = -projectedGradient[k] / (eigenvalues[k] - low);
    }
    const double norm = NormOf(coefficients);
    if (norm > 0.0) {
      for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
          sum += eigenvectors[i * n + k] * coefficients[k];
        }
        out.step[i] = sum * radius / norm;
      }
    }
  }

  out.predicted = Dot(gradient, out.step);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      sum += hessian[i * n + j] * out.step[j];
    }
    out.predicted += 0.5 * out.step[i] * sum;
  }
  return out;
}

/// The BFGS update H <- H + yy^T/(s.y) - Hs Hs^T/(s.Hs); false (and no
/// change) when the curvature pair fails the positivity test.
bool BfgsUpdate(std::vector<double>& hessian, const std::vector<double>& s,
                const std::vector<double>& y, std::size_t n) {
  const double sy = Dot(s, y);
  // The skip test is relative: s.y <= 1e-8 |s| |y|. An absolute 1e-12 skips
  // almost every update once the steps are small (192 of 200 on LJ13 in the
  // design's measurement), freezing the Hessian far from the minimum.
  if (sy <= 1e-8 * NormOf(s) * NormOf(y) || sy <= 0.0) {
    return false;
  }
  std::vector<double> hs(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      sum += hessian[i * n + j] * s[j];
    }
    hs[i] = sum;
  }
  const double sHs = Dot(s, hs);
  if (sHs <= 0.0) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      hessian[i * n + j] += y[i] * y[j] / sy - hs[i] * hs[j] / sHs;
    }
  }
  return true;
}

struct HessianEigen {
  std::vector<double> values;
  std::vector<double> vectors;  // columns
  std::size_t negative = 0;
  bool ok = true;  ///< The decomposition converged.
};

/// Eigen-decomposition of a step-basis Hessian, with its negative count.
///
/// An eigenvalue counts as negative only below -1e-8 times the largest
/// magnitude, so a rounding-level zero mode (a rigid motion, a flat internal
/// direction) is never mistaken for curvature.
HessianEigen Decompose(const std::vector<double>& hessian, std::size_t n) {
  HessianEigen out;
  std::vector<double> matrix = hessian;
  out.ok = internal::SymmetricEigen(matrix, n, out.values, out.vectors);
  if (!out.ok) {
    return out;
  }
  double largest = 1.0;
  for (double value : out.values) {
    largest = std::max(largest, std::abs(value));
  }
  for (double value : out.values) {
    if (value < -1e-8 * largest) {
      ++out.negative;
    }
  }
  return out;
}

/// The partitioned RFO step for a first-order saddle (Baker 1986): the
/// followed mode is maximised with lambda_p = (b + sqrt(b^2 + 4 F^2)) / 2,
/// the remaining block is minimised with its own RFO shift, and the step is
/// scaled to the trust radius when it exceeds it.
///
/// The scaling follows the reference prototype: the whole step is scaled
/// radially, without the RFO eigenvector's own normalisation factor, which is
/// deferred.
RfoStep SaddleStep(const HessianEigen& eigen, const std::vector<double>& gradient,
                   std::size_t n, double radius, std::size_t followed) {
  RfoStep out;
  out.step.assign(n, 0.0);
  out.negative = eigen.negative;
  if (n == 0) {
    return out;
  }
  const auto& w = eigen.values;
  const auto& v = eigen.vectors;
  std::vector<double> f(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      sum += v[i * n + k] * gradient[i];
    }
    f[k] = sum;
  }
  // The remaining block's RFO shift: the lowest eigenvalue of the augmented
  // Hessian of the others (diagonal in this basis).
  const std::size_t m = n - 1;
  std::vector<double> augmented((m + 1) * (m + 1), 0.0);
  std::vector<std::size_t> others;
  others.reserve(m);
  for (std::size_t k = 0; k < n; ++k) {
    if (k != followed) {
      others.push_back(k);
    }
  }
  for (std::size_t a = 0; a < m; ++a) {
    augmented[a * (m + 1) + a] = w[others[a]];
    augmented[a * (m + 1) + m] = f[others[a]];
    augmented[m * (m + 1) + a] = f[others[a]];
  }
  std::vector<double> augmentedValues;
  std::vector<double> augmentedVectors;
  if (!internal::SymmetricEigen(augmented, m + 1, augmentedValues, augmentedVectors)) {
    out.ok = false;
    return out;
  }
  const double shiftMin = augmentedValues[0];
  const double shiftMax = 0.5 * w[followed] +
                          0.5 * std::sqrt(w[followed] * w[followed] +
                                          4.0 * f[followed] * f[followed]);
  std::vector<double> coefficients(n, 0.0);
  const double denominator = w[followed] - shiftMax;
  coefficients[followed] = std::abs(denominator) > 1e-14 ? -f[followed] / denominator : 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    if (k == followed) {
      continue;
    }
    const double difference = w[k] - shiftMin;
    coefficients[k] = std::abs(difference) > 1e-14 ? -f[k] / difference : 0.0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      sum += v[i * n + k] * coefficients[k];
    }
    out.step[i] = sum;
  }
  const double norm = NormOf(out.step);
  if (norm > radius && norm > 0.0) {
    for (double& value : out.step) {
      value *= radius / norm;
    }
  }
  out.predicted = Dot(gradient, out.step);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      sum += w[k] * v[i * n + k] * coefficients[k];
    }
    out.predicted += 0.5 * out.step[i] * sum;
  }
  return out;
}

/// The Bofill update (Bofill 1994): a convex blend of the MS and PSB updates
/// that keeps a negative eigenvalue alive.
bool BofillUpdate(std::vector<double>& hessian, const std::vector<double>& s,
                  const std::vector<double>& y, std::size_t n) {
  const double ss = Dot(s, s);
  if (ss < 1e-20) {
    return false;
  }
  std::vector<double> hs(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      sum += hessian[i * n + j] * s[j];
    }
    hs[i] = sum;
  }
  std::vector<double> xi(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    xi[i] = y[i] - hs[i];
  }
  const double sxi = Dot(s, xi);
  const double xixi = Dot(xi, xi);
  if (xixi < 1e-30) {
    return false;
  }
  const double phi = (sxi * sxi) / (ss * xixi);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double ms = std::abs(sxi) > 1e-14 ? xi[i] * xi[j] / sxi : 0.0;
      const double psb = (xi[i] * s[j] + s[i] * xi[j]) / ss -
                         sxi * s[i] * s[j] / (ss * ss);
      hessian[i * n + j] += phi * ms + (1.0 - phi) * psb;
    }
  }
  return true;
}

struct Measurements {
  double maxForce = 0.0;
  double rmsForce = 0.0;
  double maxStep = 0.0;
  double rmsStep = 0.0;
};

Measurements Measure(std::span<const double> projectedGradient, bool haveStep,
                     std::span<const double> cartesianStep) {
  Measurements measurements;
  double squares = 0.0;
  for (double value : projectedGradient) {
    measurements.maxForce = std::max(measurements.maxForce, std::abs(value));
    squares += value * value;
  }
  if (!projectedGradient.empty()) {
    measurements.rmsForce = std::sqrt(squares / static_cast<double>(projectedGradient.size()));
  }
  if (haveStep && !cartesianStep.empty()) {
    squares = 0.0;
    for (double value : cartesianStep) {
      measurements.maxStep = std::max(measurements.maxStep, std::abs(value));
      squares += value * value;
    }
    measurements.rmsStep = std::sqrt(squares / static_cast<double>(cartesianStep.size()));
  }
  return measurements;
}

bool Converged(const Measurements& measurements, const Criteria& criteria, bool haveStep,
               double energyChange) {
  if (measurements.maxForce > criteria.maxForce || measurements.rmsForce > criteria.rmsForce) {
    return false;
  }
  if (!haveStep) {
    return false;
  }
  const bool stepPass = measurements.maxStep <= criteria.maxStep &&
                        measurements.rmsStep <= criteria.rmsStep &&
                        std::abs(energyChange) <= std::max(criteria.energyChange, 1e-12);
  return stepPass || measurements.maxForce < criteria.maxForce / 100.0;
}

/// Whether the surface's gradient agrees with a central difference of its
/// energy along a step. Two energy evaluations, spent only on the failure
/// path; an evaluation that cannot be made counts as consistent.
bool DirectionalCheck(Surface& surface, std::span<const double> coordinates,
                      std::span<const double> gradient, std::span<const double> step,
                      std::size_t& surfaceCalls, DirectionalTest& directional,
                      std::string& message) {
  std::vector<double> direction(step.begin(), step.end());
  const double norm = NormOf(direction);
  if (norm == 0.0) {
    return true;
  }
  for (double& value : direction) {
    value /= norm;
  }
  constexpr double kStep = 1e-3;
  std::vector<double> plus(coordinates.begin(), coordinates.end());
  std::vector<double> minus(coordinates.begin(), coordinates.end());
  for (std::size_t i = 0; i < plus.size(); ++i) {
    plus[i] += kStep * direction[i];
    minus[i] -= kStep * direction[i];
  }
  std::string text;
  SurfacePoint pointPlus;
  SurfacePoint pointMinus;
  ++surfaceCalls;
  if (surface.Evaluate(plus, Request::kEnergy, pointPlus, text) != Status::kOk) {
    return true;
  }
  ++surfaceCalls;
  if (surface.Evaluate(minus, Request::kEnergy, pointMinus, text) != Status::kOk) {
    return true;
  }
  const double finiteDifference = (pointPlus.energy - pointMinus.energy) / (2.0 * kStep);
  const double analytic = Dot(gradient, direction);
  const bool consistent =
      (finiteDifference == 0.0 && analytic == 0.0) ||
      (std::signbit(finiteDifference) == std::signbit(analytic) &&
       std::abs(finiteDifference - analytic) <= 0.05 * std::abs(finiteDifference) + 1e-6);
  directional.analytic = analytic;
  directional.centralDifference = finiteDifference;
  directional.step = kStep;
  directional.consistent = consistent;
  if (!consistent) {
    message = "the gradient disagrees with a central difference of the energy along the step: "
              "g.p = " +
              std::to_string(analytic) + ", finite difference = " + std::to_string(finiteDifference);
  }
  return consistent;
}

}  // namespace

namespace {

/// Whether every value is finite.
bool AllFinite(std::span<const double> values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

/// The internal Hessian of a caller-supplied Cartesian Hessian, transformed
/// with the K term: H_q = G^- B (H_x - K) B^T G^- with K = sum_r g_r d2q_r,
/// the internal gradient contracted with every primitive's Cartesian second
/// derivative. The result is checked symmetric at 1e-10 relative.
Status InternalHessianFromCartesian(const InternalCoordinates& internals,
                                    std::span<const double> coordinates,
                                    std::span<const double> cartesianGradient,
                                    std::span<const double> cartesianHessian,
                                    std::vector<double>& out, std::string& message) {
  InternalMetric metric;
  Status metricStatus = internals.Metric(coordinates, metric, message);
  if (metricStatus != Status::kOk) {
    return metricStatus;
  }
  const std::size_t n = internals.PrimitiveCount();
  const std::size_t dimension = coordinates.size();
  const std::vector<double> internalGradient =
      internals.ToInternalGradient(metric, cartesianGradient);
  // K = sum_r g_r d2q_r.
  std::vector<double> k(dimension * dimension, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    if (internalGradient[r] == 0.0) {
      continue;
    }
    const std::vector<double> second = internals.SecondDerivative(r, coordinates);
    for (std::size_t i = 0; i < dimension * dimension; ++i) {
      k[i] += internalGradient[r] * second[i];
    }
  }
  // M = B (H_x - K) B^T, then H_q = G^- M G^-.
  std::vector<double> difference(dimension * dimension, 0.0);
  for (std::size_t i = 0; i < dimension * dimension; ++i) {
    difference[i] = cartesianHessian[i] - k[i];
  }
  std::vector<double> c(dimension * n, 0.0);
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t j = 0; j < dimension; ++j) {
        sum += difference[i * dimension + j] * metric.wilsonB[r * dimension + j];
      }
      c[i * n + r] = sum;
    }
  }
  std::vector<double> m(n * n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t s = 0; s < n; ++s) {
      double sum = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        sum += metric.wilsonB[r * dimension + i] * c[i * n + s];
      }
      m[r * n + s] = sum;
    }
  }
  std::vector<double> hq(n * n, 0.0);
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = 0; b < n; ++b) {
      double sum = 0.0;
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          sum += metric.generalisedInverse[a * n + p] * m[p * n + q] *
                 metric.generalisedInverse[q * n + b];
        }
      }
      hq[a * n + b] = sum;
    }
  }
  double largest = 0.0;
  double asymmetry = 0.0;
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = 0; b < n; ++b) {
      largest = std::max(largest, std::abs(hq[a * n + b]));
      asymmetry = std::max(asymmetry, std::abs(hq[a * n + b] - hq[b * n + a]));
    }
  }
  if (asymmetry > 1e-10 * std::max(largest, 1.0)) {
    message = "the transformed initial Hessian is not symmetric";
    return Status::kInvalidArgument;
  }
  out = std::move(hq);
  return Status::kOk;
}


}  // namespace

OptimizationResult Optimize(Surface& surface, std::span<const double> start,
                            std::span<const int> atomicNumbers, const OptimizerOptions& options) {
  OptimizationResult result;
  std::size_t atomCount = atomicNumbers.size();
  if (atomCount == 0 && !options.bonds.empty() && start.size() % 3 == 0) {
    // A surface with no elements: the bond list carries the connectivity.
    atomCount = start.size() / 3;
  }
  if (atomCount == 0 || start.size() != 3 * atomCount) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "the start geometry does not match the atom count";
    return result;
  }
  const bool unitModel = options.modelHessian == ModelHessianKind::kUnit || atomicNumbers.empty();
  const bool saddle = options.target == Target::kTransitionState;
  const bool tric = options.coordinates == Coordinates::kTric;
  const Criteria criteria =
      options.profile == Profile::kCustom ? options.custom : CriteriaFor(options.profile);
  if (options.profile == Profile::kCustom && !(options.custom.maxForce > 0.0 &&
                                               options.custom.rmsForce > 0.0 &&
                                               options.custom.maxStep > 0.0 &&
                                               options.custom.rmsStep > 0.0)) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "a custom profile needs positive force and step bars";
    return result;
  }
  if (options.coordinates == Coordinates::kCartesianLbfgs) {
    result.status = Status::kUnsupported;
    result.message = "the L-BFGS path is not served yet";
    return result;
  }
  if (options.invariance == Invariance::kNone &&
      options.coordinates != Coordinates::kCartesian) {
    result.reason = Reason::kNonInvariantInternals;
    result.status = StatusOf(result.reason);
    result.message = "a non-invariant surface allows Cartesian steps only";
    return result;
  }

  const std::size_t dimension = 3 * atomCount;
  std::vector<double> coordinates(start.begin(), start.end());
  std::string text;

  // A transition-state search needs a start Hessian; when the caller supplies
  // none, the surface is wrapped and its gradients differentiate one.
  std::unique_ptr<FiniteDifferenceSurface> finiteDifference;
  if (saddle && options.initialHessian.empty()) {
    finiteDifference = std::make_unique<FiniteDifferenceSurface>(surface);
  }
  Surface& effective = finiteDifference ? static_cast<Surface&>(*finiteDifference) : surface;

  // One call on the effective surface, with its true cost: a single
  // evaluation, or, behind the difference wrapper, the inner gradient
  // evaluations the wrapper spends building a Hessian.
  auto callEffective = [&](std::span<const double> at, Request request, SurfacePoint& into,
                           std::string& message) {
    const std::size_t before = finiteDifference ? finiteDifference->InnerGradientCalls() : 0;
    const Status called = effective.Evaluate(at, request, into, message);
    result.surfaceCalls +=
        finiteDifference ? finiteDifference->InnerGradientCalls() - before : std::size_t{1};
    return called;
  };

  auto evaluate = [&](std::span<const double> at, SurfacePoint& into) {
    into = SurfacePoint{};
    text.clear();
    const Status called =
        callEffective(at, Request::kEnergy | Request::kGradient, into, text);
    if (called == Status::kOk &&
        (!std::isfinite(into.energy) ||
         (HasRequest(into.fulfilled, Request::kGradient) && !AllFinite(into.gradient)))) {
      text = "the surface returned a non-finite energy or gradient";
      return Status::kSurfaceFailed;
    }
    return called;
  };

  SurfacePoint point;
  Status status = evaluate(coordinates, point);
  if (status != Status::kOk) {
    result.reason = status == Status::kInvalidArgument ? Reason::kInvalidInput
                                                       : Reason::kSurfaceError;
    result.status = StatusOf(result.reason);
    result.message = text;
    result.coordinates = coordinates;
    return result;
  }
  if (!HasRequest(point.fulfilled, Request::kGradient) || point.gradient.size() != dimension) {
    result.reason = Reason::kSurfaceError;
    result.status = StatusOf(result.reason);
    result.message = "the surface did not produce the gradient the optimiser needs";
    result.coordinates = coordinates;
    return result;
  }
  if (!point.converged) {
    result.reason = Reason::kStartNotConverged;
    result.status = StatusOf(result.reason);
    result.message = "the surface did not converge at the start geometry";
    result.coordinates = coordinates;
    return result;
  }

  const bool internal =
      options.coordinates == Coordinates::kRedundantInternal || tric;
  const bool projectRigid = options.invariance == Invariance::kRigidBody;
  InternalCoordinates internals;
  if (internal) {
    std::string creationMessage;
    CoordinateOptions coordinateOptions;
    coordinateOptions.tric = tric;
    coordinateOptions.bonds = options.bonds;
    const Status created =
        InternalCoordinates::Create(atomicNumbers, coordinates, coordinateOptions, internals,
                                    creationMessage);
    if (created != Status::kOk) {
      result.reason = Reason::kInvalidInput;
      result.status = StatusOf(result.reason);
      result.message = creationMessage;
      result.coordinates = coordinates;
      return result;
    }
  }

  if (!options.initialHessian.empty() && options.initialHessian.size() != dimension * dimension) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "the initial Hessian is not 3N x 3N";
    result.coordinates = coordinates;
    return result;
  }
  if (!options.initialHessian.empty() && !AllFinite(options.initialHessian)) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "the initial Hessian is not finite";
    result.coordinates = coordinates;
    return result;
  }
  std::vector<double> finiteDifferenceStartHessian;
  if (saddle && options.initialHessian.empty()) {
    SurfacePoint hessianPoint;
    std::string hessianMessage;
    const Status hessianStatus = callEffective(
        coordinates, Request::kEnergy | Request::kHessian, hessianPoint, hessianMessage);
    if (hessianStatus != Status::kOk || !HasRequest(hessianPoint.fulfilled, Request::kHessian) ||
        hessianPoint.hessian.size() != dimension * dimension) {
      result.reason = Reason::kSurfaceError;
      result.status = StatusOf(result.reason);
      result.message =
          "a transition-state search needs a start Hessian and the surface serves none";
      result.coordinates = coordinates;
      return result;
    }
    if (!AllFinite(hessianPoint.hessian)) {
      result.reason = Reason::kSurfaceError;
      result.status = StatusOf(result.reason);
      result.message = "the surface returned a non-finite start Hessian";
      result.coordinates = coordinates;
      return result;
    }
    finiteDifferenceStartHessian = std::move(hessianPoint.hessian);
  }
  const std::vector<double>& startHessian =
      options.initialHessian.empty() ? finiteDifferenceStartHessian : options.initialHessian;

  std::vector<double> hessian;  // in the primitive (internal) or Cartesian basis
  HessianSource source = !options.initialHessian.empty()
                             ? HessianSource::kAnalytic
                             : (finiteDifference ? HessianSource::kFiniteDifference
                                                 : HessianSource::kModel);
  if (internal) {
    if (startHessian.empty()) {
      hessian = unitModel ? UnitModelHessian(internals)
                          : ModelHessian(internals, atomicNumbers, coordinates);
    } else {
      std::string transformMessage;
      const Status transformed = InternalHessianFromCartesian(
          internals, coordinates, point.gradient, startHessian, hessian, transformMessage);
      if (transformed != Status::kOk) {
        result.reason = transformed == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = transformMessage;
        result.coordinates = coordinates;
        return result;
      }
    }
  } else if (startHessian.empty()) {
    hessian.assign(dimension * dimension, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
      hessian[i * dimension + i] = 0.5;
    }
  } else {
    hessian = startHessian;
  }

  // The step-basis Hessian builders, shared by the saddle pre-pass and the
  // minimiser's step.
  const auto buildDelocalisedHessian = [&](const InternalMetric& metric) {
    const std::size_t n = internals.PrimitiveCount();
    const std::size_t active = metric.activeCount;
    std::vector<double> hd(active * active, 0.0);
    for (std::size_t k = 0; k < active; ++k) {
      for (std::size_t l = 0; l < active; ++l) {
        double sum = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
          double rowSum = 0.0;
          for (std::size_t q = 0; q < n; ++q) {
            rowSum += hessian[p * n + q] * metric.delocalised[q * active + l];
          }
          sum += metric.delocalised[p * active + k] * rowSum;
        }
        hd[k * active + l] = sum;
      }
    }
    return hd;
  };
  const auto projectCartesian = [&](const std::vector<double>& input) {
    const RigidProjector projector(coordinates);
    std::vector<double> p(dimension * dimension, 0.0);
    for (std::size_t j = 0; j < dimension; ++j) {
      std::vector<double> column(dimension, 0.0);
      column[j] = 1.0;
      projector.Project(column);
      for (std::size_t i = 0; i < dimension; ++i) {
        p[i * dimension + j] = column[i];
      }
    }
    std::vector<double> ph(dimension * dimension, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        double sum = 0.0;
        for (std::size_t k = 0; k < dimension; ++k) {
          sum += p[i * dimension + k] * input[k * dimension + j];
        }
        ph[i * dimension + j] = sum;
      }
    }
    std::vector<double> hd(dimension * dimension, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        double sum = 0.0;
        for (std::size_t k = 0; k < dimension; ++k) {
          sum += ph[i * dimension + k] * p[k * dimension + j];
        }
        const double penalty = (i == j ? 1.0 : 0.0) - p[i * dimension + j];
        hd[i * dimension + j] = sum + 1e3 * penalty;
      }
    }
    return hd;
  };
  const auto cartesianStepHessian = [&]() { return projectCartesian(hessian); };
  std::vector<double> followedMode;  // the followed eigenvector, step basis's primitive space
  const auto chooseFollowedMode = [&](const HessianEigen& eigen, const InternalMetric* metric) {
    std::size_t best = 0;
    double bestOverlap = -1.0;
    std::vector<double> bestMode;
    for (std::size_t k = 0; k < eigen.values.size(); ++k) {
      std::vector<double> mode;
      if (metric != nullptr) {
        const std::size_t n = internals.PrimitiveCount();
        const std::size_t active = metric->activeCount;
        mode.assign(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t j = 0; j < active; ++j) {
            mode[r] += metric->delocalised[r * active + j] * eigen.vectors[j * active + k];
          }
        }
      } else {
        mode.assign(dimension, 0.0);
        for (std::size_t i = 0; i < dimension; ++i) {
          mode[i] = eigen.vectors[i * dimension + k];
        }
      }
      double overlap = 0.0;
      if (followedMode.empty()) {
        overlap = k == 0 ? 1.0 : 0.0;
      } else {
        for (std::size_t i = 0; i < mode.size(); ++i) {
          overlap += mode[i] * followedMode[i];
        }
      }
      if (std::abs(overlap) > bestOverlap) {
        bestOverlap = std::abs(overlap);
        best = k;
        bestMode = mode;
      }
    }
    followedMode = bestMode;
    return best;
  };

  if (saddle) {
    // The start's negative curvature is what the search climbs; a start with
    // none has no mode to follow.
    HessianEigen startEigen;
    if (internal) {
      InternalMetric startMetric;
      std::string metricMessage;
      const Status metricStatus = internals.Metric(coordinates, startMetric, metricMessage);
      if (metricStatus != Status::kOk) {
        result.reason = metricStatus == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = metricMessage;
        result.coordinates = coordinates;
        return result;
      }
      startEigen = Decompose(buildDelocalisedHessian(startMetric), startMetric.activeCount);
    } else {
      startEigen = Decompose(projectRigid ? projectCartesian(hessian) : hessian, dimension);
    }
    if (startEigen.ok && startEigen.negative == 0) {
      result.status = Status::kInvalidArgument;
      result.reason = Reason::kInvalidStart;
      result.message = "the start Hessian has no negative eigenvalue to follow";
      result.coordinates = coordinates;
      return result;
    }
    if (!startEigen.ok) {
      result.status = Status::kNotConverged;
      result.reason = Reason::kEigenFailure;
      result.message = "the start Hessian's eigen-decomposition did not converge";
      result.coordinates = coordinates;
      return result;
    }
  }

  double energy = point.energy;
  std::vector<double> gradient = point.gradient;
  std::uint64_t fingerprint = point.fingerprint;
  double trustRadius = options.trustRadius;
  std::vector<double> previousStep;
  double previousEnergyChange = 0.0;
  std::size_t consecutiveRejections = 0;

  for (std::size_t iteration = 0; iteration <= options.maxIterations; ++iteration) {
    if (tric) {
      // The rotation the reference is reset at the start of every step: the
      // coordinate stays near identity, where the exponential map is smooth.
      internals.RefreshReferences(coordinates);
    }
    std::vector<double> projectedGradient(gradient.begin(), gradient.end());
    if (projectRigid) {
      const RigidProjector projector(coordinates);
      projector.Project(projectedGradient);
    }
    const Measurements measurements = Measure(projectedGradient, iteration > 0, previousStep);
    // A saddle search decomposes the model Hessian before the convergence
    // test: the negative count is part of the test and the followed mode is
    // chosen by overlap with the previous step's.
    std::optional<HessianEigen> saddleEigen;
    std::size_t followedIndex = 0;
    InternalMetric saddleMetric;
    bool haveSaddleMetric = false;
    if (saddle) {
      if (internal) {
        std::string metricMessage;
        const Status metricStatus = internals.Metric(coordinates, saddleMetric, metricMessage);
        if (metricStatus != Status::kOk) {
          result.reason = metricStatus == Status::kInvalidArgument
                              ? Reason::kInvalidInput
                              : Reason::kEigenFailure;
          result.status = StatusOf(result.reason);
          result.message = metricMessage;
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
        haveSaddleMetric = true;
        saddleEigen = Decompose(buildDelocalisedHessian(saddleMetric), saddleMetric.activeCount);
      } else {
        saddleEigen =
            Decompose(projectRigid ? cartesianStepHessian() : hessian, dimension);
      }
      if (!saddleEigen->ok) {
        result.status = Status::kNotConverged;
        result.reason = Reason::kEigenFailure;
        result.message = "the model Hessian's eigen-decomposition did not converge";
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      followedIndex =
          chooseFollowedMode(*saddleEigen, haveSaddleMetric ? &saddleMetric : nullptr);
    }
    StepRecord row;
    row.energy = energy;
    row.maxForce = measurements.maxForce;
    row.rmsForce = measurements.rmsForce;
    row.maxStep = measurements.maxStep;
    row.rmsStep = measurements.rmsStep;
    row.trustRadius = trustRadius;
    row.actual = previousEnergyChange;
    row.fingerprint = fingerprint;
    row.hessianSource = source;
    if (saddle) {
      row.negativeEigenvalues = saddleEigen ? saddleEigen->negative : 0;
      row.followedMode = followedIndex;
    }
    result.trajectory.push_back(row);

    if (Converged(measurements, criteria, iteration > 0, previousEnergyChange) &&
        (!saddle || (saddleEigen && saddleEigen->negative == 1))) {
      if (saddle) {
        // The gate: an exact Hessian at the point, with exactly one imaginary
        // mode. An updated Hessian can carry a wrong-sign eigenvalue for many
        // steps; only a recomputed one settles it.
        SurfacePoint finalPoint;
        std::string finalMessage;
        Status finalStatus =
            callEffective(coordinates, Request::kEnergy | Request::kHessian, finalPoint,
                          finalMessage);
        if (finalStatus == Status::kUnsupported) {
          ++result.notes.hessianRefusals;
        }
        std::vector<double> finalHessian;
        if (finalStatus == Status::kOk && finalPoint.converged &&
            HasRequest(finalPoint.fulfilled, Request::kHessian) &&
            finalPoint.hessian.size() == dimension * dimension &&
            AllFinite(finalPoint.hessian)) {
          finalHessian = std::move(finalPoint.hessian);
        } else {
          // A non-converged or non-finite evaluation carries numbers that must
          // not be used; a central difference of the gradients is then the
          // only resort.
          FiniteDifferenceSurface local(surface);
          finalStatus = local.Evaluate(coordinates, Request::kHessian, finalPoint, finalMessage);
          result.surfaceCalls += local.InnerGradientCalls();
          if (finalStatus == Status::kOk && finalPoint.converged &&
              HasRequest(finalPoint.fulfilled, Request::kHessian) &&
              finalPoint.hessian.size() == dimension * dimension &&
              AllFinite(finalPoint.hessian)) {
            finalHessian = std::move(finalPoint.hessian);
          }
        }
        if (finalHessian.empty()) {
          result.reason = Reason::kSurfaceError;
          result.status = StatusOf(result.reason);
          result.message =
              "the transition-state search could not obtain a final Hessian: " + finalMessage;
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
        std::size_t negatives = 0;
        if (internal) {
          InternalMetric finalMetric;
          std::string gateMessage;
          const Status metricStatus = internals.Metric(coordinates, finalMetric, gateMessage);
          if (metricStatus != Status::kOk) {
            result.reason = metricStatus == Status::kInvalidArgument
                                ? Reason::kInvalidInput
                                : Reason::kEigenFailure;
            result.status = StatusOf(result.reason);
            result.message = gateMessage;
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            return result;
          }
          std::vector<double> internalFinal;
          const Status transformed = InternalHessianFromCartesian(
              internals, coordinates, gradient, finalHessian, internalFinal, gateMessage);
          if (transformed != Status::kOk) {
            result.reason = transformed == Status::kInvalidArgument
                                ? Reason::kInvalidInput
                                : Reason::kEigenFailure;
            result.status = StatusOf(result.reason);
            result.message = gateMessage;
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            return result;
          }
          const std::size_t n = internals.PrimitiveCount();
          const std::size_t active = finalMetric.activeCount;
          std::vector<double> hd(active * active, 0.0);
          for (std::size_t k = 0; k < active; ++k) {
            for (std::size_t l = 0; l < active; ++l) {
              double sum = 0.0;
              for (std::size_t p = 0; p < n; ++p) {
                double rowSum = 0.0;
                for (std::size_t q = 0; q < n; ++q) {
                  rowSum +=
                      internalFinal[p * n + q] * finalMetric.delocalised[q * active + l];
                }
                sum += finalMetric.delocalised[p * active + k] * rowSum;
              }
              hd[k * active + l] = sum;
            }
          }
          const HessianEigen finalEigen = Decompose(hd, active);
          if (!finalEigen.ok) {
            result.status = Status::kNotConverged;
            result.reason = Reason::kEigenFailure;
            result.message = "the final Hessian's eigen-decomposition did not converge";
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            return result;
          }
          negatives = finalEigen.negative;
        } else {
          const std::vector<double> finalStepHessian =
              projectRigid ? projectCartesian(finalHessian) : finalHessian;
          const HessianEigen finalEigen = Decompose(finalStepHessian, dimension);
          if (!finalEigen.ok) {
            result.status = Status::kNotConverged;
            result.reason = Reason::kEigenFailure;
            result.message = "the final Hessian's eigen-decomposition did not converge";
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            return result;
          }
          negatives = finalEigen.negative;
        }
        if (negatives != 1) {
          result.status = Status::kNotConverged;
          result.message =
              negatives == 0
                  ? "the final Hessian has no imaginary mode; the search reached a minimum"
                  : "the final Hessian has " + std::to_string(negatives) +
                        " imaginary modes; the saddle is higher than first order";
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
      }
      result.status = Status::kOk;
      result.coordinates = coordinates;
      result.energy = energy;
      result.gradient = gradient;
      return result;
    }
    if (iteration == options.maxIterations) {
      result.status = Status::kNotConverged;
      result.reason = Reason::kStepLimit;
      result.message = "the iteration budget was spent";
      result.coordinates = coordinates;
      result.energy = energy;
      result.gradient = gradient;
      return result;
    }

    std::vector<double> cartesianStep(dimension, 0.0);
    double stepNorm = 0.0;  // the trust radius's own norm: the step basis's
    double predicted = 0.0;
    std::size_t negative = 0;
    BackTransformReport backTransform;
    if (internal) {
      InternalMetric metric;
      std::string metricMessage;
      const Status metricStatus = internals.Metric(coordinates, metric, metricMessage);
      if (metricStatus != Status::kOk) {
        result.reason = metricStatus == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = metricMessage;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      const std::size_t n = internals.PrimitiveCount();
      const std::size_t active = metric.activeCount;
      const std::vector<double> internalGradient =
          internals.ToInternalGradient(metric, gradient);
      std::vector<double> gd(active, 0.0);
      for (std::size_t k = 0; k < active; ++k) {
        double sum = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
          sum += metric.delocalised[r * active + k] * internalGradient[r];
        }
        gd[k] = sum;
      }
      RfoStep rfo;
      if (saddle) {
        rfo = SaddleStep(*saddleEigen, gd, active, trustRadius, followedIndex);
      } else {
        const std::vector<double> hd = buildDelocalisedHessian(metric);
        rfo = RestrictedStep(hd, gd, active, trustRadius);
      }
      if (!rfo.ok) {
        result.status = Status::kNotConverged;
        result.reason = Reason::kEigenFailure;
        result.message = "the step's eigen-decomposition did not converge";
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      negative = rfo.negative;
      predicted = rfo.predicted;
      stepNorm = NormOf(rfo.step);
      std::vector<double> dq(n, 0.0);
      for (std::size_t r = 0; r < n; ++r) {
        double sum = 0.0;
        for (std::size_t k = 0; k < active; ++k) {
          sum += metric.delocalised[r * active + k] * rfo.step[k];
        }
        dq[r] = sum;
      }
      std::vector<double> trial;
      const Status backStatus =
          internals.BackTransform(coordinates, dq, backTransform, trial, text);
      if (backStatus != Status::kOk) {
        result.reason = backStatus == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = text;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        cartesianStep[i] = trial[i] - coordinates[i];
      }
      coordinates = trial;
    } else {
      // P H P + 1e3 (I - P) on the rigid modes, with P formed by projecting
      // the identity's columns.
      RfoStep rfo;
      if (saddle) {
        rfo = SaddleStep(*saddleEigen, projectedGradient, dimension, trustRadius, followedIndex);
      } else {
        const std::vector<double> hd = projectRigid ? cartesianStepHessian() : hessian;
        rfo = RestrictedStep(hd, projectedGradient, dimension, trustRadius);
      }
      if (!rfo.ok) {
        result.status = Status::kNotConverged;
        result.reason = Reason::kEigenFailure;
        result.message = "the step's eigen-decomposition did not converge";
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      negative = rfo.negative;
      predicted = rfo.predicted;
      stepNorm = NormOf(rfo.step);
      for (std::size_t i = 0; i < dimension; ++i) {
        cartesianStep[i] = rfo.step[i];
        coordinates[i] += rfo.step[i];
      }
    }

    SurfacePoint trialPoint;
    const Status trialStatus = evaluate(coordinates, trialPoint);
    const bool usable = trialStatus == Status::kOk &&
                        HasRequest(trialPoint.fulfilled, Request::kGradient) &&
                        trialPoint.gradient.size() == dimension;

    if (trialStatus == Status::kUnsupported) {
      result.reason = trialStatus == Status::kInvalidArgument ? Reason::kInvalidInput
                                                              : Reason::kSurfaceError;
      result.status = StatusOf(result.reason);
      result.message = text;
      for (std::size_t i = 0; i < dimension; ++i) {
        coordinates[i] -= cartesianStep[i];
      }
      result.coordinates = coordinates;
      result.energy = energy;
      result.gradient = gradient;
      return result;
    }

    if (!usable || !trialPoint.converged) {
      // A refused or unconverged trial: retake the step at a smaller radius.
      for (std::size_t i = 0; i < dimension; ++i) {
        coordinates[i] -= cartesianStep[i];
      }
      ++consecutiveRejections;
      ++result.notes.rejectedSteps;
      result.trajectory.back().rejected = true;
      result.trajectory.back().predicted = predicted;
      if (usable) {
        result.trajectory.back().actual = trialPoint.energy - energy;
      }
      result.trajectory.back().backTransformIterations =
          static_cast<std::uint32_t>(backTransform.iterations);
      result.trajectory.back().backTransformResidual = backTransform.projectedResidual;
      result.trajectory.back().backTransformFallback = backTransform.fellBackToFirstOrder;
      result.trajectory.back().followedMode = followedIndex;
      trustRadius = std::max(0.5 * trustRadius, 1e-4);
      if (consecutiveRejections >= 3 || trustRadius <= 1e-4) {
        if (!usable) {
          result.reason = Reason::kSurfaceError;
          result.status = StatusOf(result.reason);
          result.message = text;
        } else {
          result.reason = Reason::kSurfaceNotConverged;
          result.status = StatusOf(result.reason);
          result.message = "the surface did not converge at three successive retries";
        }
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      continue;
    }

    const double actual = trialPoint.energy - energy;
    const double noise = options.energyNoise * std::max(1.0, std::abs(energy));
    const bool gradientOnly = std::abs(predicted) < noise;
    if (gradientOnly) {
      ++result.notes.gradientOnlySteps;
      result.trajectory.back().gradientOnly = true;
    }
    const double ratio = std::abs(predicted) > 1e-14 ? actual / predicted : 1.0;
    if (!saddle && !gradientOnly && actual > 1e-9 && ratio < 0.0) {
      // Rule (i): the rejected point's gradient still informs the Hessian,
      // with the step it was computed for; otherwise a rejected step at the
      // trust floor is retaken unchanged forever. The curvature pair must
      // pass the same positivity test as an accepted one.
      if (internal) {
        // coordinates holds the trial point here; the old point is one step
        // back. The rotation references were refreshed at the old point and
        // serve both metrics within this step.
        const std::size_t n = internals.PrimitiveCount();
        std::vector<double> oldCoordinates(dimension, 0.0);
        for (std::size_t i = 0; i < dimension; ++i) {
          oldCoordinates[i] = coordinates[i] - cartesianStep[i];
        }
        InternalMetric oldMetric;
        InternalMetric trialMetric;
        std::string metricMessage;
        Status metricStatus = internals.Metric(oldCoordinates, oldMetric, metricMessage);
        if (metricStatus == Status::kOk) {
          metricStatus = internals.Metric(coordinates, trialMetric, metricMessage);
        }
        if (metricStatus == Status::kOk) {
          const std::vector<double> s =
              internals.Difference(internals.Values(coordinates), internals.Values(oldCoordinates));
          const std::vector<double> oldGradient =
              internals.ToInternalGradient(oldMetric, gradient);
          const std::vector<double> newGradient =
              internals.ToInternalGradient(trialMetric, trialPoint.gradient);
          std::vector<double> y(n, 0.0);
          for (std::size_t r = 0; r < n; ++r) {
            y[r] = newGradient[r] - oldGradient[r];
          }
          BfgsUpdate(hessian, s, y, n);
        }
      } else {
        std::vector<double> y(dimension, 0.0);
        for (std::size_t i = 0; i < dimension; ++i) {
          y[i] = trialPoint.gradient[i] - gradient[i];
        }
        BfgsUpdate(hessian, cartesianStep, y, dimension);
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        coordinates[i] -= cartesianStep[i];
      }
      ++consecutiveRejections;
      ++result.notes.rejectedSteps;
      result.trajectory.back().rejected = true;
      result.trajectory.back().predicted = predicted;
      result.trajectory.back().actual = actual;
      result.trajectory.back().backTransformIterations =
          static_cast<std::uint32_t>(backTransform.iterations);
      result.trajectory.back().backTransformResidual = backTransform.projectedResidual;
      result.trajectory.back().backTransformFallback = backTransform.fellBackToFirstOrder;
      result.trajectory.back().followedMode = followedIndex;
      trustRadius = std::max(0.25 * stepNorm, options.minTrustRadius);
      // Collapse needs both the retry count and the floor: one rejection that
      // shrinks the radius to its floor is a retry, not a collapse.
      if (consecutiveRejections >= 3 && trustRadius <= options.minTrustRadius) {
        std::string diagnosis;
        const bool consistent = DirectionalCheck(surface, coordinates, gradient, cartesianStep,
                                                 result.surfaceCalls, result.directional, diagnosis);
        result.reason = consistent ? Reason::kTrustCollapse : Reason::kGradientInconsistent;
        result.status = StatusOf(result.reason);
        result.message = diagnosis.empty() ? "the trust radius reached its floor" : diagnosis;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      continue;
    }

    bool updateSkipped = false;
    if (internal) {
      const std::size_t n = internals.PrimitiveCount();
      std::vector<double> oldCoordinates(dimension, 0.0);
      for (std::size_t i = 0; i < dimension; ++i) {
        oldCoordinates[i] = coordinates[i] - cartesianStep[i];
      }
      const std::vector<double> s =
          internals.Difference(internals.Values(coordinates), internals.Values(oldCoordinates));
      InternalMetric oldMetric;
      InternalMetric newMetric;
      std::string metricMessage;
      Status metricStatus = internals.Metric(oldCoordinates, oldMetric, metricMessage);
      if (metricStatus == Status::kOk) {
        metricStatus = internals.Metric(coordinates, newMetric, metricMessage);
      }
      if (metricStatus != Status::kOk) {
        result.reason = metricStatus == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = metricMessage;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
      const std::vector<double> oldGradient = internals.ToInternalGradient(oldMetric, gradient);
      const std::vector<double> newGradient =
          internals.ToInternalGradient(newMetric, trialPoint.gradient);
      std::vector<double> y(n, 0.0);
      for (std::size_t r = 0; r < n; ++r) {
        y[r] = newGradient[r] - oldGradient[r];
      }
      updateSkipped =
          saddle ? !BofillUpdate(hessian, s, y, n) : !BfgsUpdate(hessian, s, y, n);
    } else {
      std::vector<double> y(dimension, 0.0);
      for (std::size_t i = 0; i < dimension; ++i) {
        y[i] = trialPoint.gradient[i] - gradient[i];
      }
      updateSkipped = saddle
                          ? !BofillUpdate(hessian, cartesianStep, y, dimension)
                          : !BfgsUpdate(hessian, cartesianStep, y, dimension);
    }
    source = HessianSource::kModel;

    if (!gradientOnly) {
      if (saddle) {
        if (ratio > 0.5 && ratio < 2.0 && stepNorm > 0.8 * trustRadius) {
          trustRadius = std::min(1.5 * trustRadius, options.maxTrustRadius);
        } else if (!(ratio > 0.25 && ratio < 4.0)) {
          trustRadius = std::max(0.5 * stepNorm, options.minTrustRadius);
        }
      } else if (ratio > 0.75 && stepNorm > 0.8 * trustRadius) {
        trustRadius = std::min(2.0 * trustRadius, options.maxTrustRadius);
      } else if (ratio < 0.25) {
        trustRadius = std::max(0.25 * stepNorm, options.minTrustRadius);
      }
    }
    if (backTransform.fellBackToFirstOrder) {
      trustRadius = std::max(0.5 * trustRadius, options.minTrustRadius);
      ++result.notes.backTransformFallbacks;
    }
    if (updateSkipped) {
      ++result.notes.skippedUpdates;
    }
    consecutiveRejections = 0;
    result.trajectory.back().predicted = predicted;
    result.trajectory.back().actual = actual;
    result.trajectory.back().updateSkipped = updateSkipped;
    result.trajectory.back().backTransformIterations =
          static_cast<std::uint32_t>(backTransform.iterations);
    result.trajectory.back().backTransformResidual = backTransform.projectedResidual;
    result.trajectory.back().backTransformFallback = backTransform.fellBackToFirstOrder;
    result.trajectory.back().negativeEigenvalues = negative;
    result.trajectory.back().followedMode = followedIndex;
    previousEnergyChange = actual;
    previousStep = cartesianStep;
    energy = trialPoint.energy;
    gradient = trialPoint.gradient;
    fingerprint = trialPoint.fingerprint;
    if (internal && internals.NeedsRebuild(coordinates)) {
      // The linear classification crossed its band: rebuild the set, and with
      // it the Hessian, whose coordinates no longer exist.
      std::string rebuildMessage;
      CoordinateOptions coordinateOptions;
      coordinateOptions.tric = tric;
      coordinateOptions.bonds = options.bonds;
      if (InternalCoordinates::Create(atomicNumbers, coordinates, coordinateOptions, internals,
                                      rebuildMessage) == Status::kOk) {
        hessian = unitModel ? UnitModelHessian(internals)
                            : ModelHessian(internals, atomicNumbers, coordinates);
        source = HessianSource::kModel;
        ++result.notes.coordinateRebuilds;
      }
    }
  }

  result.status = Status::kNotConverged;
  result.reason = Reason::kStepLimit;
  result.message = "the iteration budget was spent";
  result.coordinates = coordinates;
  result.energy = energy;
  result.gradient = gradient;
  return result;
}

}  // namespace procrustics
