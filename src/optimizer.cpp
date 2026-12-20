#include "procrustics/optimizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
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
    case Reason::kThermoImaginaryMode:
      return "procrustics.v1.thermo.imaginary-mode";
    case Reason::kVpt2NotMinimum:
      return "procrustics.v1.vpt2.not-minimum";
    case Reason::kVpt2DegenerateModes:
      return "procrustics.v1.vpt2.degenerate-modes";
    case Reason::kRootLost:
      return "procrustics.v1.root.lost";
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

  /// The orthonormal basis vectors themselves.
  const std::vector<std::vector<double>>& Basis() const noexcept { return basis_; }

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

/// The kind-free model Hessian (kUnit) in primitive space: bond 0.5, angle
/// and linear bend 0.2, dihedral 0.1, and the Cartesian and rigid-body
/// coordinates 1.0, Eh/Bohr^2 on the diagonal.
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
  // almost every update once the steps are small (192 of 200 updates on
  // LJ13), freezing the Hessian far from the minimum.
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

/// The outcome of one central-difference comparison.
enum class DirectionalVerdict { kAgree, kDisagree, kUnavailable };

/// The central-difference comparison at one displacement: the finite
/// difference of the energy along \p direction and whether it agrees with the
/// gradient's directional derivative. Unavailable when an energy evaluation
/// fails; the numbers are then left alone.
DirectionalVerdict DirectionalAgreement(Surface& surface, std::span<const double> coordinates,
                                        std::span<const double> gradient,
                                        std::span<const double> direction, double h,
                                        std::size_t& surfaceCalls, double& analytic,
                                        double& finiteDifference) {
  std::vector<double> plus(coordinates.begin(), coordinates.end());
  std::vector<double> minus(coordinates.begin(), coordinates.end());
  for (std::size_t i = 0; i < plus.size(); ++i) {
    plus[i] += h * direction[i];
    minus[i] -= h * direction[i];
  }
  std::string text;
  SurfacePoint pointPlus;
  SurfacePoint pointMinus;
  ++surfaceCalls;
  if (surface.Evaluate(plus, Request::kEnergy, pointPlus, text) != Status::kOk) {
    return DirectionalVerdict::kUnavailable;
  }
  ++surfaceCalls;
  if (surface.Evaluate(minus, Request::kEnergy, pointMinus, text) != Status::kOk) {
    return DirectionalVerdict::kUnavailable;
  }
  finiteDifference = (pointPlus.energy - pointMinus.energy) / (2.0 * h);
  analytic = Dot(gradient, direction);
  const bool agrees = (finiteDifference == 0.0 && analytic == 0.0) ||
                      (std::signbit(finiteDifference) == std::signbit(analytic) &&
                       std::abs(finiteDifference - analytic) <=
                           0.05 * std::abs(finiteDifference) + 1e-6);
  return agrees ? DirectionalVerdict::kAgree : DirectionalVerdict::kDisagree;
}

/// Whether the surface's gradient agrees with a central difference of its
/// energy along a step. Two energy evaluations at h = 1e-3, spent only on the
/// failure path; when that stencil disagrees, the comparison is confirmed at
/// h = 1e-4, because the truncation error of a central difference falls with
/// h squared and the reduced-unit surfaces carry curvatures in the hundreds.
/// The reported numbers are those of the test that decided: the h = 1e-3
/// stencil when it agrees or when both disagree, the h = 1e-4 stencil when
/// only it agrees. A surface that cannot answer the coarse energy evaluations
/// is unavailable, and the check counts as consistent: the failure path then
/// reports the trust radius, not a gradient inconsistency (if only the refined
/// stencil is unavailable, the coarse disagreement stands).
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
  double analytic = 0.0;
  double finiteDifference = 0.0;
  double stepUsed = 1e-3;
  const DirectionalVerdict coarse = DirectionalAgreement(surface, coordinates, gradient, direction,
                                                         1e-3, surfaceCalls, analytic,
                                                         finiteDifference);
  if (coarse == DirectionalVerdict::kUnavailable) {
    directional = DirectionalTest{};
    directional.consistent = true;
    return true;
  }
  bool consistent = coarse == DirectionalVerdict::kAgree;
  if (!consistent) {
    double refinedAnalytic = 0.0;
    double refinedDifference = 0.0;
    const DirectionalVerdict refined =
        DirectionalAgreement(surface, coordinates, gradient, direction, 1e-4, surfaceCalls,
                             refinedAnalytic, refinedDifference);
    if (refined == DirectionalVerdict::kAgree) {
      consistent = true;
      analytic = refinedAnalytic;
      finiteDifference = refinedDifference;
      stepUsed = 1e-4;
    }
  }
  directional.analytic = analytic;
  directional.centralDifference = finiteDifference;
  directional.step = stepUsed;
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
/// with the K term: H_q = G^- B (H_x - K) B^T G^- = B C^+ M C^+ B^T with
/// M = H_x - K and K = sum_r g_r d2q_r, the internal gradient contracted with
/// every primitive's Cartesian second derivative. In factored form
/// C^+ M C^+ = T V^T with T = V Lambda^-1 (V^T M V) Lambda^-1, so
/// H_q = (B T)(B V)^T costs O(n^2 a + n m a + m^2 a + m a^2). The result is
/// checked symmetric at 1e-10 relative.
Status InternalHessianFromCartesian(const InternalCoordinates& internals,
                                    std::span<const double> coordinates,
                                    std::span<const double> cartesianGradient,
                                    std::span<const double> cartesianHessian,
                                    const InternalMetric& metric, std::vector<double>& out,
                                    std::string& message) {
  const std::size_t n = internals.PrimitiveCount();
  const std::size_t dimension = coordinates.size();
  const std::size_t active = metric.activeCount;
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
  std::vector<double> difference(dimension * dimension, 0.0);
  for (std::size_t i = 0; i < dimension * dimension; ++i) {
    difference[i] = cartesianHessian[i] - k[i];
  }
  std::vector<double> hq(n * n, 0.0);
  if (active > 0) {
    // MV = M V (dimension x active).
    std::vector<double> mv(dimension * active, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        const double mij = difference[i * dimension + j];
        if (mij == 0.0) {
          continue;
        }
        for (std::size_t c = 0; c < active; ++c) {
          mv[i * active + c] += mij * metric.cartesianBasis[j * active + c];
        }
      }
    }
    // Q = V^T MV (active x active).
    std::vector<double> q(active * active, 0.0);
    for (std::size_t a = 0; a < active; ++a) {
      for (std::size_t b = 0; b < active; ++b) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
          sum += metric.cartesianBasis[d * active + a] * mv[d * active + b];
        }
        q[a * active + b] = sum / (metric.eigenvalues[a] * metric.eigenvalues[b]);
      }
    }
    // T = V (Lambda^-1 Q Lambda^-1) (dimension x active).
    std::vector<double> t(dimension * active, 0.0);
    for (std::size_t d = 0; d < dimension; ++d) {
      for (std::size_t a = 0; a < active; ++a) {
        double sum = 0.0;
        for (std::size_t b = 0; b < active; ++b) {
          sum += metric.cartesianBasis[d * active + b] * q[b * active + a];
        }
        t[d * active + a] = sum;
      }
    }
    // Y1 = B T and Y2 = B V (n x active), then H_q = Y1 Y2^T.
    std::vector<double> y1(n * active, 0.0);
    std::vector<double> y2(n * active, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t d = 0; d < dimension; ++d) {
        const double b = metric.wilsonB[r * dimension + d];
        if (b == 0.0) {
          continue;
        }
        for (std::size_t a = 0; a < active; ++a) {
          y1[r * active + a] += b * t[d * active + a];
          y2[r * active + a] += b * metric.cartesianBasis[d * active + a];
        }
      }
    }
    for (std::size_t a = 0; a < n; ++a) {
      for (std::size_t b = 0; b < n; ++b) {
        double sum = 0.0;
        for (std::size_t c = 0; c < active; ++c) {
          sum += y1[a * active + c] * y2[b * active + c];
        }
        hq[a * n + b] = sum;
      }
    }
    for (std::size_t a = 0; a < n; ++a) {
      for (std::size_t b = a + 1; b < n; ++b) {
        const double average = 0.5 * (hq[a * n + b] + hq[b * n + a]);
        hq[a * n + b] = average;
        hq[b * n + a] = average;
      }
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

/// U^T H U in two products: W = H U, then the upper triangle of U^T W,
/// written to both triangles so the result is exactly symmetric.
std::vector<double> DelocalisedHessian(const std::vector<double>& dense,
                                       const InternalMetric& metric, std::size_t n) {
  const std::size_t active = metric.activeCount;
  std::vector<double> product(n * active, 0.0);
  for (std::size_t p = 0; p < n; ++p) {
    for (std::size_t q = 0; q < n; ++q) {
      const double hpq = dense[p * n + q];
      if (hpq == 0.0) {
        continue;
      }
      for (std::size_t k = 0; k < active; ++k) {
        product[p * active + k] += hpq * metric.delocalised[q * active + k];
      }
    }
  }
  std::vector<double> out(active * active, 0.0);
  for (std::size_t k = 0; k < active; ++k) {
    for (std::size_t l = k; l < active; ++l) {
      double sum = 0.0;
      for (std::size_t p = 0; p < n; ++p) {
        sum += metric.delocalised[p * active + k] * product[p * active + l];
      }
      out[k * active + l] = sum;
      out[l * active + k] = sum;
    }
  }
  return out;
}

// --- The L-BFGS path --------------------------------------------------------

/// Factors a symmetric positive-definite matrix (row-major, n x n) into its
/// lower Cholesky factor in place; false when it is not positive definite.
bool CholeskyFactor(std::vector<double>& matrix, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    double diagonal = matrix[j * n + j];
    for (std::size_t k = 0; k < j; ++k) {
      diagonal -= matrix[j * n + k] * matrix[j * n + k];
    }
    if (!(diagonal > 0.0)) {
      return false;
    }
    const double root = std::sqrt(diagonal);
    matrix[j * n + j] = root;
    for (std::size_t i = j + 1; i < n; ++i) {
      double sum = matrix[i * n + j];
      for (std::size_t k = 0; k < j; ++k) {
        sum -= matrix[i * n + k] * matrix[j * n + k];
      }
      matrix[i * n + j] = sum / root;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      matrix[i * n + j] = 0.0;
    }
  }
  return true;
}

/// Solves L L^T x = b in place, with L the lower Cholesky factor (row-major,
/// n x n) stored in \p lower.
void CholeskySolve(const std::vector<double>& lower, std::size_t n, std::vector<double>& vector) {
  for (std::size_t i = 0; i < n; ++i) {
    double sum = vector[i];
    for (std::size_t k = 0; k < i; ++k) {
      sum -= lower[i * n + k] * vector[k];
    }
    vector[i] = sum / lower[i * n + i];
  }
  for (std::size_t i = n; i-- > 0;) {
    double sum = vector[i];
    for (std::size_t k = i + 1; k < n; ++k) {
      sum -= lower[k * n + i] * vector[k];
    }
    vector[i] = sum / lower[i * n + i];
  }
}

/// How many leading atoms a constraint uses.
std::size_t ConstraintAtomCount(ConstraintKind kind) noexcept {
  switch (kind) {
    case ConstraintKind::kFrozenAtom:
      return 1;
    case ConstraintKind::kDistance:
      return 2;
    case ConstraintKind::kAngle:
      return 3;
    case ConstraintKind::kDihedral:
      return 4;
  }
  return 1;
}

/// The primitive kind that carries a geometric constraint's coordinate.
PrimitiveKind ConstraintPrimitiveKind(ConstraintKind kind) {
  switch (kind) {
    case ConstraintKind::kFrozenAtom:
      return PrimitiveKind::kCartesian;
    case ConstraintKind::kDistance:
      return PrimitiveKind::kBond;
    case ConstraintKind::kAngle:
      return PrimitiveKind::kAngle;
    case ConstraintKind::kDihedral:
      return PrimitiveKind::kDihedral;
  }
  return PrimitiveKind::kCartesian;
}

/// Whether \p primitive serves the coordinate \p kind over \p atoms: a bond
/// matches either atom order, an angle either end order about the same
/// centre, a dihedral its reverse, a Cartesian component its direction and
/// atom.
bool PrimitiveServes(const Primitive& primitive, PrimitiveKind kind,
                     const std::array<std::size_t, 4>& atoms) {
  const auto& have = primitive.atoms;
  switch (kind) {
    case PrimitiveKind::kCartesian:
      return primitive.kind == PrimitiveKind::kCartesian && have[0] == atoms[0] &&
             have[1] == atoms[1];
    case PrimitiveKind::kBond:
      if (primitive.kind != PrimitiveKind::kBond &&
          primitive.kind != PrimitiveKind::kInterFragmentBond) {
        return false;
      }
      return (have[0] == atoms[0] && have[1] == atoms[1]) ||
             (have[0] == atoms[1] && have[1] == atoms[0]);
    case PrimitiveKind::kAngle:
      if (primitive.kind != PrimitiveKind::kAngle || have[1] != atoms[1]) {
        return false;
      }
      return (have[0] == atoms[0] && have[2] == atoms[2]) ||
             (have[0] == atoms[2] && have[2] == atoms[0]);
    case PrimitiveKind::kDihedral: {
      if (primitive.kind != PrimitiveKind::kDihedral) {
        return false;
      }
      bool forward = true;
      bool reversed = true;
      for (std::size_t i = 0; i < 4; ++i) {
        forward = forward && have[i] == atoms[i];
        reversed = reversed && have[i] == atoms[3 - i];
      }
      return forward || reversed;
    }
    default:
      return false;
  }
}

/// The index of the primitive in \p coordinates serving \p kind over \p atoms.
std::size_t FindConstraintPrimitive(const InternalCoordinates& coordinates, PrimitiveKind kind,
                                    const std::array<std::size_t, 4>& atoms) {
  const std::span<const Primitive> primitives = coordinates.Primitives();
  for (std::size_t i = 0; i < primitives.size(); ++i) {
    if (PrimitiveServes(primitives[i], kind, atoms)) {
      return i;
    }
  }
  return primitives.size();
}

/// The angle i-j-k at \p coordinates, in radians.
double AngleAt(std::span<const double> coordinates, std::size_t i, std::size_t j, std::size_t k) {
  double u[3];
  double v[3];
  for (std::size_t d = 0; d < 3; ++d) {
    u[d] = coordinates[3 * i + d] - coordinates[3 * j + d];
    v[d] = coordinates[3 * k + d] - coordinates[3 * j + d];
  }
  const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  if (uu <= 0.0 || vv <= 0.0) {
    return 0.0;
  }
  return std::acos(std::clamp(uv / std::sqrt(uu * vv), -1.0, 1.0));
}

/// A projector onto the orthogonal complement of the span of added rows:
/// each row is orthonormalised against the earlier ones and a row that adds
/// no new direction is dropped.
class RowProjector {
 public:
  void AddRow(std::span<const double> row) {
    std::vector<double> candidate(row.begin(), row.end());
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

 private:
  std::vector<std::vector<double>> basis_;
};

/// An orthonormal basis of the orthogonal complement of the span of \p rows
/// in R^\p dimension: \p rows are orthonormalised, then the standard basis is
/// swept for the directions outside their span.
std::vector<std::vector<double>> ComplementBasis(const std::vector<std::vector<double>>& rows,
                                                 std::size_t dimension) {
  std::vector<std::vector<double>> orthonormal;
  for (const auto& row : rows) {
    std::vector<double> candidate(row.begin(), row.end());
    for (const auto& axis : orthonormal) {
      double projection = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        projection += axis[i] * candidate[i];
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        candidate[i] -= projection * axis[i];
      }
    }
    double norm = 0.0;
    for (double value : candidate) {
      norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm < 1e-8) {
      continue;
    }
    for (double& value : candidate) {
      value /= norm;
    }
    orthonormal.push_back(std::move(candidate));
  }
  const std::size_t target = dimension > orthonormal.size() ? dimension - orthonormal.size() : 0;
  std::vector<std::vector<double>> complement;
  complement.reserve(target);
  for (std::size_t a = 0; a < dimension && complement.size() < target; ++a) {
    std::vector<double> candidate(dimension, 0.0);
    candidate[a] = 1.0;
    for (const auto& axis : orthonormal) {
      double projection = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        projection += axis[i] * candidate[i];
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        candidate[i] -= projection * axis[i];
      }
    }
    for (const auto& axis : complement) {
      double projection = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        projection += axis[i] * candidate[i];
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        candidate[i] -= projection * axis[i];
      }
    }
    double norm = 0.0;
    for (double value : candidate) {
      norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm < 1e-8) {
      continue;
    }
    for (double& value : candidate) {
      value /= norm;
    }
    complement.push_back(std::move(candidate));
  }
  return complement;
}

/// Evaluates energy and gradient at a Cartesian point and checks that the
/// answer is usable: finite, complete, and with the right gradient size.
Status EvaluateCartesian(Surface& surface, std::span<const double> at, std::size_t dimension,
                         SurfacePoint& point, std::string& message) {
  point = SurfacePoint{};
  message.clear();
  const Status called = surface.Evaluate(at, Request::kEnergy | Request::kGradient, point, message);
  if (called != Status::kOk) {
    return called;
  }
  if (!std::isfinite(point.energy) ||
      (HasRequest(point.fulfilled, Request::kGradient) && !AllFinite(point.gradient))) {
    message = "the surface returned a non-finite energy or gradient";
    return Status::kSurfaceFailed;
  }
  if (!HasRequest(point.fulfilled, Request::kGradient) || point.gradient.size() != dimension) {
    message = "the surface did not produce the gradient the optimiser needs";
    return Status::kSurfaceFailed;
  }
  return Status::kOk;
}

/// The symmetry seam: closure and image checks, the configuration projector
/// (1/|G|) sum_g R_g v_{pi_g^-1}, and the symmetrised start.
struct SymmetrySeam {
  bool active = false;
  bool closed = true;
  std::size_t atomCount = 0;
  std::vector<SymmetryOperation> operations;

  /// Validates the operations (finite orthogonal rotations within 1e-10,
  /// bijective permutations, and closure with matrices within 1e-10 and
  /// permutations exactly equal).
  bool Prepare(const std::vector<SymmetryOperation>& input, std::size_t atoms,
               std::string& message) {
    operations.clear();
    active = !input.empty();
    closed = true;
    atomCount = atoms;
    if (!active) {
      return true;
    }
    operations = input;
    for (const SymmetryOperation& operation : operations) {
      for (double value : operation.rotation) {
        if (!std::isfinite(value)) {
          closed = false;
          message = "a symmetry rotation is not finite";
          return false;
        }
      }
      if (operation.permutation.size() != atomCount) {
        closed = false;
        message = "a symmetry permutation has the wrong atom count";
        return false;
      }
      std::vector<bool> seen(atomCount, false);
      for (std::uint32_t image : operation.permutation) {
        if (image >= atomCount || seen[image]) {
          closed = false;
          message = "a symmetry permutation is not a bijection";
          return false;
        }
        seen[image] = true;
      }
      double orthogonality = 0.0;
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          double sum = 0.0;
          for (int inner = 0; inner < 3; ++inner) {
            sum += operation.rotation[3 * inner + row] *
                   operation.rotation[3 * inner + column];
          }
          const double identity = row == column ? 1.0 : 0.0;
          orthogonality = std::max(orthogonality, std::abs(sum - identity));
        }
      }
      if (orthogonality > 1e-10) {
        closed = false;
        message = "a symmetry rotation is not orthogonal";
        return false;
      }
    }
    for (const SymmetryOperation& left : operations) {
      for (const SymmetryOperation& right : operations) {
        std::array<double, 9> product{};
        for (int row = 0; row < 3; ++row) {
          for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 3; ++inner) {
              sum += left.rotation[3 * row + inner] * right.rotation[3 * inner + column];
            }
            product[3 * row + column] = sum;
          }
        }
        std::vector<std::uint32_t> permutation(atomCount);
        for (std::size_t atom = 0; atom < atomCount; ++atom) {
          permutation[atom] = left.permutation[right.permutation[atom]];
        }
        bool found = false;
        for (const SymmetryOperation& candidate : operations) {
          if (candidate.permutation != permutation) {
            continue;
          }
          double difference = 0.0;
          for (std::size_t entry = 0; entry < 9; ++entry) {
            difference = std::max(difference, std::abs(product[entry] - candidate.rotation[entry]));
          }
          if (difference <= 1e-10) {
            found = true;
            break;
          }
        }
        if (!found) {
          closed = false;
          message = "the symmetry operations are not closed under composition";
          return false;
        }
      }
    }
    return true;
  }

  /// Projects a 3N Cartesian vector onto the invariant subspace.
  void Project(std::vector<double>& values) const {
    if (!active) {
      return;
    }
    const double inverseCount = 1.0 / static_cast<double>(operations.size());
    std::vector<double> projected(values.size(), 0.0);
    const std::size_t atoms = values.size() / 3;
    for (const SymmetryOperation& operation : operations) {
      const std::array<double, 9>& rotation = operation.rotation;
      for (std::size_t atom = 0; atom < atoms; ++atom) {
        const double x = values[3 * atom];
        const double y = values[3 * atom + 1];
        const double z = values[3 * atom + 2];
        const std::size_t target = 3 * static_cast<std::size_t>(operation.permutation[atom]);
        projected[target] += rotation[0] * x + rotation[1] * y + rotation[2] * z;
        projected[target + 1] += rotation[3] * x + rotation[4] * y + rotation[5] * z;
        projected[target + 2] += rotation[6] * x + rotation[7] * y + rotation[8] * z;
      }
    }
    for (double& value : projected) {
      value *= inverseCount;
    }
    values.swap(projected);
  }

  /// Symmetrises coordinates in place and returns the largest coordinate move.
  double SymmetriseStart(std::vector<double>& coordinates) const {
    if (!active) {
      return 0.0;
    }
    std::vector<double> projected = coordinates;
    Project(projected);
    double displacement = 0.0;
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
      displacement = std::max(displacement, std::abs(projected[i] - coordinates[i]));
    }
    coordinates.swap(projected);
    return displacement;
  }

  /// Checks that every operation maps frozen atoms to frozen atoms and each
  /// geometric constraint to a constraint of the same kind and target.
  bool CheckImages(const std::vector<Constraint>& constraints, std::string& message) const {
    if (!active) {
      return true;
    }
    std::vector<bool> frozen(atomCount, false);
    for (const Constraint& constraint : constraints) {
      if (constraint.kind == ConstraintKind::kFrozenAtom) {
        frozen[constraint.atoms[0]] = true;
      }
    }
    for (const SymmetryOperation& operation : operations) {
      for (std::size_t ci = 0; ci < constraints.size(); ++ci) {
        const Constraint& constraint = constraints[ci];
        if (constraint.kind == ConstraintKind::kFrozenAtom) {
          if (!frozen[operation.permutation[constraint.atoms[0]]]) {
            message = "constraint " + std::to_string(ci) + " (frozen atom) has no symmetry image";
            return false;
          }
          continue;
        }
        const std::size_t used = ConstraintAtomCount(constraint.kind);
        std::array<std::uint32_t, 4> image{};
        for (std::size_t i = 0; i < used; ++i) {
          image[i] = operation.permutation[constraint.atoms[i]];
        }
        bool found = false;
        for (const Constraint& other : constraints) {
          if (other.kind != constraint.kind) {
            continue;
          }
          bool forward = true;
          bool reversed = true;
          for (std::size_t i = 0; i < used; ++i) {
            forward = forward && other.atoms[i] == image[i];
            reversed = reversed && other.atoms[i] == image[used - 1 - i];
          }
          if ((forward || reversed) &&
              std::abs(other.target - constraint.target) <= 1e-10) {
            found = true;
            break;
          }
        }
        if (!found) {
          message = "constraint " + std::to_string(ci) + " has no symmetry image";
          return false;
        }
      }
    }
    return true;
  }
};

/// Refuses a start gradient whose asymmetry norm ||g - P g|| exceeds 1e-6 of
/// ||g|| plus 1e-10; otherwise replaces it with the projected gradient. Returns
/// false with the message filled when the gradient is refused.
bool ProjectStartGradient(const SymmetrySeam& symmetry, std::vector<double>& gradient,
                          double& asymmetry, std::string& message) {
  if (!symmetry.active) {
    asymmetry = 0.0;
    return true;
  }
  std::vector<double> projected = gradient;
  symmetry.Project(projected);
  double sumSquares = 0.0;
  for (std::size_t i = 0; i < gradient.size(); ++i) {
    const double difference = projected[i] - gradient[i];
    sumSquares += difference * difference;
  }
  asymmetry = std::sqrt(sumSquares);
  if (asymmetry > 1e-6 * NormOf(gradient) + 1e-10) {
    message = "the start gradient is not symmetric under the supplied operations (asymmetry " +
              std::to_string(asymmetry) + ")";
    return false;
  }
  gradient.swap(projected);
  return true;
}

/// Fills the record's best-fit rigid motion of the final geometry onto the
/// start geometry: the unweighted Kabsch/Horn quaternion fit.
void FillFinalFrame(const std::vector<double>& finalCoordinates,
                    const std::vector<double>& startCoordinates, OptimizationResult& result) {
  result.finalRotationAngle = 0.0;
  result.finalTranslation.clear();
  if (finalCoordinates.empty() || finalCoordinates.size() != startCoordinates.size() ||
      finalCoordinates.size() % 3 != 0) {
    return;
  }
  const std::size_t atoms = finalCoordinates.size() / 3;
  std::array<double, 3> finalCentre{0.0, 0.0, 0.0};
  std::array<double, 3> startCentre{0.0, 0.0, 0.0};
  for (std::size_t atom = 0; atom < atoms; ++atom) {
    for (std::size_t d = 0; d < 3; ++d) {
      finalCentre[d] += finalCoordinates[3 * atom + d] / static_cast<double>(atoms);
      startCentre[d] += startCoordinates[3 * atom + d] / static_cast<double>(atoms);
    }
  }
  double rotation[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  if (atoms > 1) {
    double s[3][3] = {};
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      for (std::size_t a = 0; a < 3; ++a) {
        for (std::size_t b = 0; b < 3; ++b) {
          s[a][b] += (finalCoordinates[3 * atom + a] - finalCentre[a]) *
                     (startCoordinates[3 * atom + b] - startCentre[b]);
        }
      }
    }
    std::vector<double> matrix = {
        s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0],
        s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2],
        s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1],
        s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1],
        -s[0][0] - s[1][1] + s[2][2]};
    std::vector<double> values;
    std::vector<double> vectors;
    if (internal::SymmetricEigen(matrix, 4, values, vectors)) {
      double w = vectors[3];
      double qx = vectors[7];
      double qy = vectors[11];
      double qz = vectors[15];
      const double length = std::sqrt(w * w + qx * qx + qy * qy + qz * qz);
      if (length > 0.0) {
        w /= length;
        qx /= length;
        qy /= length;
        qz /= length;
      }
      rotation[0][0] = w * w + qx * qx - qy * qy - qz * qz;
      rotation[0][1] = 2.0 * (qx * qy - w * qz);
      rotation[0][2] = 2.0 * (qx * qz + w * qy);
      rotation[1][0] = 2.0 * (qx * qy + w * qz);
      rotation[1][1] = w * w - qx * qx + qy * qy - qz * qz;
      rotation[1][2] = 2.0 * (qy * qz - w * qx);
      rotation[2][0] = 2.0 * (qx * qz - w * qy);
      rotation[2][1] = 2.0 * (qy * qz + w * qx);
      rotation[2][2] = w * w - qx * qx - qy * qy + qz * qz;
      result.finalRotationAngle = 2.0 * std::acos(std::clamp(std::abs(w), 0.0, 1.0));
    }
  }
  result.finalTranslation.resize(3, 0.0);
  for (std::size_t d = 0; d < 3; ++d) {
    result.finalTranslation[d] =
        startCentre[d] - rotation[d][0] * finalCentre[0] - rotation[d][1] * finalCentre[1] -
        rotation[d][2] * finalCentre[2];
  }
}

/// The Cartesian L-BFGS path: the two-loop recursion with memory m, the
/// Liu-Nocedal scaling from the newest pair, a curvature-pair test
/// s.y > 1e-12 |s| |y|, and an Armijo line search with cubic backtracking
/// (at most ten trials, clipped to [0.1, 0.5] of the trial before). A step is
/// capped so that no atom moves more than 0.3 Bohr, and the first step (empty
/// memory) at 0.1 Bohr. Frozen atoms mask the gradient and the step.
OptimizationResult OptimizeLbfgs(Surface& surface, std::span<const double> start,
                                 std::span<const int> atomicNumbers, std::size_t atomCount,
                                 const OptimizerOptions& options,
                                 std::vector<double>& startReference) {
  OptimizationResult result;
  const std::size_t n = 3 * atomCount;
  const Criteria criteria =
      options.profile == Profile::kCustom ? options.custom : CriteriaFor(options.profile);
  std::vector<double> original(start.begin(), start.end());
  startReference = original;
  const auto refuse = [&](Reason reason, const std::string& message) {
    result.reason = reason;
    result.status = StatusOf(reason);
    result.message = message;
    result.coordinates = original;
    return result;
  };
  if (options.target != Target::kMinimum) {
    return refuse(Reason::kInvalidInput, "the L-BFGS path finds minima only");
  }
  // Constraints: a frozen atom masks its three coordinates; a geometric
  // constraint is refused by this release.
  std::vector<bool> frozen(atomCount, false);
  for (const Constraint& constraint : options.constraints) {
    const std::size_t used = ConstraintAtomCount(constraint.kind);
    for (std::size_t i = 0; i < used; ++i) {
      if (constraint.atoms[i] >= atomCount) {
        return refuse(Reason::kInvalidInput, "a constraint names an atom outside the geometry");
      }
    }
    if (constraint.kind != ConstraintKind::kFrozenAtom) {
      return refuse(Reason::kConstraintsUnsupported,
                    "the L-BFGS path serves frozen atoms only; geometric constraints are refused");
    }
    frozen[constraint.atoms[0]] = true;
  }
  bool anyFrozen = false;
  for (bool value : frozen) {
    anyFrozen = anyFrozen || value;
  }
  std::vector<double> mask(n, 1.0);
  for (std::size_t atom = 0; atom < atomCount; ++atom) {
    if (frozen[atom]) {
      mask[3 * atom] = 0.0;
      mask[3 * atom + 1] = 0.0;
      mask[3 * atom + 2] = 0.0;
    }
  }
  const bool invariant = options.invariance == Invariance::kRigidBody && !anyFrozen;
  const auto fillFrozenForces = [&](std::span<const double> g) {
    result.constraintForces.clear();
    if (!anyFrozen) {
      return;
    }
    for (const Constraint& constraint : options.constraints) {
      const std::size_t atom = constraint.atoms[0];
      for (std::size_t d = 0; d < 3; ++d) {
        result.constraintForces.push_back(g[3 * atom + d]);
      }
    }
  };

  SymmetrySeam symmetry;
  result.symmetryGroupOrder = options.symmetry.size();
  if (!options.symmetry.empty()) {
    if (!(options.symmetryTolerance >= 0.0) || !std::isfinite(options.symmetryTolerance)) {
      return refuse(Reason::kInvalidInput,
                    "the symmetry tolerance must be finite and non-negative");
    }
    std::string symmetryMessage;
    if (!symmetry.Prepare(options.symmetry, atomCount, symmetryMessage)) {
      result.symmetryClosed = false;
      return refuse(Reason::kSymmetryInconsistent, symmetryMessage);
    }
    result.symmetryClosed = true;
    std::vector<double> symmetrised = original;
    const double displacement = symmetry.SymmetriseStart(symmetrised);
    result.symmetryStartDisplacement = displacement;
    if (displacement > options.symmetryTolerance) {
      return refuse(Reason::kSymmetryInconsistent,
                    "the start geometry is not invariant under the symmetry operations (moves " +
                        std::to_string(displacement) + " Bohr)");
    }
    if (!symmetry.CheckImages(options.constraints, symmetryMessage)) {
      return refuse(Reason::kSymmetryInconsistent, symmetryMessage);
    }
    original = std::move(symmetrised);
    startReference = original;
  }

  // The start point.
  std::vector<double> x = original;
  SurfacePoint point;
  std::string text;
  ++result.surfaceCalls;
  Status status = EvaluateCartesian(surface, x, n, point, text);
  if (status != Status::kOk) {
    return refuse(status == Status::kInvalidArgument ? Reason::kInvalidInput : Reason::kSurfaceError,
                  text);
  }
  if (!point.converged) {
    return refuse(Reason::kStartNotConverged, "the surface did not converge at the start geometry");
  }
  std::vector<double> rawGradient = point.gradient;
  std::string symmetryMessage;
  if (!ProjectStartGradient(symmetry, rawGradient, result.symmetryStartGradientAsymmetry,
                            symmetryMessage)) {
    return refuse(Reason::kSymmetryInconsistent, symmetryMessage);
  }
  std::vector<double> gradient(n);
  for (std::size_t i = 0; i < n; ++i) {
    gradient[i] = rawGradient[i] * mask[i];
  }
  if (symmetry.active) {
    symmetry.Project(gradient);
  }
  // The masked gradient is projected off the rigid-body motions once here and
  // at every trial point: the two-loop directions and the curvature pairs then
  // stay in the projected subspace by construction.
  if (invariant) {
    const RigidProjector projector(x);
    projector.Project(gradient);
  }
  double energy = point.energy;
  std::uint64_t fingerprint = point.fingerprint;

  // The opt-in Lindh preconditioner: B^T diag(model) B on the redundant set
  // at the start geometry, plus the rigid-body projector and 1e-4 I, factored
  // once. Empty means the identity with the Liu-Nocedal scaling.
  std::vector<double> cholesky;
  if (options.lbfgsPreconditioner == LbfgsPreconditioner::kLindh) {
    if (atomicNumbers.empty()) {
      return refuse(Reason::kInvalidInput, "the Lindh preconditioner needs atomic numbers");
    }
    CoordinateOptions coordinateOptions;
    coordinateOptions.tric = false;
    coordinateOptions.bonds = options.bonds;
    InternalCoordinates internals;
    std::string message;
    const Status created =
        InternalCoordinates::Create(atomicNumbers, x, coordinateOptions, internals, message);
    if (created != Status::kOk) {
      return refuse(Reason::kInvalidInput, message);
    }
    InternalMetric metric;
    const Status metricStatus = internals.Metric(x, metric, message);
    if (metricStatus != Status::kOk) {
      return refuse(metricStatus == Status::kInvalidArgument ? Reason::kInvalidInput
                                                             : Reason::kEigenFailure,
                    message);
    }
    const std::size_t primitives = internals.PrimitiveCount();
    const std::vector<double> model = ModelHessian(internals, atomicNumbers, x);
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t r = 0; r < primitives; ++r) {
      const double constant = model[r * primitives + r];
      if (constant == 0.0) {
        continue;
      }
      const double* row = &metric.wilsonB[r * n];
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          matrix[i * n + j] += constant * row[i] * row[j];
        }
      }
    }
    if (invariant) {
      const RigidProjector projector(x);
      for (const auto& axis : projector.Basis()) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < n; ++j) {
            matrix[i * n + j] += axis[i] * axis[j];
          }
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      matrix[i * n + i] += 1e-4;
    }
    if (!CholeskyFactor(matrix, n)) {
      return refuse(Reason::kInvalidInput, "the Lindh preconditioner is not positive definite");
    }
    cholesky = std::move(matrix);
  }
  const auto solve = [&](std::vector<double>& vector) {
    if (!cholesky.empty()) {
      CholeskySolve(cholesky, n, vector);
    }
  };

  const std::size_t memory = options.lbfgsMemory;
  std::vector<std::vector<double>> sHistory;
  std::vector<std::vector<double>> yHistory;
  std::vector<double> previousStep(n, 0.0);
  double previousEnergyChange = 0.0;
  std::size_t consecutiveRejections = 0;

  for (std::size_t iteration = 0; iteration <= options.maxIterations; ++iteration) {
    const Measurements measurements = Measure(gradient, iteration > 0, previousStep);
    StepRecord row;
    row.energy = energy;
    row.maxForce = measurements.maxForce;
    row.rmsForce = measurements.rmsForce;
    row.maxStep = measurements.maxStep;
    row.rmsStep = measurements.rmsStep;
    row.actual = previousEnergyChange;
    row.fingerprint = fingerprint;
    row.hessianSource = HessianSource::kModel;
    const std::size_t headIndex = result.trajectory.size();
    result.trajectory.push_back(row);
    if (Converged(measurements, criteria, iteration > 0, previousEnergyChange)) {
      result.status = Status::kOk;
      result.coordinates = x;
      result.energy = energy;
      result.gradient = rawGradient;
      fillFrozenForces(rawGradient);
      return result;
    }
    if (iteration == options.maxIterations) {
      result.status = Status::kNotConverged;
      result.reason = Reason::kStepLimit;
      result.message = "the iteration budget was spent";
      result.coordinates = x;
      result.energy = energy;
      result.gradient = rawGradient;
      fillFrozenForces(rawGradient);
      return result;
    }

    // The two-loop recursion.
    std::vector<double> q = gradient;
    std::vector<double> alphas(sHistory.size(), 0.0);
    for (std::size_t k = sHistory.size(); k-- > 0;) {
      const double sy = Dot(sHistory[k], yHistory[k]);
      const double alpha = Dot(sHistory[k], q) / sy;
      alphas[k] = alpha;
      for (std::size_t i = 0; i < n; ++i) {
        q[i] -= alpha * yHistory[k][i];
      }
    }
    std::vector<double> r = q;
    solve(r);
    for (std::size_t i = 0; i < n; ++i) {
      r[i] *= mask[i];
    }
    std::vector<double> p(n, 0.0);
    if (!sHistory.empty()) {
      const std::size_t newest = sHistory.size() - 1;
      std::vector<double> scaledY = yHistory[newest];
      solve(scaledY);
      for (std::size_t i = 0; i < n; ++i) {
        scaledY[i] *= mask[i];
      }
      const double yy = Dot(yHistory[newest], scaledY);
      if (yy > 0.0) {
        const double gamma = Dot(sHistory[newest], yHistory[newest]) / yy;
        for (double& value : r) {
          value *= gamma;
        }
      }
      for (std::size_t k = 0; k < sHistory.size(); ++k) {
        const double beta = Dot(yHistory[k], r) / Dot(sHistory[k], yHistory[k]);
        for (std::size_t i = 0; i < n; ++i) {
          r[i] += sHistory[k][i] * (alphas[k] - beta);
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = -r[i] * mask[i];
    }
    if (Dot(p, gradient) >= 0.0) {
      // Not a descent direction: reset the memory and take the scaled
      // gradient.
      sHistory.clear();
      yHistory.clear();
      r = gradient;
      solve(r);
      for (std::size_t i = 0; i < n; ++i) {
        p[i] = -r[i] * mask[i];
      }
    }

    double amax = 0.0;
    for (double value : p) {
      amax = std::max(amax, std::abs(value));
    }
    double stepLength = amax > 0.0 ? std::min(1.0, 0.3 / amax) : 1.0;
    if (sHistory.empty()) {
      stepLength = std::min(stepLength, 0.1 / std::max(amax, 1e-12));
    }
    const double gp = Dot(gradient, p);

    // The Armijo line search with cubic backtracking. Every trial is one
    // gradient evaluation; a trial that fails the Armijo test is recorded as
    // a rejected row of its own. Ten failures end the search at the last
    // trial point, as the unit step was already capped.
    std::vector<double> xn(n, 0.0);
    std::vector<double> trialGradient(n, 0.0);
    SurfacePoint trialPoint;
    Status lastTrialStatus = Status::kOk;
    bool lastUsable = false;
    double lastLength = stepLength;
    double lastSymmetryCorrection = 0.0;
    for (int trial = 0; trial < 10; ++trial) {
      const double trialLength = stepLength;
      lastLength = trialLength;
      for (std::size_t i = 0; i < n; ++i) {
        xn[i] = x[i] + trialLength * p[i];
      }
      double symmetryCorrection = 0.0;
      if (symmetry.active) {
        std::vector<double> displacement(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          displacement[i] = xn[i] - x[i];
        }
        std::vector<double> projected = displacement;
        symmetry.Project(projected);
        for (std::size_t i = 0; i < n; ++i) {
          symmetryCorrection =
              std::max(symmetryCorrection, std::abs(projected[i] - displacement[i]));
          xn[i] = x[i] + projected[i];
        }
        result.symmetryMaxStepCorrection =
            std::max(result.symmetryMaxStepCorrection, symmetryCorrection);
        if (symmetryCorrection > 1e-6) {
          ++result.notes.symmetryCorrectionsAbove1e6;
        }
      }
      lastSymmetryCorrection = symmetryCorrection;
      ++result.surfaceCalls;
      lastTrialStatus = EvaluateCartesian(surface, xn, n, trialPoint, text);
      if (lastTrialStatus == Status::kUnsupported) {
        return refuse(Reason::kSurfaceError, text);
      }
      lastUsable = lastTrialStatus == Status::kOk && trialPoint.converged;
      if (!lastUsable) {
        ++result.notes.rejectedSteps;
        ++consecutiveRejections;
        if (consecutiveRejections >= 3) {
          return refuse(lastTrialStatus == Status::kOk ? Reason::kSurfaceNotConverged
                                                       : Reason::kSurfaceError,
                        lastTrialStatus == Status::kOk
                            ? "the surface did not converge at three successive trial points"
                            : text);
        }
        stepLength *= 0.5;
        continue;
      }
      consecutiveRejections = 0;
      if (symmetry.active) {
        symmetry.Project(trialPoint.gradient);
      }
      for (std::size_t i = 0; i < n; ++i) {
        trialGradient[i] = trialPoint.gradient[i] * mask[i];
      }
      if (symmetry.active) {
        symmetry.Project(trialGradient);
      }
      if (invariant) {
        const RigidProjector projector(xn);
        projector.Project(trialGradient);
      }
      if (trialPoint.energy <= energy + 1e-4 * trialLength * gp) {
        break;
      }
      ++result.notes.rejectedSteps;
      StepRecord trialRow;
      trialRow.energy = trialPoint.energy;
      trialRow.maxForce = 0.0;
      double trialSquares = 0.0;
      for (double value : trialGradient) {
        trialRow.maxForce = std::max(trialRow.maxForce, std::abs(value));
        trialSquares += value * value;
      }
      trialRow.rmsForce = std::sqrt(trialSquares / static_cast<double>(n));
      trialRow.maxStep = 0.0;
      trialSquares = 0.0;
      for (double value : p) {
        trialRow.maxStep = std::max(trialRow.maxStep, std::abs(trialLength * value));
        trialSquares += trialLength * value * trialLength * value;
      }
      trialRow.rmsStep = std::sqrt(trialSquares / static_cast<double>(n));
      trialRow.predicted = trialLength * gp;
      trialRow.actual = trialPoint.energy - energy;
      trialRow.rejected = true;
      trialRow.fingerprint = trialPoint.fingerprint;
      trialRow.hessianSource = HessianSource::kModel;
      trialRow.symmetryCorrection = symmetryCorrection;
      result.trajectory.push_back(trialRow);
      // The cubic through (0, E, g.p) and (a, E(a), g(a).p), clipped to
      // [0.1, 0.5] of the trial just taken.
      const double gpn = Dot(trialGradient, p);
      const double d1 = gp + gpn - 3.0 * (energy - trialPoint.energy) / trialLength;
      const double d2 = std::sqrt(std::max(d1 * d1 - gp * gpn, 0.0));
      const double denominator = gpn - gp + 2.0 * d2;
      double next = 0.5 * trialLength;
      if (denominator != 0.0) {
        next = trialLength - trialLength * (gpn + d2 - d1) / denominator;
      }
      stepLength = std::clamp(next, 0.1 * trialLength, 0.5 * trialLength);
    }
    if (!lastUsable) {
      return refuse(lastTrialStatus == Status::kOk ? Reason::kSurfaceNotConverged
                                                   : Reason::kSurfaceError,
                    lastTrialStatus == Status::kOk
                        ? "the surface did not converge at the line search's trial points"
                        : text);
    }

    // Accept the last trial point: the curvature pair, then the update.
    std::vector<double> acceptedStep(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      acceptedStep[i] = xn[i] - x[i];
    }
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      y[i] = trialGradient[i] - gradient[i];
    }
    const double newEnergy = trialPoint.energy;
    const std::vector<double> newRawGradient = trialPoint.gradient;
    StepRecord& head = result.trajectory[headIndex];
    head.predicted = lastLength * gp;
    head.actual = newEnergy - energy;
    head.symmetryCorrection = lastSymmetryCorrection;
    const double sy = Dot(acceptedStep, y);
    const bool stored = sy > 1e-12 * NormOf(acceptedStep) * NormOf(y);
    head.updateSkipped = !stored;
    if (stored) {
      sHistory.push_back(acceptedStep);
      yHistory.push_back(y);
      if (sHistory.size() > memory) {
        sHistory.erase(sHistory.begin());
        yHistory.erase(yHistory.begin());
      }
    } else {
      ++result.notes.skippedUpdates;
    }
    previousStep = std::move(acceptedStep);
    previousEnergyChange = newEnergy - energy;
    x = xn;
    energy = newEnergy;
    rawGradient = newRawGradient;
    gradient = std::move(trialGradient);
    fingerprint = trialPoint.fingerprint;
  }
  result.status = Status::kNotConverged;
  result.reason = Reason::kStepLimit;
  result.message = "the iteration budget was spent";
  result.coordinates = x;
  result.energy = energy;
  result.gradient = rawGradient;
  return result;
}

}  // namespace

OptimizationResult OptimizeCore(Surface& surface, std::span<const double> start,
                                std::span<const int> atomicNumbers,
                                const OptimizerOptions& options,
                                std::vector<double>& startReference) {
  OptimizationResult result;
  startReference.assign(start.begin(), start.end());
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
  const std::size_t dimension = 3 * atomCount;
  if (!options.initialHessian.empty() && options.initialHessian.size() != dimension * dimension) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "the initial Hessian is not 3N x 3N";
    result.coordinates = std::vector<double>(start.begin(), start.end());
    return result;
  }
  if (!options.initialHessian.empty() && !AllFinite(options.initialHessian)) {
    result.reason = Reason::kInvalidInput;
    result.status = StatusOf(result.reason);
    result.message = "the initial Hessian is not finite";
    result.coordinates = std::vector<double>(start.begin(), start.end());
    return result;
  }
  if (options.invariance == Invariance::kNone && options.coordinates != Coordinates::kCartesian &&
      options.coordinates != Coordinates::kCartesianLbfgs) {
    result.reason = Reason::kNonInvariantInternals;
    result.status = StatusOf(result.reason);
    result.message = "a non-invariant surface allows Cartesian steps only";
    return result;
  }
  if (options.coordinates == Coordinates::kCartesianLbfgs) {
    if (!options.initialHessian.empty()) {
      result.reason = Reason::kInvalidInput;
      result.status = StatusOf(result.reason);
      result.message = "the L-BFGS path takes no initial Hessian";
      result.coordinates = std::vector<double>(start.begin(), start.end());
      return result;
    }
    return OptimizeLbfgs(surface, start, atomicNumbers, atomCount, options, startReference);
  }
  for (const Constraint& constraint : options.constraints) {
    const std::size_t used = ConstraintAtomCount(constraint.kind);
    for (std::size_t i = 0; i < used; ++i) {
      if (constraint.atoms[i] >= atomCount) {
        result.reason = Reason::kInvalidInput;
        result.status = StatusOf(result.reason);
        result.message = "a constraint names an atom outside the geometry";
        result.coordinates = std::vector<double>(start.begin(), start.end());
        return result;
      }
    }
    if (constraint.kind != ConstraintKind::kFrozenAtom) {
      for (std::size_t i = 0; i < used; ++i) {
        for (std::size_t j = i + 1; j < used; ++j) {
          if (constraint.atoms[i] == constraint.atoms[j]) {
            result.reason = Reason::kInvalidInput;
            result.status = StatusOf(result.reason);
            result.message = "a constraint repeats an atom";
            result.coordinates = std::vector<double>(start.begin(), start.end());
            return result;
          }
        }
      }
      if (!std::isfinite(constraint.target)) {
        result.reason = Reason::kInvalidInput;
        result.status = StatusOf(result.reason);
        result.message = "a constraint target is not finite";
        result.coordinates = std::vector<double>(start.begin(), start.end());
        return result;
      }
    }
  }
  if (saddle && !options.constraints.empty()) {
    result.reason = Reason::kConstraintsUnsupported;
    result.status = StatusOf(result.reason);
    result.message = "a transition-state search serves no constraints";
    result.coordinates = std::vector<double>(start.begin(), start.end());
    return result;
  }

  std::vector<double> startCoordinates(start.begin(), start.end());
  SymmetrySeam symmetry;
  result.symmetryGroupOrder = options.symmetry.size();
  if (!options.symmetry.empty()) {
    if (!(options.symmetryTolerance >= 0.0) || !std::isfinite(options.symmetryTolerance)) {
      result.reason = Reason::kInvalidInput;
      result.status = StatusOf(result.reason);
      result.message = "the symmetry tolerance must be finite and non-negative";
      result.coordinates = startCoordinates;
      return result;
    }
    std::string symmetryMessage;
    if (!symmetry.Prepare(options.symmetry, atomCount, symmetryMessage)) {
      result.symmetryClosed = false;
      result.reason = Reason::kSymmetryInconsistent;
      result.status = StatusOf(result.reason);
      result.message = symmetryMessage;
      result.coordinates = startCoordinates;
      return result;
    }
    result.symmetryClosed = true;
    std::vector<double> symmetrised = startCoordinates;
    const double displacement = symmetry.SymmetriseStart(symmetrised);
    result.symmetryStartDisplacement = displacement;
    if (displacement > options.symmetryTolerance) {
      result.reason = Reason::kSymmetryInconsistent;
      result.status = StatusOf(result.reason);
      result.message =
          "the start geometry is not invariant under the symmetry operations (moves " +
          std::to_string(displacement) + " Bohr)";
      result.coordinates = startCoordinates;
      return result;
    }
    if (!symmetry.CheckImages(options.constraints, symmetryMessage)) {
      result.reason = Reason::kSymmetryInconsistent;
      result.status = StatusOf(result.reason);
      result.message = symmetryMessage;
      result.coordinates = startCoordinates;
      return result;
    }
    startCoordinates = std::move(symmetrised);
    startReference = startCoordinates;
  }

  const double linearAngleBar = 175.0 * std::numbers::pi / 180.0;
  for (const Constraint& constraint : options.constraints) {
    if (constraint.kind != ConstraintKind::kDihedral) {
      continue;
    }
    const double first = AngleAt(startCoordinates, constraint.atoms[0], constraint.atoms[1],
                                 constraint.atoms[2]);
    const double second = AngleAt(startCoordinates, constraint.atoms[1], constraint.atoms[2],
                                  constraint.atoms[3]);
    if (first > linearAngleBar || second > linearAngleBar) {
      result.reason = Reason::kConstraintDegenerate;
      result.status = StatusOf(result.reason);
      result.message = "a dihedral constraint sits at a linear angle";
      result.coordinates = startCoordinates;
      return result;
    }
  }

  std::vector<double> coordinates = startCoordinates;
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
  if (symmetry.active) {
    std::string symmetryMessage;
    if (!ProjectStartGradient(symmetry, point.gradient,
                              result.symmetryStartGradientAsymmetry, symmetryMessage)) {
      result.reason = Reason::kSymmetryInconsistent;
      result.status = StatusOf(result.reason);
      result.message = symmetryMessage;
      result.coordinates = coordinates;
      return result;
    }
  }

  const bool constrained = !options.constraints.empty();
  const bool internal =
      options.coordinates == Coordinates::kRedundantInternal || tric || constrained;
  const bool projectRigid = options.invariance == Invariance::kRigidBody;
  std::vector<RequiredPrimitive> requiredPrimitives;
  if (constrained) {
    for (const Constraint& constraint : options.constraints) {
      if (constraint.kind == ConstraintKind::kFrozenAtom) {
        for (std::size_t d = 0; d < 3; ++d) {
          RequiredPrimitive entry;
          entry.kind = PrimitiveKind::kCartesian;
          entry.atoms = {d, constraint.atoms[0], 0, 0};
          requiredPrimitives.push_back(entry);
        }
      } else {
        RequiredPrimitive entry;
        entry.kind = ConstraintPrimitiveKind(constraint.kind);
        for (std::size_t i = 0; i < 4; ++i) {
          entry.atoms[i] = constraint.atoms[i];
        }
        requiredPrimitives.push_back(entry);
      }
    }
  }
  CoordinateOptions coordinateOptions;
  coordinateOptions.tric = tric;
  coordinateOptions.bonds = options.bonds;
  if (constrained && options.coordinates == Coordinates::kCartesian) {
    coordinateOptions.cartesian = true;
    coordinateOptions.tric = false;
  }
  if (constrained) {
    coordinateOptions.required = requiredPrimitives;
  }
  InternalCoordinates internals;
  if (internal) {
    std::string creationMessage;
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

  std::vector<std::size_t> equationPrimitive;
  std::vector<bool> equationDihedral;
  std::vector<double> equationTarget;
  std::vector<std::size_t> equationConstraint;
  std::vector<std::size_t> frozenAtoms;
  const auto buildConstraintEquations = [&]() {
    equationPrimitive.clear();
    equationDihedral.clear();
    equationTarget.clear();
    equationConstraint.clear();
    frozenAtoms.clear();
    if (!constrained) {
      return;
    }
    std::vector<bool> frozen(atomCount, false);
    for (std::size_t ci = 0; ci < options.constraints.size(); ++ci) {
      const Constraint& constraint = options.constraints[ci];
      if (constraint.kind == ConstraintKind::kFrozenAtom) {
        const std::size_t atom = constraint.atoms[0];
        frozen[atom] = true;
        for (std::size_t d = 0; d < 3; ++d) {
          equationPrimitive.push_back(FindConstraintPrimitive(
              internals, PrimitiveKind::kCartesian, {d, atom, 0, 0}));
          equationDihedral.push_back(false);
          equationTarget.push_back(startCoordinates[3 * atom + d]);
          equationConstraint.push_back(ci);
        }
      } else {
        std::array<std::size_t, 4> atoms{};
        for (std::size_t i = 0; i < 4; ++i) {
          atoms[i] = constraint.atoms[i];
        }
        equationPrimitive.push_back(
            FindConstraintPrimitive(internals, ConstraintPrimitiveKind(constraint.kind), atoms));
        equationDihedral.push_back(constraint.kind == ConstraintKind::kDihedral);
        equationTarget.push_back(constraint.target);
        equationConstraint.push_back(ci);
      }
    }
    for (std::size_t atom = 0; atom < atomCount; ++atom) {
      if (frozen[atom]) {
        frozenAtoms.push_back(atom);
      }
    }
  };
  buildConstraintEquations();
  if (constrained) {
    for (std::size_t index : equationPrimitive) {
      if (index >= internals.PrimitiveCount()) {
        result.reason = Reason::kInvalidInput;
        result.status = StatusOf(result.reason);
        result.message = "a constraint primitive is missing from the coordinate set";
        result.coordinates = coordinates;
        return result;
      }
    }
  }
  const auto fillConstraintForces = [&](const InternalMetric& metric,
                                        std::span<const double> g) {
    result.constraintForces.clear();
    if (!constrained) {
      return;
    }
    const std::size_t equations = equationPrimitive.size();
    const std::size_t dim = g.size();
    if (dim != dimension) {
      return;
    }
    std::vector<double> gram(equations * equations, 0.0);
    std::vector<double> rhs(equations, 0.0);
    for (std::size_t k = 0; k < equations; ++k) {
      const double* rowK = &metric.wilsonB[equationPrimitive[k] * dim];
      for (std::size_t l = 0; l < equations; ++l) {
        const double* rowL = &metric.wilsonB[equationPrimitive[l] * dim];
        double sum = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
          sum += rowK[d] * rowL[d];
        }
        gram[k * equations + l] = sum;
      }
      double sum = 0.0;
      for (std::size_t d = 0; d < dim; ++d) {
        sum += rowK[d] * g[d];
      }
      rhs[k] = sum;
    }
    if (!CholeskyFactor(gram, equations)) {
      return;
    }
    CholeskySolve(gram, equations, rhs);
    result.constraintForces = std::move(rhs);
  };

  // One-entry cache of the metric at one geometry. The key is the coordinate
  // bytes and the rotation-reference generation: a TRIC refresh moves the
  // rotation rows between the back-transformation's metric and the next loop
  // head, so the generation must match as well as the geometry.
  struct MetricCache {
    bool valid = false;
    std::uint64_t generation = 0;
    std::vector<double> coordinates;
    InternalMetric metric;
    std::size_t builds = 0;
    double seconds = 0.0;
  };
  MetricCache cache;
  std::string cacheMessage;
  const auto getMetric = [&](std::span<const double> at,
                             const InternalMetric*& outMetric) -> Status {
    const std::uint64_t generation = internals.ReferenceGeneration();
    if (cache.valid && cache.generation == generation && cache.coordinates.size() == at.size() &&
        std::equal(cache.coordinates.begin(), cache.coordinates.end(), at.begin())) {
      outMetric = &cache.metric;
      return Status::kOk;
    }
    InternalMetric fresh;
    const auto startClock = std::chrono::steady_clock::now();
    const Status status = internals.Metric(at, fresh, cacheMessage);
    cache.seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startClock).count();
    ++cache.builds;
    if (status != Status::kOk) {
      cache.valid = false;
      return status;
    }
    cache.generation = generation;
    cache.coordinates.assign(at.begin(), at.end());
    cache.metric = std::move(fresh);
    cache.valid = true;
    outMetric = &cache.metric;
    return Status::kOk;
  };
  const auto storeMetric = [&](std::span<const double> at, std::uint64_t generation,
                               InternalMetric&& metric) {
    cache.generation = generation;
    cache.coordinates.assign(at.begin(), at.end());
    cache.metric = std::move(metric);
    cache.valid = true;
  };
  const auto clearMetricCache = [&]() { cache.valid = false; };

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
  const HessianSource startSource = source;
  const InternalMetric* startMetric = nullptr;
  if (internal && (saddle || !startHessian.empty())) {
    const Status metricStatus = getMetric(coordinates, startMetric);
    if (metricStatus != Status::kOk) {
      result.reason = metricStatus == Status::kInvalidArgument ? Reason::kInvalidInput
                                                               : Reason::kEigenFailure;
      result.status = StatusOf(result.reason);
      result.message = cacheMessage;
      result.coordinates = coordinates;
      return result;
    }
  }
  // Metric builds made outside a step (the start-Hessian transform and a
  // coordinate rebuild) are charged to the next row.
  std::size_t pendingMetricBuilds = cache.builds;
  double pendingMetricSeconds = cache.seconds;
  if (internal) {
    if (startHessian.empty()) {
      hessian = unitModel ? UnitModelHessian(internals)
                          : ModelHessian(internals, atomicNumbers, coordinates);
    } else {
      std::string transformMessage;
      const Status transformed = InternalHessianFromCartesian(
          internals, coordinates, point.gradient, startHessian, *startMetric, hessian,
          transformMessage);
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
    // The Cartesian start Hessian: the identity under kUnit, and the Lindh
    // model's constant for a Cartesian primitive (0.05) under kLindh.
    hessian.assign(dimension * dimension, 0.0);
    const double constant = unitModel ? 1.0 : 0.05;
    for (std::size_t i = 0; i < dimension; ++i) {
      hessian[i * dimension + i] = constant;
    }
  } else {
    hessian = startHessian;
  }

  // The step-basis Hessian builders, shared by the saddle pre-pass and the
  // minimiser's step.
  const auto buildDelocalisedHessian = [&](const InternalMetric& metric) {
    return DelocalisedHessian(hessian, metric, internals.PrimitiveCount());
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
      startEigen = Decompose(buildDelocalisedHessian(*startMetric), startMetric->activeCount);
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
  std::size_t consecutiveBoundRejections = 0;
  std::vector<double> constraintResidualHistory;
  std::vector<double> previousCoordinates;
  // The trial is reverted to the exact stored point on the internal paths
  // (trial - (trial - x) is not x bitwise) and by subtracting the step on
  // the Cartesian path.
  const auto revertTrial = [&](std::vector<double>& point, const std::vector<double>& step) {
    if (internal && previousCoordinates.size() == dimension) {
      point = previousCoordinates;
    } else {
      for (std::size_t i = 0; i < dimension; ++i) {
        point[i] -= step[i];
      }
    }
  };
  // Projects the trial displacement onto the symmetry-invariant subspace:
  // x_new <- x + P(x_new - x), recording the largest correction made and
  // returning it.
  const auto projectStep = [&](std::vector<double>& point,
                               const std::vector<double>& previous) {
    if (!symmetry.active) {
      return 0.0;
    }
    std::vector<double> displacement(dimension, 0.0);
    for (std::size_t i = 0; i < dimension; ++i) {
      displacement[i] = point[i] - previous[i];
    }
    std::vector<double> projected = displacement;
    symmetry.Project(projected);
    double correction = 0.0;
    for (std::size_t i = 0; i < dimension; ++i) {
      correction = std::max(correction, std::abs(projected[i] - displacement[i]));
      point[i] = previous[i] + projected[i];
    }
    result.symmetryMaxStepCorrection =
        std::max(result.symmetryMaxStepCorrection, correction);
    if (correction > 1e-6) {
      ++result.notes.symmetryCorrectionsAbove1e6;
    }
    StepRecord& row = result.trajectory.back();
    row.symmetryCorrection = std::max(row.symmetryCorrection, correction);
    return correction;
  };

  for (std::size_t iteration = 0; iteration <= options.maxIterations; ++iteration) {
    if (tric) {
      // The rotation the reference is reset at the start of every step: the
      // coordinate stays near identity, where the exponential map is smooth.
      internals.RefreshReferences(coordinates);
    }
    // The metric at the current geometry: the step basis, its rank (recorded
    // on the row) and, for a saddle search, the Hessian's decomposition
    // before the convergence test, whose negative count is part of the test
    // and whose followed mode is chosen by overlap with the previous step's.
    const std::size_t buildsBefore = cache.builds;
    const double cacheSecondsBefore = cache.seconds;
    const InternalMetric* metricPtr = nullptr;
    if (internal) {
      const Status metricStatus = getMetric(coordinates, metricPtr);
      if (metricStatus != Status::kOk) {
        result.reason = metricStatus == Status::kInvalidArgument
                            ? Reason::kInvalidInput
                            : Reason::kEigenFailure;
        result.status = StatusOf(result.reason);
        result.message = cacheMessage;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        return result;
      }
    }
    const std::size_t headBuilds =
        cache.builds - buildsBefore + pendingMetricBuilds;
    double algebraSeconds = cache.seconds - cacheSecondsBefore + pendingMetricSeconds;
    pendingMetricBuilds = 0;
    pendingMetricSeconds = 0.0;
    InternalMetric emptyMetric;
    const InternalMetric& metric = metricPtr != nullptr ? *metricPtr : emptyMetric;
    const bool haveMetric = metricPtr != nullptr;
    double constraintResidual = 0.0;
    std::vector<double> constraintDelta;
    if (constrained) {
      constraintDelta.assign(equationPrimitive.size(), 0.0);
      const std::vector<double> values = internals.Values(coordinates);
      for (std::size_t k = 0; k < equationPrimitive.size(); ++k) {
        double difference = equationTarget[k] - values[equationPrimitive[k]];
        if (equationDihedral[k]) {
          difference = std::remainder(difference, 2.0 * std::numbers::pi);
        }
        constraintDelta[k] = difference;
        constraintResidual = std::max(constraintResidual, std::abs(difference));
      }
    }
    std::vector<double> projectedGradient(gradient.begin(), gradient.end());
    if (constrained) {
      RowProjector projector;
      for (std::size_t k = 0; k < equationPrimitive.size(); ++k) {
        projector.AddRow(std::span<const double>(
            &metric.wilsonB[equationPrimitive[k] * dimension], dimension));
      }
      if (projectRigid) {
        const RigidProjector rigid(coordinates);
        for (const auto& axis : rigid.Basis()) {
          projector.AddRow(axis);
        }
      }
      projector.Project(projectedGradient);
    } else if (projectRigid) {
      const RigidProjector projector(coordinates);
      projector.Project(projectedGradient);
    }
    const Measurements measurements = Measure(projectedGradient, iteration > 0, previousStep);
    std::optional<HessianEigen> saddleEigen;
    std::size_t followedIndex = 0;
    if (saddle) {
      if (internal) {
        saddleEigen = Decompose(buildDelocalisedHessian(metric), metric.activeCount);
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
      followedIndex = chooseFollowedMode(*saddleEigen, haveMetric ? &metric : nullptr);
    }
    StepRecord row;
    row.energy = energy;
    row.maxForce = measurements.maxForce;
    row.rmsForce = measurements.rmsForce;
    row.maxStep = measurements.maxStep;
    row.rmsStep = measurements.rmsStep;
    row.trustRadius = trustRadius;
    row.actual = previousEnergyChange;
    row.constraintResidual = constraintResidual;
    row.fingerprint = fingerprint;
    row.hessianSource = source;
    row.metricBuilds = static_cast<std::uint32_t>(headBuilds);
    if (haveMetric) {
      row.rank = static_cast<std::uint32_t>(metric.activeCount);
      row.metricRoute = metric.route;
      row.metricNearCut = metric.nearCut;
      row.algebraSeconds = algebraSeconds;
    }
    if (saddle) {
      row.negativeEigenvalues = saddleEigen ? saddleEigen->negative : 0;
      row.followedMode = followedIndex;
    }
    result.trajectory.push_back(row);

    if (Converged(measurements, criteria, iteration > 0, previousEnergyChange) &&
        (!saddle || (saddleEigen && saddleEigen->negative == 1)) &&
        constraintResidual <= options.constraintTolerance) {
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
          std::string gateMessage;
          std::vector<double> internalFinal;
          const Status transformed = InternalHessianFromCartesian(
              internals, coordinates, gradient, finalHessian, metric, internalFinal,
              gateMessage);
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
          const std::size_t active = metric.activeCount;
          const std::vector<double> hd =
              DelocalisedHessian(internalFinal, metric, n);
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
      fillConstraintForces(metric, result.gradient);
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
    InternalMetric trialMetric;
    std::uint64_t stepGeneration = 0;
    if (internal) {
      const std::size_t n = internals.PrimitiveCount();
      const std::size_t active = metric.activeCount;
      previousCoordinates.assign(coordinates.begin(), coordinates.end());
      const std::vector<double> gd = internals.ToDelocalisedGradient(metric, gradient);
      std::vector<double> dq(n, 0.0);
      if (constrained) {
        const std::size_t equations = equationPrimitive.size();
        std::vector<std::vector<double>> constraintRows(
            equations, std::vector<double>(active, 0.0));
        for (std::size_t k = 0; k < equations; ++k) {
          for (std::size_t a = 0; a < active; ++a) {
            constraintRows[k][a] = metric.delocalised[equationPrimitive[k] * active + a];
          }
        }
        std::vector<double> gram(equations * equations, 0.0);
        double trace = 0.0;
        for (std::size_t k = 0; k < equations; ++k) {
          for (std::size_t l = 0; l < equations; ++l) {
            double sum = 0.0;
            for (std::size_t a = 0; a < active; ++a) {
              sum += constraintRows[k][a] * constraintRows[l][a];
            }
            gram[k * equations + l] = sum;
          }
          trace += gram[k * equations + k];
        }
        std::vector<double> gramValues;
        std::vector<double> gramVectors;
        std::vector<double> gramCopy = gram;
        if (!internal::SymmetricEigen(gramCopy, equations, gramValues, gramVectors)) {
          result.status = Status::kNotConverged;
          result.reason = Reason::kEigenFailure;
          result.message = "the constraint Gram matrix's eigen-decomposition did not converge";
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
        if (gramValues[0] < 1e-8 * std::max(1.0, trace)) {
          const bool infeasible = iteration > 0 && constraintResidual > 1e-6;
          result.reason =
              infeasible ? Reason::kConstraintInfeasible : Reason::kConstraintDependent;
          result.status = StatusOf(result.reason);
          if (infeasible) {
            result.message = "the constraint set became dependent with residual " +
                             std::to_string(constraintResidual);
          } else {
            std::vector<std::size_t> involved;
            for (std::size_t k = 0; k < equations; ++k) {
              if (std::abs(gramVectors[k * equations]) > 0.1) {
                const std::size_t ci = equationConstraint[k];
                if (std::find(involved.begin(), involved.end(), ci) == involved.end()) {
                  involved.push_back(ci);
                }
              }
            }
            std::sort(involved.begin(), involved.end());
            std::string names;
            for (std::size_t index : involved) {
              if (!names.empty()) {
                names += ", ";
              }
              names += std::to_string(index);
            }
            result.message = "the constraint set is linearly dependent (constraints " + names + ")";
          }
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
        constraintResidualHistory.push_back(constraintResidual);
        if (constraintResidualHistory.size() > 20 && constraintResidualHistory.back() > 1e-6) {
          const std::size_t total = constraintResidualHistory.size();
          double recent = std::numeric_limits<double>::max();
          double before = std::numeric_limits<double>::max();
          for (std::size_t i = total - 20; i < total; ++i) {
            recent = std::min(recent, constraintResidualHistory[i]);
          }
          for (std::size_t i = 0; i + 20 < total; ++i) {
            before = std::min(before, constraintResidualHistory[i]);
          }
          if (recent > 0.9 * before) {
            result.reason = Reason::kConstraintInfeasible;
            result.status = StatusOf(result.reason);
            result.message =
                "the constraint residual stalled at " + std::to_string(constraintResidual);
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            fillConstraintForces(metric, result.gradient);
            return result;
          }
        }
        // The correction step s_c = C Gamma^-1 delta, capped to R / 2.
        std::vector<double> multipliers(equations, 0.0);
        for (std::size_t mode = 0; mode < equations; ++mode) {
          double weight = 0.0;
          for (std::size_t k = 0; k < equations; ++k) {
            weight += gramVectors[k * equations + mode] * constraintDelta[k];
          }
          weight /= gramValues[mode];
          for (std::size_t k = 0; k < equations; ++k) {
            multipliers[k] += gramVectors[k * equations + mode] * weight;
          }
        }
        std::vector<double> correction(active, 0.0);
        for (std::size_t a = 0; a < active; ++a) {
          double sum = 0.0;
          for (std::size_t k = 0; k < equations; ++k) {
            sum += constraintRows[k][a] * multipliers[k];
          }
          correction[a] = sum;
        }
        double correctionNorm = NormOf(correction);
        if (correctionNorm > 0.5 * trustRadius) {
          const double scale = 0.5 * trustRadius / correctionNorm;
          for (double& value : correction) {
            value *= scale;
          }
          correctionNorm = NormOf(correction);
        }
        const auto hessianClock = std::chrono::steady_clock::now();
        const std::vector<double> hd = buildDelocalisedHessian(metric);
        algebraSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - hessianClock).count();
        std::vector<double> shifted = gd;
        for (std::size_t a = 0; a < active; ++a) {
          double sum = 0.0;
          for (std::size_t b = 0; b < active; ++b) {
            sum += hd[a * active + b] * correction[b];
          }
          shifted[a] += sum;
        }
        const std::vector<std::vector<double>> freeBasis =
            ComplementBasis(constraintRows, active);
        const std::size_t freeCount = freeBasis.size();
        std::vector<double> freeGradient(freeCount, 0.0);
        std::vector<std::vector<double>> hessianOnBasis(freeCount,
                                                        std::vector<double>(active, 0.0));
        for (std::size_t j = 0; j < freeCount; ++j) {
          double dot = 0.0;
          for (std::size_t a = 0; a < active; ++a) {
            dot += freeBasis[j][a] * shifted[a];
          }
          freeGradient[j] = dot;
          for (std::size_t a = 0; a < active; ++a) {
            double sum = 0.0;
            for (std::size_t b = 0; b < active; ++b) {
              sum += hd[a * active + b] * freeBasis[j][b];
            }
            hessianOnBasis[j][a] = sum;
          }
        }
        std::vector<double> freeHessian(freeCount * freeCount, 0.0);
        for (std::size_t j = 0; j < freeCount; ++j) {
          for (std::size_t l = 0; l < freeCount; ++l) {
            double sum = 0.0;
            for (std::size_t a = 0; a < active; ++a) {
              sum += freeBasis[l][a] * hessianOnBasis[j][a];
            }
            freeHessian[j * freeCount + l] = sum;
          }
        }
        const double remaining =
            std::sqrt(std::max(trustRadius * trustRadius - correctionNorm * correctionNorm,
                               (0.1 * trustRadius) * (0.1 * trustRadius)));
        const RfoStep rfo = RestrictedStep(freeHessian, freeGradient, freeCount, remaining);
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
        std::vector<double> total = correction;
        for (std::size_t j = 0; j < freeCount; ++j) {
          for (std::size_t a = 0; a < active; ++a) {
            total[a] += freeBasis[j][a] * rfo.step[j];
          }
        }
        double linear = 0.0;
        double quadratic = 0.0;
        for (std::size_t a = 0; a < active; ++a) {
          double sum = 0.0;
          for (std::size_t b = 0; b < active; ++b) {
            sum += hd[a * active + b] * total[b];
          }
          quadratic += total[a] * sum;
          linear += gd[a] * total[a];
        }
        predicted = linear + 0.5 * quadratic;
        stepNorm = NormOf(total);
        for (std::size_t r = 0; r < n; ++r) {
          double sum = 0.0;
          for (std::size_t a = 0; a < active; ++a) {
            sum += metric.delocalised[r * active + a] * total[a];
          }
          dq[r] = sum;
        }
      } else {
        RfoStep rfo;
        if (saddle) {
          rfo = SaddleStep(*saddleEigen, gd, active, trustRadius, followedIndex);
        } else {
          const auto hessianClock = std::chrono::steady_clock::now();
          const std::vector<double> hd = buildDelocalisedHessian(metric);
          algebraSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                          hessianClock)
                                .count();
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
        for (std::size_t r = 0; r < n; ++r) {
          double sum = 0.0;
          for (std::size_t k = 0; k < active; ++k) {
            sum += metric.delocalised[r * active + k] * rfo.step[k];
          }
          dq[r] = sum;
        }
      }
      std::vector<double> trial;
      stepGeneration = internals.ReferenceGeneration();
      const auto backClock = std::chrono::steady_clock::now();
      const Status backStatus = internals.BackTransform(coordinates, dq, metric, backTransform,
                                                        trial, trialMetric, text);
      algebraSeconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - backClock).count();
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
      bool snapped = false;
      double symmetryCorrection = 0.0;
      if (constrained) {
        for (std::size_t atom : frozenAtoms) {
          for (std::size_t d = 0; d < 3; ++d) {
            if (trial[3 * atom + d] != startCoordinates[3 * atom + d]) {
              snapped = true;
            }
            trial[3 * atom + d] = startCoordinates[3 * atom + d];
          }
        }
        symmetryCorrection = projectStep(trial, coordinates);
        // A dihedral primitive's derivative is singular at a linear bond
        // angle; the trial may not carry a constrained dihedral there.
        for (std::size_t k = 0; k < equationPrimitive.size(); ++k) {
          if (!equationDihedral[k]) {
            continue;
          }
          const auto& atoms = internals.Primitives()[equationPrimitive[k]].atoms;
          const double first = AngleAt(trial, atoms[0], atoms[1], atoms[2]);
          const double second = AngleAt(trial, atoms[1], atoms[2], atoms[3]);
          if (first > linearAngleBar || second > linearAngleBar) {
            result.reason = Reason::kConstraintDegenerate;
            result.status = StatusOf(result.reason);
            result.message = "a dihedral constraint reached a linear angle";
            result.coordinates = coordinates;
            result.energy = energy;
            result.gradient = gradient;
            return result;
          }
        }
      } else if (symmetry.active) {
        symmetryCorrection = projectStep(trial, coordinates);
      }
      for (std::size_t i = 0; i < dimension; ++i) {
        cartesianStep[i] = trial[i] - coordinates[i];
      }
      coordinates = trial;
      std::size_t snappedBuilds = 0;
      if (snapped || symmetryCorrection > 0.0) {
        // The frozen snap or the symmetry projection moved the trial off the
        // point the trial metric was built at; the cached trial metric must
        // belong to the final trial point.
        InternalMetric snappedMetric;
        const auto snapClock = std::chrono::steady_clock::now();
        const Status snapStatus = internals.Metric(coordinates, snappedMetric, text);
        algebraSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - snapClock).count();
        if (snapStatus != Status::kOk) {
          result.reason = snapStatus == Status::kInvalidArgument
                              ? Reason::kInvalidInput
                              : Reason::kEigenFailure;
          result.status = StatusOf(result.reason);
          result.message = text;
          result.coordinates = coordinates;
          result.energy = energy;
          result.gradient = gradient;
          return result;
        }
        trialMetric = std::move(snappedMetric);
        snappedBuilds = 1;
      }
      StepRecord& stepRow = result.trajectory.back();
      stepRow.backTransformIterations = static_cast<std::uint32_t>(backTransform.iterations);
      stepRow.backTransformInnerIterations =
          static_cast<std::uint32_t>(backTransform.innerIterations);
      stepRow.backTransformRefactors = static_cast<std::uint32_t>(backTransform.refactors);
      stepRow.backTransformResidual = backTransform.projectedResidual;
      stepRow.backTransformFallback = backTransform.fellBackToFirstOrder;
      stepRow.metricBuilds += static_cast<std::uint32_t>(backTransform.iterations + snappedBuilds);
      stepRow.metricNearCut =
          stepRow.metricNearCut || backTransform.nearCut || trialMetric.nearCut;
      stepRow.algebraSeconds = algebraSeconds;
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
      std::vector<double> trial(coordinates.begin(), coordinates.end());
      for (std::size_t i = 0; i < dimension; ++i) {
        trial[i] += rfo.step[i];
      }
      projectStep(trial, coordinates);
      for (std::size_t i = 0; i < dimension; ++i) {
        cartesianStep[i] = trial[i] - coordinates[i];
        coordinates[i] = trial[i];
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
      revertTrial(coordinates, cartesianStep);
      result.coordinates = coordinates;
      result.energy = energy;
      result.gradient = gradient;
      return result;
    }

    if (trialStatus == Status::kOk && usable && trialPoint.converged && symmetry.active) {
      symmetry.Project(trialPoint.gradient);
    }

    if (!usable || !trialPoint.converged) {
      // A refused or unconverged trial: retake the step at a smaller radius.
      revertTrial(coordinates, cartesianStep);
      ++consecutiveRejections;
      consecutiveBoundRejections = 0;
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
        // coordinates holds the trial point here; the old point is the stored
        // start of the step and its metric is the loop-head metric. The
        // rotation references were refreshed at the old point and serve both
        // metrics within this step.
        const std::size_t n = internals.PrimitiveCount();
        const std::vector<double> s = internals.Difference(internals.Values(coordinates),
                                                           internals.Values(previousCoordinates));
        const std::vector<double> oldGradient = internals.ToInternalGradient(metric, gradient);
        const std::vector<double> newGradient =
            internals.ToInternalGradient(trialMetric, trialPoint.gradient);
        std::vector<double> y(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
          y[r] = newGradient[r] - oldGradient[r];
        }
        BfgsUpdate(hessian, s, y, n);
      } else {
        std::vector<double> y(dimension, 0.0);
        for (std::size_t i = 0; i < dimension; ++i) {
          y[i] = trialPoint.gradient[i] - gradient[i];
        }
        BfgsUpdate(hessian, cartesianStep, y, dimension);
      }
      revertTrial(coordinates, cartesianStep);
      ++consecutiveRejections;
      // A rejection counts towards collapse only when the step reached the
      // trust radius: a radius the step does not touch cannot be the reason
      // the step failed. A step inside the radius (the augmented-Hessian step
      // was taken unscaled) breaks the streak.
      if (stepNorm >= (1.0 - 1e-9) * trustRadius) {
        ++consecutiveBoundRejections;
      } else {
        consecutiveBoundRejections = 0;
      }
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
      if (consecutiveBoundRejections >= 3 && trustRadius <= options.minTrustRadius) {
        std::string diagnosis;
        const bool consistent = DirectionalCheck(surface, coordinates, gradient, cartesianStep,
                                                 result.surfaceCalls, result.directional, diagnosis);
        result.reason = consistent ? Reason::kTrustCollapse : Reason::kGradientInconsistent;
        result.status = StatusOf(result.reason);
        result.message = diagnosis.empty() ? "the trust radius reached its floor" : diagnosis;
        result.coordinates = coordinates;
        result.energy = energy;
        result.gradient = gradient;
        fillConstraintForces(metric, result.gradient);
        return result;
      }
      continue;
    }

    bool updateSkipped = false;
    if (internal) {
      const std::size_t n = internals.PrimitiveCount();
      const std::vector<double> s = internals.Difference(internals.Values(coordinates),
                                                         internals.Values(previousCoordinates));
      const std::vector<double> oldGradient = internals.ToInternalGradient(metric, gradient);
      const std::vector<double> newGradient =
          internals.ToInternalGradient(trialMetric, trialPoint.gradient);
      std::vector<double> y(n, 0.0);
      for (std::size_t r = 0; r < n; ++r) {
        y[r] = newGradient[r] - oldGradient[r];
      }
      updateSkipped =
          saddle ? !BofillUpdate(hessian, s, y, n) : !BfgsUpdate(hessian, s, y, n);
      // The trial metric is the loop-head metric of the next accepted point.
      storeMetric(coordinates, stepGeneration, std::move(trialMetric));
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
    consecutiveBoundRejections = 0;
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
      // it the Hessian, whose coordinates no longer exist. A start Hessian
      // keeps its role and is transformed again with the K term at the rebuilt
      // geometry; without one the model Hessian is rebuilt.
      std::string rebuildMessage;
      if (InternalCoordinates::Create(atomicNumbers, coordinates, coordinateOptions, internals,
                                      rebuildMessage) == Status::kOk) {
        if (constrained) {
          buildConstraintEquations();
        }
        clearMetricCache();
        const std::size_t rebuildBuildsBefore = cache.builds;
        const double rebuildSecondsBefore = cache.seconds;
        std::vector<double> rebuilt;
        bool transformed = false;
        if (!startHessian.empty()) {
          const InternalMetric* rebuildMetric = nullptr;
          if (getMetric(coordinates, rebuildMetric) == Status::kOk) {
            const auto transformClock = std::chrono::steady_clock::now();
            std::string transformMessage;
            transformed = InternalHessianFromCartesian(internals, coordinates, gradient,
                                                       startHessian, *rebuildMetric, rebuilt,
                                                       transformMessage) == Status::kOk;
            cache.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                           transformClock)
                                 .count();
          }
        }
        pendingMetricBuilds += cache.builds - rebuildBuildsBefore;
        pendingMetricSeconds += cache.seconds - rebuildSecondsBefore;
        if (transformed) {
          source = startSource;
        } else {
          rebuilt = unitModel ? UnitModelHessian(internals)
                              : ModelHessian(internals, atomicNumbers, coordinates);
          source = HessianSource::kModel;
        }
        hessian = std::move(rebuilt);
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
  if (internal) {
    const InternalMetric* finalMetricPtr = nullptr;
    if (getMetric(coordinates, finalMetricPtr) == Status::kOk) {
      fillConstraintForces(*finalMetricPtr, result.gradient);
    }
  }
  return result;
}

OptimizationResult Optimize(Surface& surface, std::span<const double> start,
                            std::span<const int> atomicNumbers, const OptimizerOptions& options) {
  std::vector<double> startReference(start.begin(), start.end());
  OptimizationResult result = OptimizeCore(surface, start, atomicNumbers, options, startReference);
  FillFinalFrame(result.coordinates, startReference, result);
  return result;
}

}  // namespace procrustics
