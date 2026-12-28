#include "procrustics/harmonic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "allocation_guard.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {

namespace {

bool AllFinite(std::span<const double> values) {
  for (double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

/// Orthogonalises \p vector against the columns of \p basis and normalises it.
/// Returns false when the remaining norm is below 1e-10 of the original norm.
bool OrthogonaliseAndNormalise(std::vector<double>& vector,
                               const std::vector<std::vector<double>>& basis) {
  const double original = [&]() {
    double sum = 0.0;
    for (double value : vector) {
      sum += value * value;
    }
    return std::sqrt(sum);
  }();
  if (!(original > 0.0)) {
    return false;
  }
  for (const std::vector<double>& column : basis) {
    double dot = 0.0;
    for (std::size_t i = 0; i < vector.size(); ++i) {
      dot += column[i] * vector[i];
    }
    for (std::size_t i = 0; i < vector.size(); ++i) {
      vector[i] -= dot * column[i];
    }
  }
  double norm = 0.0;
  for (double value : vector) {
    norm += value * value;
  }
  norm = std::sqrt(norm);
  if (norm <= 1e-10 * original) {
    return false;
  }
  for (double& value : vector) {
    value /= norm;
  }
  return true;
}

/// Projects a symmetric matrix onto a subspace given by orthonormal columns.
std::vector<double> SubspaceHessian(const std::vector<double>& matrix, std::size_t dimension,
                                    const std::vector<double>& basis, std::size_t count) {
  std::vector<double> left(count * dimension, 0.0);
  for (std::size_t a = 0; a < count; ++a) {
    for (std::size_t j = 0; j < dimension; ++j) {
      double sum = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        sum += basis[i * count + a] * matrix[i * dimension + j];
      }
      left[a * dimension + j] = sum;
    }
  }
  std::vector<double> reduced(count * count, 0.0);
  for (std::size_t a = 0; a < count; ++a) {
    for (std::size_t b = 0; b < count; ++b) {
      double sum = 0.0;
      for (std::size_t j = 0; j < dimension; ++j) {
        sum += left[a * dimension + j] * basis[j * count + b];
      }
      reduced[a * count + b] = sum;
    }
  }
  return reduced;
}

}  // namespace

Status ComputeHarmonicData(std::span<const double> coordinates, std::span<const double> masses,
                           std::span<const double> hessian, HarmonicData& data,
                           std::string& message) {
  return detail::GuardAllocation(&message, [&]() -> Status {
  data = HarmonicData{};
  if (coordinates.size() % 3 != 0 || coordinates.empty() ||
      masses.size() != coordinates.size() / 3) {
    message = "harmonic data: coordinates (3N) and masses (N) must agree on a positive atom count";
    return Status::kInvalidArgument;
  }
  const std::size_t atomCount = masses.size();
  const std::size_t dimension = coordinates.size();
  if (hessian.size() != dimension * dimension) {
    message = "harmonic data: the Hessian must be 3N by 3N";
    return Status::kInvalidArgument;
  }
  if (!AllFinite(coordinates) || !AllFinite(hessian)) {
    message = "harmonic data: coordinates and Hessian must be finite";
    return Status::kInvalidArgument;
  }
  for (double mass : masses) {
    if (!std::isfinite(mass) || !(mass > 0.0)) {
      message = "harmonic data: every mass must be positive and finite";
      return Status::kInvalidArgument;
    }
  }

  double maxAbs = 0.0;
  double maxAsymmetry = 0.0;
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = 0; j < dimension; ++j) {
      maxAbs = std::max(maxAbs, std::abs(hessian[i * dimension + j]));
      maxAsymmetry =
          std::max(maxAsymmetry, std::abs(hessian[i * dimension + j] - hessian[j * dimension + i]));
    }
  }
  if (maxAsymmetry > 1e-8 * maxAbs) {
    message = "harmonic data: the Hessian is not symmetric";
    return Status::kInvalidArgument;
  }

  std::vector<double> massPerDirection(dimension, 0.0);
  std::vector<double> massPerAtom(atomCount, 0.0);
  double totalMass = 0.0;
  for (std::size_t atom = 0; atom < atomCount; ++atom) {
    massPerAtom[atom] = masses[atom] * kAtomicMassUnitToElectronMass;
    totalMass += masses[atom];
    for (int d = 0; d < 3; ++d) {
      massPerDirection[3 * atom + static_cast<std::size_t>(d)] = massPerAtom[atom];
    }
  }

  std::array<double, 3> centre{0.0, 0.0, 0.0};
  for (std::size_t atom = 0; atom < atomCount; ++atom) {
    for (int d = 0; d < 3; ++d) {
      centre[static_cast<std::size_t>(d)] +=
          massPerAtom[atom] * coordinates[3 * atom + static_cast<std::size_t>(d)];
    }
  }
  double totalElectronMass = 0.0;
  for (double mass : massPerAtom) {
    totalElectronMass += mass;
  }
  for (double& value : centre) {
    value /= totalElectronMass;
  }

  std::vector<double> relative(dimension, 0.0);
  for (std::size_t atom = 0; atom < atomCount; ++atom) {
    for (int d = 0; d < 3; ++d) {
      relative[3 * atom + static_cast<std::size_t>(d)] =
          coordinates[3 * atom + static_cast<std::size_t>(d)] - centre[static_cast<std::size_t>(d)];
    }
  }

  std::vector<double> inertia(9, 0.0);
  for (std::size_t atom = 0; atom < atomCount; ++atom) {
    const double mass = massPerAtom[atom];
    const std::array<double, 3> r = {relative[3 * atom], relative[3 * atom + 1],
                                     relative[3 * atom + 2]};
    const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        inertia[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(b)] +=
            mass * ((a == b ? r2 : 0.0) - r[static_cast<std::size_t>(a)] *
                                                r[static_cast<std::size_t>(b)]);
      }
    }
  }
  for (int a = 0; a < 3; ++a) {
    for (int b = a + 1; b < 3; ++b) {
      const double average =
          0.5 * (inertia[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(b)] +
                 inertia[static_cast<std::size_t>(b) * 3 + static_cast<std::size_t>(a)]);
      inertia[static_cast<std::size_t>(a) * 3 + static_cast<std::size_t>(b)] = average;
      inertia[static_cast<std::size_t>(b) * 3 + static_cast<std::size_t>(a)] = average;
    }
  }
  std::vector<double> inertiaWork = inertia;
  std::vector<double> inertiaValues;
  std::vector<double> inertiaVectors;
  if (!internal::SymmetricEigen(inertiaWork, 3, inertiaValues, inertiaVectors)) {
    message = "harmonic data: the inertia tensor did not diagonalise";
    return Status::kNotConverged;
  }
  std::array<double, 3> principalMoments{};
  std::array<std::array<double, 3>, 3> principalAxes{};
  for (std::size_t k = 0; k < 3; ++k) {
    const std::size_t source = 2 - k;
    // The inertia tensor is positive semidefinite; a negative eigenvalue can
    // only be round-off about an exact zero mode.
    principalMoments[k] = std::max(0.0, inertiaValues[source]);
    for (std::size_t r = 0; r < 3; ++r) {
      principalAxes[k][r] = inertiaVectors[r * 3 + source];
    }
  }
  if (atomCount > 1 && !(principalMoments[0] > 0.0)) {
    message = "harmonic data: the geometry has no extent about its centre of mass";
    return Status::kInvalidArgument;
  }
  const bool linear =
      atomCount > 1 && principalMoments[2] <= kDefaultLinearityThreshold * principalMoments[0];

  std::vector<std::vector<double>> removed;
  for (int d = 0; d < 3; ++d) {
    std::vector<double> translation(dimension, 0.0);
    for (std::size_t atom = 0; atom < atomCount; ++atom) {
      translation[3 * atom + static_cast<std::size_t>(d)] =
          std::sqrt(massPerDirection[3 * atom + static_cast<std::size_t>(d)]);
    }
    double norm = 0.0;
    for (double value : translation) {
      norm += value * value;
    }
    norm = std::sqrt(norm);
    for (double& value : translation) {
      value /= norm;
    }
    removed.push_back(std::move(translation));
  }

  if (atomCount > 1) {
    std::array<std::array<double, 3>, 3> rotationAxes{};
    std::size_t rotationCount = 0;
    if (linear) {
      if (!(principalMoments[1] > 0.0)) {
        message = "harmonic data: a linear geometry needs two non-zero principal moments";
        return Status::kInvalidArgument;
      }
      rotationAxes[0] = principalAxes[0];
      rotationAxes[1] = principalAxes[1];
      rotationCount = 2;
    } else {
      rotationAxes[0] = {1.0, 0.0, 0.0};
      rotationAxes[1] = {0.0, 1.0, 0.0};
      rotationAxes[2] = {0.0, 0.0, 1.0};
      rotationCount = 3;
    }
    for (std::size_t axisIndex = 0; axisIndex < rotationCount; ++axisIndex) {
      const std::array<double, 3>& axis = rotationAxes[axisIndex];
      std::vector<double> rotation(dimension, 0.0);
      for (std::size_t atom = 0; atom < atomCount; ++atom) {
        const double x = relative[3 * atom];
        const double y = relative[3 * atom + 1];
        const double z = relative[3 * atom + 2];
        const double moved[3] = {axis[1] * z - axis[2] * y, axis[2] * x - axis[0] * z,
                                 axis[0] * y - axis[1] * x};
        const double rootMass = std::sqrt(massPerAtom[atom]);
        for (int d = 0; d < 3; ++d) {
          rotation[3 * atom + static_cast<std::size_t>(d)] =
              rootMass * moved[static_cast<std::size_t>(d)];
        }
      }
      // The translation vectors and previously kept rotations are already
      // orthonormal; removing their components makes this generator orthogonal
      // to the rigid subspace already collected.
      if (!OrthogonaliseAndNormalise(rotation, removed)) {
        message = "harmonic data: the rotation generators are linearly dependent";
        return Status::kInvalidArgument;
      }
      removed.push_back(std::move(rotation));
    }
  }

  const std::size_t removedCount = removed.size();
  const std::size_t vibrationalCount = dimension - removedCount;
  std::vector<double> projector(dimension * dimension, 0.0);
  for (std::size_t i = 0; i < dimension; ++i) {
    projector[i * dimension + i] = 1.0;
  }
  for (const std::vector<double>& column : removed) {
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        projector[i * dimension + j] -= column[i] * column[j];
      }
    }
  }
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = i + 1; j < dimension; ++j) {
      const double average =
          0.5 * (projector[i * dimension + j] + projector[j * dimension + i]);
      projector[i * dimension + j] = average;
      projector[j * dimension + i] = average;
    }
  }
  std::vector<double> projectorWork = projector;
  std::vector<double> projectorValues;
  std::vector<double> projectorVectors;
  if (!internal::SymmetricEigen(projectorWork, dimension, projectorValues, projectorVectors)) {
    message = "harmonic data: the vibrational projector did not diagonalise";
    return Status::kNotConverged;
  }
  std::vector<double> vibrationalBasis(dimension * vibrationalCount, 0.0);
  std::size_t selected = 0;
  for (std::size_t column = 0; column < dimension; ++column) {
    if (projectorValues[column] > 0.5 && selected < vibrationalCount) {
      for (std::size_t row = 0; row < dimension; ++row) {
        vibrationalBasis[row * vibrationalCount + selected] =
            projectorVectors[row * dimension + column];
      }
      ++selected;
    }
  }
  if (selected != vibrationalCount) {
    message = "harmonic data: the vibrational projector has the wrong rank";
    return Status::kNotConverged;
  }

  std::vector<double> massWeighted(dimension * dimension, 0.0);
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t j = 0; j < dimension; ++j) {
      const double symmetric = 0.5 * (hessian[i * dimension + j] + hessian[j * dimension + i]);
      massWeighted[i * dimension + j] =
          symmetric / std::sqrt(massPerDirection[i] * massPerDirection[j]);
    }
  }

  std::vector<double> eigenvalues;
  std::vector<double> modeVectors(dimension * vibrationalCount, 0.0);
  if (vibrationalCount > 0) {
    std::vector<double> reduced = SubspaceHessian(massWeighted, dimension, vibrationalBasis,
                                                  vibrationalCount);
    for (std::size_t i = 0; i < vibrationalCount; ++i) {
      for (std::size_t j = i + 1; j < vibrationalCount; ++j) {
        const double average =
            0.5 * (reduced[i * vibrationalCount + j] + reduced[j * vibrationalCount + i]);
        reduced[i * vibrationalCount + j] = average;
        reduced[j * vibrationalCount + i] = average;
      }
    }
    std::vector<double> reducedWork = reduced;
    std::vector<double> reducedValues;
    std::vector<double> reducedVectors;
    if (!internal::SymmetricEigen(reducedWork, vibrationalCount, reducedValues, reducedVectors)) {
      message = "harmonic data: the vibrational block did not diagonalise";
      return Status::kNotConverged;
    }
    for (std::size_t k = 0; k < vibrationalCount; ++k) {
      const std::size_t source = vibrationalCount - 1 - k;
      eigenvalues.push_back(reducedValues[source]);
      for (std::size_t i = 0; i < dimension; ++i) {
        double component = 0.0;
        for (std::size_t a = 0; a < vibrationalCount; ++a) {
          component += vibrationalBasis[i * vibrationalCount + a] *
                       reducedVectors[a * vibrationalCount + source];
        }
        modeVectors[i * vibrationalCount + k] = component;
      }
      // Phase convention: the largest-magnitude component is positive, ties
      // broken by the lowest coordinate index.
      std::size_t pivot = 0;
      double largest = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        const double magnitude = std::abs(modeVectors[i * vibrationalCount + k]);
        if (magnitude > largest) {
          largest = magnitude;
          pivot = i;
        }
      }
      if (modeVectors[pivot * vibrationalCount + k] < 0.0) {
        for (std::size_t i = 0; i < dimension; ++i) {
          modeVectors[i * vibrationalCount + k] =
              -modeVectors[i * vibrationalCount + k];
        }
      }
    }
  }

  data.atomCount = atomCount;
  data.totalMass = totalMass;
  data.linear = linear;
  data.vibrationalModeCount = vibrationalCount;
  data.eigenvalues = std::move(eigenvalues);
  data.frequenciesHartree.resize(vibrationalCount);
  data.frequencies.resize(vibrationalCount);
  data.imaginary.resize(vibrationalCount, false);
  data.normalModes.resize(dimension * vibrationalCount);
  data.normalToCartesian.resize(dimension * vibrationalCount);
  data.cartesianToNormal.resize(vibrationalCount * dimension);
  data.principalMoments = principalMoments;
  data.principalAxes = principalAxes;
  for (std::size_t k = 0; k < vibrationalCount; ++k) {
    const double eigenvalue = data.eigenvalues[k];
    const double magnitude = std::sqrt(std::abs(eigenvalue));
    const bool isImaginary = eigenvalue < 0.0;
    const double signedHartree = isImaginary ? -magnitude : magnitude;
    data.imaginary[k] = isImaginary;
    data.frequenciesHartree[k] = signedHartree;
    data.frequencies[k] = signedHartree * kWavenumbersPerHartree;
    if (isImaginary) {
      ++data.imaginaryModeCount;
    } else {
      data.zeroPointEnergy += 0.5 * magnitude;
    }
    for (std::size_t i = 0; i < dimension; ++i) {
      const double massWeightedComponent = modeVectors[i * vibrationalCount + k];
      data.normalModes[i * vibrationalCount + k] = massWeightedComponent;
      const double rootMass = std::sqrt(massPerDirection[i]);
      data.normalToCartesian[i * vibrationalCount + k] = massWeightedComponent / rootMass;
      data.cartesianToNormal[k * dimension + i] = massWeightedComponent * rootMass;
    }
  }
  for (std::size_t k = 0; k < 3; ++k) {
    data.rotationalConstants[k] =
        principalMoments[k] > 0.0 ? kWavenumbersPerHartree / (2.0 * principalMoments[k]) : 0.0;
  }
  return Status::kOk;
  });
}

Status ComputeCubicQuarticForceConstants(Surface& surface, std::span<const double> coordinates,
                                         const HarmonicData& harmonic,
                                         const CubicQuarticOptions& options,
                                         CubicQuarticResult& result, std::string& message) {
  return detail::GuardAllocation(&message, [&]() -> Status {
  result = CubicQuarticResult{};
  if (!std::isfinite(options.step) || !(options.step > 0.0)) {
    message = "cubic/quartic force constants: the step must be positive and finite";
    return Status::kInvalidArgument;
  }
  const std::size_t modeCount = harmonic.vibrationalModeCount;
  const std::size_t dimension = 3 * harmonic.atomCount;
  if (harmonic.atomCount == 0 || coordinates.size() != dimension ||
      harmonic.eigenvalues.size() != modeCount || harmonic.frequenciesHartree.size() != modeCount ||
      harmonic.normalToCartesian.size() != dimension * modeCount) {
    message = "cubic/quartic force constants: the harmonic data does not match the coordinates";
    return Status::kInvalidArgument;
  }
  if (modeCount == 0) {
    message = "cubic/quartic force constants: the harmonic data has no vibrational modes";
    return Status::kInvalidArgument;
  }

  std::vector<double> modeCoordinates(dimension * modeCount);
  for (std::size_t i = 0; i < dimension; ++i) {
    for (std::size_t k = 0; k < modeCount; ++k) {
      modeCoordinates[i * modeCount + k] = harmonic.normalToCartesian[i * modeCount + k];
    }
  }
  const std::size_t cubicSize = modeCount * modeCount * modeCount;
  std::vector<double> rawCubic(cubicSize, 0.0);
  std::vector<double> rawQuartic(cubicSize, 0.0);

  // The equilibrium Hessian projected into the normal basis is diagonal with
  // the harmonic eigenvalues; the second differences subtract it directly.
  const auto projectHessian = [&](std::span<const double> hessian, std::string& text,
                                  std::vector<double>& projected) -> Status {
    if (!AllFinite(hessian)) {
      text = "cubic/quartic force constants: a displaced Hessian is not finite";
      return Status::kSurfaceFailed;
    }
    double largest = 0.0;
    double asymmetry = 0.0;
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        largest = std::max(largest, std::abs(hessian[i * dimension + j]));
        asymmetry = std::max(asymmetry, std::abs(hessian[i * dimension + j] -
                                                 hessian[j * dimension + i]));
      }
    }
    if (asymmetry > 1e-8 * largest) {
      text = "cubic/quartic force constants: a displaced Hessian is not symmetric";
      return Status::kSurfaceFailed;
    }
    std::vector<double> symmetric(dimension * dimension);
    for (std::size_t i = 0; i < dimension; ++i) {
      for (std::size_t j = 0; j < dimension; ++j) {
        symmetric[i * dimension + j] =
            0.5 * (hessian[i * dimension + j] + hessian[j * dimension + i]);
      }
    }
    std::vector<double> left(modeCount * dimension, 0.0);
    for (std::size_t a = 0; a < modeCount; ++a) {
      for (std::size_t j = 0; j < dimension; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < dimension; ++i) {
          sum += modeCoordinates[i * modeCount + a] * symmetric[i * dimension + j];
        }
        left[a * dimension + j] = sum;
      }
    }
    projected.assign(modeCount * modeCount, 0.0);
    for (std::size_t a = 0; a < modeCount; ++a) {
      for (std::size_t b = 0; b < modeCount; ++b) {
        double sum = 0.0;
        for (std::size_t j = 0; j < dimension; ++j) {
          sum += left[a * dimension + j] * modeCoordinates[j * modeCount + b];
        }
        projected[a * modeCount + b] = sum;
      }
    }
    return Status::kOk;
  };

  const auto evaluateHessian = [&](std::span<const double> point, std::vector<double>& projected,
                                   std::string& text) -> Status {
    ++result.hessianCalls;
    SurfacePoint evaluated;
    std::string innerMessage;
    const Status status = surface.Evaluate(point, Request::kEnergy | Request::kHessian,
                                           evaluated, innerMessage);
    if (status != Status::kOk) {
      text = "cubic/quartic force constants: " + innerMessage;
      return status;
    }
    if (!HasRequest(evaluated.fulfilled, Request::kHessian) ||
        evaluated.hessian.size() != dimension * dimension) {
      text = "cubic/quartic force constants: the surface did not produce a 3N x 3N Hessian";
      return Status::kUnsupported;
    }
    if (!evaluated.converged) {
      text = "cubic/quartic force constants: a displaced evaluation did not converge";
      return Status::kSurfaceFailed;
    }
    return projectHessian(evaluated.hessian, text, projected);
  };

  std::vector<double> plus(dimension, 0.0);
  std::vector<double> minus(dimension, 0.0);
  std::vector<double> projectedPlus;
  std::vector<double> projectedMinus;
  for (std::size_t k = 0; k < modeCount; ++k) {
    for (std::size_t i = 0; i < dimension; ++i) {
      const double displacement = options.step * harmonic.normalToCartesian[i * modeCount + k];
      plus[i] = coordinates[i] + displacement;
      minus[i] = coordinates[i] - displacement;
    }
    Status status = evaluateHessian(plus, projectedPlus, message);
    if (status != Status::kOk) {
      result = CubicQuarticResult{};
      return status;
    }
    status = evaluateHessian(minus, projectedMinus, message);
    if (status != Status::kOk) {
      result = CubicQuarticResult{};
      return status;
    }
    for (std::size_t a = 0; a < modeCount; ++a) {
      for (std::size_t b = 0; b < modeCount; ++b) {
        rawCubic[(a * modeCount + b) * modeCount + k] =
            (projectedPlus[a * modeCount + b] - projectedMinus[a * modeCount + b]) /
            (2.0 * options.step);
        const double equilibrium = a == b ? harmonic.eigenvalues[a] : 0.0;
        rawQuartic[(a * modeCount + b) * modeCount + k] =
            (projectedPlus[a * modeCount + b] + projectedMinus[a * modeCount + b] -
             2.0 * equilibrium) /
            (options.step * options.step);
      }
    }
  }

  result.modeCount = modeCount;
  result.step = options.step;
  result.cubic.assign(cubicSize, 0.0);
  for (std::size_t i = 0; i < modeCount; ++i) {
    for (std::size_t j = 0; j < modeCount; ++j) {
      for (std::size_t k = 0; k < modeCount; ++k) {
        std::array<std::size_t, 3> permutation = {i, j, k};
        std::sort(permutation.begin(), permutation.end());
        double sum = 0.0;
        std::size_t count = 0;
        do {
          sum += rawCubic[(permutation[0] * modeCount + permutation[1]) * modeCount +
                          permutation[2]];
          ++count;
        } while (std::next_permutation(permutation.begin(), permutation.end()));
        result.cubic[(i * modeCount + j) * modeCount + k] = sum / static_cast<double>(count);
      }
    }
  }
  result.quarticSemiDiagonal.assign(cubicSize, 0.0);
  for (std::size_t a = 0; a < modeCount; ++a) {
    for (std::size_t b = 0; b < modeCount; ++b) {
      for (std::size_t c = 0; c < modeCount; ++c) {
        result.quarticSemiDiagonal[(a * modeCount + b) * modeCount + c] =
            0.5 * (rawQuartic[(a * modeCount + b) * modeCount + c] +
                   rawQuartic[(b * modeCount + a) * modeCount + c]);
      }
    }
  }
  for (std::size_t a = 0; a < modeCount; ++a) {
    for (std::size_t b = 0; b < modeCount; ++b) {
      const double average =
          0.5 * (result.quarticSemiDiagonal[(a * modeCount + a) * modeCount + b] +
                 result.quarticSemiDiagonal[(b * modeCount + b) * modeCount + a]);
      result.quarticSemiDiagonal[(a * modeCount + a) * modeCount + b] = average;
      result.quarticSemiDiagonal[(b * modeCount + b) * modeCount + a] = average;
    }
  }
  result.quartic.assign(modeCount * modeCount, 0.0);
  for (std::size_t i = 0; i < modeCount; ++i) {
    for (std::size_t j = 0; j < modeCount; ++j) {
      result.quartic[i * modeCount + j] =
          result.quarticSemiDiagonal[(i * modeCount + i) * modeCount + j];
    }
  }
  if (!AllFinite(result.cubic) || !AllFinite(result.quartic) ||
      !AllFinite(result.quarticSemiDiagonal)) {
    result = CubicQuarticResult{};
    message = "cubic/quartic force constants: a force constant is not finite";
    return Status::kSurfaceFailed;
  }
  return Status::kOk;
  });
}

}  // namespace procrustics
