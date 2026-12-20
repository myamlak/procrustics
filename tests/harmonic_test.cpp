// Harmonic analysis and semi-numerical cubic/quartic force-constant gates.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "model_surfaces.hpp"
#include "procrustics/harmonic.hpp"
#include "procrustics/surface.hpp"
#include "procrustics/thermochemistry.hpp"

namespace procrustics {
namespace {

std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

void ExpectRelative(double actual, double expected, double tolerance) {
  const double scale = std::abs(expected);
  EXPECT_LE(std::abs(actual - expected), tolerance * scale)
      << "actual " << actual << " expected " << expected;
}

class OracleAdapter final : public Surface {
 public:
  explicit OracleAdapter(const testing::ModelSurface& model) : model_(model) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (request == Request::kNone) {
      message = "oracle adapter: empty request";
      return Status::kInvalidArgument;
    }
    ++calls_;
    const testing::OraclePoint evaluated = model_.Evaluate(coordinates);
    point = SurfacePoint{};
    point.energy = evaluated.energy;
    point.converged = true;
    point.fulfilled = Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient = evaluated.gradient;
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      point.hessian = evaluated.hessian;
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

  std::size_t Calls() const noexcept { return calls_; }

 private:
  const testing::ModelSurface& model_;
  std::size_t calls_ = 0;
};

/// A diatomic quartic bond: V = 1/2 k s^2 + 1/6 c3 s^3 + 1/24 c4 s^4 with
/// s = (z1 - z0) - r0.
class QuarticBondSurface final : public Surface {
 public:
  QuarticBondSurface(double forceConstant, double cubicConstant, double quarticConstant,
                     double equilibriumLength)
      : _k(forceConstant), _c3(cubicConstant), _c4(quarticConstant), _r0(equilibriumLength) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (coordinates.size() != 6) {
      message = "quartic bond: six coordinates expected";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "quartic bond: empty request";
      return Status::kInvalidArgument;
    }
    const double s = coordinates[5] - coordinates[2] - _r0;
    const double force = _k * s + 0.5 * _c3 * s * s + (1.0 / 6.0) * _c4 * s * s * s;
    const double curvature = _k + _c3 * s + 0.5 * _c4 * s * s;
    point = SurfacePoint{};
    point.energy = 0.5 * _k * s * s + (1.0 / 6.0) * _c3 * s * s * s +
                   (1.0 / 24.0) * _c4 * s * s * s * s;
    point.converged = true;
    point.fulfilled = Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient.assign(6, 0.0);
      point.gradient[2] = -force;
      point.gradient[5] = force;
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      point.hessian.assign(36, 0.0);
      point.hessian[2 * 6 + 2] = curvature;
      point.hessian[2 * 6 + 5] = -curvature;
      point.hessian[5 * 6 + 2] = -curvature;
      point.hessian[5 * 6 + 5] = curvature;
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

 private:
  double _k;
  double _c3;
  double _c4;
  double _r0;
};

/// Wraps a surface and injects one displaced-Hessian fault.
class FaultyHessianSurface final : public Surface {
 public:
  enum class Fault {
    kMissing,
    kUnconverged,
    kAsymmetric,
    kNonFinite,
  };

  FaultyHessianSurface(Surface& inner, Fault fault) : _inner(inner), _fault(fault) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (!HasRequest(request, Request::kHessian)) {
      return _inner.Evaluate(coordinates, request, point, message);
    }
    if (_fault == Fault::kMissing) {
      const Status status = _inner.Evaluate(coordinates, Request::kEnergy, point, message);
      point.fulfilled = Request::kEnergy;
      point.hessian.clear();
      return status;
    }
    const Status status = _inner.Evaluate(coordinates, request, point, message);
    if (status != Status::kOk) {
      return status;
    }
    if (_fault == Fault::kUnconverged) {
      point.converged = false;
    } else if (_fault == Fault::kAsymmetric && point.hessian.size() >= 9) {
      point.hessian[1] += 1.0;
    } else if (_fault == Fault::kNonFinite && !point.hessian.empty()) {
      point.hessian[0] = std::numeric_limits<double>::quiet_NaN();
    }
    return Status::kOk;
  }

 private:
  Surface& _inner;
  Fault _fault;
};

/// A quartic polynomial expressed directly in the mass-weighted normal
/// coordinates of a reference harmonic analysis.
class NormalPolynomialSurface final : public Surface {
 public:
  NormalPolynomialSurface(std::size_t atomCount, std::vector<double> massesElectron,
                          std::vector<double> referenceCoordinates,
                          std::vector<double> modeVectors, std::vector<double> eigenvalues,
                          std::vector<double> cubic)
      : _atomCount(atomCount),
        _masses(std::move(massesElectron)),
        _reference(std::move(referenceCoordinates)),
        _modes(std::move(modeVectors)),
        _eigenvalues(std::move(eigenvalues)),
        _cubic(std::move(cubic)) {
    _modeCount = _eigenvalues.size();
    const std::size_t dimension = 3 * _atomCount;
    _gradientVectors.assign(_modeCount * dimension, 0.0);
    for (std::size_t k = 0; k < _modeCount; ++k) {
      for (std::size_t i = 0; i < dimension; ++i) {
        const double mass = _masses[i / 3];
        _gradientVectors[k * dimension + i] = std::sqrt(mass) * _modes[i * _modeCount + k];
      }
    }
  }

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    const std::size_t dimension = 3 * _atomCount;
    if (coordinates.size() != dimension) {
      message = "normal polynomial: wrong coordinate count";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "normal polynomial: empty request";
      return Status::kInvalidArgument;
    }
    const std::size_t m = _modeCount;
    std::vector<double> q(m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      for (std::size_t i = 0; i < dimension; ++i) {
        q[k] += _gradientVectors[k * dimension + i] * (coordinates[i] - _reference[i]);
      }
    }
    double energy = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      energy += 0.5 * _eigenvalues[i] * q[i] * q[i];
    }
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t k = 0; k < m; ++k) {
          energy += (1.0 / 6.0) * _cubic[(i * m + j) * m + k] * q[i] * q[j] * q[k];
        }
      }
    }
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t k = 0; k < m; ++k) {
          for (std::size_t l = 0; l < m; ++l) {
            energy += (1.0 / 24.0) *
                      quarticEntry(i, j, k, l) * q[i] * q[j] * q[k] * q[l];
          }
        }
      }
    }
    point = SurfacePoint{};
    point.energy = energy;
    point.converged = true;
    point.fulfilled = Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      std::vector<double> dq(m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        dq[a] += _eigenvalues[a] * q[a];
      }
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t j = 0; j < m; ++j) {
          for (std::size_t k = 0; k < m; ++k) {
            dq[a] += 0.5 * _cubic[(a * m + j) * m + k] * q[j] * q[k];
          }
        }
      }
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t j = 0; j < m; ++j) {
          for (std::size_t k = 0; k < m; ++k) {
            for (std::size_t l = 0; l < m; ++l) {
              dq[a] += (1.0 / 6.0) * quarticEntry(a, j, k, l) * q[j] * q[k] * q[l];
            }
          }
        }
      }
      point.gradient.assign(dimension, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t i = 0; i < dimension; ++i) {
          point.gradient[i] += dq[a] * _gradientVectors[a * dimension + i];
        }
      }
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      std::vector<double> second(m * m, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        second[a * m + a] = _eigenvalues[a];
      }
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = 0; b < m; ++b) {
          for (std::size_t k = 0; k < m; ++k) {
            second[a * m + b] += _cubic[(a * m + b) * m + k] * q[k];
          }
          for (std::size_t k = 0; k < m; ++k) {
            for (std::size_t l = 0; l < m; ++l) {
              second[a * m + b] +=
                  0.5 * quarticEntry(a, b, k, l) * q[k] * q[l];
            }
          }
        }
      }
      point.hessian.assign(dimension * dimension, 0.0);
      for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = 0; b < m; ++b) {
          const double coefficient = second[a * m + b];
          for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
              point.hessian[i * dimension + j] += coefficient *
                                                   _gradientVectors[a * dimension + i] *
                                                   _gradientVectors[b * dimension + j];
            }
          }
        }
      }
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

  void SetSemiDiagonalQuartic(const std::vector<double>& semi) {
    _semiQuartic = semi;
    _hasSemiQuartic = true;
  }

  /// Sets the full semi-diagonal quartic tensor Phi_a b c c, row-major
  /// {M, M, M}, symmetric in a and b, in mass-weighted normal coordinates.
  void SetQuarticSemiDiagonalTensor(const std::vector<double>& tensor) {
    _semiTensor = tensor;
    _hasSemiTensor = true;
  }

 private:
  double quarticEntry(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const {
    const std::size_t m = _modeCount;
    if (_hasSemiTensor) {
      const std::array<std::size_t, 4> indices = {i, j, k, l};
      for (std::size_t candidate = 0; candidate < 4; ++candidate) {
        const std::size_t repeated = indices[candidate];
        std::size_t count = 0;
        for (std::size_t value : indices) {
          if (value == repeated) {
            ++count;
          }
        }
        if (count < 2) {
          continue;
        }
        std::array<std::size_t, 2> remaining{};
        std::size_t seen = 0;
        std::size_t skipped = 0;
        for (std::size_t value : indices) {
          if (value == repeated && skipped < 2) {
            ++skipped;
            continue;
          }
          remaining[seen++] = value;
        }
        return _semiTensor[(remaining[0] * m + remaining[1]) * m + repeated];
      }
      return 0.0;
    }
    if (!_hasSemiQuartic) {
      return 0.0;
    }
    std::array<std::size_t, 4> indices = {i, j, k, l};
    std::sort(indices.begin(), indices.end());
    if (indices[0] == indices[1] && indices[2] == indices[3]) {
      return _semiQuartic[indices[0] * m + indices[2]];
    }
    return 0.0;
  }

  std::size_t _atomCount = 0;
  std::size_t _modeCount = 0;
  std::vector<double> _masses;
  std::vector<double> _reference;
  std::vector<double> _modes;
  std::vector<double> _eigenvalues;
  std::vector<double> _cubic;
  std::vector<double> _gradientVectors;
  std::vector<double> _semiQuartic;
  std::vector<double> _semiTensor;
  bool _hasSemiQuartic = false;
  bool _hasSemiTensor = false;
};

std::array<double, 9> BentGeometry() {
  const double bond = 1.8;
  const double angle = 104.5 * std::numbers::pi / 180.0;
  return {0.0, 0.0, 0.0,
          bond, 0.0, 0.0,
          bond * std::cos(angle), bond * std::sin(angle), 0.0};
}

void ExpectOrthonormalProduct(const HarmonicData& data) {
  const std::size_t dimension = 3 * data.atomCount;
  const std::size_t m = data.vibrationalModeCount;
  for (std::size_t k = 0; k < m; ++k) {
    for (std::size_t l = 0; l < m; ++l) {
      double sum = 0.0;
      for (std::size_t i = 0; i < dimension; ++i) {
        sum += data.cartesianToNormal[k * dimension + i] *
               data.normalToCartesian[i * m + l];
      }
      EXPECT_NEAR(sum, k == l ? 1.0 : 0.0, 1e-12) << "normal transformation (" << k << "," << l
                                                  << ")";
    }
  }
}

TEST(HarmonicAnalysis, DiatomicLinearModeMatchesMassWeightedEigenvalue) {
  const double massH = 1.00782503223;
  const double massO = 15.99491461957;
  const double bondLength = 1.81;
  const double forceConstant = 0.36936;
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, bondLength};
  const std::vector<double> masses = {massH, massO};
  std::vector<double> hessian(36, 0.0);
  hessian[2 * 6 + 2] = forceConstant;
  hessian[2 * 6 + 5] = -forceConstant;
  hessian[5 * 6 + 2] = -forceConstant;
  hessian[5 * 6 + 5] = forceConstant;
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, hessian, data, message), Status::kOk)
      << message;
  EXPECT_EQ(data.atomCount, 2U);
  EXPECT_TRUE(data.linear);
  EXPECT_EQ(data.vibrationalModeCount, 1U);
  EXPECT_EQ(data.imaginaryModeCount, 0U);
  EXPECT_DOUBLE_EQ(data.totalMass, massH + massO);
  const double reducedMass =
      massH * massO / (massH + massO) * kAtomicMassUnitToElectronMass;
  const double eigenvalue = forceConstant / reducedMass;
  const double frequencyHartree = std::sqrt(eigenvalue);
  ExpectRelative(data.eigenvalues[0], eigenvalue, 1e-12);
  ExpectRelative(data.frequenciesHartree[0], frequencyHartree, 1e-12);
  ExpectRelative(data.frequencies[0], frequencyHartree * kWavenumbersPerHartree, 1e-12);
  ExpectRelative(data.zeroPointEnergy, 0.5 * frequencyHartree, 1e-12);
  EXPECT_FALSE(data.imaginary[0]);
  ExpectRelative(data.principalMoments[0], reducedMass * bondLength * bondLength, 1e-12);
  ExpectRelative(data.principalMoments[1], reducedMass * bondLength * bondLength, 1e-12);
  EXPECT_NEAR(data.principalMoments[2], 0.0, 1e-12);
  ExpectRelative(data.rotationalConstants[0],
                 kWavenumbersPerHartree / (2.0 * reducedMass * bondLength * bondLength), 1e-12);
  EXPECT_DOUBLE_EQ(data.rotationalConstants[2], 0.0);
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (std::size_t r = 0; r < 3; ++r) {
        dot += data.principalAxes[a][r] * data.principalAxes[b][r];
      }
      EXPECT_NEAR(dot, a == b ? 1.0 : 0.0, 1e-12);
    }
  }
  // The zero moment about the molecular axis is the z axis here.
  EXPECT_NEAR(std::abs(data.principalAxes[2][2]), 1.0, 1e-12);
  EXPECT_NEAR(data.principalAxes[2][0], 0.0, 1e-12);
  EXPECT_NEAR(data.principalAxes[2][1], 0.0, 1e-12);
  ExpectOrthonormalProduct(data);
  EXPECT_NEAR(data.normalModes[0], 0.0, 1e-14);
  EXPECT_NEAR(data.normalModes[1], 0.0, 1e-14);
  EXPECT_NEAR(data.normalModes[3], 0.0, 1e-14);
  EXPECT_NEAR(data.normalModes[4], 0.0, 1e-14);
  EXPECT_GT(std::abs(data.normalModes[2]) + std::abs(data.normalModes[5]), 0.5);
}

TEST(HarmonicAnalysis, LinearMoleculeOnATiltedAxisIsStillLinear) {
  const double massA = 12.0;
  const double massB = 15.99491461957;
  const double bondLength = 2.1;
  const std::array<double, 3> axis = {1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0),
                                      1.0 / std::sqrt(3.0)};
  std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t d = 0; d < 3; ++d) {
    coordinates[3 + d] = bondLength * axis[d];
  }
  const std::vector<double> masses = {massA, massB};
  const double forceConstant = 0.52;
  std::vector<double> hessian(36, 0.0);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      const double block = forceConstant * axis[i] * axis[j];
      hessian[i * 6 + j] += block;
      hessian[i * 6 + (3 + j)] -= block;
      hessian[(3 + i) * 6 + j] -= block;
      hessian[(3 + i) * 6 + (3 + j)] += block;
    }
  }
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, hessian, data, message), Status::kOk)
      << message;
  EXPECT_TRUE(data.linear);
  EXPECT_EQ(data.vibrationalModeCount, 1U);
  EXPECT_EQ(data.imaginaryModeCount, 0U);
  const double reducedMass =
      massA * massB / (massA + massB) * kAtomicMassUnitToElectronMass;
  ExpectRelative(data.eigenvalues[0], forceConstant / reducedMass, 1e-12);
  EXPECT_LE(std::abs(data.principalMoments[2]), 1e-12 * data.principalMoments[0]);
  ExpectRelative(data.principalMoments[0], reducedMass * bondLength * bondLength, 1e-12);
  ExpectOrthonormalProduct(data);
}

TEST(HarmonicAnalysis, BentMoleculeMatchesTheSeparableMorseModes) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const testing::SeparableMorseSurface surface(
      massesElectron, BentGeometry(), std::array<double, 3>{0.2, 0.15, 0.1},
      std::array<double, 3>{0.9, 1.1, 1.3});
  const std::array<double, 9> reference = surface.ReferenceGeometry();
  const std::vector<double> coordinates(reference.begin(), reference.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = surface.Evaluate(coordinates);
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, data, message), Status::kOk)
      << message;
  EXPECT_EQ(data.atomCount, 3U);
  EXPECT_FALSE(data.linear);
  EXPECT_EQ(data.vibrationalModeCount, 3U);
  EXPECT_EQ(data.imaginaryModeCount, 0U);
  std::vector<double> expected;
  for (double frequency : surface.HarmonicFrequencies()) {
    expected.push_back(frequency);
  }
  std::sort(expected.begin(), expected.end(), std::greater<double>());
  std::vector<double> actual(data.frequenciesHartree.begin(), data.frequenciesHartree.end());
  std::sort(actual.begin(), actual.end(), std::greater<double>());
  for (std::size_t k = 0; k < 3; ++k) {
    ExpectRelative(actual[k], expected[k], 1e-12);
  }
  ExpectRelative(data.zeroPointEnergy, 0.5 * (actual[0] + actual[1] + actual[2]), 1e-12);
  ExpectOrthonormalProduct(data);
  // Each harmonic mode is a signed permutation of the surface's own modes.
  for (std::size_t k = 0; k < 3; ++k) {
    double bestOverlap = 0.0;
    for (std::size_t s = 0; s < 3; ++s) {
      double overlap = 0.0;
      for (std::size_t i = 0; i < 9; ++i) {
        overlap += data.normalModes[i * 3 + k] * surface.Modes()[s][i];
      }
      bestOverlap = std::max(bestOverlap, std::abs(overlap));
    }
    EXPECT_NEAR(bestOverlap, 1.0, 1e-12) << "mode " << k;
  }
}

TEST(HarmonicAnalysis, SaddleReportsOneImaginaryMode) {
  const testing::QuadraticSaddleSurface surface(0.2, 0.4, 2.0);
  const std::vector<double> coordinates = surface.ReferenceGeometry();
  const std::vector<double> masses = {16.0, 1.0, 1.0};
  const testing::OraclePoint point = surface.Evaluate(coordinates);
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, data, message), Status::kOk)
      << message;
  EXPECT_EQ(data.vibrationalModeCount, 3U);
  EXPECT_EQ(data.imaginaryModeCount, 1U);
  std::size_t negativeCount = 0;
  for (std::size_t k = 0; k < data.vibrationalModeCount; ++k) {
    if (data.eigenvalues[k] < 0.0) {
      ++negativeCount;
      EXPECT_TRUE(data.imaginary[k]);
      EXPECT_LT(data.frequenciesHartree[k], 0.0);
      EXPECT_LT(data.frequencies[k], 0.0);
      ExpectRelative(data.frequenciesHartree[k], -std::sqrt(-data.eigenvalues[k]), 1e-12);
    }
  }
  EXPECT_EQ(negativeCount, 1U);
  double positiveZpe = 0.0;
  for (double frequency : data.frequenciesHartree) {
    if (frequency > 0.0) {
      positiveZpe += 0.5 * frequency;
    }
  }
  ExpectRelative(data.zeroPointEnergy, positiveZpe, 1e-12);
}

TEST(HarmonicAnalysis, MonatomicMoleculeHasNoModesOrRotation) {
  const std::vector<double> coordinates = {1.0, -2.0, 0.5};
  const std::vector<double> masses = {39.948};
  const std::vector<double> hessian(9, 0.0);
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, hessian, data, message), Status::kOk)
      << message;
  EXPECT_EQ(data.atomCount, 1U);
  EXPECT_DOUBLE_EQ(data.totalMass, 39.948);
  EXPECT_FALSE(data.linear);
  EXPECT_EQ(data.vibrationalModeCount, 0U);
  EXPECT_EQ(data.imaginaryModeCount, 0U);
  EXPECT_TRUE(data.eigenvalues.empty());
  EXPECT_TRUE(data.frequenciesHartree.empty());
  EXPECT_TRUE(data.frequencies.empty());
  EXPECT_TRUE(data.imaginary.empty());
  EXPECT_TRUE(data.normalModes.empty());
  EXPECT_TRUE(data.normalToCartesian.empty());
  EXPECT_TRUE(data.cartesianToNormal.empty());
  EXPECT_DOUBLE_EQ(data.principalMoments[0], 0.0);
  EXPECT_DOUBLE_EQ(data.principalMoments[1], 0.0);
  EXPECT_DOUBLE_EQ(data.principalMoments[2], 0.0);
  EXPECT_DOUBLE_EQ(data.rotationalConstants[0], 0.0);
  EXPECT_DOUBLE_EQ(data.rotationalConstants[1], 0.0);
  EXPECT_DOUBLE_EQ(data.rotationalConstants[2], 0.0);
  EXPECT_DOUBLE_EQ(data.zeroPointEnergy, 0.0);

  const ThermochemistryResult thermochemistry = ComputeThermochemistry(data, 0.0, {});
  ASSERT_EQ(thermochemistry.status, Status::kOk) << thermochemistry.message;
  ExpectRelative(thermochemistry.entropy, 154.84565973471442, 1e-10);
  EXPECT_DOUBLE_EQ(thermochemistry.rotationalEntropy, 0.0);
  EXPECT_DOUBLE_EQ(thermochemistry.vibrationalEntropy, 0.0);

  QuarticBondSurface surface(0.36936, -0.42, 1.31, 1.81);
  CubicQuarticOptions options;
  CubicQuarticResult result;
  EXPECT_EQ(ComputeCubicQuarticForceConstants(surface, coordinates, data, options, result,
                                              message),
            Status::kInvalidArgument);
  EXPECT_NE(message.find("no vibrational modes"), std::string::npos) << message;
}

TEST(HarmonicAnalysis, RefusesInconsistentInputs) {
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, 2.0};
  const std::vector<double> masses = {1.0, 1.0};
  std::vector<double> hessian(36, 0.0);
  HarmonicData data;
  std::string message;
  const std::vector<double> wrongMasses = {1.0};
  const std::vector<double> wrongHessian = {1.0};
  EXPECT_EQ(ComputeHarmonicData(coordinates, wrongMasses, hessian, data, message),
            Status::kInvalidArgument);
  EXPECT_EQ(ComputeHarmonicData(coordinates, masses, wrongHessian, data, message),
            Status::kInvalidArgument);
  hessian[0] = 1.0;
  hessian[6] = 2.0;
  EXPECT_EQ(ComputeHarmonicData(coordinates, masses, hessian, data, message),
            Status::kInvalidArgument);
  EXPECT_NE(message.find("symmetric"), std::string::npos) << message;
  // The symmetry bar is relative to the largest element even when the whole
  // matrix is tiny; a zero Hessian is symmetric.
  std::vector<double> tiny(36, 0.0);
  tiny[0] = 1e-12;
  tiny[6] = 2e-12;
  EXPECT_EQ(ComputeHarmonicData(coordinates, masses, tiny, data, message),
            Status::kInvalidArgument);
  EXPECT_NE(message.find("symmetric"), std::string::npos) << message;
  std::vector<double> zero(36, 0.0);
  EXPECT_EQ(ComputeHarmonicData(coordinates, masses, zero, data, message), Status::kOk)
      << message;
  EXPECT_EQ(data.vibrationalModeCount, 1U);
  EXPECT_DOUBLE_EQ(data.frequenciesHartree[0], 0.0);
}

TEST(CubicQuarticForceConstants, DiatomicQuarticPolynomialIsExact) {
  const double mass0 = 1.00782503223;
  const double mass1 = 15.99491461957;
  const double r0 = 1.81;
  const double k = 0.36936;
  const double c3 = -0.42;
  const double c4 = 1.31;
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, r0};
  const std::vector<double> masses = {mass0, mass1};
  QuarticBondSurface surface(k, c3, c4, r0);
  SurfacePoint centre;
  std::string message;
  ASSERT_EQ(surface.Evaluate(coordinates, Request::kEnergy | Request::kHessian, centre, message),
            Status::kOk)
      << message;
  HarmonicData harmonic;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, centre.hessian, harmonic, message),
            Status::kOk)
      << message;
  const double reducedMass =
      mass0 * mass1 / (mass0 + mass1) * kAtomicMassUnitToElectronMass;
  ExpectRelative(harmonic.eigenvalues[0], k / reducedMass, 1e-10);
  const double bondScale =
      harmonic.normalToCartesian[5] - harmonic.normalToCartesian[2];
  ExpectRelative(bondScale * bondScale, 1.0 / reducedMass, 1e-10);
  CubicQuarticOptions options;
  options.step = 0.4;
  CubicQuarticResult result;
  ASSERT_EQ(ComputeCubicQuarticForceConstants(surface, coordinates, harmonic, options, result,
                                              message),
            Status::kOk)
      << message;
  ASSERT_EQ(result.modeCount, 1U);
  ASSERT_EQ(result.cubic.size(), 1U);
  ASSERT_EQ(result.quartic.size(), 1U);
  EXPECT_EQ(result.hessianCalls, 2U);
  EXPECT_DOUBLE_EQ(result.step, options.step);
  ExpectRelative(result.cubic[0], c3 * bondScale * bondScale * bondScale, 1e-10);
  ExpectRelative(result.quartic[0],
                 c4 * bondScale * bondScale * bondScale * bondScale, 1e-10);

  options.step = 0.2;
  CubicQuarticResult finer;
  ASSERT_EQ(ComputeCubicQuarticForceConstants(surface, coordinates, harmonic, options, finer,
                                              message),
            Status::kOk)
      << message;
  ExpectRelative(finer.cubic[0], result.cubic[0], 1e-10);
  ExpectRelative(finer.quartic[0], result.quartic[0], 1e-10);
}

TEST(CubicQuarticForceConstants, PolynomialNormalModesAreExactToRoundoff) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const testing::SeparableMorseSurface referenceSurface(
      massesElectron, BentGeometry(), std::array<double, 3>{0.05, 0.04, 0.03},
      std::array<double, 3>{0.05, 0.04, 0.03});
  const std::array<double, 9>& reference = referenceSurface.ReferenceGeometry();
  const std::vector<double> coordinates(reference.begin(), reference.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = referenceSurface.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  const std::size_t m = harmonic.vibrationalModeCount;
  ASSERT_EQ(m, 3U);

  // Symmetric cubic tensor in the harmonic basis.
  const double rawCubic[3][3][3] = {
      {{0.30, 0.20, 0.10}, {0.20, -0.15, 0.05}, {0.10, 0.05, 0.12}},
      {{0.20, -0.15, 0.05}, {-0.15, 0.22, -0.08}, {0.05, -0.08, 0.07}},
      {{0.10, 0.05, 0.12}, {0.05, -0.08, 0.07}, {0.12, 0.07, -0.09}}};
  // Symmetric semi-diagonal quartic matrix Phi_iijj.
  const double rawQuartic[3][3] = {{0.40, 0.20, 0.10}, {0.20, -0.30, 0.05}, {0.10, 0.05, 0.25}};

  std::vector<double> cubic(m * m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < m; ++k) {
        cubic[(i * m + j) * m + k] = rawCubic[i][j][k];
      }
    }
  }
  std::vector<double> semi(m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      semi[i * m + j] = rawQuartic[i][j];
    }
  }
  std::vector<double> modes = harmonic.normalModes;
  std::vector<double> massesElectronVector(massesElectron.begin(), massesElectron.end());
  NormalPolynomialSurface polynomial(3, massesElectronVector, coordinates, modes,
                                     harmonic.eigenvalues, cubic);
  polynomial.SetSemiDiagonalQuartic(semi);
  CubicQuarticOptions options;
  options.step = 0.4;
  CubicQuarticResult result;
  ASSERT_EQ(ComputeCubicQuarticForceConstants(polynomial, coordinates, harmonic, options, result,
                                              message),
            Status::kOk)
      << message;
  EXPECT_EQ(result.modeCount, m);
  EXPECT_EQ(result.hessianCalls, 2 * m);
  ASSERT_EQ(result.cubic.size(), m * m * m);
  ASSERT_EQ(result.quartic.size(), m * m);
  double cubicError = 0.0;
  double quarticError = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < m; ++k) {
        cubicError = std::max(cubicError, std::abs(result.cubic[(i * m + j) * m + k] -
                                                   rawCubic[i][j][k]));
        EXPECT_NEAR(result.cubic[(i * m + j) * m + k], rawCubic[i][j][k], 1e-10);
      }
      quarticError =
          std::max(quarticError, std::abs(result.quartic[i * m + j] - rawQuartic[i][j]));
      EXPECT_NEAR(result.quartic[i * m + j], rawQuartic[i][j], 1e-10);
    }
  }
  RecordProperty("polynomial_cubic_error", Scientific(cubicError));
  RecordProperty("polynomial_quartic_error", Scientific(quarticError));
}

TEST(CubicQuarticForceConstants, RefusesInvalidStepsAndFaultyHessians) {
  const double mass0 = 1.00782503223;
  const double mass1 = 15.99491461957;
  const double r0 = 1.81;
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, r0};
  const std::vector<double> masses = {mass0, mass1};
  QuarticBondSurface good(0.36936, -0.42, 1.31, r0);
  SurfacePoint centre;
  std::string message;
  ASSERT_EQ(good.Evaluate(coordinates, Request::kEnergy | Request::kHessian, centre, message),
            Status::kOk)
      << message;
  HarmonicData harmonic;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, centre.hessian, harmonic, message),
            Status::kOk)
      << message;

  CubicQuarticResult result;
  CubicQuarticOptions options;
  options.step = 0.0;
  EXPECT_EQ(ComputeCubicQuarticForceConstants(good, coordinates, harmonic, options, result,
                                              message),
            Status::kInvalidArgument);
  EXPECT_NE(message.find("step"), std::string::npos) << message;
  options.step = -0.2;
  EXPECT_EQ(ComputeCubicQuarticForceConstants(good, coordinates, harmonic, options, result,
                                              message),
            Status::kInvalidArgument);
  options.step = 0.4;

  FaultyHessianSurface missing(good, FaultyHessianSurface::Fault::kMissing);
  EXPECT_EQ(ComputeCubicQuarticForceConstants(missing, coordinates, harmonic, options, result,
                                              message),
            Status::kUnsupported);
  EXPECT_NE(message.find("Hessian"), std::string::npos) << message;
  EXPECT_TRUE(result.cubic.empty());
  EXPECT_TRUE(result.quartic.empty());

  FaultyHessianSurface unconverged(good, FaultyHessianSurface::Fault::kUnconverged);
  EXPECT_EQ(ComputeCubicQuarticForceConstants(unconverged, coordinates, harmonic, options,
                                              result, message),
            Status::kSurfaceFailed);
  EXPECT_NE(message.find("converge"), std::string::npos) << message;
  EXPECT_TRUE(result.cubic.empty());

  FaultyHessianSurface asymmetric(good, FaultyHessianSurface::Fault::kAsymmetric);
  EXPECT_EQ(ComputeCubicQuarticForceConstants(asymmetric, coordinates, harmonic, options,
                                              result, message),
            Status::kSurfaceFailed);
  EXPECT_NE(message.find("symmetric"), std::string::npos) << message;
  EXPECT_TRUE(result.cubic.empty());

  FaultyHessianSurface nonFinite(good, FaultyHessianSurface::Fault::kNonFinite);
  EXPECT_EQ(ComputeCubicQuarticForceConstants(nonFinite, coordinates, harmonic, options, result,
                                              message),
            Status::kSurfaceFailed);
  EXPECT_NE(message.find("finite"), std::string::npos) << message;
  EXPECT_TRUE(result.cubic.empty());
}

TEST(CubicQuarticForceConstants, MorseStepLadderConvergesToTheAnalyticForceConstants) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const std::array<double, 3> dissociation = {0.1, 0.08, 0.06};
  const std::array<double, 3> range = {0.05, 0.04, 0.03};
  const testing::SeparableMorseSurface model(massesElectron, BentGeometry(), dissociation, range);
  const std::array<double, 9>& reference = model.ReferenceGeometry();
  const std::vector<double> coordinates(reference.begin(), reference.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = model.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  OracleAdapter surface(model);
  const std::size_t m = harmonic.vibrationalModeCount;
  ASSERT_EQ(m, 3U);

  // Match each harmonic mode to the surface's own separable mode; a sign flip
  // changes the sign of the cubic constant.
  std::array<double, 3> signs{};
  std::array<std::size_t, 3> matched{};
  for (std::size_t k = 0; k < m; ++k) {
    double best = 0.0;
    std::size_t bestIndex = 0;
    for (std::size_t s = 0; s < 3; ++s) {
      double overlap = 0.0;
      for (std::size_t i = 0; i < 9; ++i) {
        overlap += harmonic.normalModes[i * 3 + k] * model.Modes()[s][i];
      }
      if (std::abs(overlap) > std::abs(best)) {
        best = overlap;
        bestIndex = s;
      }
    }
    EXPECT_NEAR(std::abs(best), 1.0, 1e-12);
    matched[k] = bestIndex;
    signs[k] = best >= 0.0 ? 1.0 : -1.0;
  }
  std::array<double, 3> analyticCubic{};
  std::array<double, 3> analyticQuartic{};
  for (std::size_t k = 0; k < m; ++k) {
    const std::size_t s = matched[k];
    analyticCubic[k] = -6.0 * dissociation[s] * range[s] * range[s] * range[s] *
                       signs[k] * signs[k] * signs[k];
    analyticQuartic[k] = 14.0 * dissociation[s] * range[s] * range[s] * range[s] * range[s];
  }

  const double steps[2] = {0.4, 0.2};
  std::array<double, 2> cubicErrors{};
  std::array<double, 2> quarticErrors{};
  for (std::size_t index = 0; index < 2; ++index) {
    CubicQuarticOptions options;
    options.step = steps[index];
    CubicQuarticResult result;
    ASSERT_EQ(ComputeCubicQuarticForceConstants(surface, coordinates, harmonic, options, result,
                                                message),
              Status::kOk)
        << message;
    ASSERT_EQ(result.modeCount, m);
    ASSERT_EQ(result.cubic.size(), m * m * m);
    ASSERT_EQ(result.quartic.size(), m * m);
    ASSERT_EQ(result.quarticSemiDiagonal.size(), m * m * m);
    EXPECT_EQ(result.hessianCalls, 2 * m);
    EXPECT_EQ(surface.Calls(), 2 * m * (index + 1));
    double worstCubic = 0.0;
    double worstQuartic = 0.0;
    for (std::size_t a = 0; a < m; ++a) {
      for (std::size_t b = 0; b < m; ++b) {
        for (std::size_t c = 0; c < m; ++c) {
          const double expected =
              (a == b && b == c) ? analyticCubic[a] : 0.0;
          const double error = std::abs(result.cubic[(a * m + b) * m + c] - expected);
          if (a == b && b == c) {
            worstCubic = std::max(worstCubic, error / std::abs(expected));
          } else {
            EXPECT_LE(error, 1e-12) << "off-diagonal cubic " << a << "," << b << "," << c;
          }
          const double expectedSemiDiagonal =
              (a == b && b == c) ? analyticQuartic[a] : 0.0;
          const double semiDiagonalError = std::abs(
              result.quarticSemiDiagonal[(a * m + b) * m + c] - expectedSemiDiagonal);
          if (expectedSemiDiagonal != 0.0) {
            worstQuartic = std::max(worstQuartic,
                                    semiDiagonalError / std::abs(expectedSemiDiagonal));
          } else {
            EXPECT_LE(semiDiagonalError, 1e-12)
                << "semi-diagonal quartic " << a << "," << b << "," << c;
          }
        }
        const double expectedQuartic = a == b ? analyticQuartic[a] : 0.0;
        const double error = std::abs(result.quartic[a * m + b] - expectedQuartic);
        if (a == b) {
          worstQuartic = std::max(worstQuartic, error / std::abs(expectedQuartic));
        } else {
          EXPECT_LE(error, 1e-12) << "off-diagonal quartic " << a << "," << b;
        }
      }
    }
    cubicErrors[index] = worstCubic;
    quarticErrors[index] = worstQuartic;
    RecordProperty("morse_cubic_error_step_" + std::to_string(index), Scientific(worstCubic));
    RecordProperty("morse_quartic_error_step_" + std::to_string(index),
                   Scientific(worstQuartic));
    EXPECT_LT(worstCubic, index == 0 ? 5e-3 : 5e-4);
    EXPECT_LT(worstQuartic, index == 0 ? 5e-3 : 5e-4);
  }
  EXPECT_GT(cubicErrors[0] / std::max(cubicErrors[1], 1e-16), 2.5);
  EXPECT_GT(quarticErrors[0] / std::max(quarticErrors[1], 1e-16), 2.5);
}

TEST(HarmonicAnalysis, BentPrincipalAxesDiagonaliseTheInertiaTensor) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const testing::SeparableMorseSurface surface(
      massesElectron, BentGeometry(), std::array<double, 3>{0.2, 0.15, 0.1},
      std::array<double, 3>{0.9, 1.1, 1.3});
  const std::array<double, 9> reference = surface.ReferenceGeometry();
  const std::vector<double> coordinates(reference.begin(), reference.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = surface.Evaluate(coordinates);
  HarmonicData data;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, data, message), Status::kOk)
      << message;
  ASSERT_EQ(data.atomCount, 3U);
  EXPECT_FALSE(data.linear);

  // The inertia tensor about the centre of mass, electron-mass Bohr^2.
  std::array<double, 3> centreOfMass{};
  double totalMass = 0.0;
  for (std::size_t atom = 0; atom < 3; ++atom) {
    totalMass += massesElectron[atom];
    for (std::size_t d = 0; d < 3; ++d) {
      centreOfMass[d] += massesElectron[atom] * coordinates[3 * atom + d];
    }
  }
  for (double& value : centreOfMass) {
    value /= totalMass;
  }
  double inertia[3][3] = {};
  for (std::size_t atom = 0; atom < 3; ++atom) {
    const std::array<double, 3> relative = {
        coordinates[3 * atom] - centreOfMass[0],
        coordinates[3 * atom + 1] - centreOfMass[1],
        coordinates[3 * atom + 2] - centreOfMass[2]};
    const double radiusSquared =
        relative[0] * relative[0] + relative[1] * relative[1] + relative[2] * relative[2];
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        inertia[a][b] += massesElectron[atom] *
                         ((a == b ? radiusSquared : 0.0) - relative[a] * relative[b]);
      }
    }
  }
  EXPECT_GE(data.principalMoments[0], data.principalMoments[1]);
  EXPECT_GE(data.principalMoments[1], data.principalMoments[2]);
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (std::size_t r = 0; r < 3; ++r) {
        dot += data.principalAxes[a][r] * data.principalAxes[b][r];
      }
      EXPECT_NEAR(dot, a == b ? 1.0 : 0.0, 1e-12);
    }
    std::array<double, 3> product{};
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t column = 0; column < 3; ++column) {
        product[row] += inertia[row][column] * data.principalAxes[a][column];
      }
    }
    for (std::size_t r = 0; r < 3; ++r) {
      EXPECT_NEAR(product[r], data.principalMoments[a] * data.principalAxes[a][r],
                  1e-10 * data.principalMoments[0]);
    }
    ExpectRelative(data.rotationalConstants[a],
                   kWavenumbersPerHartree / (2.0 * data.principalMoments[a]), 1e-12);
  }
}

TEST(CubicQuarticForceConstants, SemiDiagonalQuarticTensorIsRecovered) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const testing::SeparableMorseSurface referenceSurface(
      massesElectron, BentGeometry(), std::array<double, 3>{0.05, 0.04, 0.03},
      std::array<double, 3>{0.05, 0.04, 0.03});
  const std::array<double, 9>& reference = referenceSurface.ReferenceGeometry();
  const std::vector<double> coordinates(reference.begin(), reference.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = referenceSurface.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  const std::size_t m = harmonic.vibrationalModeCount;
  ASSERT_EQ(m, 3U);

  // A symmetric quartic table Phi_i j k l; every four-index pattern for three
  // modes has a repeated index, so the complete tensor is semi-diagonal.
  const std::map<std::array<std::size_t, 4>, double> table = {
      {{0, 0, 0, 0}, 300.0}, {{0, 0, 0, 1}, 80.0}, {{0, 0, 0, 2}, -40.0},
      {{0, 0, 1, 1}, 150.0}, {{0, 0, 1, 2}, 55.0}, {{0, 0, 2, 2}, -120.0},
      {{0, 1, 1, 1}, -30.0}, {{0, 1, 1, 2}, 65.0}, {{0, 1, 2, 2}, 90.0},
      {{0, 2, 2, 2}, 45.0},  {{1, 1, 1, 1}, 400.0}, {{1, 1, 1, 2}, -110.0},
      {{1, 1, 2, 2}, -160.0}, {{1, 2, 2, 2}, 70.0}, {{2, 2, 2, 2}, 330.0}};
  const auto quartic = [&](std::size_t a, std::size_t b, std::size_t c,
                           std::size_t d) {
    std::array<std::size_t, 4> key = {a, b, c, d};
    std::sort(key.begin(), key.end());
    return table.at(key);
  };
  std::vector<double> semiTensor(m * m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      for (std::size_t c = 0; c < m; ++c) {
        semiTensor[(a * m + b) * m + c] = quartic(a, b, c, c);
      }
    }
  }
  std::vector<double> massesElectronVector(massesElectron.begin(), massesElectron.end());
  std::vector<double> modes = harmonic.normalModes;
  std::vector<double> cubic(m * m * m, 0.0);
  NormalPolynomialSurface polynomial(3, massesElectronVector, coordinates, modes,
                                     harmonic.eigenvalues, cubic);
  polynomial.SetQuarticSemiDiagonalTensor(semiTensor);
  CubicQuarticOptions options;
  options.step = 0.2;
  CubicQuarticResult result;
  ASSERT_EQ(ComputeCubicQuarticForceConstants(polynomial, coordinates, harmonic, options, result,
                                              message),
            Status::kOk)
      << message;
  ASSERT_EQ(result.quarticSemiDiagonal.size(), m * m * m);
  double worstError = 0.0;
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      for (std::size_t c = 0; c < m; ++c) {
        const double expected = quartic(a, b, c, c);
        const double actual = result.quarticSemiDiagonal[(a * m + b) * m + c];
        worstError = std::max(worstError, std::abs(actual - expected));
        EXPECT_NEAR(actual, expected, 1e-10) << a << "," << b << "," << c;
        EXPECT_NEAR(actual, result.quarticSemiDiagonal[(b * m + a) * m + c], 1e-12);
      }
    }
    for (std::size_t b = 0; b < m; ++b) {
      EXPECT_NEAR(result.quarticSemiDiagonal[(a * m + a) * m + b],
                  result.quarticSemiDiagonal[(b * m + b) * m + a], 1e-12);
      EXPECT_NEAR(result.quartic[a * m + b],
                  result.quarticSemiDiagonal[(a * m + a) * m + b], 1e-12);
    }
  }
  RecordProperty("semi_diagonal_quartic_error", Scientific(worstError));
}

}  // namespace
}  // namespace procrustics
