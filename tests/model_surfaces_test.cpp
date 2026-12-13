#include "model_surfaces.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <vector>

namespace procrustics::testing {
namespace {

/// Largest relative difference between two vectors, with a unit floor so that
/// near-zero quantities are compared absolutely.
double RelativeDifference(std::span<const double> left, std::span<const double> right) {
  double largest = 1.0;
  double difference = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    largest = std::max({largest, std::abs(left[i]), std::abs(right[i])});
    difference = std::max(difference, std::abs(left[i] - right[i]));
  }
  return difference / largest;
}

/// Central-difference gradient of a surface's energy.
std::vector<double> GradientByFiniteDifference(const ModelSurface& surface,
                                               std::span<const double> x, double step) {
  std::vector<double> shifted(x.begin(), x.end());
  std::vector<double> gradient(x.size(), 0.0);
  for (std::size_t i = 0; i < x.size(); ++i) {
    shifted[i] = x[i] + step;
    const double forward = surface.Evaluate(shifted).energy;
    shifted[i] = x[i] - step;
    const double backward = surface.Evaluate(shifted).energy;
    shifted[i] = x[i];
    gradient[i] = (forward - backward) / (2.0 * step);
  }
  return gradient;
}

/// Central-difference Hessian of a surface from its analytic gradient, with
/// column j taken from g(x + h e_j) - g(x - h e_j).
std::vector<double> HessianByFiniteDifference(const ModelSurface& surface,
                                              std::span<const double> x, double step) {
  const std::size_t n = x.size();
  std::vector<double> shifted(x.begin(), x.end());
  std::vector<double> hessian(n * n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    shifted[j] = x[j] + step;
    const std::vector<double> forward = surface.Evaluate(shifted).gradient;
    shifted[j] = x[j] - step;
    const std::vector<double> backward = surface.Evaluate(shifted).gradient;
    shifted[j] = x[j];
    for (std::size_t i = 0; i < n; ++i) {
      hessian[i * n + j] = (forward[i] - backward[i]) / (2.0 * step);
    }
  }
  return hessian;
}

/// Checks the analytic gradient and Hessian of a surface against Richardson
/// extrapolated finite differences at one point.
void ExpectDerivativesConsistentWithFiniteDifferences(const ModelSurface& surface,
                                                      std::span<const double> x) {
  const OraclePoint point = surface.Evaluate(x);
  const double step = 1e-4;

  const std::vector<double> gradientCoarse = GradientByFiniteDifference(surface, x, step);
  const std::vector<double> gradientFine = GradientByFiniteDifference(surface, x, 0.5 * step);
  std::vector<double> gradientRich(gradientCoarse.size(), 0.0);
  for (std::size_t i = 0; i < gradientRich.size(); ++i) {
    gradientRich[i] = (4.0 * gradientFine[i] - gradientCoarse[i]) / 3.0;
  }
  EXPECT_LT(RelativeDifference(point.gradient, gradientRich), 1e-8)
      << surface.Name() << ": analytic gradient disagrees with the energy's finite difference";

  const std::vector<double> hessianCoarse = HessianByFiniteDifference(surface, x, step);
  const std::vector<double> hessianFine = HessianByFiniteDifference(surface, x, 0.5 * step);
  std::vector<double> hessianRich(hessianCoarse.size(), 0.0);
  for (std::size_t i = 0; i < hessianRich.size(); ++i) {
    hessianRich[i] = (4.0 * hessianFine[i] - hessianCoarse[i]) / 3.0;
  }
  EXPECT_LT(RelativeDifference(point.hessian, hessianRich), 1e-6)
      << surface.Name() << ": analytic Hessian disagrees with the gradient's finite difference";

  // The Hessian of an analytic scalar field is symmetric; a formula typo
  // often breaks the symmetry before any finite-difference check notices.
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      EXPECT_NEAR(point.hessian[i * n + j], point.hessian[j * n + i], 1e-12)
          << surface.Name() << ": Hessian is not symmetric at (" << i << ", " << j << ")";
    }
  }
}

/// Eigenvalues of a symmetric matrix by the cyclic Jacobi method.
///
/// A small self-contained solver is used so that the oracle checks rest on
/// nothing but the standard library; the surfaces' stationary values are then
/// verified without adding a dependency to the test suite.
std::vector<double> SymmetricEigenvalues(std::vector<double> matrix, std::size_t n) {
  constexpr int kMaxSweeps = 100;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double offDiagonal = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        offDiagonal += matrix[p * n + q] * matrix[p * n + q];
      }
    }
    if (offDiagonal < 1e-30) {
      break;
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const double apq = matrix[p * n + q];
        if (std::abs(apq) < 1e-300) {
          continue;
        }
        const double theta = (matrix[q * n + q] - matrix[p * n + p]) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                         (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        // A' = R^T A R, applied as a row rotation followed by a column one.
        for (std::size_t k = 0; k < n; ++k) {
          const double akp = matrix[k * n + p];
          const double akq = matrix[k * n + q];
          matrix[k * n + p] = c * akp - s * akq;
          matrix[k * n + q] = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double apk = matrix[p * n + k];
          const double aqk = matrix[q * n + k];
          matrix[p * n + k] = c * apk - s * aqk;
          matrix[q * n + k] = s * apk + c * aqk;
        }
      }
    }
  }
  std::vector<double> eigenvalues(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    eigenvalues[i] = matrix[i * n + i];
  }
  std::sort(eigenvalues.begin(), eigenvalues.end());
  return eigenvalues;
}

/// A deterministic displacement of a point: coordinate i is shifted by
/// amount * (-1)^i, which avoids accidental symmetry.
std::vector<double> Displaced(std::span<const double> x, double amount) {
  std::vector<double> result(x.begin(), x.end());
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] += (i % 2 == 0 ? amount : -0.5 * amount);
  }
  return result;
}

/// A water-like reference geometry for the separable Morse surface.
std::array<double, 9> BentTriatomicGeometry() {
  constexpr double kDegree = std::numbers::pi / 180.0;
  const double bond = 1.8;
  const double angle = 104.5 * kDegree;
  return {0.0, 0.0, 0.0,
          bond, 0.0, 0.0,
          bond * std::cos(angle), bond * std::sin(angle), 0.0};
}

constexpr double kElectronMassPerUnifiedUnit = 1822.888486217313;

}  // namespace

TEST(ModelSurfaces, RosenbrockHasItsExactMinimum) {
  RosenbrockSurface surface(3);
  const std::vector<double> minimum = surface.MinimumPoint();
  const OraclePoint point = surface.Evaluate(minimum);
  EXPECT_NEAR(point.energy, 0.0, 1e-24);
  for (double slope : point.gradient) {
    EXPECT_NEAR(slope, 0.0, 1e-12);
  }
}

TEST(ModelSurfaces, RosenbrockIsConsistentAwayFromItsMinimum) {
  RosenbrockSurface surface(3);
  const std::vector<double> point = {0.5, 0.5, 1.2, 0.3, -0.2, 0.8};
  ExpectDerivativesConsistentWithFiniteDifferences(surface, point);
}

TEST(ModelSurfaces, MullerBrownHasItsPublishedStationaryPoints) {
  MullerBrownSurface surface;
  const auto minimum = MullerBrownSurface::GlobalMinimumPoint();
  const OraclePoint atMinimum = surface.Evaluate(minimum);
  EXPECT_NEAR(atMinimum.energy, -146.699489, 0.01);
  EXPECT_LT(std::abs(atMinimum.gradient[0]) + std::abs(atMinimum.gradient[1]), 1e-3);

  const auto saddle = MullerBrownSurface::SaddlePoint();
  const OraclePoint atSaddle = surface.Evaluate(saddle);
  EXPECT_NEAR(atSaddle.energy, -40.664653, 0.01);
  EXPECT_LT(std::abs(atSaddle.gradient[0]) + std::abs(atSaddle.gradient[1]), 1e-3);
}

TEST(ModelSurfaces, MullerBrownIsConsistentAwayFromItsStationaryPoints) {
  MullerBrownSurface surface;
  const std::array<double, 2> first = {0.1, 0.2};
  const std::array<double, 2> second = {-0.4, 1.1};
  ExpectDerivativesConsistentWithFiniteDifferences(surface, first);
  ExpectDerivativesConsistentWithFiniteDifferences(surface, second);
}

TEST(ModelSurfaces, LennardJonesSevenIsConsistent) {
  const LennardJonesCluster surface = LennardJonesCluster::Seven();
  ASSERT_EQ(surface.AtomCount(), 7U);
  EXPECT_EQ(surface.Dimension(), 21U);
  const std::vector<double> distorted = Displaced(surface.Positions(), 0.02);
  ExpectDerivativesConsistentWithFiniteDifferences(surface, distorted);
}

TEST(ModelSurfaces, LennardJonesThirteenIsConsistent) {
  const LennardJonesCluster surface = LennardJonesCluster::Thirteen();
  ASSERT_EQ(surface.AtomCount(), 13U);
  EXPECT_EQ(surface.Dimension(), 39U);
  const std::vector<double> distorted = Displaced(surface.Positions(), 0.02);
  ExpectDerivativesConsistentWithFiniteDifferences(surface, distorted);
}

TEST(ModelSurfaces, MorseTriatomicHasItsExactMinimum) {
  constexpr double kDissociationEnergy = 0.2;
  constexpr double kRangeParameter = 1.0;
  constexpr double kBondLength = 2.0;
  const MorseTriatomicSurface surface(kDissociationEnergy, kRangeParameter, kBondLength);
  const std::vector<double> reference = surface.ReferenceGeometry();
  const OraclePoint point = surface.Evaluate(reference);
  EXPECT_NEAR(point.energy, surface.MinimumEnergy(), 1e-14);
  for (double slope : point.gradient) {
    EXPECT_NEAR(slope, 0.0, 1e-12);
  }
  const std::vector<double> eigenvalues = SymmetricEigenvalues(point.hessian, 9);
  // Six rigid-body modes have zero curvature. The three internal modes are
  // the bond curvature times the eigenvalues of the equilateral bond Gram
  // matrix (each bond gradient has norm sqrt(2)): 3/2 twice and 3 once.
  const double curvature = surface.BondCurvature();
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_NEAR(eigenvalues[i], 0.0, 1e-9) << "rigid eigenvalue " << i;
  }
  EXPECT_NEAR(eigenvalues[6], 1.5 * curvature, 1e-8 * curvature) << "mode eigenvalue 6";
  EXPECT_NEAR(eigenvalues[7], 1.5 * curvature, 1e-8 * curvature) << "mode eigenvalue 7";
  EXPECT_NEAR(eigenvalues[8], 3.0 * curvature, 1e-8 * curvature) << "mode eigenvalue 8";
}

TEST(ModelSurfaces, MorseTriatomicIsConsistentAwayFromItsMinimum) {
  const MorseTriatomicSurface surface(0.2, 1.0, 2.0);
  const std::vector<double> displaced = Displaced(surface.ReferenceGeometry(), 0.05);
  ExpectDerivativesConsistentWithFiniteDifferences(surface, displaced);
}

TEST(ModelSurfaces, QuadraticSaddleHasOneNegativeCurvatureAtItsReference) {
  constexpr double kNegative = 0.2;
  constexpr double kPositive = 0.4;
  constexpr double kReferenceBond = 2.0;
  const QuadraticSaddleSurface surface(kNegative, kPositive, kReferenceBond);
  const std::vector<double> reference = surface.ReferenceGeometry();
  const OraclePoint point = surface.Evaluate(reference);
  EXPECT_NEAR(point.energy, 0.0, 1e-14);
  for (double slope : point.gradient) {
    EXPECT_NEAR(slope, 0.0, 1e-12);
  }
  const std::vector<double> eigenvalues = SymmetricEigenvalues(point.hessian, 9);
  std::size_t negative = 0;
  std::size_t nearZero = 0;
  std::size_t positive = 0;
  for (double eigenvalue : eigenvalues) {
    if (eigenvalue < -1e-9) {
      ++negative;
    } else if (eigenvalue > 1e-9) {
      ++positive;
    } else {
      ++nearZero;
    }
  }
  EXPECT_EQ(negative, QuadraticSaddleSurface::NegativeModeCount());
  EXPECT_EQ(nearZero, 6U);
  EXPECT_EQ(positive, 2U);
}

TEST(ModelSurfaces, QuadraticSaddleIsConsistentAwayFromItsReference) {
  const QuadraticSaddleSurface surface(0.2, 0.4, 2.0);
  const std::vector<double> displaced = Displaced(surface.ReferenceGeometry(), 0.03);
  ExpectDerivativesConsistentWithFiniteDifferences(surface, displaced);
}

TEST(ModelSurfaces, SeparableMorseHasItsExactMinimumAndModes) {
  const std::array<double, 3> masses = {16.0 * kElectronMassPerUnifiedUnit,
                                        kElectronMassPerUnifiedUnit,
                                        kElectronMassPerUnifiedUnit};
  const SeparableMorseSurface surface(masses, BentTriatomicGeometry(),
                                      std::array<double, 3>{0.2, 0.15, 0.1},
                                      std::array<double, 3>{1.0, 1.2, 0.9});
  const std::array<double, 9>& reference = surface.ReferenceGeometry();
  const OraclePoint point = surface.Evaluate(reference);
  double expectedMinimum = 0.0;
  for (double dissociation : {0.2, 0.15, 0.1}) {
    expectedMinimum -= dissociation;
  }
  EXPECT_NEAR(point.energy, expectedMinimum, 1e-14);
  for (double slope : point.gradient) {
    EXPECT_NEAR(slope, 0.0, 1e-12);
  }
  // The surface's modes are orthonormal in mass-weighted coordinates, so the
  // Hessian is weighted by 1/sqrt(m_i m_j) before its eigenvalues are read;
  // they are then exactly the harmonic force constants 2 D_k a_k^2.
  std::vector<double> massWeighted = point.hessian;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t d = 0; d < 3; ++d) {
        for (std::size_t e = 0; e < 3; ++e) {
          massWeighted[(3 * i + d) * 9 + (3 * j + e)] /=
              std::sqrt(surface.Masses()[i] * surface.Masses()[j]);
        }
      }
    }
  }
  const std::vector<double> eigenvalues = SymmetricEigenvalues(massWeighted, 9);
  std::vector<double> expected;
  for (std::size_t k = 0; k < 3; ++k) {
    const double frequency = surface.HarmonicFrequencies()[k];
    expected.push_back(frequency * frequency);
  }
  std::sort(expected.begin(), expected.end());
  for (std::size_t i = 0; i < 6; ++i) {
    EXPECT_NEAR(eigenvalues[i], 0.0, 1e-9) << "rigid eigenvalue " << i;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(eigenvalues[6 + i], expected[i], 1e-8 * expected[i]) << "mode eigenvalue " << i;
  }
}

TEST(ModelSurfaces, SeparableMorseIsConsistentAlongItsModes) {
  const std::array<double, 3> masses = {16.0 * kElectronMassPerUnifiedUnit,
                                        kElectronMassPerUnifiedUnit,
                                        kElectronMassPerUnifiedUnit};
  const SeparableMorseSurface surface(masses, BentTriatomicGeometry(),
                                      std::array<double, 3>{0.2, 0.15, 0.1},
                                      std::array<double, 3>{1.0, 1.2, 0.9});
  std::vector<double> displaced(surface.ReferenceGeometry().begin(),
                                surface.ReferenceGeometry().end());
  for (std::size_t k = 0; k < 3; ++k) {
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t d = 0; d < 3; ++d) {
        displaced[3 * i + d] +=
            0.02 * surface.Modes()[k][3 * i + d] / std::sqrt(surface.Masses()[i]);
      }
    }
  }
  ExpectDerivativesConsistentWithFiniteDifferences(surface, displaced);
}

}  // namespace procrustics::testing
