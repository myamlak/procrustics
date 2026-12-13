// The internal eigensolver's own gates, before any optimiser code leans on it
// (the design's R5): residual and orthogonality bars on random symmetric
// matrices, degenerate and clustered spectra (where the implicit QL iteration
// is most likely to go wrong), the tiny closed forms, a cross-check against an
// independent algorithm, and the iteration guard.
//
// The reference on random matrices is a cyclic Jacobi sweep, an independent
// method: two algorithms that share no code agree on the spectrum, which is
// what a one-solver library can do instead of an external oracle.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "symmetric_eigen.hpp"

namespace procrustics {
namespace {

using internal::SymmetricEigen;

/// A deterministic pseudo-random symmetric matrix of order n.
std::vector<double> RandomSymmetric(std::size_t n, std::uint64_t seed) {
  std::vector<double> a(n * n, 0.0);
  std::uint64_t state = seed + 0x9e3779b97f4a7c15ull;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<double>(state >> 11) / 9007199254740992.0 - 1.0;
  };
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i; j < n; ++j) {
      const double value = next();
      a[i * n + j] = value;
      a[j * n + i] = value;
    }
  }
  return a;
}

/// The largest absolute entry of a matrix.
double MaxAbs(const std::vector<double>& a) {
  double largest = 0.0;
  for (double value : a) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

/// max_{ij} |A - V L V^T|.
double Residual(const std::vector<double>& a, const std::vector<double>& values,
                const std::vector<double>& vectors, std::size_t n) {
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        sum += vectors[i * n + k] * values[k] * vectors[j * n + k];
      }
      worst = std::max(worst, std::abs(a[i * n + j] - sum));
    }
  }
  return worst;
}

/// max_{ij} |V^T V - I|.
double OrthogonalityDefect(const std::vector<double>& vectors, std::size_t n) {
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        sum += vectors[k * n + i] * vectors[k * n + j];
      }
      worst = std::max(worst, std::abs(sum - (i == j ? 1.0 : 0.0)));
    }
  }
  return worst;
}

/// Eigenvalues by cyclic Jacobi rotations: the independent reference.
std::vector<double> JacobiEigenvalues(std::vector<double> a, std::size_t n) {
  for (int sweep = 0; sweep < 100; ++sweep) {
    double largest = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        largest = std::max(largest, std::abs(a[p * n + q]));
      }
    }
    if (largest < 1e-15) {
      break;
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        if (std::abs(a[p * n + q]) < 1e-300) {
          continue;
        }
        const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
        const double t =
            (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        for (std::size_t k = 0; k < n; ++k) {
          const double akp = a[k * n + p];
          const double akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double apk = a[p * n + k];
          const double aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
      }
    }
  }
  std::vector<double> values(n);
  for (std::size_t i = 0; i < n; ++i) {
    values[i] = a[i * n + i];
  }
  std::sort(values.begin(), values.end());
  return values;
}

TEST(SymmetricEigenTest, RandomMatricesMeetTheResidualAndOrthogonalityBars) {
  for (std::size_t n : {2U, 3U, 5U, 10U, 50U, 120U, 300U}) {
    const std::vector<double> a = RandomSymmetric(n, n);
    std::vector<double> work = a;
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(work, n, values, vectors)) << "n = " << n;
    ASSERT_EQ(values.size(), n);
    ASSERT_EQ(vectors.size(), n * n);
    EXPECT_LE(Residual(a, values, vectors, n), 1e-12 * MaxAbs(a)) << "n = " << n;
    EXPECT_LE(OrthogonalityDefect(vectors, n), 1e-13) << "n = " << n;
    EXPECT_TRUE(std::is_sorted(values.begin(), values.end())) << "n = " << n;
  }
}

TEST(SymmetricEigenTest, TinyClosedForms) {
  {
    std::vector<double> a;
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(a, 0, values, vectors));
    EXPECT_TRUE(values.empty());
    EXPECT_TRUE(vectors.empty());
  }
  {
    std::vector<double> a{4.0};
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(a, 1, values, vectors));
    EXPECT_DOUBLE_EQ(values[0], 4.0);
    EXPECT_DOUBLE_EQ(vectors[0], 1.0);
  }
  {
    std::vector<double> a{2.0, 1.0, 1.0, 2.0};
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(a, 2, values, vectors));
    EXPECT_NEAR(values[0], 1.0, 1e-15);
    EXPECT_NEAR(values[1], 3.0, 1e-15);
  }
  {
    std::vector<double> a{3.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 2.0};
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(a, 3, values, vectors));
    EXPECT_NEAR(values[0], -1.0, 1e-15);
    EXPECT_NEAR(values[1], 2.0, 1e-15);
    EXPECT_NEAR(values[2], 3.0, 1e-15);
  }
  {
    std::vector<double> a{2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0};
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(a, 3, values, vectors));
    EXPECT_NEAR(values[0], 1.0, 1e-15);
    EXPECT_NEAR(values[1], 3.0, 1e-15);
    EXPECT_NEAR(values[2], 5.0, 1e-15);
  }
}

TEST(SymmetricEigenTest, DegenerateSpectraKeepEveryEigenpair) {
  // A = Q D Q^T with repeated eigenvalues, Q from Gram-Schmidt on a fixed
  // integer matrix: the case a QL implementation most often loses.
  constexpr std::size_t kOrder = 8;
  const std::array<double, kOrder> diagonal{3.0, 3.0, 1.0, 1.0, 0.0, -2.0, 5.0, 5.0};
  std::vector<double> q(kOrder * kOrder, 0.0);
  std::uint64_t state = 12345;
  for (std::size_t j = 0; j < kOrder; ++j) {
    for (std::size_t i = 0; i < kOrder; ++i) {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      q[i * kOrder + j] = static_cast<double>(state % 1000) / 500.0 - 1.0;
    }
    for (std::size_t k = 0; k < j; ++k) {
      double dot = 0.0;
      for (std::size_t i = 0; i < kOrder; ++i) {
        dot += q[i * kOrder + k] * q[i * kOrder + j];
      }
      for (std::size_t i = 0; i < kOrder; ++i) {
        q[i * kOrder + j] -= dot * q[i * kOrder + k];
      }
    }
    double norm = 0.0;
    for (std::size_t i = 0; i < kOrder; ++i) {
      norm += q[i * kOrder + j] * q[i * kOrder + j];
    }
    norm = std::sqrt(norm);
    for (std::size_t i = 0; i < kOrder; ++i) {
      q[i * kOrder + j] /= norm;
    }
  }
  std::vector<double> a(kOrder * kOrder, 0.0);
  for (std::size_t i = 0; i < kOrder; ++i) {
    for (std::size_t j = 0; j < kOrder; ++j) {
      double sum = 0.0;
      for (std::size_t k = 0; k < kOrder; ++k) {
        sum += q[i * kOrder + k] * diagonal[k] * q[j * kOrder + k];
      }
      a[i * kOrder + j] = sum;
    }
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  std::vector<double> expected(diagonal.begin(), diagonal.end());
  std::sort(expected.begin(), expected.end());
  for (std::size_t k = 0; k < kOrder; ++k) {
    EXPECT_NEAR(values[k], expected[k], 1e-13) << "eigenvalue " << k;
  }
  EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a));
  EXPECT_LE(OrthogonalityDefect(vectors, kOrder), 1e-13);
}

TEST(SymmetricEigenTest, ClusteredEigenvaluesAreResolved) {
  // 1, 1 + 1e-12 and 1 + 2e-12: a shift that mishandles the near-degeneracy
  // loses them to each other.
  constexpr std::size_t kOrder = 4;
  const std::array<double, kOrder> diagonal{1.0, 1.0 + 1e-12, 1.0 + 2e-12, 5.0};
  const std::vector<double> q{0.5, 0.5, 0.5, 0.5,  0.5, 0.5, -0.5, -0.5,
                              0.5, -0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5};
  std::vector<double> a(kOrder * kOrder, 0.0);
  for (std::size_t i = 0; i < kOrder; ++i) {
    for (std::size_t j = 0; j < kOrder; ++j) {
      double sum = 0.0;
      for (std::size_t k = 0; k < kOrder; ++k) {
        sum += q[i * kOrder + k] * diagonal[k] * q[j * kOrder + k];
      }
      a[i * kOrder + j] = sum;
    }
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  EXPECT_NEAR(values[0], 1.0, 1e-14);
  EXPECT_NEAR(values[1], 1.0 + 1e-12, 1e-14);
  EXPECT_NEAR(values[2], 1.0 + 2e-12, 1e-14);
  EXPECT_NEAR(values[3], 5.0, 1e-13);
  EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a));
}

TEST(SymmetricEigenTest, MixedMagnitudesKeepTheBars) {
  // Diagonal scaling of a random symmetric matrix: entries from 1e-6 to 1e6
  // in one matrix, the dynamic range a surface's coordinates can produce.
  constexpr std::size_t kOrder = 8;
  std::vector<double> a = RandomSymmetric(kOrder, 2024);
  for (std::size_t i = 0; i < kOrder; ++i) {
    for (std::size_t j = 0; j < kOrder; ++j) {
      const int exponent = static_cast<int>((i + j) % 7) - 3;
      a[i * kOrder + j] *= std::pow(10.0, exponent);
    }
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a));
  EXPECT_LE(OrthogonalityDefect(vectors, kOrder), 1e-13);
  EXPECT_TRUE(std::is_sorted(values.begin(), values.end()));
}

TEST(SymmetricEigenTest, RankDeficientMetricsKeepTheirSpectrum) {
  // The metric G = B B^T of a redundant primitive set is rank-deficient by
  // construction (benzene's 60 primitives have rank 36), so its spectrum is a
  // cluster of exact zeros under a full-rank block. The per-pair deflation
  // test exhausted the QL budget on this class; this row pins the fix.
  constexpr std::size_t kOrder = 60;
  constexpr std::size_t kRank = 36;
  std::uint64_t state = 987654321;
  const auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<double>(state >> 11) / 9007199254740992.0 - 1.0;
  };
  std::vector<double> b(kOrder * kRank, 0.0);
  for (std::size_t i = 0; i < kOrder; ++i) {
    for (std::size_t k = 0; k < kRank; ++k) {
      const double columnScale = std::pow(10.0, -8.0 * static_cast<double>(k) /
                                                    static_cast<double>(kRank - 1));
      b[i * kRank + k] = next() * columnScale;
    }
  }
  std::vector<double> a(kOrder * kOrder, 0.0);
  for (std::size_t i = 0; i < kOrder; ++i) {
    for (std::size_t j = i; j < kOrder; ++j) {
      double sum = 0.0;
      for (std::size_t k = 0; k < kRank; ++k) {
        sum += b[i * kRank + k] * b[j * kRank + k];
      }
      a[i * kOrder + j] = sum;
      a[j * kOrder + i] = sum;
    }
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a));
  EXPECT_LE(OrthogonalityDefect(vectors, kOrder), 1e-13);
  EXPECT_TRUE(std::is_sorted(values.begin(), values.end()));
  const double largest = *std::max_element(values.begin(), values.end());
  EXPECT_LE(std::abs(values.front()), 1e-8 * largest);
}

TEST(SymmetricEigenTest, AZeroDiagonalMatrixStillDeflates) {
  // A path adjacency (P6: zeros on the diagonal, ones off it). Its matrix
  // scale is zero, so a deflation test that relied on that scale alone would
  // never fire; the per-pair leg deflates once the rotations put mass on the
  // diagonal. Spectrum: 2 cos(k pi / 7), k = 1..6.
  constexpr std::size_t kOrder = 6;
  std::vector<double> a(kOrder * kOrder, 0.0);
  for (std::size_t i = 0; i + 1 < kOrder; ++i) {
    a[i * kOrder + i + 1] = 1.0;
    a[(i + 1) * kOrder + i] = 1.0;
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  const double pi = std::acos(-1.0);
  for (std::size_t k = 0; k < kOrder; ++k) {
    const double expected = 2.0 * std::cos(static_cast<double>(kOrder - k) * pi /
                                           static_cast<double>(kOrder + 1));
    EXPECT_NEAR(values[k], expected, 1e-13) << "eigenvalue " << k;
  }
  EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a));
  EXPECT_LE(OrthogonalityDefect(vectors, kOrder), 1e-13);
}

TEST(SymmetricEigenTest, CrossChecksWithinAnIndependentAlgorithm) {
  for (std::size_t n : {3U, 7U, 12U, 25U}) {
    const std::vector<double> a = RandomSymmetric(n, 100 + n);
    std::vector<double> work = a;
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(work, n, values, vectors)) << "n = " << n;
    const std::vector<double> reference = JacobiEigenvalues(a, n);
    for (std::size_t k = 0; k < n; ++k) {
      EXPECT_NEAR(values[k], reference[k], 1e-11) << "n = " << n << " eigenvalue " << k;
    }
  }
}

TEST(SymmetricEigenTest, AScalesWithoutLosingTheBars) {
  constexpr std::size_t kOrder = 6;
  const std::vector<double> base = RandomSymmetric(kOrder, 77);
  for (double scale : {1e-8, 1e8}) {
    std::vector<double> a = base;
    for (double& value : a) {
      value *= scale;
    }
    std::vector<double> work = a;
    std::vector<double> values;
    std::vector<double> vectors;
    ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
    EXPECT_LE(Residual(a, values, vectors, kOrder), 1e-12 * MaxAbs(a)) << "scale " << scale;
    EXPECT_LE(OrthogonalityDefect(vectors, kOrder), 1e-13) << "scale " << scale;
  }
}

TEST(SymmetricEigenTest, TheGuardFiresOnNonFiniteInput) {
  std::vector<double> a = RandomSymmetric(4, 1);
  a[0] = std::nan("");
  std::vector<double> values;
  std::vector<double> vectors;
  EXPECT_FALSE(SymmetricEigen(a, 4, values, vectors));
}

// A 60x60 tridiagonal Toeplitz matrix has the closed-form spectrum
// 2 + 2 cos(k*pi/(n+1)); it exercises the QL iteration on a structured,
// non-degenerate matrix with a known answer.
TEST(SymmetricEigenTest, TridiagonalToeplitzSpectrumMatchesTheClosedForm) {
  constexpr std::size_t kOrder = 60;
  std::vector<double> a(kOrder * kOrder, 0.0);
  for (std::size_t i = 0; i < kOrder; ++i) {
    a[i * kOrder + i] = 2.0;
    if (i + 1 < kOrder) {
      a[i * kOrder + i + 1] = 1.0;
      a[(i + 1) * kOrder + i] = 1.0;
    }
  }
  std::vector<double> work = a;
  std::vector<double> values;
  std::vector<double> vectors;
  ASSERT_TRUE(SymmetricEigen(work, kOrder, values, vectors));
  const double pi = std::acos(-1.0);
  for (std::size_t k = 0; k < kOrder; ++k) {
    // Ascending order: the closed form runs from k = n down to k = 1.
    const double expected = 2.0 + 2.0 * std::cos(static_cast<double>(kOrder - k) * pi /
                                                 static_cast<double>(kOrder + 1));
    EXPECT_NEAR(values[k], expected, 1e-13) << "eigenvalue " << k;
  }
}

}  // namespace
}  // namespace procrustics
