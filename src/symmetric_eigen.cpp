#include "symmetric_eigen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace procrustics::internal {

namespace {

/// The implicit QL iteration's per-eigenvalue budget: the published guard of
/// the algorithm (30 shifts). A symmetric tridiagonal converges in a handful
/// of Wilkinson-shifted iterations per eigenvalue; the guard fires only on a
/// non-finite input.
constexpr std::size_t kMaxQlIterations = 30;

}  // namespace

bool SymmetricEigen(std::vector<double>& matrix, std::size_t n, std::vector<double>& eigenvalues,
                    std::vector<double>& eigenvectors) {
  eigenvalues.assign(n, 0.0);
  eigenvectors.assign(n * n, 0.0);
  if (n == 0) {
    return true;
  }
  for (std::size_t i = 0; i < n; ++i) {
    eigenvectors[i * n + i] = 1.0;
  }
  if (n == 1) {
    eigenvalues[0] = matrix[0];
    return true;
  }

  // Golub & Van Loan, Algorithm 8.3.1: Householder reduction A = Q T Q^T with
  // T tridiagonal. Each reflector acts on the trailing block and is applied
  // as A <- A - v w^T - w v^T with w = p - (beta/2)(p^T v) v, p = beta A v;
  // Q accumulates the same reflectors on the right, Q <- Q (I - beta v v^T).
  std::vector<double> t = matrix;
  std::vector<double> v(n);
  std::vector<double> p(n);
  std::vector<double> w(n);

  for (std::size_t k = 0; k + 2 < n; ++k) {
    // house() on x = T[k+1.., k]: sigma is x(2:n)^T x(2:n), the entries
    // below the first of the vector.
    double sigma = 0.0;
    for (std::size_t i = k + 2; i < n; ++i) {
      sigma += t[i * n + k] * t[i * n + k];
    }
    if (sigma == 0.0) {
      continue;
    }
    const double x0 = t[(k + 1) * n + k];
    const double mu = std::sqrt(x0 * x0 + sigma);
    // The Householder vector on indices k+1..n-1, in the house() convention:
    // its first entry carries the shift so that the reflector sends the
    // column to alpha e_1.
    v[k + 1] = (x0 <= 0.0) ? x0 - mu : -sigma / (x0 + mu);
    for (std::size_t i = k + 2; i < n; ++i) {
      v[i] = t[i * n + k];
    }
    double vnorm2 = v[k + 1] * v[k + 1];
    for (std::size_t i = k + 2; i < n; ++i) {
      vnorm2 += v[i] * v[i];
    }
    const double beta = 2.0 / vnorm2;
    // p = beta A v and w = p - (beta/2)(p^T v) v on the trailing block.
    double pv = 0.0;
    for (std::size_t i = k + 1; i < n; ++i) {
      double sum = 0.0;
      for (std::size_t j = k + 1; j < n; ++j) {
        sum += t[i * n + j] * v[j];
      }
      p[i] = beta * sum;
      pv += p[i] * v[i];
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      w[i] = p[i] - 0.5 * beta * pv * v[i];
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      for (std::size_t j = k + 1; j < n; ++j) {
        t[i * n + j] -= v[i] * w[j] + w[i] * v[j];
      }
    }
    // The reflector sends the column to +mu e_1 (u = x - mu e_1).
    const double alpha = mu;
    t[(k + 1) * n + k] = alpha;
    t[k * n + (k + 1)] = alpha;
    for (std::size_t i = k + 2; i < n; ++i) {
      t[i * n + k] = 0.0;
      t[k * n + i] = 0.0;
    }
    for (std::size_t row = 0; row < n; ++row) {
      double dot = 0.0;
      for (std::size_t i = k + 1; i < n; ++i) {
        dot += eigenvectors[row * n + i] * v[i];
      }
      for (std::size_t i = k + 1; i < n; ++i) {
        eigenvectors[row * n + i] -= beta * dot * v[i];
      }
    }
  }

  std::vector<double> diagonal(n);
  std::vector<double> subdiagonal(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    diagonal[i] = t[i * n + i];
    if (i + 1 < n) {
      subdiagonal[i] = t[(i + 1) * n + i];
    }
  }

  // The implicit QL iteration with Wilkinson shifts (the same section): d is
  // the diagonal, e the subdiagonal. Rotations accumulate into the
  // eigenvectors, which now hold Q, so the final columns are Q S.
  //
  // The deflation test is the union of two roundoff tests: a subdiagonal is
  // negligible when it is below eps times the matrix's largest diagonal
  // magnitude, or below eps times its two neighbouring diagonals.
  //
  // The matrix-scale leg is what the metric G needs. G is rank-deficient
  // whenever the primitive set is redundant (benzene's 60 primitives have rank
  // 36), so it carries a cluster of exact zero eigenvalues; the per-pair test
  // there demands a coupling below eps times a diagonal of about 1e-17, which
  // rounding cannot reach, and the iteration then spends its whole budget on a
  // block that is converged already. Measured on 60x60 rank-36 random metrics:
  // the per-pair test alone exhausted the budget in 19 of 40 cases, the union
  // in none (worst 15 shifts), both reproducing numpy's spectrum.
  //
  // The per-pair leg is what a zero-diagonal matrix needs. A path adjacency
  // (P6: zeros on the diagonal, ones off it) has a matrix scale of zero, so
  // the fixed threshold is zero until the rotations put mass on the diagonal;
  // the per-pair test, evaluated on the current diagonals, then deflates as
  // usual.
  //
  // The trade of the matrix-scale leg: an eigenvalue is accurate to the
  // roundoff of the largest magnitude, so an individually tiny eigenvalue
  // carries an absolute error of about eps * ||T|| rather than a relative one -
  // the precision the library's use of G (a pseudo-inverse cut relative to the
  // largest eigenvalue) asks for.
  const double eps = std::numeric_limits<double>::epsilon();
  double magnitude = 0.0;
  for (double value : diagonal) {
    magnitude = std::max(magnitude, std::abs(value));
  }
  for (std::size_t l = 0; l < n; ++l) {
    std::size_t iterations = 0;
    for (;;) {
      std::size_t m = l;
      for (; m + 1 < n; ++m) {
        const double pairScale = std::abs(diagonal[m]) + std::abs(diagonal[m + 1]);
        if (std::abs(subdiagonal[m]) <= eps * std::max(magnitude, pairScale)) {
          break;
        }
      }
      if (m == l) {
        break;
      }
      if (++iterations > kMaxQlIterations) {
        return false;
      }
      double g = (diagonal[l + 1] - diagonal[l]) / (2.0 * subdiagonal[l]);
      double r = std::hypot(g, 1.0);
      g = diagonal[m] - diagonal[l] + subdiagonal[l] / (g + std::copysign(r, g));
      double s = 1.0;
      double c = 1.0;
      double shift = 0.0;
      bool deflated = false;
      for (std::size_t i = m; i-- > l;) {
        const double f = s * subdiagonal[i];
        const double b = c * subdiagonal[i];
        r = std::hypot(f, g);
        subdiagonal[i + 1] = r;
        if (r == 0.0) {
          diagonal[i + 1] -= shift;
          subdiagonal[m] = 0.0;
          deflated = true;
          break;
        }
        s = f / r;
        c = g / r;
        g = diagonal[i + 1] - shift;
        r = (diagonal[i] - g) * s + 2.0 * c * b;
        shift = s * r;
        diagonal[i + 1] = g + shift;
        g = c * r - b;
        for (std::size_t row = 0; row < n; ++row) {
          const double left = eigenvectors[row * n + i];
          const double right = eigenvectors[row * n + i + 1];
          eigenvectors[row * n + i] = c * left - s * right;
          eigenvectors[row * n + i + 1] = s * left + c * right;
        }
      }
      if (deflated) {
        continue;
      }
      diagonal[l] -= shift;
      subdiagonal[l] = g;
      subdiagonal[m] = 0.0;
    }
  }

  // The QL iteration leaves the eigenvalues unordered; the callers take them
  // ascending.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&diagonal](std::size_t left, std::size_t right) {
    return diagonal[left] < diagonal[right];
  });
  std::vector<double> sortedValues(n);
  std::vector<double> sortedVectors(n * n);
  for (std::size_t k = 0; k < n; ++k) {
    sortedValues[k] = diagonal[order[k]];
    for (std::size_t i = 0; i < n; ++i) {
      sortedVectors[i * n + k] = eigenvectors[i * n + order[k]];
    }
  }
  eigenvalues = std::move(sortedValues);
  eigenvectors = std::move(sortedVectors);
  return true;
}

}  // namespace procrustics::internal
