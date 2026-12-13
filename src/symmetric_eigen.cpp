#include "symmetric_eigen.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace procrustics::internal {

namespace {

constexpr int kMaxSweeps = 50;

}  // namespace

void SymmetricEigen(std::vector<double>& matrix, std::size_t n, std::vector<double>& eigenvalues,
                    std::vector<double>& eigenvectors) {
  eigenvalues.assign(n, 0.0);
  eigenvectors.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    eigenvectors[i * n + i] = 1.0;
  }
  if (n == 0) {
    return;
  }

  const auto at = [n, &matrix](std::size_t row, std::size_t column) -> double& {
    return matrix[row * n + column];
  };
  const auto vec = [n, &eigenvectors](std::size_t row, std::size_t column) -> double& {
    return eigenvectors[row * n + column];
  };

  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double largestDiagonal = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      largestDiagonal = std::max(largestDiagonal, std::abs(at(i, i)));
    }
    double largestOffDiagonal = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        largestOffDiagonal = std::max(largestOffDiagonal, std::abs(at(p, q)));
      }
    }
    if (largestOffDiagonal <= 1e-14 * std::max(largestDiagonal, 1e-300)) {
      break;
    }
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const double apq = at(p, q);
        if (std::abs(apq) <= 1e-300) {
          continue;
        }
        const double theta = (at(q, q) - at(p, p)) / (2.0 * apq);
        const double t =
            (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        // A' = R^T A R, as a row rotation followed by a column rotation; the
        // same rotation accumulates the eigenvectors: V' = V R.
        for (std::size_t k = 0; k < n; ++k) {
          const double akp = at(k, p);
          const double akq = at(k, q);
          at(k, p) = c * akp - s * akq;
          at(k, q) = s * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double apk = at(p, k);
          const double aqk = at(q, k);
          at(p, k) = c * apk - s * aqk;
          at(q, k) = s * apk + c * aqk;
        }
        for (std::size_t k = 0; k < n; ++k) {
          const double vkp = vec(k, p);
          const double vkq = vec(k, q);
          vec(k, p) = c * vkp - s * vkq;
          vec(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }

  // Order the eigenpairs by eigenvalue; the columns of the eigenvector matrix
  // move with them.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::vector<double> diagonal(n);
  for (std::size_t i = 0; i < n; ++i) {
    diagonal[i] = at(i, i);
  }
  std::sort(order.begin(), order.end(),
            [&diagonal](std::size_t left, std::size_t right) {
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
}

}  // namespace procrustics::internal
