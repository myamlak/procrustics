#pragma once

#include <cstddef>
#include <vector>

namespace procrustics::internal {

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.
///
/// The library carries its own solver because it has no dependency beyond the
/// standard library; the matrices it meets are the metric G = B B^T (nPrim x
/// nPrim) and, later, the augmented Hessian. The method is O(n^3) with a
/// small constant and converges quadratically once the off-diagonal mass is
/// small.
///
/// \param matrix The symmetric matrix, n x n, row-major. Overwritten.
/// \param n The order of the matrix.
/// \param eigenvalues Receives the eigenvalues in ascending order, n values.
/// \param eigenvectors Receives the normalised eigenvectors as columns: the
/// element (i, k) is eigenvectors[i * n + k], row-major, and column k belongs
/// to eigenvalues[k].
void SymmetricEigen(std::vector<double>& matrix, std::size_t n, std::vector<double>& eigenvalues,
                    std::vector<double>& eigenvectors);

}  // namespace procrustics::internal
