#pragma once

#include <cstddef>
#include <vector>

namespace procrustics::internal {

/// Eigen-decomposition of a symmetric matrix by Householder tridiagonalisation
/// followed by the implicit QL iteration with Wilkinson shifts.
///
/// The library carries its own solver because it has no dependency beyond the
/// standard library; the matrices it meets are the metric G = B B^T (nPrim x
/// nPrim), the augmented Hessian and the 4x4 Coutsias matrix of the rotation
/// coordinate. The reduction is Golub & Van Loan section 8.3 (Algorithm 8.3.1
/// with the p/w accumulation) and the iteration is the implicit QL with the
/// Wilkinson shift of the same section. Repeated eigenvalues - which the
/// metric of a symmetric molecule has - are the case the QL iteration is
/// gated on. Each eigenvalue is accurate to the roundoff of the matrix's
/// largest magnitude, which is the precision the library's use of the metric
/// (a pseudo-inverse cut relative to the largest eigenvalue) asks for; an
/// individually tiny eigenvalue carries an absolute error at that level rather
/// than a relative one.
///
/// \param matrix The symmetric matrix, n x n, row-major. Overwritten.
/// \param n The order of the matrix.
/// \param eigenvalues Receives the eigenvalues in ascending order, n values.
/// \param eigenvectors Receives the normalised eigenvectors as columns: the
/// element (i, k) is eigenvectors[i * n + k], row-major, and column k belongs
/// to eigenvalues[k].
/// \returns True when the QL iteration converged within its per-eigenvalue
/// budget (30 shifts, the published guard). False means that budget was
/// exhausted - by a non-finite matrix (an overflow or NaN), or by a finite
/// one on which neither roundoff test ever becomes satisfied; the outputs are
/// then unspecified and must not be used. A finite symmetric input is the
/// precondition, not something the function checks: a finite non-symmetric
/// matrix is not detected and returns its own, wrong, answer.
[[nodiscard]] bool SymmetricEigen(std::vector<double>& matrix, std::size_t n,
                                  std::vector<double>& eigenvalues,
                                  std::vector<double>& eigenvectors);

}  // namespace procrustics::internal
