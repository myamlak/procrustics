#include "procrustics/coordinates.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "allocation_guard.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {

namespace {

/// Single-bond covalent radii in Bohr for Z = 1..54 (Cordero et al.,
/// Dalton Trans. 2008, 2832) — the same published values the host program's
/// periodic table carries, so both agree on what is bonded. Elements beyond
/// the table are refused by name.
constexpr std::array<double, 54> kCovalentRadiusBohr = {
    0.585815098634,  0.529123314895, 2.41884943952,  1.81413707964,  1.58736994469,
    1.43619185472,   1.34170554848,  1.24721924225,  1.07714389104,  1.09604115228,
    3.13694536688,   2.66451383572,  2.2865686108,   2.09759599833,  2.02200695335,
    1.98421243086,   1.92752064712,  2.0031096921,   3.83614403299,  3.32591797934,
    3.21253441186,   3.0235617994,   2.89128097068,  2.62671931323,  2.62671931323,
    2.49443848451,   2.38105491703,  2.34326039454,  2.49443848451,  2.30546587204,
    2.30546587204,   2.26767134955,  2.2487740883,   2.26767134955,  2.26767134955,
    2.19208230457,   4.15739747418,  3.68496594302,  3.59047963679,  3.3070207181,
    3.09915084439,   2.91017823192,  2.7778974032,   2.75900014195,  2.68341109697,
    2.62671931323,   2.74010288071,  2.72120561946,  2.68341109697,  2.62671931323,
    2.62671931323,   2.60782205198,  2.62671931323,  2.64561657448,
};

constexpr double kAngstromToBohr = 1.8897261246257702;
constexpr double kBondToleranceBohr = 0.3 * kAngstromToBohr;
constexpr double kLinearAngleDegrees = 175.0;
constexpr double kGEigenCut = 1e-8;
constexpr std::size_t kMaxBackTransformIterations = 50;
constexpr double kBackTransformTolerance = 1e-10;
constexpr double kFallbackResidualCeiling = 1e-6;

struct Vec3 {
  double value[3] = {0.0, 0.0, 0.0};
};

double Dot(const Vec3& left, const Vec3& right) {
  return left.value[0] * right.value[0] + left.value[1] * right.value[1] +
         left.value[2] * right.value[2];
}

Vec3 Cross(const Vec3& left, const Vec3& right) {
  return Vec3{{left.value[1] * right.value[2] - left.value[2] * right.value[1],
               left.value[2] * right.value[0] - left.value[0] * right.value[2],
               left.value[0] * right.value[1] - left.value[1] * right.value[0]}};
}

Vec3 Subtract(const Vec3& left, const Vec3& right) {
  return Vec3{{left.value[0] - right.value[0], left.value[1] - right.value[1],
               left.value[2] - right.value[2]}};
}

Vec3 Scale(const Vec3& vector, double factor) {
  return Vec3{{vector.value[0] * factor, vector.value[1] * factor, vector.value[2] * factor}};
}

Vec3 Add(const Vec3& left, const Vec3& right) {
  return Vec3{{left.value[0] + right.value[0], left.value[1] + right.value[1],
               left.value[2] + right.value[2]}};
}

double Norm(const Vec3& vector) { return std::sqrt(Dot(vector, vector)); }

Vec3 AtomPosition(std::span<const double> coordinates, std::size_t atom) {
  return Vec3{{coordinates[3 * atom], coordinates[3 * atom + 1], coordinates[3 * atom + 2]}};
}

Vec3 Displacement(std::span<const double> coordinates, std::size_t i, std::size_t j) {
  return Subtract(AtomPosition(coordinates, i), AtomPosition(coordinates, j));
}

/// A unit vector and its norm.
struct UnitVector {
  Vec3 direction;
  double length = 0.0;
};

UnitVector Unit(const Vec3& vector) {
  const double length = Norm(vector);
  if (length <= 0.0) {
    return UnitVector{Vec3{}, 0.0};
  }
  return UnitVector{Scale(vector, 1.0 / length), length};
}

/// The valence angle i-j-k, in radians.
double Angle(const Vec3& i, const Vec3& j, const Vec3& k) {
  const UnitVector u = Unit(Subtract(i, j));
  const UnitVector v = Unit(Subtract(k, j));
  const double c = std::clamp(Dot(u.direction, v.direction), -1.0, 1.0);
  return std::acos(c);
}

/// The dihedral i-j-k-l, in radians in (-pi, pi].
///
/// The convention matches the prototype the design was measured with: the
/// d atom's bond enters as (d - c), and the sign is the atan2 of the triple
/// product against the planar dot product.
double Dihedral(const Vec3& i, const Vec3& j, const Vec3& k, const Vec3& l) {
  const Vec3 b0 = Subtract(i, j);
  const Vec3 b1 = Subtract(k, j);
  const Vec3 b2 = Subtract(l, k);
  const Vec3 b1n = Unit(b1).direction;
  const Vec3 v = Subtract(b0, Scale(b1n, Dot(b0, b1n)));
  const Vec3 w = Subtract(b2, Scale(b1n, Dot(b2, b1n)));
  return std::atan2(Dot(Cross(b1n, v), w), Dot(v, w));
}

/// The value of one primitive at one geometry.
// --- Second-order dual numbers over one primitive's 12 coordinates --------
//
// The valence primitives' analytic second derivatives are computed by exact
// derivative arithmetic on their value expressions, not by hand-expanded
// formulas: a dual carries the value, the 12 first derivatives and the 12 x 12
// second derivatives, and the arithmetic rules propagate them exactly. The K
// term of the initial-Hessian transform is the only consumer; the cost does
// not matter there.

struct Dual2 {
  double value = 0.0;
  std::array<double, 12> gradient{};
  std::array<double, 144> hessian{};
};

Dual2 Constant(double value) {
  Dual2 out;
  out.value = value;
  return out;
}

Dual2 Variable(std::size_t index) {
  Dual2 out;
  out.gradient[index] = 1.0;
  return out;
}

Dual2 operator+(const Dual2& left, const Dual2& right) {
  Dual2 out;
  out.value = left.value + right.value;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = left.gradient[i] + right.gradient[i];
  }
  for (std::size_t i = 0; i < 144; ++i) {
    out.hessian[i] = left.hessian[i] + right.hessian[i];
  }
  return out;
}

Dual2 operator-(const Dual2& left, const Dual2& right) {
  Dual2 out;
  out.value = left.value - right.value;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = left.gradient[i] - right.gradient[i];
  }
  for (std::size_t i = 0; i < 144; ++i) {
    out.hessian[i] = left.hessian[i] - right.hessian[i];
  }
  return out;
}

Dual2 operator*(const Dual2& left, const Dual2& right) {
  Dual2 out;
  out.value = left.value * right.value;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = left.gradient[i] * right.value + left.value * right.gradient[i];
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      out.hessian[i * 12 + j] = left.hessian[i * 12 + j] * right.value +
                                left.gradient[i] * right.gradient[j] +
                                left.gradient[j] * right.gradient[i] +
                                left.value * right.hessian[i * 12 + j];
    }
  }
  return out;
}

Dual2 Reciprocal(const Dual2& value) {
  Dual2 out;
  const double inverse = 1.0 / value.value;
  out.value = inverse;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = -value.gradient[i] * inverse * inverse;
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      out.hessian[i * 12 + j] = 2.0 * value.gradient[i] * value.gradient[j] * inverse * inverse *
                                    inverse -
                                value.hessian[i * 12 + j] * inverse * inverse;
    }
  }
  return out;
}

Dual2 operator/(const Dual2& left, const Dual2& right) { return left * Reciprocal(right); }

Dual2 Sqrt(const Dual2& value) {
  Dual2 out;
  const double root = std::sqrt(value.value);
  out.value = root;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = value.gradient[i] / (2.0 * root);
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      out.hessian[i * 12 + j] = value.hessian[i * 12 + j] / (2.0 * root) -
                                value.gradient[i] * value.gradient[j] / (4.0 * root * root * root);
    }
  }
  return out;
}

Dual2 Acos(const Dual2& value) {
  Dual2 out;
  const double cosine = std::clamp(value.value, -1.0, 1.0);
  const double sine = std::sqrt(std::max(1.0 - cosine * cosine, 1e-30));
  out.value = std::acos(cosine);
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = -value.gradient[i] / sine;
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      out.hessian[i * 12 + j] = -value.hessian[i * 12 + j] / sine -
                                cosine * value.gradient[i] * value.gradient[j] /
                                    (sine * sine * sine);
    }
  }
  return out;
}

Dual2 Atan2(const Dual2& y, const Dual2& x) {
  Dual2 out;
  out.value = std::atan2(y.value, x.value);
  const double denominator = x.value * x.value + y.value * y.value;
  if (!(denominator > 0.0)) {
    return out;
  }
  const double yGradient = x.value / denominator;
  const double xGradient = -y.value / denominator;
  for (std::size_t i = 0; i < 12; ++i) {
    out.gradient[i] = yGradient * y.gradient[i] + xGradient * x.gradient[i];
  }
  const double yy = -2.0 * x.value * y.value / (denominator * denominator);
  const double xx = 2.0 * x.value * y.value / (denominator * denominator);
  const double xy = (y.value * y.value - x.value * x.value) / (denominator * denominator);
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = 0; j < 12; ++j) {
      out.hessian[i * 12 + j] = yGradient * y.hessian[i * 12 + j] +
                                xGradient * x.hessian[i * 12 + j] +
                                yy * y.gradient[i] * y.gradient[j] +
                                xx * x.gradient[i] * x.gradient[j] +
                                xy * (y.gradient[i] * x.gradient[j] + x.gradient[i] * y.gradient[j]);
    }
  }
  return out;
}

/// A 3-vector of duals.
using DualVec = std::array<Dual2, 3>;

DualVec Subtract(const DualVec& left, const DualVec& right) {
  return {left[0] - right[0], left[1] - right[1], left[2] - right[2]};
}

Dual2 Dot(const DualVec& left, const DualVec& right) {
  return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

DualVec Cross(const DualVec& left, const DualVec& right) {
  return {left[1] * right[2] - left[2] * right[1], left[2] * right[0] - left[0] * right[2],
          left[0] * right[1] - left[1] * right[0]};
}

DualVec Scale(const DualVec& vector, const Dual2& factor) {
  return {vector[0] * factor, vector[1] * factor, vector[2] * factor};
}

Dual2 Norm(const DualVec& vector) { return Sqrt(Dot(vector, vector)); }

DualVec Unit(const DualVec& vector) {
  const Dual2 length = Norm(vector);
  return {vector[0] / length, vector[1] / length, vector[2] / length};
}

/// The dual value of one valence primitive over its atoms' 3N coordinates; the
/// atoms' positions in the 12-slot container are their index in primitive.atoms.
Dual2 DualPrimitiveValue(const Primitive& primitive, std::span<const double> coordinates) {
  // The 12 input variables: atom slot s, direction d -> index 3*s + d, with
  // the geometry's value at the point.
  const auto at = [&](std::size_t slot, std::size_t d) {
    Dual2 out = Variable(3 * slot + d);
    out.value += coordinates[3 * primitive.atoms[slot] + d];
    return out;
  };
  const DualVec a{{at(0, 0), at(0, 1), at(0, 2)}};
  switch (primitive.kind) {
    case PrimitiveKind::kBond:
    case PrimitiveKind::kInterFragmentBond: {
      const DualVec b{{at(1, 0), at(1, 1), at(1, 2)}};
      return Norm(Subtract(a, b));
    }
    case PrimitiveKind::kAngle: {
      const DualVec b{{at(1, 0), at(1, 1), at(1, 2)}};
      const DualVec c{{at(2, 0), at(2, 1), at(2, 2)}};
      const DualVec u = Unit(Subtract(a, b));
      const DualVec v = Unit(Subtract(c, b));
      return Acos(Dot(u, v));
    }
    case PrimitiveKind::kLinearBendX:
    case PrimitiveKind::kLinearBendY: {
      const DualVec b{{at(1, 0), at(1, 1), at(1, 2)}};
      const DualVec c{{at(2, 0), at(2, 1), at(2, 2)}};
      const DualVec u = Unit(Subtract(a, b));
      const DualVec v = Unit(Subtract(c, b));
      const DualVec reference{Constant(primitive.reference[0]), Constant(primitive.reference[1]),
                              Constant(primitive.reference[2])};
      return Dot(reference, {u[0] + v[0], u[1] + v[1], u[2] + v[2]});
    }
    case PrimitiveKind::kDihedral: {
      const DualVec b{{at(1, 0), at(1, 1), at(1, 2)}};
      const DualVec c{{at(2, 0), at(2, 1), at(2, 2)}};
      const DualVec d{{at(3, 0), at(3, 1), at(3, 2)}};
      const DualVec b0 = Subtract(a, b);
      const DualVec b1 = Subtract(c, b);
      const DualVec b2 = Subtract(d, c);
      const DualVec b1n = Unit(b1);
      const DualVec v = Subtract(b0, Scale(b1n, Dot(b0, b1n)));
      const DualVec w = Subtract(b2, Scale(b1n, Dot(b2, b1n)));
      return Atan2(Dot(Cross(b1n, v), w), Dot(v, w));
    }
    default:
      return Constant(0.0);
  }
}

/// The 4x4 Coutsias matrix of a 3x3 correlation matrix R (row-major):
/// E. A. Coutsias, C. Seok and K. A. Dill, J. Comput. Chem. 25, 1849-1857
/// (2004), doi:10.1002/jcc.20110.
std::array<double, 16> CoutsiasMatrix(const std::array<double, 9>& r) {
  const double r11 = r[0];
  const double r12 = r[1];
  const double r13 = r[2];
  const double r21 = r[3];
  const double r22 = r[4];
  const double r23 = r[5];
  const double r31 = r[6];
  const double r32 = r[7];
  const double r33 = r[8];
  return {r11 + r22 + r33, r23 - r32, r31 - r13, r12 - r21,
          r23 - r32, r11 - r22 - r33, r12 + r21, r13 + r31,
          r31 - r13, r12 + r21, r22 - r33 - r11, r23 + r32,
          r12 - r21, r13 + r31, r23 + r32, r33 - r22 - r11};
}

/// The factor of the exponential map and its derivative with respect to q0:
/// f = 2 acos(q0)/sqrt(1 - q0^2), with its series near q0 = 1.
void ExponentialFactor(double q0, double& factor, double& derivative) {
  const double near = q0 - 1.0;
  if (std::abs(near) < 1e-8) {
    factor = 2.0 - 2.0 * near / 3.0;
    derivative = -2.0 / 3.0;
    return;
  }
  const double sine = std::sqrt(1.0 - q0 * q0);
  const double angle = std::acos(q0);
  factor = 2.0 * angle / sine;
  derivative = -2.0 / (sine * sine) + 2.0 * q0 * angle / (sine * sine * sine);
}

/// One rotation primitive evaluated at a geometry: the value (scaled by the
/// primitive's weight) and its Cartesian derivative (n_atoms x 3 x 3 out).
double RotationValueAndDerivative(const Primitive& primitive,
                                  std::span<const std::size_t> atoms,
                                  std::span<const double> reference,
                                  std::span<const double> coordinates, double* derivative) {
  const std::size_t n = atoms.size();
  // Centred current fragment and the stored centred reference.
  std::vector<double> x(3 * n, 0.0);
  std::vector<double> y(3 * n, 0.0);
  std::array<double, 3> cx{0.0, 0.0, 0.0};
  std::array<double, 3> cy{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      x[3 * i + d] = coordinates[3 * atoms[i] + d];
      y[3 * i + d] = reference[3 * i + d];
      cx[d] += x[3 * i + d] / static_cast<double>(n);
      cy[d] += y[3 * i + d] / static_cast<double>(n);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      x[3 * i + d] -= cx[d];
      y[3 * i + d] -= cy[d];
    }
  }
  std::array<double, 9> correlation{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        correlation[a * 3 + b] += x[3 * i + a] * y[3 * i + b];
      }
    }
  }
  std::vector<double> values;
  std::vector<double> vectors;
  const std::array<double, 16> coutsias = CoutsiasMatrix(correlation);
  std::vector<double> matrix(coutsias.begin(), coutsias.end());
  if (!internal::SymmetricEigen(matrix, 4, values, vectors)) {
    // The eigensolver did not converge: in practice a non-finite geometry,
    // refused by Metric and BackTransform beforehand. The defined response is
    // a zero value and a zero derivative row.
    if (derivative != nullptr) {
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
          derivative[3 * atoms[i] + a] = 0.0;
        }
      }
    }
    return 0.0;
  }
  // The eigenvalues ascend, so column 3 is the largest; q is that eigenvector
  // with q[0] >= 0.
  std::array<double, 4> q{vectors[0 * 4 + 3], vectors[1 * 4 + 3], vectors[2 * 4 + 3],
                          vectors[3 * 4 + 3]};
  if (q[0] < 0.0) {
    for (double& value : q) {
      value = -value;
    }
  }
  double factor = 0.0;
  double factorDerivative = 0.0;
  ExponentialFactor(q[0], factor, factorDerivative);
  const double weight = primitive.weight;
  const std::size_t component = primitive.atoms[0];
  const double result = weight * factor * q[1 + component];
  if (derivative == nullptr) {
    return result;
  }
  // The eigenvector derivative for each atom and component: dR has one row,
  // dF follows from CoutsiasMatrix, and dq = sum_k q_k (q_k^T dF q)/(l0 - lk).
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      std::array<double, 9> dr{};
      for (std::size_t b = 0; b < 3; ++b) {
        dr[a * 3 + b] = y[3 * i + b];
      }
      const std::array<double, 16> df = CoutsiasMatrix(dr);
      std::array<double, 4> dq{0.0, 0.0, 0.0, 0.0};
      for (std::size_t k = 0; k < 3; ++k) {
        double projection = 0.0;
        for (std::size_t r0 = 0; r0 < 4; ++r0) {
          for (std::size_t c0 = 0; c0 < 4; ++c0) {
            projection += vectors[r0 * 4 + k] * df[r0 * 4 + c0] * q[c0];
          }
        }
        const double gap = values[3] - values[k];
        for (std::size_t r0 = 0; r0 < 4; ++r0) {
          dq[r0] += vectors[r0 * 4 + k] * projection / gap;
        }
      }
      derivative[3 * atoms[i] + a] =
          weight * (factorDerivative * dq[0] * q[1 + component] + factor * dq[1 + component]);
    }
  }
  return result;
}

/// The analytic second derivative of one rotation component with respect to
/// every pair of Cartesian coordinates (n*3 x n*3, row-major, scaled by the
/// primitive's weight).
///
/// The correlation R is linear in the coordinates, so d2F = 0; everything is
/// the second-order perturbation of the 4x4 Coutsias eigenproblem, with the
/// component's chain rule applied at the end. Near q0 = 1 the factor's second
/// derivative is taken from its series; f''(1) = 8/15, but the term multiplies
/// q_c = 0 at the identity, so this branch uses zero for |q0 - 1| < 1e-8.
void RotationSecondDerivative(const Primitive& primitive, std::span<const std::size_t> atoms,
                              std::span<const double> reference,
                              std::span<const double> coordinates, std::vector<double>& out) {
  const std::size_t n = atoms.size();
  const std::size_t dimension = 3 * n;
  out.assign(dimension * dimension, 0.0);
  std::vector<double> x(dimension, 0.0);
  std::vector<double> y(dimension, 0.0);
  std::array<double, 3> cx{0.0, 0.0, 0.0};
  std::array<double, 3> cy{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      x[3 * i + d] = coordinates[3 * atoms[i] + d];
      y[3 * i + d] = reference[3 * i + d];
      cx[d] += x[3 * i + d] / static_cast<double>(n);
      cy[d] += y[3 * i + d] / static_cast<double>(n);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      x[3 * i + d] -= cx[d];
      y[3 * i + d] -= cy[d];
    }
  }
  std::array<double, 9> correlation{};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        correlation[a * 3 + b] += x[3 * i + a] * y[3 * i + b];
      }
    }
  }
  std::vector<double> values;
  std::vector<double> vectors;
  const std::array<double, 16> coutsias = CoutsiasMatrix(correlation);
  std::vector<double> matrix(coutsias.begin(), coutsias.end());
  if (!internal::SymmetricEigen(matrix, 4, values, vectors)) {
    // The eigensolver did not converge: in practice a non-finite geometry.
    // out is already zero, the defined response.
    return;
  }
  std::array<double, 4> q{vectors[3], vectors[4 + 3], vectors[8 + 3], vectors[12 + 3]};
  if (q[0] < 0.0) {
    for (double& value : q) {
      value = -value;
    }
  }
  double factor = 0.0;
  double factorDerivative = 0.0;
  ExponentialFactor(q[0], factor, factorDerivative);
  double factorSecond = 0.0;
  {
    const double near = q[0] - 1.0;
    if (std::abs(near) >= 1e-8) {
      const double sine = std::sqrt(1.0 - q[0] * q[0]);
      const double angle = std::acos(q[0]);
      factorSecond = -6.0 * q[0] / (sine * sine * sine * sine) +
                     2.0 * angle / (sine * sine * sine) +
                     6.0 * q[0] * q[0] * angle / (sine * sine * sine * sine * sine);
    }
  }
  const double lambda0 = values[3];
  const double weight = primitive.weight;
  const std::size_t component = primitive.atoms[0];
  // Per-perturbation data: g_p = dF(p), lambda_p, a_k(p) and dq(p). The
  // target eigenvector is column 3 (the largest eigenvalue); the other three
  // are columns 0..2.
  const std::size_t perturbations = dimension;
  std::vector<std::array<double, 16>> g(perturbations);
  std::vector<double> lambdaFirst(perturbations, 0.0);
  std::vector<std::array<double, 4>> aFirst;   // indices 1..3 = columns 0..2
  std::vector<std::array<double, 4>> dq(perturbations);
  aFirst.assign(perturbations, {0.0, 0.0, 0.0, 0.0});
  for (std::size_t p = 0; p < perturbations; ++p) {
    const std::size_t atom = p / 3;
    const std::size_t direction = p % 3;
    std::array<double, 9> dr{};
    for (std::size_t b = 0; b < 3; ++b) {
      dr[direction * 3 + b] = y[3 * atom + b];
    }
    g[p] = CoutsiasMatrix(dr);
    double lambda = 0.0;
    for (std::size_t r0 = 0; r0 < 4; ++r0) {
      for (std::size_t c0 = 0; c0 < 4; ++c0) {
        lambda += q[r0] * g[p][r0 * 4 + c0] * q[c0];
      }
    }
    lambdaFirst[p] = lambda;
    for (std::size_t k = 0; k < 3; ++k) {
      double projection = 0.0;
      for (std::size_t r0 = 0; r0 < 4; ++r0) {
        for (std::size_t c0 = 0; c0 < 4; ++c0) {
          projection += vectors[r0 * 4 + k] * g[p][r0 * 4 + c0] * q[c0];
        }
      }
      aFirst[p][k + 1] = projection / (lambda0 - values[k]);
      for (std::size_t r0 = 0; r0 < 4; ++r0) {
        dq[p][r0] += vectors[r0 * 4 + k] * aFirst[p][k + 1];
      }
    }
  }
  std::vector<std::array<double, 4>> secondQ;  // b(0) = q^T d2q; b(k+1) = column k
  secondQ.assign(perturbations * perturbations, {0.0, 0.0, 0.0, 0.0});
  for (std::size_t p = 0; p < perturbations; ++p) {
    for (std::size_t r0 = p; r0 < perturbations; ++r0) {
      std::array<double, 4> b{0.0, 0.0, 0.0, 0.0};
      for (std::size_t k = 0; k < 3; ++k) {
        double gpdq = 0.0;
        double grdq = 0.0;
        for (std::size_t s = 0; s < 4; ++s) {
          for (std::size_t c0 = 0; c0 < 4; ++c0) {
            gpdq += vectors[s * 4 + k] * g[p][s * 4 + c0] * dq[r0][c0];
            grdq += vectors[s * 4 + k] * g[r0][s * 4 + c0] * dq[p][c0];
          }
        }
        b[k + 1] = (lambdaFirst[p] * aFirst[r0][k + 1] + lambdaFirst[r0] * aFirst[p][k + 1] -
                    gpdq - grdq) /
                   (values[k] - lambda0);
      }
      // The q component from normalisation: q.q = 1 gives q^T d2q = -sum a_k(p)a_k(r).
      for (std::size_t k = 1; k < 4; ++k) {
        b[0] -= aFirst[p][k] * aFirst[r0][k];
      }
      secondQ[p * perturbations + r0] = b;
      secondQ[r0 * perturbations + p] = b;
    }
  }
  for (std::size_t p = 0; p < perturbations; ++p) {
    for (std::size_t r0 = 0; r0 < perturbations; ++r0) {
      const std::array<double, 4>& b = secondQ[p * perturbations + r0];
      // The second-order change of q in the standard basis: b0 q + sum b_k q_k.
      std::array<double, 4> d2q{0.0, 0.0, 0.0, 0.0};
      for (std::size_t c0 = 0; c0 < 4; ++c0) {
        d2q[c0] = b[0] * q[c0];
      }
      for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t c0 = 0; c0 < 4; ++c0) {
          d2q[c0] += b[k + 1] * vectors[c0 * 4 + k];
        }
      }
      const double value =
          factorSecond * dq[p][0] * dq[r0][0] * q[1 + component] +
          factorDerivative * (d2q[0] * q[1 + component] + dq[p][0] * dq[r0][1 + component] +
                              dq[r0][0] * dq[p][1 + component]) +
          factor * d2q[1 + component];
      out[p * perturbations + r0] = weight * value;
    }
  }
}

double PrimitiveValue(const Primitive& primitive, std::span<const double> coordinates,
                      std::span<const std::size_t> rigidAtoms,
                      std::span<const double> rotationReference) {
  const auto& atoms = primitive.atoms;
  switch (primitive.kind) {
    case PrimitiveKind::kCartesian:
      return primitive.weight * coordinates[3 * atoms[1] + atoms[0]];
    case PrimitiveKind::kTranslation: {
      double sum = 0.0;
      for (std::size_t atom : rigidAtoms) {
        sum += coordinates[3 * atom + atoms[0]];
      }
      return sum / static_cast<double>(rigidAtoms.size());
    }
    case PrimitiveKind::kRotation:
      return RotationValueAndDerivative(primitive, rigidAtoms, rotationReference, coordinates,
                                        nullptr);
    case PrimitiveKind::kLinearRotation: {
      const UnitVector axis = Unit(Displacement(coordinates, atoms[1], atoms[2]));
      const Vec3 e{{primitive.reference[0], primitive.reference[1], primitive.reference[2]}};
      return primitive.weight * Dot(e, axis.direction);
    }
    case PrimitiveKind::kBond:
    case PrimitiveKind::kInterFragmentBond:
      return Norm(Displacement(coordinates, atoms[0], atoms[1]));
    case PrimitiveKind::kAngle:
      return Angle(AtomPosition(coordinates, atoms[0]), AtomPosition(coordinates, atoms[1]),
                   AtomPosition(coordinates, atoms[2]));
    case PrimitiveKind::kLinearBendX:
    case PrimitiveKind::kLinearBendY: {
      const UnitVector u = Unit(Displacement(coordinates, atoms[0], atoms[1]));
      const UnitVector v = Unit(Displacement(coordinates, atoms[2], atoms[1]));
      const Vec3 reference = Vec3{{primitive.reference[0], primitive.reference[1],
                                   primitive.reference[2]}};
      return Dot(reference, Add(u.direction, v.direction));
    }
    case PrimitiveKind::kDihedral:
      return Dihedral(AtomPosition(coordinates, atoms[0]), AtomPosition(coordinates, atoms[1]),
                      AtomPosition(coordinates, atoms[2]), AtomPosition(coordinates, atoms[3]));
  }
  return 0.0;
}

/// Adds one primitive's analytic B row to \p row (3N values).
void AddPrimitiveDerivative(const Primitive& primitive, std::span<const double> coordinates,
                            std::span<const std::size_t> rigidAtoms,
                            std::span<const double> rotationReference, double* row) {
  const auto& atoms = primitive.atoms;
  const auto add = [row](std::size_t atom, const Vec3& derivative) {
    row[3 * atom] += derivative.value[0];
    row[3 * atom + 1] += derivative.value[1];
    row[3 * atom + 2] += derivative.value[2];
  };
  switch (primitive.kind) {
    case PrimitiveKind::kCartesian:
      row[3 * atoms[1] + atoms[0]] += primitive.weight;
      return;
    case PrimitiveKind::kTranslation: {
      const double share = 1.0 / static_cast<double>(rigidAtoms.size());
      for (std::size_t atom : rigidAtoms) {
        row[3 * atom + atoms[0]] += share;
      }
      return;
    }
    case PrimitiveKind::kRotation:
      (void)RotationValueAndDerivative(primitive, rigidAtoms, rotationReference, coordinates, row);
      return;
    case PrimitiveKind::kLinearRotation: {
      const UnitVector axis = Unit(Displacement(coordinates, atoms[1], atoms[2]));
      const Vec3 e{{primitive.reference[0], primitive.reference[1], primitive.reference[2]}};
      const double projection = Dot(e, axis.direction);
      const Vec3 endDerivative =
          Scale(Subtract(e, Scale(axis.direction, projection)), primitive.weight / axis.length);
      add(atoms[1], endDerivative);
      add(atoms[2], Scale(endDerivative, -1.0));
      return;
    }
    case PrimitiveKind::kBond:
    case PrimitiveKind::kInterFragmentBond: {
      const UnitVector u = Unit(Displacement(coordinates, atoms[0], atoms[1]));
      add(atoms[0], u.direction);
      add(atoms[1], Scale(u.direction, -1.0));
      return;
    }
    case PrimitiveKind::kAngle: {
      // Bakken and Helgaker (2002), the non-linear valence angle.
      const UnitVector u = Unit(Displacement(coordinates, atoms[0], atoms[1]));
      const UnitVector v = Unit(Displacement(coordinates, atoms[2], atoms[1]));
      const double cosine = Dot(u.direction, v.direction);
      const double sine = std::sqrt(std::max(1.0 - cosine * cosine, 1e-30));
      const Vec3 du = Scale(Subtract(Scale(u.direction, cosine), v.direction),
                            1.0 / (u.length * sine));
      const Vec3 dv = Scale(Subtract(Scale(v.direction, cosine), u.direction),
                            1.0 / (v.length * sine));
      add(atoms[0], du);
      add(atoms[2], dv);
      add(atoms[1], Scale(Add(du, dv), -1.0));
      return;
    }
    case PrimitiveKind::kLinearBendX:
    case PrimitiveKind::kLinearBendY: {
      const UnitVector u = Unit(Displacement(coordinates, atoms[0], atoms[1]));
      const UnitVector v = Unit(Displacement(coordinates, atoms[2], atoms[1]));
      const Vec3 reference = Vec3{{primitive.reference[0], primitive.reference[1],
                                   primitive.reference[2]}};
      const Vec3 du =
          Scale(Subtract(reference, Scale(u.direction, Dot(u.direction, reference))), 1.0 / u.length);
      const Vec3 dv =
          Scale(Subtract(reference, Scale(v.direction, Dot(v.direction, reference))), 1.0 / v.length);
      add(atoms[0], du);
      add(atoms[2], dv);
      add(atoms[1], Scale(Add(du, dv), -1.0));
      return;
    }
    case PrimitiveKind::kDihedral: {
      // A. Blondel and M. Karplus, "New formulation for derivatives of torsion angles and
      // improper torsion angles in molecular mechanics: Elimination of singularities",
      // J. Comput. Chem. 17, 1132-1141 (1996),
      // doi:10.1002/(SICI)1096-987X(19960715)17:9<1132::AID-JCC5>3.0.CO;2-T.
      const Vec3 r1 = AtomPosition(coordinates, atoms[0]);
      const Vec3 r2 = AtomPosition(coordinates, atoms[1]);
      const Vec3 r3 = AtomPosition(coordinates, atoms[2]);
      const Vec3 r4 = AtomPosition(coordinates, atoms[3]);
      const Vec3 f = Subtract(r1, r2);
      const Vec3 g = Subtract(r2, r3);
      const Vec3 h = Subtract(r4, r3);
      const Vec3 av = Cross(f, g);
      const Vec3 bv = Cross(h, g);
      const double a2 = Dot(av, av);
      const double b2 = Dot(bv, bv);
      const double gn = Norm(g);
      const Vec3 d1 = Scale(av, -gn / a2);
      const Vec3 d4 = Scale(bv, gn / b2);
      const double fg = Dot(f, g);
      const double hg = Dot(h, g);
      const Vec3 d2 = Add(Scale(av, gn / a2 + fg / (a2 * gn)),
                          Scale(bv, -hg / (b2 * gn)));
      const Vec3 d3 = Add(Scale(bv, -gn / b2 + hg / (b2 * gn)),
                          Scale(av, -fg / (a2 * gn)));
      add(atoms[0], d1);
      add(atoms[1], d2);
      add(atoms[2], d3);
      add(atoms[3], d4);
      return;
    }
  }
}

/// The Wilson B matrix, nPrim x 3N row-major.
std::vector<double> WilsonB(const std::vector<Primitive>& primitives,
                            std::span<const double> coordinates,
                            const std::vector<std::vector<std::size_t>>& rigidAtoms,
                            const std::vector<std::vector<double>>& rotationReferences) {
  const std::size_t dimension = coordinates.size();
  std::vector<double> b(primitives.size() * dimension, 0.0);
  for (std::size_t r = 0; r < primitives.size(); ++r) {
    AddPrimitiveDerivative(primitives[r], coordinates, rigidAtoms[r], rotationReferences[r],
                           &b[r * dimension]);
  }
  return b;
}

/// Union-find labels of the fragments spanned by a bond list.
std::vector<std::size_t> FragmentLabels(
    std::size_t atomCount, const std::vector<std::pair<std::size_t, std::size_t>>& bonds) {
  std::vector<std::size_t> parent(atomCount);
  for (std::size_t i = 0; i < atomCount; ++i) {
    parent[i] = i;
  }
  const auto find = [&parent](std::size_t atom) {
    while (parent[atom] != atom) {
      parent[atom] = parent[parent[atom]];
      atom = parent[atom];
    }
    return atom;
  };
  for (const auto& bond : bonds) {
    parent[find(bond.first)] = find(bond.second);
  }
  std::vector<std::size_t> labels(atomCount);
  for (std::size_t i = 0; i < atomCount; ++i) {
    labels[i] = find(i);
  }
  return labels;
}

/// Whether an existing primitive already serves a required one: a bond
/// matches either atom order, an angle either end order about the same
/// centre, a dihedral its reverse, a Cartesian component its direction and
/// atom.
bool ServesRequiredPrimitive(const Primitive& primitive, const RequiredPrimitive& required) {
  const auto& have = primitive.atoms;
  const auto& want = required.atoms;
  switch (required.kind) {
    case PrimitiveKind::kCartesian:
      return primitive.kind == PrimitiveKind::kCartesian && have[0] == want[0] &&
             have[1] == want[1];
    case PrimitiveKind::kBond:
      if (primitive.kind != PrimitiveKind::kBond &&
          primitive.kind != PrimitiveKind::kInterFragmentBond) {
        return false;
      }
      return (have[0] == want[0] && have[1] == want[1]) ||
             (have[0] == want[1] && have[1] == want[0]);
    case PrimitiveKind::kAngle:
      if (primitive.kind != PrimitiveKind::kAngle || have[1] != want[1]) {
        return false;
      }
      return (have[0] == want[0] && have[2] == want[2]) ||
             (have[0] == want[2] && have[2] == want[0]);
    case PrimitiveKind::kDihedral: {
      if (primitive.kind != PrimitiveKind::kDihedral) {
        return false;
      }
      bool forward = true;
      bool reversed = true;
      for (std::size_t i = 0; i < 4; ++i) {
        forward = forward && have[i] == want[i];
        reversed = reversed && have[i] == want[3 - i];
      }
      return forward || reversed;
    }
    default:
      return false;
  }
}

/// Appends the required primitives that no existing primitive serves, after
/// checking each one's atoms and kind.
Status AppendRequiredPrimitives(std::span<const RequiredPrimitive> required,
                                std::size_t atomCount, std::vector<Primitive>& primitives,
                                std::vector<std::vector<std::size_t>>& rigidAtoms,
                                std::vector<std::vector<double>>& rotationReferences,
                                std::string& message) {
  for (const RequiredPrimitive& entry : required) {
    std::size_t used = 0;
    switch (entry.kind) {
      case PrimitiveKind::kCartesian:
        if (entry.atoms[0] >= 3 || entry.atoms[1] >= atomCount) {
          message = "a required Cartesian primitive names an invalid atom or direction";
          return Status::kInvalidArgument;
        }
        used = 2;
        break;
      case PrimitiveKind::kBond:
        used = 2;
        break;
      case PrimitiveKind::kAngle:
        used = 3;
        break;
      case PrimitiveKind::kDihedral:
        used = 4;
        break;
      default:
        message = "a required primitive has an unsupported kind";
        return Status::kInvalidArgument;
    }
    if (entry.kind != PrimitiveKind::kCartesian) {
      for (std::size_t i = 0; i < used; ++i) {
        if (entry.atoms[i] >= atomCount) {
          message = "a required primitive names an atom outside the geometry";
          return Status::kInvalidArgument;
        }
        for (std::size_t j = i + 1; j < used; ++j) {
          if (entry.atoms[i] == entry.atoms[j]) {
            message = "a required primitive repeats an atom";
            return Status::kInvalidArgument;
          }
        }
      }
    }
    bool found = false;
    for (const Primitive& primitive : primitives) {
      if (ServesRequiredPrimitive(primitive, entry)) {
        found = true;
        break;
      }
    }
    if (found) {
      continue;
    }
    Primitive primitive;
    primitive.kind = entry.kind;
    primitive.atoms = entry.atoms;
    primitives.push_back(primitive);
    rigidAtoms.emplace_back();
    rotationReferences.emplace_back();
  }
  return Status::kOk;
}

/// Lower Cholesky factor of a symmetric positive-definite matrix in place;
/// false when it is not positive definite.
bool CholeskyLower(std::vector<double>& matrix, std::size_t n) {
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

/// Orthonormalises the columns of an n x a matrix (row-major) by CholeskyQR:
/// S = U^T U = L L^T and U <- U L^{-T}. A second pass runs if the first
/// leaves an orthogonality defect above 1e-10. Returns false when a Cholesky
/// factorisation fails or the defect remains above 1e-10 after the second
/// pass, leaving the basis unguaranteed.
bool CholeskyQROrthonormalise(std::vector<double>& u, std::size_t n, std::size_t a) {
  if (a == 0) {
    return true;
  }
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<double> s(a * a, 0.0);
    for (std::size_t k = 0; k < a; ++k) {
      for (std::size_t l = k; l < a; ++l) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          sum += u[i * a + k] * u[i * a + l];
        }
        s[k * a + l] = sum;
        s[l * a + k] = sum;
      }
    }
    if (!CholeskyLower(s, a)) {
      return false;
    }
    // Solve L y = row for each row in place.
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t k = 0; k < a; ++k) {
        double sum = u[i * a + k];
        for (std::size_t j = 0; j < k; ++j) {
          sum -= s[k * a + j] * u[i * a + j];
        }
        u[i * a + k] = sum / s[k * a + k];
      }
    }
    double defect = 0.0;
    for (std::size_t k = 0; k < a; ++k) {
      for (std::size_t l = k; l < a; ++l) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          sum += u[i * a + k] * u[i * a + l];
        }
        defect = std::max(defect, std::abs(sum - (k == l ? 1.0 : 0.0)));
      }
    }
    if (defect <= 1e-10) {
      return true;
    }
  }
  return false;
}

}  // namespace

Status ComputeMetric(std::span<const double> wilsonB, std::size_t cartesianCount,
                     InternalMetric& metric, std::string& message, MetricRoute route) {
  return detail::GuardAllocation(&message, [&]() -> Status {
  metric = InternalMetric{};
  if (cartesianCount == 0) {
    message = "a metric needs a non-zero Cartesian dimension";
    return Status::kInvalidArgument;
  }
  if (wilsonB.size() % cartesianCount != 0) {
    message = "the Wilson B matrix size is not a multiple of the Cartesian dimension";
    return Status::kInvalidArgument;
  }
  for (double value : wilsonB) {
    if (!std::isfinite(value)) {
      message = "the Wilson B matrix is not finite";
      return Status::kInvalidArgument;
    }
  }
  const std::size_t n = wilsonB.size() / cartesianCount;
  const std::size_t m = cartesianCount;
  metric.wilsonB.assign(wilsonB.begin(), wilsonB.end());
  if (n == 0) {
    metric.route = route == MetricRoute::kAuto ? MetricRoute::kG : route;
    return Status::kOk;
  }
  const MetricRoute chosen =
      route == MetricRoute::kAuto ? (n > m ? MetricRoute::kC : MetricRoute::kG) : route;
  metric.route = chosen;
  std::vector<double> eigenvalues;
  std::vector<double> eigenvectors;
  std::size_t active = 0;
  if (chosen == MetricRoute::kG) {
    std::vector<double> g(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i; j < n; ++j) {
        double sum = 0.0;
        for (std::size_t d = 0; d < m; ++d) {
          sum += wilsonB[i * m + d] * wilsonB[j * m + d];
        }
        g[i * n + j] = sum;
        g[j * n + i] = sum;
      }
    }
    if (!internal::SymmetricEigen(g, n, eigenvalues, eigenvectors)) {
      message = "the metric's eigen-decomposition did not converge";
      return Status::kNotConverged;
    }
    double largest = 0.0;
    for (double value : eigenvalues) {
      largest = std::max(largest, std::abs(value));
    }
    const double cut = kGEigenCut * largest;
    for (double value : eigenvalues) {
      if (value > cut) {
        ++active;
      }
      if (value > 0.0 && std::abs(value - cut) <= 1e-6 * cut) {
        metric.nearCut = true;
      }
    }
    metric.activeCount = active;
    metric.eigenvalues.resize(active, 0.0);
    metric.delocalised.assign(n * active, 0.0);
    for (std::size_t c = 0; c < active; ++c) {
      const std::size_t k = n - active + c;
      metric.eigenvalues[c] = eigenvalues[k];
      for (std::size_t i = 0; i < n; ++i) {
        metric.delocalised[i * active + c] = eigenvectors[i * n + k];
      }
    }
    metric.cartesianBasis.assign(m * active, 0.0);
    for (std::size_t d = 0; d < m; ++d) {
      for (std::size_t c = 0; c < active; ++c) {
        double sum = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
          sum += wilsonB[r * m + d] * metric.delocalised[r * active + c];
        }
        metric.cartesianBasis[d * active + c] = sum / std::sqrt(metric.eigenvalues[c]);
      }
    }
    return Status::kOk;
  }
  std::vector<double> c(m * m, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t i = 0; i < m; ++i) {
      const double bi = wilsonB[r * m + i];
      if (bi == 0.0) {
        continue;
      }
      for (std::size_t j = i; j < m; ++j) {
        c[i * m + j] += bi * wilsonB[r * m + j];
      }
    }
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      c[i * m + j] = c[j * m + i];
    }
  }
  if (!internal::SymmetricEigen(c, m, eigenvalues, eigenvectors)) {
    message = "the metric's eigen-decomposition did not converge";
    return Status::kNotConverged;
  }
  double largest = 0.0;
  for (double value : eigenvalues) {
    largest = std::max(largest, std::abs(value));
  }
  const double cut = kGEigenCut * largest;
  for (double value : eigenvalues) {
    if (value > cut) {
      ++active;
    }
    if (value > 0.0 && std::abs(value - cut) <= 1e-6 * cut) {
      metric.nearCut = true;
    }
  }
  metric.activeCount = active;
  metric.eigenvalues.resize(active, 0.0);
  metric.cartesianBasis.assign(m * active, 0.0);
  for (std::size_t k = 0; k < active; ++k) {
    const std::size_t column = m - active + k;
    metric.eigenvalues[k] = eigenvalues[column];
    for (std::size_t d = 0; d < m; ++d) {
      metric.cartesianBasis[d * active + k] = eigenvectors[d * m + column];
    }
  }
  metric.delocalised.assign(n * active, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t k = 0; k < active; ++k) {
      double sum = 0.0;
      for (std::size_t d = 0; d < m; ++d) {
        sum += wilsonB[r * m + d] * metric.cartesianBasis[d * active + k];
      }
      metric.delocalised[r * active + k] = sum / std::sqrt(metric.eigenvalues[k]);
    }
  }
  if (!CholeskyQROrthonormalise(metric.delocalised, n, active)) {
    message = "the delocalised basis's Cholesky factorisation or orthonormalisation failed";
    metric = InternalMetric{};
    return Status::kNotConverged;
  }
  return Status::kOk;
  });
}

Status InternalCoordinates::Create(std::span<const int> atomicNumbers,
                                   std::span<const double> coordinates,
                                   InternalCoordinates& coordinatesOut, std::string& message) {
  const CoordinateOptions options;
  return Create(atomicNumbers, coordinates, options, coordinatesOut, message);
}

Status InternalCoordinates::Create(std::span<const int> atomicNumbers,
                                   std::span<const double> coordinates,
                                   const CoordinateOptions& options,
                                   InternalCoordinates& coordinatesOut, std::string& message) {
  return detail::GuardAllocation(&message, [&]() -> Status {
  message.clear();
  std::size_t atomCount = atomicNumbers.size();
  if (atomCount == 0 && (options.cartesian || !options.bonds.empty()) &&
      coordinates.size() % 3 == 0) {
    // A surface with no elements: the bond list or the Cartesian set carries
    // the atom count.
    atomCount = coordinates.size() / 3;
  }
  if (atomCount == 0) {
    message = "an internal-coordinate set needs at least one atom";
    return Status::kInvalidArgument;
  }
  if (coordinates.size() != 3 * atomCount) {
    message = "the coordinate count does not match the atom count";
    return Status::kInvalidArgument;
  }
  std::vector<double> radii(atomCount, 0.0);
  if (!options.cartesian && options.bonds.empty()) {
    // The radius table is needed only for the bonding rule; a caller's bond
    // list replaces it and works without elements.
    for (std::size_t i = 0; i < atomCount; ++i) {
      if (atomicNumbers[i] < 1 ||
          atomicNumbers[i] > static_cast<int>(kCovalentRadiusBohr.size())) {
        message = "no covalent radius for atomic number " + std::to_string(atomicNumbers[i]);
        return Status::kUnsupported;
      }
      radii[i] = kCovalentRadiusBohr[static_cast<std::size_t>(atomicNumbers[i] - 1)];
    }
  }
  for (std::size_t i = 0; i < atomCount; ++i) {
    for (std::size_t j = i + 1; j < atomCount; ++j) {
      if (Norm(Displacement(coordinates, i, j)) <= 0.0) {
        message = "two atoms coincide in the start geometry";
        return Status::kInvalidArgument;
      }
    }
  }

  if (options.cartesian) {
    // The Cartesian primitive set: the three components of every atom, plus
    // any required constraint primitives.
    std::vector<Primitive> primitives;
    primitives.reserve(3 * atomCount);
    std::vector<std::vector<std::size_t>> rigidAtoms;
    std::vector<std::vector<double>> rotationReferences;
    for (std::size_t atom = 0; atom < atomCount; ++atom) {
      for (std::size_t direction = 0; direction < 3; ++direction) {
        Primitive primitive;
        primitive.kind = PrimitiveKind::kCartesian;
        primitive.atoms = {direction, atom, 0, 0};
        primitives.push_back(primitive);
        rigidAtoms.emplace_back();
        rotationReferences.emplace_back();
      }
    }
    const Status appended = AppendRequiredPrimitives(options.required, atomCount, primitives,
                                                    rigidAtoms, rotationReferences, message);
    if (appended != Status::kOk) {
      return appended;
    }
    coordinatesOut.atomicNumbers_ = std::vector<int>(atomicNumbers.begin(), atomicNumbers.end());
    coordinatesOut.primitives_ = std::move(primitives);
    coordinatesOut.rigidAtoms_ = std::move(rigidAtoms);
    coordinatesOut.rotationReferences_ = std::move(rotationReferences);
    coordinatesOut.referenceGeneration_ += 1;
    return Status::kOk;
  }

  // Bonds: the caller's list when supplied, the covalent-radius rule
  // otherwise.
  std::vector<std::pair<std::size_t, std::size_t>> bonds;
  if (!options.bonds.empty()) {
    for (const auto& bond : options.bonds) {
      if (static_cast<std::size_t>(bond[0]) >= atomCount ||
          static_cast<std::size_t>(bond[1]) >= atomCount || bond[0] == bond[1]) {
        message = "a bond names an invalid atom pair";
        return Status::kInvalidArgument;
      }
      const std::size_t first = std::min(bond[0], bond[1]);
      const std::size_t second = std::max(bond[0], bond[1]);
      bonds.emplace_back(first, second);
    }
    std::sort(bonds.begin(), bonds.end());
    bonds.erase(std::unique(bonds.begin(), bonds.end()), bonds.end());
  } else {
    for (std::size_t i = 0; i < atomCount; ++i) {
      for (std::size_t j = i + 1; j < atomCount; ++j) {
        const double distance = Norm(Displacement(coordinates, i, j));
        if (distance <= radii[i] + radii[j] + kBondToleranceBohr) {
          bonds.emplace_back(i, j);
        }
      }
    }
  }
  std::vector<std::pair<std::size_t, std::size_t>> interFragment;
  while (!options.tric) {
    const std::vector<std::size_t> labels = FragmentLabels(atomCount, bonds);
    std::vector<std::size_t> distinct;
    for (std::size_t label : labels) {
      if (std::find(distinct.begin(), distinct.end(), label) == distinct.end()) {
        distinct.push_back(label);
      }
    }
    if (distinct.size() <= 1) {
      break;
    }
    double bestDistance = std::numeric_limits<double>::max();
    std::pair<std::size_t, std::size_t> bestPair{0, 0};
    for (std::size_t i = 0; i < atomCount; ++i) {
      for (std::size_t j = i + 1; j < atomCount; ++j) {
        if (labels[i] == labels[j]) {
          continue;
        }
        const double distance = Norm(Displacement(coordinates, i, j));
        if (distance < bestDistance) {
          bestDistance = distance;
          bestPair = {i, j};
        }
      }
    }
    bonds.push_back(bestPair);
    interFragment.push_back(bestPair);
  }
  std::sort(bonds.begin(), bonds.end());
  std::sort(interFragment.begin(), interFragment.end());

  // Neighbour lists.
  std::vector<std::vector<std::size_t>> neighbours(atomCount);
  for (const auto& bond : bonds) {
    neighbours[bond.first].push_back(bond.second);
    neighbours[bond.second].push_back(bond.first);
  }
  for (auto& list : neighbours) {
    std::sort(list.begin(), list.end());
  }

  std::vector<Primitive> primitives;
  primitives.reserve(bonds.size() * 4);
  for (const auto& bond : bonds) {
    Primitive primitive;
    primitive.kind = std::find(interFragment.begin(), interFragment.end(), bond) !=
                             interFragment.end()
                         ? PrimitiveKind::kInterFragmentBond
                         : PrimitiveKind::kBond;
    primitive.atoms = {bond.first, bond.second, 0, 0};
    primitives.push_back(primitive);
  }

  const double linearThreshold = kLinearAngleDegrees * std::numbers::pi / 180.0;
  for (std::size_t centre = 0; centre < atomCount; ++centre) {
    const auto& list = neighbours[centre];
    for (std::size_t a = 0; a < list.size(); ++a) {
      for (std::size_t b = a + 1; b < list.size(); ++b) {
        const std::size_t i = list[a];
        const std::size_t k = list[b];
        const double angle = Angle(AtomPosition(coordinates, i),
                                   AtomPosition(coordinates, centre),
                                   AtomPosition(coordinates, k));
        if (angle > linearThreshold) {
          // A pair of linear-bend coordinates about fixed perpendiculars.
          const UnitVector axis = Unit(Displacement(coordinates, k, i));
          std::array<double, 3> trial = {0.0, 0.0, 0.0};
          std::size_t smallest = 0;
          for (std::size_t d = 1; d < 3; ++d) {
            if (std::abs(axis.direction.value[d]) < std::abs(axis.direction.value[smallest])) {
              smallest = d;
            }
          }
          trial[smallest] = 1.0;
          Vec3 trialVector{{trial[0], trial[1], trial[2]}};
          const Vec3 e1 = Unit(Subtract(trialVector, Scale(axis.direction,
                                                           Dot(trialVector, axis.direction))))
                              .direction;
          const Vec3 e2 = Cross(axis.direction, e1);
          Primitive x;
          x.kind = PrimitiveKind::kLinearBendX;
          x.atoms = {i, centre, k, 0};
          x.reference = {e1.value[0], e1.value[1], e1.value[2]};
          primitives.push_back(x);
          Primitive y;
          y.kind = PrimitiveKind::kLinearBendY;
          y.atoms = {i, centre, k, 0};
          y.reference = {e2.value[0], e2.value[1], e2.value[2]};
          primitives.push_back(y);
        } else {
          Primitive primitive;
          primitive.kind = PrimitiveKind::kAngle;
          primitive.atoms = {i, centre, k, 0};
          primitives.push_back(primitive);
        }
      }
    }
  }

  for (const auto& bond : bonds) {
    const std::size_t j = bond.first;
    const std::size_t k = bond.second;
    for (std::size_t i : neighbours[j]) {
      if (i == k) {
        continue;
      }
      for (std::size_t l : neighbours[k]) {
        if (l == j || l == i) {
          continue;
        }
        const double first = Angle(AtomPosition(coordinates, i), AtomPosition(coordinates, j),
                                   AtomPosition(coordinates, k));
        if (first > linearThreshold) {
          continue;
        }
        const double second = Angle(AtomPosition(coordinates, j), AtomPosition(coordinates, k),
                                    AtomPosition(coordinates, l));
        if (second > linearThreshold) {
          continue;
        }
        Primitive primitive;
        primitive.kind = PrimitiveKind::kDihedral;
        primitive.atoms = {i, j, k, l};
        primitives.push_back(primitive);
      }
    }
  }

  // TRIC: per-fragment rigid-body coordinates on top of the valence set.
  std::vector<std::vector<std::size_t>> rigidAtoms(primitives.size());
  std::vector<std::vector<double>> rotationReferences(primitives.size());
  if (options.tric) {
    const std::vector<std::size_t> labels = FragmentLabels(atomCount, bonds);
    std::vector<std::vector<std::size_t>> fragments;
    for (std::size_t atom = 0; atom < atomCount; ++atom) {
      auto found = fragments.end();
      for (auto it = fragments.begin(); it != fragments.end(); ++it) {
        if (labels[(*it)[0]] == labels[atom]) {
          found = it;
          break;
        }
      }
      if (found == fragments.end()) {
        fragments.push_back({atom});
      } else {
        found->push_back(atom);
      }
    }
    const double linearBar = kLinearAngleDegrees * std::numbers::pi / 180.0;
    for (const auto& fragment : fragments) {
      const std::size_t n = fragment.size();
      // The centroid and the RMS radius about it, at the build geometry.
      std::array<double, 3> centroid{0.0, 0.0, 0.0};
      for (std::size_t atom : fragment) {
        for (std::size_t d = 0; d < 3; ++d) {
          centroid[d] += coordinates[3 * atom + d] / static_cast<double>(n);
        }
      }
      double radiusSquared = 0.0;
      for (std::size_t atom : fragment) {
        double distanceSquared = 0.0;
        for (std::size_t d = 0; d < 3; ++d) {
          const double difference = coordinates[3 * atom + d] - centroid[d];
          distanceSquared += difference * difference;
        }
        radiusSquared += distanceSquared;
      }
      const double radius = std::sqrt(radiusSquared / static_cast<double>(n));
      if (n == 1) {
        for (std::size_t component = 0; component < 3; ++component) {
          Primitive primitive;
          primitive.kind = PrimitiveKind::kCartesian;
          primitive.atoms = {component, fragment[0], 0, 0};
          primitives.push_back(primitive);
          rigidAtoms.emplace_back();
          rotationReferences.emplace_back();
        }
        continue;
      }
      for (std::size_t component = 0; component < 3; ++component) {
        Primitive primitive;
        primitive.kind = PrimitiveKind::kTranslation;
        primitive.atoms = {component, 0, 0, 0};
        primitives.push_back(primitive);
        rigidAtoms.push_back(fragment);
        rotationReferences.emplace_back();
      }
      // Linear by the same rule the linear-bend pairs use: two atoms, or
      // every bonded angle above the bar.
      bool linear = n == 2;
      if (!linear) {
        bool anyAngle = false;
        bool allObtuse = true;
        for (const auto& bond : bonds) {
          const std::size_t j = bond.first;
          const std::size_t k = bond.second;
          if (labels[j] != labels[fragment[0]]) {
            continue;
          }
          for (std::size_t i : neighbours[j]) {
            if (i == k) {
              continue;
            }
            anyAngle = true;
            if (Angle(AtomPosition(coordinates, i), AtomPosition(coordinates, j),
                      AtomPosition(coordinates, k)) <= linearBar) {
              allObtuse = false;
            }
          }
        }
        linear = anyAngle && allObtuse;
      }
      if (linear) {
        // The two end atoms: the farthest pair.
        std::size_t endFirst = fragment[0];
        std::size_t endSecond = fragment.back();
        double best = -1.0;
        for (std::size_t a = 0; a < n; ++a) {
          for (std::size_t b = a + 1; b < n; ++b) {
            const double distance =
                Norm(Displacement(coordinates, fragment[a], fragment[b]));
            if (distance > best) {
              best = distance;
              endFirst = fragment[a];
              endSecond = fragment[b];
            }
          }
        }
        const UnitVector axis = Unit(Displacement(coordinates, endFirst, endSecond));
        std::array<double, 3> trial = {0.0, 0.0, 0.0};
        std::size_t smallest = 0;
        for (std::size_t d = 1; d < 3; ++d) {
          if (std::abs(axis.direction.value[d]) < std::abs(axis.direction.value[smallest])) {
            smallest = d;
          }
        }
        trial[smallest] = 1.0;
        const Vec3 trialVector{{trial[0], trial[1], trial[2]}};
        const Vec3 e1 =
            Unit(Subtract(trialVector, Scale(axis.direction, Dot(trialVector, axis.direction))))
                .direction;
        const Vec3 e2 = Cross(axis.direction, e1);
        for (std::size_t component = 0; component < 2; ++component) {
          const Vec3& e = component == 0 ? e1 : e2;
          Primitive primitive;
          primitive.kind = PrimitiveKind::kLinearRotation;
          primitive.atoms = {component, endFirst, endSecond, 0};
          primitive.reference = {e.value[0], e.value[1], e.value[2]};
          primitive.weight = radius;
          primitives.push_back(primitive);
          rigidAtoms.emplace_back();
          rotationReferences.emplace_back();
        }
        continue;
      }
      // A non-linear fragment: the three rotation components about its
      // centroid, with the fragment's centred geometry as the reference.
      std::vector<double> reference(3 * n, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < 3; ++d) {
          reference[3 * i + d] = coordinates[3 * fragment[i] + d] - centroid[d];
        }
      }
      for (std::size_t component = 0; component < 3; ++component) {
        Primitive primitive;
        primitive.kind = PrimitiveKind::kRotation;
        primitive.atoms = {component, 0, 0, 0};
        primitive.weight = radius;
        primitives.push_back(primitive);
        rigidAtoms.push_back(fragment);
        rotationReferences.push_back(reference);
      }
    }
  }

  const Status appended = AppendRequiredPrimitives(options.required, atomCount, primitives,
                                                  rigidAtoms, rotationReferences, message);
  if (appended != Status::kOk) {
    return appended;
  }
  coordinatesOut.atomicNumbers_ = std::vector<int>(atomicNumbers.begin(), atomicNumbers.end());
  coordinatesOut.primitives_ = std::move(primitives);
  coordinatesOut.rigidAtoms_ = std::move(rigidAtoms);
  coordinatesOut.rotationReferences_ = std::move(rotationReferences);
  coordinatesOut.referenceGeneration_ += 1;
  return Status::kOk;
  });
}

std::uint64_t InternalCoordinates::ReferenceGeneration() const noexcept {
  return referenceGeneration_;
}

std::size_t InternalCoordinates::AtomCount() const noexcept { return atomicNumbers_.size(); }

std::size_t InternalCoordinates::PrimitiveCount() const noexcept { return primitives_.size(); }

std::span<const std::size_t> InternalCoordinates::RigidAtoms(std::size_t primitive) const noexcept {
  return rigidAtoms_[primitive];
}

bool InternalCoordinates::NeedsRebuild(std::span<const double> coordinates) const {
  constexpr double kLowerDegrees = 174.0;
  constexpr double kUpperDegrees = 176.0;
  const double lower = kLowerDegrees * std::numbers::pi / 180.0;
  const double upper = kUpperDegrees * std::numbers::pi / 180.0;
  for (const Primitive& primitive : primitives_) {
    const auto& atoms = primitive.atoms;
    if (primitive.kind == PrimitiveKind::kAngle) {
      const double angle = Angle(AtomPosition(coordinates, atoms[0]),
                                 AtomPosition(coordinates, atoms[1]),
                                 AtomPosition(coordinates, atoms[2]));
      if (angle > upper) {
        return true;
      }
    } else if (primitive.kind == PrimitiveKind::kLinearBendX) {
      const double angle = Angle(AtomPosition(coordinates, atoms[0]),
                                 AtomPosition(coordinates, atoms[1]),
                                 AtomPosition(coordinates, atoms[2]));
      if (angle < lower) {
        return true;
      }
    }
  }
  return false;
}

namespace {

constexpr double kSecondDerivativeLengthFloor = 1e-12;
constexpr double kSecondDerivativeSineFloor = 1e-8;

Status ValidateSecondDerivativeGeometry(const Primitive& primitive,
                                        std::span<const std::size_t> rigidAtoms,
                                        std::span<const double> coordinates,
                                        std::string& message) {
  if (coordinates.size() % 3 != 0) {
    message = "the geometry length is not a multiple of three";
    return Status::kInvalidArgument;
  }
  for (const double value : coordinates) {
    if (!std::isfinite(value)) {
      message = "the geometry is not finite";
      return Status::kInvalidArgument;
    }
  }
  const std::size_t atomCount = coordinates.size() / 3;
  const auto atoms = primitive.atoms;
  const auto validAtom = [atomCount](std::size_t atom) { return atom < atomCount; };
  const auto requireAtoms = [&](std::initializer_list<std::size_t> used) {
    for (const std::size_t atom : used) {
      if (!validAtom(atoms[atom])) {
        message = "the geometry does not match the primitive's atoms";
        return false;
      }
    }
    return true;
  };
  const auto requireLength = [&](std::size_t first, std::size_t second) {
    if (!(Norm(Displacement(coordinates, atoms[first], atoms[second])) >
          kSecondDerivativeLengthFloor)) {
      message = "the primitive is singular at coincident atoms";
      return false;
    }
    return true;
  };
  switch (primitive.kind) {
    case PrimitiveKind::kBond:
    case PrimitiveKind::kInterFragmentBond: {
      if (!requireAtoms({0, 1}) || !requireLength(0, 1)) {
        return Status::kInvalidArgument;
      }
      break;
    }
    case PrimitiveKind::kAngle: {
      if (!requireAtoms({0, 1, 2}) || !requireLength(0, 1) || !requireLength(2, 1)) {
        return Status::kInvalidArgument;
      }
      const UnitVector u = Unit(Displacement(coordinates, atoms[0], atoms[1]));
      const UnitVector v = Unit(Displacement(coordinates, atoms[2], atoms[1]));
      const double cosine = std::clamp(Dot(u.direction, v.direction), -1.0, 1.0);
      const double sine = std::sqrt(std::max(1.0 - cosine * cosine, 0.0));
      if (!(sine > kSecondDerivativeSineFloor)) {
        message = "the angle primitive is singular at a linear or coincident geometry";
        return Status::kInvalidArgument;
      }
      break;
    }
    case PrimitiveKind::kLinearBendX:
    case PrimitiveKind::kLinearBendY: {
      if (!requireAtoms({0, 1, 2}) || !requireLength(0, 1) || !requireLength(2, 1)) {
        return Status::kInvalidArgument;
      }
      break;
    }
    case PrimitiveKind::kDihedral: {
      if (!requireAtoms({0, 1, 2, 3}) || !requireLength(0, 1) || !requireLength(2, 1) ||
          !requireLength(3, 2)) {
        return Status::kInvalidArgument;
      }
      const Vec3 b0 = Displacement(coordinates, atoms[0], atoms[1]);
      const Vec3 b1 = Displacement(coordinates, atoms[2], atoms[1]);
      const Vec3 b2 = Displacement(coordinates, atoms[3], atoms[2]);
      const Vec3 b1n = Unit(b1).direction;
      const Vec3 v = Subtract(b0, Scale(b1n, Dot(b0, b1n)));
      const Vec3 w = Subtract(b2, Scale(b1n, Dot(b2, b1n)));
      if (!(Norm(v) > kSecondDerivativeSineFloor) || !(Norm(w) > kSecondDerivativeSineFloor)) {
        message = "the dihedral primitive is singular at a collinear geometry";
        return Status::kInvalidArgument;
      }
      break;
    }
    case PrimitiveKind::kCartesian: {
      if (!validAtom(atoms[1])) {
        message = "the geometry does not match the primitive's atoms";
        return Status::kInvalidArgument;
      }
      break;
    }
    case PrimitiveKind::kTranslation:
    case PrimitiveKind::kRotation: {
      for (const std::size_t atom : rigidAtoms) {
        if (!validAtom(atom)) {
          message = "the geometry does not match the primitive's atoms";
          return Status::kInvalidArgument;
        }
      }
      break;
    }
    case PrimitiveKind::kLinearRotation: {
      if (!requireAtoms({1, 2}) || !requireLength(1, 2)) {
        return Status::kInvalidArgument;
      }
      break;
    }
  }
  return Status::kOk;
}

}  // namespace

Status InternalCoordinates::SecondDerivative(std::size_t primitive,
                                             std::span<const double> coordinates,
                                             std::vector<double>& second,
                                             std::string& message) const {
  second.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    if (primitive >= primitives_.size()) {
      message = "the primitive index is out of range";
      return Status::kInvalidArgument;
    }
    const Primitive& kind = primitives_[primitive];
    const Status validation =
        ValidateSecondDerivativeGeometry(kind, rigidAtoms_[primitive], coordinates, message);
    if (validation != Status::kOk) {
      return validation;
    }
    const std::size_t dimension = coordinates.size();
    second.assign(dimension * dimension, 0.0);
    if (kind.kind == PrimitiveKind::kRotation) {
      std::vector<double> local;
      RotationSecondDerivative(kind, rigidAtoms_[primitive], rotationReferences_[primitive],
                               coordinates, local);
      const auto& atoms = rigidAtoms_[primitive];
      for (std::size_t p = 0; p < atoms.size(); ++p) {
        for (std::size_t a = 0; a < 3; ++a) {
          for (std::size_t q = 0; q < atoms.size(); ++q) {
            for (std::size_t b = 0; b < 3; ++b) {
              second[(3 * atoms[p] + a) * dimension + 3 * atoms[q] + b] =
                  local[(3 * p + a) * 3 * atoms.size() + 3 * q + b];
            }
          }
        }
      }
      return Status::kOk;
    }
    if (kind.kind == PrimitiveKind::kBond || kind.kind == PrimitiveKind::kInterFragmentBond ||
        kind.kind == PrimitiveKind::kAngle || kind.kind == PrimitiveKind::kLinearBendX ||
        kind.kind == PrimitiveKind::kLinearBendY || kind.kind == PrimitiveKind::kDihedral) {
      const Dual2 dual = DualPrimitiveValue(kind, coordinates);
      std::size_t used = 2;
      if (kind.kind == PrimitiveKind::kAngle || kind.kind == PrimitiveKind::kLinearBendX ||
          kind.kind == PrimitiveKind::kLinearBendY) {
        used = 3;
      } else if (kind.kind == PrimitiveKind::kDihedral) {
        used = 4;
      }
      for (std::size_t p = 0; p < used; ++p) {
        for (std::size_t a = 0; a < 3; ++a) {
          for (std::size_t q = 0; q < used; ++q) {
            for (std::size_t b = 0; b < 3; ++b) {
              second[(3 * kind.atoms[p] + a) * dimension + 3 * kind.atoms[q] + b] =
                  dual.hessian[(3 * p + a) * 12 + 3 * q + b];
            }
          }
        }
      }
      return Status::kOk;
    }
    if (kind.kind == PrimitiveKind::kLinearRotation) {
      // d2(e . u)/dr2 = -[(e.u)(I - u uT) + u wT + w uT]/r^2 with w = e - u(e.u),
      // for r = x_first - x_second; the end atoms carry the signs.
      const std::size_t first = kind.atoms[1];
      const std::size_t secondAtom = kind.atoms[2];
      const Vec3 e{{kind.reference[0], kind.reference[1], kind.reference[2]}};
      const UnitVector axis = Unit(Displacement(coordinates, first, secondAtom));
      const double projection = Dot(e, axis.direction);
      const Vec3 w = Subtract(e, Scale(axis.direction, projection));
      std::array<std::array<double, 3>, 3> m{};
      for (std::size_t a = 0; a < 3; ++a) {
        for (std::size_t b = 0; b < 3; ++b) {
          const double identity = a == b ? 1.0 : 0.0;
          m[a][b] = -kind.weight *
                    (projection * (identity - axis.direction.value[a] * axis.direction.value[b]) +
                     axis.direction.value[a] * w.value[b] + w.value[a] * axis.direction.value[b]) /
                    (axis.length * axis.length);
        }
      }
      const std::size_t ends[2] = {first, secondAtom};
      for (std::size_t p = 0; p < 2; ++p) {
        for (std::size_t q = 0; q < 2; ++q) {
          const double sign = p == q ? 1.0 : -1.0;
          for (std::size_t a = 0; a < 3; ++a) {
            for (std::size_t b = 0; b < 3; ++b) {
              second[(3 * ends[p] + a) * dimension + 3 * ends[q] + b] = sign * m[a][b];
            }
          }
        }
      }
      return Status::kOk;
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    second.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::SecondDerivative(std::size_t primitive,
                                                         std::span<const double> coordinates) const {
  std::vector<double> second;
  std::string message;
  if (SecondDerivative(primitive, coordinates, second, message) != Status::kOk) {
    return {};
  }
  return second;
}

void InternalCoordinates::RefreshReferences(std::span<const double> coordinates) {
  std::string message;
  (void)RefreshReferences(coordinates, message);
}

Status InternalCoordinates::RefreshReferences(std::span<const double> coordinates,
                                              std::string& message) {
  return detail::GuardAllocation(&message, [&]() -> Status {
    for (std::size_t r = 0; r < primitives_.size(); ++r) {
      if (primitives_[r].kind != PrimitiveKind::kRotation) {
        continue;
      }
      std::vector<double>& reference = rotationReferences_[r];
      const auto& atoms = rigidAtoms_[r];
      const std::size_t n = atoms.size();
      if (reference.size() != 3 * n) {
        reference.assign(3 * n, 0.0);
      }
      std::array<double, 3> centroid{0.0, 0.0, 0.0};
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < 3; ++d) {
          reference[3 * i + d] = coordinates[3 * atoms[i] + d];
          centroid[d] += reference[3 * i + d] / static_cast<double>(n);
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < 3; ++d) {
          reference[3 * i + d] -= centroid[d];
        }
      }
    }
    referenceGeneration_ += 1;
    return Status::kOk;
  });
}

std::span<const Primitive> InternalCoordinates::Primitives() const noexcept {
  return primitives_;
}

Status InternalCoordinates::Values(std::span<const double> coordinates,
                                   std::vector<double>& values, std::string& message) const {
  values.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    values.assign(primitives_.size(), 0.0);
    for (std::size_t r = 0; r < primitives_.size(); ++r) {
      values[r] = PrimitiveValue(primitives_[r], coordinates, rigidAtoms_[r],
                                 rotationReferences_[r]);
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    values.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::Values(std::span<const double> coordinates) const {
  std::vector<double> values;
  std::string message;
  if (Values(coordinates, values, message) != Status::kOk) {
    return {};
  }
  return values;
}

Status InternalCoordinates::Difference(std::span<const double> to, std::span<const double> from,
                                       std::vector<double>& difference,
                                       std::string& message) const {
  difference.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    difference.assign(to.size(), 0.0);
    for (std::size_t r = 0; r < difference.size(); ++r) {
      difference[r] = to[r] - from[r];
      if (primitives_[r].kind == PrimitiveKind::kDihedral) {
        difference[r] = std::remainder(difference[r], 2.0 * std::numbers::pi);
      }
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    difference.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::Difference(std::span<const double> to,
                                                    std::span<const double> from) const {
  std::vector<double> difference;
  std::string message;
  if (Difference(to, from, difference, message) != Status::kOk) {
    return {};
  }
  return difference;
}

Status InternalCoordinates::Metric(std::span<const double> coordinates, InternalMetric& metric,
                                   std::string& message, MetricRoute route) const {
  return detail::GuardAllocation(&message, [&]() -> Status {
  metric = InternalMetric{};
  for (double value : coordinates) {
    if (!std::isfinite(value)) {
      message = "the geometry is not finite";
      return Status::kInvalidArgument;
    }
  }
  if (primitives_.empty()) {
    metric.route = route == MetricRoute::kAuto ? MetricRoute::kG : route;
    return Status::kOk;
  }
  const std::vector<double> b =
      WilsonB(primitives_, coordinates, rigidAtoms_, rotationReferences_);
  return ComputeMetric(b, coordinates.size(), metric, message, route);
  });
}

Status InternalCoordinates::ToInternalGradient(const InternalMetric& metric,
                                               std::span<const double> cartesianGradient,
                                               std::vector<double>& internalGradient,
                                               std::string& message) const {
  internalGradient.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    const std::size_t n = primitives_.size();
    internalGradient.assign(n, 0.0);
    const std::size_t active = metric.activeCount;
    const std::size_t dimension = cartesianGradient.size();
    if (n == 0 || active == 0) {
      return Status::kOk;
    }
    // g_q = B C^+ g_x = B (V Lambda^-1 V^T g_x).
    std::vector<double> scaled(active, 0.0);
    for (std::size_t k = 0; k < active; ++k) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.cartesianBasis[d * active + k] * cartesianGradient[d];
      }
      scaled[k] = sum / metric.eigenvalues[k];
    }
    std::vector<double> covector(dimension, 0.0);
    for (std::size_t d = 0; d < dimension; ++d) {
      double sum = 0.0;
      for (std::size_t k = 0; k < active; ++k) {
        sum += metric.cartesianBasis[d * active + k] * scaled[k];
      }
      covector[d] = sum;
    }
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.wilsonB[r * dimension + d] * covector[d];
      }
      internalGradient[r] = sum;
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    internalGradient.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::ToInternalGradient(
    const InternalMetric& metric, std::span<const double> cartesianGradient) const {
  std::vector<double> internalGradient;
  std::string message;
  if (ToInternalGradient(metric, cartesianGradient, internalGradient, message) != Status::kOk) {
    return {};
  }
  return internalGradient;
}

Status InternalCoordinates::ToDelocalisedGradient(const InternalMetric& metric,
                                                 std::span<const double> cartesianGradient,
                                                 std::vector<double>& gradient,
                                                 std::string& message) const {
  gradient.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    const std::size_t n = primitives_.size();
    const std::size_t active = metric.activeCount;
    gradient.assign(active, 0.0);
    if (n == 0 || active == 0 ||
        cartesianGradient.size() != metric.cartesianBasis.size() / active) {
      return Status::kOk;
    }
    // U^T g_q with the stored U: the C route re-orthogonalises U by
    // CholeskyQR, so the raw Lambda^-1/2 V^T g_x is not the gradient in the
    // basis the step uses.
    std::vector<double> internalGradient;
    const Status inner =
        ToInternalGradient(metric, cartesianGradient, internalGradient, message);
    if (inner != Status::kOk) {
      return inner;
    }
    for (std::size_t k = 0; k < active; ++k) {
      double sum = 0.0;
      for (std::size_t r = 0; r < n; ++r) {
        sum += metric.delocalised[r * active + k] * internalGradient[r];
      }
      gradient[k] = sum;
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    gradient.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::ToDelocalisedGradient(
    const InternalMetric& metric, std::span<const double> cartesianGradient) const {
  std::vector<double> gradient;
  std::string message;
  if (ToDelocalisedGradient(metric, cartesianGradient, gradient, message) != Status::kOk) {
    return {};
  }
  return gradient;
}

Status InternalCoordinates::ApplyGeneralisedInverse(const InternalMetric& metric,
                                                    std::span<const double> vector,
                                                    std::vector<double>& result,
                                                    std::string& message) const {
  result.clear();
  const Status status = detail::GuardAllocation(&message, [&]() -> Status {
    const std::size_t n = primitives_.size();
    const std::size_t active = metric.activeCount;
    result.assign(n, 0.0);
    if (n == 0 || active == 0 || vector.size() != n) {
      return Status::kOk;
    }
    const std::size_t dimension = metric.cartesianBasis.size() / active;
    // w = B^T v, then G^- v = B (V Lambda^-2 V^T w).
    std::vector<double> w(dimension, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      const double value = vector[r];
      if (value == 0.0) {
        continue;
      }
      for (std::size_t d = 0; d < dimension; ++d) {
        w[d] += metric.wilsonB[r * dimension + d] * value;
      }
    }
    std::vector<double> scaled(active, 0.0);
    for (std::size_t k = 0; k < active; ++k) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.cartesianBasis[d * active + k] * w[d];
      }
      const double lambda = metric.eigenvalues[k];
      scaled[k] = sum / (lambda * lambda);
    }
    std::vector<double> covector(dimension, 0.0);
    for (std::size_t d = 0; d < dimension; ++d) {
      double sum = 0.0;
      for (std::size_t k = 0; k < active; ++k) {
        sum += metric.cartesianBasis[d * active + k] * scaled[k];
      }
      covector[d] = sum;
    }
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.wilsonB[r * dimension + d] * covector[d];
      }
      result[r] = sum;
    }
    return Status::kOk;
  });
  if (status != Status::kOk) {
    result.clear();
  }
  return status;
}

std::vector<double> InternalCoordinates::ApplyGeneralisedInverse(
    const InternalMetric& metric, std::span<const double> vector) const {
  std::vector<double> result;
  std::string message;
  if (ApplyGeneralisedInverse(metric, vector, result, message) != Status::kOk) {
    return {};
  }
  return result;
}

Status InternalCoordinates::BackTransform(std::span<const double> coordinates,
                                          std::span<const double> internalStep,
                                          BackTransformReport& report, std::vector<double>& out,
                                          std::string& message) const {
  return detail::GuardAllocation(&message, [&]() -> Status {
  report = BackTransformReport{};
  out.clear();
  InternalMetric startMetric;
  const Status metricStatus = Metric(coordinates, startMetric, message);
  if (metricStatus != Status::kOk) {
    return metricStatus;
  }
  InternalMetric outMetric;
  return BackTransform(coordinates, internalStep, startMetric, report, out, outMetric, message);
  });
}

Status InternalCoordinates::BackTransform(std::span<const double> coordinates,
                                          std::span<const double> internalStep,
                                          const InternalMetric& startMetric,
                                          BackTransformReport& report, std::vector<double>& out,
                                          InternalMetric& outMetric, std::string& message) const {
  return detail::GuardAllocation(&message, [&]() -> Status {
  const std::size_t n = primitives_.size();
  const std::size_t dimension = coordinates.size();
  report = BackTransformReport{};
  report.nearCut = startMetric.nearCut;
  out.clear();
  outMetric = InternalMetric{};
  for (double value : coordinates) {
    if (!std::isfinite(value)) {
      message = "the geometry is not finite";
      return Status::kInvalidArgument;
    }
  }
  for (double value : internalStep) {
    if (!std::isfinite(value)) {
      message = "the internal step is not finite";
      return Status::kInvalidArgument;
    }
  }
  std::vector<double> current(coordinates.begin(), coordinates.end());
  if (n == 0) {
    out = std::move(current);
    outMetric = startMetric;
    return Status::kOk;
  }
  struct FrozenStep {
    std::vector<double> displacement;
    double projectedNorm = 0.0;
  };
  // The displacement of the frozen iteration: B^T G^- r = C^+ (B^T r), and
  // the projected residual B (B^T G^- r): the reachable part of a residual
  // that a redundant set cannot drive to zero.
  const auto frozenStep = [&](const InternalMetric& metric,
                              const std::vector<double>& residual) {
    FrozenStep step;
    step.displacement.assign(dimension, 0.0);
    const std::size_t active = metric.activeCount;
    if (active == 0) {
      return step;
    }
    std::vector<double> w(dimension, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      const double value = residual[r];
      if (value == 0.0) {
        continue;
      }
      for (std::size_t d = 0; d < dimension; ++d) {
        w[d] += metric.wilsonB[r * dimension + d] * value;
      }
    }
    std::vector<double> scaled(active, 0.0);
    for (std::size_t k = 0; k < active; ++k) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.cartesianBasis[d * active + k] * w[d];
      }
      scaled[k] = sum / metric.eigenvalues[k];
    }
    for (std::size_t d = 0; d < dimension; ++d) {
      double sum = 0.0;
      for (std::size_t k = 0; k < active; ++k) {
        sum += metric.cartesianBasis[d * active + k] * scaled[k];
      }
      step.displacement[d] = sum;
    }
    double squares = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.wilsonB[r * dimension + d] * step.displacement[d];
      }
      squares += sum * sum;
    }
    step.projectedNorm = std::sqrt(squares);
    return step;
  };
  const auto rawNormOf = [](const std::vector<double>& values) {
    double squares = 0.0;
    for (double value : values) {
      squares += value * value;
    }
    return std::sqrt(squares);
  };
  const std::vector<double> start = Values(coordinates);
  std::vector<double> target = start;
  for (std::size_t r = 0; r < n; ++r) {
    target[r] += internalStep[r];
  }
  const InternalMetric* frozen = &startMetric;
  InternalMetric fresh;
  std::vector<double> firstOrder;
  std::size_t freshCount = 0;
  std::size_t innerIterations = 0;
  std::size_t frozenCount = 0;
  bool havePreviousRho = false;
  double previousRho = 0.0;
  std::vector<double> residual = Difference(target, Values(current));
  // The starting geometry is a candidate from the outset: its metric is
  // supplied, so its projected residual costs no fresh build. The outcome
  // records whether acceptance reached the 1e-10 target or only the 1e-6
  // ceiling, and whether the first-order fallback was needed.
  std::vector<double> bestPoint = current;
  InternalMetric bestMetric = startMetric;
  double bestResidual = frozenStep(startMetric, residual).projectedNorm;
  double bestRawResidual = rawNormOf(residual);
  for (;;) {
    const FrozenStep step = frozenStep(*frozen, residual);
    const bool rhoSmall = step.projectedNorm < kBackTransformTolerance;
    const bool degraded = havePreviousRho && step.projectedNorm > 0.5 * previousRho;
    const bool aged = frozenCount >= 3;
    if (rhoSmall || degraded || aged) {
      const Status metricStatus = Metric(current, fresh, message);
      ++freshCount;
      if (metricStatus != Status::kOk) {
        return metricStatus;
      }
      report.nearCut = report.nearCut || fresh.nearCut;
      const FrozenStep freshStep = frozenStep(fresh, residual);
      const double rhoTrue = freshStep.projectedNorm;
      const double rawNorm = rawNormOf(residual);
      if (rhoTrue < bestResidual) {
        bestResidual = rhoTrue;
        bestRawResidual = rawNorm;
        bestPoint = current;
        bestMetric = fresh;
      }
      if (rhoTrue < kBackTransformTolerance) {
        report.iterations = freshCount;
        report.innerIterations = innerIterations;
        report.refactors = freshCount > 0 ? freshCount - 1 : 0;
        report.projectedResidual = rhoTrue;
        report.rawResidual = rawNorm;
        report.outcome = BackTransformOutcome::kConverged;
        report.fellBackToFirstOrder = false;
        out = std::move(current);
        outMetric = std::move(fresh);
        return Status::kOk;
      }
      if (freshCount > 3 && rhoTrue > 10.0 * bestResidual) {
        break;
      }
      if (freshCount >= kMaxBackTransformIterations) {
        break;
      }
      frozen = &fresh;
      frozenCount = 0;
      havePreviousRho = true;
      previousRho = rhoTrue;
      for (std::size_t d = 0; d < dimension; ++d) {
        current[d] += freshStep.displacement[d];
      }
      if (firstOrder.empty()) {
        firstOrder = current;
      }
      ++innerIterations;
      ++frozenCount;
      residual = Difference(target, Values(current));
      continue;
    }
    for (std::size_t d = 0; d < dimension; ++d) {
      current[d] += step.displacement[d];
    }
    if (firstOrder.empty()) {
      firstOrder = current;
    }
    ++innerIterations;
    ++frozenCount;
    havePreviousRho = true;
    previousRho = step.projectedNorm;
    residual = Difference(target, Values(current));
  }
  report.iterations = freshCount;
  report.innerIterations = innerIterations;
  report.refactors = freshCount > 0 ? freshCount - 1 : 0;
  report.rawResidual = bestRawResidual;
  report.projectedResidual = bestResidual;
  if (bestResidual < kFallbackResidualCeiling) {
    report.outcome = bestResidual < kBackTransformTolerance
                         ? BackTransformOutcome::kConverged
                         : BackTransformOutcome::kAcceptedAboveTolerance;
    report.fellBackToFirstOrder = false;
    out = std::move(bestPoint);
    outMetric = std::move(bestMetric);
    return Status::kOk;
  }
  report.outcome = BackTransformOutcome::kFirstOrderFallback;
  report.fellBackToFirstOrder = true;
  if (firstOrder.empty()) {
    firstOrder.assign(coordinates.begin(), coordinates.end());
    out = std::move(firstOrder);
    outMetric = startMetric;
    const std::vector<double> returnedResidual = Difference(target, Values(out));
    report.rawResidual = rawNormOf(returnedResidual);
    report.projectedResidual = frozenStep(outMetric, returnedResidual).projectedNorm;
    return Status::kOk;
  }
  InternalMetric firstMetric;
  const Status firstStatus = Metric(firstOrder, firstMetric, message);
  if (firstStatus != Status::kOk) {
    return firstStatus;
  }
  report.nearCut = report.nearCut || firstMetric.nearCut;
  report.iterations = freshCount + 1;
  report.refactors = report.iterations - 1;
  const std::vector<double> returnedResidual = Difference(target, Values(firstOrder));
  report.rawResidual = rawNormOf(returnedResidual);
  report.projectedResidual = frozenStep(firstMetric, returnedResidual).projectedNorm;
  out = std::move(firstOrder);
  outMetric = std::move(firstMetric);
  return Status::kOk;
  });
}

}  // namespace procrustics
