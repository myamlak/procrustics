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
double PrimitiveValue(const Primitive& primitive, std::span<const double> coordinates) {
  const auto& atoms = primitive.atoms;
  switch (primitive.kind) {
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
                            double* row) {
  const auto& atoms = primitive.atoms;
  const auto add = [row](std::size_t atom, const Vec3& derivative) {
    row[3 * atom] += derivative.value[0];
    row[3 * atom + 1] += derivative.value[1];
    row[3 * atom + 2] += derivative.value[2];
  };
  switch (primitive.kind) {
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
      // Blondel and Karplus (1996).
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
                            std::span<const double> coordinates) {
  const std::size_t dimension = coordinates.size();
  std::vector<double> b(primitives.size() * dimension, 0.0);
  for (std::size_t r = 0; r < primitives.size(); ++r) {
    AddPrimitiveDerivative(primitives[r], coordinates, &b[r * dimension]);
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

}  // namespace

Status InternalCoordinates::Create(std::span<const int> atomicNumbers,
                                   std::span<const double> coordinates,
                                   InternalCoordinates& coordinatesOut, std::string& message) {
  message.clear();
  const std::size_t atomCount = atomicNumbers.size();
  if (atomCount == 0) {
    message = "an internal-coordinate set needs at least one atom";
    return Status::kInvalidArgument;
  }
  if (coordinates.size() != 3 * atomCount) {
    message = "the coordinate count does not match the atom count";
    return Status::kInvalidArgument;
  }
  std::vector<double> radii(atomCount);
  for (std::size_t i = 0; i < atomCount; ++i) {
    if (atomicNumbers[i] < 1 || atomicNumbers[i] > static_cast<int>(kCovalentRadiusBohr.size())) {
      message = "no covalent radius for atomic number " + std::to_string(atomicNumbers[i]);
      return Status::kUnsupported;
    }
    radii[i] = kCovalentRadiusBohr[static_cast<std::size_t>(atomicNumbers[i] - 1)];
  }
  for (std::size_t i = 0; i < atomCount; ++i) {
    for (std::size_t j = i + 1; j < atomCount; ++j) {
      if (Norm(Displacement(coordinates, i, j)) <= 0.0) {
        message = "two atoms coincide in the start geometry";
        return Status::kInvalidArgument;
      }
    }
  }

  // Bonds by the covalent-radius rule.
  std::vector<std::pair<std::size_t, std::size_t>> bonds;
  for (std::size_t i = 0; i < atomCount; ++i) {
    for (std::size_t j = i + 1; j < atomCount; ++j) {
      const double distance = Norm(Displacement(coordinates, i, j));
      if (distance <= radii[i] + radii[j] + kBondToleranceBohr) {
        bonds.emplace_back(i, j);
      }
    }
  }
  std::vector<std::pair<std::size_t, std::size_t>> interFragment;
  while (true) {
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

  coordinatesOut.atomicNumbers_ = std::vector<int>(atomicNumbers.begin(), atomicNumbers.end());
  coordinatesOut.primitives_ = std::move(primitives);
  return Status::kOk;
}

std::size_t InternalCoordinates::AtomCount() const noexcept { return atomicNumbers_.size(); }

std::size_t InternalCoordinates::PrimitiveCount() const noexcept { return primitives_.size(); }

std::span<const Primitive> InternalCoordinates::Primitives() const noexcept {
  return primitives_;
}

std::vector<double> InternalCoordinates::Values(std::span<const double> coordinates) const {
  std::vector<double> values(primitives_.size(), 0.0);
  for (std::size_t r = 0; r < primitives_.size(); ++r) {
    values[r] = PrimitiveValue(primitives_[r], coordinates);
  }
  return values;
}

std::vector<double> InternalCoordinates::Difference(std::span<const double> to,
                                                    std::span<const double> from) const {
  std::vector<double> difference(to.size(), 0.0);
  for (std::size_t r = 0; r < difference.size(); ++r) {
    difference[r] = to[r] - from[r];
    if (primitives_[r].kind == PrimitiveKind::kDihedral) {
      difference[r] = std::remainder(difference[r], 2.0 * std::numbers::pi);
    }
  }
  return difference;
}

Status InternalCoordinates::Metric(std::span<const double> coordinates, InternalMetric& metric,
                                   std::string& message) const {
  metric = InternalMetric{};
  for (double value : coordinates) {
    if (!std::isfinite(value)) {
      message = "the geometry is not finite";
      return Status::kInvalidArgument;
    }
  }
  if (primitives_.empty()) {
    return Status::kOk;
  }
  const std::size_t n = primitives_.size();
  metric.wilsonB = WilsonB(primitives_, coordinates);
  std::vector<double> g(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i; j < n; ++j) {
      double sum = 0.0;
      for (std::size_t d = 0; d < coordinates.size(); ++d) {
        sum += metric.wilsonB[i * coordinates.size() + d] *
               metric.wilsonB[j * coordinates.size() + d];
      }
      g[i * n + j] = sum;
      g[j * n + i] = sum;
    }
  }
  std::vector<double> eigenvalues;
  std::vector<double> eigenvectors;
  if (!internal::SymmetricEigen(g, n, eigenvalues, eigenvectors)) {
    message = "the metric's eigen-decomposition did not converge";
    return Status::kNotConverged;
  }
  double largest = 0.0;
  for (double eigenvalue : eigenvalues) {
    largest = std::max(largest, std::abs(eigenvalue));
  }
  std::size_t active = 0;
  for (double eigenvalue : eigenvalues) {
    if (eigenvalue > kGEigenCut * largest) {
      ++active;
    }
  }
  metric.activeCount = active;
  metric.generalisedInverse.assign(n * n, 0.0);
  metric.delocalised.assign(n * active, 0.0);
  std::size_t column = 0;
  for (std::size_t k = n - active; k < n; ++k) {
    const double eigenvalue = eigenvalues[k];
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        metric.generalisedInverse[i * n + j] +=
            eigenvectors[i * n + k] * eigenvectors[j * n + k] / eigenvalue;
      }
      metric.delocalised[i * active + column] = eigenvectors[i * n + k];
    }
    ++column;
  }
  return Status::kOk;
}

std::vector<double> InternalCoordinates::ToInternalGradient(
    const InternalMetric& metric, std::span<const double> cartesianGradient) const {
  const std::size_t n = primitives_.size();
  std::vector<double> internalGradient(n, 0.0);
  if (n == 0) {
    return internalGradient;
  }
  const std::size_t dimension = cartesianGradient.size();
  std::vector<double> contracted(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    double sum = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
      sum += metric.wilsonB[r * dimension + d] * cartesianGradient[d];
    }
    contracted[r] = sum;
  }
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      sum += metric.generalisedInverse[i * n + j] * contracted[j];
    }
    internalGradient[i] = sum;
  }
  return internalGradient;
}

Status InternalCoordinates::BackTransform(std::span<const double> coordinates,
                                          std::span<const double> internalStep,
                                          BackTransformReport& report, std::vector<double>& out,
                                          std::string& message) const {
  const std::size_t n = primitives_.size();
  const std::size_t dimension = coordinates.size();
  report = BackTransformReport{};
  out.clear();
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
    return Status::kOk;
  }
  const std::vector<double> start = Values(coordinates);
  std::vector<double> target = start;
  for (std::size_t r = 0; r < n; ++r) {
    target[r] += internalStep[r];
  }
  std::vector<double> firstOrder;
  double bestResidual = std::numeric_limits<double>::max();
  double bestRawResidual = 0.0;
  std::vector<double> bestPoint;
  std::size_t bestIteration = 0;
  for (std::size_t iteration = 0; iteration < kMaxBackTransformIterations; ++iteration) {
    InternalMetric metric;
    const Status metricStatus = Metric(current, metric, message);
    if (metricStatus != Status::kOk) {
      return metricStatus;
    }
    const std::vector<double> residual = Difference(target, Values(current));
    // G^- r, then B^T of it, then B of that: the reachable part of a residual
    // that a redundant set cannot drive to zero.
    std::vector<double> inverseResidual(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      double sum = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        sum += metric.generalisedInverse[i * n + j] * residual[j];
      }
      inverseResidual[i] = sum;
    }
    std::vector<double> displacement(dimension, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t d = 0; d < dimension; ++d) {
        displacement[d] += metric.wilsonB[r * dimension + d] * inverseResidual[r];
      }
    }
    std::vector<double> projected(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.wilsonB[r * dimension + d] * displacement[d];
      }
      projected[r] = sum;
    }
    double projectedNorm = 0.0;
    for (double value : projected) {
      projectedNorm += value * value;
    }
    projectedNorm = std::sqrt(projectedNorm);
    double rawNorm = 0.0;
    for (double value : residual) {
      rawNorm += value * value;
    }
    rawNorm = std::sqrt(rawNorm);
    if (projectedNorm < bestResidual) {
      bestResidual = projectedNorm;
      bestRawResidual = rawNorm;
      bestPoint = current;
      bestIteration = iteration;
    }
    if (projectedNorm < kBackTransformTolerance) {
      report.iterations = iteration;
      report.projectedResidual = projectedNorm;
      report.rawResidual = rawNorm;
      report.fellBackToFirstOrder = false;
      out = std::move(current);
      return Status::kOk;
    }
    for (std::size_t d = 0; d < dimension; ++d) {
      current[d] += displacement[d];
    }
    if (firstOrder.empty()) {
      firstOrder = current;
    }
    if (iteration > 3 && projectedNorm > 10.0 * bestResidual) {
      break;
    }
  }
  report.rawResidual = bestRawResidual;
  report.projectedResidual = bestResidual;
  if (bestResidual < kFallbackResidualCeiling) {
    report.iterations = bestIteration;
    report.fellBackToFirstOrder = false;
    out = std::move(bestPoint);
    return Status::kOk;
  }
  report.iterations = kMaxBackTransformIterations;
  report.fellBackToFirstOrder = true;
  out = std::move(firstOrder);
  return Status::kOk;
}

}  // namespace procrustics
