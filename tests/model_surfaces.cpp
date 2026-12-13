#include "model_surfaces.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace procrustics::testing {

namespace {

/// The first and second derivatives of an isotropic pair potential.
struct PairTerm {
  double first = 0.0;   ///< dV/dr.
  double second = 0.0;  ///< d2V/dr2.
};

/// Adds the gradient and (optionally) the Hessian contribution of one pair.
///
/// For an isotropic pair potential V(r), with d = x_i - x_j and
/// r_hat = d/r:
///   dV/dx_i = V' r_hat,  dV/dx_j = -V' r_hat;
///   d2V/dd2 = V'' r_hat r_hat^T + (V'/r)(I - r_hat r_hat^T),
/// and the atom blocks follow from d2V/dx_i dx_j = -d2V/dd2.
///
/// \param gradient Gradient to accumulate into, 3N values.
/// \param hessian Hessian to accumulate into (3N x 3N, row-major), or null
/// for a gradient-only evaluation.
/// \param dimension The coordinate count 3N.
/// \param atomI First atom index.
/// \param atomJ Second atom index.
/// \param term The pair's first and second derivatives at \p distance.
/// \param displacement x_i - x_j, three components.
/// \param distance |displacement|.
void AddPairDerivatives(std::span<double> gradient, double* hessian, std::size_t dimension,
                        std::size_t atomI, std::size_t atomJ, const PairTerm& term,
                        const std::array<double, 3>& displacement, double distance) {
  const double inverse = 1.0 / distance;
  const std::array<double, 3> rhat = {displacement[0] * inverse, displacement[1] * inverse,
                                      displacement[2] * inverse};
  for (std::size_t d = 0; d < 3; ++d) {
    gradient[3 * atomI + d] += term.first * rhat[d];
    gradient[3 * atomJ + d] -= term.first * rhat[d];
  }
  if (hessian == nullptr) {
    return;
  }
  // A = V'' rhat rhat^T + (V'/r)(I - rhat rhat^T).
  std::array<std::array<double, 3>, 3> block{};
  const double tangent = term.first * inverse;
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      const double identity = (a == b) ? 1.0 : 0.0;
      block[a][b] =
          term.second * rhat[a] * rhat[b] + tangent * (identity - rhat[a] * rhat[b]);
    }
  }
  const std::size_t i = 3 * atomI;
  const std::size_t j = 3 * atomJ;
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      hessian[(i + a) * dimension + (i + b)] += block[a][b];
      hessian[(j + a) * dimension + (j + b)] += block[a][b];
      hessian[(i + a) * dimension + (j + b)] -= block[a][b];
      hessian[(j + a) * dimension + (i + b)] -= block[a][b];
    }
  }
}

/// Morse pair derivatives: V(r) = D (w^2 - 2w), w = exp(-a (r - r_e)).
PairTerm MorsePairTerm(double r, double dissociationEnergy, double rangeParameter,
                       double bondLength) {
  const double w = std::exp(-rangeParameter * (r - bondLength));
  PairTerm term;
  term.first = 2.0 * dissociationEnergy * rangeParameter * w * (1.0 - w);
  term.second = 2.0 * dissociationEnergy * rangeParameter * rangeParameter * w * (2.0 * w - 1.0);
  return term;
}

/// Lennard-Jones pair derivatives, reduced units (epsilon = sigma = 1).
PairTerm LennardJonesPairTerm(double r) {
  const double inverse2 = 1.0 / (r * r);
  const double inverse6 = inverse2 * inverse2 * inverse2;
  const double inverse12 = inverse6 * inverse6;
  // V = 4 (r^-12 - r^-6); V' = -48 r^-13 + 24 r^-7; V'' = 624 r^-14 - 168 r^-8.
  PairTerm term;
  term.first = (-48.0 * inverse12 + 24.0 * inverse6) / r;
  term.second = (624.0 * inverse12 - 168.0 * inverse6) * inverse2;
  return term;
}

/// An equilateral triangle of the given side, in the xy-plane.
std::vector<double> EquilateralGeometry(double bondLength) {
  return {0.0,
          0.0,
          0.0,
          bondLength,
          0.0,
          0.0,
          bondLength / 2.0,
          bondLength * std::sqrt(3.0) / 2.0,
          0.0};
}

/// The three pair indices of a triatomic, in evaluation order.
constexpr std::array<std::array<std::size_t, 2>, 3> kTriatomicPairs = {
    std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{0, 2},
    std::array<std::size_t, 2>{1, 2}};

/// Reads a pair distance and its displacement vector.
struct PairGeometry {
  std::array<double, 3> displacement{};
  double distance = 0.0;
};

PairGeometry PairGeometryAt(std::span<const double> x, std::size_t atomI, std::size_t atomJ) {
  PairGeometry geometry;
  for (std::size_t d = 0; d < 3; ++d) {
    geometry.displacement[d] = x[3 * atomI + d] - x[3 * atomJ + d];
  }
  geometry.distance = std::sqrt(geometry.displacement[0] * geometry.displacement[0] +
                                geometry.displacement[1] * geometry.displacement[1] +
                                geometry.displacement[2] * geometry.displacement[2]);
  return geometry;
}

}  // namespace

// ---------------------------------------------------------------------------
// Rosenbrock
// ---------------------------------------------------------------------------

RosenbrockSurface::RosenbrockSurface(std::size_t pairs) : pairs_(pairs) {
  if (pairs == 0) {
    throw std::invalid_argument("RosenbrockSurface needs at least one pair");
  }
}

std::size_t RosenbrockSurface::Dimension() const noexcept { return 2 * pairs_; }

const char* RosenbrockSurface::Name() const noexcept { return "rosenbrock"; }

std::size_t RosenbrockSurface::PairCount() const noexcept { return pairs_; }

std::vector<double> RosenbrockSurface::MinimumPoint() const {
  return std::vector<double>(Dimension(), 1.0);
}

OraclePoint RosenbrockSurface::Evaluate(std::span<const double> x) const {
  if (x.size() != Dimension()) {
    throw std::invalid_argument("RosenbrockSurface point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(Dimension(), 0.0);
  point.hessian.assign(Dimension() * Dimension(), 0.0);
  for (std::size_t i = 0; i < pairs_; ++i) {
    const std::size_t a = 2 * i;
    const std::size_t b = 2 * i + 1;
    const double xa = x[a];
    const double xb = x[b];
    const double residual = xb - xa * xa;
    point.energy += 100.0 * residual * residual + (1.0 - xa) * (1.0 - xa);
    point.gradient[a] = -400.0 * xa * residual - 2.0 * (1.0 - xa);
    point.gradient[b] = 200.0 * residual;
    point.hessian[a * Dimension() + a] = -400.0 * residual + 800.0 * xa * xa + 2.0;
    point.hessian[a * Dimension() + b] = -400.0 * xa;
    point.hessian[b * Dimension() + a] = -400.0 * xa;
    point.hessian[b * Dimension() + b] = 200.0;
  }
  return point;
}

// ---------------------------------------------------------------------------
// Müller-Brown
// ---------------------------------------------------------------------------

namespace {

// Müller and Brown, Theoret. Chim. Acta 53, 75 (1979).
constexpr std::array<double, 4> kMullerBrownA = {-200.0, -100.0, -170.0, 15.0};
constexpr std::array<double, 4> kMullerBrowna = {-1.0, -1.0, -6.5, 0.7};
constexpr std::array<double, 4> kMullerBrownb = {0.0, 0.0, 11.0, 0.6};
constexpr std::array<double, 4> kMullerBrownc = {-10.0, -10.0, -6.5, 0.7};
constexpr std::array<double, 4> kMullerBrownX = {1.0, 0.0, -0.5, -1.0};
constexpr std::array<double, 4> kMullerBrownY = {0.0, 0.5, 1.5, 1.0};

}  // namespace

std::size_t MullerBrownSurface::Dimension() const noexcept { return 2; }

const char* MullerBrownSurface::Name() const noexcept { return "muller-brown"; }

std::array<double, 2> MullerBrownSurface::GlobalMinimumPoint() noexcept {
  return {-0.5582236, 1.4417258};
}

std::array<double, 2> MullerBrownSurface::SaddlePoint() noexcept {
  return {-0.8220016, 0.6243128};
}

OraclePoint MullerBrownSurface::Evaluate(std::span<const double> x) const {
  if (x.size() != 2) {
    throw std::invalid_argument("MullerBrownSurface point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(2, 0.0);
  point.hessian.assign(4, 0.0);
  const double px = x[0];
  const double py = x[1];
  for (std::size_t k = 0; k < 4; ++k) {
    const double u = px - kMullerBrownX[k];
    const double v = py - kMullerBrownY[k];
    const double exponent =
        kMullerBrowna[k] * u * u + kMullerBrownb[k] * u * v + kMullerBrownc[k] * v * v;
    const double term = kMullerBrownA[k] * std::exp(exponent);
    const double du = 2.0 * kMullerBrowna[k] * u + kMullerBrownb[k] * v;
    const double dv = kMullerBrownb[k] * u + 2.0 * kMullerBrownc[k] * v;
    point.energy += term;
    point.gradient[0] += term * du;
    point.gradient[1] += term * dv;
    point.hessian[0] += term * (du * du + 2.0 * kMullerBrowna[k]);
    point.hessian[1] += term * (du * dv + kMullerBrownb[k]);
    point.hessian[2] += term * (du * dv + kMullerBrownb[k]);
    point.hessian[3] += term * (dv * dv + 2.0 * kMullerBrownc[k]);
  }
  return point;
}

// ---------------------------------------------------------------------------
// Lennard-Jones clusters
// ---------------------------------------------------------------------------

LennardJonesCluster::LennardJonesCluster(std::vector<double> positions)
    : atomCount_(positions.size() / 3), positions_(std::move(positions)) {
  if (positions_.size() < 6 || positions_.size() % 3 != 0) {
    throw std::invalid_argument("LennardJonesCluster needs at least two atoms, 3N coordinates");
  }
}

LennardJonesCluster LennardJonesCluster::Seven() {
  // Pentagonal bipyramid at nearest-neighbour distance a = 2^(1/6): five
  // equatorial atoms on a circle of radius a / (2 sin(pi/5)), two apex atoms
  // at the height that puts them at distance a from every equatorial atom.
  const double a = std::pow(2.0, 1.0 / 6.0);
  const double radius = a / (2.0 * std::sin(std::numbers::pi / 5.0));
  const double height = std::sqrt(a * a - radius * radius);
  std::vector<double> positions;
  positions.reserve(21);
  positions.insert(positions.end(), {0.0, 0.0, -height});
  for (std::size_t k = 0; k < 5; ++k) {
    const double angle = 2.0 * std::numbers::pi * static_cast<double>(k) / 5.0;
    positions.insert(positions.end(),
                     {radius * std::cos(angle), radius * std::sin(angle), 0.0});
  }
  positions.insert(positions.end(), {0.0, 0.0, height});
  return LennardJonesCluster(std::move(positions));
}

LennardJonesCluster LennardJonesCluster::Thirteen() {
  // Icosahedron with a centre atom. The twelve vertices are the cyclic
  // permutations of (0, +-1, +-phi); their edge length is 2, so the scale
  // that puts nearest-neighbour distance at a = 2^(1/6) is a / 2.
  const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
  const double scale = std::pow(2.0, 1.0 / 6.0) / 2.0;
  const double radial = phi * scale;
  std::vector<double> positions;
  positions.reserve(39);
  positions.insert(positions.end(), {0.0, 0.0, 0.0});
  // The twelve vertices are the cyclic permutations of (0, +-1, +-phi):
  // (0, +-1, +-phi), (+-1, +-phi, 0) and (+-phi, 0, +-1).
  for (int s0 = -1; s0 <= 1; s0 += 2) {
    for (int s1 = -1; s1 <= 1; s1 += 2) {
      const double a = static_cast<double>(s0) * scale;
      const double b = static_cast<double>(s1) * radial;
      positions.insert(positions.end(), {0.0, a, b});
      positions.insert(positions.end(), {a, b, 0.0});
      positions.insert(positions.end(), {b, 0.0, a});
    }
  }
  return LennardJonesCluster(std::move(positions));
}

std::size_t LennardJonesCluster::AtomCount() const noexcept { return atomCount_; }

const std::vector<double>& LennardJonesCluster::Positions() const noexcept { return positions_; }

std::size_t LennardJonesCluster::Dimension() const noexcept { return 3 * atomCount_; }

const char* LennardJonesCluster::Name() const noexcept { return "lennard-jones"; }

OraclePoint LennardJonesCluster::Evaluate(std::span<const double> x) const {
  if (x.size() != Dimension()) {
    throw std::invalid_argument("LennardJonesCluster point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(Dimension(), 0.0);
  point.hessian.assign(Dimension() * Dimension(), 0.0);
  for (std::size_t i = 0; i < atomCount_; ++i) {
    for (std::size_t j = i + 1; j < atomCount_; ++j) {
      const PairGeometry geometry = PairGeometryAt(x, i, j);
      if (geometry.distance <= 0.0) {
        throw std::invalid_argument("LennardJonesCluster atoms coincide");
      }
      const PairTerm term = LennardJonesPairTerm(geometry.distance);
      const double inverse6 = std::pow(geometry.distance, -6.0);
      point.energy += 4.0 * (inverse6 * inverse6 - inverse6);
      AddPairDerivatives(point.gradient, point.hessian.data(), Dimension(), i, j, term,
                         geometry.displacement, geometry.distance);
    }
  }
  return point;
}

// ---------------------------------------------------------------------------
// Morse triatomic
// ---------------------------------------------------------------------------

MorseTriatomicSurface::MorseTriatomicSurface(double dissociationEnergy, double rangeParameter,
                                             double bondLength)
    : dissociationEnergy_(dissociationEnergy),
      rangeParameter_(rangeParameter),
      bondLength_(bondLength) {
  if (dissociationEnergy <= 0.0 || rangeParameter <= 0.0 || bondLength <= 0.0) {
    throw std::invalid_argument("MorseTriatomicSurface parameters must be positive");
  }
}

std::size_t MorseTriatomicSurface::Dimension() const noexcept { return 9; }

const char* MorseTriatomicSurface::Name() const noexcept { return "morse-triatomic"; }

std::vector<double> MorseTriatomicSurface::ReferenceGeometry() const {
  return EquilateralGeometry(bondLength_);
}

double MorseTriatomicSurface::MinimumEnergy() const noexcept { return -3.0 * dissociationEnergy_; }

double MorseTriatomicSurface::BondCurvature() const noexcept {
  return 2.0 * dissociationEnergy_ * rangeParameter_ * rangeParameter_;
}

OraclePoint MorseTriatomicSurface::Evaluate(std::span<const double> x) const {
  if (x.size() != 9) {
    throw std::invalid_argument("MorseTriatomicSurface point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(9, 0.0);
  point.hessian.assign(81, 0.0);
  for (const auto& pair : kTriatomicPairs) {
    const PairGeometry geometry = PairGeometryAt(x, pair[0], pair[1]);
    const PairTerm term =
        MorsePairTerm(geometry.distance, dissociationEnergy_, rangeParameter_, bondLength_);
    const double w = std::exp(-rangeParameter_ * (geometry.distance - bondLength_));
    point.energy += dissociationEnergy_ * (w * w - 2.0 * w);
    AddPairDerivatives(point.gradient, point.hessian.data(), 9, pair[0], pair[1], term,
                       geometry.displacement, geometry.distance);
  }
  return point;
}

// ---------------------------------------------------------------------------
// Quadratic saddle
// ---------------------------------------------------------------------------

QuadraticSaddleSurface::QuadraticSaddleSurface(double negativeCurvature,
                                               double positiveCurvature,
                                               double referenceBondLength)
    : negativeCurvature_(negativeCurvature),
      positiveCurvature_(positiveCurvature),
      referenceBondLength_(referenceBondLength) {
  if (negativeCurvature <= 0.0 || positiveCurvature <= 0.0 || referenceBondLength <= 0.0) {
    throw std::invalid_argument("QuadraticSaddleSurface parameters must be positive");
  }
}

std::size_t QuadraticSaddleSurface::Dimension() const noexcept { return 9; }

const char* QuadraticSaddleSurface::Name() const noexcept { return "quadratic-saddle"; }

std::vector<double> QuadraticSaddleSurface::ReferenceGeometry() const {
  return EquilateralGeometry(referenceBondLength_);
}

OraclePoint QuadraticSaddleSurface::Evaluate(std::span<const double> x) const {
  if (x.size() != 9) {
    throw std::invalid_argument("QuadraticSaddleSurface point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(9, 0.0);
  point.hessian.assign(81, 0.0);
  // Pair (0, 1) carries the negative force constant; the other two are
  // positive, so the reference geometry has one negative curvature.
  const std::array<double, 3> curvatures = {-negativeCurvature_, positiveCurvature_,
                                            positiveCurvature_};
  for (std::size_t p = 0; p < kTriatomicPairs.size(); ++p) {
    const PairGeometry geometry = PairGeometryAt(x, kTriatomicPairs[p][0], kTriatomicPairs[p][1]);
    const double offset = geometry.distance - referenceBondLength_;
    PairTerm term;
    term.first = curvatures[p] * offset;
    term.second = curvatures[p];
    point.energy += 0.5 * curvatures[p] * offset * offset;
    AddPairDerivatives(point.gradient, point.hessian.data(), 9, kTriatomicPairs[p][0],
                       kTriatomicPairs[p][1], term, geometry.displacement, geometry.distance);
  }
  return point;
}

// ---------------------------------------------------------------------------
// Separable Morse sum
// ---------------------------------------------------------------------------

namespace {

/// Dot product of two nine-component vectors.
double Dot9(const std::array<double, 9>& left, const std::array<double, 9>& right) {
  double sum = 0.0;
  for (std::size_t i = 0; i < 9; ++i) {
    sum += left[i] * right[i];
  }
  return sum;
}

/// Projects \p vector onto the orthogonal complement of \p basis (which is
/// orthonormal) and normalises; the result must not be zero.
std::array<double, 9> Orthonormalise(std::array<double, 9> vector,
                                     const std::vector<std::array<double, 9>>& basis) {
  for (const auto& axis : basis) {
    const double projection = Dot9(vector, axis);
    for (std::size_t i = 0; i < 9; ++i) {
      vector[i] -= projection * axis[i];
    }
  }
  const double norm = std::sqrt(Dot9(vector, vector));
  if (norm < 1e-10) {
    throw std::invalid_argument("SeparableMorseSurface mode basis is degenerate");
  }
  for (double& component : vector) {
    component /= norm;
  }
  return vector;
}

}  // namespace

SeparableMorseSurface::SeparableMorseSurface(std::array<double, 3> masses,
                                             std::array<double, 9> referenceGeometry,
                                             std::array<double, 3> dissociationEnergies,
                                             std::array<double, 3> rangeParameters)
    : masses_(masses),
      referenceGeometry_(referenceGeometry),
      dissociationEnergies_(dissociationEnergies),
      rangeParameters_(rangeParameters) {
  for (double mass : masses_) {
    if (mass <= 0.0) {
      throw std::invalid_argument("SeparableMorseSurface masses must be positive");
    }
  }
  for (std::size_t k = 0; k < 3; ++k) {
    if (dissociationEnergies_[k] <= 0.0 || rangeParameters_[k] <= 0.0) {
      throw std::invalid_argument("SeparableMorseSurface parameters must be positive");
    }
    harmonicFrequencies_[k] = rangeParameters_[k] * std::sqrt(2.0 * dissociationEnergies_[k]);
    anharmonicities_[k] = 0.5 * rangeParameters_[k] * rangeParameters_[k];
  }

  // Mass-weighted reference geometry: y = sqrt(m) x, componentwise.
  std::array<double, 9> y{};
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      y[3 * i + d] = std::sqrt(masses_[i]) * referenceGeometry_[3 * i + d];
    }
  }

  // Six rigid-body vectors in mass-weighted coordinates: three translations
  // and three rotations about the centre of mass.
  std::array<double, 3> centreOfMass{};
  double totalMass = 0.0;
  for (std::size_t i = 0; i < 3; ++i) {
    totalMass += masses_[i];
    for (std::size_t d = 0; d < 3; ++d) {
      centreOfMass[d] += masses_[i] * referenceGeometry_[3 * i + d];
    }
  }
  for (double& value : centreOfMass) {
    value /= totalMass;
  }
  std::vector<std::array<double, 9>> rigid;
  rigid.reserve(6);
  for (std::size_t d = 0; d < 3; ++d) {
    std::array<double, 9> translation{};
    for (std::size_t i = 0; i < 3; ++i) {
      translation[3 * i + d] = std::sqrt(masses_[i]);
    }
    rigid.push_back(Orthonormalise(translation, {}));
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t u = (axis + 1) % 3;
    const std::size_t v = (axis + 2) % 3;
    std::array<double, 9> rotation{};
    for (std::size_t i = 0; i < 3; ++i) {
      const std::array<double, 3> relative = {
          referenceGeometry_[3 * i + 0] - centreOfMass[0],
          referenceGeometry_[3 * i + 1] - centreOfMass[1],
          referenceGeometry_[3 * i + 2] - centreOfMass[2]};
      // e_axis x relative: component u is -relative[v], component v is
      // relative[u].
      rotation[3 * i + u] = -std::sqrt(masses_[i]) * relative[v];
      rotation[3 * i + v] = std::sqrt(masses_[i]) * relative[u];
    }
    rigid.push_back(Orthonormalise(rotation, rigid));
  }

  // Three internal directions: the bond-length gradients in mass-weighted
  // coordinates, with rigid components projected out and Gram-Schmidt
  // among themselves.
  std::vector<std::array<double, 9>> modes;
  modes.reserve(3);
  for (const auto& pair : kTriatomicPairs) {
    const PairGeometry geometry = PairGeometryAt(referenceGeometry_, pair[0], pair[1]);
    std::array<double, 9> gradient{};
    for (std::size_t d = 0; d < 3; ++d) {
      const double unit = geometry.displacement[d] / geometry.distance;
      gradient[3 * pair[0] + d] = unit / std::sqrt(masses_[pair[0]]);
      gradient[3 * pair[1] + d] = -unit / std::sqrt(masses_[pair[1]]);
    }
    // Project the rigid motions out first (the bond gradients are already
    // invariant to them in exact arithmetic; this removes rounding), then
    // the previous internal modes.
    for (const auto& axis : rigid) {
      const double projection = Dot9(gradient, axis);
      for (std::size_t i = 0; i < 9; ++i) {
        gradient[i] -= projection * axis[i];
      }
    }
    modes.push_back(Orthonormalise(gradient, modes));
  }
  for (std::size_t k = 0; k < 3; ++k) {
    modes_[k] = modes[k];
  }
}

std::size_t SeparableMorseSurface::Dimension() const noexcept { return 9; }

const char* SeparableMorseSurface::Name() const noexcept { return "separable-morse"; }

const std::array<std::array<double, 9>, 3>& SeparableMorseSurface::Modes() const noexcept {
  return modes_;
}

const std::array<double, 3>& SeparableMorseSurface::HarmonicFrequencies() const noexcept {
  return harmonicFrequencies_;
}

const std::array<double, 3>& SeparableMorseSurface::Anharmonicities() const noexcept {
  return anharmonicities_;
}

const std::array<double, 9>& SeparableMorseSurface::ReferenceGeometry() const noexcept {
  return referenceGeometry_;
}

const std::array<double, 3>& SeparableMorseSurface::Masses() const noexcept { return masses_; }

OraclePoint SeparableMorseSurface::Evaluate(std::span<const double> x) const {
  if (x.size() != 9) {
    throw std::invalid_argument("SeparableMorseSurface point has the wrong dimension");
  }
  OraclePoint point;
  point.gradient.assign(9, 0.0);
  point.hessian.assign(81, 0.0);
  // Mode displacements q_k = v_k . (y - y0), with y = sqrt(m) x.
  for (std::size_t k = 0; k < 3; ++k) {
    double q = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t d = 0; d < 3; ++d) {
        q += modes_[k][3 * i + d] * std::sqrt(masses_[i]) *
             (x[3 * i + d] - referenceGeometry_[3 * i + d]);
      }
    }
    const double w = std::exp(-rangeParameters_[k] * q);
    const double first = 2.0 * dissociationEnergies_[k] * rangeParameters_[k] * w * (1.0 - w);
    const double second = 2.0 * dissociationEnergies_[k] * rangeParameters_[k] *
                          rangeParameters_[k] * w * (2.0 * w - 1.0);
    point.energy += dissociationEnergies_[k] * (w * w - 2.0 * w);
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t d = 0; d < 3; ++d) {
        const std::size_t row = 3 * i + d;
        point.gradient[row] += first * modes_[k][row] * std::sqrt(masses_[i]);
        for (std::size_t j = 0; j < 3; ++j) {
          for (std::size_t e = 0; e < 3; ++e) {
            const std::size_t column = 3 * j + e;
            point.hessian[row * 9 + column] +=
                second * modes_[k][row] * modes_[k][column] * std::sqrt(masses_[i] * masses_[j]);
          }
        }
      }
    }
  }
  return point;
}

}  // namespace procrustics::testing
