#include "force_fields.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

namespace procrustics::testing {
namespace {

using Vec3 = std::array<double, 3>;

constexpr double kAngstromToBohr = 1.8897261246257702;
constexpr double kKcalToHartree = 1.0 / 627.509474;

Vec3 Atom(std::span<const double> x, std::size_t i) { return {x[3 * i], x[3 * i + 1], x[3 * i + 2]}; }

Vec3 Subtract(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec3 Add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 Scale(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double Dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 Cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double Norm(const Vec3& a) { return std::sqrt(Dot(a, a)); }
Vec3 Unit(const Vec3& a, double& length) {
  length = Norm(a);
  return Scale(a, 1.0 / length);
}
void AddTo(std::vector<double>& gradient, std::size_t atom, const Vec3& value) {
  gradient[3 * atom] += value[0];
  gradient[3 * atom + 1] += value[1];
  gradient[3 * atom + 2] += value[2];
}

double BondValue(std::span<const double> x, std::size_t i, std::size_t j) {
  return Norm(Subtract(Atom(x, i), Atom(x, j)));
}

void BondDerivative(std::span<const double> x, std::size_t i, std::size_t j, double weight,
                    std::vector<double>& gradient) {
  double length = 0.0;
  const Vec3 unit = Unit(Subtract(Atom(x, i), Atom(x, j)), length);
  AddTo(gradient, i, Scale(unit, weight));
  AddTo(gradient, j, Scale(unit, -weight));
}

double AngleValue(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k) {
  double lu = 0.0;
  double lv = 0.0;
  const Vec3 u = Unit(Subtract(Atom(x, i), Atom(x, j)), lu);
  const Vec3 v = Unit(Subtract(Atom(x, k), Atom(x, j)), lv);
  return std::acos(std::clamp(Dot(u, v), -1.0, 1.0));
}

void AngleDerivative(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k,
                     double weight, std::vector<double>& gradient) {
  double lu = 0.0;
  double lv = 0.0;
  const Vec3 u = Unit(Subtract(Atom(x, i), Atom(x, j)), lu);
  const Vec3 v = Unit(Subtract(Atom(x, k), Atom(x, j)), lv);
  const double cosine = Dot(u, v);
  const double sine = std::sqrt(std::max(1.0 - cosine * cosine, 1e-30));
  const Vec3 du = Scale(Subtract(Scale(u, cosine), v), 1.0 / (lu * sine));
  const Vec3 dv = Scale(Subtract(Scale(v, cosine), u), 1.0 / (lv * sine));
  AddTo(gradient, i, Scale(du, weight));
  AddTo(gradient, k, Scale(dv, weight));
  AddTo(gradient, j, Scale(Add(du, dv), -weight));
}

double DihedralValue(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k,
                     std::size_t l) {
  const Vec3 b0 = Subtract(Atom(x, i), Atom(x, j));
  const Vec3 b1 = Subtract(Atom(x, k), Atom(x, j));
  const Vec3 b2 = Subtract(Atom(x, l), Atom(x, k));
  double length = 0.0;
  const Vec3 b1n = Unit(b1, length);
  const Vec3 v = Subtract(b0, Scale(b1n, Dot(b0, b1n)));
  const Vec3 w = Subtract(b2, Scale(b1n, Dot(b2, b1n)));
  return std::atan2(Dot(Cross(b1n, v), w), Dot(v, w));
}

/// Blondel and Karplus (1996), the torsion derivative.
void DihedralDerivative(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k,
                        std::size_t l, double weight, std::vector<double>& gradient) {
  const Vec3 r1 = Atom(x, i);
  const Vec3 r2 = Atom(x, j);
  const Vec3 r3 = Atom(x, k);
  const Vec3 r4 = Atom(x, l);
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
  const double fg = Dot(f, g) / (a2 * gn);
  const double hg = Dot(h, g) / (b2 * gn);
  const Vec3 d2 = Add(Add(Scale(av, gn / a2), Scale(av, fg)), Scale(bv, -hg));
  const Vec3 d3 = Add(Add(Scale(bv, -gn / b2), Scale(av, -fg)), Scale(bv, hg));
  AddTo(gradient, i, Scale(d1, weight));
  AddTo(gradient, j, Scale(d2, weight));
  AddTo(gradient, k, Scale(d3, weight));
  AddTo(gradient, l, Scale(d4, weight));
}

}  // namespace

ValenceForceField::ValenceForceField(std::vector<int> atomicNumbers,
                                     std::vector<ValenceTerm> terms)
    : atomicNumbers_(std::move(atomicNumbers)), terms_(std::move(terms)) {}

Status ValenceForceField::Evaluate(std::span<const double> coordinates, Request request,
                                   SurfacePoint& point, std::string& message) {
  point = SurfacePoint{};
  message.clear();
  if (request == Request::kNone) {
    message = "the empty request asks for nothing";
    return Status::kInvalidArgument;
  }
  if (coordinates.size() != 3 * atomicNumbers_.size()) {
    message = "the coordinate count does not match the atom count";
    return Status::kInvalidArgument;
  }
  const bool wantGradient = HasRequest(request, Request::kGradient);
  std::vector<double> gradient(coordinates.size(), 0.0);
  double energy = 0.0;
  for (const ValenceTerm& term : terms_) {
    const auto& a = term.atoms;
    const auto& p = term.parameters;
    switch (term.kind) {
      case ValenceTerm::Kind::kBond: {
        const double r = BondValue(coordinates, a[0], a[1]);
        energy += 0.5 * p[0] * (r - p[1]) * (r - p[1]);
        if (wantGradient) {
          BondDerivative(coordinates, a[0], a[1], p[0] * (r - p[1]), gradient);
        }
        break;
      }
      case ValenceTerm::Kind::kMorse: {
        const double r = BondValue(coordinates, a[0], a[1]);
        const double exponential = std::exp(-p[1] * (r - p[2]));
        energy += p[0] * ((1.0 - exponential) * (1.0 - exponential) - 1.0);
        if (wantGradient) {
          BondDerivative(coordinates, a[0], a[1],
                         2.0 * p[0] * (1.0 - exponential) * p[1] * exponential, gradient);
        }
        break;
      }
      case ValenceTerm::Kind::kAngle: {
        const double theta = AngleValue(coordinates, a[0], a[1], a[2]);
        energy += 0.5 * p[0] * (theta - p[1]) * (theta - p[1]);
        if (wantGradient) {
          AngleDerivative(coordinates, a[0], a[1], a[2], p[0] * (theta - p[1]), gradient);
        }
        break;
      }
      case ValenceTerm::Kind::kTorsion: {
        const double phi = DihedralValue(coordinates, a[0], a[1], a[2], a[3]);
        energy += p[0] * (1.0 - std::cos(p[1] * (phi - p[2])));
        if (wantGradient) {
          DihedralDerivative(coordinates, a[0], a[1], a[2], a[3],
                             p[0] * p[1] * std::sin(p[1] * (phi - p[2])), gradient);
        }
        break;
      }
      case ValenceTerm::Kind::kBondAngle: {
        const double r = BondValue(coordinates, a[0], a[1]);
        const double theta = AngleValue(coordinates, a[1], a[0], a[2]);
        energy += p[0] * (r - p[1]) * (theta - p[2]);
        if (wantGradient) {
          BondDerivative(coordinates, a[0], a[1], p[0] * (theta - p[2]), gradient);
          AngleDerivative(coordinates, a[1], a[0], a[2], p[0] * (r - p[1]), gradient);
        }
        break;
      }
    }
  }
  point.energy = energy;
  point.converged = true;
  point.fulfilled = Request::kEnergy;
  if (wantGradient) {
    point.gradient = std::move(gradient);
    point.fulfilled = point.fulfilled | Request::kGradient;
  }
  return Status::kOk;
}

ValenceForceField WaterForceField(bool coupled) {
  const double theta0 = 104.5 * std::numbers::pi / 180.0;
  std::vector<ValenceTerm> terms = {
      {ValenceTerm::Kind::kBond, {0, 1}, {0.5, 1.81}},
      {ValenceTerm::Kind::kBond, {0, 2}, {0.5, 1.81}},
      {ValenceTerm::Kind::kAngle, {1, 0, 2}, {0.16, theta0}},
  };
  if (coupled) {
    terms.push_back({ValenceTerm::Kind::kBondAngle, {0, 1, 2}, {0.05, 1.81, theta0}});
    terms.push_back({ValenceTerm::Kind::kBondAngle, {0, 2, 1}, {0.05, 1.81, theta0}});
  }
  return ValenceForceField({8, 1, 1}, std::move(terms));
}

std::vector<double> WaterStart() {
  const std::array<double, 9> angstrom = {0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45};
  std::vector<double> coordinates(angstrom.size());
  for (std::size_t i = 0; i < angstrom.size(); ++i) {
    coordinates[i] = angstrom[i] * kAngstromToBohr;
  }
  return coordinates;
}

ValenceForceField BenzeneForceField(double c0h6RangeScale) {
  constexpr double kTwoPiOverThree = 2.0 * std::numbers::pi / 3.0;
  std::vector<ValenceTerm> terms;
  for (std::size_t k = 0; k < 6; ++k) {
    terms.push_back({ValenceTerm::Kind::kMorse, {k, (k + 1) % 6}, {0.18, 1.9, 2.64}});
    const double range = k == 0 ? 1.8 * c0h6RangeScale : 1.8;
    terms.push_back({ValenceTerm::Kind::kMorse, {k, 6 + k}, {0.16, range, 2.05}});
  }
  for (std::size_t k = 0; k < 6; ++k) {
    const std::size_t a = (k + 5) % 6;
    const std::size_t b = k;
    const std::size_t c = (k + 1) % 6;
    terms.push_back({ValenceTerm::Kind::kAngle, {a, b, c}, {0.25, kTwoPiOverThree}});
    terms.push_back({ValenceTerm::Kind::kAngle, {a, b, 6 + k}, {0.12, kTwoPiOverThree}});
    terms.push_back({ValenceTerm::Kind::kAngle, {c, b, 6 + k}, {0.12, kTwoPiOverThree}});
  }
  for (std::size_t k = 0; k < 6; ++k) {
    const std::size_t a = (k + 5) % 6;
    const std::size_t b = k;
    const std::size_t c = (k + 1) % 6;
    const std::size_t d = (k + 2) % 6;
    terms.push_back({ValenceTerm::Kind::kTorsion, {a, b, c, d}, {0.010, 2.0, 0.0}});
    terms.push_back({ValenceTerm::Kind::kTorsion, {6 + k, b, c, 6 + c}, {0.004, 2.0, 0.0}});
    terms.push_back({ValenceTerm::Kind::kTorsion, {a, b, c, 6 + c}, {0.006, 2.0, 0.0}});
    terms.push_back({ValenceTerm::Kind::kTorsion, {d, c, b, 6 + b}, {0.006, 2.0, 0.0}});
  }
  const std::vector<double> exact = BenzeneExact();
  std::vector<bool> bonded(144, false);
  for (const ValenceTerm& term : terms) {
    if (term.kind == ValenceTerm::Kind::kMorse) {
      const std::size_t i = std::min(term.atoms[0], term.atoms[1]);
      const std::size_t j = std::max(term.atoms[0], term.atoms[1]);
      bonded[i * 12 + j] = true;
    }
  }
  for (std::size_t i = 0; i < 12; ++i) {
    for (std::size_t j = i + 1; j < 12; ++j) {
      if (bonded[i * 12 + j]) {
        continue;
      }
      const Vec3 difference = Subtract(Atom(exact, i), Atom(exact, j));
      terms.push_back({ValenceTerm::Kind::kBond, {i, j}, {0.02, Norm(difference)}});
    }
  }
  return ValenceForceField({6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1}, std::move(terms));
}

std::vector<double> BenzeneExact() {
  std::vector<double> x(36, 0.0);
  for (std::size_t k = 0; k < 6; ++k) {
    const double t = std::numbers::pi / 3.0 * static_cast<double>(k);
    x[3 * k] = 2.64 * std::cos(t);
    x[3 * k + 1] = 2.64 * std::sin(t);
    x[3 * (6 + k)] = (2.64 + 2.05) * std::cos(t);
    x[3 * (6 + k) + 1] = (2.64 + 2.05) * std::sin(t);
  }
  return x;
}

std::vector<double> BenzeneStart() {
  const std::vector<double> exact = BenzeneExact();
  const double carbonScale = 1.42 / (2.64 / kAngstromToBohr);
  std::vector<double> x(36, 0.0);
  for (std::size_t i = 0; i < 18; ++i) {
    x[i] = exact[i] * carbonScale;
  }
  for (std::size_t k = 0; k < 6; ++k) {
    for (std::size_t d = 0; d < 3; ++d) {
      x[3 * (6 + k) + d] = x[3 * k + d] * (2.50 / 1.42);
    }
  }
  x[2] += 0.05 * kAngstromToBohr;
  x[21] += 0.04 * kAngstromToBohr;
  return x;
}

SpcFwCluster::SpcFwCluster(std::size_t molecules) : molecules_(molecules) {}

Status SpcFwCluster::Evaluate(std::span<const double> coordinates, Request request,
                              SurfacePoint& point, std::string& message) {
  point = SurfacePoint{};
  message.clear();
  if (request == Request::kNone) {
    message = "the empty request asks for nothing";
    return Status::kInvalidArgument;
  }
  const std::size_t atoms = 3 * molecules_;
  if (coordinates.size() != 3 * atoms) {
    message = "the coordinate count does not match the molecule count";
    return Status::kInvalidArgument;
  }
  // Wu, Tepper and Voth, JCP 124, 024503 (2006).
  const double kb = 1059.162 * kKcalToHartree / (kAngstromToBohr * kAngstromToBohr);
  const double r0 = 1.012 * kAngstromToBohr;
  const double ka = 75.90 * kKcalToHartree;
  const double theta0 = 113.24 * std::numbers::pi / 180.0;
  constexpr double kChargeO = -0.82;
  constexpr double kChargeH = 0.41;
  const double sigma = 3.165492 * kAngstromToBohr;
  const double epsilon = 0.1554253 * kKcalToHartree;
  std::vector<double> charges(atoms);
  for (std::size_t a = 0; a < atoms; ++a) {
    charges[a] = a % 3 == 0 ? kChargeO : kChargeH;
  }
  const bool wantGradient = HasRequest(request, Request::kGradient);
  std::vector<double> gradient(coordinates.size(), 0.0);
  double energy = 0.0;
  for (std::size_t m = 0; m < molecules_; ++m) {
    const std::size_t o = 3 * m;
    const std::size_t h1 = o + 1;
    const std::size_t h2 = o + 2;
    for (const std::size_t h : {h1, h2}) {
      const Vec3 v = Subtract(Atom(coordinates, h), Atom(coordinates, o));
      const double r = Norm(v);
      energy += 0.5 * kb * (r - r0) * (r - r0);
      if (wantGradient) {
        const Vec3 f = Scale(v, kb * (r - r0) / r);
        AddTo(gradient, h, f);
        AddTo(gradient, o, Scale(f, -1.0));
      }
    }
    const double theta = AngleValue(coordinates, h1, o, h2);
    energy += 0.5 * ka * (theta - theta0) * (theta - theta0);
    if (wantGradient) {
      AngleDerivative(coordinates, h1, o, h2, ka * (theta - theta0), gradient);
    }
  }
  for (std::size_t i = 0; i < atoms; ++i) {
    for (std::size_t j = i + 1; j < atoms; ++j) {
      if (i / 3 == j / 3) {
        continue;
      }
      const Vec3 v = Subtract(Atom(coordinates, i), Atom(coordinates, j));
      const double r = Norm(v);
      const double qq = charges[i] * charges[j];
      energy += qq / r;
      Vec3 f = Scale(v, -qq / (r * r * r));
      if (i % 3 == 0 && j % 3 == 0) {
        const double sr6 = std::pow(sigma / r, 6);
        energy += 4.0 * epsilon * (sr6 * sr6 - sr6);
        f = Add(f, Scale(v, 4.0 * epsilon * (-12.0 * sr6 * sr6 + 6.0 * sr6) / (r * r)));
      }
      if (wantGradient) {
        AddTo(gradient, i, f);
        AddTo(gradient, j, Scale(f, -1.0));
      }
    }
  }
  point.energy = energy;
  point.converged = true;
  point.fulfilled = Request::kEnergy;
  if (wantGradient) {
    point.gradient = std::move(gradient);
    point.fulfilled = point.fulfilled | Request::kGradient;
  }
  return Status::kOk;
}

std::vector<double> SpcFwStart(std::size_t molecules, unsigned seed) {
  std::mt19937 generator(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<Vec3> centres(molecules);
  if (molecules <= 6) {
    const double radius =
        molecules > 1 ? 2.8 / (2.0 * std::sin(std::numbers::pi / static_cast<double>(molecules)))
                      : 0.0;
    for (std::size_t k = 0; k < molecules; ++k) {
      const double angle = 2.0 * std::numbers::pi * static_cast<double>(k) /
                           static_cast<double>(molecules);
      centres[k] = {radius * std::cos(angle), radius * std::sin(angle),
                    0.3 * (k % 2 == 0 ? 1.0 : -1.0)};
    }
  } else {
    std::size_t side = 1;
    while (side * side * side < molecules) {
      ++side;
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < side && next < molecules; ++i) {
      for (std::size_t j = 0; j < side && next < molecules; ++j) {
        for (std::size_t k = 0; k < side && next < molecules; ++k) {
          centres[next++] = {2.9 * static_cast<double>(i), 2.9 * static_cast<double>(j),
                             2.9 * static_cast<double>(k)};
        }
      }
    }
  }
  const double hAngle = 105.0 * std::numbers::pi / 180.0;
  std::vector<double> out(9 * molecules, 0.0);
  for (std::size_t m = 0; m < molecules; ++m) {
    // A uniform random rotation from a random unit quaternion.
    double q[4];
    double norm = 0.0;
    for (double& value : q) {
      value = normal(generator);
      norm += value * value;
    }
    norm = std::sqrt(norm);
    for (double& value : q) {
      value /= norm;
    }
    const double w = q[0];
    const double qx = q[1];
    const double qy = q[2];
    const double qz = q[3];
    const double r[3][3] = {
        {w * w + qx * qx - qy * qy - qz * qz, 2.0 * (qx * qy - w * qz), 2.0 * (qx * qz + w * qy)},
        {2.0 * (qx * qy + w * qz), w * w - qx * qx + qy * qy - qz * qz, 2.0 * (qy * qz - w * qx)},
        {2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx), w * w - qx * qx - qy * qy + qz * qz}};
    const Vec3 h1 = {r[0][0] * 0.96, r[1][0] * 0.96, r[2][0] * 0.96};
    const Vec3 local2 = {0.96 * std::cos(hAngle), 0.96 * std::sin(hAngle), 0.0};
    const Vec3 h2 = {r[0][0] * local2[0] + r[0][1] * local2[1],
                     r[1][0] * local2[0] + r[1][1] * local2[1],
                     r[2][0] * local2[0] + r[2][1] * local2[1]};
    const Vec3 atoms[3] = {centres[m], Add(centres[m], h1), Add(centres[m], h2)};
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t d = 0; d < 3; ++d) {
        out[3 * (3 * m + a) + d] = atoms[a][d] * kAngstromToBohr;
      }
    }
  }
  return out;
}

ValenceForceField ChainForceField() {
  const double theta0 = 100.0 * std::numbers::pi / 180.0;
  const double phi0 = 110.0 * std::numbers::pi / 180.0;
  std::vector<ValenceTerm> terms = {
      {ValenceTerm::Kind::kBond, {0, 1}, {0.5, 1.82}},
      {ValenceTerm::Kind::kBond, {1, 2}, {0.4, 2.74}},
      {ValenceTerm::Kind::kBond, {2, 3}, {0.5, 1.82}},
      {ValenceTerm::Kind::kAngle, {0, 1, 2}, {0.15, theta0}},
      {ValenceTerm::Kind::kAngle, {1, 2, 3}, {0.15, theta0}},
      {ValenceTerm::Kind::kTorsion, {0, 1, 2, 3}, {0.01, 1.0, phi0}},
  };
  return ValenceForceField({1, 8, 8, 1}, std::move(terms));
}

std::vector<double> ChainStart() {
  const std::array<double, 12> angstrom = {0.95, 0.0,  -0.3, 0.0,  0.0,  0.0,
                                           0.0,  0.0,  1.45, -0.80, 0.55, 1.75};
  std::vector<double> coordinates(angstrom.size());
  for (std::size_t i = 0; i < angstrom.size(); ++i) {
    coordinates[i] = angstrom[i] * kAngstromToBohr;
  }
  return coordinates;
}

}  // namespace procrustics::testing
