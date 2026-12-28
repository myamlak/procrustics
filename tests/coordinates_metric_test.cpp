// The metric algebra gates: both routes agree on real and synthetic spectra,
// the delocalised basis is orthonormal, the back-transformation agrees with
// the reference loop, the cache respects the reference generation, and the
// timing record is emitted.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "force_fields.hpp"
#include "model_surfaces.hpp"
#include "procrustics/coordinates.hpp"
#include "procrustics/optimizer.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {
namespace {

constexpr double kAngstromToBohr = 1.8897261246257702;

std::vector<double> Bohr(std::initializer_list<double> angstrom) {
  std::vector<double> coordinates;
  coordinates.reserve(angstrom.size());
  for (double value : angstrom) {
    coordinates.push_back(value * kAngstromToBohr);
  }
  return coordinates;
}

std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

struct MoleculeFixture {
  std::string name;
  std::vector<int> atomicNumbers;
  std::vector<double> coordinates;
};

std::vector<double> BenzeneCoordinates() {
  std::vector<double> coordinates;
  for (int k = 0; k < 6; ++k) {
    const double angle = std::numbers::pi / 3.0 * static_cast<double>(k);
    coordinates.insert(coordinates.end(),
                       {1.42 * std::cos(angle), 1.42 * std::sin(angle), 0.0});
  }
  for (int k = 0; k < 6; ++k) {
    const double angle = std::numbers::pi / 3.0 * static_cast<double>(k);
    coordinates.insert(coordinates.end(),
                       {2.50 * std::cos(angle), 2.50 * std::sin(angle), 0.0});
  }
  coordinates[2] += 0.05;
  coordinates[6 * 3 + 0] += 0.04;
  for (double& value : coordinates) {
    value *= kAngstromToBohr;
  }
  return coordinates;
}

std::vector<MoleculeFixture> MoleculeFixtures() {
  std::vector<MoleculeFixture> fixtures;
  fixtures.push_back({"water", {8, 1, 1},
                      Bohr({0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45})});
  fixtures.push_back({"benzene", std::vector<int>(6, 6), BenzeneCoordinates()});
  fixtures.back().atomicNumbers.insert(fixtures.back().atomicNumbers.end(), 6, 1);
  fixtures.push_back(
      {"hcn", {1, 6, 7}, Bohr({0.0, 0.05, -1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16})});
  fixtures.push_back({"h2o2",
                      {8, 8, 1, 1},
                      Bohr({0.0, 0.0, 0.0, 0.0, 0.0, 1.45, 0.95, 0.0, -0.3, -0.95, 0.0017, 1.75})});
  fixtures.push_back({"water dimer",
                      {8, 1, 1, 8, 1, 1},
                      Bohr({-1.45, 0.0, 0.10, -0.50, 0.0, -0.05, -1.80, 0.0, -0.80, 1.50, 0.0,
                            0.0, 1.85, 0.76, 0.48, 1.85, -0.76, 0.48})});
  fixtures.push_back({"h2+h2o",
                      {1, 1, 8, 1, 1},
                      Bohr({-4.0, 0.0, 0.0, -3.26, 0.0, 0.0, 0.0, 0.0, 0.0, 0.757, 0.586, 0.0,
                            -0.757, 0.586, 0.0})});
  fixtures.push_back({"ar+h2o",
                      {18, 8, 1, 1},
                      Bohr({0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.757, 0.586, 0.0, -0.757, 0.586, 0.0})});
  return fixtures;
}

std::vector<int> ClusterAtomicNumbers(std::size_t atoms) {
  return std::vector<int>(atoms, 6);
}

/// The bond list of a cluster start: every pair within 1.3 sigma of the pair
/// minimum, the LJ gate's connectivity rule.
std::vector<std::array<std::uint32_t, 2>> ClusterBonds(std::span<const double> positions,
                                                        std::size_t atoms) {
  const double cutoff = 1.3 * std::pow(2.0, 1.0 / 6.0);
  std::vector<std::array<std::uint32_t, 2>> bonds;
  for (std::size_t i = 0; i < atoms; ++i) {
    for (std::size_t j = i + 1; j < atoms; ++j) {
      double squared = 0.0;
      for (std::size_t d = 0; d < 3; ++d) {
        const double difference = positions[3 * i + d] - positions[3 * j + d];
        squared += difference * difference;
      }
      if (std::sqrt(squared) < cutoff) {
        bonds.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
      }
    }
  }
  return bonds;
}

struct MetricFixture {
  std::string name;
  InternalCoordinates internals;
  std::vector<double> coordinates;
};

std::vector<MetricFixture> BuildMetricFixtures() {
  std::vector<MetricFixture> fixtures;
  for (const MoleculeFixture& molecule : MoleculeFixtures()) {
    for (const bool tric : {false, true}) {
      CoordinateOptions options;
      options.tric = tric;
      InternalCoordinates internals;
      std::string message;
      const Status status =
          InternalCoordinates::Create(molecule.atomicNumbers, molecule.coordinates, options,
                                      internals, message);
      EXPECT_EQ(status, Status::kOk) << molecule.name << ": " << message;
      fixtures.push_back({molecule.name + (tric ? " tric" : " redundant"), std::move(internals),
                          molecule.coordinates});
    }
  }
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
    const std::vector<std::array<std::uint32_t, 2>> bonds =
        ClusterBonds(cluster.Positions(), cluster.AtomCount());
    for (const bool tric : {false, true}) {
      CoordinateOptions options;
      options.tric = tric;
      options.bonds = bonds;
      InternalCoordinates internals;
      std::string message;
      const Status status = InternalCoordinates::Create(
          std::span<const int>(), cluster.Positions(), options, internals, message);
      EXPECT_EQ(status, Status::kOk) << "lj7: " << message;
      fixtures.push_back({"lj7" + std::string(tric ? " tric" : " redundant"), std::move(internals),
                          cluster.Positions()});
    }
  }
  {
    const std::vector<double> coordinates = testing::SpcFwStart(6, 6);
    std::vector<int> atomicNumbers;
    for (int m = 0; m < 6; ++m) {
      atomicNumbers.push_back(8);
      atomicNumbers.push_back(1);
      atomicNumbers.push_back(1);
    }
    for (const bool tric : {false, true}) {
      CoordinateOptions options;
      options.tric = tric;
      InternalCoordinates internals;
      std::string message;
      const Status status =
          InternalCoordinates::Create(atomicNumbers, coordinates, options, internals, message);
      EXPECT_EQ(status, Status::kOk) << "h2o6: " << message;
      fixtures.push_back({"(h2o)6" + std::string(tric ? " tric" : " redundant"),
                          std::move(internals), coordinates});
    }
  }
  return fixtures;
}

InternalMetric MetricFor(const InternalCoordinates& internals, std::span<const double> coordinates,
                         MetricRoute route, const std::string& name) {
  InternalMetric metric;
  std::string message;
  const Status status = internals.Metric(coordinates, metric, message, route);
  EXPECT_EQ(status, Status::kOk) << name << ": " << message;
  return metric;
}

double OrthogonalityDefect(const InternalMetric& metric) {
  const std::size_t active = metric.activeCount;
  const std::size_t n = active == 0 ? 0 : metric.delocalised.size() / active;
  double worst = 0.0;
  for (std::size_t k = 0; k < active; ++k) {
    for (std::size_t l = 0; l < active; ++l) {
      double sum = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        sum += metric.delocalised[i * active + k] * metric.delocalised[i * active + l];
      }
      worst = std::max(worst, std::abs(sum - (k == l ? 1.0 : 0.0)));
    }
  }
  return worst;
}

double ProjectorDifference(const InternalMetric& left, const InternalMetric& right) {
  const std::size_t a = left.activeCount;
  const std::size_t b = right.activeCount;
  if (a != b) {
    return std::numeric_limits<double>::infinity();
  }
  const std::size_t n = a == 0 ? 0 : left.delocalised.size() / a;
  const double* u = left.delocalised.data();
  const double* v = right.delocalised.data();
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double* ui = u + i * a;
    const double* vi = v + i * a;
    for (std::size_t j = i; j < n; ++j) {
      const double* uj = u + j * a;
      const double* vj = v + j * a;
      double leftEntry = 0.0;
      double rightEntry = 0.0;
      for (std::size_t c = 0; c < a; ++c) {
        leftEntry += ui[c] * uj[c];
        rightEntry += vi[c] * vj[c];
      }
      worst = std::max(worst, std::abs(leftEntry - rightEntry));
    }
  }
  return worst;
}

double RelativeDifference(std::span<const double> left, std::span<const double> right) {
  double scale = 1.0;
  for (double value : left) {
    scale = std::max(scale, std::abs(value));
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    worst = std::max(worst, std::abs(left[i] - right[i]));
  }
  return worst / scale;
}

std::vector<double> ApplyWilsonB(const InternalMetric& metric, std::span<const double> vector,
                                 std::size_t dimension) {
  const std::size_t n = metric.wilsonB.size() / dimension;
  std::vector<double> result(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    double sum = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
      sum += metric.wilsonB[r * dimension + d] * vector[d];
    }
    result[r] = sum;
  }
  return result;
}

std::vector<double> ContractWithStoredBasis(const InternalMetric& metric,
                                            std::span<const double> internal) {
  const std::size_t active = metric.activeCount;
  std::vector<double> result(active, 0.0);
  if (active == 0) {
    return result;
  }
  const std::size_t n = metric.delocalised.size() / active;
  for (std::size_t k = 0; k < active; ++k) {
    double sum = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      sum += metric.delocalised[r * active + k] * internal[r];
    }
    result[k] = sum;
  }
  return result;
}

/// The raw C-route reconstruction Lambda^-1/2 V^T g_x; it agrees with the
/// stored basis only to the raw orthogonality defect and is not the gradient
/// the step basis uses.
std::vector<double> RawDelocalisedGradient(const InternalMetric& metric,
                                           std::span<const double> cartesian) {
  const std::size_t active = metric.activeCount;
  std::vector<double> result(active, 0.0);
  if (active == 0) {
    return result;
  }
  const std::size_t dimension = metric.cartesianBasis.size() / active;
  for (std::size_t k = 0; k < active; ++k) {
    double sum = 0.0;
    for (std::size_t d = 0; d < dimension; ++d) {
      sum += metric.cartesianBasis[d * active + k] * cartesian[d];
    }
    result[k] = sum / std::sqrt(metric.eigenvalues[k]);
  }
  return result;
}

std::vector<double> ReconstructPrimitiveGradient(const InternalMetric& metric,
                                                  std::span<const double> delocalised) {
  const std::size_t active = metric.activeCount;
  if (active == 0) {
    return {};
  }
  const std::size_t n = metric.delocalised.size() / active;
  std::vector<double> result(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    double sum = 0.0;
    for (std::size_t k = 0; k < active; ++k) {
      sum += metric.delocalised[r * active + k] * delocalised[k];
    }
    result[r] = sum;
  }
  return result;
}

/// The largest distance between x and ref after the best proper rotation
/// (Horn's quaternion: the top eigenvector of the 4x4 matrix built from the
/// correlation S = sum_i x_i ref_i^T). The back-transformation leaves the
/// rigid-body frame free, so geometry comparisons align first.
double KabschDistance(std::span<const double> x, std::span<const double> ref) {
  const std::size_t n = x.size() / 3;
  std::array<double, 3> xc{0.0, 0.0, 0.0};
  std::array<double, 3> rc{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      xc[d] += x[3 * i + d] / static_cast<double>(n);
      rc[d] += ref[3 * i + d] / static_cast<double>(n);
    }
  }
  double s[3][3] = {};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        s[a][b] += (x[3 * i + a] - xc[a]) * (ref[3 * i + b] - rc[b]);
      }
    }
  }
  std::vector<double> matrix = {
      s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0],
      s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2],
      s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1],
      s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]};
  std::vector<double> values;
  std::vector<double> vectors;
  EXPECT_TRUE(internal::SymmetricEigen(matrix, 4, values, vectors));
  const double w = vectors[3];
  const double qx = vectors[4 + 3];
  const double qy = vectors[8 + 3];
  const double qz = vectors[12 + 3];
  const double r[3][3] = {
      {w * w + qx * qx - qy * qy - qz * qz, 2.0 * (qx * qy - w * qz), 2.0 * (qx * qz + w * qy)},
      {2.0 * (qx * qy + w * qz), w * w - qx * qx + qy * qy - qz * qz, 2.0 * (qy * qz - w * qx)},
      {2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx), w * w - qx * qx - qy * qy + qz * qz}};
  double largest = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    std::array<double, 3> rotated{};
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        rotated[a] += r[a][b] * (x[3 * i + b] - xc[b]);
      }
    }
    for (std::size_t a = 0; a < 3; ++a) {
      largest = std::max(largest, std::abs(rotated[a] - (ref[3 * i + a] - rc[a])));
    }
  }
  return largest;
}

TEST(MetricRoutes, AgreeOnTheRealFixtures) {
  const std::vector<MetricFixture> fixtures = BuildMetricFixtures();
  std::mt19937 generator(20261218U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const MetricFixture& fixture : fixtures) {
    const std::size_t dimension = fixture.coordinates.size();
    const std::size_t n = fixture.internals.PrimitiveCount();
    const InternalMetric gRoute = MetricFor(fixture.internals, fixture.coordinates,
                                            MetricRoute::kG, fixture.name + " G");
    const InternalMetric cRoute = MetricFor(fixture.internals, fixture.coordinates,
                                            MetricRoute::kC, fixture.name + " C");
    EXPECT_EQ(gRoute.route, MetricRoute::kG) << fixture.name;
    EXPECT_EQ(cRoute.route, MetricRoute::kC) << fixture.name;
    EXPECT_EQ(gRoute.activeCount, cRoute.activeCount) << fixture.name;
    EXPECT_EQ(gRoute.nearCut, cRoute.nearCut) << fixture.name;

    const double projector = ProjectorDifference(gRoute, cRoute);
    EXPECT_LE(projector, 1e-10) << fixture.name << ": projector difference " << projector;

    std::vector<double> r(n, 0.0);
    for (double& value : r) {
      value = uniform(generator);
    }
    std::vector<double> cartesian(dimension, 0.0);
    for (double& value : cartesian) {
      value = uniform(generator);
    }
    const std::vector<double> bg = ApplyWilsonB(gRoute, cartesian, dimension);
    const std::vector<double> gr = fixture.internals.ApplyGeneralisedInverse(gRoute, r);
    const std::vector<double> cr = fixture.internals.ApplyGeneralisedInverse(cRoute, r);
    const std::vector<double> gbg = fixture.internals.ApplyGeneralisedInverse(gRoute, bg);
    const std::vector<double> cbg = fixture.internals.ApplyGeneralisedInverse(cRoute, bg);
    EXPECT_LE(RelativeDifference(gr, cr), 1e-9) << fixture.name << ": G^- r";
    EXPECT_LE(RelativeDifference(gbg, cbg), 1e-9) << fixture.name << ": G^- B g";

    const double orthogonalityG = OrthogonalityDefect(gRoute);
    const double orthogonalityC = OrthogonalityDefect(cRoute);
    EXPECT_LE(orthogonalityG, 1e-12) << fixture.name << ": G route U^T U";
    EXPECT_LE(orthogonalityC, 1e-12) << fixture.name << ": C route U^T U";
  }
}

TEST(MetricRoutes, ComputeMetricRefusesInvalidInput) {
  std::string message;
  InternalMetric metric;
  const std::vector<double> wrongSize = {1.0, 2.0, 3.0, 4.0};
  EXPECT_EQ(ComputeMetric(wrongSize, 3, metric, message), Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> nonFinite = {1.0, nan, 0.0, 1.0};
  EXPECT_EQ(ComputeMetric(nonFinite, 2, metric, message), Status::kInvalidArgument);
  const std::vector<double> empty;
  EXPECT_EQ(ComputeMetric(empty, 0, metric, message), Status::kInvalidArgument);
  EXPECT_EQ(ComputeMetric(empty, 2, metric, message), Status::kOk);
  EXPECT_EQ(metric.route, MetricRoute::kG);
  EXPECT_EQ(metric.activeCount, 0U);
}

TEST(MetricRoutes, FollowThePrimitiveCount) {
  for (const MoleculeFixture& molecule : MoleculeFixtures()) {
    if (molecule.name != "water" && molecule.name != "benzene") {
      continue;
    }
    for (const bool tric : {false, true}) {
      CoordinateOptions options;
      options.tric = tric;
      InternalCoordinates internals;
      std::string message;
      ASSERT_EQ(InternalCoordinates::Create(molecule.atomicNumbers, molecule.coordinates,
                                            options, internals, message),
                Status::kOk)
          << message;
      InternalMetric metric;
      ASSERT_EQ(internals.Metric(molecule.coordinates, metric, message), Status::kOk) << message;
      const bool cRoute = internals.PrimitiveCount() > molecule.coordinates.size();
      EXPECT_EQ(metric.route, cRoute ? MetricRoute::kC : MetricRoute::kG)
          << molecule.name << (tric ? " tric" : " redundant") << ": n "
          << internals.PrimitiveCount() << " m " << molecule.coordinates.size();
    }
  }
}

TEST(MetricRoutes, BackTransformationAgreesBetweenRoutes) {
  std::mt19937 generator(20261213U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const MoleculeFixture& fixture : MoleculeFixtures()) {
    if (fixture.name == "h2+h2o" || fixture.name == "ar+h2o") {
      continue;
    }
    CoordinateOptions options;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(fixture.atomicNumbers, fixture.coordinates, options,
                                          internals, message),
              Status::kOk)
        << fixture.name << ": " << message;
    const std::size_t n = internals.PrimitiveCount();
    const InternalMetric startG =
        MetricFor(internals, fixture.coordinates, MetricRoute::kG, fixture.name + " G");
    const InternalMetric startC =
        MetricFor(internals, fixture.coordinates, MetricRoute::kC, fixture.name + " C");
    for (int trial = 0; trial < 20; ++trial) {
      std::vector<double> step(n, 0.0);
      double norm = 0.0;
      for (double& value : step) {
        value = uniform(generator);
        norm += value * value;
      }
      norm = std::sqrt(norm);
      for (double& value : step) {
        value *= 0.1 / norm;
      }
      BackTransformReport reportG;
      BackTransformReport reportC;
      std::vector<double> outG;
      std::vector<double> outC;
      InternalMetric outMetricG;
      InternalMetric outMetricC;
      std::string textG;
      std::string textC;
      ASSERT_EQ(internals.BackTransform(fixture.coordinates, step, startG, reportG, outG,
                                        outMetricG, textG),
                Status::kOk)
          << fixture.name << ": " << textG;
      ASSERT_EQ(internals.BackTransform(fixture.coordinates, step, startC, reportC, outC,
                                        outMetricC, textC),
                Status::kOk)
          << fixture.name << ": " << textC;
      EXPECT_FALSE(reportG.fellBackToFirstOrder) << fixture.name << " trial " << trial;
      EXPECT_FALSE(reportC.fellBackToFirstOrder) << fixture.name << " trial " << trial;
      EXPECT_LE(reportG.projectedResidual, 1e-10) << fixture.name << " trial " << trial;
      EXPECT_LE(reportC.projectedResidual, 1e-10) << fixture.name << " trial " << trial;
      double difference = 0.0;
      for (std::size_t i = 0; i < outG.size(); ++i) {
        difference = std::max(difference, std::abs(outG[i] - outC[i]));
      }
      EXPECT_LE(difference, 1e-9)
          << fixture.name << " trial " << trial << ": geometry difference " << difference;
      EXPECT_EQ(outMetricG.route == MetricRoute::kAuto, false);
      EXPECT_EQ(outMetricC.route == MetricRoute::kAuto, false);
    }
  }
}

struct OldBackTransformResult {
  bool accepted = false;
  bool fellBack = false;
  std::size_t metrics = 0;
  double projectedResidual = 0.0;
  double rawResidual = 0.0;
  std::vector<double> coordinates;
};

/// The v0.8.0 back-transformation loop: a fresh metric at every iterate, built
/// on the G route, with the projected residual checked at the next iterate.
OldBackTransformResult OldBackTransform(const InternalCoordinates& internals,
                                        std::span<const double> coordinates,
                                        std::span<const double> internalStep,
                                        std::string& message) {
  OldBackTransformResult result;
  const std::size_t n = internals.PrimitiveCount();
  const std::size_t dimension = coordinates.size();
  std::vector<double> current(coordinates.begin(), coordinates.end());
  if (n == 0) {
    result.accepted = true;
    result.coordinates = std::move(current);
    return result;
  }
  const std::vector<double> start = internals.Values(coordinates);
  std::vector<double> target = start;
  for (std::size_t r = 0; r < n; ++r) {
    target[r] += internalStep[r];
  }
  std::vector<double> firstOrder;
  double bestResidual = std::numeric_limits<double>::max();
  double bestRawResidual = 0.0;
  std::vector<double> bestPoint;
  for (std::size_t iteration = 0; iteration < 50; ++iteration) {
    InternalMetric metric;
    const Status metricStatus =
        internals.Metric(current, metric, message, MetricRoute::kG);
    if (metricStatus != Status::kOk) {
      result.metrics = 0;
      return result;
    }
    ++result.metrics;
    const std::vector<double> residual = internals.Difference(target, internals.Values(current));
    const std::vector<double> inverseResidual =
        internals.ApplyGeneralisedInverse(metric, residual);
    std::vector<double> displacement(dimension, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t d = 0; d < dimension; ++d) {
        displacement[d] += metric.wilsonB[r * dimension + d] * inverseResidual[r];
      }
    }
    double projectedSquares = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      double sum = 0.0;
      for (std::size_t d = 0; d < dimension; ++d) {
        sum += metric.wilsonB[r * dimension + d] * displacement[d];
      }
      projectedSquares += sum * sum;
    }
    const double projectedNorm = std::sqrt(projectedSquares);
    double rawSquares = 0.0;
    for (double value : residual) {
      rawSquares += value * value;
    }
    const double rawNorm = std::sqrt(rawSquares);
    if (projectedNorm < bestResidual) {
      bestResidual = projectedNorm;
      bestRawResidual = rawNorm;
      bestPoint = current;
    }
    if (projectedNorm < 1e-10) {
      result.accepted = true;
      result.projectedResidual = projectedNorm;
      result.rawResidual = rawNorm;
      result.coordinates = std::move(current);
      return result;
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
  result.rawResidual = bestRawResidual;
  result.projectedResidual = bestResidual;
  if (bestResidual < 1e-6) {
    result.accepted = true;
    result.coordinates = std::move(bestPoint);
    return result;
  }
  result.fellBack = true;
  result.accepted = false;
  result.coordinates = std::move(firstOrder);
  return result;
}

TEST(MetricRoutes, FrozenBackTransformationMatchesTheReferenceLoop) {
  std::mt19937 generator(20261219U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const MoleculeFixture& fixture : MoleculeFixtures()) {
    if (fixture.name != "water" && fixture.name != "benzene" && fixture.name != "h2o2" &&
        fixture.name != "water dimer") {
      continue;
    }
    CoordinateOptions options;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(fixture.atomicNumbers, fixture.coordinates, options,
                                          internals, message),
              Status::kOk)
        << fixture.name << ": " << message;
    const std::size_t n = internals.PrimitiveCount();
    const InternalMetric startMetric =
        MetricFor(internals, fixture.coordinates, MetricRoute::kG, fixture.name);
    for (int trial = 0; trial < 5; ++trial) {
      std::vector<double> step(n, 0.0);
      double norm = 0.0;
      for (double& value : step) {
        value = uniform(generator);
        norm += value * value;
      }
      norm = std::sqrt(norm);
      for (double& value : step) {
        value *= 0.1 / norm;
      }
      std::string oldMessage;
      const OldBackTransformResult reference =
          OldBackTransform(internals, fixture.coordinates, step, oldMessage);
      ASSERT_GT(reference.metrics, 0U) << oldMessage;
      BackTransformReport report;
      std::vector<double> out;
      InternalMetric outMetric;
      std::string newMessage;
      ASSERT_EQ(internals.BackTransform(fixture.coordinates, step, startMetric, report, out,
                                        outMetric, newMessage),
                Status::kOk)
          << fixture.name << ": " << newMessage;
      EXPECT_EQ(report.fellBackToFirstOrder, reference.fellBack)
          << fixture.name << " trial " << trial;
      if (!reference.fellBack) {
        EXPECT_LE(report.projectedResidual, 1e-10) << fixture.name << " trial " << trial;
      }
      const double difference = KabschDistance(out, reference.coordinates);
      EXPECT_LE(difference, 1e-9)
          << fixture.name << " trial " << trial << ": geometry difference " << difference;
      EXPECT_LE(report.refactors, reference.metrics)
          << fixture.name << " trial " << trial << ": refactors " << report.refactors
          << " against " << reference.metrics << " reference metrics";
      EXPECT_LE(report.iterations, reference.metrics)
          << fixture.name << " trial " << trial << ": iterations " << report.iterations
          << " against " << reference.metrics << " reference metrics";
    }
  }
  // The redundant (H2O)6 set with a large step: the frozen iteration must not
  // drift from the reference loop beyond the acceptance tolerance.
  {
    const std::vector<double> coordinates = testing::SpcFwStart(6, 6);
    std::vector<int> atomicNumbers;
    for (int m = 0; m < 6; ++m) {
      atomicNumbers.push_back(8);
      atomicNumbers.push_back(1);
      atomicNumbers.push_back(1);
    }
    CoordinateOptions options;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(atomicNumbers, coordinates, options, internals, message),
              Status::kOk)
        << message;
    const std::size_t n = internals.PrimitiveCount();
    const InternalMetric startMetric =
        MetricFor(internals, coordinates, MetricRoute::kG, "(h2o)6");
    std::vector<double> step(n, 0.0);
    double norm = 0.0;
    for (double& value : step) {
      value = uniform(generator);
      norm += value * value;
    }
    norm = std::sqrt(norm);
    for (double& value : step) {
      value *= 0.25 / norm;
    }
    std::string oldMessage;
    const OldBackTransformResult reference =
        OldBackTransform(internals, coordinates, step, oldMessage);
    ASSERT_GT(reference.metrics, 0U) << oldMessage;
    BackTransformReport report;
    std::vector<double> out;
    InternalMetric outMetric;
    std::string newMessage;
    ASSERT_EQ(internals.BackTransform(coordinates, step, startMetric, report, out, outMetric,
                                      newMessage),
              Status::kOk)
        << newMessage;
    EXPECT_EQ(report.fellBackToFirstOrder, reference.fellBack);
    if (!reference.fellBack) {
      EXPECT_LE(report.projectedResidual, 1e-10);
    }
    const double difference = KabschDistance(out, reference.coordinates);
    EXPECT_LE(difference, 1e-9) << "geometry difference " << difference;
    EXPECT_LE(report.refactors, reference.metrics);
    EXPECT_LE(report.iterations, reference.metrics);
  }
}

class DeterministicRandom {
 public:
  explicit DeterministicRandom(std::uint64_t seed) : state_(seed) {}

  double Signed() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::uint64_t bits = state_ >> 11;
    return 2.0 * (static_cast<double>(bits) * 0x1.0p-53) - 1.0;
  }

 private:
  std::uint64_t state_;
};

/// Orthonormal columns of an n x k matrix, column-major (column c at c*n).
std::vector<double> RandomOrthonormal(std::size_t n, std::size_t k, std::uint64_t seed) {
  std::vector<double> columns(k * n, 0.0);
  DeterministicRandom random(seed);
  for (std::size_t c = 0; c < k; ++c) {
    for (std::size_t i = 0; i < n; ++i) {
      columns[c * n + i] = random.Signed();
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t d = 0; d < c; ++d) {
        double dot = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          dot += columns[d * n + i] * columns[c * n + i];
        }
        for (std::size_t i = 0; i < n; ++i) {
          columns[c * n + i] -= dot * columns[d * n + i];
        }
      }
      double norm = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        norm += columns[c * n + i] * columns[c * n + i];
      }
      norm = std::sqrt(norm);
      for (std::size_t i = 0; i < n; ++i) {
        columns[c * n + i] /= norm;
      }
    }
  }
  return columns;
}

struct SyntheticSpectrum {
  std::string name;
  std::size_t n = 0;
  std::size_t m = 0;
  std::vector<double> lambda;
  /// Exact active columns P (column-major, exactCount x n).
  std::vector<double> exactColumns;
  std::size_t exactCount = 0;
  /// The exact projector rows (row-major n x exactCount).
  std::vector<double> exactRows;
  /// The Wilson B matrix (row-major n x m).
  std::vector<double> b;
};

SyntheticSpectrum MakeSynthetic(const std::string& name, std::size_t n, std::size_t m,
                                std::vector<double> lambda, std::uint64_t seed) {
  SyntheticSpectrum spectrum;
  spectrum.name = name;
  spectrum.n = n;
  spectrum.m = m;
  spectrum.lambda = lambda;
  const std::size_t k = lambda.size();
  const std::vector<double> p = RandomOrthonormal(n, k, seed);
  const std::vector<double> q = RandomOrthonormal(m, k, seed + 7919);
  spectrum.b.assign(n * m, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      double sum = 0.0;
      for (std::size_t c = 0; c < k; ++c) {
        sum += p[c * n + i] * std::sqrt(lambda[c]) * q[c * m + j];
      }
      spectrum.b[i * m + j] = sum;
    }
  }
  double largest = 0.0;
  for (double value : lambda) {
    largest = std::max(largest, value);
  }
  const double cut = 1e-8 * largest;
  for (std::size_t c = 0; c < k; ++c) {
    if (lambda[c] > cut) {
      spectrum.exactColumns.insert(spectrum.exactColumns.end(), p.begin() + c * n,
                                   p.begin() + (c + 1) * n);
      ++spectrum.exactCount;
    }
  }
  spectrum.exactRows.assign(n * spectrum.exactCount, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t c = 0; c < spectrum.exactCount; ++c) {
      spectrum.exactRows[i * spectrum.exactCount + c] =
          spectrum.exactColumns[c * n + i];
    }
  }
  return spectrum;
}

double ExactProjectorDifference(const InternalMetric& metric, const SyntheticSpectrum& spectrum) {
  const std::size_t a = metric.activeCount;
  if (a != spectrum.exactCount) {
    return std::numeric_limits<double>::infinity();
  }
  const std::size_t n = spectrum.n;
  const double* u = metric.delocalised.data();
  const double* p = spectrum.exactRows.data();
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double* ui = u + i * a;
    const double* pi = p + i * a;
    for (std::size_t j = i; j < n; ++j) {
      const double* uj = u + j * a;
      const double* pj = p + j * a;
      double metricEntry = 0.0;
      double exactEntry = 0.0;
      for (std::size_t c = 0; c < a; ++c) {
        metricEntry += ui[c] * uj[c];
        exactEntry += pi[c] * pj[c];
      }
      worst = std::max(worst, std::abs(metricEntry - exactEntry));
    }
  }
  return worst;
}

std::vector<std::pair<std::string, std::string>> CheckSyntheticRoutes(
    const SyntheticSpectrum& spectrum, std::span<const MetricRoute> routes) {
  std::vector<std::pair<std::string, std::string>> properties;
  for (const MetricRoute route : routes) {
    InternalMetric metric;
    std::string message;
    const Status status = ComputeMetric(spectrum.b, spectrum.m, metric, message, route);
    EXPECT_EQ(status, Status::kOk) << spectrum.name << ": " << message;
    if (status != Status::kOk) {
      continue;
    }
    const MetricRoute expectedChosen =
        route == MetricRoute::kAuto
            ? (spectrum.n > spectrum.m ? MetricRoute::kC : MetricRoute::kG)
            : route;
    EXPECT_EQ(metric.route, expectedChosen) << spectrum.name;
    const double projector = ExactProjectorDifference(metric, spectrum);
    const double orthogonality = OrthogonalityDefect(metric);
    const std::string suffix =
        std::string(route == MetricRoute::kG ? "g" : (route == MetricRoute::kC ? "c" : "auto"));
    properties.emplace_back("e6_" + spectrum.name + "_" + suffix + "_rank",
                            std::to_string(metric.activeCount));
    properties.emplace_back("e6_" + spectrum.name + "_" + suffix + "_near_cut",
                            metric.nearCut ? "true" : "false");
    properties.emplace_back("e6_" + spectrum.name + "_" + suffix + "_projector",
                            Scientific(projector));
    properties.emplace_back("e6_" + spectrum.name + "_" + suffix + "_orthogonality",
                            Scientific(orthogonality));
    EXPECT_LE(orthogonality, 1e-12)
        << spectrum.name << " route " << suffix << ": orthogonality " << orthogonality;
  }
  return properties;
}

TEST(MetricRoutes, SyntheticSpectraMeetTheirDesignedRanksAndProjectors) {
  std::vector<std::pair<std::string, std::string>> properties;
  const MetricRoute both[] = {MetricRoute::kG, MetricRoute::kC};
  {
    std::vector<double> lambda;
    for (int i = 0; i < 30; ++i) {
      lambda.push_back(std::pow(10.0, -9.0 * static_cast<double>(i) / 29.0));
    }
    const SyntheticSpectrum spectrum =
        MakeSynthetic("graded", 200, 60, lambda, 1);
    for (const MetricRoute route : both) {
      InternalMetric metric;
      std::string message;
      ASSERT_EQ(ComputeMetric(spectrum.b, spectrum.m, metric, message, route), Status::kOk)
          << message;
      EXPECT_EQ(metric.activeCount, 26U);
      EXPECT_FALSE(metric.nearCut);
      EXPECT_LE(ExactProjectorDifference(metric, spectrum), 1e-8);
      EXPECT_LE(OrthogonalityDefect(metric), 1e-12);
    }
    auto checked = CheckSyntheticRoutes(spectrum, both);
    properties.insert(properties.end(), checked.begin(), checked.end());
  }
  {
    std::vector<double> lambda;
    for (int i = 0; i < 20; ++i) {
      lambda.push_back(1.0 + 0.1 * static_cast<double>(i));
    }
    for (const double factor : {1.5e-8, 1.2e-8, 0.8e-8, 0.5e-8}) {
      lambda.push_back(factor * 2.9);
    }
    const SyntheticSpectrum spectrum =
        MakeSynthetic("cluster_at_cut", 200, 60, lambda, 2);
    for (const MetricRoute route : both) {
      InternalMetric metric;
      std::string message;
      ASSERT_EQ(ComputeMetric(spectrum.b, spectrum.m, metric, message, route), Status::kOk)
          << message;
      EXPECT_EQ(metric.activeCount, 22U);
      EXPECT_FALSE(metric.nearCut);
      EXPECT_LE(ExactProjectorDifference(metric, spectrum), 1e-8);
      EXPECT_LE(OrthogonalityDefect(metric), 1e-12);
      if (route == MetricRoute::kC) {
        // The raw reconstructed basis is not orthonormal enough at the cut;
        // CholeskyQR is what brings the metric's U to the 1e-12 bar.
        const std::size_t n = spectrum.n;
        const std::size_t m = spectrum.m;
        const std::size_t a = metric.activeCount;
        std::vector<double> raw(n * a, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
          for (std::size_t c = 0; c < a; ++c) {
            double sum = 0.0;
            for (std::size_t d = 0; d < m; ++d) {
              sum += metric.wilsonB[r * m + d] * metric.cartesianBasis[d * a + c];
            }
            raw[r * a + c] = sum / std::sqrt(metric.eigenvalues[c]);
          }
        }
        double worst = 0.0;
        for (std::size_t k = 0; k < a; ++k) {
          for (std::size_t l = 0; l < a; ++l) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
              sum += raw[i * a + k] * raw[i * a + l];
            }
            worst = std::max(worst, std::abs(sum - (k == l ? 1.0 : 0.0)));
          }
        }
        properties.emplace_back("e4_raw_orthogonality", Scientific(worst));
        EXPECT_GT(worst, 1e-9) << "raw C-route U orthogonality defect " << worst;
      }
    }
    auto checked = CheckSyntheticRoutes(spectrum, both);
    properties.insert(properties.end(), checked.begin(), checked.end());
  }
  {
    std::vector<double> lambda;
    for (int i = 0; i < 36; ++i) {
      lambda.push_back(i < 12 ? 2.0 : (i < 24 ? 1.0 : 1e-3));
    }
    const SyntheticSpectrum spectrum =
        MakeSynthetic("degenerate", 60, 36, lambda, 3);
    for (const MetricRoute route : both) {
      InternalMetric metric;
      std::string message;
      ASSERT_EQ(ComputeMetric(spectrum.b, spectrum.m, metric, message, route), Status::kOk)
          << message;
      EXPECT_EQ(metric.activeCount, 36U);
      EXPECT_FALSE(metric.nearCut);
      EXPECT_LE(ExactProjectorDifference(metric, spectrum), 1e-8);
      EXPECT_LE(OrthogonalityDefect(metric), 1e-12);
    }
    auto checked = CheckSyntheticRoutes(spectrum, both);
    properties.insert(properties.end(), checked.begin(), checked.end());
  }
  {
    std::vector<double> lambda;
    for (int i = 0; i < 39; ++i) {
      lambda.push_back(std::pow(10.0, -7.5 * static_cast<double>(i) / 38.0));
    }
    const SyntheticSpectrum spectrum =
        MakeSynthetic("lj13_shape", 1500, 39, lambda, 4);
    const MetricRoute routes[] = {MetricRoute::kAuto};
    InternalMetric metric;
    std::string message;
    ASSERT_EQ(ComputeMetric(spectrum.b, spectrum.m, metric, message), Status::kOk) << message;
    EXPECT_EQ(metric.route, MetricRoute::kC);
    EXPECT_EQ(metric.activeCount, 39U);
    EXPECT_FALSE(metric.nearCut);
    EXPECT_LE(ExactProjectorDifference(metric, spectrum), 1e-8);
    EXPECT_LE(OrthogonalityDefect(metric), 1e-12);
    auto checked = CheckSyntheticRoutes(spectrum, routes);
    properties.insert(properties.end(), checked.begin(), checked.end());
  }
  {
    std::vector<double> lambda;
    for (int i = 0; i < 30; ++i) {
      lambda.push_back(1.0 + static_cast<double>(i));
    }
    lambda.push_back(1.0000001e-8 * 30.0);
    lambda.push_back(0.9999999e-8 * 30.0);
    const SyntheticSpectrum spectrum =
        MakeSynthetic("straddling", 120, 40, lambda, 5);
    for (const MetricRoute route : {MetricRoute::kAuto, MetricRoute::kG, MetricRoute::kC}) {
      InternalMetric metric;
      std::string message;
      ASSERT_EQ(ComputeMetric(spectrum.b, spectrum.m, metric, message, route), Status::kOk)
          << message;
      EXPECT_TRUE(metric.nearCut) << "route " << static_cast<int>(route);
      EXPECT_GE(metric.activeCount, 29U);
      EXPECT_LE(metric.activeCount, 32U);
    }
    const MetricRoute routes[] = {MetricRoute::kAuto};
    auto checked = CheckSyntheticRoutes(spectrum, routes);
    properties.insert(properties.end(), checked.begin(), checked.end());
  }
  for (const auto& [key, value] : properties) {
    RecordProperty(key, value);
  }
}

TEST(MetricRoutes, RefreshReferencesChangesTheRotationRows) {
  const MoleculeFixture waterDimer = MoleculeFixtures()[4];
  CoordinateOptions tricOptions;
  tricOptions.tric = true;
  InternalCoordinates tric;
  std::string message;
  ASSERT_EQ(InternalCoordinates::Create(waterDimer.atomicNumbers, waterDimer.coordinates,
                                        tricOptions, tric, message),
            Status::kOk)
      << message;
  std::vector<double> moved = waterDimer.coordinates;
  for (std::size_t i = 0; i < moved.size(); ++i) {
    moved[i] += 0.01 * std::sin(static_cast<double>(i + 1));
  }
  InternalMetric before;
  ASSERT_EQ(tric.Metric(moved, before, message, MetricRoute::kG), Status::kOk) << message;
  const std::uint64_t generation = tric.ReferenceGeneration();
  tric.RefreshReferences(moved);
  EXPECT_EQ(tric.ReferenceGeneration(), generation + 1);
  InternalMetric after;
  ASSERT_EQ(tric.Metric(moved, after, message, MetricRoute::kG), Status::kOk) << message;
  const std::size_t dimension = moved.size();
  double rotationDifference = 0.0;
  for (std::size_t r = 0; r < tric.PrimitiveCount(); ++r) {
    if (tric.Primitives()[r].kind != PrimitiveKind::kRotation) {
      continue;
    }
    for (std::size_t d = 0; d < dimension; ++d) {
      rotationDifference =
          std::max(rotationDifference, std::abs(before.wilsonB[r * dimension + d] -
                                                after.wilsonB[r * dimension + d]));
    }
  }
  EXPECT_GT(rotationDifference, 1e-4) << "rotation rows did not move with the reference";

  // A redundant set has no rotation rows: the same refresh leaves its B
  // matrix unchanged, so the cache would serve the same metric.
  InternalCoordinates redundant;
  ASSERT_EQ(InternalCoordinates::Create(waterDimer.atomicNumbers, waterDimer.coordinates, {},
                                        redundant, message),
            Status::kOk)
      << message;
  InternalMetric redundantBefore;
  ASSERT_EQ(redundant.Metric(moved, redundantBefore, message, MetricRoute::kG), Status::kOk)
      << message;
  redundant.RefreshReferences(moved);
  InternalMetric redundantAfter;
  ASSERT_EQ(redundant.Metric(moved, redundantAfter, message, MetricRoute::kG), Status::kOk)
      << message;
  double redundantDifference = 0.0;
  for (std::size_t i = 0; i < redundantBefore.wilsonB.size(); ++i) {
    redundantDifference = std::max(
        redundantDifference, std::abs(redundantBefore.wilsonB[i] - redundantAfter.wilsonB[i]));
  }
  EXPECT_EQ(redundantDifference, 0.0);
}

TEST(MetricRoutes, OptimizerCacheBuildCountsFollowTheGenerationKey) {
  testing::SpcFwCluster surface(1);
  const std::vector<double> start = testing::SpcFwStart(1, 1);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  for (const Coordinates system : {Coordinates::kTric, Coordinates::kRedundantInternal}) {
    OptimizerOptions options;
    options.coordinates = system;
    options.profile = Profile::kLoose;
    options.maxIterations = 100;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk)
        << (system == Coordinates::kTric ? "tric" : "redundant") << ": " << result.message;
    ASSERT_GT(result.trajectory.size(), 1U);
    for (std::size_t i = 0; i < result.trajectory.size(); ++i) {
      const StepRecord& row = result.trajectory[i];
      EXPECT_EQ(row.metricRoute, MetricRoute::kG)
          << (system == Coordinates::kTric ? "tric" : "redundant") << " row " << i;
      const std::uint32_t headBuilds =
          system == Coordinates::kTric ? 1U : (i == 0 ? 1U : 0U);
      EXPECT_EQ(row.metricBuilds, row.backTransformIterations + headBuilds)
          << (system == Coordinates::kTric ? "tric" : "redundant") << " row " << i
          << ": builds " << row.metricBuilds << ", back-transform "
          << row.backTransformIterations;
    }
  }
}

TEST(MetricRoutes, RecordsTheMetricTiming) {
  std::vector<std::pair<std::string, std::string>> properties;
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Thirteen();
    const std::vector<std::array<std::uint32_t, 2>> bonds =
        ClusterBonds(cluster.Positions(), cluster.AtomCount());
    CoordinateOptions options;
    options.tric = true;
    options.bonds = bonds;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(std::span<const int>(), cluster.Positions(), options,
                                          internals, message),
              Status::kOk)
        << message;
    const auto startClock = std::chrono::steady_clock::now();
    InternalMetric metric;
    const Status status = internals.Metric(cluster.Positions(), metric, message);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startClock).count();
    ASSERT_EQ(status, Status::kOk) << message;
    EXPECT_EQ(metric.route, MetricRoute::kC);
    EXPECT_EQ(metric.activeCount, 39U);
    EXPECT_LE(OrthogonalityDefect(metric), 1e-12);
    properties.emplace_back("e8_lj13_tric_route", std::to_string(static_cast<int>(metric.route)));
    properties.emplace_back("e8_lj13_tric_metric_ms", Scientific(seconds * 1e3));
  }
  {
    const std::vector<double> coordinates = testing::SpcFwStart(20, 20);
    std::vector<int> atomicNumbers;
    for (int m = 0; m < 20; ++m) {
      atomicNumbers.push_back(8);
      atomicNumbers.push_back(1);
      atomicNumbers.push_back(1);
    }
    for (const bool tric : {false, true}) {
      CoordinateOptions options;
      options.tric = tric;
      InternalCoordinates internals;
      std::string message;
      ASSERT_EQ(InternalCoordinates::Create(atomicNumbers, coordinates, options, internals,
                                            message),
                Status::kOk)
          << message;
      const auto startClock = std::chrono::steady_clock::now();
      InternalMetric metric;
      const Status status = internals.Metric(coordinates, metric, message);
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - startClock).count();
      ASSERT_EQ(status, Status::kOk) << message;
      const std::string suffix = tric ? "tric" : "redundant";
      const MetricRoute expectedRoute =
          internals.PrimitiveCount() > coordinates.size() ? MetricRoute::kC : MetricRoute::kG;
      EXPECT_EQ(metric.route, expectedRoute) << suffix;
      EXPECT_LE(OrthogonalityDefect(metric), 1e-12) << suffix;
      properties.emplace_back("e8_h2o20_" + suffix + "_route",
                              std::to_string(static_cast<int>(metric.route)));
      properties.emplace_back("e8_h2o20_" + suffix + "_rank",
                              std::to_string(metric.activeCount));
      properties.emplace_back("e8_h2o20_" + suffix + "_metric_ms", Scientific(seconds * 1e3));
    }
  }
  for (const auto& [key, value] : properties) {
    RecordProperty(key, value);
  }
}

TEST(MetricRoutes, DelocalisedGradientMatchesTheOrthonormalBasis) {
  std::mt19937 generator(20261221U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const MetricFixture& fixture : BuildMetricFixtures()) {
    const std::size_t dimension = fixture.coordinates.size();
    std::vector<double> cartesian(dimension, 0.0);
    for (double& value : cartesian) {
      value = uniform(generator);
    }
    const InternalMetric gRoute = MetricFor(fixture.internals, fixture.coordinates,
                                            MetricRoute::kG, fixture.name + " G");
    const InternalMetric cRoute = MetricFor(fixture.internals, fixture.coordinates,
                                            MetricRoute::kC, fixture.name + " C");
    for (const InternalMetric* metric : {&gRoute, &cRoute}) {
      const std::vector<double> gradient =
          fixture.internals.ToDelocalisedGradient(*metric, cartesian);
      const std::vector<double> internal =
          fixture.internals.ToInternalGradient(*metric, cartesian);
      const std::vector<double> contract = ContractWithStoredBasis(*metric, internal);
      EXPECT_LE(RelativeDifference(contract, gradient), 1e-12)
          << fixture.name << ": g_d against U^T g_q";
    }
    const std::vector<double> gradientG =
        fixture.internals.ToDelocalisedGradient(gRoute, cartesian);
    const std::vector<double> gradientC =
        fixture.internals.ToDelocalisedGradient(cRoute, cartesian);
    const std::vector<double> reconstructedG =
        ReconstructPrimitiveGradient(gRoute, gradientG);
    const std::vector<double> reconstructedC =
        ReconstructPrimitiveGradient(cRoute, gradientC);
    EXPECT_LE(RelativeDifference(reconstructedG, reconstructedC), 1e-9)
        << fixture.name << ": delocalised gradient between routes";
  }
  {
    const MoleculeFixture benzene = MoleculeFixtures()[1];
    CoordinateOptions options;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(benzene.atomicNumbers, benzene.coordinates, options,
                                          internals, message),
              Status::kOk)
        << message;
    const std::size_t n = internals.PrimitiveCount();
    const std::size_t m = benzene.coordinates.size();
    ASSERT_EQ(n, 54U);
    ASSERT_EQ(m, 36U);

    std::vector<double> lambda;
    for (int i = 0; i < 30; ++i) {
      lambda.push_back(1.0 - 0.03 * static_cast<double>(i));
    }
    for (const double factor : {1.5e-8, 1.2e-8, 0.8e-8, 0.5e-8}) {
      lambda.push_back(factor);
    }
    const SyntheticSpectrum cluster =
        MakeSynthetic("f1_cluster", n, m, lambda, 11);
    InternalMetric clusterG;
    InternalMetric clusterC;
    ASSERT_EQ(ComputeMetric(cluster.b, m, clusterG, message, MetricRoute::kG), Status::kOk)
        << message;
    ASSERT_EQ(ComputeMetric(cluster.b, m, clusterC, message, MetricRoute::kC), Status::kOk)
        << message;
    EXPECT_EQ(clusterG.activeCount, 32U);
    EXPECT_EQ(clusterC.activeCount, 32U);
    std::vector<double> cartesian(m, 0.0);
    for (double& value : cartesian) {
      value = uniform(generator);
    }
    const std::vector<double> gradientG =
        internals.ToDelocalisedGradient(clusterG, cartesian);
    const std::vector<double> gradientC =
        internals.ToDelocalisedGradient(clusterC, cartesian);
    const std::vector<double> internalG =
        internals.ToInternalGradient(clusterG, cartesian);
    const std::vector<double> internalC =
        internals.ToInternalGradient(clusterC, cartesian);
    const std::vector<double> contractG = ContractWithStoredBasis(clusterG, internalG);
    const std::vector<double> contractC = ContractWithStoredBasis(clusterC, internalC);
    EXPECT_LE(RelativeDifference(contractG, gradientG), 1e-12);
    EXPECT_LE(RelativeDifference(contractC, gradientC), 1e-12);
    const std::vector<double> rawC = RawDelocalisedGradient(clusterC, cartesian);
    const double rawGap = RelativeDifference(rawC, gradientC);
    const double routeGap = RelativeDifference(
        ReconstructPrimitiveGradient(clusterG, gradientG),
        ReconstructPrimitiveGradient(clusterC, gradientC));
    RecordProperty("f1_cluster_raw_gradient_gap", Scientific(rawGap));
    RecordProperty("f1_cluster_route_gradient_gap", Scientific(routeGap));
    EXPECT_GT(rawGap, 1e-10) << "raw C-route gradient differs from the stored basis";
    EXPECT_LE(routeGap, 1e-6) << "G and C route delocalised gradients";
  }
  {
    const MoleculeFixture benzene = MoleculeFixtures()[1];
    CoordinateOptions options;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(benzene.atomicNumbers, benzene.coordinates, options,
                                          internals, message),
              Status::kOk)
        << message;
    const std::size_t n = internals.PrimitiveCount();
    const std::size_t m = benzene.coordinates.size();
    std::vector<double> lambda;
    for (int i = 0; i < 34; ++i) {
      lambda.push_back(1.0 + 0.05 * static_cast<double>(i));
    }
    const double largest = lambda.back();
    lambda.push_back(1.0000001e-8 * largest);
    lambda.push_back(0.9999999e-8 * largest);
    const SyntheticSpectrum straddling =
        MakeSynthetic("f1_straddle", n, m, lambda, 22);
    std::vector<double> cartesian(m, 0.0);
    for (double& value : cartesian) {
      value = uniform(generator);
    }
    for (const MetricRoute route : {MetricRoute::kG, MetricRoute::kC}) {
      InternalMetric metric;
      ASSERT_EQ(ComputeMetric(straddling.b, m, metric, message, route), Status::kOk)
          << message;
      EXPECT_TRUE(metric.nearCut);
      const std::vector<double> gradient = internals.ToDelocalisedGradient(metric, cartesian);
      const std::vector<double> internal = internals.ToInternalGradient(metric, cartesian);
      const std::vector<double> contract = ContractWithStoredBasis(metric, internal);
      EXPECT_LE(RelativeDifference(contract, gradient), 1e-12)
          << "route " << static_cast<int>(route);
    }
  }
}

TEST(MetricRoutes, OvershootingFrozenStepKeepsTheStartGeometry) {
  const std::vector<double> coordinates =
      Bohr({0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45});
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<RequiredPrimitive> required;
  required.push_back({PrimitiveKind::kBond, {0, 1, 0, 0}});
  required.push_back({PrimitiveKind::kBond, {0, 2, 0, 0}});
  required.push_back({PrimitiveKind::kAngle, {1, 0, 2, 0}});
  CoordinateOptions options;
  options.cartesian = true;
  options.required = required;
  InternalCoordinates internals;
  std::string message;
  ASSERT_EQ(InternalCoordinates::Create(atomicNumbers, coordinates, options, internals, message),
            Status::kOk)
      << message;
  const std::size_t n = internals.PrimitiveCount();
  const std::size_t dimension = coordinates.size();
  ASSERT_EQ(n, 12U);
  ASSERT_EQ(dimension, 9U);
  const InternalMetric startMetric =
      MetricFor(internals, coordinates, MetricRoute::kG, "f2_cartesian_water");
  ASSERT_EQ(startMetric.activeCount, 9U);
  const std::size_t active = startMetric.activeCount;

  // A small range component (projected residual 1e-8) plus a large component
  // in the orthogonal complement: the frozen step moves along the range part,
  // and the fresh metric at the moved point projects the large complement
  // into its range, overshooting far above the 1e-6 fallback ceiling.
  DeterministicRandom random(1234);
  std::vector<double> v(n, 0.0);
  for (double& value : v) {
    value = random.Signed();
  }
  std::vector<double> projected(active, 0.0);
  for (std::size_t k = 0; k < active; ++k) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      sum += startMetric.delocalised[i * active + k] * v[i];
    }
    projected[k] = sum;
  }
  std::vector<double> nullVector = v;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < active; ++k) {
      nullVector[i] -= startMetric.delocalised[i * active + k] * projected[k];
    }
  }
  double norm = 0.0;
  for (double value : nullVector) {
    norm += value * value;
  }
  norm = std::sqrt(norm);
  for (double& value : nullVector) {
    value /= norm;
  }
  std::vector<double> coefficients(active, 0.0);
  for (double& value : coefficients) {
    value = random.Signed();
  }
  double coefficientNorm = 0.0;
  for (double value : coefficients) {
    coefficientNorm += value * value;
  }
  coefficientNorm = std::sqrt(coefficientNorm);
  for (double& value : coefficients) {
    value /= coefficientNorm;
  }
  std::vector<double> rangeVector(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < active; ++k) {
      rangeVector[i] += startMetric.delocalised[i * active + k] * coefficients[k];
    }
  }
  std::vector<double> step(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    step[i] = 1e-8 * rangeVector[i] + 1000.0 * nullVector[i];
  }

  std::string oldMessage;
  const OldBackTransformResult reference =
      OldBackTransform(internals, coordinates, step, oldMessage);
  ASSERT_GT(reference.metrics, 0U) << oldMessage;
  EXPECT_FALSE(reference.fellBack);
  EXPECT_NEAR(reference.projectedResidual, 1e-8, 2e-9);
  double startDifference = 0.0;
  for (std::size_t i = 0; i < dimension; ++i) {
    startDifference =
        std::max(startDifference, std::abs(reference.coordinates[i] - coordinates[i]));
  }
  EXPECT_LE(startDifference, 1e-9);

  BackTransformReport report;
  std::vector<double> out;
  InternalMetric outMetric;
  std::string newMessage;
  ASSERT_EQ(internals.BackTransform(coordinates, step, startMetric, report, out, outMetric,
                                    newMessage),
            Status::kOk)
      << newMessage;
  EXPECT_FALSE(report.fellBackToFirstOrder);
  EXPECT_EQ(report.outcome, BackTransformOutcome::kAcceptedAboveTolerance);
  EXPECT_GT(report.projectedResidual, 1e-10);
  EXPECT_LT(report.projectedResidual, 1e-6);
  EXPECT_NEAR(report.projectedResidual, reference.projectedResidual, 1e-9);
  double difference = 0.0;
  for (std::size_t i = 0; i < dimension; ++i) {
    difference = std::max(difference, std::abs(out[i] - coordinates[i]));
  }
  EXPECT_LE(difference, 1e-9)
      << "the overshooting frozen step must keep the start as the best point";
}

TEST(MetricRoutes, TinyStepReportsConvergence) {
  const MoleculeFixture water = MoleculeFixtures()[0];
  CoordinateOptions options;
  InternalCoordinates internals;
  std::string message;
  ASSERT_EQ(InternalCoordinates::Create(water.atomicNumbers, water.coordinates, options,
                                        internals, message),
            Status::kOk)
      << message;
  const InternalMetric startMetric =
      MetricFor(internals, water.coordinates, MetricRoute::kG, "tiny_step");
  ASSERT_GT(startMetric.activeCount, 0U);
  const std::size_t n = internals.PrimitiveCount();
  std::vector<double> step(n, 0.0);
  for (std::size_t r = 0; r < n; ++r) {
    step[r] = startMetric.delocalised[r * startMetric.activeCount] * 1e-12;
  }
  BackTransformReport report;
  std::vector<double> out;
  InternalMetric outMetric;
  ASSERT_EQ(internals.BackTransform(water.coordinates, step, startMetric, report, out,
                                    outMetric, message),
            Status::kOk)
      << message;
  EXPECT_EQ(report.outcome, BackTransformOutcome::kConverged);
  EXPECT_FALSE(report.fellBackToFirstOrder);
  EXPECT_LE(report.projectedResidual, 1e-10);
  double difference = 0.0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    difference = std::max(difference, std::abs(out[i] - water.coordinates[i]));
  }
  EXPECT_LE(difference, 1e-9);
}

TEST(MetricRoutes, BackTransformReportCarriesTheNearCutFlag) {
  const MoleculeFixture water = MoleculeFixtures()[0];
  CoordinateOptions options;
  InternalCoordinates internals;
  std::string message;
  ASSERT_EQ(InternalCoordinates::Create(water.atomicNumbers, water.coordinates, options,
                                        internals, message),
            Status::kOk)
      << message;
  InternalMetric startMetric =
      MetricFor(internals, water.coordinates, MetricRoute::kG, "near_cut");
  const std::size_t n = internals.PrimitiveCount();
  EXPECT_FALSE(startMetric.nearCut);
  startMetric.nearCut = true;
  const std::vector<double> step(n, 0.0);
  BackTransformReport report;
  std::vector<double> out;
  InternalMetric outMetric;
  ASSERT_EQ(internals.BackTransform(water.coordinates, step, startMetric, report, out,
                                    outMetric, message),
            Status::kOk)
      << message;
  EXPECT_TRUE(report.nearCut);
}

}  // namespace
}  // namespace procrustics
