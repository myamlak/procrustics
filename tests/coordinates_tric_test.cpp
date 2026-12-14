// The TRIC gates: the per-fragment construction's rank (T1), the rotation
// coordinate against the geomeTRIC-generated oracle tables (T2), and the
// linear-fragment axis rule (T4).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "procrustics/coordinates.hpp"
#include "rotation_tables.hpp"

namespace procrustics {
namespace {

constexpr double kAngstromToBohr = 1.8897261246257702;

std::vector<double> Bohr(std::initializer_list<double> angstrom) {
  std::vector<double> coordinates;
  for (double value : angstrom) {
    coordinates.push_back(value * kAngstromToBohr);
  }
  return coordinates;
}

/// Builds a TRIC set, failing the test on a refusal.
InternalCoordinates BuildTric(std::span<const int> atomicNumbers,
                              std::span<const double> coordinates,
                              const CoordinateOptions& options = {}) {
  CoordinateOptions actual = options;
  actual.tric = true;
  InternalCoordinates internals;
  std::string message;
  const Status created =
      InternalCoordinates::Create(atomicNumbers, coordinates, actual, internals, message);
  EXPECT_EQ(created, Status::kOk) << message;
  return internals;
}

std::size_t Rank(const InternalCoordinates& internals, std::span<const double> coordinates) {
  InternalMetric metric;
  std::string message;
  EXPECT_EQ(internals.Metric(coordinates, metric, message), Status::kOk) << message;
  return metric.activeCount;
}

TEST(TricCoordinates, RankIsThreeNForTheFixtures) {
  struct Fixture {
    const char* name;
    std::vector<int> atomicNumbers;
    std::vector<double> coordinates;
  };
  std::vector<Fixture> fixtures;
  fixtures.push_back({"water", {8, 1, 1},
                      Bohr({0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45})});
  {
    std::vector<double> coordinates;
    for (int k = 0; k < 6; ++k) {
      const double angle = 3.14159265358979323846 / 3.0 * static_cast<double>(k);
      coordinates.insert(coordinates.end(),
                         {1.42 * std::cos(angle), 1.42 * std::sin(angle), 0.0});
    }
    for (int k = 0; k < 6; ++k) {
      const double angle = 3.14159265358979323846 / 3.0 * static_cast<double>(k);
      coordinates.insert(coordinates.end(),
                         {2.50 * std::cos(angle), 2.50 * std::sin(angle), 0.0});
    }
    coordinates[2] += 0.05;
    coordinates[18] += 0.04;
    std::vector<int> atomicNumbers(6, 6);
    atomicNumbers.insert(atomicNumbers.end(), 6, 1);
    std::vector<double> bohr;
    for (double value : coordinates) {
      bohr.push_back(value * kAngstromToBohr);
    }
    fixtures.push_back({"benzene", atomicNumbers, bohr});
  }
  fixtures.push_back({"hcn", {1, 6, 7}, Bohr({0.0, 0.05, -1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16})});
  fixtures.push_back({"water dimer", {8, 1, 1, 8, 1, 1},
                      Bohr({-1.45, 0.0, 0.10, -0.50, 0.0, -0.05, -1.80, 0.0, -0.80, 1.50, 0.0,
                            0.0, 1.85, 0.76, 0.48, 1.85, -0.76, 0.48})});
  for (const Fixture& fixture : fixtures) {
    const InternalCoordinates internals = BuildTric(fixture.atomicNumbers, fixture.coordinates);
    EXPECT_EQ(Rank(internals, fixture.coordinates), fixture.coordinates.size())
        << fixture.name;
  }
}

TEST(TricCoordinates, ALoneAtomGetsCartesiansAndALinearFragmentAxisCoordinates) {
  {
    const std::vector<int> argon = {18};
    const std::vector<double> position = Bohr({0.0, 0.0, 0.0});
    const InternalCoordinates internals = BuildTric(argon, position);
    EXPECT_EQ(Rank(internals, position), 3U);
  }
  {
    const std::vector<int> hcn = {1, 6, 7};
    const std::vector<double> geometry =
        Bohr({0.0, 0.05, -1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16});
    const InternalCoordinates internals = BuildTric(hcn, geometry);
    std::size_t axis = 0;
    std::size_t rotation = 0;
    for (const Primitive& primitive : internals.Primitives()) {
      axis += primitive.kind == PrimitiveKind::kLinearRotation ? 1 : 0;
      rotation += primitive.kind == PrimitiveKind::kRotation ? 1 : 0;
    }
    EXPECT_EQ(axis, 2U);
    EXPECT_EQ(rotation, 0U);
    EXPECT_EQ(Rank(internals, geometry), 9U);
  }
}

TEST(TricCoordinates, TheRotationMatchesTheOracleTables) {
  // For each oracle fragment: build a TRIC set at the reference y with a
  // chain bond list, then evaluate at the displaced x. The rotation primitive
  // returns weight * v; the tables carry v, so the comparison divides by the
  // weight (the fragment's RMS radius about its centroid, which the primitive
  // stores).
  for (const testing::RotationOracleFragment& fragment : testing::RotationOracles()) {
    const std::size_t n = fragment.atoms;
    std::vector<int> atomicNumbers(n, 6);
    std::vector<std::array<std::uint32_t, 2>> bonds;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      bonds.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i + 1)});
    }
    CoordinateOptions options;
    options.tric = true;
    options.bonds = bonds;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(atomicNumbers, fragment.y, options, internals, message),
              Status::kOk)
        << message;

    const std::vector<double> values = internals.Values(fragment.x);
    InternalMetric metric;
    ASSERT_EQ(internals.Metric(fragment.x, metric, message), Status::kOk) << message;

    // The rotation primitives carry the three components in atoms[0].
    std::array<std::size_t, 3> rotationRows{};
    std::array<double, 3> weight{};
    for (std::size_t r = 0; r < internals.PrimitiveCount(); ++r) {
      const Primitive& primitive = internals.Primitives()[r];
      if (primitive.kind == PrimitiveKind::kRotation) {
        rotationRows[primitive.atoms[0]] = r;
        weight[primitive.atoms[0]] = primitive.weight;
      }
    }
    for (std::size_t component = 0; component < 3; ++component) {
      const std::size_t row = rotationRows[component];
      ASSERT_GT(weight[component], 0.0);
      EXPECT_NEAR(values[row] / weight[component], fragment.value[component], 1e-13)
          << "fragment " << n << " component " << component;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t a = 0; a < 3; ++a) {
          const double ours = metric.wilsonB[row * fragment.x.size() + 3 * i + a] /
                              weight[component];
          const double reference = fragment.first[(i * 3 + a) * 3 + component];
          EXPECT_NEAR(ours, reference, 1e-13)
              << "fragment " << n << " component " << component << " atom " << i << " dir " << a;
        }
      }
    }
  }
}

TEST(TricCoordinates, TheRotationSecondDerivativeMatchesTheOracleTables) {
  // T3: the analytic second derivative of the rotation component against the
  // geomeTRIC-generated tables, at 1e-9.
  for (const testing::RotationOracleFragment& fragment : testing::RotationOracles()) {
    const std::size_t n = fragment.atoms;
    const std::size_t dimension = 3 * n;
    std::vector<int> atomicNumbers(n, 6);
    std::vector<std::array<std::uint32_t, 2>> bonds;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      bonds.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i + 1)});
    }
    CoordinateOptions options;
    options.tric = true;
    options.bonds = bonds;
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(atomicNumbers, fragment.y, options, internals, message),
              Status::kOk)
        << message;
    std::array<std::size_t, 3> rotationRows{};
    std::array<double, 3> weight{};
    for (std::size_t r = 0; r < internals.PrimitiveCount(); ++r) {
      const Primitive& primitive = internals.Primitives()[r];
      if (primitive.kind == PrimitiveKind::kRotation) {
        rotationRows[primitive.atoms[0]] = r;
        weight[primitive.atoms[0]] = primitive.weight;
      }
    }
    for (std::size_t component = 0; component < 3; ++component) {
      const std::vector<double> second = internals.SecondDerivative(rotationRows[component],
                                                                    fragment.x);
      for (std::size_t p = 0; p < dimension; ++p) {
        for (std::size_t r = 0; r < dimension; ++r) {
          const double ours = second[p * dimension + r] / weight[component];
          const double reference = fragment.second[(p * dimension + r) * 3 + component];
          EXPECT_NEAR(ours, reference, 1e-9)
              << "fragment " << n << " component " << component << " pair " << p << "," << r;
        }
      }
    }
  }
}

/// The five TRIC fixtures the round-trip and back-transformation rows use,
/// plus two fragments that exercise the one-atom and the linear-fragment
/// construction.
struct Geometry {
  std::string name;
  std::vector<int> atomicNumbers;
  std::vector<double> coordinates;
};

std::vector<Geometry> Geometries() {
  std::vector<Geometry> geometries;
  geometries.push_back({"water", {8, 1, 1},
                        Bohr({0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45})});
  {
    std::vector<double> coordinates;
    for (int k = 0; k < 6; ++k) {
      const double angle = 3.14159265358979323846 / 3.0 * static_cast<double>(k);
      coordinates.insert(coordinates.end(),
                         {1.42 * std::cos(angle), 1.42 * std::sin(angle), 0.0});
    }
    for (int k = 0; k < 6; ++k) {
      const double angle = 3.14159265358979323846 / 3.0 * static_cast<double>(k);
      coordinates.insert(coordinates.end(),
                         {2.50 * std::cos(angle), 2.50 * std::sin(angle), 0.0});
    }
    coordinates[2] += 0.05;
    coordinates[18] += 0.04;
    std::vector<int> atomicNumbers(6, 6);
    atomicNumbers.insert(atomicNumbers.end(), 6, 1);
    std::vector<double> bohr;
    for (double value : coordinates) {
      bohr.push_back(value * kAngstromToBohr);
    }
    geometries.push_back({"benzene", atomicNumbers, bohr});
  }
  geometries.push_back({"hcn", {1, 6, 7},
                        Bohr({0.0, 0.05, -1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16})});
  geometries.push_back({"h2o2", {8, 8, 1, 1},
                        Bohr({0.0, 0.0, 0.0, 0.0, 0.0, 1.45, 0.95, 0.0, -0.3, -0.95, 0.0017,
                              1.75})});
  geometries.push_back({"water dimer", {8, 1, 1, 8, 1, 1},
                        Bohr({-1.45, 0.0, 0.10, -0.50, 0.0, -0.05, -1.80, 0.0, -0.80, 1.50,
                              0.0, 0.0, 1.85, 0.76, 0.48, 1.85, -0.76, 0.48})});
  geometries.push_back({"h2 + water", {1, 1, 8, 1, 1},
                        Bohr({0.0, 0.0, 0.0, 0.74, 0.0, 0.0, 4.0, 0.0, 0.0, 4.96, 0.0, 0.0, 3.75,
                              0.76, 0.0})});
  geometries.push_back({"ar + water", {18, 8, 1, 1},
                        Bohr({0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 4.46, 0.0, 0.0, 3.25, 0.76, 0.0})});
  return geometries;
}

TEST(TricCoordinates, TheRedundantRankIsThreeNMinusSixOrFive) {
  // C5's redundant half: the redundant set spans the internal space, 3N - 6
  // for a non-linear molecule and 3N - 5 for the linear one.
  struct Expected {
    const char* name;
    std::size_t rank;
  };
  const std::vector<Expected> expected = {
      {"water", 3}, {"benzene", 30}, {"hcn", 4}, {"water dimer", 12}};
  std::size_t index = 0;
  for (const Geometry& geometry : Geometries()) {
    if (index >= expected.size()) {
      break;
    }
    if (geometry.name != expected[index].name) {
      continue;
    }
    InternalCoordinates internals;
    std::string message;
    ASSERT_EQ(InternalCoordinates::Create(geometry.atomicNumbers, geometry.coordinates, internals,
                                          message),
              Status::kOk)
        << message;
    EXPECT_EQ(Rank(internals, geometry.coordinates), expected[index].rank) << geometry.name;
    ++index;
  }
  EXPECT_EQ(index, expected.size());
}

TEST(TricCoordinates, TheBackTransformationReachesTheTarget) {
  // C4/T6: 20 random 0.1-norm steps per system. The rotation reference is
  // reset to the step's start geometry first, as the optimiser does.
  std::mt19937 generator(20261213U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const Geometry& geometry : Geometries()) {
    const InternalCoordinates internals = BuildTric(geometry.atomicNumbers, geometry.coordinates);
    const std::size_t n = internals.PrimitiveCount();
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
      InternalCoordinates refreshed = internals;
      refreshed.RefreshReferences(geometry.coordinates);
      BackTransformReport report;
      std::vector<double> end;
      std::string message;
      ASSERT_EQ(refreshed.BackTransform(geometry.coordinates, step, report, end, message),
                Status::kOk)
          << geometry.name << ": " << message;
      EXPECT_FALSE(report.fellBackToFirstOrder) << geometry.name << " trial " << trial;
      EXPECT_LE(report.projectedResidual, 1e-10)
          << geometry.name << " trial " << trial << " residual " << report.projectedResidual;
    }
  }
}

TEST(TricCoordinates, TheRoundTripIsExactToRounding) {
  // C1/T5: from x plus 1e-3 noise, the step that returns to q(x) lands on x
  // to the rotation coordinate's roundoff; both evaluations share one
  // reference, so the comparison is within one step.
  std::mt19937 generator(424242U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const Geometry& geometry : Geometries()) {
    InternalCoordinates internals = BuildTric(geometry.atomicNumbers, geometry.coordinates);
    internals.RefreshReferences(geometry.coordinates);
    std::vector<double> noisy = geometry.coordinates;
    for (double& value : noisy) {
      value += 1e-3 * uniform(generator);
    }
    const std::vector<double> target = internals.Values(geometry.coordinates);
    const std::vector<double> start = internals.Values(noisy);
    std::vector<double> step(target.size(), 0.0);
    for (std::size_t r = 0; r < target.size(); ++r) {
      step[r] = target[r] - start[r];
    }
    BackTransformReport report;
    std::vector<double> end;
    std::string message;
    ASSERT_EQ(internals.BackTransform(noisy, step, report, end, message), Status::kOk)
        << geometry.name << ": " << message;
    double worst = 0.0;
    for (std::size_t i = 0; i < end.size(); ++i) {
      worst = std::max(worst, std::abs(end[i] - geometry.coordinates[i]));
    }
    EXPECT_LE(worst, 1e-12) << geometry.name << " round-trip error " << worst;
  }
}

TEST(TricCoordinates, TheAnalyticBMatchesTheRichardsonStencil) {
  // C2: every primitive's analytic B row against a 4-point Richardson
  // difference of its value, h = 1e-3, at a displaced geometry. The control
  // is the plain central difference at h = 1e-6, which the rotation rows
  // cannot meet - the roundoff through the 4x4 solve - so the stencil is part
  // of the gate.
  for (const Geometry& geometry : Geometries()) {
    std::vector<double> displaced = geometry.coordinates;
    for (std::size_t i = 0; i < displaced.size(); ++i) {
      displaced[i] += 1e-3 * std::sin(static_cast<double>(i) + 1.0);
    }
    InternalCoordinates internals = BuildTric(geometry.atomicNumbers, displaced);
    internals.RefreshReferences(displaced);
    InternalMetric metric;
    std::string message;
    ASSERT_EQ(internals.Metric(displaced, metric, message), Status::kOk) << message;
    const std::size_t dimension = displaced.size();
    const std::size_t primitives = internals.PrimitiveCount();
    constexpr double kH = 1e-3;
    double worstRichardson = 0.0;
    double worstPlainRotation = 0.0;
    for (std::size_t k = 0; k < dimension; ++k) {
      std::vector<std::vector<double>> valuesAt;
      for (double offset : {-2.0 * kH, -kH, kH, 2.0 * kH}) {
        std::vector<double> shifted = displaced;
        shifted[k] += offset;
        valuesAt.push_back(internals.Values(shifted));
      }
      // Dihedral differences wrap; the gate takes every difference through
      // Difference so a value beside +-pi does not read as a jump.
      const std::vector<double> near = internals.Difference(valuesAt[2], valuesAt[1]);
      const std::vector<double> far = internals.Difference(valuesAt[3], valuesAt[0]);
      for (std::size_t r = 0; r < primitives; ++r) {
        const double analytic = metric.wilsonB[r * dimension + k];
        const double richardson = (8.0 * near[r] - far[r]) / (12.0 * kH);
        worstRichardson = std::max(worstRichardson, std::abs(analytic - richardson));
        if (internals.Primitives()[r].kind == PrimitiveKind::kRotation) {
          std::vector<double> plus = displaced;
          std::vector<double> minus = displaced;
          plus[k] += 1e-6;
          minus[k] -= 1e-6;
          const double plain =
              internals.Difference(internals.Values(plus), internals.Values(minus))[r] / 2e-6;
          worstPlainRotation = std::max(worstPlainRotation, std::abs(analytic - plain));
        }
      }
    }
    EXPECT_LE(worstRichardson, 1e-9) << geometry.name << " Richardson " << worstRichardson;
    // Recorded, not asserted: on this implementation the plain h = 1e-6
    // difference reaches 1e-10 to 2e-11 on the rotation rows, below the bar -
    // unlike the 5.8e-9 to 9.3e-9 the design measured on its own path. The
    // Richardson stencil stays the gate's reference whatever a given path's
    // roundoff happens to be.
    RecordProperty(std::string("plain_rotation_difference_") + geometry.name,
                   std::to_string(worstPlainRotation));
  }
}

TEST(TricCoordinates, TheSecondDerivativeMatchesTheGradientStencil) {
  // C3: every primitive's analytic second derivative against the Richardson
  // difference of its analytic B row, every kind, at a displaced geometry;
  // 1e-8. The K term of the initial-Hessian transform is the consumer.
  for (const Geometry& geometry : Geometries()) {
    std::vector<double> displaced = geometry.coordinates;
    for (std::size_t i = 0; i < displaced.size(); ++i) {
      displaced[i] += 1e-3 * std::cos(static_cast<double>(i) + 2.0);
    }
    InternalCoordinates internals = BuildTric(geometry.atomicNumbers, displaced);
    internals.RefreshReferences(displaced);
    const std::size_t dimension = displaced.size();
    const std::size_t primitives = internals.PrimitiveCount();
    // The rotation second derivative varies enough near a small 4x4 gap that
    // a 1e-3 stencil's truncation shows above the bar; the gate takes the
    // finer 1e-4, still far outside roundoff (the eigen-solve's noise over
    // 12h is ~1e-13).
    constexpr double kH = 1e-4;
    // The metric at the two Richardson offsets, per coordinate.
    for (std::size_t k = 0; k < dimension; ++k) {
      std::array<InternalMetric, 4> metrics;
      bool ok = true;
      const std::array<double, 4> offsets = {-2.0 * kH, -kH, kH, 2.0 * kH};
      for (std::size_t s = 0; s < 4 && ok; ++s) {
        std::vector<double> shifted = displaced;
        shifted[k] += offsets[s];
        std::string message;
        ok = internals.Metric(shifted, metrics[s], message) == Status::kOk;
      }
      ASSERT_TRUE(ok) << geometry.name;
      double worst = 0.0;
      for (std::size_t r = 0; r < primitives; ++r) {
        const std::vector<double> second = internals.SecondDerivative(r, displaced);
        for (std::size_t l = 0; l < dimension; ++l) {
          const double near = metrics[2].wilsonB[r * dimension + l] -
                              metrics[1].wilsonB[r * dimension + l];
          const double far = metrics[3].wilsonB[r * dimension + l] -
                             metrics[0].wilsonB[r * dimension + l];
          const double fd = (8.0 * near - far) / (12.0 * kH);
          if (std::abs(second[k * dimension + l] - fd) > worst) {
            worst = std::abs(second[k * dimension + l] - fd);
          }
        }
      }
      EXPECT_LE(worst, 1e-8) << geometry.name << " coordinate " << k << " worst " << worst;
    }
  }
}

}  // namespace
}  // namespace procrustics
