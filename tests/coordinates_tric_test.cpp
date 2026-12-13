// The TRIC gates: the per-fragment construction's rank (T1), the rotation
// coordinate against the geomeTRIC-generated oracle tables (T2), and the
// linear-fragment axis rule (T4).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

}  // namespace
}  // namespace procrustics
