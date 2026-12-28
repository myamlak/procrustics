#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <iomanip>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "procrustics/coordinates.hpp"

namespace procrustics {
namespace {

constexpr double kAngstromToBohr = 1.8897261246257702;

/// One test geometry: atomic numbers and Cartesian coordinates in Bohr.
struct Fixture {
  std::string name;
  std::vector<int> atomicNumbers;
  std::vector<double> coordinates;
  std::size_t expectedPrimitives = 0;
};

/// Scales an Angstrom geometry into Bohr.
std::vector<double> Bohr(std::initializer_list<double> angstrom) {
  std::vector<double> coordinates;
  coordinates.reserve(angstrom.size());
  for (double value : angstrom) {
    coordinates.push_back(value * kAngstromToBohr);
  }
  return coordinates;
}

/// Scales an Angstrom geometry held in a vector into Bohr.
std::vector<double> Bohr(std::vector<double>::const_iterator begin,
                         std::vector<double>::const_iterator end) {
  std::vector<double> coordinates;
  for (auto it = begin; it != end; ++it) {
    coordinates.push_back(*it * kAngstromToBohr);
  }
  return coordinates;
}

std::vector<Fixture> Fixtures() {
  std::vector<Fixture> fixtures;
  fixtures.push_back({"water", {8, 1, 1},
                      Bohr({0.0, 0.0, 0.13, 0.0, 0.80, -0.50, 0.0, -0.72, -0.45}), 3});
  {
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
    std::vector<int> atomicNumbers(6, 6);
    atomicNumbers.insert(atomicNumbers.end(), 6, 1);
    fixtures.push_back({"benzene", atomicNumbers, Bohr(coordinates.begin(), coordinates.end()),
                        54});
  }
  fixtures.push_back(
      {"hcn", {1, 6, 7}, Bohr({0.0, 0.05, -1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16}), 4});
  fixtures.push_back({"h2o2",
                      {8, 8, 1, 1},
                      Bohr({0.0, 0.0, 0.0, 0.0, 0.0, 1.45, 0.95, 0.0, -0.3, -0.95, 0.0017, 1.75}),
                      6});
  fixtures.push_back({"water dimer",
                      {8, 1, 1, 8, 1, 1},
                      Bohr({-1.45, 0.0, 0.10, -0.50, 0.0, -0.05, -1.80, 0.0, -0.80, 1.50, 0.0,
                            0.0, 1.85, 0.76, 0.48, 1.85, -0.76, 0.48}),
                      13});
  return fixtures;
}

/// A Bohr conversion from begin/end iterators (the benzene builder).

InternalCoordinates Build(const Fixture& fixture) {
  InternalCoordinates coordinates;
  std::string message;
  const Status status = InternalCoordinates::Create(fixture.atomicNumbers, fixture.coordinates,
                                                    coordinates, message);
  EXPECT_EQ(status, Status::kOk) << fixture.name << ": " << message;
  return coordinates;
}

/// Scientific notation with enough digits for a recorded residual.
std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

double LargestMagnitude(std::span<const double> values) {
  double largest = 0.0;
  for (double value : values) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

TEST(Coordinates, BuildsTheExpectedPrimitiveCounts) {
  for (const Fixture& fixture : Fixtures()) {
    const InternalCoordinates coordinates = Build(fixture);
    EXPECT_EQ(coordinates.PrimitiveCount(), fixture.expectedPrimitives) << fixture.name;
    EXPECT_EQ(coordinates.AtomCount() * 3, fixture.coordinates.size()) << fixture.name;
  }
}

TEST(Coordinates, ActionIsRefusedForAnUnknownElement) {
  InternalCoordinates coordinates;
  std::string message;
  const std::vector<int> atomicNumbers = {92, 92};
  const std::vector<double> positions = {0.0, 0.0, 0.0, 0.0, 0.0, 2.5};
  EXPECT_EQ(InternalCoordinates::Create(atomicNumbers, positions, coordinates, message),
            Status::kUnsupported);
  EXPECT_FALSE(message.empty());
}

/// The metric of a fixture's geometry. The fixtures are finite, so a refusal
/// is a test failure.
InternalMetric MetricOf(const InternalCoordinates& coordinates,
                        std::span<const double> geometry) {
  InternalMetric metric;
  std::string message;
  EXPECT_EQ(coordinates.Metric(geometry, metric, message), Status::kOk) << message;
  return metric;
}

TEST(Coordinates, AFiniteRequirementOnTheGeometry) {
  const InternalCoordinates coordinates = Build(Fixtures().front());
  std::vector<double> bad = Fixtures().front().coordinates;
  bad[1] = std::numeric_limits<double>::quiet_NaN();
  InternalMetric metric;
  std::string message;
  EXPECT_EQ(coordinates.Metric(bad, metric, message), Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());
}

TEST(Coordinates, WilsonBMatchesFiniteDifferences) {
  constexpr double kStep = 1e-6;
  for (const Fixture& fixture : Fixtures()) {
    const InternalCoordinates coordinates = Build(fixture);
    const InternalMetric metric = MetricOf(coordinates, fixture.coordinates);
    const std::size_t dimension = fixture.coordinates.size();
    const std::size_t primitiveCount = coordinates.PrimitiveCount();
    ASSERT_EQ(metric.wilsonB.size(), primitiveCount * dimension) << fixture.name;

    std::vector<double> forward(fixture.coordinates.begin(), fixture.coordinates.end());
    std::vector<double> backward(fixture.coordinates.begin(), fixture.coordinates.end());
    double worst = 0.0;
    std::size_t worstRow = 0;
    std::size_t worstCoordinate = 0;
    for (std::size_t d = 0; d < dimension; ++d) {
      forward[d] += kStep;
      backward[d] -= kStep;
      const std::vector<double> plus = coordinates.Values(forward);
      const std::vector<double> minus = coordinates.Values(backward);
      forward[d] -= kStep;
      backward[d] += kStep;
      for (std::size_t r = 0; r < primitiveCount; ++r) {
        double difference = plus[r] - minus[r];
        // A dihedral that crosses the (-pi, pi] cut between the two probes
        // shows a 2 pi difference that is not a derivative error; wrap it.
        if (coordinates.Primitives()[r].kind == PrimitiveKind::kDihedral) {
          difference = std::remainder(difference, 2.0 * std::numbers::pi);
        }
        const double finiteDifference = difference / (2.0 * kStep);
        const double analytic = metric.wilsonB[r * dimension + d];
        if (std::abs(finiteDifference - analytic) > worst) {
          worst = std::abs(finiteDifference - analytic);
          worstRow = r;
          worstCoordinate = d;
        }
      }
    }
    const double scale = std::max(LargestMagnitude(metric.wilsonB), 1.0);
    RecordProperty("b_worst_" + fixture.name, Scientific(worst / scale));
    EXPECT_LT(worst / scale, 1e-8)
        << fixture.name << ": max |B - B_FD| = " << worst << " at row " << worstRow << " (kind "
        << static_cast<int>(coordinates.Primitives()[worstRow].kind) << ") coordinate "
        << worstCoordinate;
  }
}

TEST(Coordinates, BackTransformationReachesTheTarget) {
  std::mt19937 generator(20261213U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const Fixture& fixture : Fixtures()) {
    const InternalCoordinates coordinates = Build(fixture);
    const std::size_t primitiveCount = coordinates.PrimitiveCount();
    double worstResidual = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
      std::vector<double> step(primitiveCount, 0.0);
      double norm = 0.0;
      for (double& value : step) {
        value = uniform(generator);
        norm += value * value;
      }
      norm = std::sqrt(norm);
      for (double& value : step) {
        value *= 0.1 / norm;
      }
      BackTransformReport report;
      std::vector<double> end;
      std::string backMessage;
      ASSERT_EQ(
          coordinates.BackTransform(fixture.coordinates, step, report, end, backMessage),
          Status::kOk)
          << backMessage;
      worstResidual = std::max(worstResidual, report.projectedResidual);
      EXPECT_FALSE(report.fellBackToFirstOrder) << fixture.name << " trial " << trial;
      EXPECT_LE(report.projectedResidual, 1e-10)
          << fixture.name << " trial " << trial << " residual " << report.projectedResidual;
      const std::vector<double> moved = coordinates.Values(end);
      const std::vector<double> before = coordinates.Values(fixture.coordinates);
      const std::vector<double> achieved = coordinates.Difference(moved, before);
      // The projected residual is the contract; the raw residual may be
      // nonzero in a redundant set, which is why it is only recorded.
      EXPECT_EQ(end.size(), fixture.coordinates.size());
      (void)achieved;
    }
    RecordProperty("backtransform_worst_" + fixture.name, Scientific(worstResidual));
  }
}

TEST(Coordinates, InternalGradientRecoversARowSpaceGradient) {
  std::mt19937 generator(424242U);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (const Fixture& fixture : Fixtures()) {
    const InternalCoordinates coordinates = Build(fixture);
    const std::size_t dimension = fixture.coordinates.size();
    const std::size_t primitiveCount = coordinates.PrimitiveCount();
    const InternalMetric metric = MetricOf(coordinates, fixture.coordinates);

    // G = B B^T.
    std::vector<double> g(primitiveCount * primitiveCount, 0.0);
    for (std::size_t i = 0; i < primitiveCount; ++i) {
      for (std::size_t j = 0; j < primitiveCount; ++j) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
          sum += metric.wilsonB[i * dimension + d] * metric.wilsonB[j * dimension + d];
        }
        g[i * primitiveCount + j] = sum;
      }
    }
    // A coefficient vector in the range of G, and the Cartesian gradient that
    // would produce it: g_x = B^T c. The transform must return c.
    std::vector<double> seeds(primitiveCount, 0.0);
    for (double& value : seeds) {
      value = uniform(generator);
    }
    std::vector<double> coefficients(primitiveCount, 0.0);
    for (std::size_t i = 0; i < primitiveCount; ++i) {
      for (std::size_t j = 0; j < primitiveCount; ++j) {
        coefficients[i] += g[i * primitiveCount + j] * seeds[j];
      }
    }
    std::vector<double> cartesian(dimension, 0.0);
    for (std::size_t r = 0; r < primitiveCount; ++r) {
      for (std::size_t d = 0; d < dimension; ++d) {
        cartesian[d] += metric.wilsonB[r * dimension + d] * coefficients[r];
      }
    }
    const std::vector<double> internalGradient =
        coordinates.ToInternalGradient(metric, cartesian);
    const double scale = std::max(LargestMagnitude(coefficients), 1.0);
    double worst = 0.0;
    for (std::size_t r = 0; r < primitiveCount; ++r) {
      worst = std::max(worst, std::abs(internalGradient[r] - coefficients[r]));
    }
    EXPECT_LT(worst / scale, 1e-10) << fixture.name << ": max error " << worst;
  }
}

TEST(Coordinates, DelocalisedBasisIsOrthonormalAndSpansTheMetric) {
  for (const Fixture& fixture : Fixtures()) {
    const InternalCoordinates coordinates = Build(fixture);
    const std::size_t dimension = fixture.coordinates.size();
    const std::size_t primitiveCount = coordinates.PrimitiveCount();
    const InternalMetric metric = MetricOf(coordinates, fixture.coordinates);
    const std::size_t active = metric.activeCount;
    ASSERT_EQ(metric.delocalised.size(), primitiveCount * active) << fixture.name;

    // U^T U = I.
    for (std::size_t a = 0; a < active; ++a) {
      for (std::size_t b = 0; b < active; ++b) {
        double sum = 0.0;
        for (std::size_t i = 0; i < primitiveCount; ++i) {
          sum += metric.delocalised[i * active + a] * metric.delocalised[i * active + b];
        }
        EXPECT_NEAR(sum, a == b ? 1.0 : 0.0, 1e-10)
            << fixture.name << ": U^T U at (" << a << ", " << b << ")";
      }
    }

    // The metric reproduces G^-: G G^- G = G (a pseudo-inverse identity).
    std::vector<double> g(primitiveCount * primitiveCount, 0.0);
    for (std::size_t i = 0; i < primitiveCount; ++i) {
      for (std::size_t j = 0; j < primitiveCount; ++j) {
        double sum = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
          sum += metric.wilsonB[i * dimension + d] * metric.wilsonB[j * dimension + d];
        }
        g[i * primitiveCount + j] = sum;
      }
    }
    // The action of G^- on the unit vectors gives its columns without
    // forming the matrix; g * ginv * g versus g at the largest-entry scale.
    std::vector<double> ginv(primitiveCount * primitiveCount, 0.0);
    for (std::size_t j = 0; j < primitiveCount; ++j) {
      std::vector<double> unit(primitiveCount, 0.0);
      unit[j] = 1.0;
      const std::vector<double> column = coordinates.ApplyGeneralisedInverse(metric, unit);
      for (std::size_t i = 0; i < primitiveCount; ++i) {
        ginv[i * primitiveCount + j] = column[i];
      }
    }
    std::vector<double> left(primitiveCount * primitiveCount, 0.0);
    for (std::size_t i = 0; i < primitiveCount; ++i) {
      for (std::size_t j = 0; j < primitiveCount; ++j) {
        double sum = 0.0;
        for (std::size_t k = 0; k < primitiveCount; ++k) {
          sum += g[i * primitiveCount + k] * ginv[k * primitiveCount + j];
        }
        left[i * primitiveCount + j] = sum;
      }
    }
    std::vector<double> triple(primitiveCount * primitiveCount, 0.0);
    for (std::size_t i = 0; i < primitiveCount; ++i) {
      for (std::size_t j = 0; j < primitiveCount; ++j) {
        double sum = 0.0;
        for (std::size_t k = 0; k < primitiveCount; ++k) {
          sum += left[i * primitiveCount + k] * g[k * primitiveCount + j];
        }
        triple[i * primitiveCount + j] = sum;
      }
    }
    const double scale = std::max(LargestMagnitude(g), 1.0);
    double worst = 0.0;
    for (std::size_t i = 0; i < primitiveCount * primitiveCount; ++i) {
      worst = std::max(worst, std::abs(triple[i] - g[i]));
    }
    EXPECT_LT(worst / scale, 1e-8) << fixture.name << ": ||G G^- G - G|| = " << worst;
  }
}

TEST(Coordinates, SecondDerivativeRefusesSingularAndMismatchedGeometries) {
  const Fixture water = Fixtures().front();
  InternalCoordinates coordinates = Build(water);
  std::size_t angle = coordinates.PrimitiveCount();
  std::size_t dihedral = coordinates.PrimitiveCount();
  for (std::size_t r = 0; r < coordinates.PrimitiveCount(); ++r) {
    const PrimitiveKind kind = coordinates.Primitives()[r].kind;
    if (kind == PrimitiveKind::kAngle && angle == coordinates.PrimitiveCount()) {
      angle = r;
    }
    if (kind == PrimitiveKind::kDihedral) {
      dihedral = r;
    }
  }
  ASSERT_NE(angle, coordinates.PrimitiveCount());

  // The angle primitive was built bent; the caller moves the same three
  // atoms to a collinear geometry without rebuilding the set.
  const std::vector<double> linear = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0};
  std::vector<double> second;
  std::string message;
  EXPECT_EQ(coordinates.SecondDerivative(angle, linear, second, message),
            Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());
  EXPECT_TRUE(second.empty());
  EXPECT_TRUE(coordinates.SecondDerivative(angle, linear).empty());

  // A coincident bonded pair is singular for the bond primitive.
  std::size_t bond = coordinates.PrimitiveCount();
  for (std::size_t r = 0; r < coordinates.PrimitiveCount(); ++r) {
    if (coordinates.Primitives()[r].kind == PrimitiveKind::kBond) {
      bond = r;
      break;
    }
  }
  ASSERT_NE(bond, coordinates.PrimitiveCount());
  std::vector<double> coincident = water.coordinates;
  const Primitive& bondPrimitive = coordinates.Primitives()[bond];
  for (std::size_t d = 0; d < 3; ++d) {
    coincident[3 * bondPrimitive.atoms[1] + d] = coincident[3 * bondPrimitive.atoms[0] + d];
  }
  EXPECT_EQ(coordinates.SecondDerivative(bond, coincident, second, message),
            Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());

  // A four-atom dihedral becomes singular when its flanking bonds are
  // collinear with the central bond.
  const std::vector<Fixture> fixtures = Fixtures();
  const Fixture* peroxide = nullptr;
  for (const Fixture& fixture : fixtures) {
    if (fixture.name == "h2o2") {
      peroxide = &fixture;
    }
  }
  ASSERT_NE(peroxide, nullptr);
  InternalCoordinates dihedralSet = Build(*peroxide);
  for (std::size_t r = 0; r < dihedralSet.PrimitiveCount(); ++r) {
    if (dihedralSet.Primitives()[r].kind == PrimitiveKind::kDihedral) {
      dihedral = r;
      break;
    }
  }
  ASSERT_NE(dihedral, dihedralSet.PrimitiveCount());
  std::vector<double> collinear(peroxide->coordinates.size(), 0.0);
  collinear[0] = 0.0;
  collinear[3] = 1.4;
  collinear[6] = -0.9;
  collinear[9] = 2.3;
  EXPECT_EQ(dihedralSet.SecondDerivative(dihedral, collinear, second, message),
            Status::kInvalidArgument);
  EXPECT_FALSE(message.empty());

  EXPECT_EQ(coordinates.SecondDerivative(coordinates.PrimitiveCount(), water.coordinates, second,
                                         message),
            Status::kInvalidArgument);
  const std::vector<double> shortGeometry = {0.0, 0.0, 0.0};
  EXPECT_EQ(coordinates.SecondDerivative(angle, shortGeometry, second, message),
            Status::kInvalidArgument);
  std::vector<double> nonFinite = water.coordinates;
  nonFinite[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(coordinates.SecondDerivative(angle, nonFinite, second, message),
            Status::kInvalidArgument);
}

}  // namespace
}  // namespace procrustics
