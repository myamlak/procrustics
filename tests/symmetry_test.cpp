// The symmetry-seam gates (Y1-Y8): caller-supplied operations on the benzene
// and water force fields, the entry controls, the frame record and the
// symmetry-preserving constraint rows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <numbers>
#include <sstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "force_fields.hpp"
#include "procrustics/optimizer.hpp"

namespace procrustics {
namespace {

constexpr double kAngstromToBohr = 1.8897261246257702;

std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

std::vector<std::array<double, 9>> D6hMatrices() {
  std::vector<std::array<double, 9>> rotations;
  for (int k = 0; k < 6; ++k) {
    const double angle = std::numbers::pi / 3.0 * static_cast<double>(k);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    rotations.push_back({c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0});
    const double nx = std::cos(angle / 2.0);
    const double ny = std::sin(angle / 2.0);
    std::array<double, 9> reflection{};
    for (int r = 0; r < 3; ++r) {
      for (int col = 0; col < 3; ++col) {
        const double n[3] = {nx, ny, 0.0};
        reflection[3 * r + col] = 2.0 * n[r] * n[col] - (r == col ? 1.0 : 0.0);
      }
    }
    rotations.push_back(reflection);
  }
  const std::size_t count = rotations.size();
  for (std::size_t i = 0; i < count; ++i) {
    std::array<double, 9> inverted{};
    for (std::size_t entry = 0; entry < 9; ++entry) {
      inverted[entry] = -rotations[i][entry];
    }
    rotations.push_back(inverted);
  }
  return rotations;
}

std::vector<SymmetryOperation> OperationsFromMatrices(
    const std::vector<std::array<double, 9>>& rotations, std::span<const double> geometry,
    std::size_t atomCount) {
  std::vector<SymmetryOperation> operations;
  for (const std::array<double, 9>& rotation : rotations) {
    SymmetryOperation operation;
    operation.rotation = rotation;
    operation.permutation.resize(atomCount, 0);
    for (std::size_t i = 0; i < atomCount; ++i) {
      double rotated[3] = {0.0, 0.0, 0.0};
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          rotated[r] += rotation[3 * r + c] * geometry[3 * i + static_cast<std::size_t>(c)];
        }
      }
      double best = 1e300;
      std::size_t bestAtom = 0;
      for (std::size_t j = 0; j < atomCount; ++j) {
        double squared = 0.0;
        for (int d = 0; d < 3; ++d) {
          const double difference =
              rotated[d] - geometry[3 * j + static_cast<std::size_t>(d)];
          squared += difference * difference;
        }
        if (squared < best) {
          best = squared;
          bestAtom = j;
        }
      }
      operation.permutation[i] = static_cast<std::uint32_t>(bestAtom);
    }
    operations.push_back(std::move(operation));
  }
  return operations;
}

std::vector<double> ProjectGeometry(const std::vector<SymmetryOperation>& operations,
                                    const std::vector<double>& coordinates) {
  if (operations.empty()) {
    return coordinates;
  }
  std::vector<double> projected(coordinates.size(), 0.0);
  const std::size_t atoms = coordinates.size() / 3;
  for (const SymmetryOperation& operation : operations) {
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const double x[3] = {coordinates[3 * atom], coordinates[3 * atom + 1],
                           coordinates[3 * atom + 2]};
      const std::size_t target =
          3 * static_cast<std::size_t>(operation.permutation[atom]);
      for (int d = 0; d < 3; ++d) {
        double value = 0.0;
        for (int c = 0; c < 3; ++c) {
          value += operation.rotation[3 * d + c] * x[c];
        }
        projected[target + static_cast<std::size_t>(d)] += value;
      }
    }
  }
  const double inverse = 1.0 / static_cast<double>(operations.size());
  for (double& value : projected) {
    value *= inverse;
  }
  return projected;
}

double DeviationFromGroup(const std::vector<SymmetryOperation>& operations,
                          const std::vector<double>& coordinates) {
  const std::vector<double> projected = ProjectGeometry(operations, coordinates);
  double worst = 0.0;
  for (std::size_t i = 0; i < coordinates.size(); ++i) {
    worst = std::max(worst, std::abs(projected[i] - coordinates[i]));
  }
  return worst;
}

std::vector<int> BenzeneAtomicNumbers() {
  std::vector<int> numbers(6, 6);
  numbers.insert(numbers.end(), 6, 1);
  return numbers;
}

std::vector<SymmetryOperation> D6hOperations() {
  return OperationsFromMatrices(D6hMatrices(), testing::BenzeneExact(), 12);
}

std::vector<SymmetryOperation> D2hOperations() {
  const std::vector<std::array<double, 9>> all = D6hMatrices();
  const std::size_t indices[] = {0, 1, 6, 7, 12, 13, 18, 19};
  std::vector<std::array<double, 9>> subset;
  for (std::size_t index : indices) {
    subset.push_back(all[index]);
  }
  return OperationsFromMatrices(subset, testing::BenzeneExact(), 12);
}

double PairDistance(const std::vector<double>& coordinates, std::size_t i, std::size_t j) {
  double squared = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double difference =
        coordinates[3 * i + static_cast<std::size_t>(d)] -
        coordinates[3 * j + static_cast<std::size_t>(d)];
    squared += difference * difference;
  }
  return std::sqrt(squared);
}

Constraint DistanceConstraint(std::uint32_t i, std::uint32_t j, double target) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kDistance;
  constraint.atoms = {i, j, 0, 0};
  constraint.target = target;
  return constraint;
}

Constraint FrozenConstraint(std::uint32_t atom) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kFrozenAtom;
  constraint.atoms = {atom, 0, 0, 0};
  return constraint;
}

TEST(SymmetrySeam, Y1BenzeneStaysD6hAtEveryProfileAndSystem) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  struct ProfileRow {
    Profile profile;
    const char* name;
  };
  const ProfileRow profiles[] = {{Profile::kLoose, "loose"},
                                 {Profile::kDefault, "default"},
                                 {Profile::kTight, "tight"},
                                 {Profile::kVeryTight, "verytight"}};
  const std::pair<Coordinates, const char*> systems[] = {
      {Coordinates::kTric, "tric"},
      {Coordinates::kRedundantInternal, "redundant"},
      {Coordinates::kCartesian, "cartesian"}};
  for (const ProfileRow& row : profiles) {
    for (const auto& [system, systemName] : systems) {
      OptimizerOptions options;
      options.coordinates = system;
      options.profile = row.profile;
      options.maxIterations = 200;
      options.symmetry = operations;
      const OptimizationResult result = Optimize(surface, start, numbers, options);
      ASSERT_EQ(result.status, Status::kOk)
          << row.name << " " << systemName << ": " << result.message;
      const double deviation = DeviationFromGroup(operations, result.coordinates);
      RecordProperty(std::string("y1_") + row.name + "_" + systemName + "_deviation",
                     Scientific(deviation));
      EXPECT_LE(deviation, 1e-12) << row.name << " " << systemName;
      EXPECT_EQ(result.symmetryGroupOrder, 24U) << row.name << " " << systemName;
      EXPECT_TRUE(result.symmetryClosed) << row.name << " " << systemName;
      EXPECT_LE(result.symmetryStartDisplacement, 0.1) << row.name << " " << systemName;
      EXPECT_LE(result.symmetryStartGradientAsymmetry, 1e-10)
          << row.name << " " << systemName;
      EXPECT_LE(result.notes.symmetryCorrectionsAbove1e6, 0U)
          << row.name << " " << systemName;
    }
  }
}

TEST(SymmetrySeam, Y2TheControlWithoutOperationsDriftsOffD6h) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.profile = Profile::kDefault;
  options.maxIterations = 200;
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  const double deviation = DeviationFromGroup(operations, result.coordinates);
  RecordProperty("y2_deviation", Scientific(deviation));
  EXPECT_GT(deviation, 1e-4);
}

TEST(SymmetrySeam, Y3ACorruptedPermutationIsRefusedAtEntry) {
  std::vector<SymmetryOperation> operations = D6hOperations();
  std::vector<std::uint32_t>& permutation = operations[1].permutation;
  std::rotate(permutation.begin(), permutation.end() - 1, permutation.end());
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.symmetry = operations;
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
  EXPECT_FALSE(result.symmetryClosed);
  EXPECT_EQ(result.symmetryGroupOrder, 24U);
  EXPECT_FALSE(result.message.empty());
  EXPECT_EQ(result.surfaceCalls, 0U);
}

TEST(SymmetrySeam, ANonOrthogonalRotationIsRefusedAtEntry) {
  SymmetryOperation operation;
  operation.permutation.resize(12);
  for (std::size_t atom = 0; atom < 12; ++atom) {
    operation.permutation[atom] = static_cast<std::uint32_t>(atom);
  }
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.symmetry = {operation};
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
  EXPECT_FALSE(result.symmetryClosed);
  EXPECT_NE(result.message.find("orthogonal"), std::string::npos) << result.message;
  EXPECT_EQ(result.surfaceCalls, 0U);
}

TEST(SymmetrySeam, Y4AnOffFrameStartIsRefusedAtEntry) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  std::vector<double> start = testing::BenzeneStart();
  for (std::size_t atom = 0; atom < 12; ++atom) {
    start[3 * atom + 1] += 0.5;
  }
  testing::ValenceForceField surface = testing::BenzeneForceField();
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.symmetry = operations;
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
  EXPECT_GT(result.symmetryStartDisplacement, 0.1);
  EXPECT_FALSE(result.message.empty());
  EXPECT_EQ(result.surfaceCalls, 0U);
}

TEST(SymmetrySeam, Y5AnAsymmetricSurfaceIsRefusedAtTheStartGradient) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  {
    testing::ValenceForceField surface = testing::BenzeneForceField();
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kTight;
    options.symmetry = operations;
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    RecordProperty("y5_honest_asymmetry",
                   Scientific(result.symmetryStartGradientAsymmetry));
    EXPECT_LE(result.symmetryStartGradientAsymmetry, 1e-10);
  }
  {
    testing::ValenceForceField surface = testing::BenzeneForceField(1.01);
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kTight;
    options.symmetry = operations;
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    EXPECT_EQ(result.status, Status::kInvalidArgument);
    EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
    RecordProperty("y5_asymmetric_asymmetry",
                   Scientific(result.symmetryStartGradientAsymmetry));
    EXPECT_GT(result.symmetryStartGradientAsymmetry, 1e-6);
    EXPECT_NE(result.message.find("gradient"), std::string::npos) << result.message;
  }
}

TEST(SymmetrySeam, Y6WaterUnderCsKeepsItsPlaneAndRecordsTheFrame) {
  const std::vector<int> numbers = {8, 1, 1};
  const std::vector<double> start = testing::WaterStart();
  testing::ValenceForceField surface = testing::WaterForceField();
  std::vector<SymmetryOperation> operations(2);
  operations[0].rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  operations[0].permutation = {0, 1, 2};
  operations[1].rotation = {-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  operations[1].permutation = {0, 1, 2};
  const std::pair<Coordinates, const char*> systems[] = {
      {Coordinates::kTric, "tric"},
      {Coordinates::kRedundantInternal, "redundant"},
      {Coordinates::kCartesian, "cartesian"}};
  std::array<double, 3> startCentroid{0.0, 0.0, 0.0};
  for (std::size_t atom = 0; atom < 3; ++atom) {
    for (std::size_t d = 0; d < 3; ++d) {
      startCentroid[d] += start[3 * atom + d] / 3.0;
    }
  }
  for (const auto& [system, name] : systems) {
    OptimizerOptions options;
    options.coordinates = system;
    options.profile = Profile::kTight;
    options.symmetry = operations;
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    ASSERT_EQ(result.status, Status::kOk) << name << ": " << result.message;
    double outOfPlane = 0.0;
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    for (std::size_t atom = 0; atom < 3; ++atom) {
      outOfPlane = std::max(outOfPlane, std::abs(result.coordinates[3 * atom]));
      for (std::size_t d = 0; d < 3; ++d) {
        centroid[d] += result.coordinates[3 * atom + d] / 3.0;
      }
    }
    double centroidShift = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
      centroidShift = std::max(centroidShift, std::abs(centroid[d] - startCentroid[d]));
    }
    const double degrees = result.finalRotationAngle * 180.0 / std::numbers::pi;
    RecordProperty(std::string("y6_") + name + "_out_of_plane", Scientific(outOfPlane));
    RecordProperty(std::string("y6_") + name + "_centroid_shift",
                   Scientific(centroidShift));
    RecordProperty(std::string("y6_") + name + "_rotation_degrees", Scientific(degrees));
    EXPECT_LE(outOfPlane, 3e-16) << name;
    // The centroid is preserved by construction; its shift is round-off only.
    EXPECT_LE(centroidShift, 1e-14) << name;
    EXPECT_GT(degrees, 0.0) << name;
    EXPECT_LT(degrees, 0.1) << name;
    ASSERT_EQ(result.finalTranslation.size(), 3U) << name;
  }
}

TEST(SymmetrySeam, LbfgsHonoursTheSymmetrySeam) {
  const std::vector<int> numbers = {8, 1, 1};
  const std::vector<double> start = testing::WaterStart();
  testing::ValenceForceField surface = testing::WaterForceField();
  std::vector<SymmetryOperation> operations(2);
  operations[0].rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  operations[0].permutation = {0, 1, 2};
  operations[1].rotation = {-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  operations[1].permutation = {0, 1, 2};
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesianLbfgs;
  options.profile = Profile::kTight;
  options.symmetry = operations;
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  double outOfPlane = 0.0;
  for (std::size_t atom = 0; atom < 3; ++atom) {
    outOfPlane = std::max(outOfPlane, std::abs(result.coordinates[3 * atom]));
  }
  EXPECT_LE(outOfPlane, 3e-16);
  EXPECT_EQ(result.symmetryGroupOrder, 2U);
  EXPECT_TRUE(result.symmetryClosed);
  EXPECT_LE(result.symmetryStartGradientAsymmetry, 1e-10);
  EXPECT_EQ(result.finalTranslation.size(), 3U);
}

TEST(SymmetrySeam, AProjectedTrialRebuildsItsMetricAtTheProjectedGeometry) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.profile = Profile::kLoose;
  options.maxIterations = 1;
  options.symmetry = operations;
  const std::size_t dimension = start.size();
  options.initialHessian.assign(dimension * dimension, 0.0);
  for (std::size_t i = 0; i < dimension; ++i) {
    const std::size_t atom = i / 3;
    options.initialHessian[i * dimension + i] =
        1.0 + 0.5 * static_cast<double>(atom % 6);
  }
  const OptimizationResult result = Optimize(surface, start, numbers, options);
  ASSERT_FALSE(result.trajectory.empty());
  const StepRecord& first = result.trajectory.front();
  RecordProperty("f1_correction", Scientific(first.symmetryCorrection));
  RecordProperty("f1_max_correction", Scientific(result.symmetryMaxStepCorrection));
  RecordProperty("f1_metric_builds", std::to_string(first.metricBuilds));
  RecordProperty("f1_back_transform_iterations",
                 std::to_string(first.backTransformIterations));
  EXPECT_GT(first.symmetryCorrection, 1e-6);
  EXPECT_GE(result.notes.symmetryCorrectionsAbove1e6, 1U);
  // The first row's build is the start metric, its back-transformation's
  // fresh evaluations, and the metric rebuilt at the projected trial point.
  EXPECT_EQ(first.metricBuilds, first.backTransformIterations + 2U);
}

TEST(SymmetrySeam, Y7AConstraintOrFrozenAtomWithoutAnImageIsRefused) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  {
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kTight;
    options.symmetry = operations;
    options.constraints = {DistanceConstraint(0, 6, 2.10)};
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    EXPECT_EQ(result.status, Status::kInvalidArgument);
    EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
    EXPECT_NE(result.message.find("constraint"), std::string::npos) << result.message;
    EXPECT_EQ(result.surfaceCalls, 0U);
  }
  {
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kTight;
    options.symmetry = operations;
    options.constraints = {FrozenConstraint(6)};
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    EXPECT_EQ(result.status, Status::kInvalidArgument);
    EXPECT_EQ(result.reason, Reason::kSymmetryInconsistent);
    EXPECT_NE(result.message.find("constraint"), std::string::npos) << result.message;
    EXPECT_EQ(result.surfaceCalls, 0U);
  }
}

TEST(SymmetrySeam, Y8ConstraintsThatMapOntoThemselvesConvergeWithSymmetry) {
  const std::vector<SymmetryOperation> operations = D6hOperations();
  const std::vector<int> numbers = BenzeneAtomicNumbers();
  const std::vector<double> start = testing::BenzeneStart();
  testing::ValenceForceField surface = testing::BenzeneForceField();
  {
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kVeryTight;
    options.symmetry = operations;
    std::vector<Constraint> constraints;
    for (std::uint32_t k = 0; k < 6; ++k) {
      constraints.push_back(DistanceConstraint(k, 6 + k, 2.10));
    }
    options.constraints = constraints;
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    const double deviation = DeviationFromGroup(operations, result.coordinates);
    double residual = 0.0;
    for (std::uint32_t k = 0; k < 6; ++k) {
      residual = std::max(
          residual, std::abs(PairDistance(result.coordinates, k, 6 + k) - 2.10));
    }
    RecordProperty("y8_d6h_deviation", Scientific(deviation));
    RecordProperty("y8_d6h_residual", Scientific(residual));
    EXPECT_LE(deviation, 1e-12);
    EXPECT_LE(residual, 1e-10);
    EXPECT_EQ(result.constraintForces.size(), 6U);
  }
  {
    const std::vector<SymmetryOperation> d2h = D2hOperations();
    ASSERT_EQ(d2h.size(), 8U);
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kVeryTight;
    options.symmetry = d2h;
    options.constraints = {DistanceConstraint(0, 6, 2.10), DistanceConstraint(3, 9, 2.10)};
    const OptimizationResult result = Optimize(surface, start, numbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    const double deviation = DeviationFromGroup(d2h, result.coordinates);
    const double residual =
        std::max(std::abs(PairDistance(result.coordinates, 0, 6) - 2.10),
                 std::abs(PairDistance(result.coordinates, 3, 9) - 2.10));
    RecordProperty("y8_d2h_deviation", Scientific(deviation));
    RecordProperty("y8_d2h_residual", Scientific(residual));
    EXPECT_LE(deviation, 1e-12);
    EXPECT_LE(residual, 1e-10);
    EXPECT_EQ(result.constraintForces.size(), 2U);
  }
}

}  // namespace
}  // namespace procrustics
