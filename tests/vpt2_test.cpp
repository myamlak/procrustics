// VPT2 and GVPT2 gates: analytic Morse, independent reference, resonances,
// Coriolis control and step convergence.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "model_surfaces.hpp"
#include "procrustics/harmonic.hpp"
#include "procrustics/surface.hpp"
#include "procrustics/vpt2.hpp"

namespace procrustics {
namespace {

std::string Scientific(double value) {
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(3) << value;
  return stream.str();
}

void ExpectRelative(double actual, double expected, double tolerance) {
  const double scale = std::abs(expected);
  EXPECT_LE(std::abs(actual - expected), tolerance * scale)
      << "actual " << actual << " expected " << expected;
}

void ExpectNearList(const std::vector<double>& actual,
                    std::initializer_list<double> expected, double tolerance = 1e-6) {
  ASSERT_EQ(actual.size(), expected.size());
  std::size_t index = 0;
  for (double value : expected) {
    EXPECT_NEAR(actual[index], value, tolerance) << "entry " << index;
    ++index;
  }
}

// The synthetic fixtures and their reference numbers come from
// tests/vpt2_reference.py, an independent implementation of the published
// VPT2 formulas and a dense Fock-space contact transformation.
using Phi3Table = std::map<std::tuple<int, int, int>, double>;
using Phi4Table = std::map<std::tuple<int, int, int, int>, double>;

/// A synthetic nonlinear harmonic analysis with chosen normal modes, paired
/// with dimensionless normal-coordinate force constants in cm^-1. The force
/// constants are converted to Hartree in mass-weighted coordinates so the
/// VPT2 conversion back to dimensionless cm^-1 is exercised.
struct SyntheticVpt2Fixture {
  HarmonicData harmonic;
  CubicQuarticResult forceConstants;
  std::vector<double> phi3;      ///< Dimensionless Phi_ijk, cm^-1.
  std::vector<double> phi4Semi;  ///< Dimensionless Phi_abcc, cm^-1.
};

std::tuple<int, int, int> SortedKey3(int i, int j, int k) {
  std::array<int, 3> values = {i, j, k};
  std::sort(values.begin(), values.end());
  return {values[0], values[1], values[2]};
}

std::tuple<int, int, int, int> SortedKey4(int i, int j, int k, int l) {
  std::array<int, 4> values = {i, j, k, l};
  std::sort(values.begin(), values.end());
  return {values[0], values[1], values[2], values[3]};
}

SyntheticVpt2Fixture BuildSyntheticFixture(const std::vector<double>& omegaCm,
                                           const std::array<double, 3>& rotationalConstants,
                                           const std::vector<double>& normalModes,
                                           const Phi3Table& phi3Table,
                                           const Phi4Table& phi4Table) {
  const std::size_t m = omegaCm.size();
  SyntheticVpt2Fixture fixture;
  HarmonicData& harmonic = fixture.harmonic;
  harmonic.atomCount = 3;
  harmonic.vibrationalModeCount = m;
  harmonic.linear = false;
  harmonic.frequencies = omegaCm;
  harmonic.frequenciesHartree.resize(m);
  harmonic.eigenvalues.resize(m);
  for (std::size_t i = 0; i < m; ++i) {
    harmonic.frequenciesHartree[i] = omegaCm[i] / kWavenumbersPerHartree;
    harmonic.eigenvalues[i] =
        harmonic.frequenciesHartree[i] * harmonic.frequenciesHartree[i];
  }
  harmonic.imaginary.assign(m, false);
  harmonic.imaginaryModeCount = 0;
  harmonic.normalModes = normalModes;
  harmonic.normalToCartesian.assign(9 * m, 0.0);
  harmonic.principalAxes = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  harmonic.principalMoments = {1.0, 2.0, 3.0};
  harmonic.rotationalConstants = rotationalConstants;

  fixture.phi3.assign(m * m * m, 0.0);
  fixture.phi4Semi.assign(m * m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < m; ++k) {
        fixture.phi3[(i * m + j) * m + k] =
            phi3Table.at(SortedKey3(static_cast<int>(i), static_cast<int>(j),
                                    static_cast<int>(k)));
        const auto key = SortedKey4(static_cast<int>(i), static_cast<int>(j),
                                    static_cast<int>(k), static_cast<int>(k));
        fixture.phi4Semi[(i * m + j) * m + k] = phi4Table.at(key);
      }
    }
  }

  CubicQuarticResult& constants = fixture.forceConstants;
  constants.modeCount = m;
  constants.cubic.assign(m * m * m, 0.0);
  constants.quartic.assign(m * m, 0.0);
  constants.quarticSemiDiagonal.assign(m * m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < m; ++k) {
        const std::size_t index = (i * m + j) * m + k;
        const double omegaProduct =
            std::sqrt(harmonic.frequenciesHartree[i] * harmonic.frequenciesHartree[j] *
                      harmonic.frequenciesHartree[k]);
        constants.cubic[index] =
            fixture.phi3[index] * omegaProduct / kWavenumbersPerHartree;
        const double quarticProduct =
            std::sqrt(harmonic.frequenciesHartree[i] * harmonic.frequenciesHartree[j]) *
            harmonic.frequenciesHartree[k];
        constants.quarticSemiDiagonal[index] =
            fixture.phi4Semi[index] * quarticProduct / kWavenumbersPerHartree;
      }
    }
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < m; ++j) {
      constants.quartic[i * m + j] = constants.quarticSemiDiagonal[(i * m + i) * m + j];
    }
  }
  return fixture;
}

std::vector<double> NonzeroCoriolisModes(std::size_t m) {
  std::vector<double> modes(9 * m, 0.0);
  for (std::size_t k = 0; k < std::min<std::size_t>(m, 3); ++k) {
    modes[k * m + k] = 1.0;
  }
  return modes;
}

std::vector<double> ZeroCoriolisModes(std::size_t m) {
  std::vector<double> modes(9 * m, 0.0);
  for (std::size_t k = 0; k < m; ++k) {
    modes[(3 * k) * m + k] = 1.0;
  }
  return modes;
}

/// A diatomic Morse oscillator along z, with the bond potential
/// V(r) = D [(1 - exp(-a (r - r0)))^2 - 1].
class DiatomicMorseSurface final : public Surface {
 public:
  DiatomicMorseSurface(double dissociationEnergy, double rangeParameter,
                       double equilibriumLength)
      : _dissociation(dissociationEnergy),
        _range(rangeParameter),
        _equilibrium(equilibriumLength) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (coordinates.size() != 6) {
      message = "diatomic Morse: six coordinates expected";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "diatomic Morse: empty request";
      return Status::kInvalidArgument;
    }
    const double delta = coordinates[5] - coordinates[2] - _equilibrium;
    const double w = std::exp(-_range * delta);
    const double first = 2.0 * _dissociation * _range * w * (1.0 - w);
    const double second = 2.0 * _dissociation * _range * _range * w * (2.0 * w - 1.0);
    point = SurfacePoint{};
    point.energy = _dissociation * (w * w - 2.0 * w);
    point.converged = true;
    point.fulfilled = Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient.assign(6, 0.0);
      point.gradient[2] = -first;
      point.gradient[5] = first;
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      point.hessian.assign(36, 0.0);
      point.hessian[2 * 6 + 2] = second;
      point.hessian[2 * 6 + 5] = -second;
      point.hessian[5 * 6 + 2] = -second;
      point.hessian[5 * 6 + 5] = second;
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

  double ForceConstant() const noexcept { return 2.0 * _dissociation * _range * _range; }
  double ThirdDerivative() const noexcept {
    return -6.0 * _dissociation * _range * _range * _range;
  }
  double FourthDerivative() const noexcept {
    return 14.0 * _dissociation * _range * _range * _range * _range;
  }

 private:
  double _dissociation;
  double _range;
  double _equilibrium;
};

CubicQuarticResult AnalyticDiatomicMorseConstants(const HarmonicData& harmonic,
                                                  const DiatomicMorseSurface& surface) {
  const double bondScale = harmonic.normalToCartesian[5] - harmonic.normalToCartesian[2];
  CubicQuarticResult result;
  result.modeCount = 1;
  result.step = 0.0;
  result.hessianCalls = 0;
  result.cubic = {surface.ThirdDerivative() * bondScale * bondScale * bondScale};
  result.quartic = {surface.FourthDerivative() * std::pow(bondScale, 4)};
  result.quarticSemiDiagonal = result.quartic;
  return result;
}

TEST(Vpt2, DiatomicMorseIsExactFromItsAnalyticForceConstants) {
  const double mass0 = 1.00782503223;
  const double mass1 = 15.99491461957;
  const double r0 = 1.81;
  const double dissociation = 0.12;
  const double range = 1.05;
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, r0};
  const std::vector<double> masses = {mass0, mass1};
  DiatomicMorseSurface surface(dissociation, range, r0);
  SurfacePoint centre;
  std::string message;
  ASSERT_EQ(surface.Evaluate(coordinates, Request::kEnergy | Request::kHessian, centre, message),
            Status::kOk)
      << message;
  HarmonicData harmonic;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, centre.hessian, harmonic, message),
            Status::kOk)
      << message;
  ASSERT_EQ(harmonic.vibrationalModeCount, 1U);
  const double reducedMass =
      mass0 * mass1 / (mass0 + mass1) * kAtomicMassUnitToElectronMass;
  const double omegaHartree = std::sqrt(surface.ForceConstant() / reducedMass);
  const double anharmonicityHartree = range * range / (2.0 * reducedMass);
  const double harmonicCm = omegaHartree * kWavenumbersPerHartree;
  const double anharmonicityCm = anharmonicityHartree * kWavenumbersPerHartree;
  const double expectedFundamental = harmonicCm - 2.0 * anharmonicityCm;
  const double expectedZeroPoint = 0.5 * harmonicCm - 0.25 * anharmonicityCm;

  const CubicQuarticResult forceConstants = AnalyticDiatomicMorseConstants(harmonic, surface);
  Vpt2Options options;
  const Vpt2Result result = ComputeVpt2(harmonic, forceConstants, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  ASSERT_EQ(result.modeCount, 1U);
  ExpectRelative(result.chi[0], -anharmonicityCm, 1e-10);
  ExpectRelative(result.fundamentalsDeperturbed[0], expectedFundamental, 1e-8);
  ExpectRelative(result.zeroPointEnergy, expectedZeroPoint, 1e-8);
  ExpectRelative(result.zeroPointEnergyHartree, expectedZeroPoint / kWavenumbersPerHartree,
                 1e-8);
  RecordProperty("morse_harmonic_cm", Scientific(harmonicCm));
  RecordProperty("morse_anharmonicity_cm", Scientific(anharmonicityCm));
  RecordProperty("morse_fundamental_cm", Scientific(result.fundamentals[0]));
  RecordProperty("morse_fundamental_error_cm",
                 Scientific(result.fundamentals[0] - expectedFundamental));
  RecordProperty("morse_zpe_error_cm", Scientific(result.zeroPointEnergy - expectedZeroPoint));
}

TEST(Vpt2, BentSeparableMorsePureVibrationalLimitIsExact) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const std::array<double, 3> dissociation = {0.12, 0.09, 0.07};
  const std::array<double, 3> range = {0.04, 0.035, 0.03};
  const double bond = 1.8;
  const double angle = 104.5 * std::numbers::pi / 180.0;
  const std::array<double, 9> geometry = {0.0, 0.0, 0.0,
                                          bond, 0.0, 0.0,
                                          bond * std::cos(angle),
                                          bond * std::sin(angle), 0.0};
  const testing::SeparableMorseSurface model(massesElectron, geometry, dissociation, range);
  const std::vector<double> coordinates(geometry.begin(), geometry.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = model.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  const std::size_t m = harmonic.vibrationalModeCount;
  ASSERT_EQ(m, 3U);
  ASSERT_FALSE(harmonic.linear);

  std::array<std::size_t, 3> matched{};
  std::array<double, 3> signs{};
  for (std::size_t k = 0; k < m; ++k) {
    double best = 0.0;
    std::size_t bestIndex = 0;
    for (std::size_t s = 0; s < 3; ++s) {
      double overlap = 0.0;
      for (std::size_t i = 0; i < 9; ++i) {
        overlap += harmonic.normalModes[i * m + k] * model.Modes()[s][i];
      }
      if (std::abs(overlap) > std::abs(best)) {
        best = overlap;
        bestIndex = s;
      }
    }
    ASSERT_NEAR(std::abs(best), 1.0, 1e-12);
    matched[k] = bestIndex;
    signs[k] = best >= 0.0 ? 1.0 : -1.0;
  }
  CubicQuarticResult forceConstants;
  forceConstants.modeCount = m;
  forceConstants.cubic.assign(m * m * m, 0.0);
  forceConstants.quartic.assign(m * m, 0.0);
  forceConstants.quarticSemiDiagonal.assign(m * m * m, 0.0);
  std::array<double, 3> harmonicCm{};
  std::array<double, 3> anharmonicityCm{};
  for (std::size_t k = 0; k < m; ++k) {
    const std::size_t s = matched[k];
    harmonicCm[k] = model.HarmonicFrequencies()[s] * kWavenumbersPerHartree;
    anharmonicityCm[k] = model.Anharmonicities()[s] * kWavenumbersPerHartree;
    forceConstants.cubic[(k * m + k) * m + k] =
        -6.0 * dissociation[s] * range[s] * range[s] * range[s] * signs[k];
    forceConstants.quarticSemiDiagonal[(k * m + k) * m + k] =
        14.0 * dissociation[s] * range[s] * range[s] * range[s] * range[s];
    forceConstants.quartic[k * m + k] =
        forceConstants.quarticSemiDiagonal[(k * m + k) * m + k];
  }
  // The separable Morse potential is not rotationally invariant; zero
  // rotational constants isolate the pure vibrational Watson limit in which
  // every mode is an exact one-dimensional Morse oscillator.
  harmonic.rotationalConstants = {0.0, 0.0, 0.0};
  Vpt2Options options;
  const Vpt2Result result = ComputeVpt2(harmonic, forceConstants, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_TRUE(result.resonances.empty());
  double expectedZeroPoint = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    ExpectRelative(result.chi[i * m + i], -anharmonicityCm[i], 1e-8);
    ExpectRelative(result.fundamentals[i], harmonicCm[i] - 2.0 * anharmonicityCm[i], 1e-8);
    ExpectRelative(result.overtones[i], 2.0 * harmonicCm[i] - 6.0 * anharmonicityCm[i], 1e-8);
    expectedZeroPoint += 0.5 * harmonicCm[i] - 0.25 * anharmonicityCm[i];
    for (std::size_t j = i + 1; j < m; ++j) {
      EXPECT_NEAR(result.chi[i * m + j], 0.0, 1e-8);
      EXPECT_NEAR(result.combinations[i * m + j],
                  (harmonicCm[i] - 2.0 * anharmonicityCm[i]) +
                      (harmonicCm[j] - 2.0 * anharmonicityCm[j]),
                  1e-7);
    }
  }
  EXPECT_NEAR(result.chi0, 0.0, 1e-8);
  ExpectRelative(result.zeroPointEnergy, expectedZeroPoint, 1e-8);
  RecordProperty("bent_morse_fundamental0_cm", Scientific(result.fundamentals[0]));
  RecordProperty("bent_morse_zpe_cm", Scientific(result.zeroPointEnergy));
}

TEST(Vpt2, DiatomicMorseFiniteDifferencePipelineConverges) {
  const double mass0 = 1.00782503223;
  const double mass1 = 15.99491461957;
  const double r0 = 1.81;
  const double dissociation = 0.12;
  const double range = 1.05;
  const std::vector<double> coordinates = {0.0, 0.0, 0.0, 0.0, 0.0, r0};
  const std::vector<double> masses = {mass0, mass1};
  DiatomicMorseSurface surface(dissociation, range, r0);
  SurfacePoint centre;
  std::string message;
  ASSERT_EQ(surface.Evaluate(coordinates, Request::kEnergy | Request::kHessian, centre, message),
            Status::kOk)
      << message;
  HarmonicData harmonic;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, centre.hessian, harmonic, message),
            Status::kOk)
      << message;
  const double reducedMass =
      mass0 * mass1 / (mass0 + mass1) * kAtomicMassUnitToElectronMass;
  const double omegaHartree = std::sqrt(surface.ForceConstant() / reducedMass);
  const double anharmonicityHartree = range * range / (2.0 * reducedMass);
  const double expectedFundamental =
      (omegaHartree - 2.0 * anharmonicityHartree) * kWavenumbersPerHartree;

  const double steps[2] = {0.4, 0.2};
  std::array<double, 2> values{};
  for (std::size_t index = 0; index < 2; ++index) {
    CubicQuarticOptions cubicOptions;
    cubicOptions.step = steps[index];
    CubicQuarticResult forceConstants;
    ASSERT_EQ(ComputeCubicQuarticForceConstants(surface, coordinates, harmonic, cubicOptions,
                                                forceConstants, message),
              Status::kOk)
        << message;
    Vpt2Options options;
    const Vpt2Result result = ComputeVpt2(harmonic, forceConstants, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    values[index] = result.fundamentalsDeperturbed[0];
    RecordProperty("morse_fd_step_" + std::to_string(index) + "_fundamental_cm",
                   Scientific(values[index]));
    RecordProperty("morse_fd_step_" + std::to_string(index) + "_error_cm",
                   Scientific(values[index] - expectedFundamental));
    EXPECT_LT(std::abs(values[index] - expectedFundamental), 0.5);
    if (index > 0) {
      EXPECT_LT(std::abs(values[index] - values[index - 1]), 0.5);
    }
  }
}

SyntheticVpt2Fixture NonlinearReferenceFixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 150.0}, {{0, 0, 1}, -90.0}, {{0, 0, 2}, 60.0},
      {{0, 1, 1}, 210.0}, {{0, 1, 2}, -140.0}, {{0, 2, 2}, 100.0},
      {{1, 1, 1}, -320.0}, {{1, 1, 2}, 80.0}, {{1, 2, 2}, -45.0},
      {{2, 2, 2}, 260.0}};
  const Phi4Table phi4 = {
      {{0, 0, 0, 0}, 300.0}, {{0, 0, 0, 1}, 80.0}, {{0, 0, 0, 2}, -40.0},
      {{0, 0, 1, 1}, 150.0}, {{0, 0, 1, 2}, 55.0}, {{0, 0, 2, 2}, -120.0},
      {{0, 1, 1, 1}, -30.0}, {{0, 1, 1, 2}, 65.0}, {{0, 1, 2, 2}, 90.0},
      {{0, 2, 2, 2}, 45.0}, {{1, 1, 1, 1}, 400.0}, {{1, 1, 1, 2}, -110.0},
      {{1, 1, 2, 2}, -160.0}, {{1, 2, 2, 2}, 70.0}, {{2, 2, 2, 2}, 330.0}};
  return BuildSyntheticFixture({3900.0, 3657.0, 1595.0}, {27.9, 14.5, 9.3},
                               NonzeroCoriolisModes(3), phi3, phi4);
}

SyntheticVpt2Fixture FermiType1Fixture() {
  const Phi3Table phi3 = {{{0, 0, 0}, 80.0},
                          {{0, 0, 1}, 70.0},
                          {{0, 1, 1}, 300.0},
                          {{1, 1, 1}, -120.0}};
  const Phi4Table phi4 = {{{0, 0, 0, 0}, 400.0},
                          {{0, 0, 0, 1}, 50.0},
                          {{0, 0, 1, 1}, 180.0},
                          {{0, 1, 1, 1}, -70.0},
                          {{1, 1, 1, 1}, 250.0}};
  return BuildSyntheticFixture({2030.0, 1000.0}, {15.0, 10.0, 7.0},
                               ZeroCoriolisModes(2), phi3, phi4);
}

SyntheticVpt2Fixture FermiType2Fixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 100.0}, {{0, 0, 1}, 70.0},  {{0, 0, 2}, -40.0},
      {{0, 1, 1}, 80.0},  {{0, 1, 2}, 250.0}, {{0, 2, 2}, 60.0},
      {{1, 1, 1}, -150.0}, {{1, 1, 2}, 90.0}, {{1, 2, 2}, -50.0},
      {{2, 2, 2}, 120.0}};
  const Phi4Table phi4 = {
      {{0, 0, 0, 0}, 350.0}, {{0, 0, 0, 1}, 60.0},  {{0, 0, 0, 2}, -30.0},
      {{0, 0, 1, 1}, 160.0}, {{0, 0, 1, 2}, 45.0},  {{0, 0, 2, 2}, -110.0},
      {{0, 1, 1, 1}, -40.0}, {{0, 1, 1, 2}, 75.0},  {{0, 1, 2, 2}, 85.0},
      {{0, 2, 2, 2}, 55.0},  {{1, 1, 1, 1}, 420.0}, {{1, 1, 1, 2}, -100.0},
      {{1, 1, 2, 2}, -150.0}, {{1, 2, 2, 2}, 65.0}, {{2, 2, 2, 2}, 310.0}};
  return BuildSyntheticFixture({2530.0, 1320.0, 1200.0}, {20.0, 12.0, 8.0},
                               ZeroCoriolisModes(3), phi3, phi4);
}

SyntheticVpt2Fixture DarlingDennison11Fixture() {
  const Phi3Table phi3 = {{{0, 0, 0}, 200.0},
                          {{0, 0, 1}, 120.0},
                          {{0, 1, 1}, 90.0},
                          {{1, 1, 1}, 180.0}};
  const Phi4Table phi4 = {{{0, 0, 0, 0}, 300.0},
                          {{0, 0, 0, 1}, 300.0},
                          {{0, 0, 1, 1}, 500.0},
                          {{0, 1, 1, 1}, 250.0},
                          {{1, 1, 1, 1}, 350.0}};
  return BuildSyntheticFixture({2000.0, 1980.0}, {15.0, 10.0, 7.0},
                               NonzeroCoriolisModes(2), phi3, phi4);
}

SyntheticVpt2Fixture DarlingDennison22Fixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 120.0}, {{0, 0, 1}, 50.0},  {{0, 0, 2}, -35.0},
      {{0, 1, 1}, 70.0},  {{0, 1, 2}, 60.0},  {{0, 2, 2}, -25.0},
      {{1, 1, 1}, -140.0}, {{1, 1, 2}, 45.0}, {{1, 2, 2}, 30.0},
      {{2, 2, 2}, 100.0}};
  const Phi4Table phi4 = {
      {{0, 0, 0, 0}, 350.0}, {{0, 0, 0, 1}, 70.0},  {{0, 0, 0, 2}, -20.0},
      {{0, 0, 1, 1}, 170.0}, {{0, 0, 1, 2}, 40.0},  {{0, 0, 2, 2}, -90.0},
      {{0, 1, 1, 1}, -50.0}, {{0, 1, 1, 2}, 600.0}, {{0, 1, 2, 2}, 80.0},
      {{0, 2, 2, 2}, 35.0},  {{1, 1, 1, 1}, 400.0}, {{1, 1, 1, 2}, -80.0},
      {{1, 1, 2, 2}, -130.0}, {{1, 2, 2, 2}, 60.0}, {{2, 2, 2, 2}, 300.0}};
  return BuildSyntheticFixture({2400.0, 2000.0, 1590.0}, {20.0, 12.0, 8.0},
                               ZeroCoriolisModes(3), phi3, phi4);
}

SyntheticVpt2Fixture ExactFermi1Fixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 0.0}, {{0, 0, 1}, 0.0}, {{0, 1, 1}, 80.0}, {{1, 1, 1}, 0.0}};
  const Phi4Table phi4 = {{{0, 0, 0, 0}, 0.0},
                          {{0, 0, 0, 1}, 0.0},
                          {{0, 0, 1, 1}, 0.0},
                          {{0, 1, 1, 1}, 0.0},
                          {{1, 1, 1, 1}, 0.0}};
  return BuildSyntheticFixture({1950.0, 1000.0}, {0.0, 0.0, 0.0},
                               ZeroCoriolisModes(2), phi3, phi4);
}

SyntheticVpt2Fixture ExactFermi2Fixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 0.0}, {{0, 0, 1}, 0.0}, {{0, 0, 2}, 0.0},
      {{0, 1, 1}, 0.0}, {{0, 1, 2}, 80.0}, {{0, 2, 2}, 0.0},
      {{1, 1, 1}, 0.0}, {{1, 1, 2}, 0.0}, {{1, 2, 2}, 0.0},
      {{2, 2, 2}, 0.0}};
  const Phi4Table phi4 = {
      {{0, 0, 0, 0}, 0.0}, {{0, 0, 0, 1}, 0.0}, {{0, 0, 0, 2}, 0.0},
      {{0, 0, 1, 1}, 0.0}, {{0, 0, 1, 2}, 0.0}, {{0, 0, 2, 2}, 0.0},
      {{0, 1, 1, 1}, 0.0}, {{0, 1, 1, 2}, 0.0}, {{0, 1, 2, 2}, 0.0},
      {{0, 2, 2, 2}, 0.0}, {{1, 1, 1, 1}, 0.0}, {{1, 1, 1, 2}, 0.0},
      {{1, 1, 2, 2}, 0.0}, {{1, 2, 2, 2}, 0.0}, {{2, 2, 2, 2}, 0.0}};
  return BuildSyntheticFixture({1950.0, 1100.0, 845.0}, {0.0, 0.0, 0.0},
                               ZeroCoriolisModes(3), phi3, phi4);
}

SyntheticVpt2Fixture CombinedResonanceFixture() {
  const Phi3Table phi3 = {
      {{0, 0, 0}, 110.0}, {{0, 0, 1}, 60.0},  {{0, 0, 2}, 40.0},
      {{0, 1, 1}, 70.0},  {{0, 1, 2}, 50.0},  {{0, 2, 2}, 300.0},
      {{1, 1, 1}, -130.0}, {{1, 1, 2}, -45.0}, {{1, 2, 2}, 0.0},
      {{2, 2, 2}, 140.0}};
  const Phi4Table phi4 = {
      {{0, 0, 0, 0}, 360.0}, {{0, 0, 0, 1}, 200.0}, {{0, 0, 0, 2}, -30.0},
      {{0, 0, 1, 1}, 450.0}, {{0, 0, 1, 2}, 40.0},  {{0, 0, 2, 2}, -80.0},
      {{0, 1, 1, 1}, 220.0}, {{0, 1, 1, 2}, 55.0},  {{0, 1, 2, 2}, 70.0},
      {{0, 2, 2, 2}, 30.0},  {{1, 1, 1, 1}, 380.0}, {{1, 1, 1, 2}, -60.0},
      {{1, 1, 2, 2}, -120.0}, {{1, 2, 2, 2}, 50.0}, {{2, 2, 2, 2}, 280.0}};
  return BuildSyntheticFixture({2000.0, 1985.0, 1005.0}, {18.0, 11.0, 7.5},
                               NonzeroCoriolisModes(3), phi3, phi4);
}

TEST(Vpt2, NonlinearReferenceMatchesIndependentNumpy) {
  const SyntheticVpt2Fixture fixture = NonlinearReferenceFixture();
  Vpt2Options options;
  const Vpt2Result result = ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  ASSERT_EQ(result.modeCount, 3U);
  ASSERT_EQ(result.chi.size(), 9U);
  ASSERT_EQ(result.combinations.size(), 9U);
  // Reference values from tests/vpt2_reference.py.
  const double expectedChi[9] = {
      17.6352001528156, 45.9572193678735, 8.0071700629995,
      45.9572193678735, 20.4614878587677, 30.6225615018314,
      8.0071700629995, 30.6225615018314, 15.1914674893086};
  for (std::size_t index = 0; index < 9; ++index) {
    EXPECT_NEAR(result.chi[index], expectedChi[index], 1e-6) << "chi " << index;
  }
  EXPECT_NEAR(result.chi0, -23.0025148045586, 1e-6);
  EXPECT_NEAR(result.zeroPointEnergyHarmonic, 4576.0, 1e-9);
  EXPECT_NEAR(result.zeroPointEnergy, 4587.46626180384, 1e-6);
  EXPECT_NEAR(result.zeroPointEnergyHartree, 4587.46626180384 / kWavenumbersPerHartree,
              1e-12);
  const double expectedFundamental[3] = {3962.25259502107, 3736.21286615239,
                                         1644.69780076103};
  const double expectedOvertone[3] = {7959.77559034777, 7513.34870802231,
                                      3319.77853650068};
  const double expectedCombination[3] = {7744.42268054133, 5614.9575658451,
                                         5411.53322841525};
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(result.fundamentalsDeperturbed[i], expectedFundamental[i], 1e-6);
    EXPECT_NEAR(result.fundamentals[i], expectedFundamental[i], 1e-6);
    EXPECT_NEAR(result.overtonesDeperturbed[i], expectedOvertone[i], 1e-6);
    EXPECT_NEAR(result.overtones[i], expectedOvertone[i], 1e-6);
  }
  EXPECT_NEAR(result.combinations[0 * 3 + 1], expectedCombination[0], 1e-6);
  EXPECT_NEAR(result.combinations[1 * 3 + 0], expectedCombination[0], 1e-6);
  EXPECT_NEAR(result.combinations[0 * 3 + 2], expectedCombination[1], 1e-6);
  EXPECT_NEAR(result.combinations[1 * 3 + 2], expectedCombination[2], 1e-6);
  EXPECT_TRUE(result.resonances.empty());
  EXPECT_EQ(result.fermiWindow, options.fermiWindow);
  EXPECT_EQ(result.fermiMartinThreshold, options.fermiMartinThreshold);
  EXPECT_EQ(result.darlingDennisonWindow, options.darlingDennisonWindow);
  EXPECT_EQ(result.darlingDennisonThreshold, options.darlingDennisonThreshold);
  RecordProperty("chi01_with_coriolis", Scientific(result.chi[1]));
  RecordProperty("fundamental0_with_coriolis", Scientific(result.fundamentals[0]));
}

TEST(Vpt2, CoriolisDropControlFails) {
  const SyntheticVpt2Fixture fixture = NonlinearReferenceFixture();
  Vpt2Options options;
  const Vpt2Result full = ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(full.status, Status::kOk) << full.message;
  HarmonicData withoutRotation = fixture.harmonic;
  withoutRotation.rotationalConstants = {0.0, 0.0, 0.0};
  const Vpt2Result dropped =
      ComputeVpt2(withoutRotation, fixture.forceConstants, options);
  ASSERT_EQ(dropped.status, Status::kOk) << dropped.message;
  // Reference values without the rotational terms from tests/vpt2_reference.py.
  EXPECT_NEAR(dropped.chi[0 * 3 + 1], 27.3187153608059, 1e-6);
  EXPECT_NEAR(dropped.chi[0 * 3 + 2], -33.3775035966742, 1e-6);
  EXPECT_NEAR(dropped.chi[1 * 3 + 2], -45.5148594274981, 1e-6);
  EXPECT_NEAR(dropped.chi0, 15.7724851954414, 1e-6);
  ExpectNearList(dropped.fundamentals,
                 {3932.2410061877, 3688.82490368419, 1585.93675346653});
  // The diagonals carry no rotational terms, so only the off-diagonal
  // constants and the zero-point constant move.
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(dropped.chi[i * 3 + i], full.chi[i * 3 + i]);
  }
  const double chiDifference = std::abs(full.chi[0 * 3 + 1] - dropped.chi[0 * 3 + 1]);
  const double fundamentalDifference =
      std::abs(full.fundamentals[0] - dropped.fundamentals[0]);
  EXPECT_GT(chiDifference, 10.0);
  EXPECT_GT(fundamentalDifference, 10.0);
  RecordProperty("chi01_without_coriolis", Scientific(dropped.chi[1]));
  RecordProperty("chi01_coriolis_difference", Scientific(chiDifference));
  RecordProperty("fundamental0_coriolis_difference", Scientific(fundamentalDifference));
}

TEST(Vpt2, NoResonanceLimitEqualsPlainVpt2Exactly) {
  const SyntheticVpt2Fixture fixture = NonlinearReferenceFixture();
  Vpt2Options plainOptions;
  const Vpt2Result plain =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, plainOptions);
  ASSERT_EQ(plain.status, Status::kOk) << plain.message;
  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  EXPECT_TRUE(variational.resonances.empty());
  EXPECT_EQ(variational.chi, plain.chi);
  EXPECT_EQ(variational.chi0, plain.chi0);
  EXPECT_EQ(variational.zeroPointEnergy, plain.zeroPointEnergy);
  EXPECT_EQ(variational.fundamentalsDeperturbed, plain.fundamentalsDeperturbed);
  EXPECT_EQ(variational.fundamentals, plain.fundamentals);
  EXPECT_EQ(variational.overtones, plain.overtones);
  EXPECT_EQ(variational.combinations, plain.combinations);
}

TEST(Vpt2, FermiType1DeperturbationAndVariationalTreatment) {
  const SyntheticVpt2Fixture fixture = FermiType1Fixture();
  Vpt2Options options;
  const Vpt2Result deperturbed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(deperturbed.status, Status::kOk) << deperturbed.message;
  ASSERT_EQ(deperturbed.resonances.size(), 1U);
  const Vpt2Resonance& resonance = deperturbed.resonances[0];
  EXPECT_EQ(resonance.kind, Vpt2ResonanceKind::kFermiType1);
  EXPECT_EQ(resonance.leftModes, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(resonance.rightModes, (std::vector<std::uint32_t>{1, 1}));
  EXPECT_DOUBLE_EQ(resonance.harmonicGap, 30.0);
  EXPECT_NEAR(resonance.coupling, 75.0, 1e-9);
  EXPECT_NEAR(resonance.martin, 1171.875, 1e-9);
  EXPECT_NEAR(deperturbed.chi0, 1.434351953585136, 1e-6);
  EXPECT_NEAR(deperturbed.chi[0], 24.078871767006746, 1e-6);
  EXPECT_NEAR(deperturbed.chi[1], 41.03156087041237, 1e-6);
  EXPECT_NEAR(deperturbed.chi[3], 7.885237259959172, 1e-6);
  ExpectNearList(deperturbed.fundamentals,
                 {2098.67352396922, 1036.2862549551246});
  ExpectNearList(deperturbed.overtones,
                 {4245.504791472453, 2088.3429844301672});
  EXPECT_NEAR(deperturbed.combinations[1], 3175.991339794757, 1e-6);
  EXPECT_NEAR(deperturbed.zeroPointEnergy, 1534.683269427930, 1e-6);

  Vpt2Options plainOptions;
  plainOptions.deperturbFermi = false;
  const Vpt2Result plain =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, plainOptions);
  ASSERT_EQ(plain.status, Status::kOk) << plain.message;
  EXPECT_TRUE(plain.resonances.empty());
  EXPECT_NEAR(plain.chi[1], 416.03156087041236, 1e-6);
  EXPECT_NEAR(plain.chi[3], -85.86476274004083, 1e-6);
  EXPECT_NEAR(plain.fundamentals[0], 2286.17352396922, 1e-6);
  EXPECT_GT(std::abs(plain.fundamentals[0] - deperturbed.fundamentals[0]), 100.0);

  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  ASSERT_EQ(variational.resonances.size(), 1U);
  EXPECT_EQ(variational.resonances[0].kind, Vpt2ResonanceKind::kFermiType1);
  ExpectNearList(variational.fundamentals,
                 {2168.6859105331546, 1036.2862549551246});
  ExpectNearList(variational.overtones,
                 {4245.504791472453, 2018.3305978662327});
  EXPECT_NEAR(variational.combinations[1], 3175.991339794757, 1e-6);
  EXPECT_EQ(variational.combinationsDeperturbed, deperturbed.combinationsDeperturbed);

  Vpt2Options suppressedOptions;
  suppressedOptions.fermiMartinThreshold = 1200.0;
  const Vpt2Result suppressed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, suppressedOptions);
  ASSERT_EQ(suppressed.status, Status::kOk) << suppressed.message;
  EXPECT_TRUE(suppressed.resonances.empty());
  EXPECT_EQ(suppressed.chi, plain.chi);
  EXPECT_EQ(suppressed.fundamentals, plain.fundamentals);
  RecordProperty("fermi1_deperturbed_fundamental_cm",
                 Scientific(deperturbed.fundamentals[0]));
  RecordProperty("fermi1_variational_fundamental_cm",
                 Scientific(variational.fundamentals[0]));
}

TEST(Vpt2, FermiType2DeperturbationAndVariationalTreatment) {
  const SyntheticVpt2Fixture fixture = FermiType2Fixture();
  Vpt2Options options;
  const Vpt2Result deperturbed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(deperturbed.status, Status::kOk) << deperturbed.message;
  ASSERT_EQ(deperturbed.resonances.size(), 1U);
  const Vpt2Resonance& resonance = deperturbed.resonances[0];
  EXPECT_EQ(resonance.kind, Vpt2ResonanceKind::kFermiType2);
  EXPECT_EQ(resonance.leftModes, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(resonance.rightModes, (std::vector<std::uint32_t>{1, 2}));
  EXPECT_DOUBLE_EQ(resonance.harmonicGap, 10.0);
  EXPECT_NEAR(resonance.coupling, 88.38834764831843, 1e-9);
  EXPECT_NEAR(resonance.martin, 61035.15625, 1e-9);
  EXPECT_NEAR(deperturbed.chi0, 8.440479128930772, 1e-6);
  EXPECT_NEAR(deperturbed.chi[0 * 3 + 1], 32.42026545026528, 1e-6);
  EXPECT_NEAR(deperturbed.chi[1 * 3 + 2], -50.72176110437648, 1e-6);
  EXPECT_NEAR(deperturbed.chi[2 * 3 + 2], 16.873524493985048, 1e-6);
  ExpectNearList(deperturbed.fundamentals,
                 {2575.720657914788, 1361.2569255019066, 1196.1876934180123});
  ExpectNearList(deperturbed.overtones,
                 {5193.150316037, 2772.921524332775, 2426.1224358239942});
  EXPECT_NEAR(deperturbed.combinations[1 * 3 + 2], 2506.7228578155423, 1e-6);
  EXPECT_NEAR(deperturbed.zeroPointEnergy, 2538.498833022063, 1e-6);

  Vpt2Options plainOptions;
  plainOptions.deperturbFermi = false;
  const Vpt2Result plain =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, plainOptions);
  ASSERT_EQ(plain.status, Status::kOk) << plain.message;
  EXPECT_TRUE(plain.resonances.empty());
  EXPECT_NEAR(plain.chi[0 * 3 + 1], 813.6702654502652, 1e-5);
  EXPECT_NEAR(plain.chi[1 * 3 + 2], -831.9717611043764, 1e-5);
  EXPECT_NEAR(plain.fundamentals[0], 3356.970657914788, 1e-6);
  EXPECT_NEAR(plain.combinations[1 * 3 + 2], 1725.4728578155427, 1e-6);

  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  ASSERT_EQ(variational.resonances.size(), 1U);
  EXPECT_EQ(variational.resonances[0].kind, Vpt2ResonanceKind::kFermiType2);
  ExpectNearList(variational.fundamentals,
                 {2636.104180392385, 1361.2569255019066, 1196.1876934180123});
  EXPECT_NEAR(variational.combinations[1 * 3 + 2], 2446.339335337945, 1e-6);
  EXPECT_NEAR(variational.combinations[2 * 3 + 1], 2446.339335337945, 1e-6);
  EXPECT_EQ(variational.overtones, deperturbed.overtones);

  Vpt2Options suppressedOptions;
  suppressedOptions.fermiWindow = 5.0;
  const Vpt2Result suppressed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, suppressedOptions);
  ASSERT_EQ(suppressed.status, Status::kOk) << suppressed.message;
  EXPECT_TRUE(suppressed.resonances.empty());
  EXPECT_EQ(suppressed.chi, plain.chi);
  EXPECT_EQ(suppressed.fundamentals, plain.fundamentals);
  RecordProperty("fermi2_deperturbed_fundamental_cm",
                 Scientific(deperturbed.fundamentals[0]));
  RecordProperty("fermi2_variational_fundamental_cm",
                 Scientific(variational.fundamentals[0]));
}

TEST(Vpt2, FermiDeperturbedChi0MatchesExactSecondOrderGroundEnergy) {
  // Cubic-only fixtures. The deperturbed chi0 equals the exact dense
  // oscillator-basis second-order ground energy minus the chi contributions;
  // tests/vpt2_reference.py verifies the same identity independently.
  {
    const SyntheticVpt2Fixture fixture = ExactFermi1Fixture();
    Vpt2Options options;
    const Vpt2Result result =
        ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    ASSERT_EQ(result.resonances.size(), 1U);
    EXPECT_EQ(result.resonances[0].kind, Vpt2ResonanceKind::kFermiType1);
    EXPECT_NEAR(result.chi0, -0.0379746835443037, 1e-9);
    EXPECT_NEAR(result.zeroPointEnergy, 1474.79617007465, 1e-8);
    RecordProperty("exact_fermi1_chi0", Scientific(result.chi0));
    RecordProperty("exact_fermi1_zpe", Scientific(result.zeroPointEnergy));
  }
  {
    const SyntheticVpt2Fixture fixture = ExactFermi2Fixture();
    Vpt2Options options;
    const Vpt2Result result =
        ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    ASSERT_EQ(result.resonances.size(), 1U);
    EXPECT_EQ(result.resonances[0].kind, Vpt2ResonanceKind::kFermiType2);
    EXPECT_NEAR(result.chi0, 0.157349166240919, 1e-9);
    EXPECT_NEAR(result.zeroPointEnergy, 1947.2946084724, 1e-8);
    RecordProperty("exact_fermi2_chi0", Scientific(result.chi0));
    RecordProperty("exact_fermi2_zpe", Scientific(result.zeroPointEnergy));
  }
}

TEST(Vpt2, DarlingDennisonResonancesAndPolyadMixing) {
  const SyntheticVpt2Fixture fixture = DarlingDennison11Fixture();
  Vpt2Options deperturbedOptions;
  const Vpt2Result deperturbed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, deperturbedOptions);
  ASSERT_EQ(deperturbed.status, Status::kOk) << deperturbed.message;
  EXPECT_TRUE(deperturbed.resonances.empty());
  EXPECT_NEAR(deperturbed.chi0, -1.61002203315417, 1e-6);
  ExpectNearList(deperturbed.fundamentals,
                 {2097.882633250893, 2085.5741974855946});
  ExpectNearList(deperturbed.overtones,
                 {4227.575460899152, 4210.6501536032565});
  EXPECT_NEAR(deperturbed.combinations[1], 4315.601708443541, 1e-6);

  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  ASSERT_EQ(variational.resonances.size(), 4U);
  EXPECT_EQ(variational.resonances[0].kind, Vpt2ResonanceKind::kDarlingDennison11);
  EXPECT_EQ(variational.resonances[0].leftModes, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(variational.resonances[0].rightModes, (std::vector<std::uint32_t>{1}));
  EXPECT_DOUBLE_EQ(variational.resonances[0].harmonicGap, 20.0);
  EXPECT_NEAR(variational.resonances[0].coupling, 62.284872068009925, 1e-6);
  EXPECT_EQ(variational.resonances[0].martin, 0.0);
  EXPECT_EQ(variational.resonances[1].kind, Vpt2ResonanceKind::kDarlingDennison22);
  EXPECT_EQ(variational.resonances[1].leftModes, (std::vector<std::uint32_t>{0, 0}));
  EXPECT_EQ(variational.resonances[1].rightModes, (std::vector<std::uint32_t>{1, 1}));
  EXPECT_NEAR(variational.resonances[1].coupling, 46.5053003042128, 1e-6);
  EXPECT_EQ(variational.resonances[2].leftModes, (std::vector<std::uint32_t>{0, 0}));
  EXPECT_EQ(variational.resonances[2].rightModes, (std::vector<std::uint32_t>{0, 1}));
  EXPECT_NEAR(variational.resonances[2].coupling, 135.972602804614, 1e-6);
  EXPECT_EQ(variational.resonances[3].leftModes, (std::vector<std::uint32_t>{0, 1}));
  EXPECT_EQ(variational.resonances[3].rightModes, (std::vector<std::uint32_t>{1, 1}));
  EXPECT_NEAR(variational.resonances[3].coupling, 128.279729623145, 1e-6);
  ExpectNearList(variational.fundamentals,
                 {2154.316590659392, 2029.1402400770953});
  ExpectNearList(variational.overtones,
                 {4172.413208484746, 4101.981096263745});
  EXPECT_NEAR(variational.combinations[1], 4479.433018197464, 1e-6);
  EXPECT_EQ(variational.fundamentalsDeperturbed, deperturbed.fundamentalsDeperturbed);
  EXPECT_EQ(variational.overtonesDeperturbed, deperturbed.overtonesDeperturbed);

  Vpt2Options noDarlingDennison;
  noDarlingDennison.variational = true;
  noDarlingDennison.includeDarlingDennison = false;
  const Vpt2Result withoutDarlingDennison =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, noDarlingDennison);
  ASSERT_EQ(withoutDarlingDennison.status, Status::kOk)
      << withoutDarlingDennison.message;
  EXPECT_TRUE(withoutDarlingDennison.resonances.empty());
  EXPECT_EQ(withoutDarlingDennison.fundamentals, deperturbed.fundamentals);
  EXPECT_EQ(withoutDarlingDennison.overtones, deperturbed.overtones);
  EXPECT_EQ(withoutDarlingDennison.combinations, deperturbed.combinations);

  Vpt2Options aboveThreshold;
  aboveThreshold.variational = true;
  aboveThreshold.darlingDennisonThreshold = 200.0;
  const Vpt2Result suppressed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, aboveThreshold);
  ASSERT_EQ(suppressed.status, Status::kOk) << suppressed.message;
  EXPECT_TRUE(suppressed.resonances.empty());
  EXPECT_EQ(suppressed.fundamentals, deperturbed.fundamentals);
  RecordProperty("dd11_coupling_cm", Scientific(variational.resonances[0].coupling));
  RecordProperty("dd11_fundamental_shift_cm",
                 Scientific(variational.fundamentals[0] - deperturbed.fundamentals[0]));
}

TEST(Vpt2, DarlingDennison22CouplingAndVariationalShift) {
  const SyntheticVpt2Fixture fixture = DarlingDennison22Fixture();
  Vpt2Options options;
  const Vpt2Result deperturbed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(deperturbed.status, Status::kOk) << deperturbed.message;
  ExpectNearList(deperturbed.fundamentals,
                 {2451.636833960469, 2051.6736626258285, 1598.4676768828358});
  ExpectNearList(deperturbed.overtones,
                 {4945.31325312251, 4150.65027506301, 3233.02736716066});
  EXPECT_NEAR(deperturbed.combinations[0 * 3 + 2], 4027.7067102755736, 1e-6);

  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  ASSERT_EQ(variational.resonances.size(), 1U);
  const Vpt2Resonance& resonance = variational.resonances[0];
  EXPECT_EQ(resonance.kind, Vpt2ResonanceKind::kDarlingDennison22);
  EXPECT_EQ(resonance.leftModes, (std::vector<std::uint32_t>{0, 2}));
  EXPECT_EQ(resonance.rightModes, (std::vector<std::uint32_t>{1, 1}));
  EXPECT_DOUBLE_EQ(resonance.harmonicGap, 10.0);
  EXPECT_NEAR(resonance.coupling, 104.22866635689125, 1e-6);
  EXPECT_EQ(resonance.martin, 0.0);
  EXPECT_EQ(variational.fundamentals, deperturbed.fundamentals);
  ExpectNearList(variational.overtones,
                 {4945.31325312251, 4210.18425666918, 3233.02736716066});
  EXPECT_NEAR(variational.combinations[0 * 3 + 2], 3968.172728669403, 1e-6);
  EXPECT_NEAR(variational.combinations[2 * 3 + 0], 3968.172728669403, 1e-6);
  EXPECT_EQ(variational.overtones[0], deperturbed.overtones[0]);
  EXPECT_EQ(variational.overtones[2], deperturbed.overtones[2]);
  RecordProperty("dd22_coupling_cm", Scientific(resonance.coupling));
  RecordProperty("dd22_overtone_shift_cm",
                 Scientific(variational.overtones[1] - deperturbed.overtones[1]));
}

TEST(Vpt2, CombinedFermiAndDarlingDennisonShareAPolyad) {
  const SyntheticVpt2Fixture fixture = CombinedResonanceFixture();
  Vpt2Options options;
  const Vpt2Result deperturbed =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, options);
  ASSERT_EQ(deperturbed.status, Status::kOk) << deperturbed.message;
  ASSERT_EQ(deperturbed.resonances.size(), 1U);
  EXPECT_EQ(deperturbed.resonances[0].kind, Vpt2ResonanceKind::kFermiType1);
  EXPECT_NEAR(deperturbed.chi0, -12.1331311960912, 1e-6);
  EXPECT_NEAR(deperturbed.zeroPointEnergy, 2530.81592442624, 1e-6);
  ExpectNearList(deperturbed.fundamentals,
                 {2105.719278127373, 2099.726222629035, 1029.346393028111});
  ExpectNearList(deperturbed.overtones,
                 {4254.4142066417635, 4244.18389884571, 2076.9770246719545});
  EXPECT_NEAR(deperturbed.combinations[0 * 3 + 1], 4332.121743125781, 1e-6);

  Vpt2Options variationalOptions;
  variationalOptions.variational = true;
  const Vpt2Result variational =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, variationalOptions);
  ASSERT_EQ(variational.status, Status::kOk) << variational.message;
  ASSERT_EQ(variational.resonances.size(), 6U);
  EXPECT_EQ(variational.resonances[0].kind, Vpt2ResonanceKind::kFermiType1);
  EXPECT_EQ(variational.resonances[0].leftModes, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(variational.resonances[0].rightModes, (std::vector<std::uint32_t>{2, 2}));
  EXPECT_NEAR(variational.resonances[0].coupling, 75.0, 1e-9);
  EXPECT_EQ(variational.resonances[1].kind, Vpt2ResonanceKind::kDarlingDennison11);
  EXPECT_EQ(variational.resonances[1].leftModes, (std::vector<std::uint32_t>{0}));
  EXPECT_EQ(variational.resonances[1].rightModes, (std::vector<std::uint32_t>{1}));
  EXPECT_NEAR(variational.resonances[1].coupling, 58.71770587369167, 1e-6);
  EXPECT_EQ(variational.resonances[2].kind, Vpt2ResonanceKind::kDarlingDennison22);
  EXPECT_NEAR(variational.resonances[2].coupling, 39.54530439735266, 1e-6);
  EXPECT_EQ(variational.resonances[4].leftModes, (std::vector<std::uint32_t>{0, 1}));
  EXPECT_EQ(variational.resonances[4].rightModes, (std::vector<std::uint32_t>{1, 1}));
  EXPECT_NEAR(variational.resonances[4].coupling, 123.43010935997947, 1e-6);
  EXPECT_EQ(variational.resonances[5].leftModes, (std::vector<std::uint32_t>{0, 2}));
  EXPECT_EQ(variational.resonances[5].rightModes, (std::vector<std::uint32_t>{1, 2}));
  EXPECT_NEAR(variational.resonances[5].coupling, 72.25140443758414, 1e-6);
  ExpectNearList(variational.fundamentals,
                 {2191.992957008089, 2091.2736410026437, 1029.346393028111});
  ExpectNearList(variational.overtones,
                 {4210.496655471208, 4138.976398636022, 1999.155927417628});
  EXPECT_NEAR(variational.combinations[0 * 3 + 1], 4481.246794506024, 1e-6);
  EXPECT_NEAR(variational.combinations[0 * 3 + 2], 3065.754732691028, 1e-6);
  EXPECT_NEAR(variational.combinations[1 * 3 + 2], 3210.5078629463583, 1e-6);

  Vpt2Options fermiOnlyOptions;
  fermiOnlyOptions.variational = true;
  fermiOnlyOptions.includeDarlingDennison = false;
  const Vpt2Result fermiOnly =
      ComputeVpt2(fixture.harmonic, fixture.forceConstants, fermiOnlyOptions);
  ASSERT_EQ(fermiOnly.status, Status::kOk) << fermiOnly.message;
  ASSERT_EQ(fermiOnly.resonances.size(), 1U);
  ExpectNearList(fermiOnly.fundamentals,
                 {2167.7126017900378, 2099.726222629035, 1029.346393028111});
  ExpectNearList(fermiOnly.overtones,
                 {4254.4142066417635, 4244.18389884571, 2014.98370100929});
  EXPECT_EQ(fermiOnly.combinations, deperturbed.combinations);
  RecordProperty("combined_fundamental0_cm", Scientific(variational.fundamentals[0]));
  RecordProperty("combined_overtone2_cm", Scientific(variational.overtones[2]));
}

TEST(Vpt2, RefusesNonMinimumAndInconsistentInputs) {
  const SyntheticVpt2Fixture fixture = NonlinearReferenceFixture();
  const Vpt2Options options;
  const auto expectInvalid = [&](const HarmonicData& harmonic,
                                 const CubicQuarticResult& forceConstants,
                                 const Vpt2Options& testOptions, Reason reason,
                                 const char* text) {
    const Vpt2Result result = ComputeVpt2(harmonic, forceConstants, testOptions);
    EXPECT_EQ(result.status, Status::kInvalidArgument);
    EXPECT_EQ(result.reason, reason);
    EXPECT_NE(result.message.find(text), std::string::npos) << result.message;
    return result;
  };

  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.imaginary[1] = true;
    harmonic.imaginaryModeCount = 1;
    const Vpt2Result result = expectInvalid(harmonic, fixture.forceConstants, options,
                                            Reason::kVpt2NotMinimum, "minimum");
    EXPECT_STREQ(ReasonId(result.reason), "procrustics.v1.vpt2.not-minimum");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.frequencies[2] = 0.0;
    harmonic.frequenciesHartree[2] = 0.0;
    harmonic.eigenvalues[2] = 0.0;
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kVpt2NotMinimum,
                  "minimum");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.frequencies[2] = -100.0;
    harmonic.frequenciesHartree[2] = -100.0 / kWavenumbersPerHartree;
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kVpt2NotMinimum,
                  "minimum");
  }
  {
    HarmonicData monatomic;
    monatomic.atomCount = 1;
    const CubicQuarticResult emptyConstants;
    expectInvalid(monatomic, emptyConstants, options, Reason::kInvalidInput,
                  "inconsistent");
  }
  {
    CubicQuarticResult forceConstants = fixture.forceConstants;
    forceConstants.modeCount = 2;
    expectInvalid(fixture.harmonic, forceConstants, options, Reason::kInvalidInput,
                  "force constants");
  }
  {
    CubicQuarticResult forceConstants = fixture.forceConstants;
    forceConstants.quarticSemiDiagonal.clear();
    expectInvalid(fixture.harmonic, forceConstants, options, Reason::kInvalidInput,
                  "force constants");
  }
  {
    CubicQuarticResult forceConstants = fixture.forceConstants;
    forceConstants.cubic[0] = std::numeric_limits<double>::quiet_NaN();
    expectInvalid(fixture.harmonic, forceConstants, options, Reason::kInvalidInput,
                  "finite");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.frequencies[0] = std::numeric_limits<double>::quiet_NaN();
    harmonic.frequenciesHartree[0] = std::numeric_limits<double>::quiet_NaN();
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kInvalidInput,
                  "finite");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.rotationalConstants[0] = std::numeric_limits<double>::infinity();
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kInvalidInput,
                  "rotational constants");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.rotationalConstants[1] = -1.0;
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kInvalidInput,
                  "rotational constants");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.principalAxes[1] = {0.0, 0.0, 0.0};
    expectInvalid(harmonic, fixture.forceConstants, options, Reason::kInvalidInput,
                  "principal axes");
  }
  {
    HarmonicData harmonic = fixture.harmonic;
    harmonic.frequencies[1] = harmonic.frequencies[0];
    harmonic.frequenciesHartree[1] = harmonic.frequenciesHartree[0];
    harmonic.eigenvalues[1] = harmonic.eigenvalues[0];
    const Vpt2Result result = ComputeVpt2(harmonic, fixture.forceConstants, options);
    EXPECT_EQ(result.status, Status::kUnsupported);
    EXPECT_EQ(result.reason, Reason::kVpt2DegenerateModes);
    EXPECT_NE(result.message.find("degenerate"), std::string::npos) << result.message;
    EXPECT_STREQ(ReasonId(result.reason), "procrustics.v1.vpt2.degenerate-modes");
  }
  {
    Vpt2Options badOptions;
    badOptions.fermiWindow = -1.0;
    expectInvalid(fixture.harmonic, fixture.forceConstants, badOptions,
                  Reason::kInvalidInput, "thresholds");
  }
  {
    Vpt2Options badOptions;
    badOptions.darlingDennisonThreshold = std::numeric_limits<double>::quiet_NaN();
    expectInvalid(fixture.harmonic, fixture.forceConstants, badOptions,
                  Reason::kInvalidInput, "thresholds");
  }
}

}  // namespace
}  // namespace procrustics
