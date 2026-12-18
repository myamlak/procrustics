// Thermochemistry gates: independent RRHO references, analytic identities,
// quasi-RRHO, JANAF argon, the linear rotor and the imaginary-mode refusal.

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iomanip>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "model_surfaces.hpp"
#include "procrustics/harmonic.hpp"
#include "procrustics/thermochemistry.hpp"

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

ThermochemistrySpecies MakeSpecies(std::size_t atomCount, bool linear, double totalMass,
                                   std::array<double, 3> moments,
                                   std::initializer_list<double> frequenciesCm) {
  ThermochemistrySpecies species;
  species.atomCount = atomCount;
  species.linear = linear;
  species.totalMass = totalMass;
  species.principalMoments = moments;
  for (double frequency : frequenciesCm) {
    species.frequenciesHartree.push_back(frequency / kWavenumbersPerHartree);
  }
  return species;
}

ThermochemistrySpecies WaterSpecies(std::initializer_list<double> frequenciesCm) {
  const double massO = 15.99491461957;
  const double massH = 1.00782503223;
  return MakeSpecies(3, false, 2.0 * massH + massO, {4000.0, 1800.0, 1200.0}, frequenciesCm);
}

ThermochemistrySpecies Co2Species() {
  const double massO = 15.99491461957;
  const double massC = 12.0;
  const double bondBohr = 1.16e-10 / kBohrInMetres;
  const double moment = 2.0 * (massO * kAtomicMassUnitToElectronMass) * bondBohr * bondBohr;
  return MakeSpecies(3, true, 2.0 * massO + massC, {moment, moment, 0.0},
                     {667.0, 667.0, 1333.0, 2349.0});
}

TEST(Thermochemistry, NonlinearRRHOMatchesTheIndependentReference) {
  // Reference values from tests/thermochemistry_reference.py, an independent
  // RRHO using the same CODATA 2018 constants: T = 298.15 K, P = 1e5 Pa,
  // sigma = 2, g = 1, E = 0.
  const ThermochemistrySpecies species = WaterSpecies({3657.0, 1595.0, 3756.0});
  ThermochemistryOptions options;
  options.symmetryNumber = 2;
  const ThermochemistryResult result = ComputeThermochemistry(species, 0.0, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(result.reason, Reason::kNone);
  EXPECT_DOUBLE_EQ(result.temperature, 298.15);
  EXPECT_DOUBLE_EQ(result.pressure, 1.0e5);
  EXPECT_EQ(result.symmetryNumber, 2U);
  EXPECT_EQ(result.electronicDegeneracy, 1.0);
  EXPECT_FALSE(result.quasiRrho);
  ExpectRelative(result.zeroPointEnergy, 0.020521733979115366, 1e-10);
  ExpectRelative(result.enthalpy, 0.024301776410316844, 1e-10);
  ExpectRelative(result.internalEnergy, 0.023357591542672553, 1e-10);
  ExpectRelative(result.gibbsFreeEnergy, 0.0046215038444888494, 1e-10);
  ExpectRelative(result.entropy, 173.30386894665804, 1e-10);
  ExpectRelative(result.translationalEntropy, 144.91045772401048, 1e-10);
  ExpectRelative(result.rotationalEntropy, 28.360547832743912, 1e-10);
  ExpectRelative(result.vibrationalEntropy, 0.032863389903633286, 1e-10);
  EXPECT_DOUBLE_EQ(result.electronicEntropy, 0.0);
  ExpectRelative(result.heatCapacityCv, 25.167414363048412, 1e-10);
  ExpectRelative(result.heatCapacityCp, 33.481876981201651, 1e-10);
}

TEST(Thermochemistry, QuasiRRHOInterpolatesTheLowModeEntropy) {
  // Same species with a low 80 cm^-1 mode; cutoff 100 cm^-1, 1 bar, sigma = 2.
  const ThermochemistrySpecies species = WaterSpecies({80.0, 1595.0, 3657.0});
  ThermochemistryOptions harmonicOptions;
  harmonicOptions.symmetryNumber = 2;
  const ThermochemistryResult harmonic =
      ComputeThermochemistry(species, 0.0, harmonicOptions);
  ASSERT_EQ(harmonic.status, Status::kOk) << harmonic.message;
  ExpectRelative(harmonic.entropy, 189.58328190218839, 1e-10);
  ExpectRelative(harmonic.vibrationalEntropy, 16.31227634543399, 1e-10);
  ExpectRelative(harmonic.gibbsFreeEnergy, -0.0048280908756049186, 1e-10);

  ThermochemistryOptions quasiOptions = harmonicOptions;
  quasiOptions.quasiRrho = true;
  quasiOptions.quasiRrhoCutoff = 100.0;
  const ThermochemistryResult quasi = ComputeThermochemistry(species, 0.0, quasiOptions);
  ASSERT_EQ(quasi.status, Status::kOk) << quasi.message;
  EXPECT_TRUE(quasi.quasiRrho);
  EXPECT_DOUBLE_EQ(quasi.quasiRrhoCutoff, 100.0);
  EXPECT_DOUBLE_EQ(quasi.quasiRrhoBav, kQuasiRrhoBav);
  ExpectRelative(quasi.entropy, 187.16559676173969, 1e-10);
  ExpectRelative(quasi.vibrationalEntropy, 13.894591204985314, 1e-10);
  ExpectRelative(quasi.gibbsFreeEnergy, -0.0045535401524642409, 1e-10);
  ExpectRelative(quasi.zeroPointEnergy, harmonic.zeroPointEnergy, 1e-12);
  ExpectRelative(quasi.enthalpy, harmonic.enthalpy, 1e-12);
  ExpectRelative(quasi.heatCapacityCv, harmonic.heatCapacityCv, 1e-12);
  ExpectRelative(quasi.heatCapacityCp, harmonic.heatCapacityCp, 1e-12);
  EXPECT_NE(quasi.vibrationalEntropy, harmonic.vibrationalEntropy);
  RecordProperty("quasi_rrho_cutoff", std::to_string(quasi.quasiRrhoCutoff));
  RecordProperty("quasi_rrho_vibrational_entropy", Scientific(quasi.vibrationalEntropy));
  RecordProperty("harmonic_vibrational_entropy", Scientific(harmonic.vibrationalEntropy));
}

TEST(Thermochemistry, LinearRotorMatchesTheIndependentReferenceAndJANAFCO2) {
  const ThermochemistrySpecies species = Co2Species();
  ThermochemistryOptions options;
  options.symmetryNumber = 2;
  const ThermochemistryResult result = ComputeThermochemistry(species, 0.0, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  ExpectRelative(result.zeroPointEnergy, 0.011427288814303138, 1e-10);
  ExpectRelative(result.enthalpy, 0.014995141935681836, 1e-10);
  ExpectRelative(result.internalEnergy, 0.014050957068037547, 1e-10);
  ExpectRelative(result.gibbsFreeEnergy, -0.0092783175188576438, 1e-10);
  ExpectRelative(result.entropy, 213.75133002455661, 1e-10);
  ExpectRelative(result.translationalEntropy, 156.04767966432044, 1e-10);
  ExpectRelative(result.rotationalEntropy, 54.69345695888574, 1e-10);
  ExpectRelative(result.vibrationalEntropy, 3.0101934013504232, 1e-10);
  ExpectRelative(result.heatCapacityCv, 28.83257709470033, 1e-10);
  ExpectRelative(result.heatCapacityCp, 37.147039712853569, 1e-10);
  // JANAF CO2 at 298.15 K and 1 bar: S = 213.79 J/(mol K).
  const double janafDifference = result.entropy - 213.79;
  RecordProperty("co2_janaf_difference", Scientific(janafDifference));
  EXPECT_LE(std::abs(janafDifference), 0.5);
}

TEST(Thermochemistry, ArgonMatchesJANAFAndTheStandardStatePin) {
  const ThermochemistrySpecies argon = MakeSpecies(1, false, 39.948, {0.0, 0.0, 0.0}, {});
  ThermochemistryOptions options;
  const ThermochemistryResult bar = ComputeThermochemistry(argon, 0.0, options);
  ASSERT_EQ(bar.status, Status::kOk) << bar.message;
  ExpectRelative(bar.enthalpy, 0.0023604621691107235, 1e-10);
  ExpectRelative(bar.internalEnergy, 0.0014162773014664339, 1e-10);
  ExpectRelative(bar.gibbsFreeEnergy, -0.015223708384823134, 1e-10);
  ExpectRelative(bar.entropy, 154.84565973471442, 1e-10);
  ExpectRelative(bar.translationalEntropy, 154.84565973471442, 1e-10);
  EXPECT_DOUBLE_EQ(bar.rotationalEntropy, 0.0);
  EXPECT_DOUBLE_EQ(bar.vibrationalEntropy, 0.0);
  ExpectRelative(bar.heatCapacityCv, 12.471693927229859, 1e-10);
  ExpectRelative(bar.heatCapacityCp, 20.786156545383101, 1e-10);
  // JANAF Ar at 298.15 K and 1 bar: S = 154.845 J/(mol K).
  const double janafDifference = bar.entropy - 154.845;
  RecordProperty("ar_s_at_1_bar", Scientific(bar.entropy));
  RecordProperty("ar_janaf_difference", Scientific(janafDifference));
  EXPECT_LE(std::abs(janafDifference), 0.01);

  ThermochemistryOptions atmosphereOptions;
  atmosphereOptions.pressure = 101325.0;
  const ThermochemistryResult atmosphere =
      ComputeThermochemistry(argon, 0.0, atmosphereOptions);
  ASSERT_EQ(atmosphere.status, Status::kOk) << atmosphere.message;
  const double gasConstant = kAvogadroConstant * kBoltzmannConstant;
  const double expectedShift = gasConstant * std::log(1.01325);
  ExpectRelative(bar.entropy - atmosphere.entropy, expectedShift, 1e-9);
  RecordProperty("ar_pressure_shift_1bar_minus_1atm", Scientific(bar.entropy - atmosphere.entropy));
}

TEST(Thermochemistry, ThermodynamicIdentitiesAndOptionsHold) {
  const ThermochemistrySpecies species = WaterSpecies({3657.0, 1595.0, 3756.0});
  ThermochemistryOptions options;
  options.symmetryNumber = 2;
  const ThermochemistryResult result = ComputeThermochemistry(species, -1.0, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  const double gasConstant = kAvogadroConstant * kBoltzmannConstant;
  const double molarHartree = kAvogadroConstant * kHartreeToJoules;
  ExpectRelative(result.entropy,
                 result.translationalEntropy + result.rotationalEntropy +
                     result.vibrationalEntropy + result.electronicEntropy,
                 1e-12);
  ExpectRelative(result.heatCapacityCp - result.heatCapacityCv, gasConstant, 1e-12);
  ExpectRelative(result.gibbsFreeEnergy,
                 result.enthalpy - result.temperature * result.entropy / molarHartree, 1e-12);
  ExpectRelative(result.internalEnergy,
                 result.enthalpy - kBoltzmannConstant * result.temperature / kHartreeToJoules,
                 1e-12);

  // dG/dT = -S and d(G/T)/dT = -H/T^2 at constant pressure, by central
  // differences in temperature.
  const double delta = 0.05;
  ThermochemistryOptions plusOptions = options;
  plusOptions.temperature = result.temperature + delta;
  ThermochemistryOptions minusOptions = options;
  minusOptions.temperature = result.temperature - delta;
  const ThermochemistryResult plus = ComputeThermochemistry(species, -1.0, plusOptions);
  const ThermochemistryResult minus = ComputeThermochemistry(species, -1.0, minusOptions);
  ASSERT_EQ(plus.status, Status::kOk);
  ASSERT_EQ(minus.status, Status::kOk);
  const double dGdT = (plus.gibbsFreeEnergy - minus.gibbsFreeEnergy) / (2.0 * delta);
  const double expectedS = -result.entropy / molarHartree;
  ExpectRelative(dGdT, expectedS, 1e-6);
  const double dGoverTdT = (plus.gibbsFreeEnergy / plus.temperature -
                            minus.gibbsFreeEnergy / minus.temperature) /
                           (2.0 * delta);
  const double expectedH = -result.enthalpy / (result.temperature * result.temperature);
  ExpectRelative(dGoverTdT, expectedH, 1e-6);

  // Symmetry number: sigma = 2 lowers S by R ln 2 and raises G by k_B T ln 2.
  ThermochemistryOptions noSymmetry = options;
  noSymmetry.symmetryNumber = 1;
  const ThermochemistryResult symmetric = ComputeThermochemistry(species, -1.0, noSymmetry);
  ASSERT_EQ(symmetric.status, Status::kOk);
  ExpectRelative(symmetric.entropy - result.entropy, gasConstant * std::log(2.0), 1e-12);
  ExpectRelative(result.gibbsFreeEnergy - symmetric.gibbsFreeEnergy,
                 kBoltzmannConstant * result.temperature / kHartreeToJoules * std::log(2.0),
                 1e-12);

  // Electronic degeneracy 2 adds R ln 2 to S and lowers G by k_B T ln 2.
  ThermochemistryOptions doublet = options;
  doublet.electronicDegeneracy = 2.0;
  const ThermochemistryResult electronic = ComputeThermochemistry(species, -1.0, doublet);
  ASSERT_EQ(electronic.status, Status::kOk);
  ExpectRelative(electronic.entropy - result.entropy, gasConstant * std::log(2.0), 1e-12);
  ExpectRelative(result.gibbsFreeEnergy - electronic.gibbsFreeEnergy,
                 kBoltzmannConstant * result.temperature / kHartreeToJoules * std::log(2.0),
                 1e-12);
}

TEST(Thermochemistry, ImaginaryAndZeroFrequenciesAreRefusedByName) {
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  const std::vector<double> coordinates = saddle.ReferenceGeometry();
  const std::vector<double> masses = {16.0, 1.0, 1.0};
  const testing::OraclePoint point = saddle.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  ASSERT_EQ(harmonic.imaginaryModeCount, 1U);
  ThermochemistryOptions options;
  const ThermochemistryResult refused = ComputeThermochemistry(harmonic, -1.0, options);
  EXPECT_EQ(refused.status, Status::kInvalidArgument);
  EXPECT_EQ(refused.reason, Reason::kThermoImaginaryMode);
  EXPECT_EQ(StatusOf(refused.reason), Status::kInvalidArgument);
  EXPECT_STREQ(ReasonId(refused.reason), "procrustics.v1.thermo.imaginary-mode");
  EXPECT_NE(refused.message.find("imaginary"), std::string::npos) << refused.message;

  ThermochemistrySpecies species;
  species.atomCount = 2;
  species.linear = true;
  species.totalMass = 2.0;
  species.principalMoments = {1.0, 1.0, 0.0};
  species.frequenciesHartree = {-0.01};
  const ThermochemistryResult speciesRefused =
      ComputeThermochemistry(species, -1.0, options);
  EXPECT_EQ(speciesRefused.status, Status::kInvalidArgument);
  EXPECT_EQ(speciesRefused.reason, Reason::kThermoImaginaryMode);
  EXPECT_NE(speciesRefused.message.find("imaginary"), std::string::npos);

  species.frequenciesHartree = {0.0};
  const ThermochemistryResult zeroRefused = ComputeThermochemistry(species, -1.0, options);
  EXPECT_EQ(zeroRefused.status, Status::kInvalidArgument);
  EXPECT_EQ(zeroRefused.reason, Reason::kInvalidInput);
}

TEST(Thermochemistry, HarmonicOverloadMatchesTheSpeciesOverload) {
  const std::array<double, 3> massesU = {16.0, 1.0, 1.0};
  const std::array<double, 3> massesElectron = {
      16.0 * kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass,
      kAtomicMassUnitToElectronMass};
  const double angle = 104.5 * std::numbers::pi / 180.0;
  const std::array<double, 9> geometry = {0.0, 0.0, 0.0,
                                          1.8, 0.0, 0.0,
                                          1.8 * std::cos(angle), 1.8 * std::sin(angle), 0.0};
  const testing::SeparableMorseSurface model(massesElectron, geometry,
                                              std::array<double, 3>{0.2, 0.15, 0.1},
                                              std::array<double, 3>{0.9, 1.1, 1.3});
  const std::vector<double> coordinates(geometry.begin(), geometry.end());
  const std::vector<double> masses(massesU.begin(), massesU.end());
  const testing::OraclePoint point = model.Evaluate(coordinates);
  HarmonicData harmonic;
  std::string message;
  ASSERT_EQ(ComputeHarmonicData(coordinates, masses, point.hessian, harmonic, message),
            Status::kOk)
      << message;
  ThermochemistryOptions options;
  options.symmetryNumber = 2;
  const ThermochemistryResult fromHarmonic = ComputeThermochemistry(harmonic, -1.0, options);
  ASSERT_EQ(fromHarmonic.status, Status::kOk) << fromHarmonic.message;
  ThermochemistrySpecies species;
  species.atomCount = harmonic.atomCount;
  species.linear = harmonic.linear;
  species.totalMass = harmonic.totalMass;
  species.principalMoments = harmonic.principalMoments;
  species.frequenciesHartree = harmonic.frequenciesHartree;
  const ThermochemistryResult fromSpecies = ComputeThermochemistry(species, -1.0, options);
  ASSERT_EQ(fromSpecies.status, Status::kOk) << fromSpecies.message;
  ExpectRelative(fromHarmonic.enthalpy, fromSpecies.enthalpy, 1e-14);
  ExpectRelative(fromHarmonic.gibbsFreeEnergy, fromSpecies.gibbsFreeEnergy, 1e-14);
  ExpectRelative(fromHarmonic.entropy, fromSpecies.entropy, 1e-14);
  ExpectRelative(fromHarmonic.heatCapacityCp, fromSpecies.heatCapacityCp, 1e-14);
  RecordProperty("harmonic_overload_entropy", Scientific(fromHarmonic.entropy));
}

}  // namespace
}  // namespace procrustics
