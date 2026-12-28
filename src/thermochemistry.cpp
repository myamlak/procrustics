#include "procrustics/thermochemistry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include "allocation_guard.hpp"

namespace procrustics {

namespace {

constexpr double kGasConstant = kAvogadroConstant * kBoltzmannConstant;

ThermochemistryResult Failure(Status status, Reason reason, std::string message) {
  ThermochemistryResult result;
  result.status = status;
  result.reason = reason;
  result.message = std::move(message);
  return result;
}

bool AllFinite(const std::vector<double>& values) {
  for (double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

ThermochemistryResult ComputeRRHO(const ThermochemistrySpecies& species, double electronicEnergy,
                                  const ThermochemistryOptions& options) {
  if (!std::isfinite(options.temperature) || !(options.temperature > 0.0)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the temperature must be positive and finite");
  }
  if (!std::isfinite(options.pressure) || !(options.pressure > 0.0)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the pressure must be positive and finite");
  }
  if (options.symmetryNumber < 1U) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the symmetry number must be at least one");
  }
  if (!std::isfinite(options.electronicDegeneracy) || !(options.electronicDegeneracy > 0.0)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the electronic degeneracy must be positive and finite");
  }
  if (options.quasiRrho &&
      (!std::isfinite(options.quasiRrhoCutoff) || !(options.quasiRrhoCutoff > 0.0) ||
       !std::isfinite(options.quasiRrhoBav) || !(options.quasiRrhoBav > 0.0))) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the quasi-RRHO cutoff and damping moment must be positive and "
                   "finite");
  }
  if (!std::isfinite(electronicEnergy)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the electronic energy must be finite");
  }
  if (species.atomCount == 0 || !std::isfinite(species.totalMass) || !(species.totalMass > 0.0)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the atom count and total mass must be positive");
  }
  for (double moment : species.principalMoments) {
    if (!std::isfinite(moment) || moment < 0.0) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "thermochemistry: the principal moments must be non-negative and finite");
    }
  }
  if (!AllFinite(species.frequenciesHartree)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the frequencies must be finite");
  }

  const std::size_t expectedModes =
      species.atomCount == 1 ? 0
                             : (species.linear ? 3 * species.atomCount - 5
                                               : 3 * species.atomCount - 6);
  if (species.frequenciesHartree.size() != expectedModes) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the frequency count does not match the molecular shape");
  }
  if (species.atomCount > 1) {
    const std::size_t requiredMoments = species.linear ? 2 : 3;
    for (std::size_t i = 0; i < requiredMoments; ++i) {
      if (!(species.principalMoments[i] > 0.0)) {
        return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                       "thermochemistry: the principal moments do not match the molecular shape");
      }
    }
  }

  std::size_t imaginaryCount = 0;
  double lowestImaginary = 0.0;
  for (double frequency : species.frequenciesHartree) {
    if (frequency < 0.0) {
      ++imaginaryCount;
      lowestImaginary = std::min(lowestImaginary, frequency);
    } else if (frequency == 0.0) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "thermochemistry: a vibrational frequency is zero");
    }
  }
  if (imaginaryCount > 0) {
    return Failure(Status::kInvalidArgument, Reason::kThermoImaginaryMode,
                   "thermochemistry: a minimum without imaginary modes is required (found " +
                       std::to_string(imaginaryCount) + " imaginary mode(s), lowest " +
                       std::to_string(lowestImaginary * kWavenumbersPerHartree) + " cm^-1)");
  }

  const double temperature = options.temperature;
  const double pressure = options.pressure;
  const double kT_Joules = kBoltzmannConstant * temperature;
  const double kT_Hartree = kT_Joules / kHartreeToJoules;

  // Translational partition function at the ideal-gas volume V = k_B T / P.
  const double massKilograms = species.totalMass * kAtomicMassUnitInKilograms;
  const double volume = kT_Joules / pressure;
  const double thermalFactor =
      2.0 * std::numbers::pi * massKilograms * kT_Joules /
      (kPlanckConstant * kPlanckConstant);
  const double qTranslational =
      volume * thermalFactor * std::sqrt(thermalFactor);
  const double sTranslational = std::log(qTranslational) + 2.5;

  // Rotational partition function and thermodynamic functions.
  double sRotational = 0.0;
  double hRotational = 0.0;
  double cvRotational = 0.0;
  const double momentScale =
      kElectronMassInKilograms * kBohrInMetres * kBohrInMetres;
  const std::array<double, 3> moments = {
      species.principalMoments[0] * momentScale,
      species.principalMoments[1] * momentScale,
      species.principalMoments[2] * momentScale,
  };
  if (species.atomCount > 1 && species.linear) {
    const double perpendicular = 0.5 * (moments[0] + moments[1]);
    const double qRotational = 8.0 * std::numbers::pi * std::numbers::pi * perpendicular *
                               kT_Joules /
                               (static_cast<double>(options.symmetryNumber) *
                                kPlanckConstant * kPlanckConstant);
    sRotational = 1.0 + std::log(qRotational);
    hRotational = kT_Hartree;
    cvRotational = kGasConstant;
  } else if (species.atomCount > 1) {
    const double factor = 8.0 * std::numbers::pi * std::numbers::pi * kT_Joules /
                          (kPlanckConstant * kPlanckConstant);
    const double qRotational = std::sqrt(std::numbers::pi) /
                               static_cast<double>(options.symmetryNumber) * factor *
                               std::sqrt(factor) *
                               std::sqrt(moments[0] * moments[1] * moments[2]);
    sRotational = 1.5 + std::log(qRotational);
    hRotational = 1.5 * kT_Hartree;
    cvRotational = 1.5 * kGasConstant;
  }

  double zeroPointEnergy = 0.0;
  double vibrationalEnthalpy = 0.0;
  double sVibrational = 0.0;
  double cvVibrational = 0.0;
  for (double frequency : species.frequenciesHartree) {
    const double reduced = frequency / kT_Hartree;
    double occupancy = 0.0;
    double oneMinus = 1.0;
    if (reduced < 700.0) {
      const double boltzmann = std::exp(-reduced);
      oneMinus = -std::expm1(-reduced);
      occupancy = boltzmann / oneMinus;
    }
    zeroPointEnergy += 0.5 * frequency;
    vibrationalEnthalpy += frequency * (0.5 + occupancy);
    const double harmonicEntropy = reduced * occupancy - std::log(oneMinus);
    const double cvMode = reduced * reduced * occupancy / oneMinus;
    double entropyMode = harmonicEntropy;
    if (options.quasiRrho) {
      const double frequencyCm = frequency * kWavenumbersPerHartree;
      const double ratio = options.quasiRrhoCutoff / frequencyCm;
      const double ratio2 = ratio * ratio;
      const double weight = 1.0 / (1.0 + ratio2 * ratio2);
      const double frequencyHz = frequencyCm * kSpeedOfLight * 100.0;
      const double rawMoment =
          kPlanckConstant / (8.0 * std::numbers::pi * std::numbers::pi * frequencyHz);
      const double dampedMoment =
          rawMoment * options.quasiRrhoBav / (rawMoment + options.quasiRrhoBav);
      const double freeRotorEntropy =
          0.5 + 0.5 * std::log(8.0 * std::numbers::pi * std::numbers::pi *
                               std::numbers::pi * dampedMoment * kT_Joules /
                               (kPlanckConstant * kPlanckConstant));
      entropyMode = weight * harmonicEntropy + (1.0 - weight) * freeRotorEntropy;
    }
    sVibrational += entropyMode;
    cvVibrational += cvMode * kGasConstant;
  }

  const double sElectronic = std::log(options.electronicDegeneracy);
  const double sTotal = sTranslational + sRotational + sVibrational + sElectronic;

  const double hTranslational = 2.5 * kT_Hartree;
  const double enthalpy = electronicEnergy + hTranslational + hRotational + vibrationalEnthalpy;
  const double internalEnergy = enthalpy - kT_Hartree;
  const double gibbsFreeEnergy = enthalpy - kT_Hartree * sTotal;
  const double cvTotal = 1.5 * kGasConstant + cvRotational + cvVibrational;

  ThermochemistryResult result;
  result.temperature = temperature;
  result.pressure = pressure;
  result.symmetryNumber = options.symmetryNumber;
  result.electronicDegeneracy = options.electronicDegeneracy;
  result.quasiRrho = options.quasiRrho;
  result.quasiRrhoCutoff = options.quasiRrho ? options.quasiRrhoCutoff : 0.0;
  result.quasiRrhoBav = options.quasiRrho ? options.quasiRrhoBav : 0.0;
  result.electronicEnergy = electronicEnergy;
  result.zeroPointEnergy = zeroPointEnergy;
  result.enthalpy = enthalpy;
  result.internalEnergy = internalEnergy;
  result.gibbsFreeEnergy = gibbsFreeEnergy;
  result.translationalEntropy = kGasConstant * sTranslational;
  result.rotationalEntropy = kGasConstant * sRotational;
  result.vibrationalEntropy = kGasConstant * sVibrational;
  result.electronicEntropy = kGasConstant * sElectronic;
  result.entropy = kGasConstant * sTotal;
  result.heatCapacityCv = cvTotal;
  result.heatCapacityCp = cvTotal + kGasConstant;
  return result;
}

}  // namespace

ThermochemistryResult ComputeThermochemistry(const ThermochemistrySpecies& species,
                                             double electronicEnergy,
                                             const ThermochemistryOptions& options) {
  return detail::GuardAllocation(nullptr, [&]() {
  return ComputeRRHO(species, electronicEnergy, options);
  });
}

ThermochemistryResult ComputeThermochemistry(const HarmonicData& harmonic,
                                             double electronicEnergy,
                                             const ThermochemistryOptions& options) {
  return detail::GuardAllocation(nullptr, [&]() {
  if (harmonic.atomCount == 0 ||
      harmonic.frequenciesHartree.size() != harmonic.vibrationalModeCount ||
      harmonic.imaginary.size() != harmonic.vibrationalModeCount) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "thermochemistry: the harmonic data is inconsistent");
  }
  std::size_t flagged = 0;
  std::size_t negative = 0;
  for (std::size_t k = 0; k < harmonic.vibrationalModeCount; ++k) {
    if (harmonic.imaginary[k]) {
      ++flagged;
    }
    if (harmonic.frequenciesHartree[k] < 0.0) {
      ++negative;
    }
  }
  if (harmonic.imaginaryModeCount > 0 || flagged > 0 || negative > 0) {
    return Failure(Status::kInvalidArgument, Reason::kThermoImaginaryMode,
                   "thermochemistry: a minimum without imaginary modes is required (found " +
                       std::to_string(std::max({harmonic.imaginaryModeCount, flagged, negative})) +
                       " imaginary mode(s))");
  }
  ThermochemistrySpecies species;
  species.atomCount = harmonic.atomCount;
  species.linear = harmonic.linear;
  species.totalMass = harmonic.totalMass;
  species.principalMoments = harmonic.principalMoments;
  species.frequenciesHartree = harmonic.frequenciesHartree;
  return ComputeRRHO(species, electronicEnergy, options);
  });
}

}  // namespace procrustics
