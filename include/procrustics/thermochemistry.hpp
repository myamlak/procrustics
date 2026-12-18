#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "procrustics/harmonic.hpp"
#include "procrustics/optimizer.hpp"
#include "procrustics/status.hpp"

/// \file
/// Rigid-rotor harmonic-oscillator thermochemistry and the optional
/// quasi-RRHO treatment of low-frequency modes.
/// \ingroup procrustics-thermochemistry

namespace procrustics {

/// CODATA 2018 Hartree energy, J.
/// \ingroup procrustics-thermochemistry
inline constexpr double kHartreeToJoules = 4.3597447222071e-18;

/// Planck constant, J s (exact in the SI).
/// \ingroup procrustics-thermochemistry
inline constexpr double kPlanckConstant = 6.62607015e-34;

/// Speed of light, m/s (exact in the SI).
/// \ingroup procrustics-thermochemistry
inline constexpr double kSpeedOfLight = 299792458.0;

/// Boltzmann constant, J/K (exact in the SI).
/// \ingroup procrustics-thermochemistry
inline constexpr double kBoltzmannConstant = 1.380649e-23;

/// Avogadro constant, mol^-1 (exact in the SI).
/// \ingroup procrustics-thermochemistry
inline constexpr double kAvogadroConstant = 6.02214076e23;

/// Atomic mass constant, kg (CODATA 2018).
/// \ingroup procrustics-thermochemistry
inline constexpr double kAtomicMassUnitInKilograms = 1.66053906660e-27;

/// Electron mass, kg (CODATA 2018).
/// \ingroup procrustics-thermochemistry
inline constexpr double kElectronMassInKilograms = 9.1093837015e-31;

/// Bohr radius, m (CODATA 2018).
/// \ingroup procrustics-thermochemistry
inline constexpr double kBohrInMetres = 5.29177210903e-11;

/// The standard-state pressure, Pa: 1 bar.
/// \ingroup procrustics-thermochemistry
inline constexpr double kStandardPressurePascal = 1.0e5;

/// The default damping moment of inertia of the quasi-RRHO free-rotor term,
/// kg m^2, from Grimme's treatment (Chem. Eur. J. 18, 9955 (2012),
/// doi:10.1002/chem.201200497).
/// \ingroup procrustics-thermochemistry
inline constexpr double kQuasiRrhoBav = 1.0e-44;

/// The molecular data thermochemistry needs, separated from how it was
/// computed so that a caller with its own harmonic analysis can supply it.
///
/// The fields use the harmonic analysis's conventions: masses and total mass
/// in u, principal moments in electron masses times Bohr squared in descending
/// order, and signed vibrational frequencies in Hartree where a negative value
/// is an imaginary mode.
/// \ingroup procrustics-thermochemistry
struct ThermochemistrySpecies {
  std::size_t atomCount = 0; ///< Number of atoms; one for a monatomic gas.
  bool linear = false; ///< True for a collinear molecule of at least two atoms.
  double totalMass = 0.0; ///< Total molecular mass, u.
  /// Descending principal moments of inertia, electron-mass Bohr^2; a linear
  /// molecule has two equal non-zero moments and a single atom none.
  std::array<double, 3> principalMoments{};
  /// Signed vibrational frequencies in Hartree; negative values are imaginary.
  /// The count is 3N-6 for a nonlinear molecule, 3N-5 for a linear one and
  /// zero for a single atom.
  std::vector<double> frequenciesHartree;
};

/// The controls of ComputeThermochemistry.
/// \ingroup procrustics-thermochemistry
struct ThermochemistryOptions {
  /// Temperature, K; must be positive.
  double temperature = 298.15;
  /// Standard-state pressure, Pa; must be positive. The default is 1 bar.
  double pressure = kStandardPressurePascal;
  /// Rotational symmetry number sigma of the point group; at least one.
  std::uint32_t symmetryNumber = 1;
  /// Electronic degeneracy, normally the spin multiplicity; positive.
  double electronicDegeneracy = 1.0;
  /// Whether to replace the harmonic-oscillator entropy of each vibrational
  /// mode by the Grimme quasi-RRHO interpolation between the harmonic
  /// oscillator and a free rotor. The enthalpy, internal energy and heat
  /// capacities stay harmonic.
  bool quasiRrho = false;
  /// The quasi-RRHO frequency at which the weight is one half, cm^-1; must be
  /// positive.
  double quasiRrhoCutoff = 100.0;
  /// The damping moment of inertia of the quasi-RRHO free-rotor term, kg m^2;
  /// must be positive.
  double quasiRrhoBav = kQuasiRrhoBav;
};

/// The outcome of a thermochemistry calculation.
///
/// Entropies and heat capacities are molar SI values in J/(mol K); energies
/// are per molecule in Hartree. The enthalpy, internal energy and Gibbs free
/// energy include the electronic energy and the zero-point energy. The
/// standard-state pressure enters the translational partition function and
/// therefore the entropy and Gibbs free energy.
/// \ingroup procrustics-thermochemistry
struct ThermochemistryResult {
  Status status = Status::kOk; ///< The coarse class; StatusOf(reason) when a reason is set.
  Reason reason = Reason::kNone; ///< Why the call failed; kNone on success.
  std::string message; ///< A human-readable explanation on a non-ok status.
  double temperature = 0.0; ///< The temperature used, K.
  double pressure = 0.0; ///< The pressure used, Pa.
  std::uint32_t symmetryNumber = 0; ///< The symmetry number used.
  double electronicDegeneracy = 0.0; ///< The electronic degeneracy used.
  bool quasiRrho = false; ///< Whether the quasi-RRHO entropy was applied.
  double quasiRrhoCutoff = 0.0; ///< The cutoff used, cm^-1; 0 when not applied.
  double quasiRrhoBav = 0.0; ///< The damping moment used, kg m^2; 0 when not applied.
  double electronicEnergy = 0.0; ///< The electronic energy supplied, Hartree.
  double zeroPointEnergy = 0.0; ///< Harmonic zero-point energy, Hartree.
  double enthalpy = 0.0; ///< H(T, P), Hartree per molecule.
  double internalEnergy = 0.0; ///< U(T, P) = H - k_B T, Hartree per molecule.
  double gibbsFreeEnergy = 0.0; ///< G(T, P) = H - T S, Hartree per molecule.
  double entropy = 0.0; ///< Total molar entropy S(T, P), J/(mol K).
  double heatCapacityCv = 0.0; ///< Constant-volume heat capacity, J/(mol K).
  double heatCapacityCp = 0.0; ///< Constant-pressure heat capacity, J/(mol K).
  double translationalEntropy = 0.0; ///< Translational entropy contribution, J/(mol K).
  double rotationalEntropy = 0.0; ///< Rotational entropy contribution, J/(mol K).
  double vibrationalEntropy = 0.0; ///< Vibrational entropy contribution, J/(mol K).
  double electronicEntropy = 0.0; ///< Electronic entropy contribution, J/(mol K).
};

/// Computes RRHO thermochemistry from an explicit molecular specification.
///
/// The rigid-rotor harmonic-oscillator partition functions give the standard
/// thermodynamic functions at \p options temperature and pressure: the
/// translational partition function at the ideal-gas volume k_B T / P, the
/// linear or nonlinear rotational partition function divided by the symmetry
/// number, and the harmonic oscillator for each vibrational mode. A single
/// atom has neither rotation nor vibration; a linear molecule has two
/// rotational degrees of freedom and 3N-5 modes. An imaginary or zero
/// frequency is refused; an imaginary mode is refused with
/// Reason::kThermoImaginaryMode.
///
/// With ThermochemistryOptions::quasiRrho true the vibrational entropy of
/// each mode is interpolated between the harmonic oscillator and a free rotor
/// with the weight w = 1 / (1 + (cutoff / frequency)^4), as in S. Grimme,
/// Chem. Eur. J. 18, 9955 (2012), doi:10.1002/chem.201200497; the free-rotor
/// moment of inertia is h / (8 pi^2 nu) damped by the quasiRrhoBav moment,
/// and only the entropy is interpolated.
///
/// \param species The molecular masses, moments and frequencies.
/// \param electronicEnergy The electronic energy at the geometry, Hartree.
/// \param options The temperature, pressure, symmetry number and quasi-RRHO
/// controls.
/// \returns The result; on failure its status, reason and message explain why.
/// \ingroup procrustics-thermochemistry
ThermochemistryResult ComputeThermochemistry(const ThermochemistrySpecies& species,
                                             double electronicEnergy,
                                             const ThermochemistryOptions& options);

/// Computes RRHO thermochemistry from a harmonic analysis.
///
/// Equivalent to building the species from \p harmonic and calling the
/// ThermochemistrySpecies overload, except that imaginary modes are refused
/// with Reason::kThermoImaginaryMode using the harmonic data's signed
/// frequencies and imaginary flags.
///
/// \param harmonic The harmonic analysis at the equilibrium geometry.
/// \param electronicEnergy The electronic energy at the geometry, Hartree.
/// \param options The temperature, pressure, symmetry number and quasi-RRHO
/// controls.
/// \returns The result; on failure its status, reason and message explain why.
/// \ingroup procrustics-thermochemistry
ThermochemistryResult ComputeThermochemistry(const HarmonicData& harmonic,
                                             double electronicEnergy,
                                             const ThermochemistryOptions& options);

}  // namespace procrustics
