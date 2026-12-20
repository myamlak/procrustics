#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "procrustics/harmonic.hpp"
#include "procrustics/optimizer.hpp"
#include "procrustics/status.hpp"

/// \file
/// Second-order vibrational perturbation theory (VPT2) and generalized VPT2
/// (GVPT2) with deperturbed and variationally treated resonances.
/// \ingroup procrustics-vibrations

namespace procrustics {

/// The class of a vibrational resonance.
/// \ingroup procrustics-vibrations
enum class Vpt2ResonanceKind : std::uint8_t {
  /// Fermi type 1: a fundamental nearly degenerate with an overtone
  /// (omega_k ~ 2 omega_i).
  kFermiType1 = 0,
  /// Fermi type 2: a fundamental nearly degenerate with a binary combination
  /// (omega_k ~ omega_i + omega_j).
  kFermiType2 = 1,
  /// Darling-Dennison 1-1: two fundamentals nearly degenerate
  /// (omega_i ~ omega_j).
  kDarlingDennison11 = 2,
  /// Darling-Dennison 2-2: two two-quanta states (overtones or binary
  /// combinations) nearly degenerate.
  kDarlingDennison22 = 3,
};

/// One detected or variationally treated vibrational resonance.
///
/// A state is named by its excited modes in non-decreasing order: a
/// fundamental is {k}, an overtone {i, i} and a binary combination {i, j}.
/// For Fermi resonances the left state is the fundamental {k} and the right
/// state is the overtone or combination it couples to. For Darling-Dennison
/// resonances the left state is the lexicographically first state.
/// \ingroup procrustics-vibrations
struct Vpt2Resonance {
  Vpt2ResonanceKind kind = Vpt2ResonanceKind::kFermiType1; ///< The resonance class.
  std::vector<std::uint32_t> leftModes; ///< Modes of the left state, sorted.
  std::vector<std::uint32_t> rightModes; ///< Modes of the right state, sorted.
  /// The harmonic energy separation of the two states, cm^-1.
  double harmonicGap = 0.0;
  /// The coupling matrix element used in the variational matrix, cm^-1.
  double coupling = 0.0;
  /// Martin's resonance test value K, cm^-1, for Fermi resonances; 0 for
  /// Darling-Dennison resonances.
  double martin = 0.0;
};

/// The controls of ComputeVpt2.
/// \ingroup procrustics-vibrations
struct Vpt2Options {
  /// Remove the Fermi-resonant singular terms from the VPT2 sums. When false,
  /// the unregularised VPT2 sums are evaluated, which is the negative control
  /// for a near-resonant mode.
  bool deperturbFermi = true;
  /// Whether the detected resonances are diagonalised in small variational
  /// polyads (GVPT2). When false the deperturbed VPT2 values are returned.
  /// Variational treatment requires deperturbFermi; when deperturbFermi is
  /// false the unregularised VPT2 values are returned without diagonalisation.
  bool variational = false;
  /// Whether Darling-Dennison 1-1 and 2-2 couplings are detected and added to
  /// the variational polyads.
  bool includeDarlingDennison = true;
  /// The Fermi energy window |omega_k - omega_i - omega_j| and
  /// |omega_k - 2 omega_i|, cm^-1.
  double fermiWindow = 200.0;
  /// The Martin test threshold K, cm^-1.
  double fermiMartinThreshold = 1.0;
  /// The Darling-Dennison harmonic energy window, cm^-1.
  double darlingDennisonWindow = 100.0;
  /// The Darling-Dennison coupling threshold, cm^-1.
  double darlingDennisonThreshold = 10.0;
};

/// The VPT2 and GVPT2 result.
///
/// Frequencies, anharmonic constants, couplings and the zero-point energy are
/// in cm^-1; `zeroPointEnergyHartree` repeats the anharmonic zero-point energy
/// in Hartree for thermochemistry. Combinations are stored as an M x M matrix
/// with entry (i*M + j) for i < j; the diagonal is zero.
/// \ingroup procrustics-vibrations
struct Vpt2Result {
  Status status = Status::kOk; ///< The coarse class; StatusOf(reason) when a reason is set.
  Reason reason = Reason::kNone; ///< Why the call failed; kNone on success.
  std::string message; ///< A human-readable explanation on a non-ok status.
  std::size_t modeCount = 0; ///< The number of vibrational modes M.
  /// The harmonic frequencies of the modes, cm^-1.
  std::vector<double> harmonicFrequencies;
  /// The anharmonicity matrix chi, row-major M x M, symmetric, cm^-1.
  std::vector<double> chi;
  /// The constant term chi0 of the energy expansion, cm^-1.
  double chi0 = 0.0;
  /// The harmonic zero-point energy, cm^-1.
  double zeroPointEnergyHarmonic = 0.0;
  /// The anharmonic zero-point energy including chi0 and the chi matrix, cm^-1;
  /// it is the deperturbed VPT2 value and is unchanged by the variational
  /// treatment.
  double zeroPointEnergy = 0.0;
  /// The anharmonic zero-point energy in Hartree.
  double zeroPointEnergyHartree = 0.0;
  /// The deperturbed VPT2 fundamental transition energies, cm^-1.
  std::vector<double> fundamentalsDeperturbed;
  /// The final fundamental transition energies, cm^-1: the GVPT2 values when
  /// variational treatment is enabled, otherwise the deperturbed values.
  std::vector<double> fundamentals;
  /// The deperturbed VPT2 overtone transition energies, cm^-1.
  std::vector<double> overtonesDeperturbed;
  /// The final overtone transition energies, cm^-1.
  std::vector<double> overtones;
  /// The deperturbed binary-combination transition energies, row-major M x M,
  /// cm^-1, entry (i*M + j) for i < j.
  std::vector<double> combinationsDeperturbed;
  /// The final binary-combination transition energies, row-major M x M, cm^-1.
  std::vector<double> combinations;
  /// The resonances detected and used in the calculation.
  std::vector<Vpt2Resonance> resonances;
  /// The Fermi energy window used, cm^-1.
  double fermiWindow = 0.0;
  /// The Martin test threshold K used, cm^-1.
  double fermiMartinThreshold = 0.0;
  /// The Darling-Dennison harmonic energy window used, cm^-1.
  double darlingDennisonWindow = 0.0;
  /// The Darling-Dennison coupling threshold used, cm^-1.
  double darlingDennisonThreshold = 0.0;
};

/// Computes VPT2 anharmonicity constants, transition energies and the
/// anharmonic zero-point energy from a harmonic analysis and its force
/// constants.
///
/// The force constants are converted to dimensionless normal-coordinate
/// derivatives in cm^-1, the VPT2 chi matrix is assembled with the cubic and
/// semi-diagonal quartic constants, equilibrium rotational constants and
/// Coriolis coupling constants (Barone, J. Chem. Phys. 120, 3059 (2004);
/// J. Chem. Phys. 122, 014108 (2005)), and the Fermi resonances are tested
/// with Martin's criterion (Martin, Lee, Taylor and Francois, J. Chem. Phys.
/// 103, 2589 (1995)): energy window |Delta omega| <= fermiWindow and
/// K >= fermiMartinThreshold. Deperturbation removes the singular Fermi terms
/// from chi; when Vpt2Options::variational is true, the resonant states are
/// coupled in polyad matrices and diagonalised (GVPT2, Bloino, Biczysko and
/// Barone, J. Chem. Theory Comput. 8, 414 (2012)). Darling-Dennison 1-1 and
/// 2-2 couplings use the second-order contact-transformed effective
/// Hamiltonian built from the cubic, semi-diagonal quartic and Coriolis terms.
/// A Fermi type 1 pair couples with phi_kii / 4 and a type 2 pair with
/// phi_kij / (2 sqrt(2)). Every state of a polyad receives the eigenvalue of
/// the eigenvector with the largest squared coefficient on it, matched by
/// descending weight. The final overtones and combinations are updated with the
/// fundamentals; the deperturbed arrays and the zero-point energy keep the
/// deperturbed values.
///
/// The harmonic data must describe a minimum: an imaginary or non-positive
/// frequency is refused with Reason::kVpt2NotMinimum. Frequencies equal to
/// within a relative 1e-6 (for example the bending pair of a linear
/// polyatomic) are refused with Reason::kVpt2DegenerateModes, because the
/// formulas here treat every mode as non-degenerate. Thresholds used are
/// recorded in the result; changing them can move resonant bands by several
/// cm^-1. For linear molecules the nonlinear-rotor Watson term in chi0 is not
/// applied (the rectilinear stretch of a diatomic has no such term); the
/// rotational couplings about the two perpendicular axes are kept in chi.
/// Darling-Dennison couplings use the semi-diagonal quartic force constants
/// available in CubicQuarticResult; quartic terms with four distinct indices
/// are absent and treated as zero.
///
/// \param harmonic The harmonic analysis at the equilibrium geometry, with
/// positive frequencies and orthonormal principalAxes.
/// \param forceConstants The cubic and semi-diagonal quartic force constants
/// at the same geometry and mode ordering, with quarticSemiDiagonal filled.
/// \param options The resonance thresholds and variational switch.
/// \returns The result; on failure its status, reason and message explain why.
/// \ingroup procrustics-vibrations
Vpt2Result ComputeVpt2(const HarmonicData& harmonic, const CubicQuarticResult& forceConstants,
                       const Vpt2Options& options);

}  // namespace procrustics
