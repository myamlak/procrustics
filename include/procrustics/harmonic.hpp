#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "procrustics/status.hpp"
#include "procrustics/surface.hpp"

/// \file
/// Harmonic analysis and semi-numerical cubic and quartic force constants.
/// \ingroup procrustics-vibrations

namespace procrustics {

/// Atomic mass unit expressed in electron masses: the CODATA 2018 ratio of
/// the atomic mass constant (1.66053906660e-27 kg) to the electron mass
/// (9.1093837015e-31 kg).
/// \ingroup procrustics-vibrations
inline constexpr double kAtomicMassUnitToElectronMass = 1822.888486217313;

/// Wavenumbers (cm^-1) per Hartree: the CODATA 2018 Hartree energy
/// (4.3597447222071e-18 J) divided by hc.
/// \ingroup procrustics-vibrations
inline constexpr double kWavenumbersPerHartree = 219474.6313632;

/// Smallest-to-largest principal-moment ratio below which a structure counts
/// as linear: the inertia tensor of a collinear geometry has one zero
/// principal moment up to round-off.
/// \ingroup procrustics-vibrations
inline constexpr double kDefaultLinearityThreshold = 1e-6;

/// The normal-mode analysis of one Cartesian geometry: harmonic frequencies,
/// normal modes, principal moments and rotational constants.
///
/// The conventions are part of the interface:
/// - Coordinates are Cartesian, Bohr, atom-major; masses enter in unified
///   atomic mass units (u), one per atom, and are converted to electron masses
///   with kAtomicMassUnitToElectronMass before mass weighting.
/// - The mass-weighted Hessian is H_i j / sqrt(m_i m_j) with masses in electron
///   masses. The translations and rotations (three and two for a linear
///   molecule, three and none for a single atom) are removed by projecting the
///   mass-weighted Hessian onto their orthogonal complement, so the vibrational
///   mode count follows the geometry: 3N-6, 3N-5 or 0.
/// - `normalModes` has shape {3N, vibrationalModeCount}, row-major: column k
///   is the unit mass-weighted eigenvector of mode k (Euclidean norm one in
///   mass-weighted coordinates). Columns are ordered by descending eigenvalue
///   and phased so that the largest-magnitude component is positive, ties
///   broken by the lowest coordinate index.
/// - `normalToCartesian` has shape {3N, vibrationalModeCount}, row-major:
///   column k is the Cartesian displacement in Bohr per unit normal coordinate
///   Q_k (reduced mass one electron mass). `cartesianToNormal` is its exact
///   inverse, shape {vibrationalModeCount, 3N}: row k maps a Cartesian
///   displacement to the normal coordinate Q_k.
/// - `eigenvalues` holds the projected mass-weighted Hessian eigenvalues in
///   atomic units; a negative eigenvalue is an imaginary mode. The signed
///   frequency is sign(lambda) sqrt(|lambda|) in Hartree (stored in
///   `frequenciesHartree`) and in cm^-1 (stored in `frequencies`).
/// - `principalMoments` are the descending principal moments of inertia about
///   the centre of mass, in electron masses times Bohr squared; a linear
///   molecule has one zero moment and a single atom three zeros.
/// - `principalAxes` holds the matching unit vectors in the Cartesian frame,
///   row k belonging to `principalMoments[k]`; the three rows form an
///   orthonormal triad (the eigenvector signs are arbitrary).
/// - `rotationalConstants` corresponds elementwise to `principalMoments`, in
///   cm^-1: kWavenumbersPerHartree / (2 I) for a non-zero moment and zero for
///   a zero moment.
/// - `zeroPointEnergy` is the sum of 1/2 h nu over the modes with positive
///   frequency, in Hartree.
/// \ingroup procrustics-vibrations
struct HarmonicData {
  std::size_t atomCount = 0; ///< Number of atoms.
  double totalMass = 0.0; ///< Sum of the caller's masses, u.
  bool linear = false; ///< True for a collinear geometry of at least two atoms.
  std::size_t vibrationalModeCount = 0; ///< 3N-6, 3N-5 or 0.
  std::size_t imaginaryModeCount = 0; ///< Modes with a negative eigenvalue.
  std::vector<double> eigenvalues; ///< Projected eigenvalues, atomic units, descending.
  std::vector<double> frequenciesHartree; ///< Signed harmonic frequencies, Hartree.
  std::vector<double> frequencies; ///< Signed harmonic frequencies, cm^-1.
  std::vector<bool> imaginary; ///< True where the eigenvalue is negative.
  /// Mass-weighted normal modes, row-major shape {3N, vibrationalModeCount}.
  std::vector<double> normalModes;
  /// Cartesian displacement per unit normal coordinate, Bohr, row-major shape
  /// {3N, vibrationalModeCount}.
  std::vector<double> normalToCartesian;
  /// Normal coordinate per unit Cartesian displacement, row-major shape
  /// {vibrationalModeCount, 3N}.
  std::vector<double> cartesianToNormal;
  /// Principal moments of inertia, electron-mass Bohr^2, descending.
  std::array<double, 3> principalMoments{};
  /// Principal axes as unit vectors in the Cartesian frame, elementwise with
  /// principalMoments: principalAxes[k] belongs to principalMoments[k].
  std::array<std::array<double, 3>, 3> principalAxes{};
  /// Rotational constants in cm^-1, elementwise with principalMoments.
  std::array<double, 3> rotationalConstants{};
  /// Harmonic zero-point energy over the positive-frequency modes, Hartree.
  double zeroPointEnergy = 0.0;
};

/// Computes the harmonic data of a geometry from its Cartesian Hessian.
///
/// The Hessian is mass-weighted with masses in electron masses and projected
/// onto the vibrational subspace; the projection is made in the mass-weighted
/// metric, where the translations and rotations are the exact null vectors of
/// the Hessian at a stationary point. A collinear geometry is recognised by
/// its smallest-to-largest principal-moment ratio against
/// kDefaultLinearityThreshold. The analysis does not assume the gradient
/// vanishes and does not refuse imaginary modes: it reports them with negative
/// signed frequencies for the caller to handle.
///
/// \param coordinates Cartesian coordinates, 3N values in Bohr, atom-major.
/// \param masses One mass per atom, N values in u; every mass must be positive.
/// \param hessian The Cartesian Hessian, 3N x 3N row-major in Hartree/Bohr^2;
/// it must be finite and symmetric within 1e-8 of its largest magnitude.
/// \param data Receives the analysis.
/// \param message Receives an explanation on a non-ok status.
/// \returns Status::kOk on success; Status::kInvalidArgument when the sizes,
/// values or Hessian symmetry are inconsistent; Status::kNotConverged when an
/// eigen-decomposition does not converge.
/// \ingroup procrustics-vibrations
Status ComputeHarmonicData(std::span<const double> coordinates,
                           std::span<const double> masses,
                           std::span<const double> hessian,
                           HarmonicData& data,
                           std::string& message);

/// Options for ComputeCubicQuarticForceConstants.
/// \ingroup procrustics-vibrations
struct CubicQuarticOptions {
  /// Displacement along each mass-weighted normal coordinate Q, in atomic
  /// units (sqrt(electron mass) Bohr); must be positive. The displaced
  /// Cartesian geometry is x +- step * normalToCartesian.col(k).
  double step = 0.4;
};

/// Semi-numerical cubic and quartic force constants in the normal-mode basis.
///
/// The cubic tensor holds Phi_i j k = d^3 V / dQ_i dQ_j dQ_k, fully symmetric,
/// as a flat row-major shape {M, M, M}, where M is the vibrational mode count.
/// `quarticSemiDiagonal` holds every semi-diagonal quartic derivative
/// Phi_a b c c (at least two equal indices) as a flat row-major shape
/// {M, M, M}, symmetric in a and b; `quartic` is its a == b slice Phi_i i j j
/// as a flat row-major M x M matrix. The constants are in Hartree in the
/// mass-weighted normal coordinates Q whose reduced mass is one electron mass.
///
/// The constants follow from the Hessians at the 2M displaced geometries
/// x +- step * normalToCartesian.col(k), whose Hessians are transformed into
/// the normal-mode basis and differenced by central formulas; the equilibrium
/// Hessian is the one the harmonic data was built from. The cubic constants
/// are the central first differences of the transformed Hessian and the
/// semi-diagonal quartic constants its central second differences, following
/// the semi-numerical force field of V. Barone, J. Chem. Phys. 122, 014108
/// (2005), doi:10.1063/1.1824881. Each constant is averaged over its
/// equivalent index orderings; the full semi-diagonal tensor is returned in
/// `quarticSemiDiagonal` and its Phi_i i j j matrix in `quartic`.
/// \ingroup procrustics-vibrations
struct CubicQuarticResult {
  std::size_t modeCount = 0; ///< Vibrational mode count M.
  double step = 0.0; ///< The step used, in normal-coordinate units.
  std::size_t hessianCalls = 0; ///< Surface Hessian evaluations attempted (2M).
  /// Cubic constants Phi_i j k, row-major shape {M, M, M}, Hartree.
  std::vector<double> cubic;
  /// Semi-diagonal quartic constants Phi_i i j j, row-major shape {M, M}, Hartree.
  std::vector<double> quartic;
  /// Full semi-diagonal quartic tensor Phi_a b c c, row-major shape {M, M, M},
  /// Hartree: entry (a*M + b)*M + c is Phi_a b c c, symmetric in a and b. It
  /// contains every quartic derivative with at least two equal indices; the
  /// entries with a == b are `quartic[a*M + b]`.
  std::vector<double> quarticSemiDiagonal;
};

/// Computes the semi-numerical cubic and semi-diagonal quartic force constants
/// of a surface along the normal modes of an existing harmonic analysis.
///
/// The surface is asked for the Hessian (with the energy) at each of the 2M
/// displaced geometries x +- step * normalToCartesian.col(k); every displaced
/// evaluation must converge and produce a finite, symmetric 3N x 3N Hessian,
/// or the whole call fails and no partial tensor is returned. The equilibrium
/// Hessian is not evaluated here: the caller's HarmonicData supplies it.
///
/// \param surface The surface that answers Hessians at displaced geometries.
/// \param coordinates The equilibrium Cartesian coordinates, 3N values Bohr,
/// matching the harmonic data.
/// \param harmonic The harmonic analysis at \p coordinates.
/// \param options The displacement step.
/// \param result Receives the constants and the Hessian call count.
/// \param message Receives an explanation on a non-ok status.
/// \returns Status::kOk on success; Status::kInvalidArgument for inconsistent
/// inputs or a non-positive step; Status::kUnsupported when the surface does
/// not produce Hessians; the surface's failure status when a displaced
/// evaluation fails; Status::kSurfaceFailed when a displaced evaluation does
/// not converge, returns a non-finite or non-symmetric Hessian, or a constant
/// is non-finite.
/// \ingroup procrustics-vibrations
Status ComputeCubicQuarticForceConstants(Surface& surface,
                                         std::span<const double> coordinates,
                                         const HarmonicData& harmonic,
                                         const CubicQuarticOptions& options,
                                         CubicQuarticResult& result,
                                         std::string& message);

}  // namespace procrustics
