#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

/// \file
/// Analytic model surfaces used as oracles by the test suite.
///
/// These surfaces are not part of the library's public interface. They exist
/// so that every later gate - a coordinate transform, a minimiser, a
/// finite-difference Hessian, a VPT2 engine - can be compared against
/// mathematics whose answer is known in closed form.
///
/// Each surface reports its energy and its analytic first and second
/// derivatives at an arbitrary point. The suite's contract test checks those
/// derivatives against finite differences of one another at points where no
/// special structure holds, so a wrong formula cannot hide behind a known
/// stationary value.
///
/// Units are those each surface documents; the reduced-unit surfaces are
/// dimensionless and the molecular surfaces use atomic units (Bohr,
/// Hartree), matching the library's public convention.

namespace procrustics::testing {

/// One oracle evaluation: the energy and its analytic derivatives.
///
/// The gradient holds Dimension() values; the Hessian holds
/// Dimension() x Dimension() values, row-major.
struct OraclePoint {
  double energy = 0.0;
  std::vector<double> gradient;
  std::vector<double> hessian;
};

/// An analytic model surface.
class ModelSurface {
 public:
  virtual ~ModelSurface() = default;

  /// Number of coordinates the surface takes.
  /// \returns The dimension of the surface's domain.
  virtual std::size_t Dimension() const noexcept = 0;

  /// A short name for test output and records.
  /// \returns A static string naming the surface.
  virtual const char* Name() const noexcept = 0;

  /// Energy, gradient and Hessian at \p x, all in closed form.
  ///
  /// \param x A point of Dimension() coordinates.
  /// \returns The evaluated energy and derivatives.
  virtual OraclePoint Evaluate(std::span<const double> x) const = 0;
};

/// The Rosenbrock function, in two or more dimensions.
///
/// E(x) = sum_i [ 100 (x_{2i+1} - x_{2i}^2)^2 + (1 - x_{2i})^2 ].
///
/// It is not a molecular potential: it exists to test the algebra of the
/// minimiser (a curved narrow valley, a condition number in the thousands)
/// with an exactly known minimum at x = (1, 1, ...), E = 0. Its dimension is
/// even, so a test that needs 3N coordinates picks pairs = 3 and treats the
/// six coordinates as two atoms.
class RosenbrockSurface final : public ModelSurface {
 public:
  /// \param pairs Number of two-dimensional blocks; at least one.
  explicit RosenbrockSurface(std::size_t pairs = 3);

  /// \returns 2 * the number of blocks.
  std::size_t Dimension() const noexcept override;

  /// \returns "rosenbrock".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x.
  OraclePoint Evaluate(std::span<const double> x) const override;

  /// The exact minimiser: every coordinate is one.
  /// \returns A point of Dimension() ones.
  std::vector<double> MinimumPoint() const;

  /// The number of two-dimensional blocks.
  /// \returns The constructor's argument.
  std::size_t PairCount() const noexcept;

 private:
  std::size_t pairs_;
};

/// The Müller-Brown surface.
///
/// A two-dimensional analytic potential with two minima and the saddle that
/// separates them; the standard oracle for transition-state searches
/// (Müller and Brown, Theoret. Chim. Acta 53, 75 (1979)).
///
/// Because the library's surfaces take 3N Cartesian coordinates, a test that
/// places this surface behind the optimiser uses one atom and reads the
/// first two coordinates; the third, and any further coordinates, carry zero
/// gradient and zero curvature. The optimiser is then run in Cartesian
/// coordinates, which is the mode that has no dependence on a molecular
/// topology for a single atom.
class MullerBrownSurface final : public ModelSurface {
 public:
  MullerBrownSurface() = default;

  /// \returns 2.
  std::size_t Dimension() const noexcept override;

  /// \returns "muller-brown".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x = (x, y).
  OraclePoint Evaluate(std::span<const double> x) const override;

  /// The published global minimum, for a known-value check.
  /// \returns x and y of the global minimum.
  static std::array<double, 2> GlobalMinimumPoint() noexcept;

  /// The published saddle point between the two minima.
  /// \returns x and y of the saddle.
  static std::array<double, 2> SaddlePoint() noexcept;
};

/// A Lennard-Jones cluster: N atoms, pair potential only.
///
/// E = sum_{i<j} 4 [ r^{-12} - r^{-6} ], in reduced units (epsilon = 1,
/// sigma = 1). The starting geometries are the standard constructions
/// (LJ7: pentagonal bipyramid, D5h; LJ13: icosahedron, Ih); their energies
/// are the oracle values known for the pair-potential global minima.
///
/// The surface's dimension is 3N; the coordinates are Cartesian, atom-major.
class LennardJonesCluster final : public ModelSurface {
 public:
  /// \param positions Cartesian coordinates, 3N values, at least two atoms.
  explicit LennardJonesCluster(std::vector<double> positions);

  /// LJ7 starting geometry: a pentagonal bipyramid with nearest-neighbour
  /// distance at the pair-potential minimum, 2^(1/6).
  /// \returns A cluster of seven atoms.
  static LennardJonesCluster Seven();

  /// LJ13 starting geometry: an icosahedron with nearest-neighbour distance
  /// 2^(1/6).
  /// \returns A cluster of thirteen atoms.
  static LennardJonesCluster Thirteen();

  /// \returns The number of atoms.
  std::size_t AtomCount() const noexcept;

  /// \returns The atom positions, 3N Cartesian values.
  const std::vector<double>& Positions() const noexcept;

  /// \returns 3 * AtomCount().
  std::size_t Dimension() const noexcept override;

  /// \returns "lennard-jones".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x.
  OraclePoint Evaluate(std::span<const double> x) const override;

 private:
  std::size_t atomCount_;
  std::vector<double> positions_;
};

/// Three atoms bonded by pairwise Morse potentials.
///
/// E = sum_{i<j} D_e [ (1 - exp(-a (r_ij - r_e)))^2 - 1 ].
///
/// With every pair bonded, the equilateral triangle of side r_e is a
/// stationary point by symmetry, and it is a minimum: the internal Hessian
/// is (2 D_e a^2) times the identity in the three bond coordinates, since
/// each bond is at its own minimum. Its energy is exactly -3 D_e. This gives
/// every minimiser gate a molecular minimum known in closed form, with no
/// fitted geometry.
class MorseTriatomicSurface final : public ModelSurface {
 public:
  /// \param dissociationEnergy D_e, in Hartree.
  /// \param rangeParameter a, in inverse Bohr.
  /// \param bondLength r_e, in Bohr.
  MorseTriatomicSurface(double dissociationEnergy, double rangeParameter, double bondLength);

  /// \returns 9.
  std::size_t Dimension() const noexcept override;

  /// \returns "morse-triatomic".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x.
  OraclePoint Evaluate(std::span<const double> x) const override;

  /// The equilateral minimum: atoms 0, 1, 2 in the xy-plane at side r_e.
  /// \returns Nine coordinates in Bohr.
  std::vector<double> ReferenceGeometry() const;

  /// The exact energy at the minimum.
  /// \returns -3 D_e, in Hartree.
  double MinimumEnergy() const noexcept;

  /// The exact curvature of every bond at the minimum.
  ///
  /// The internal-mode eigenvalues are this value times the eigenvalues of
  /// the equilateral bond Gram matrix (each bond gradient has norm
  /// sqrt(2)): 3/2 twice (the degenerate modes) and 3 once (the breathing).
  /// \returns V''(r_e) = 2 D_e a^2, in Hartree/Bohr^2.
  double BondCurvature() const noexcept;

 private:
  double dissociationEnergy_;
  double rangeParameter_;
  double bondLength_;
};

/// Three atoms bonded by quadratic pair potentials, with one negative force
/// constant: an exact saddle of index one.
///
/// E = sum over pairs p of 1/2 k_p (r_p - r*)^2, with k_(01) = -k_neg and
/// k_(02) = k_(12) = k_pos. At the equilateral reference geometry every
/// bond is at r*, so the gradient vanishes and the Hessian is the sum of the
/// bond-gradient outer products weighted by k_p. Its non-zero inertia is
/// that of the force-constant matrix - one negative and two positive
/// eigenvalues - so the reference geometry is a quadratic saddle of index
/// one, and a transition-state search with the exact Hessian should reach it
/// in one step.
class QuadraticSaddleSurface final : public ModelSurface {
 public:
  /// \param negativeCurvature Magnitude of the negative force constant.
  /// \param positiveCurvature The two positive force constants.
  /// \param referenceBondLength r*, in Bohr.
  QuadraticSaddleSurface(double negativeCurvature, double positiveCurvature,
                         double referenceBondLength);

  /// \returns 9.
  std::size_t Dimension() const noexcept override;

  /// \returns "quadratic-saddle".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x.
  OraclePoint Evaluate(std::span<const double> x) const override;

  /// The equilateral reference geometry (the saddle).
  /// \returns Nine coordinates in Bohr.
  std::vector<double> ReferenceGeometry() const;

  /// The number of negative eigenvalues of the Hessian at the saddle.
  /// \returns 1.
  static constexpr std::size_t NegativeModeCount() noexcept { return 1; }

 private:
  double negativeCurvature_;
  double positiveCurvature_;
  double referenceBondLength_;
};

/// A separable sum of one-dimensional Morse oscillators in normal-mode
/// coordinates, for the VPT2 oracles.
///
/// E = sum_k D_k [ (1 - exp(-a_k q_k))^2 - 1 ], with q_k = v_k . (y - y0)
/// the displacement along the k-th mass-weighted internal mode v_k. The
/// modes are built once from the reference geometry: the three bond-length
/// gradients in mass-weighted coordinates, with the six rigid-body motions
/// projected out and the rest orthonormalised.
///
/// Because q_k are orthonormal mass-weighted coordinates (unit reduced
/// mass), the harmonic frequency of mode k is exactly omega_k = a_k
/// sqrt(2 D_k) and its Morse anharmonicity is omega_k x_k = a_k^2 / 2, both
/// in Hartree. VPT2 is exact for this surface: each fundamental is
/// omega_k - 2 omega_k x_k.
///
/// Masses are in electron masses, so atomic units apply throughout.
class SeparableMorseSurface final : public ModelSurface {
 public:
  /// \param masses Three atomic masses, in electron masses.
  /// \param referenceGeometry Nine coordinates in Bohr, a bent triatomic.
  /// \param dissociationEnergies D_k, in Hartree, one per mode.
  /// \param rangeParameters a_k, in inverse Bohr, one per mode.
  SeparableMorseSurface(std::array<double, 3> masses,
                        std::array<double, 9> referenceGeometry,
                        std::array<double, 3> dissociationEnergies,
                        std::array<double, 3> rangeParameters);

  /// \returns 9.
  std::size_t Dimension() const noexcept override;

  /// \returns "separable-morse".
  const char* Name() const noexcept override;

  /// Energy and derivatives at \p x.
  OraclePoint Evaluate(std::span<const double> x) const override;

  /// The mass-weighted mode vectors: three vectors of nine components,
  /// orthonormal in the mass-weighted metric.
  /// \returns The mode vectors, mode-major.
  const std::array<std::array<double, 9>, 3>& Modes() const noexcept;

  /// The exact harmonic frequencies omega_k = a_k sqrt(2 D_k).
  /// \returns Three frequencies in Hartree.
  const std::array<double, 3>& HarmonicFrequencies() const noexcept;

  /// The exact anharmonicities omega_k x_k = a_k^2 / 2.
  /// \returns Three anharmonicities in Hartree.
  const std::array<double, 3>& Anharmonicities() const noexcept;

  /// The reference geometry (the minimum).
  /// \returns Nine coordinates in Bohr.
  const std::array<double, 9>& ReferenceGeometry() const noexcept;

  /// The three atomic masses.
  /// \returns Masses in electron masses.
  const std::array<double, 3>& Masses() const noexcept;

 private:
  std::array<double, 3> masses_;
  std::array<double, 9> referenceGeometry_;
  std::array<double, 3> dissociationEnergies_;
  std::array<double, 3> rangeParameters_;
  std::array<std::array<double, 9>, 3> modes_;
  std::array<double, 3> harmonicFrequencies_;
  std::array<double, 3> anharmonicities_;
};

}  // namespace procrustics::testing
