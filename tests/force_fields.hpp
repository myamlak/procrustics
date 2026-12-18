#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "procrustics/surface.hpp"

/// \file
/// Analytic valence force fields and the flexible SPC/Fw water model used by
/// the minimiser gates. Not part of the library's public interface: they give
/// the gates potentials whose minima are known in closed form (water and
/// benzene) or that are the standard cluster benchmark (SPC/Fw).

namespace procrustics::testing {

/// One term of a valence force field.
struct ValenceTerm {
  enum class Kind : std::uint8_t {
    kBond,       ///< 0.5 k (r - r0)^2: atoms {i, j}, parameters {k, r0}.
    kMorse,      ///< D [(1 - exp(-a (r - r0)))^2 - 1]: {i, j}, {D, a, r0}.
    kAngle,      ///< 0.5 k (theta - theta0)^2: atoms {i, j, k} with j the centre.
    kTorsion,    ///< k (1 - cos(n (phi - phi0))): atoms {i, j, k, l}.
    kBondAngle,  ///< k (r - r0) (theta - theta0): atoms {i, j, k} are the bond
                 ///< {i, j} and the angle {j, i, k} sharing it; parameters
                 ///< {k, r0, theta0}.
  };
  Kind kind = Kind::kBond;
  std::array<std::size_t, 4> atoms{};
  std::array<double, 4> parameters{};
};

/// A sum of valence terms on Cartesian coordinates (Bohr), with the analytic
/// gradient. It serves energies and gradients only.
class ValenceForceField final : public Surface {
 public:
  ValenceForceField(std::vector<int> atomicNumbers, std::vector<ValenceTerm> terms);

  /// \returns The energy and gradient at \p coordinates.
  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override;

  /// The atomic numbers.
  const std::vector<int>& AtomicNumbers() const noexcept { return atomicNumbers_; }

 private:
  std::vector<int> atomicNumbers_;
  std::vector<ValenceTerm> terms_;
};

/// The coupled water valence force field: r0 = 1.81 Bohr, theta0 = 104.5
/// degrees, harmonic bonds and angle with bond-angle coupling. Its minimum is
/// E = 0 at r0 and theta0.
/// \param coupled Whether the two bond-angle coupling terms are included.
ValenceForceField WaterForceField(bool coupled = true);

/// A water start geometry, in Bohr.
std::vector<double> WaterStart();

/// The benzene force field: Morse C-C and C-H bonds, harmonic 120-degree
/// angles, twofold torsions, and weak harmonic springs between every
/// non-bonded pair at the exact distances so the planar hexagon has no soft
/// modes.
/// \param c0h6RangeScale Factor on the Morse range parameter of the C0-H6
/// bond; 1.0 is the symmetric force field, 1.01 breaks D6h in one C-H bond.
ValenceForceField BenzeneForceField(double c0h6RangeScale = 1.0);

/// The exact D6h hexagon of the benzene force field, in Bohr: C-C 2.64, C-H
/// 2.05, atoms C0..C5 then H6..H11.
std::vector<double> BenzeneExact();

/// The benzene start geometry, in Bohr: a distorted, slightly pyramidalised
/// ring.
std::vector<double> BenzeneStart();

/// Flexible SPC/Fw water (Wu, Tepper, Voth, JCP 124, 024503 (2006)), atoms
/// O, H, H per molecule, in Bohr and Hartree.
class SpcFwCluster final : public Surface {
 public:
  /// \param molecules The number of water molecules.
  explicit SpcFwCluster(std::size_t molecules);

  /// \returns The energy and gradient at \p coordinates.
  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override;

  /// The number of molecules.
  std::size_t MoleculeCount() const noexcept { return molecules_; }

 private:
  std::size_t molecules_;
};

/// A deterministic SPC/Fw cluster start: water molecules about 2.8 Angstrom
/// apart (a ring for up to six molecules, a loose grid above) with seeded
/// random orientations.
/// \param molecules The number of water molecules.
/// \param seed The generator seed.
/// \returns 9 * molecules coordinates in Bohr.
std::vector<double> SpcFwStart(std::size_t molecules, unsigned seed);

/// A four-atom H-O-O-H chain, separable in internal coordinates: harmonic
/// bonds and angles with a torsion whose minimum is at 110 degrees.
ValenceForceField ChainForceField();

/// A four-atom chain start geometry, in Bohr.
std::vector<double> ChainStart();

}  // namespace procrustics::testing
