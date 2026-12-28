#include "procrustics/vpt2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "allocation_guard.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {

namespace {

constexpr double kHartreeToCm = kWavenumbersPerHartree;
constexpr int kFockLimit = 12;

Vpt2Result Failure(Status status, Reason reason, std::string message) {
  Vpt2Result result;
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

using Occupations = std::vector<int>;
using RealSparse = std::map<Occupations, double>;
using ComplexSparse = std::map<Occupations, std::complex<double>>;

struct PolyTerm {
  std::vector<std::pair<int, int>> modes; // (mode, power)
  double coefficient = 0.0;
};

struct CoriolisTerm {
  int modeQ = 0;
  int modeP = 0;
  std::complex<double> coefficient{0.0, 0.0};
};

double Factorial(int n) {
  double value = 1.0;
  for (int k = 2; k <= n; ++k) {
    value *= static_cast<double>(k);
  }
  return value;
}

/// The Fock-space operations needed for the VPT2 contact-transformed
/// Darling-Dennison couplings: q and p in dimensionless normal coordinates.
class FockSpace {
 public:
  FockSpace(std::size_t modes, std::vector<double> omega, std::vector<double> phi3,
            std::vector<double> phi4SemiDiagonal, std::vector<double> rotationalConstants,
            std::vector<double> zeta)
      : _modes(modes),
        _omega(std::move(omega)),
        _phi3(std::move(phi3)),
        _phi4(std::move(phi4SemiDiagonal)),
        _B(std::move(rotationalConstants)),
        _zeta(std::move(zeta)) {
    BuildOperators();
    BuildCubicTerms();
    BuildQuarticTerms();
    BuildCoriolisTerms();
  }

  std::size_t Modes() const noexcept { return _modes; }

  Occupations Occupation(const std::vector<std::uint32_t>& state) const {
    Occupations occupation(_modes, 0);
    for (std::uint32_t mode : state) {
      ++occupation[mode];
    }
    return occupation;
  }

  double HarmonicEnergy(const Occupations& state) const {
    double energy = 0.0;
    for (std::size_t i = 0; i < _modes; ++i) {
      energy += _omega[i] * state[i];
    }
    return energy;
  }

  RealSparse ApplyV3(const Occupations& state) const {
    RealSparse result;
    for (const PolyTerm& term : _cubicTerms) {
      RealSparse partial;
      partial[state] = 1.0;
      for (const auto& [mode, power] : term.modes) {
        RealSparse next;
        for (const auto& [occupation, value] : partial) {
          const int from = occupation[mode];
          for (int to = 0; to < kFockLimit; ++to) {
            const double element = _qPower[power][from * kFockLimit + to];
            if (element == 0.0) {
              continue;
            }
            Occupations changed = occupation;
            changed[mode] = to;
            next[changed] += value * element;
          }
        }
        partial.swap(next);
      }
      for (const auto& [occupation, value] : partial) {
        result[occupation] += term.coefficient * value;
      }
    }
    return result;
  }

  double MatrixElementV4(const Occupations& left, const Occupations& right) const {
    double result = 0.0;
    for (const PolyTerm& term : _quarticTerms) {
      bool allowed = true;
      for (std::size_t mode = 0; mode < _modes; ++mode) {
        if (left[mode] == right[mode]) {
          continue;
        }
        bool present = false;
        for (const auto& [termMode, power] : term.modes) {
          (void)power;
          if (termMode == static_cast<int>(mode)) {
            present = true;
            break;
          }
        }
        if (!present) {
          allowed = false;
          break;
        }
      }
      if (!allowed) {
        continue;
      }
      double product = 1.0;
      for (const auto& [mode, power] : term.modes) {
        product *= _qPower[power][left[mode] * kFockLimit + right[mode]];
        if (product == 0.0) {
          break;
        }
      }
      result += term.coefficient * product;
    }
    return result;
  }

  double MatrixElementHCor(const Occupations& left, const Occupations& right) const {
    double result = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (_B[axis] == 0.0) {
        continue;
      }
      const ComplexSparse leftPi = ApplyPi(axis, left);
      const ComplexSparse rightPi = ApplyPi(axis, right);
      const ComplexSparse* smaller = &leftPi;
      const ComplexSparse* larger = &rightPi;
      if (rightPi.size() < leftPi.size()) {
        smaller = &rightPi;
        larger = &leftPi;
      }
      std::complex<double> inner{0.0, 0.0};
      for (const auto& [occupation, value] : *smaller) {
        const auto found = larger->find(occupation);
        if (found == larger->end()) {
          continue;
        }
        if (smaller == &leftPi) {
          inner += std::conj(value) * found->second;
        } else {
          inner += std::conj(found->second) * value;
        }
      }
      result += _B[axis] * inner.real();
    }
    return result;
  }

  /// The second-order contact-transformed coupling between two harmonic
  /// states: <a|V4 + H_Cor|b> + 1/2 sum_q <a|V3|q><q|V3|b>
  /// [1/(E_a - E_q) + 1/(E_b - E_q)]. The direct cubic matrix element is added
  /// by the caller for Fermi pairs.
  double EffectiveCoupling(const Occupations& left, const Occupations& right) const {
    double coupling = MatrixElementV4(left, right) + MatrixElementHCor(left, right);
    const RealSparse leftV3 = ApplyV3(left);
    const RealSparse rightV3 = ApplyV3(right);
    const double leftEnergy = HarmonicEnergy(left);
    const double rightEnergy = HarmonicEnergy(right);
    for (const auto& [occupation, leftValue] : leftV3) {
      const auto found = rightV3.find(occupation);
      if (found == rightV3.end()) {
        continue;
      }
      const double middleEnergy = HarmonicEnergy(occupation);
      const double dLeft = leftEnergy - middleEnergy;
      const double dRight = rightEnergy - middleEnergy;
      if (std::abs(dLeft) < 1e-12 || std::abs(dRight) < 1e-12) {
        continue;
      }
      coupling += 0.5 * leftValue * found->second * (1.0 / dLeft + 1.0 / dRight);
    }
    return coupling;
  }

  /// The direct cubic matrix element <a|V3|b> between two harmonic states.
  double MatrixElementV3(const Occupations& left, const Occupations& right) const {
    const RealSparse applied = ApplyV3(right);
    const auto found = applied.find(left);
    return found == applied.end() ? 0.0 : found->second;
  }

 private:
  void BuildOperators() {
    const int n = kFockLimit;
    _q.assign(n * n, 0.0);
    _p.assign(n * n, std::complex<double>{0.0, 0.0});
    for (int level = 0; level + 1 < n; ++level) {
      const double root = std::sqrt(static_cast<double>(level + 1)) / std::sqrt(2.0);
      _q[level * n + (level + 1)] = root;
      _q[(level + 1) * n + level] = root;
      _p[level * n + (level + 1)] = std::complex<double>{0.0, -root};
      _p[(level + 1) * n + level] = std::complex<double>{0.0, root};
    }
    _qPower.assign(5, std::vector<double>(n * n, 0.0));
    _qPower[0].assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      _qPower[0][i * n + i] = 1.0;
    }
    for (int power = 1; power <= 4; ++power) {
      for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
          double sum = 0.0;
          for (int k = 0; k < n; ++k) {
            sum += _qPower[power - 1][row * n + k] * _q[k * n + column];
          }
          _qPower[power][row * n + column] = sum;
        }
      }
    }
  }

  void BuildCubicTerms() {
    for (std::size_t i = 0; i < _modes; ++i) {
      for (std::size_t j = i; j < _modes; ++j) {
        for (std::size_t k = j; k < _modes; ++k) {
          const double value = _phi3[(i * _modes + j) * _modes + k];
          if (value == 0.0) {
            continue;
          }
          PolyTerm term;
          term.coefficient = value;
          for (std::uint32_t mode : {static_cast<std::uint32_t>(i),
                                     static_cast<std::uint32_t>(j),
                                     static_cast<std::uint32_t>(k)}) {
            bool merged = false;
            for (auto& [existing, power] : term.modes) {
              if (existing == static_cast<int>(mode)) {
                ++power;
                merged = true;
                break;
              }
            }
            if (!merged) {
              term.modes.emplace_back(static_cast<int>(mode), 1);
            }
          }
          double denominator = 1.0;
          for (const auto& [mode, power] : term.modes) {
            (void)mode;
            denominator *= Factorial(power);
          }
          term.coefficient /= denominator;
          _cubicTerms.push_back(std::move(term));
        }
      }
    }
  }

  void BuildQuarticTerms() {
    for (std::size_t i = 0; i < _modes; ++i) {
      for (std::size_t j = i; j < _modes; ++j) {
        for (std::size_t k = j; k < _modes; ++k) {
          for (std::size_t l = k; l < _modes; ++l) {
            const double value = QuarticValue(i, j, k, l);
            if (value == 0.0) {
              continue;
            }
            PolyTerm term;
            for (std::uint32_t mode : {static_cast<std::uint32_t>(i),
                                       static_cast<std::uint32_t>(j),
                                       static_cast<std::uint32_t>(k),
                                       static_cast<std::uint32_t>(l)}) {
              bool merged = false;
              for (auto& [existing, power] : term.modes) {
                if (existing == static_cast<int>(mode)) {
                  ++power;
                  merged = true;
                  break;
                }
              }
              if (!merged) {
                term.modes.emplace_back(static_cast<int>(mode), 1);
              }
            }
            double denominator = 1.0;
            for (const auto& [mode, power] : term.modes) {
              (void)mode;
              denominator *= Factorial(power);
            }
            term.coefficient = value / denominator;
            _quarticTerms.push_back(std::move(term));
          }
        }
      }
    }
  }

  void BuildCoriolisTerms() {
    _coriolisTerms.resize(3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      for (std::size_t i = 0; i < _modes; ++i) {
        for (std::size_t j = i + 1; j < _modes; ++j) {
          const double z = _zeta[(axis * _modes + i) * _modes + j];
          if (z == 0.0) {
            continue;
          }
          const double c1 = z * std::sqrt(_omega[j] / _omega[i]);
          const double c2 = z * std::sqrt(_omega[i] / _omega[j]);
          _coriolisTerms[axis].push_back(
              CoriolisTerm{static_cast<int>(i), static_cast<int>(j),
                           std::complex<double>{c1, 0.0}});
          _coriolisTerms[axis].push_back(
              CoriolisTerm{static_cast<int>(j), static_cast<int>(i),
                           std::complex<double>{-c2, 0.0}});
        }
      }
    }
  }

  double QuarticValue(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const {
    const std::array<std::size_t, 4> indices = {i, j, k, l};
    for (std::size_t candidate = 0; candidate < 4; ++candidate) {
      const std::size_t repeated = indices[candidate];
      int count = 0;
      for (std::size_t value : indices) {
        if (value == repeated) {
          ++count;
        }
      }
      if (count < 2) {
        continue;
      }
      std::array<std::size_t, 2> remaining{};
      int seen = 0;
      int skipped = 0;
      for (std::size_t value : indices) {
        if (value == repeated && skipped < 2) {
          ++skipped;
          continue;
        }
        remaining[static_cast<std::size_t>(seen++)] = value;
      }
      return _phi4[(remaining[0] * _modes + remaining[1]) * _modes + repeated];
    }
    return 0.0;
  }

  ComplexSparse ApplyPi(std::size_t axis, const Occupations& state) const {
    ComplexSparse result;
    for (const CoriolisTerm& term : _coriolisTerms[axis]) {
      const int qFrom = state[static_cast<std::size_t>(term.modeQ)];
      const int pFrom = state[static_cast<std::size_t>(term.modeP)];
      for (int qTo = 0; qTo < kFockLimit; ++qTo) {
        const double qElement = _q[qFrom * kFockLimit + qTo];
        if (qElement == 0.0) {
          continue;
        }
        for (int pTo = 0; pTo < kFockLimit; ++pTo) {
          const std::complex<double> pElement = _p[pFrom * kFockLimit + pTo];
          if (pElement == std::complex<double>{0.0, 0.0}) {
            continue;
          }
          Occupations changed = state;
          changed[static_cast<std::size_t>(term.modeQ)] = qTo;
          changed[static_cast<std::size_t>(term.modeP)] = pTo;
          result[changed] += term.coefficient * qElement * pElement;
        }
      }
    }
    return result;
  }

  std::size_t _modes = 0;
  std::vector<double> _omega;
  std::vector<double> _phi3;
  std::vector<double> _phi4;
  std::vector<double> _B;
  std::vector<double> _zeta;
  std::vector<double> _q;
  std::vector<std::complex<double>> _p;
  std::vector<std::vector<double>> _qPower;
  std::vector<PolyTerm> _cubicTerms;
  std::vector<PolyTerm> _quarticTerms;
  std::vector<std::vector<CoriolisTerm>> _coriolisTerms;
};

std::vector<std::uint32_t> SortedKey(std::initializer_list<std::uint32_t> modes) {
  std::vector<std::uint32_t> key(modes);
  std::sort(key.begin(), key.end());
  return key;
}

}  // namespace

Vpt2Result ComputeVpt2(const HarmonicData& harmonic, const CubicQuarticResult& forceConstants,
                       const Vpt2Options& options) {
  return detail::GuardAllocation(nullptr, [&]() {
  const std::size_t modeCount = harmonic.vibrationalModeCount;
  const std::size_t dimension = 3 * harmonic.atomCount;
  if (harmonic.atomCount == 0 || modeCount == 0 || harmonic.frequencies.size() != modeCount ||
      harmonic.frequenciesHartree.size() != modeCount ||
      harmonic.eigenvalues.size() != modeCount || harmonic.imaginary.size() != modeCount ||
      harmonic.normalModes.size() != dimension * modeCount) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "vpt2: the harmonic data is inconsistent");
  }
  if (forceConstants.modeCount != modeCount ||
      forceConstants.cubic.size() != modeCount * modeCount * modeCount ||
      forceConstants.quartic.size() != modeCount * modeCount ||
      forceConstants.quarticSemiDiagonal.size() != modeCount * modeCount * modeCount) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "vpt2: the force constants do not match the harmonic mode count");
  }
  if (!std::isfinite(options.fermiWindow) || !std::isfinite(options.fermiMartinThreshold) ||
      !std::isfinite(options.darlingDennisonWindow) ||
      !std::isfinite(options.darlingDennisonThreshold) || options.fermiWindow < 0.0 ||
      options.fermiMartinThreshold < 0.0 || options.darlingDennisonWindow < 0.0 ||
      options.darlingDennisonThreshold < 0.0) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "vpt2: the resonance thresholds must be non-negative and finite");
  }
  if (!AllFinite(harmonic.frequencies) || !AllFinite(harmonic.frequenciesHartree) ||
      !AllFinite(harmonic.eigenvalues) || !AllFinite(harmonic.normalModes) ||
      !AllFinite(forceConstants.cubic) || !AllFinite(forceConstants.quartic) ||
      !AllFinite(forceConstants.quarticSemiDiagonal)) {
    return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                   "vpt2: frequencies, normal modes and force constants must be finite");
  }
  for (double value : harmonic.rotationalConstants) {
    if (!std::isfinite(value) || value < 0.0) {
      return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                     "vpt2: rotational constants must be non-negative and finite");
    }
  }
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (std::size_t r = 0; r < 3; ++r) {
        dot += harmonic.principalAxes[a][r] * harmonic.principalAxes[b][r];
      }
      if (!std::isfinite(harmonic.principalAxes[a][b]) ||
          std::abs(dot - (a == b ? 1.0 : 0.0)) > 1e-8) {
        return Failure(Status::kInvalidArgument, Reason::kInvalidInput,
                       "vpt2: the principal axes are not orthonormal");
      }
    }
  }
  for (std::size_t i = 0; i < modeCount; ++i) {
    if (harmonic.imaginary[i] || harmonic.imaginaryModeCount > 0 ||
        !(harmonic.frequenciesHartree[i] > 0.0) || !(harmonic.frequencies[i] > 0.0)) {
      return Failure(Status::kInvalidArgument, Reason::kVpt2NotMinimum,
                     "vpt2: a minimum without imaginary or zero modes is required");
    }
  }
  for (std::size_t i = 0; i < modeCount; ++i) {
    for (std::size_t j = i + 1; j < modeCount; ++j) {
      const double scale = std::max(harmonic.frequencies[i], harmonic.frequencies[j]);
      if (std::abs(harmonic.frequencies[i] - harmonic.frequencies[j]) <= 1e-6 * scale) {
        return Failure(Status::kUnsupported, Reason::kVpt2DegenerateModes,
                       "vpt2: degenerate vibrational frequencies are not supported");
      }
    }
  }

  const std::size_t M = modeCount;
  std::vector<double> omega(M, 0.0);
  std::vector<double> omegaAu(M, 0.0);
  for (std::size_t i = 0; i < M; ++i) {
    omega[i] = harmonic.frequencies[i];
    omegaAu[i] = harmonic.frequenciesHartree[i];
  }

  std::vector<double> phi3(M * M * M, 0.0);
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < M; ++j) {
      for (std::size_t k = 0; k < M; ++k) {
        const std::size_t index = (i * M + j) * M + k;
        phi3[index] = forceConstants.cubic[index] * kHartreeToCm /
                      std::sqrt(omegaAu[i] * omegaAu[j] * omegaAu[k]);
      }
    }
  }
  std::vector<double> phi4Semi(M * M * M, 0.0);
  for (std::size_t p = 0; p < M; ++p) {
    for (std::size_t q = 0; q < M; ++q) {
      for (std::size_t r = 0; r < M; ++r) {
        const std::size_t index = (p * M + q) * M + r;
        phi4Semi[index] = forceConstants.quarticSemiDiagonal[index] * kHartreeToCm /
                          (std::sqrt(omegaAu[p] * omegaAu[q]) * omegaAu[r]);
      }
    }
  }
  const auto quarticValue = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    const std::array<std::size_t, 4> indices = {i, j, k, l};
    for (std::size_t candidate = 0; candidate < 4; ++candidate) {
      const std::size_t repeated = indices[candidate];
      int count = 0;
      for (std::size_t value : indices) {
        if (value == repeated) {
          ++count;
        }
      }
      if (count < 2) {
        continue;
      }
      std::array<std::size_t, 2> remaining{};
      int seen = 0;
      int skipped = 0;
      for (std::size_t value : indices) {
        if (value == repeated && skipped < 2) {
          ++skipped;
          continue;
        }
        remaining[static_cast<std::size_t>(seen++)] = value;
      }
      return phi4Semi[(remaining[0] * M + remaining[1]) * M + repeated];
    }
    return 0.0;
  };

  // Coriolis coupling constants about the principal axes.
  std::vector<double> zeta(3 * M * M, 0.0);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::array<double, 3>& a = harmonic.principalAxes[axis];
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = 0; j < M; ++j) {
        double sum = 0.0;
        for (std::size_t atom = 0; atom < harmonic.atomCount; ++atom) {
          const std::size_t base = 3 * atom;
          const double x = harmonic.normalModes[(base + 0) * M + j];
          const double y = harmonic.normalModes[(base + 1) * M + j];
          const double z = harmonic.normalModes[(base + 2) * M + j];
          const double cx = a[1] * z - a[2] * y;
          const double cy = a[2] * x - a[0] * z;
          const double cz = a[0] * y - a[1] * x;
          sum += harmonic.normalModes[(base + 0) * M + i] * cx +
                 harmonic.normalModes[(base + 1) * M + i] * cy +
                 harmonic.normalModes[(base + 2) * M + i] * cz;
        }
        zeta[(axis * M + i) * M + j] = sum;
      }
    }
  }

  std::vector<double> B(3, 0.0);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    B[axis] = harmonic.rotationalConstants[axis];
  }

  using FermiPair = std::pair<std::size_t, std::size_t>;
  std::set<FermiPair> type1Pairs;
  std::set<std::tuple<std::size_t, std::size_t, std::size_t>> type2Triples;
  std::vector<Vpt2Resonance> resonances;
  if (options.deperturbFermi) {
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t k = 0; k < M; ++k) {
        if (i == k) {
          continue;
        }
        const double gap = std::abs(2.0 * omega[i] - omega[k]);
        if (gap > options.fermiWindow) {
          continue;
        }
        const double phi = phi3[(k * M + i) * M + i];
        double martin = 0.0;
        if (gap > 0.0) {
          martin = std::pow(phi, 4) / (256.0 * gap * gap * gap);
        } else {
          martin = phi == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
        }
        if (martin < options.fermiMartinThreshold || phi == 0.0) {
          continue;
        }
        type1Pairs.insert({k, i});
        Vpt2Resonance resonance;
        resonance.kind = Vpt2ResonanceKind::kFermiType1;
        resonance.leftModes = SortedKey({static_cast<std::uint32_t>(k)});
        resonance.rightModes = SortedKey(
            {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i)});
        resonance.harmonicGap = gap;
        resonance.coupling = phi / 4.0;
        resonance.martin = martin;
        resonances.push_back(std::move(resonance));
      }
    }
    for (std::size_t k = 0; k < M; ++k) {
      for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = i + 1; j < M; ++j) {
          if (i == k || j == k) {
            continue;
          }
          const double gap = std::abs(omega[i] + omega[j] - omega[k]);
          if (gap > options.fermiWindow) {
            continue;
          }
          const double phi = phi3[(k * M + i) * M + j];
          double martin = 0.0;
          if (gap > 0.0) {
            martin = std::pow(phi, 4) / (64.0 * gap * gap * gap);
          } else {
            martin = phi == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
          }
          if (martin < options.fermiMartinThreshold || phi == 0.0) {
            continue;
          }
          type2Triples.insert({k, i, j});
          type2Triples.insert({k, j, i});
          Vpt2Resonance resonance;
          resonance.kind = Vpt2ResonanceKind::kFermiType2;
          resonance.leftModes = SortedKey({static_cast<std::uint32_t>(k)});
          resonance.rightModes = SortedKey(
              {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
          resonance.harmonicGap = gap;
          resonance.coupling = phi / (2.0 * std::sqrt(2.0));
          resonance.martin = martin;
          resonances.push_back(std::move(resonance));
        }
      }
    }
  }

  const auto resonant = [&](std::size_t fundamental, std::size_t i, std::size_t j) {
    if (options.deperturbFermi) {
      if (i == j && type1Pairs.find({fundamental, i}) != type1Pairs.end()) {
        return true;
      }
    }
    return type2Triples.find({fundamental, i, j}) != type2Triples.end();
  };

  std::vector<double> chi(M * M, 0.0);
  double chi0Raw = 0.0;
  for (std::size_t i = 0; i < M; ++i) {
    const double iiii = quarticValue(i, i, i, i);
    chi0Raw += iiii;
    chi0Raw -= (7.0 / 9.0) * phi3[(i * M + i) * M + i] * phi3[(i * M + i) * M + i] / omega[i];
    double value = iiii;
    for (std::size_t k = 0; k < M; ++k) {
      const double phi = phi3[(i * M + i) * M + k];
      if (options.deperturbFermi && type1Pairs.find({k, i}) != type1Pairs.end()) {
        value -= (phi * phi / 2.0) * (1.0 / (2.0 * omega[i] + omega[k]) + 4.0 / omega[k]);
      } else {
        value -= (8.0 * omega[i] * omega[i] - 3.0 * omega[k] * omega[k]) * phi * phi /
                 (omega[k] * (4.0 * omega[i] * omega[i] - omega[k] * omega[k]));
      }
    }
    chi[i * M + i] = value / 16.0;
  }

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < M; ++j) {
      if (j == i) {
        continue;
      }
      if (options.deperturbFermi && type1Pairs.find({i, j}) != type1Pairs.end()) {
        const double phi = phi3[(i * M + j) * M + j];
        chi0Raw -= 3.0 * omega[j] * phi * phi /
                   (4.0 * omega[j] * omega[j] + 2.0 * omega[i] * omega[j]);
      } else {
        const double phi = phi3[(i * M + j) * M + j];
        chi0Raw += 3.0 * omega[i] * phi * phi /
                   (4.0 * omega[j] * omega[j] - omega[i] * omega[i]);
      }
      double value = quarticValue(i, i, j, j);
      double rotational = 0.0;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double z = zeta[(axis * M + i) * M + j];
        rotational += B[axis] * z * z;
      }
      value += 4.0 * (omega[i] * omega[i] + omega[j] * omega[j]) /
               (omega[i] * omega[j]) * rotational;
      for (std::size_t k = 0; k < M; ++k) {
        value -= phi3[(i * M + i) * M + k] * phi3[(j * M + j) * M + k] / omega[k];
        const double wi = omega[i];
        const double wj = omega[j];
        const double wk = omega[k];
        double d_ij = 0.0;
        double d_0 = 0.0;
        // With F1 = wi+wj-wk, F2 = wi+wj+wk, F3 = wi-wj+wk, F4 =
        // wi-wj-wk, the partial fractions of -8 wi wj wk / (F1 F2 F3 F4)
        // are 1/F1 - 1/F2 + 1/F3 - 1/F4; each resonant branch drops the
        // singular term.
        if (resonant(k, i, j)) {
          d_ij = (1.0 / (wi + wj + wk) + 1.0 / (-wi + wj + wk) + 1.0 / (wi - wj + wk)) / -2.0;
          d_0 = -1.0 / (wi + wj + wk) + 1.0 / (wi - wj + wk) - 1.0 / (wi - wj - wk);
        } else if (resonant(i, j, k)) {
          d_ij = (1.0 / (wi + wj + wk) - 1.0 / (wi + wj - wk) + 1.0 / (wi - wj + wk)) / -2.0;
          d_0 = 1.0 / (wi + wj - wk) - 1.0 / (wi + wj + wk) + 1.0 / (wi - wj + wk);
        } else if (resonant(j, i, k)) {
          d_ij = (1.0 / (wi + wj + wk) - 1.0 / (wi + wj - wk) + 1.0 / (-wi + wj + wk)) / -2.0;
          d_0 = 1.0 / (wi + wj - wk) - 1.0 / (wi + wj + wk) - 1.0 / (wi - wj - wk);
        } else {
          const double delta = (wi + wj - wk) * (wi + wj + wk) * (wi - wj + wk) * (wi - wj - wk);
          d_ij = 2.0 * wk * (wi * wi + wj * wj - wk * wk) / delta;
          d_0 = -8.0 * wi * wj * wk / delta;
        }
        const double phi = phi3[(i * M + j) * M + k];
        value += phi * phi * d_ij;
        if (j > i && k > j) {
          chi0Raw += 2.0 * phi * phi * d_0;
        }
      }
      chi[i * M + j] = value / 4.0;
    }
  }
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = i + 1; j < M; ++j) {
      const double average = 0.5 * (chi[i * M + j] + chi[j * M + i]);
      chi[i * M + j] = average;
      chi[j * M + i] = average;
    }
  }
  // The Watson constant is a three-axis-rotor term; a linear molecule has no
  // such term in chi0 (the rectilinear stretch of a diatomic is exact).
  if (!harmonic.linear) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      double zetaSum = 0.0;
      for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = i + 1; j < M; ++j) {
          const double z = zeta[(axis * M + i) * M + j];
          zetaSum += z * z;
        }
      }
      chi0Raw -= 16.0 * B[axis] * (1.0 + 2.0 * zetaSum);
    }
  }
  const double chi0 = chi0Raw / 64.0;

  Vpt2Result result;
  result.modeCount = M;
  result.harmonicFrequencies = omega;
  result.chi = chi;
  result.chi0 = chi0;
  result.fermiWindow = options.fermiWindow;
  result.fermiMartinThreshold = options.fermiMartinThreshold;
  result.darlingDennisonWindow = options.darlingDennisonWindow;
  result.darlingDennisonThreshold = options.darlingDennisonThreshold;
  result.resonances = std::move(resonances);

  double harmonicZpe = 0.0;
  double zpe = chi0;
  for (std::size_t i = 0; i < M; ++i) {
    harmonicZpe += 0.5 * omega[i];
    zpe += 0.5 * omega[i] + 0.25 * chi[i * M + i];
  }
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = i + 1; j < M; ++j) {
      zpe += 0.25 * chi[i * M + j];
    }
  }
  result.zeroPointEnergyHarmonic = harmonicZpe;
  result.zeroPointEnergy = zpe;
  result.zeroPointEnergyHartree = zpe / kHartreeToCm;

  result.fundamentalsDeperturbed.assign(M, 0.0);
  result.overtonesDeperturbed.assign(M, 0.0);
  result.combinationsDeperturbed.assign(M * M, 0.0);
  for (std::size_t i = 0; i < M; ++i) {
    double fundamental = omega[i] + 2.0 * chi[i * M + i];
    double overtone = 2.0 * omega[i] + 6.0 * chi[i * M + i];
    for (std::size_t j = 0; j < M; ++j) {
      if (j != i) {
        fundamental += 0.5 * chi[i * M + j];
        overtone += chi[i * M + j];
      }
    }
    result.fundamentalsDeperturbed[i] = fundamental;
    result.overtonesDeperturbed[i] = overtone;
  }
  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = i + 1; j < M; ++j) {
      double combination = omega[i] + omega[j] + 2.0 * chi[i * M + i] + 2.0 * chi[j * M + j] +
                           2.0 * chi[i * M + j];
      for (std::size_t k = 0; k < M; ++k) {
        if (k != i && k != j) {
          combination += 0.5 * (chi[i * M + k] + chi[j * M + k]);
        }
      }
      result.combinationsDeperturbed[i * M + j] = combination;
      result.combinationsDeperturbed[j * M + i] = combination;
    }
  }
  result.fundamentals = result.fundamentalsDeperturbed;
  result.overtones = result.overtonesDeperturbed;
  result.combinations = result.combinationsDeperturbed;

  if (!options.variational || !options.deperturbFermi) {
    return result;
  }

  FockSpace fock(M, omega, phi3, phi4Semi, B, zeta);
  std::vector<Vpt2Resonance> variationalResonances = result.resonances;
  if (options.includeDarlingDennison) {
    // 1-1 Darling-Dennison: fundamentals with a harmonic frequency gap at
    // most darlingDennisonWindow.
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = i + 1; j < M; ++j) {
        const double gap = std::abs(omega[i] - omega[j]);
        if (gap > options.darlingDennisonWindow) {
          continue;
        }
        const Occupations left = fock.Occupation({static_cast<std::uint32_t>(i)});
        const Occupations right = fock.Occupation({static_cast<std::uint32_t>(j)});
        const double coupling = fock.EffectiveCoupling(left, right);
        if (!std::isfinite(coupling) || std::abs(coupling) < options.darlingDennisonThreshold) {
          continue;
        }
        Vpt2Resonance resonance;
        resonance.kind = Vpt2ResonanceKind::kDarlingDennison11;
        resonance.leftModes = {static_cast<std::uint32_t>(i)};
        resonance.rightModes = {static_cast<std::uint32_t>(j)};
        resonance.harmonicGap = gap;
        resonance.coupling = coupling;
        variationalResonances.push_back(std::move(resonance));
      }
    }
    // 2-2 Darling-Dennison: two-quanta states.
    struct TwoQuantaState {
      std::vector<std::uint32_t> key;
      double harmonicEnergy = 0.0;
    };
    std::vector<TwoQuantaState> twoQuanta;
    for (std::size_t i = 0; i < M; ++i) {
      twoQuanta.push_back(
          TwoQuantaState{SortedKey({static_cast<std::uint32_t>(i),
                                    static_cast<std::uint32_t>(i)}),
                         2.0 * omega[i]});
    }
    for (std::size_t i = 0; i < M; ++i) {
      for (std::size_t j = i + 1; j < M; ++j) {
        twoQuanta.push_back(
            TwoQuantaState{SortedKey({static_cast<std::uint32_t>(i),
                                      static_cast<std::uint32_t>(j)}),
                           omega[i] + omega[j]});
      }
    }
    for (std::size_t a = 0; a < twoQuanta.size(); ++a) {
      for (std::size_t b = a + 1; b < twoQuanta.size(); ++b) {
        const double gap = std::abs(twoQuanta[a].harmonicEnergy - twoQuanta[b].harmonicEnergy);
        if (gap > options.darlingDennisonWindow) {
          continue;
        }
        const Occupations left = fock.Occupation(twoQuanta[a].key);
        const Occupations right = fock.Occupation(twoQuanta[b].key);
        const double coupling = fock.EffectiveCoupling(left, right);
        if (!std::isfinite(coupling) || std::abs(coupling) < options.darlingDennisonThreshold) {
          continue;
        }
        Vpt2Resonance resonance;
        resonance.kind = Vpt2ResonanceKind::kDarlingDennison22;
        std::vector<std::uint32_t> leftKey = twoQuanta[a].key;
        std::vector<std::uint32_t> rightKey = twoQuanta[b].key;
        if (rightKey < leftKey) {
          std::swap(leftKey, rightKey);
        }
        resonance.leftModes = std::move(leftKey);
        resonance.rightModes = std::move(rightKey);
        resonance.harmonicGap = gap;
        resonance.coupling = coupling;
        variationalResonances.push_back(std::move(resonance));
      }
    }
  }
  result.resonances = variationalResonances;
  if (variationalResonances.empty()) {
    return result;
  }

  std::map<std::vector<std::uint32_t>, std::size_t> stateIndex;
  std::vector<std::vector<std::uint32_t>> stateKeys;
  const auto indexOf = [&](const std::vector<std::uint32_t>& key) {
    const auto found = stateIndex.find(key);
    if (found != stateIndex.end()) {
      return found->second;
    }
    const std::size_t index = stateKeys.size();
    stateKeys.push_back(key);
    stateIndex[key] = index;
    return index;
  };
  std::map<std::pair<std::size_t, std::size_t>, double> couplings;
  for (const Vpt2Resonance& resonance : variationalResonances) {
    const std::size_t left = indexOf(resonance.leftModes);
    const std::size_t right = indexOf(resonance.rightModes);
    if (left == right) {
      continue;
    }
    const auto edge = std::minmax(left, right);
    couplings[{edge.first, edge.second}] += resonance.coupling;
  }
  if (couplings.empty()) {
    return result;
  }

  const std::size_t stateCount = stateKeys.size();
  std::vector<std::size_t> parent(stateCount);
  for (std::size_t i = 0; i < stateCount; ++i) {
    parent[i] = i;
  }
  const auto findRoot = [&](std::size_t node) {
    while (parent[node] != node) {
      parent[node] = parent[parent[node]];
      node = parent[node];
    }
    return node;
  };
  const auto unite = [&](std::size_t left, std::size_t right) {
    const std::size_t leftRoot = findRoot(left);
    const std::size_t rightRoot = findRoot(right);
    if (leftRoot != rightRoot) {
      parent[rightRoot] = leftRoot;
    }
  };
  for (const auto& [edge, value] : couplings) {
    (void)value;
    unite(edge.first, edge.second);
  }
  std::map<std::size_t, std::vector<std::size_t>> components;
  for (std::size_t i = 0; i < stateCount; ++i) {
    components[findRoot(i)].push_back(i);
  }

  const auto deperturbedEnergy = [&](const std::vector<std::uint32_t>& key) {
    if (key.size() == 1) {
      return result.fundamentalsDeperturbed[key[0]];
    }
    if (key.size() == 2 && key[0] == key[1]) {
      return result.overtonesDeperturbed[key[0]];
    }
    return result.combinationsDeperturbed[key[0] * M + key[1]];
  };

  for (const auto& [root, members] : components) {
    (void)root;
    if (members.size() < 2) {
      continue;
    }
    std::map<std::size_t, std::size_t> localIndex;
    for (std::size_t i = 0; i < members.size(); ++i) {
      localIndex[members[i]] = i;
    }
    const std::size_t n = members.size();
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      matrix[i * n + i] = deperturbedEnergy(stateKeys[members[i]]);
    }
    for (const auto& [edge, coupling] : couplings) {
      const auto left = localIndex.find(edge.first);
      const auto right = localIndex.find(edge.second);
      if (left == localIndex.end() || right == localIndex.end()) {
        continue;
      }
      matrix[left->second * n + right->second] += coupling;
      matrix[right->second * n + left->second] += coupling;
    }
    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;
    if (!internal::SymmetricEigen(matrix, n, eigenvalues, eigenvectors)) {
      return Failure(Status::kNotConverged, Reason::kEigenFailure,
                     "vpt2: a variational polyad did not diagonalise");
    }
    std::vector<std::size_t> assignment(n, 0);
    std::vector<bool> rowUsed(n, false);
    std::vector<bool> columnUsed(n, false);
    for (std::size_t iteration = 0; iteration < n; ++iteration) {
      double best = -1.0;
      std::size_t bestRow = 0;
      std::size_t bestColumn = 0;
      for (std::size_t row = 0; row < n; ++row) {
        if (rowUsed[row]) {
          continue;
        }
        for (std::size_t column = 0; column < n; ++column) {
          if (columnUsed[column]) {
            continue;
          }
          const double weight = eigenvectors[row * n + column] *
                                eigenvectors[row * n + column];
          if (weight > best) {
            best = weight;
            bestRow = row;
            bestColumn = column;
          }
        }
      }
      assignment[bestRow] = bestColumn;
      rowUsed[bestRow] = true;
      columnUsed[bestColumn] = true;
    }
    for (std::size_t i = 0; i < n; ++i) {
      const std::vector<std::uint32_t>& key = stateKeys[members[i]];
      const double value = eigenvalues[assignment[i]];
      if (key.size() == 1) {
        result.fundamentals[key[0]] = value;
      } else if (key[0] == key[1]) {
        result.overtones[key[0]] = value;
      } else {
        result.combinations[key[0] * M + key[1]] = value;
        result.combinations[key[1] * M + key[0]] = value;
      }
    }
  }
  return result;
  });
}

}  // namespace procrustics
