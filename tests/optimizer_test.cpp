#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "force_fields.hpp"
#include "model_surfaces.hpp"
#include "procrustics/optimizer.hpp"
#include "symmetric_eigen.hpp"

namespace procrustics {
namespace {

constexpr double kAngstromToBohr = 1.8897261246257702;

/// A model surface of dimension D, exposed as a Surface over a 3N-atom
/// geometry: the first D coordinates are the model's, the rest are padded
/// with zero gradient and curvature.
class ModelAdapter final : public Surface {
 public:
  ModelAdapter(const testing::ModelSurface& model, std::size_t dimension)
      : model_(model), dimension_(dimension) {
    EXPECT_GE(dimension, model.Dimension());
  }

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    ++calls;
    point = SurfacePoint{};
    message.clear();
    if (coordinates.size() != dimension_) {
      message = "the coordinate count does not match the atom count";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "the empty request asks for nothing";
      return Status::kInvalidArgument;
    }
    const std::vector<double> reduced(coordinates.begin(),
                                      coordinates.begin() +
                                          static_cast<std::ptrdiff_t>(model_.Dimension()));
    const testing::OraclePoint evaluated = model_.Evaluate(reduced);
    point.energy = evaluated.energy;
    point.converged = true;
    point.fulfilled = request & Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient.assign(dimension_, 0.0);
      for (std::size_t i = 0; i < model_.Dimension(); ++i) {
        point.gradient[i] = evaluated.gradient[i];
      }
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian)) {
      point.hessian.assign(dimension_ * dimension_, 0.0);
      for (std::size_t i = 0; i < model_.Dimension(); ++i) {
        for (std::size_t j = 0; j < model_.Dimension(); ++j) {
          point.hessian[i * dimension_ + j] =
              evaluated.hessian[i * model_.Dimension() + j];
        }
      }
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

  std::size_t calls = 0;

 private:
  const testing::ModelSurface& model_;
  std::size_t dimension_;
};

/// A Surface whose gradient is a fixed surface's negated: the wrong-sign
/// control.
class SignFlippedSurface final : public Surface {
 public:
  explicit SignFlippedSurface(Surface& inner) : inner_(inner) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    const Status status = inner_.Evaluate(coordinates, request, point, message);
    if (status != Status::kOk) {
      return status;
    }
    for (double& value : point.gradient) {
      value = -value;
    }
    return Status::kOk;
  }

 private:
  Surface& inner_;
};

/// A Surface that refuses every Hessian request by name.
class HessianRefusingSurface final : public Surface {
 public:
  explicit HessianRefusingSurface(Surface& inner) : inner_(inner) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (HasRequest(request, Request::kHessian)) {
      message = "this surface serves no second derivatives";
      return Status::kUnsupported;
    }
    return inner_.Evaluate(coordinates, request, point, message);
  }

 private:
  Surface& inner_;
};

/// A Surface whose Hessian answers are never converged. The numbers are the
/// inner surface's; the flag says its own contract forbids using them.
class UnconvergedHessianSurface final : public Surface {
 public:
  explicit UnconvergedHessianSurface(Surface& inner) : inner_(inner) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    const Status status = inner_.Evaluate(coordinates, request, point, message);
    if (status == Status::kOk && HasRequest(request, Request::kHessian)) {
      point.converged = false;
      ++hessianAnswers;
    }
    return status;
  }

  std::size_t hessianAnswers = 0;

 private:
  Surface& inner_;
};

/// A CO2-like force field: two harmonic C-O bonds and a bending term with its
/// minimum at the linear geometry, E = k_theta (1 + cos angle), with the
/// analytic gradient.
class LinearBendingSurface final : public Surface {
 public:
  static constexpr double kBondLength = 2.2;  // Bohr
  static constexpr double kBondForce = 1.0;
  static constexpr double kBendForce = 1.0;

  static double Energy(std::span<const double> x) {
    // Atom order O, C, O: the carbon is the centre.
    const std::array<double, 3> carbon{x[3], x[4], x[5]};
    constexpr std::array<std::size_t, 2> arms{0, 2};
    double energy = 0.0;
    std::array<double, 3> unit[2]{};
    for (std::size_t arm = 0; arm < 2; ++arm) {
      std::array<double, 3> d{};
      for (std::size_t k = 0; k < 3; ++k) {
        d[k] = x[3 * arms[arm] + k] - carbon[k];
      }
      const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      const double stretch = r - kBondLength;
      energy += 0.5 * kBondForce * stretch * stretch;
      for (std::size_t k = 0; k < 3; ++k) {
        unit[arm][k] = d[k] / r;
      }
    }
    const double cosine = unit[0][0] * unit[1][0] + unit[0][1] * unit[1][1] +
                          unit[0][2] * unit[1][2];
    return energy + kBendForce * (1.0 + cosine);
  }

  /// The analytic gradient: the two bonds and the angle at the carbon, with
  /// the Bakken-Helgaker angle derivative.
  static std::vector<double> Gradient(std::span<const double> x) {
    constexpr std::array<std::size_t, 2> arms{0, 2};
    std::vector<double> gradient(9, 0.0);
    const std::array<double, 3> carbon{x[3], x[4], x[5]};
    std::array<std::array<double, 3>, 2> unit{};
    std::array<double, 2> length{};
    for (std::size_t arm = 0; arm < 2; ++arm) {
      std::array<double, 3> d{};
      for (std::size_t k = 0; k < 3; ++k) {
        d[k] = x[3 * arms[arm] + k] - carbon[k];
      }
      const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      length[arm] = r;
      for (std::size_t k = 0; k < 3; ++k) {
        unit[arm][k] = d[k] / r;
      }
      const double force = kBondForce * (r - kBondLength);
      for (std::size_t k = 0; k < 3; ++k) {
        gradient[3 * arms[arm] + k] += force * unit[arm][k];
        gradient[3 + k] -= force * unit[arm][k];
      }
    }
    const double cosine = unit[0][0] * unit[1][0] + unit[0][1] * unit[1][1] +
                          unit[0][2] * unit[1][2];
    const double sine = std::sqrt(std::max(1.0 - cosine * cosine, 1e-30));
    const double weight = -kBendForce * sine;  // dE/dtheta for k (1 + cos theta)
    for (std::size_t k = 0; k < 3; ++k) {
      const double du = (cosine * unit[0][k] - unit[1][k]) / (length[0] * sine);
      const double dv = (cosine * unit[1][k] - unit[0][k]) / (length[1] * sine);
      gradient[k] += weight * du;
      gradient[6 + k] += weight * dv;
      gradient[3 + k] -= weight * (du + dv);
    }
    return gradient;
  }

  /// A central-difference Cartesian Hessian of the analytic gradient at x
  /// (step 1e-5, symmetrised), for the caller-supplied initial-Hessian path.
  static std::vector<double> Hessian(std::span<const double> x) {
    constexpr double kH = 1e-5;
    std::vector<double> h(81, 0.0);
    for (std::size_t c = 0; c < 9; ++c) {
      std::vector<double> plus(x.begin(), x.end());
      std::vector<double> minus(x.begin(), x.end());
      plus[c] += kH;
      minus[c] -= kH;
      const std::vector<double> gp = Gradient(plus);
      const std::vector<double> gm = Gradient(minus);
      for (std::size_t r = 0; r < 9; ++r) {
        h[r * 9 + c] = (gp[r] - gm[r]) / (2.0 * kH);
      }
    }
    std::vector<double> symmetric(81, 0.0);
    for (std::size_t r = 0; r < 9; ++r) {
      for (std::size_t c = 0; c < 9; ++c) {
        symmetric[r * 9 + c] = 0.5 * (h[r * 9 + c] + h[c * 9 + r]);
      }
    }
    return symmetric;
  }

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    point = SurfacePoint{};
    message.clear();
    if (coordinates.size() != 9) {
      message = "the surface takes three atoms";
      return Status::kInvalidArgument;
    }
    point.energy = Energy(coordinates);
    point.converged = true;
    point.fulfilled = Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      point.gradient = Gradient(coordinates);
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    return Status::kOk;
  }
};

/// A Surface that refuses an energy-only request — the optimiser's diagnostic
/// after a trust collapse — and answers everything else.
class DiagnosticRefusingSurface final : public Surface {
 public:
  explicit DiagnosticRefusingSurface(Surface& inner) : inner_(inner) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    if (request == Request::kEnergy) {
      message = "the surface refuses energy-only diagnostic evaluations";
      return Status::kSurfaceFailed;
    }
    return inner_.Evaluate(coordinates, request, point, message);
  }

 private:
  Surface& inner_;
};

/// A Surface that adds k (r_01 - target)^2 to another surface's energy: the
/// penalty control that must leave the bond residual far above the constraint
/// bar.
class PenaltySurface final : public Surface {
 public:
  PenaltySurface(Surface& inner, double target, double k)
      : inner_(inner), target_(target), k_(k) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    const Status status = inner_.Evaluate(coordinates, request, point, message);
    if (status != Status::kOk) {
      return status;
    }
    double difference[3];
    for (std::size_t d = 0; d < 3; ++d) {
      difference[d] = coordinates[d] - coordinates[3 + d];
    }
    const double r = std::sqrt(difference[0] * difference[0] + difference[1] * difference[1] +
                               difference[2] * difference[2]);
    point.energy += k_ * (r - target_) * (r - target_);
    if (HasRequest(point.fulfilled, Request::kGradient) && point.gradient.size() >= 6) {
      const double weight = 2.0 * k_ * (r - target_) / r;
      for (std::size_t d = 0; d < 3; ++d) {
        point.gradient[d] += weight * difference[d];
        point.gradient[3 + d] -= weight * difference[d];
      }
    }
    return Status::kOk;
  }

 private:
  Surface& inner_;
  double target_ = 0.0;
  double k_ = 0.0;
};

/// A Surface whose energy is not finite: numbers the optimiser must refuse
/// rather than use.
class NonFiniteSurface final : public Surface {
 public:
  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    point = SurfacePoint{};
    message.clear();
    if (request == Request::kNone) {
      message = "the empty request asks for nothing";
      return Status::kInvalidArgument;
    }
    point.energy = std::nan("");
    point.gradient.assign(coordinates.size(), 0.0);
    point.converged = true;
    point.fulfilled = Request::kEnergy | Request::kGradient;
    return Status::kOk;
  }
};

/// A Surface that reports its evaluations as not converged.
class NeverConvergedSurface final : public Surface {
 public:
  NeverConvergedSurface(Surface& inner, bool onlyTrials) : inner_(inner), onlyTrials_(onlyTrials) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    ++calls;
    const Status status = inner_.Evaluate(coordinates, request, point, message);
    if (status == Status::kOk && (!onlyTrials_ || calls > 1)) {
      point.converged = false;
    }
    return status;
  }

  std::size_t calls = 0;

 private:
  Surface& inner_;
  bool onlyTrials_;
};

/// A rotation-invariant surface that is a two-dimensional function of the
/// two leading bond lengths: E = f(r01, r12). Used to embed the algebraic
/// oracles in a genuine molecular geometry.
class BondFunctionSurface final : public Surface {
 public:
  using Function = std::function<double(double, double)>;
  /// The 2x2 Hessian of the bond function, row-major.
  using HessianFunction = std::function<std::array<double, 4>(double, double)>;

  explicit BondFunctionSurface(Function function, HessianFunction hessian = {})
      : function_(std::move(function)), hessian_(std::move(hessian)) {}

  Status Evaluate(std::span<const double> coordinates, Request request, SurfacePoint& point,
                  std::string& message) override {
    ++calls;
    point = SurfacePoint{};
    message.clear();
    if (coordinates.size() != 9) {
      message = "the bond-function surface holds three atoms";
      return Status::kInvalidArgument;
    }
    if (request == Request::kNone) {
      message = "the empty request asks for nothing";
      return Status::kInvalidArgument;
    }
    const std::array<double, 2> q = {Distance(coordinates, 0, 1), Distance(coordinates, 1, 2)};
    point.energy = function_(q[0], q[1]);
    point.converged = true;
    point.fulfilled = request & Request::kEnergy;
    if (HasRequest(request, Request::kGradient)) {
      const std::array<double, 2> dq = Derivative(q[0], q[1]);
      point.gradient.assign(9, 0.0);
      for (std::size_t k = 0; k < 2; ++k) {
        const std::size_t i = k;
        const std::size_t j = k + 1;
        for (std::size_t d = 0; d < 3; ++d) {
          const double unit = (coordinates[3 * i + d] - coordinates[3 * j + d]) / q[k];
          point.gradient[3 * i + d] += dq[k] * unit;
          point.gradient[3 * j + d] -= dq[k] * unit;
        }
      }
      point.fulfilled = point.fulfilled | Request::kGradient;
    }
    if (HasRequest(request, Request::kHessian) && hessian_) {
      const std::array<double, 4> hq = hessian_(q[0], q[1]);
      const std::array<double, 2> dq = Derivative(q[0], q[1]);
      point.hessian.assign(81, 0.0);
      // grad vectors of the two bonds.
      std::array<std::array<double, 9>, 2> gradients{};
      for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t d = 0; d < 3; ++d) {
          const double unit = (coordinates[3 * k + d] - coordinates[3 * (k + 1) + d]) / q[k];
          gradients[k][3 * k + d] = unit;
          gradients[k][3 * (k + 1) + d] = -unit;
        }
      }
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          for (std::size_t i = 0; i < 9; ++i) {
            for (std::size_t j = 0; j < 9; ++j) {
              point.hessian[i * 9 + j] += hq[a * 2 + b] * gradients[a][i] * gradients[b][j];
            }
          }
        }
      }
      // The bond lengths' own second derivatives.
      for (std::size_t a = 0; a < 2; ++a) {
        const std::size_t first = a;
        const std::size_t second = a + 1;
        std::array<double, 3> unit{};
        for (std::size_t d = 0; d < 3; ++d) {
          unit[d] = (coordinates[3 * first + d] - coordinates[3 * second + d]) / q[a];
        }
        const std::array<std::size_t, 2> atoms = {first, second};
        for (std::size_t p = 0; p < 2; ++p) {
          for (std::size_t r = 0; r < 2; ++r) {
            const double sign = p == r ? 1.0 : -1.0;
            for (std::size_t d = 0; d < 3; ++d) {
              for (std::size_t e = 0; e < 3; ++e) {
                const double identity = d == e ? 1.0 : 0.0;
                point.hessian[(3 * atoms[p] + d) * 9 + (3 * atoms[r] + e)] +=
                    dq[a] * sign * (identity - unit[d] * unit[e]) / q[a];
              }
            }
          }
        }
      }
      point.fulfilled = point.fulfilled | Request::kHessian;
      point.hessianSource = HessianSource::kAnalytic;
    }
    return Status::kOk;
  }

  std::size_t calls = 0;

 private:
  double Distance(std::span<const double> coordinates, std::size_t i, std::size_t j) const {
    double sum = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
      const double difference = coordinates[3 * i + d] - coordinates[3 * j + d];
      sum += difference * difference;
    }
    return std::sqrt(sum);
  }

  std::array<double, 2> Derivative(double q0, double q1) const {
    // A central difference of the function, which keeps this test surface
    // independent of each oracle's analytic gradient code.
    constexpr double kStep = 1e-6;
    return {(function_(q0 + kStep, q1) - function_(q0 - kStep, q1)) / (2.0 * kStep),
            (function_(q0, q1 + kStep) - function_(q0, q1 - kStep)) / (2.0 * kStep)};
  }

  Function function_;
  HessianFunction hessian_;
};

/// A three-atom geometry with the two leading bonds set and a fixed angle.
std::vector<double> ThreeAtomGeometry(double firstBond, double secondBond) {
  constexpr double kAngle = 104.5 * std::numbers::pi / 180.0;
  return {0.0,
          0.0,
          0.0,
          firstBond,
          0.0,
          0.0,
          firstBond + secondBond * std::cos(kAngle),
          secondBond * std::sin(kAngle),
          0.0};
}

/// The two leading bond lengths of a three-atom geometry.
std::array<double, 2> Bonds(std::span<const double> coordinates) {
  auto distance = [coordinates](std::size_t i, std::size_t j) {
    double sum = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
      const double difference = coordinates[3 * i + d] - coordinates[3 * j + d];
      sum += difference * difference;
    }
    return std::sqrt(sum);
  };
  return {distance(0, 1), distance(1, 2)};
}

/// The surface's analytic Hessian at the start, for the exact-start path.
std::vector<double> StartHessian(Surface& surface, std::span<const double> start) {
  SurfacePoint point;
  std::string message;
  EXPECT_EQ(surface.Evaluate(start, Request::kEnergy | Request::kHessian, point, message),
            Status::kOk)
      << message;
  EXPECT_TRUE(HasRequest(point.fulfilled, Request::kHessian));
  return point.hessian;
}

/// A deterministic displacement of a point, for saddle starts.
std::vector<double> Displaced(std::span<const double> x, double amount) {
  std::vector<double> result(x.begin(), x.end());
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] += (i % 2 == 0 ? amount : -0.5 * amount);
  }
  return result;
}

double LargestForce(std::span<const double> gradient) {
  double largest = 0.0;
  for (double value : gradient) {
    largest = std::max(largest, std::abs(value));
  }
  return largest;
}

/// The distance between atoms \p i and \p j.
double PairDistance(std::span<const double> x, std::size_t i, std::size_t j) {
  double sum = 0.0;
  for (std::size_t d = 0; d < 3; ++d) {
    const double difference = x[3 * i + d] - x[3 * j + d];
    sum += difference * difference;
  }
  return std::sqrt(sum);
}

/// The angle i-j-k at \p x, in radians.
double ValenceAngle(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k) {
  double u[3];
  double v[3];
  for (std::size_t d = 0; d < 3; ++d) {
    u[d] = x[3 * i + d] - x[3 * j + d];
    v[d] = x[3 * k + d] - x[3 * j + d];
  }
  const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  return std::acos(std::clamp(uv / std::sqrt(uu * vv), -1.0, 1.0));
}

/// The dihedral i-j-k-l at \p x, in radians, in the library's convention.
double TorsionAngle(std::span<const double> x, std::size_t i, std::size_t j, std::size_t k,
                    std::size_t l) {
  const std::array<double, 3> ri{x[3 * i], x[3 * i + 1], x[3 * i + 2]};
  const std::array<double, 3> rj{x[3 * j], x[3 * j + 1], x[3 * j + 2]};
  const std::array<double, 3> rk{x[3 * k], x[3 * k + 1], x[3 * k + 2]};
  const std::array<double, 3> rl{x[3 * l], x[3 * l + 1], x[3 * l + 2]};
  std::array<double, 3> b0{};
  std::array<double, 3> b1{};
  std::array<double, 3> b2{};
  for (std::size_t d = 0; d < 3; ++d) {
    b0[d] = ri[d] - rj[d];
    b1[d] = rk[d] - rj[d];
    b2[d] = rl[d] - rk[d];
  }
  const double length = std::sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
  std::array<double, 3> axis{};
  for (std::size_t d = 0; d < 3; ++d) {
    axis[d] = b1[d] / length;
  }
  double b0Axis = 0.0;
  double b2Axis = 0.0;
  for (std::size_t d = 0; d < 3; ++d) {
    b0Axis += b0[d] * axis[d];
    b2Axis += b2[d] * axis[d];
  }
  std::array<double, 3> v{};
  std::array<double, 3> w{};
  for (std::size_t d = 0; d < 3; ++d) {
    v[d] = b0[d] - b0Axis * axis[d];
    w[d] = b2[d] - b2Axis * axis[d];
  }
  const double axisCrossV[3] = {axis[1] * v[2] - axis[2] * v[1],
                                axis[2] * v[0] - axis[0] * v[2],
                                axis[0] * v[1] - axis[1] * v[0]};
  return std::atan2(axisCrossV[0] * w[0] + axisCrossV[1] * w[1] + axisCrossV[2] * w[2],
                    v[0] * w[0] + v[1] * w[1] + v[2] * w[2]);
}

/// The Morse pair energy D ((1 - exp(-a (r - re)))^2 - 1).
double MorseEnergy(double r, double dissociation, double range, double reference) {
  const double exponential = std::exp(-range * (r - reference));
  return dissociation * ((1.0 - exponential) * (1.0 - exponential) - 1.0);
}

/// The minimum of a unimodal function on [low, high] by golden-section
/// search.
template <typename Function>
double GoldenSectionMinimum(Function function, double low, double high) {
  const double ratio = (std::sqrt(5.0) - 1.0) / 2.0;
  double a = low;
  double b = high;
  double c = b - ratio * (b - a);
  double d = a + ratio * (b - a);
  double fc = function(c);
  double fd = function(d);
  for (int iteration = 0; iteration < 200 && b - a > 1e-14; ++iteration) {
    if (fc < fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - ratio * (b - a);
      fc = function(c);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + ratio * (b - a);
      fd = function(d);
    }
  }
  return function(0.5 * (a + b));
}

/// The distorted Morse triatomic start the constraint gates use: the
/// equilateral minimum plus a fixed displacement.
std::vector<double> MorseConstrainedStart() {
  const testing::MorseTriatomicSurface morse(0.1, 1.0, 2.0);
  std::vector<double> start = morse.ReferenceGeometry();
  const double shift[9] = {0.1, -0.2, 0.05, 0.3, 0.1, -0.1, -0.2, 0.25, 0.1};
  for (std::size_t i = 0; i < 9; ++i) {
    start[i] += shift[i];
  }
  return start;
}

/// The reduced-unit LJ oracle profile: forces at 0.3 * dist * lambda_min and
/// steps at dist, with dist = 1e-8 Bohr from the Newton reference.
Criteria OracleProfile(double lambdaMin, double distance = 1e-8) {
  Criteria criteria;
  criteria.maxForce = 0.3 * distance * lambdaMin;
  criteria.rmsForce = criteria.maxForce;
  criteria.maxStep = distance;
  criteria.rmsStep = distance;
  criteria.energyChange = 1e-13;
  return criteria;
}

/// The Newton reference of an LJ cluster from the 0.99-scaled start: the
/// stationary point, its energy and the smallest non-zero Hessian eigenvalue.
struct NewtonReference {
  std::vector<double> coordinates;
  double energy = 0.0;
  double lambdaMin = 0.0;
};

NewtonReference NewtonReferenceOf(const testing::ModelSurface& model, std::vector<double> x) {
  const std::size_t n = model.Dimension();
  testing::OraclePoint point = model.Evaluate(x);
  for (int iteration = 0; iteration < 60; ++iteration) {
    if (LargestForce(point.gradient) < 1e-13) {
      break;
    }
    std::vector<double> matrix = point.hessian;
    std::vector<double> values;
    std::vector<double> vectors;
    EXPECT_TRUE(internal::SymmetricEigen(matrix, n, values, vectors));
    std::vector<double> shift(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      if (std::abs(values[k]) <= 1e-6) {
        continue;
      }
      double projection = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        projection += vectors[i * n + k] * point.gradient[i];
      }
      for (std::size_t i = 0; i < n; ++i) {
        shift[i] += vectors[i * n + k] * projection / values[k];
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      x[i] -= shift[i];
    }
    point = model.Evaluate(x);
  }
  NewtonReference reference;
  reference.coordinates = x;
  reference.energy = point.energy;
  std::vector<double> matrix = point.hessian;
  std::vector<double> values;
  std::vector<double> vectors;
  EXPECT_TRUE(internal::SymmetricEigen(matrix, n, values, vectors));
  double smallest = 1e30;
  for (double value : values) {
    if (value > 1e-6) {
      smallest = std::min(smallest, value);
    }
  }
  reference.lambdaMin = smallest;
  return reference;
}

/// The Newton reference of an LJ cluster from its 0.99-scaled start.
NewtonReference NewtonReferenceOf(const testing::LennardJonesCluster& cluster) {
  std::vector<double> x = cluster.Positions();
  for (double& value : x) {
    value *= 0.99;
  }
  return NewtonReferenceOf(static_cast<const testing::ModelSurface&>(cluster), std::move(x));
}

/// The accepted steps an L-BFGS trajectory recorded: every row that is not a
/// rejected line-search trial, less the final point.
std::size_t AcceptedSteps(const OptimizationResult& result) {
  std::size_t count = 0;
  for (const StepRecord& row : result.trajectory) {
    if (!row.rejected) {
      ++count;
    }
  }
  return count > 0 ? count - 1 : 0;
}

/// The bond list of a cluster start: every pair within 1.3 sigma of the pair
/// minimum, the LJ gate's connectivity rule.
std::vector<std::array<std::uint32_t, 2>> ClusterBonds(
    const testing::LennardJonesCluster& cluster) {
  const double cutoff = 1.3 * std::pow(2.0, 1.0 / 6.0);
  const std::vector<double>& x = cluster.Positions();
  std::vector<std::array<std::uint32_t, 2>> bonds;
  for (std::size_t i = 0; i < cluster.AtomCount(); ++i) {
    for (std::size_t j = i + 1; j < cluster.AtomCount(); ++j) {
      double squared = 0.0;
      for (std::size_t d = 0; d < 3; ++d) {
        const double difference = x[3 * i + d] - x[3 * j + d];
        squared += difference * difference;
      }
      if (std::sqrt(squared) < cutoff) {
        bonds.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
      }
    }
  }
  return bonds;
}

/// The largest distance between x and ref after the best proper rotation
/// (Horn's quaternion: the top eigenvector of the 4x4 matrix built from the
/// correlation S = sum_i x_i ref_i^T).
double KabschDistance(std::span<const double> x, std::span<const double> ref) {
  const std::size_t n = x.size() / 3;
  std::array<double, 3> xc{0.0, 0.0, 0.0};
  std::array<double, 3> rc{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      xc[d] += x[3 * i + d] / static_cast<double>(n);
      rc[d] += ref[3 * i + d] / static_cast<double>(n);
    }
  }
  double s[3][3] = {};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        s[a][b] += (x[3 * i + a] - xc[a]) * (ref[3 * i + b] - rc[b]);
      }
    }
  }
  std::vector<double> matrix = {
      s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0],
      s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2],
      s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1],
      s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2]};
  std::vector<double> values;
  std::vector<double> vectors;
  EXPECT_TRUE(internal::SymmetricEigen(matrix, 4, values, vectors));
  const double w = vectors[3];
  const double qx = vectors[4 + 3];
  const double qy = vectors[8 + 3];
  const double qz = vectors[12 + 3];
  const double r[3][3] = {
      {w * w + qx * qx - qy * qy - qz * qz, 2.0 * (qx * qy - w * qz), 2.0 * (qx * qz + w * qy)},
      {2.0 * (qx * qy + w * qz), w * w - qx * qx + qy * qy - qz * qz, 2.0 * (qy * qz - w * qx)},
      {2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx), w * w - qx * qx - qy * qy + qz * qz}};
  double largest = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    std::array<double, 3> rotated{};
    for (std::size_t a = 0; a < 3; ++a) {
      for (std::size_t b = 0; b < 3; ++b) {
        rotated[a] += r[a][b] * (x[3 * i + b] - xc[b]);
      }
    }
    for (std::size_t a = 0; a < 3; ++a) {
      largest = std::max(largest, std::abs(rotated[a] - (ref[3 * i + a] - rc[a])));
    }
  }
  return largest;
}

/// A compact account of a run for a failing gate's message: the outcome, the
/// counters and every trajectory row.
std::string DescribeRun(const OptimizationResult& result) {
  std::ostringstream text;
  text << "status " << static_cast<int>(result.status) << ", reason "
       << static_cast<int>(result.reason) << " (" << result.message << "); steps "
       << (result.trajectory.empty() ? 0U : result.trajectory.size() - 1) << ", rejected "
       << result.notes.rejectedSteps << ", gradient-only " << result.notes.gradientOnlySteps
       << ", skipped " << result.notes.skippedUpdates << ", directional consistent "
       << (result.directional.consistent ? "true" : "false") << ", analytic "
       << result.directional.analytic << ", central " << result.directional.centralDifference
       << ", h " << result.directional.step;
  std::size_t index = 0;
  for (const StepRecord& row : result.trajectory) {
    text << "\n  row " << index++ << ": maxForce " << row.maxForce << ", trust "
         << row.trustRadius << ", maxStep " << row.maxStep << ", predicted " << row.predicted
         << ", actual " << row.actual << ", energy " << row.energy
         << (row.rejected ? ", rejected" : "")
         << (row.gradientOnly ? ", gradient-only" : "");
  }
  return text.str();
}

TEST(Optimizer, ProfilesCarryTheDesignBars) {
  const Criteria loose = CriteriaFor(Profile::kLoose);
  EXPECT_DOUBLE_EQ(loose.maxForce, 2.5e-3);
  EXPECT_DOUBLE_EQ(loose.rmsForce, 1.7e-3);
  EXPECT_DOUBLE_EQ(loose.maxStep, 1.0e-2);
  EXPECT_DOUBLE_EQ(loose.rmsStep, 6.7e-3);
  EXPECT_DOUBLE_EQ(loose.energyChange, 2.5e-5);
  const Criteria normal = CriteriaFor(Profile::kDefault);
  EXPECT_DOUBLE_EQ(normal.maxForce, 4.5e-4);
  EXPECT_DOUBLE_EQ(normal.rmsForce, 3.0e-4);
  EXPECT_DOUBLE_EQ(normal.maxStep, 1.8e-3);
  EXPECT_DOUBLE_EQ(normal.rmsStep, 1.2e-3);
  EXPECT_DOUBLE_EQ(normal.energyChange, 1e-6);
  const Criteria tight = CriteriaFor(Profile::kTight);
  EXPECT_DOUBLE_EQ(tight.maxForce, 1.5e-5);
  EXPECT_DOUBLE_EQ(tight.rmsForce, 1.0e-5);
  EXPECT_DOUBLE_EQ(tight.maxStep, 6.0e-5);
  EXPECT_DOUBLE_EQ(tight.rmsStep, 4.0e-5);
  EXPECT_DOUBLE_EQ(tight.energyChange, 1e-8);
  const Criteria veryTight = CriteriaFor(Profile::kVeryTight);
  EXPECT_DOUBLE_EQ(veryTight.maxForce, 2.0e-6);
  EXPECT_DOUBLE_EQ(veryTight.rmsForce, 1.0e-6);
  EXPECT_DOUBLE_EQ(veryTight.maxStep, 6.0e-6);
  EXPECT_DOUBLE_EQ(veryTight.rmsStep, 4.0e-6);
  EXPECT_DOUBLE_EQ(veryTight.energyChange, 1e-10);
  EXPECT_DOUBLE_EQ(CriteriaFor(Profile::kCustom).maxForce, 0.0);
}

TEST(Optimizer, TheReasonTableIsPinned) {
  // F1: the full table, its ids and its version. A change that renumbers or
  // renames an id fails here unless kReasonTableVersion is bumped with it.
  EXPECT_EQ(kReasonTableVersion, 5U);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kNone), 0);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kStepLimit), 1);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kTrustCollapse), 2);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kGradientInconsistent), 3);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kSurfaceNotConverged), 4);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kSurfaceError), 5);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kStartNotConverged), 6);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kConstraintDependent), 7);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kConstraintInfeasible), 8);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kConstraintDegenerate), 9);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kSymmetryInconsistent), 10);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kNonInvariantInternals), 11);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kTransitionStateUnsupported), 12);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kConstraintsUnsupported), 13);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kInvalidInput), 14);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kInvalidStart), 15);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kEigenFailure), 16);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kThermoImaginaryMode), 17);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kVpt2NotMinimum), 18);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kVpt2DegenerateModes), 19);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kRootLost), 20);
  EXPECT_EQ(static_cast<std::uint16_t>(Reason::kAllocationFailure), 21);
  EXPECT_STREQ(ReasonId(Reason::kNone), "");
  EXPECT_STREQ(ReasonId(Reason::kStepLimit), "procrustics.v1.minimize.step-limit");
  EXPECT_STREQ(ReasonId(Reason::kTrustCollapse), "procrustics.v1.minimize.trust-collapse");
  EXPECT_STREQ(ReasonId(Reason::kGradientInconsistent),
               "procrustics.v1.surface.gradient-inconsistent");
  EXPECT_STREQ(ReasonId(Reason::kSurfaceNotConverged), "procrustics.v1.surface.not-converged");
  EXPECT_STREQ(ReasonId(Reason::kSurfaceError), "procrustics.v1.surface.error");
  EXPECT_STREQ(ReasonId(Reason::kStartNotConverged), "procrustics.v1.surface.start-not-converged");
  EXPECT_STREQ(ReasonId(Reason::kConstraintDependent), "procrustics.v1.constraint.dependent");
  EXPECT_STREQ(ReasonId(Reason::kConstraintInfeasible), "procrustics.v1.constraint.infeasible");
  EXPECT_STREQ(ReasonId(Reason::kConstraintDegenerate), "procrustics.v1.constraint.degenerate");
  EXPECT_STREQ(ReasonId(Reason::kSymmetryInconsistent), "procrustics.v1.symmetry.inconsistent");
  EXPECT_STREQ(ReasonId(Reason::kNonInvariantInternals),
               "procrustics.v1.coordinates.non-invariant");
  EXPECT_STREQ(ReasonId(Reason::kTransitionStateUnsupported),
               "procrustics.v1.target.transition-state");
  EXPECT_STREQ(ReasonId(Reason::kConstraintsUnsupported), "procrustics.v1.lbfgs.constraints");
  EXPECT_STREQ(ReasonId(Reason::kInvalidInput), "procrustics.v1.input.invalid");
  EXPECT_STREQ(ReasonId(Reason::kInvalidStart), "procrustics.v1.minimize.invalid-start");
  EXPECT_STREQ(ReasonId(Reason::kEigenFailure), "procrustics.v1.minimize.eigen-failure");
  EXPECT_STREQ(ReasonId(Reason::kThermoImaginaryMode), "procrustics.v1.thermo.imaginary-mode");
  EXPECT_STREQ(ReasonId(Reason::kVpt2NotMinimum), "procrustics.v1.vpt2.not-minimum");
  EXPECT_STREQ(ReasonId(Reason::kVpt2DegenerateModes),
               "procrustics.v1.vpt2.degenerate-modes");
  EXPECT_STREQ(ReasonId(Reason::kRootLost), "procrustics.v1.root.lost");
  EXPECT_STREQ(ReasonId(Reason::kAllocationFailure),
               "procrustics.v1.memory.allocation-failure");
  EXPECT_EQ(StatusOf(Reason::kNone), Status::kOk);
  EXPECT_EQ(StatusOf(Reason::kStepLimit), Status::kNotConverged);
  EXPECT_EQ(StatusOf(Reason::kTrustCollapse), Status::kNotConverged);
  EXPECT_EQ(StatusOf(Reason::kEigenFailure), Status::kNotConverged);
  EXPECT_EQ(StatusOf(Reason::kGradientInconsistent), Status::kSurfaceFailed);
  EXPECT_EQ(StatusOf(Reason::kSurfaceNotConverged), Status::kSurfaceFailed);
  EXPECT_EQ(StatusOf(Reason::kSurfaceError), Status::kSurfaceFailed);
  EXPECT_EQ(StatusOf(Reason::kStartNotConverged), Status::kSurfaceFailed);
  EXPECT_EQ(StatusOf(Reason::kConstraintDependent), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kConstraintInfeasible), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kConstraintDegenerate), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kSymmetryInconsistent), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kNonInvariantInternals), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kInvalidInput), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kInvalidStart), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kThermoImaginaryMode), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kVpt2NotMinimum), Status::kInvalidArgument);
  EXPECT_EQ(StatusOf(Reason::kVpt2DegenerateModes), Status::kUnsupported);
  EXPECT_EQ(StatusOf(Reason::kRootLost), Status::kNotConverged);
  EXPECT_EQ(StatusOf(Reason::kTransitionStateUnsupported), Status::kUnsupported);
  EXPECT_EQ(StatusOf(Reason::kConstraintsUnsupported), Status::kUnsupported);
  EXPECT_EQ(StatusOf(Reason::kAllocationFailure), Status::kAllocationFailure);
}

TEST(Optimizer, MinimisesTheRosenbrockBonds) {
  BondFunctionSurface surface(
      [](double q0, double q1) {
        const double residual = q1 - q0 * q0;
        return 100.0 * residual * residual + (1.0 - q0) * (1.0 - q0);
      },
      [](double q0, double q1) {
        return std::array<double, 4>{-400.0 * (q1 - q0 * q0) + 800.0 * q0 * q0 + 2.0,
                                     -400.0 * q0, -400.0 * q0, 200.0};
      });
  const std::vector<int> atomicNumbers = {6, 6, 6};
  const std::vector<double> start = ThreeAtomGeometry(0.8, 0.7);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk)
      << result.message << "; final max force " << result.trajectory.back().maxForce
      << ", rows " << result.trajectory.size();
  const std::array<double, 2> bonds = Bonds(result.coordinates);
  EXPECT_NEAR(bonds[0], 1.0, 1e-6);
  EXPECT_NEAR(bonds[1], 1.0, 1e-6);
  EXPECT_NEAR(result.energy, 0.0, 1e-12);
  RecordProperty("rosenbrock_steps", std::to_string(result.trajectory.size() - 1));
  RecordProperty("rosenbrock_surface_calls", std::to_string(result.surfaceCalls));
}

TEST(Optimizer, MinimisesTheMorseTriatomic) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter surface(morse, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<double> start = morse.ReferenceGeometry();
  for (double& value : start) {
    value *= 1.1;  // a uniformly stretched start
  }
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, morse.MinimumEnergy(), 1e-8);
  RecordProperty("morse_steps", std::to_string(result.trajectory.size() - 1));
  RecordProperty("morse_surface_calls", std::to_string(result.surfaceCalls));
}

TEST(Optimizer, MinimisesTheMorseTriatomicFromAnAnalyticHessian) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter surface(morse, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<double> start = morse.ReferenceGeometry();
  for (double& value : start) {
    value *= 1.1;
  }
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.initialHessian = StartHessian(surface, start);
  ASSERT_EQ(options.initialHessian.size(), 81U);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  ASSERT_FALSE(result.trajectory.empty());
  EXPECT_EQ(result.trajectory.front().hessianSource, HessianSource::kAnalytic);
  EXPECT_NEAR(result.energy, morse.MinimumEnergy(), 1e-8);
  RecordProperty("morse_analytic_steps", std::to_string(result.trajectory.size() - 1));
}

TEST(Optimizer, MinimisesTheLennardJonesClustersFromTheExactHessian) {
  // M3c: LJ7 and LJ13 in Cartesian coordinates from the oracle's exact start
  // Hessian, at the oracle profile; the relative BFGS skip test keeps every
  // curvature pair (no skipped updates).
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
    const NewtonReference reference = NewtonReferenceOf(cluster);
    ModelAdapter surface(cluster, cluster.Dimension());
    const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesian;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    options.initialHessian = StartHessian(surface, cluster.Positions());
    const OptimizationResult result =
        Optimize(surface, cluster.Positions(), atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
    EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
    EXPECT_EQ(result.notes.skippedUpdates, 0U);
    RecordProperty("lj7_exact_steps", std::to_string(result.trajectory.size() - 1));
    RecordProperty("lj7_exact_surface_calls", std::to_string(result.surfaceCalls));
  }
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Thirteen();
    const NewtonReference reference = NewtonReferenceOf(cluster);
    ModelAdapter surface(cluster, cluster.Dimension());
    const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesian;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    options.initialHessian = StartHessian(surface, cluster.Positions());
    const OptimizationResult result =
        Optimize(surface, cluster.Positions(), atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
    EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
    EXPECT_EQ(result.notes.skippedUpdates, 0U);
    RecordProperty("lj13_exact_steps", std::to_string(result.trajectory.size() - 1));
    RecordProperty("lj13_exact_surface_calls", std::to_string(result.surfaceCalls));
  }
}

TEST(Optimizer, MinimisesTheLennardJonesSevenInRedundantInternals) {
  // M3b: LJ7 in redundant internal coordinates with the explicit bond list
  // and the unit model; the redundant set spans 3N - 6 = 15.
  const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
  const NewtonReference reference = NewtonReferenceOf(cluster);
  ModelAdapter surface(cluster, cluster.Dimension());
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.bonds = ClusterBonds(cluster);
  options.profile = Profile::kCustom;
  options.custom = OracleProfile(reference.lambdaMin);
  const OptimizationResult result =
      Optimize(surface, cluster.Positions(), std::span<const int>(), options);
  ASSERT_EQ(result.status, Status::kOk)
      << DescribeRun(result) << "\nenergy error " << (result.energy - reference.energy)
      << ", Kabsch distance " << KabschDistance(result.coordinates, reference.coordinates);
  EXPECT_EQ(result.trajectory.front().rank, 15U);
  EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
  EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
  RecordProperty("lj7_redundant_steps", std::to_string(result.trajectory.size() - 1));
  RecordProperty("lj7_redundant_surface_calls", std::to_string(result.surfaceCalls));
}

TEST(Optimizer, MinimisesTheLennardJonesSevenInTricWithBonds) {
  // M3: LJ7 in TRIC with an explicit bond list and no elements (the unit
  // model), from the pentagonal-bipyramid start against the Newton reference.
  const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
  const NewtonReference reference = NewtonReferenceOf(cluster);
  EXPECT_NEAR(reference.energy, -16.5053841680, 1e-9);
  EXPECT_NEAR(reference.lambdaMin, 34.595, 1e-2);
  ModelAdapter surface(cluster, cluster.Dimension());
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.bonds = ClusterBonds(cluster);
  options.profile = Profile::kCustom;
  options.custom = OracleProfile(reference.lambdaMin);
  const OptimizationResult result =
      Optimize(surface, cluster.Positions(), std::span<const int>(), options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(result.trajectory.front().rank, 21U);
  EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
  EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
  RecordProperty("lj7_tric_steps", std::to_string(result.trajectory.size() - 1));
  RecordProperty("lj7_tric_surface_calls", std::to_string(result.surfaceCalls));
  RecordProperty("lj7_tric_gradient_only", std::to_string(result.notes.gradientOnlySteps));
}

TEST(Optimizer, MinimisesTheLennardJonesClustersWithLbfgs) {
  // L2, L3: Cartesian L-BFGS with memory 20 from the two cluster starts,
  // against the Newton reference at the oracle profile.
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
    const NewtonReference reference = NewtonReferenceOf(cluster);
    ModelAdapter surface(cluster, cluster.Dimension());
    const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    const OptimizationResult result =
        Optimize(surface, cluster.Positions(), atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
    EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
    EXPECT_LE(AcceptedSteps(result), 50U);
    RecordProperty("lj7_lbfgs_steps", std::to_string(AcceptedSteps(result)));
    RecordProperty("lj7_lbfgs_calls", std::to_string(result.surfaceCalls));
    // The same run from a rotated start: the projection of the gradient off
    // the rigid-body motions keeps the direction in the internal subspace.
    std::vector<double> rotated = cluster.Positions();
    const double cosine = std::cos(0.7);
    const double sine = std::sin(0.7);
    for (std::size_t a = 0; a < cluster.AtomCount(); ++a) {
      const double x0 = rotated[3 * a];
      const double y0 = rotated[3 * a + 1];
      rotated[3 * a] = cosine * x0 - sine * y0;
      rotated[3 * a + 1] = sine * x0 + cosine * y0;
    }
    const OptimizationResult rotatedResult = Optimize(surface, rotated, atomicNumbers, options);
    ASSERT_EQ(rotatedResult.status, Status::kOk) << rotatedResult.message;
    EXPECT_LE(KabschDistance(rotatedResult.coordinates, reference.coordinates), 1e-8);
    EXPECT_EQ(AcceptedSteps(rotatedResult), AcceptedSteps(result));
  }
  {
    const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Thirteen();
    const NewtonReference reference = NewtonReferenceOf(cluster);
    ModelAdapter surface(cluster, cluster.Dimension());
    const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    const OptimizationResult result =
        Optimize(surface, cluster.Positions(), atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
    EXPECT_LE(KabschDistance(result.coordinates, reference.coordinates), 1e-8);
    EXPECT_LE(AcceptedSteps(result), 50U);
    RecordProperty("lj13_lbfgs_steps", std::to_string(AcceptedSteps(result)));
    RecordProperty("lj13_lbfgs_calls", std::to_string(result.surfaceCalls));
  }
}

TEST(Optimizer, MinimisesRosenbrockWithLbfgs) {
  // L1, M1b: Cartesian L-BFGS with memory 20 from the standard Rosenbrock
  // start, against the oracle profile.
  const testing::RosenbrockSurface model(3);
  ModelAdapter surface(model, 6);
  const std::vector<int> atomicNumbers = {6, 6};
  const std::vector<double> start = {-1.2, 1.0, -1.2, 1.0, -1.2, 1.0};
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesianLbfgs;
  options.invariance = Invariance::kNone;
  options.profile = Profile::kCustom;
  options.custom = OracleProfile(0.39936);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  double largest = 0.0;
  for (double value : result.coordinates) {
    largest = std::max(largest, std::abs(value - 1.0));
  }
  EXPECT_LE(largest, 1e-8);
  EXPECT_LE(AcceptedSteps(result), 100U);
  RecordProperty("lbfgs_rosenbrock_steps", std::to_string(AcceptedSteps(result)));
  RecordProperty("lbfgs_rosenbrock_calls", std::to_string(result.surfaceCalls));
}

TEST(Optimizer, MinimisesRosenbrockInCartesian) {
  // M1: Cartesian RFO on Rosenbrock with the rigid-body projection off. The
  // oracle profile's curvature-tied force bar is not reached at 500 steps;
  // the gate is the distance from the minimum after the budget.
  const testing::RosenbrockSurface model(3);
  ModelAdapter surface(model, 6);
  const std::vector<int> atomicNumbers = {6, 6};
  const std::vector<double> start = {-1.2, 1.0, -1.2, 1.0, -1.2, 1.0};
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesian;
  options.invariance = Invariance::kNone;
  options.modelHessian = ModelHessianKind::kUnit;
  options.profile = Profile::kCustom;
  options.custom = OracleProfile(0.39936);
  options.maxIterations = 500;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  double largest = 0.0;
  for (double value : result.coordinates) {
    largest = std::max(largest, std::abs(value - 1.0));
  }
  EXPECT_LE(largest, 1e-8);
  RecordProperty("rosenbrock_cartesian_steps", std::to_string(result.trajectory.size() - 1));
  RecordProperty("rosenbrock_cartesian_calls", std::to_string(result.surfaceCalls));
  RecordProperty("rosenbrock_cartesian_status", std::to_string(static_cast<int>(result.status)));
}

TEST(Optimizer, FindsTheMullerBrownMinima) {
  // M2: the three minima of the Müller-Brown surface, one atom in Cartesian
  // coordinates with the rigid-body projection off and trust radius 0.1.
  const testing::MullerBrownSurface model;
  const std::array<std::array<double, 2>, 3> starts = {{{-0.4, 1.3}, {0.5, 0.2}, {-0.2, 0.6}}};
  const std::array<std::array<double, 2>, 3> published = {
      {{-0.558224, 1.441726}, {0.623499, 0.028038}, {-0.050011, 0.466694}}};
  for (std::size_t k = 0; k < starts.size(); ++k) {
    const std::vector<double> start = {starts[k][0], starts[k][1], 0.0};
    const NewtonReference reference = NewtonReferenceOf(
        model, {published[k][0], published[k][1]});
    EXPECT_NEAR(reference.coordinates[0], published[k][0], 1e-5);
    EXPECT_NEAR(reference.coordinates[1], published[k][1], 1e-5);
    ModelAdapter surface(model, 3);
    const std::vector<int> atomicNumbers = {6};
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesian;
    options.invariance = Invariance::kNone;
    options.modelHessian = ModelHessianKind::kUnit;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    options.trustRadius = 0.1;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << result.message;
    EXPECT_LE(std::abs(result.coordinates[0] - reference.coordinates[0]), 1e-10);
    EXPECT_LE(std::abs(result.coordinates[1] - reference.coordinates[1]), 1e-10);
    RecordProperty("muller_brown_steps_" + std::to_string(k),
                   std::to_string(result.trajectory.size() - 1));
  }
}

TEST(Optimizer, MinimisesTheMorseTriatomicInEverySystem) {
  // M4: the Morse triatomic (D = 0.1, a = 1, re = 2) from a distorted start,
  // in all three coordinate systems, at the oracle profile.
  const testing::MorseTriatomicSurface morse(0.1, 1.0, 2.0);
  const std::vector<double> exact = morse.ReferenceGeometry();
  constexpr std::array<double, 9> displacement = {0.1,  -0.2, 0.05, 0.3, 0.1,
                                                  -0.1, -0.2, 0.25, 0.1};
  std::vector<double> start = exact;
  for (std::size_t i = 0; i < start.size(); ++i) {
    start[i] += displacement[i];
  }
  const std::vector<int> atomicNumbers = {1, 1, 1};
  const Coordinates systems[] = {Coordinates::kCartesian, Coordinates::kRedundantInternal,
                                 Coordinates::kTric};
  const char* names[] = {"cartesian", "redundant", "tric"};
  for (std::size_t k = 0; k < 3; ++k) {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = systems[k];
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(0.1);
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    ASSERT_EQ(result.status, Status::kOk) << names[k] << ": " << result.message;
    // The recorded rank: the Cartesian step has no metric, the redundant path
    // three (2 bonds, 1 angle) and TRIC the full 3N = 9.
    const std::uint32_t expectedRank[] = {0, 3, 9};
    EXPECT_EQ(result.trajectory.front().rank, expectedRank[k]);
    EXPECT_LE(std::abs(result.energy - morse.MinimumEnergy()), 1e-12);
    EXPECT_LE(KabschDistance(result.coordinates, exact), 1e-8);
    RecordProperty(std::string("morse_") + names[k] + "_steps",
                   std::to_string(result.trajectory.size() - 1));
  }
}

TEST(Optimizer, RecordsTheValenceForceFieldSteps) {
  // M5 (record): the water and benzene force fields, every profile in every
  // coordinate system, steps and calls recorded.
  struct ProfileRow {
    Profile profile;
    const char* name;
  };
  const ProfileRow profiles[] = {{Profile::kLoose, "loose"},
                                 {Profile::kDefault, "default"},
                                 {Profile::kTight, "tight"},
                                 {Profile::kVeryTight, "verytight"}};
  struct SystemRow {
    Coordinates coordinates;
    const char* name;
  };
  const SystemRow systems[] = {{Coordinates::kCartesian, "cartesian"},
                               {Coordinates::kRedundantInternal, "redundant"},
                               {Coordinates::kTric, "tric"}};
  {
    testing::ValenceForceField water = testing::WaterForceField();
    const std::vector<double> start = testing::WaterStart();
    const std::vector<int> waterAtoms = {8, 1, 1};
    for (const SystemRow& system : systems) {
      for (const ProfileRow& profile : profiles) {
        OptimizerOptions options;
        options.coordinates = system.coordinates;
        options.profile = profile.profile;
        const OptimizationResult result = Optimize(water, start, waterAtoms, options);
        ASSERT_EQ(result.status, Status::kOk)
            << "water " << system.name << " " << profile.name << ": " << result.message;
        const std::string prefix =
            std::string("water_") + system.name + "_" + profile.name;
        RecordProperty(prefix + "_steps", std::to_string(result.trajectory.size() - 1));
        RecordProperty(prefix + "_calls", std::to_string(result.surfaceCalls));
        RecordProperty(prefix + "_bt_fallbacks",
                       std::to_string(result.notes.backTransformFallbacks));
        RecordProperty(prefix + "_energy", std::to_string(result.energy));
      }
    }
  }
  {
    testing::ValenceForceField benzene = testing::BenzeneForceField();
    const std::vector<double> start = testing::BenzeneStart();
    const std::vector<double> exact = testing::BenzeneExact();
    const std::vector<int> benzeneAtoms = {6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1};
    for (const SystemRow& system : systems) {
      for (const ProfileRow& profile : profiles) {
        OptimizerOptions options;
        options.coordinates = system.coordinates;
        options.profile = profile.profile;
        const OptimizationResult result = Optimize(benzene, start, benzeneAtoms, options);
        ASSERT_EQ(result.status, Status::kOk)
            << "benzene " << system.name << " " << profile.name << ": " << result.message;
        const std::string prefix =
            std::string("benzene_") + system.name + "_" + profile.name;
        RecordProperty(prefix + "_steps", std::to_string(result.trajectory.size() - 1));
        RecordProperty(prefix + "_calls", std::to_string(result.surfaceCalls));
        RecordProperty(prefix + "_bt_fallbacks",
                       std::to_string(result.notes.backTransformFallbacks));
        RecordProperty(prefix + "_energy", std::to_string(result.energy));
        RecordProperty(prefix + "_distance", std::to_string(KabschDistance(result.coordinates, exact)));
      }
    }
  }
}

TEST(Optimizer, FrozenAtomsStayBitForBitInLbfgs) {
  // L4: the frozen-atom mask: the water force field with O frozen; the
  // oxygen keeps its start coordinates exactly and the hydrogens settle.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesianLbfgs;
  Constraint frozen;
  frozen.kind = ConstraintKind::kFrozenAtom;
  frozen.atoms = {0, 0, 0, 0};
  options.constraints = {frozen};
  const std::vector<int> waterAtoms = {8, 1, 1};
  const OptimizationResult result = Optimize(water, start, waterAtoms, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  for (std::size_t d = 0; d < 3; ++d) {
    EXPECT_EQ(result.coordinates[d], start[d]);
  }
  EXPECT_LE(std::abs(result.energy), 1e-8);
  RecordProperty("lbfgs_frozen_steps", std::to_string(AcceptedSteps(result)));
  RecordProperty("lbfgs_frozen_energy", std::to_string(result.energy));
}

TEST(Optimizer, RefusesUnsupportedConstraintsAndInvalidConstraintInput) {
  // L5: a geometric constraint on the L-BFGS path, and any constraint on a
  // transition-state search, is refused with kConstraintsUnsupported; an atom
  // index outside the geometry, a repeated atom and a non-finite target are
  // invalid input.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  const std::vector<int> waterAtoms = {8, 1, 1};
  Constraint distance;
  distance.kind = ConstraintKind::kDistance;
  distance.atoms = {0, 1, 0, 0};
  distance.target = 2.0;
  OptimizerOptions lbfgs;
  lbfgs.coordinates = Coordinates::kCartesianLbfgs;
  lbfgs.constraints = {distance};
  const OptimizationResult refusedLbfgs = Optimize(water, start, waterAtoms, lbfgs);
  EXPECT_EQ(refusedLbfgs.status, Status::kUnsupported);
  EXPECT_EQ(refusedLbfgs.reason, Reason::kConstraintsUnsupported);

  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter saddleSurface(morse, 9);
  const std::vector<double> morseStart = morse.ReferenceGeometry();
  const std::vector<int> morseAtoms = {8, 1, 1};
  OptimizerOptions saddleOptions;
  saddleOptions.coordinates = Coordinates::kRedundantInternal;
  saddleOptions.target = Target::kTransitionState;
  saddleOptions.constraints = {distance};
  const OptimizationResult refusedSaddle =
      Optimize(saddleSurface, morseStart, morseAtoms, saddleOptions);
  EXPECT_EQ(refusedSaddle.status, Status::kUnsupported);
  EXPECT_EQ(refusedSaddle.reason, Reason::kConstraintsUnsupported);

  Constraint outside;
  outside.kind = ConstraintKind::kFrozenAtom;
  outside.atoms = {7, 0, 0, 0};
  OptimizerOptions invalid;
  invalid.coordinates = Coordinates::kCartesianLbfgs;
  invalid.constraints = {outside};
  const OptimizationResult refusedInvalid = Optimize(water, start, waterAtoms, invalid);
  EXPECT_EQ(refusedInvalid.reason, Reason::kInvalidInput);
  OptimizerOptions rfoOutside;
  rfoOutside.constraints = {outside};
  const OptimizationResult refusedRfoOutside = Optimize(water, start, waterAtoms, rfoOutside);
  EXPECT_EQ(refusedRfoOutside.reason, Reason::kInvalidInput);

  Constraint repeated;
  repeated.kind = ConstraintKind::kAngle;
  repeated.atoms = {0, 1, 0, 0};
  repeated.target = 1.5;
  OptimizerOptions repeatedOptions;
  repeatedOptions.constraints = {repeated};
  const OptimizationResult refusedRepeated = Optimize(water, start, waterAtoms, repeatedOptions);
  EXPECT_EQ(refusedRepeated.reason, Reason::kInvalidInput);

  Constraint nonFinite = distance;
  nonFinite.target = std::numeric_limits<double>::quiet_NaN();
  OptimizerOptions nonFiniteOptions;
  nonFiniteOptions.constraints = {nonFinite};
  const OptimizationResult refusedNonFinite =
      Optimize(water, start, waterAtoms, nonFiniteOptions);
  EXPECT_EQ(refusedNonFinite.reason, Reason::kInvalidInput);
}

TEST(Optimizer, TrustCollapseNeedsRejectionsThatReachedTheTrustRadius) {
  // Cartesian RFO from a unit start Hessian on the reduced-unit clusters:
  // their curvatures are near 400 against the unit model's ~0.5. On LJ7 the
  // rejected steps reach the trust radius, so three consecutive rejections at
  // the floor end the run in trust collapse, diagnosed as such: the gradient
  // is consistent (on a reduced-unit surface the directional check confirms
  // at h = 1e-4 when the coarse h = 1e-3 stencil is truncated).
  //
  // LJ13 rejects three consecutive steps at the floor that lie inside the
  // radius (step norms ~1e-4 against 1e-3): a radius the step does not touch
  // cannot be the reason the step failed, so they do not count and the run
  // goes on to converge to the Newton reference.
  const testing::LennardJonesCluster clusters[] = {testing::LennardJonesCluster::Seven(),
                                                   testing::LennardJonesCluster::Thirteen()};
  const char* names[] = {"lj7", "lj13"};
  for (std::size_t k = 0; k < 2; ++k) {
    const testing::LennardJonesCluster& cluster = clusters[k];
    const NewtonReference reference = NewtonReferenceOf(cluster);
    ModelAdapter surface(cluster, cluster.Dimension());
    const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesian;
    options.profile = Profile::kCustom;
    options.custom = OracleProfile(reference.lambdaMin);
    options.initialHessian.assign(cluster.Dimension() * cluster.Dimension(), 0.0);
    for (std::size_t i = 0; i < cluster.Dimension(); ++i) {
      options.initialHessian[i * cluster.Dimension() + i] = 1.0;
    }
    const OptimizationResult result =
        Optimize(surface, cluster.Positions(), atomicNumbers, options);
    const double distance = KabschDistance(result.coordinates, reference.coordinates);
    RecordProperty(std::string(names[k]) + "_unit_hessian_distance", std::to_string(distance));
    RecordProperty(std::string(names[k]) + "_unit_hessian_steps",
                   std::to_string(result.trajectory.size() - 1));
    RecordProperty(std::string(names[k]) + "_unit_hessian_rejected",
                   std::to_string(result.notes.rejectedSteps));
    if (k == 0) {
      EXPECT_EQ(result.status, Status::kNotConverged);
      EXPECT_EQ(result.reason, Reason::kTrustCollapse);
      EXPECT_TRUE(result.directional.consistent);
      EXPECT_GT(result.notes.rejectedSteps, 0U);
      RecordProperty("lj7_unit_hessian_directional_step",
                     std::to_string(result.directional.step));
      RecordProperty("lj7_unit_hessian_analytic",
                     std::to_string(result.directional.analytic));
      RecordProperty("lj7_unit_hessian_central",
                     std::to_string(result.directional.centralDifference));
    } else {
      ASSERT_EQ(result.status, Status::kOk) << DescribeRun(result);
      EXPECT_LE(std::abs(result.energy - reference.energy), 1e-10);
      EXPECT_LE(distance, 1e-8);
    }
  }
}

TEST(Optimizer, MinimisesWaterWithTheLindhPreconditioner) {
  // The opt-in Lindh preconditioner: the redundant-set Lindh model Hessian
  // plus the rigid-body projector and 1e-4 I, factored at the start, drives
  // the water force field to its minimum. Without elements it is refused.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  const std::vector<int> waterAtoms = {8, 1, 1};
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesianLbfgs;
  options.lbfgsPreconditioner = LbfgsPreconditioner::kLindh;
  const OptimizationResult result = Optimize(water, start, waterAtoms, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_LE(std::abs(result.energy), 1e-8);
  RecordProperty("lbfgs_lindh_water_steps", std::to_string(AcceptedSteps(result)));
  RecordProperty("lbfgs_lindh_water_calls", std::to_string(result.surfaceCalls));
  OptimizerOptions noElements = options;
  noElements.bonds = {{0, 1}, {0, 2}};
  const OptimizationResult refused = Optimize(water, start, std::span<const int>(), noElements);
  EXPECT_EQ(refused.reason, Reason::kInvalidInput);
}

TEST(Optimizer, LbfgsRefusesTransitionStatesAndAnswersFailedStarts) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = morse.ReferenceGeometry();
  {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    options.target = Target::kTransitionState;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    EXPECT_EQ(result.reason, Reason::kInvalidInput);
  }
  {
    ModelAdapter inner(morse, 9);
    NeverConvergedSurface surface(inner, false);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    EXPECT_EQ(result.status, Status::kSurfaceFailed);
    EXPECT_EQ(result.reason, Reason::kStartNotConverged);
  }
  {
    ModelAdapter inner(morse, 9);
    NeverConvergedSurface surface(inner, true);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    EXPECT_EQ(result.status, Status::kSurfaceFailed);
    EXPECT_EQ(result.reason, Reason::kSurfaceNotConverged);
    EXPECT_GE(surface.calls, 4U);  // the start plus three trials
  }
  {
    NonFiniteSurface surface;
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    EXPECT_EQ(result.status, Status::kSurfaceFailed);
    EXPECT_EQ(result.reason, Reason::kSurfaceError);
  }
  {
    // An explicit initial Hessian is refused by name on the L-BFGS path, and a
    // malformed one is refused as invalid input before the route is taken.
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = Coordinates::kCartesianLbfgs;
    options.initialHessian.assign(81, 0.0);
    for (std::size_t i = 0; i < 9; ++i) {
      options.initialHessian[i * 9 + i] = 1.0;
    }
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    EXPECT_EQ(result.reason, Reason::kInvalidInput);
    EXPECT_FALSE(result.message.empty());
    OptimizerOptions malformed = options;
    malformed.initialHessian = {1.0, 2.0};
    const OptimizationResult refused = Optimize(surface, start, atomicNumbers, malformed);
    EXPECT_EQ(refused.reason, Reason::kInvalidInput);
  }
}

TEST(Optimizer, ADiagnosticThatCannotBeMadeCountsAsConsistent) {
  // The surface refuses the energy-only diagnostic evaluation: the collapse
  // is reported as trust collapse, with the directional numbers left zero and
  // consistent true.
  const testing::LennardJonesCluster cluster = testing::LennardJonesCluster::Seven();
  const NewtonReference reference = NewtonReferenceOf(cluster);
  ModelAdapter model(cluster, cluster.Dimension());
  DiagnosticRefusingSurface surface(model);
  const std::vector<int> atomicNumbers(cluster.AtomCount(), 6);
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesian;
  options.profile = Profile::kCustom;
  options.custom = OracleProfile(reference.lambdaMin);
  options.initialHessian.assign(cluster.Dimension() * cluster.Dimension(), 0.0);
  for (std::size_t i = 0; i < cluster.Dimension(); ++i) {
    options.initialHessian[i * cluster.Dimension() + i] = 1.0;
  }
  const OptimizationResult result =
      Optimize(surface, cluster.Positions(), atomicNumbers, options);
  EXPECT_EQ(result.reason, Reason::kTrustCollapse);
  EXPECT_TRUE(result.directional.consistent);
  EXPECT_EQ(result.directional.analytic, 0.0);
  EXPECT_EQ(result.directional.centralDifference, 0.0);
  EXPECT_EQ(result.directional.step, 1e-3);
}

TEST(Optimizer, DiagnosesAWrongGradient) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter inner(morse, 9);
  SignFlippedSurface surface(inner);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<double> start = morse.ReferenceGeometry();
  for (double& value : start) {
    value *= 1.1;
  }
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  EXPECT_EQ(result.status, Status::kSurfaceFailed);
  EXPECT_EQ(result.reason, Reason::kGradientInconsistent);
  EXPECT_FALSE(result.message.empty());
}

TEST(Optimizer, AStartThatDidNotConvergeIsASurfaceFailure) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter inner(morse, 9);
  NeverConvergedSurface surface(inner, false);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = morse.ReferenceGeometry();
  OptimizerOptions options;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  EXPECT_EQ(result.status, Status::kSurfaceFailed);
  EXPECT_EQ(result.reason, Reason::kStartNotConverged);
}

TEST(Optimizer, RefusesInternalsOnANonInvariantSurface) {
  // M0: the rigid-body projection is only valid on an invariant surface, and
  // internals cannot run without it.
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter surface(morse, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = morse.ReferenceGeometry();
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.invariance = Invariance::kNone;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kNonInvariantInternals);
}

TEST(Optimizer, RefusesANonFiniteSurfacePoint) {
  NonFiniteSurface surface;
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = ThreeAtomGeometry(1.0, 0.9);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, OptimizerOptions{});
  EXPECT_EQ(result.status, Status::kSurfaceFailed);
  EXPECT_FALSE(result.message.empty());
}

TEST(Optimizer, AnUnconvergedTrialIsRejectedAndRetried) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter inner(morse, 9);
  NeverConvergedSurface surface(inner, true);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<double> start = morse.ReferenceGeometry();
  for (double& value : start) {
    value *= 1.1;
  }
  OptimizerOptions options;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  EXPECT_EQ(result.status, Status::kSurfaceFailed);
  EXPECT_EQ(result.reason, Reason::kSurfaceNotConverged);
  EXPECT_GE(surface.calls, 4U);  // the start plus three retries
  EXPECT_GE(result.notes.rejectedSteps, 3U);
}

TEST(Optimizer, RebuildsTheCoordinateSetAtALinearMinimum) {
  // R3: a CO2-like force field whose minimum is linear, from a 170-degree
  // start. The bent classification rebuilds once the angle passes 176
  // degrees, the rebuilt set gets the model Hessian, and the run reaches the
  // linear minimum.
  LinearBendingSurface surface;
  const std::vector<int> atomicNumbers = {8, 6, 8};
  constexpr double kPi = 3.14159265358979323846;
  const double beta = 85.0 * kPi / 180.0;  // angle O-C-O = 2 beta = 170 degrees
  const std::vector<double> start = {-LinearBendingSurface::kBondLength * std::sin(beta),
                                     LinearBendingSurface::kBondLength * std::cos(beta),
                                     0.0,
                                     0.0,
                                     0.0,
                                     0.0,
                                     LinearBendingSurface::kBondLength * std::sin(beta),
                                     LinearBendingSurface::kBondLength * std::cos(beta),
                                     0.0};
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, OptimizerOptions{});
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(result.notes.coordinateRebuilds, 1U);
  EXPECT_LE(std::abs(result.energy), 1e-10);
  RecordProperty("rebuild_linear_minimum_steps", std::to_string(result.trajectory.size() - 1));
}

TEST(Optimizer, RebuildKeepsTheCallerHessian) {
  // The same rebuild with a caller-supplied Cartesian Hessian: the Hessian is
  // transformed again with the K term at the rebuilt geometry and keeps its
  // analytic provenance instead of being replaced by the model Hessian.
  LinearBendingSurface surface;
  const std::vector<int> atomicNumbers = {8, 6, 8};
  constexpr double kPi = 3.14159265358979323846;
  const double beta = 85.0 * kPi / 180.0;
  const std::vector<double> start = {-LinearBendingSurface::kBondLength * std::sin(beta),
                                     LinearBendingSurface::kBondLength * std::cos(beta),
                                     0.0,
                                     0.0,
                                     0.0,
                                     0.0,
                                     LinearBendingSurface::kBondLength * std::sin(beta),
                                     LinearBendingSurface::kBondLength * std::cos(beta),
                                     0.0};
  OptimizerOptions options;
  options.initialHessian = LinearBendingSurface::Hessian(start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_GE(result.notes.coordinateRebuilds, 1U);
  EXPECT_LE(std::abs(result.energy), 1e-10);
  ASSERT_GE(result.trajectory.size(), 2U);
  EXPECT_EQ(result.trajectory.front().hessianSource, HessianSource::kAnalytic);
  bool reTransformed = false;
  for (std::size_t i = 1; i < result.trajectory.size(); ++i) {
    if (result.trajectory[i].hessianSource == HessianSource::kAnalytic) {
      reTransformed = true;
    }
  }
  EXPECT_TRUE(reTransformed);
}

TEST(Optimizer, MinimisesInTricCoordinates) {
  // TRIC is the default; the row runs it explicitly too, from a displaced
  // start, and requires the same minimum as the other coordinate systems.
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter surface(morse, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  std::vector<double> start = morse.ReferenceGeometry();
  for (double& value : start) {
    value *= 1.1;
  }
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, morse.MinimumEnergy(), 1e-8);
}

TEST(Optimizer, FindsTheQuadraticSaddle) {
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  ModelAdapter surface(saddle, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = Displaced(saddle.ReferenceGeometry(), 0.03);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  options.initialHessian = StartHessian(surface, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, 0.0, 1e-8);
  EXPECT_EQ(result.trajectory.back().negativeEigenvalues, 1U);
  RecordProperty("quadratic_saddle_steps", std::to_string(result.trajectory.size() - 1));
}

TEST(Optimizer, FindsTheQuadraticSaddleWithoutACallerHessian) {
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  ModelAdapter surface(saddle, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = Displaced(saddle.ReferenceGeometry(), 0.03);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  // No initial Hessian: the search differentiates one from the gradients.
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, 0.0, 1e-6);
  EXPECT_EQ(result.trajectory.front().hessianSource, HessianSource::kFiniteDifference);
  // The counted cost is what the surface actually served, the wrapper's
  // inner gradient evaluations included.
  EXPECT_EQ(result.surfaceCalls, surface.calls);
}

TEST(Optimizer, FindsTheQuadraticSaddleInCartesian) {
  // The same surface stepped in Cartesian coordinates: the rigid motions are
  // projected out of the model Hessian, so the start check and the final gate
  // see the one internal imaginary mode and nothing else.
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  ModelAdapter surface(saddle, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = Displaced(saddle.ReferenceGeometry(), 0.03);
  OptimizerOptions options;
  options.coordinates = Coordinates::kCartesian;
  options.target = Target::kTransitionState;
  options.initialHessian = StartHessian(surface, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, 0.0, 1e-8);
  EXPECT_EQ(result.trajectory.back().negativeEigenvalues, 1U);
  RecordProperty("quadratic_saddle_cartesian_steps",
                 std::to_string(result.trajectory.size() - 1));
}

TEST(Optimizer, ARefusedFinalHessianIsCountedAndTheRunConverges) {
  // F5: a surface that refuses Hessians by name. The start Hessian is the
  // caller's; the final gate's refusal is counted and the gate differentiates.
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  ModelAdapter inner(saddle, 9);
  HessianRefusingSurface surface(inner);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = Displaced(saddle.ReferenceGeometry(), 0.03);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  options.initialHessian = StartHessian(inner, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(result.notes.hessianRefusals, 1U);
}

TEST(Optimizer, RefusesToTrustANonConvergedFinalHessian) {
  // The final gate's own evaluation reports converged false; its numbers must
  // not be used, so the gate falls back to differentiating the gradients.
  const testing::QuadraticSaddleSurface saddle(0.2, 0.4, 2.0);
  ModelAdapter inner(saddle, 9);
  UnconvergedHessianSurface surface(inner);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = Displaced(saddle.ReferenceGeometry(), 0.03);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  options.initialHessian = StartHessian(inner, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_EQ(surface.hessianAnswers, 1U);
}

TEST(Optimizer, FindsTheTwoWellBondsSaddle) {
  // A two-well surface in bond coordinates: a quartic double well along the
  // antisymmetric combination and a harmonic symmetric one. The saddle at
  // q1 = q2 = 2 sits between the minima at q1 - q2 = +-sqrt(alpha/beta).
  //
  // The raw Müller-Brown exponentials are not used: the reference prototype's
  // own path divides by zero on them, so this gate row substitutes a surface
  // of the same character (a saddle between two wells) with exact
  // derivatives.
  constexpr double kAlpha = 0.2;
  constexpr double kBeta = 1.0;
  constexpr double kSymmetric = 0.4;
  constexpr double kReference = 2.0;
  const auto energy = [&](double q0, double q1) {
    const double antisymmetric = q0 - q1;
    const double symmetric = q0 + q1 - 2.0 * kReference;
    return 0.25 * kBeta * std::pow(antisymmetric, 4) -
           0.5 * kAlpha * antisymmetric * antisymmetric +
           0.5 * kSymmetric * symmetric * symmetric;
  };
  const auto hessian = [&](double q0, double q1) {
    const double antisymmetric = q0 - q1;
    const double curvature = 3.0 * kBeta * antisymmetric * antisymmetric - kAlpha;
    return std::array<double, 4>{curvature + kSymmetric, -curvature + kSymmetric,
                                 -curvature + kSymmetric, curvature + kSymmetric};
  };
  BondFunctionSurface surface(energy, hessian);
  const std::vector<int> atomicNumbers = {6, 6, 6};
  const std::vector<double> start = ThreeAtomGeometry(1.95, 2.05);
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  options.trustRadius = 0.2;
  options.initialHessian = StartHessian(surface, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  ASSERT_EQ(result.status, Status::kOk) << result.message;
  EXPECT_NEAR(result.energy, 0.0, 1e-8);
  EXPECT_EQ(result.trajectory.back().negativeEigenvalues, 1U);
  const std::array<double, 2> bonds = Bonds(result.coordinates);
  EXPECT_NEAR(bonds[0], kReference, 1e-6);
  EXPECT_NEAR(bonds[1], kReference, 1e-6);
  RecordProperty("two_well_saddle_steps", std::to_string(result.trajectory.size() - 1));
}

TEST(Optimizer, RefusesASaddleStartWithoutNegativeCurvature) {
  const testing::MorseTriatomicSurface morse(0.2, 1.0, 2.0);
  ModelAdapter surface(morse, 9);
  const std::vector<int> atomicNumbers = {8, 1, 1};
  const std::vector<double> start = morse.ReferenceGeometry();
  OptimizerOptions options;
  options.coordinates = Coordinates::kRedundantInternal;
  options.target = Target::kTransitionState;
  options.initialHessian = StartHessian(surface, start);
  const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kInvalidStart);
  EXPECT_FALSE(result.message.empty());
}

// --- Constraints: the K ladder ----------------------------------------------

const Coordinates kRfoSystems[] = {Coordinates::kCartesian, Coordinates::kRedundantInternal,
                                   Coordinates::kTric};
const char* const kRfoSystemNames[] = {"cartesian", "redundant", "tric"};

/// The ladder row a constrained minimisation records for one system.
std::vector<std::pair<std::string, std::string>> ConstraintRow(
    const std::string& gate, const char* system, const OptimizationResult& result,
    double energyError) {
  std::vector<std::pair<std::string, std::string>> properties;
  const std::string prefix = gate + "_" + system;
  properties.emplace_back(prefix + "_steps", std::to_string(result.trajectory.size() - 1));
  properties.emplace_back(prefix + "_calls", std::to_string(result.surfaceCalls));
  properties.emplace_back(prefix + "_rejected", std::to_string(result.notes.rejectedSteps));
  properties.emplace_back(prefix + "_bt_fallbacks",
                          std::to_string(result.notes.backTransformFallbacks));
  properties.emplace_back(prefix + "_gradient_only",
                          std::to_string(result.notes.gradientOnlySteps));
  properties.emplace_back(prefix + "_residual",
                          std::to_string(result.trajectory.empty()
                                             ? 0.0
                                             : result.trajectory.back().constraintResidual));
  properties.emplace_back(prefix + "_energy_error", std::to_string(energyError));
  return properties;
}

Constraint DistanceConstraint(std::uint32_t i, std::uint32_t j, double target) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kDistance;
  constraint.atoms = {i, j, 0, 0};
  constraint.target = target;
  return constraint;
}

Constraint AngleConstraint(std::uint32_t i, std::uint32_t j, std::uint32_t k, double target) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kAngle;
  constraint.atoms = {i, j, k, 0};
  constraint.target = target;
  return constraint;
}

Constraint DihedralConstraint(std::uint32_t i, std::uint32_t j, std::uint32_t k, std::uint32_t l,
                              double target) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kDihedral;
  constraint.atoms = {i, j, k, l};
  constraint.target = target;
  return constraint;
}

Constraint FrozenConstraint(std::uint32_t atom) {
  Constraint constraint;
  constraint.kind = ConstraintKind::kFrozenAtom;
  constraint.atoms = {atom, 0, 0, 0};
  return constraint;
}

TEST(Optimizer, HoldsAConstrainedBondInEverySystem) {
  // K1: Morse triatomic with the distance 0-1 held at 2.5 Bohr. The exact
  // energy is V(2.5) - 2D: the other two bonds sit at r_e.
  constexpr double kD = 0.1;
  constexpr double kA = 1.0;
  constexpr double kRe = 2.0;
  const testing::MorseTriatomicSurface morse(kD, kA, kRe);
  const std::vector<double> start = MorseConstrainedStart();
  const std::vector<int> atoms = {1, 1, 1};
  const double exact = MorseEnergy(2.5, kD, kA, kRe) - 2.0 * kD;
  EXPECT_DOUBLE_EQ(OptimizerOptions{}.constraintTolerance, 1e-8);
  for (std::size_t k = 0; k < 3; ++k) {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {DistanceConstraint(0, 1, 2.5)};
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(result.energy - exact), 1e-10) << kRfoSystemNames[k];
    EXPECT_LE(result.trajectory.back().constraintResidual, 1e-8) << kRfoSystemNames[k];
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 0, 1) - 2.5), 1e-8) << kRfoSystemNames[k];
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 0, 2) - kRe), 1e-6) << kRfoSystemNames[k];
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 1, 2) - kRe), 1e-6) << kRfoSystemNames[k];
    // The reported multiplier is (A A^T)^-1 A g: one equation with row norm
    // squared 2 (a unit vector on each of the two atoms).
    SurfacePoint finalPoint;
    std::string message;
    ASSERT_EQ(surface.Evaluate(result.coordinates, Request::kEnergy | Request::kGradient,
                               finalPoint, message),
              Status::kOk);
    const double r = PairDistance(result.coordinates, 0, 1);
    double projection = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
      const double unit = (result.coordinates[d] - result.coordinates[3 + d]) / r;
      projection += unit * (finalPoint.gradient[d] - finalPoint.gradient[3 + d]);
    }
    const double lambda = 0.5 * projection;
    ASSERT_EQ(result.constraintForces.size(), 1U) << kRfoSystemNames[k];
    EXPECT_NEAR(result.constraintForces[0], lambda, 1e-6) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k1", kRfoSystemNames[k], result,
                                                  result.energy - exact)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, HoldsAConstrainedAngleInEverySystem) {
  // K2: Morse triatomic with the angle 1-0-2 held at 80 degrees. The exact
  // energy is a one-dimensional minimum in the equal bond length r:
  // 2 V(r) + V(2 r sin 40 degrees).
  constexpr double kD = 0.1;
  constexpr double kA = 1.0;
  constexpr double kRe = 2.0;
  const double theta = 80.0 * std::numbers::pi / 180.0;
  const testing::MorseTriatomicSurface morse(kD, kA, kRe);
  const std::vector<double> start = MorseConstrainedStart();
  const std::vector<int> atoms = {1, 1, 1};
  const double exact = GoldenSectionMinimum(
      [&](double r) {
        return 2.0 * MorseEnergy(r, kD, kA, kRe) +
               MorseEnergy(2.0 * r * std::sin(0.5 * theta), kD, kA, kRe);
      },
      1.5, 2.5);
  for (std::size_t k = 0; k < 3; ++k) {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {AngleConstraint(1, 0, 2, theta)};
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(result.energy - exact), 1e-10) << kRfoSystemNames[k];
    EXPECT_LE(result.trajectory.back().constraintResidual, 1e-8) << kRfoSystemNames[k];
    EXPECT_LE(std::abs(ValenceAngle(result.coordinates, 1, 0, 2) - theta), 1e-8)
        << kRfoSystemNames[k];
    ASSERT_EQ(result.constraintForces.size(), 1U) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k2", kRfoSystemNames[k], result,
                                                  result.energy - exact)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, HoldsAConstrainedDihedralInEverySystem) {
  // K3: the four-atom chain with the dihedral 0-1-2-3 held at 180 degrees; the
  // torsion's minimum is at 110 degrees, so the exact energy is
  // k (1 - cos 70 degrees) with every bond and angle at equilibrium.
  testing::ValenceForceField chain = testing::ChainForceField();
  const std::vector<double> start = testing::ChainStart();
  const std::vector<int> atoms = {1, 8, 8, 1};
  const double exact = 0.01 * (1.0 - std::cos(70.0 * std::numbers::pi / 180.0));
  for (std::size_t k = 0; k < 3; ++k) {
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {DihedralConstraint(0, 1, 2, 3, std::numbers::pi)};
    const OptimizationResult result = Optimize(chain, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(result.energy - exact), 1e-10) << kRfoSystemNames[k];
    EXPECT_LE(result.trajectory.back().constraintResidual, 1e-8) << kRfoSystemNames[k];
    const double phi = TorsionAngle(result.coordinates, 0, 1, 2, 3);
    EXPECT_LE(std::abs(std::abs(phi) - std::numbers::pi), 1e-8) << kRfoSystemNames[k];
    ASSERT_EQ(result.constraintForces.size(), 1U) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k3", kRfoSystemNames[k], result,
                                                  result.energy - exact)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, HoldsAConstrainedWaterAngleInEverySystem) {
  // K4: the coupled water force field with the angle held at 95 degrees; the
  // symmetric stretch relaxes to r* = r0 - k_r_theta (theta - theta0) / k_r
  // and the energy has a closed form.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  const std::vector<int> atoms = {8, 1, 1};
  const double theta0 = 104.5 * std::numbers::pi / 180.0;
  const double theta = 95.0 * std::numbers::pi / 180.0;
  const double rstar = 1.81 - 0.05 * (theta - theta0) / 0.5;
  const double exact =
      2.0 * (0.5 * 0.5 * (rstar - 1.81) * (rstar - 1.81) +
             0.05 * (rstar - 1.81) * (theta - theta0)) +
      0.5 * 0.16 * (theta - theta0) * (theta - theta0);
  for (std::size_t k = 0; k < 3; ++k) {
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {AngleConstraint(1, 0, 2, theta)};
    const OptimizationResult result = Optimize(water, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(result.energy - exact), 1e-10) << kRfoSystemNames[k];
    EXPECT_LE(result.trajectory.back().constraintResidual, 1e-8) << kRfoSystemNames[k];
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 0, 1) - rstar), 1e-6)
        << kRfoSystemNames[k];
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 0, 2) - rstar), 1e-6)
        << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k4", kRfoSystemNames[k], result,
                                                  result.energy - exact)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, HoldsAFrozenWaterOxygenInEverySystem) {
  // K5: the coupled water force field with O frozen: the energy reaches the
  // unconstrained minimum (0) and O stays bit-for-bit at its start.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  const std::vector<int> atoms = {8, 1, 1};
  for (std::size_t k = 0; k < 3; ++k) {
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {FrozenConstraint(0)};
    const OptimizationResult result = Optimize(water, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(result.energy), 1e-10) << kRfoSystemNames[k];
    for (std::size_t d = 0; d < 3; ++d) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(result.coordinates[d]),
                std::bit_cast<std::uint64_t>(start[d]))
          << kRfoSystemNames[k];
    }
    EXPECT_EQ(result.constraintForces.size(), 3U) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k5", kRfoSystemNames[k], result,
                                                  result.energy)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, HoldsTwoFrozenParaHydrogensInEverySystem) {
  // K5b: the benzene force field with two para hydrogens (atoms 6 and 9)
  // frozen at the distorted start: the frozen atoms stay bit-for-bit and the
  // energy matches the independent constrained minimum.
  testing::ValenceForceField benzene = testing::BenzeneForceField();
  const std::vector<double> start = testing::BenzeneStart();
  const std::vector<int>& atoms = benzene.AtomicNumbers();
  constexpr double kReferenceEnergy = -2.039421718317;
  for (std::size_t k = 0; k < 3; ++k) {
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.maxIterations = 400;
    options.constraints = {FrozenConstraint(6), FrozenConstraint(9)};
    const OptimizationResult result = Optimize(benzene, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    for (const std::size_t atom : {std::size_t{6}, std::size_t{9}}) {
      for (std::size_t d = 0; d < 3; ++d) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(result.coordinates[3 * atom + d]),
                  std::bit_cast<std::uint64_t>(start[3 * atom + d]))
            << kRfoSystemNames[k];
      }
    }
    EXPECT_LE(std::abs(result.energy - kReferenceEnergy), 1e-9) << kRfoSystemNames[k];
    EXPECT_EQ(result.constraintForces.size(), 6U) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k5b", kRfoSystemNames[k], result,
                                                  result.energy - kReferenceEnergy)) {
      RecordProperty(key, value);
    }
  }
}

TEST(Optimizer, PenaltiesAndIgnoredConstraintsMissTheConstraintBar) {
  // K6 controls: the constraint ignored, and a penalty k (r - 2.5)^2 instead
  // of the constraint, both leave the bond residual far above the 1e-8 bar.
  const testing::MorseTriatomicSurface morse(0.1, 1.0, 2.0);
  const std::vector<double> start = MorseConstrainedStart();
  const std::vector<int> atoms = {1, 1, 1};
  {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kVeryTight;
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk) << DescribeRun(result);
    const double residual = std::abs(PairDistance(result.coordinates, 0, 1) - 2.5);
    EXPECT_GT(residual, 1e-8);
    RecordProperty("k6_ignored_residual", std::to_string(residual));
  }
  for (const double penalty : {1.0, 100.0}) {
    ModelAdapter adapter(morse, 9);
    PenaltySurface surface(adapter, 2.5, penalty);
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kVeryTight;
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk) << DescribeRun(result);
    const double residual = std::abs(PairDistance(result.coordinates, 0, 1) - 2.5);
    EXPECT_GT(residual, 1e-8);
    RecordProperty("k6_penalty_" + std::to_string(static_cast<int>(penalty)) + "_residual",
                   std::to_string(residual));
  }
}

TEST(Optimizer, RefusesAnInfeasibleConstraintSetAndAFeasibleCollinearOneConverges) {
  // K7a: three distances (2, 2, 5) violate the triangle inequality: the run
  // ends kConstraintInfeasible with the residual well above 1e-6. The
  // collinear but feasible set (2, 2, 4) still converges.
  const testing::MorseTriatomicSurface morse(0.1, 1.0, 2.0);
  const std::vector<double> start = MorseConstrainedStart();
  const std::vector<int> atoms = {1, 1, 1};
  for (std::size_t k = 0; k < 3; ++k) {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.maxIterations = 100;
    options.constraints = {DistanceConstraint(0, 1, 2.0), DistanceConstraint(0, 2, 2.0),
                           DistanceConstraint(1, 2, 5.0)};
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    EXPECT_EQ(result.status, Status::kInvalidArgument) << kRfoSystemNames[k];
    EXPECT_EQ(result.reason, Reason::kConstraintInfeasible)
        << kRfoSystemNames[k] << ": " << result.message;
    ASSERT_FALSE(result.trajectory.empty()) << kRfoSystemNames[k];
    EXPECT_GT(result.trajectory.back().constraintResidual, 1e-3) << kRfoSystemNames[k];
    for (const auto& [key, value] : ConstraintRow("k7a", kRfoSystemNames[k], result, 0.0)) {
      RecordProperty(key, value);
    }
  }
  {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = Coordinates::kTric;
    options.profile = Profile::kVeryTight;
    options.maxIterations = 100;
    options.constraints = {DistanceConstraint(0, 1, 2.0), DistanceConstraint(0, 2, 2.0),
                           DistanceConstraint(1, 2, 4.0)};
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk) << DescribeRun(result);
    EXPECT_LE(result.trajectory.back().constraintResidual, 1e-8);
    RecordProperty("k7a_feasible_steps", std::to_string(result.trajectory.size() - 1));
  }
}

TEST(Optimizer, RefusesADependentConstraintSetAtStepZero) {
  // K7b: two frozen atoms and the distance between them is a linearly
  // dependent set (the distance row is a combination of the frozen Cartesian
  // rows) and is refused kConstraintDependent before stepping; an all-frozen
  // geometric constraint is subsumed by the same dependency test.
  const testing::MorseTriatomicSurface morse(0.1, 1.0, 2.0);
  const std::vector<double> start = MorseConstrainedStart();
  const std::vector<int> atoms = {1, 1, 1};
  for (std::size_t k = 0; k < 3; ++k) {
    ModelAdapter surface(morse, 9);
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {FrozenConstraint(0), FrozenConstraint(1),
                           DistanceConstraint(0, 1, PairDistance(start, 0, 1))};
    const OptimizationResult result = Optimize(surface, start, atoms, options);
    EXPECT_EQ(result.status, Status::kInvalidArgument) << kRfoSystemNames[k];
    EXPECT_EQ(result.reason, Reason::kConstraintDependent) << kRfoSystemNames[k];
    EXPECT_LE(result.trajectory.size(), 1U) << kRfoSystemNames[k];
    EXPECT_NE(result.message.find("dependent"), std::string::npos) << kRfoSystemNames[k];
  }
}

TEST(Optimizer, RefusesAConstrainedDihedralAtALinearAngle) {
  // A dihedral constraint whose bond angle is linear is undefined and is
  // refused at entry with kConstraintDegenerate.
  testing::ValenceForceField chain = testing::ChainForceField();
  const std::vector<int> atoms = {1, 8, 8, 1};
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.constraints = {DihedralConstraint(0, 1, 2, 3, std::numbers::pi)};
  const std::vector<double> linear = {0.0, 0.0, 0.0, 1.5, 0.0, 0.0,
                                      3.0, 0.0, 0.0, 4.5, 0.0, 0.0};
  const OptimizationResult result = Optimize(chain, linear, atoms, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kConstraintDegenerate);
  EXPECT_FALSE(result.message.empty());
  EXPECT_TRUE(result.trajectory.empty());
}

TEST(Optimizer, RefusesATrialThatCarriesAConstrainedDihedralToALinearAngle) {
  // A dihedral primitive's derivative is singular at a linear bond angle. A
  // start just below the 175-degree bar is served; a trial that drives the
  // constrained dihedral's bond angle past the bar ends the run in
  // kConstraintDegenerate instead of feeding a singular row to the metric.
  const double bent = 170.0 * std::numbers::pi / 180.0;
  const double length = 1.8;
  const std::array<double, 3> atom1{0.0, 0.0, 0.0};
  const std::array<double, 3> atom2{length, 0.0, 0.0};
  const std::array<double, 3> atom0{-length * std::cos(bent), length * std::sin(bent), 0.0};
  const std::array<double, 3> atom3{length - length * std::cos(bent),
                                    length * std::sin(bent), 0.0};
  std::vector<double> start = {atom0[0], atom0[1], atom0[2], atom1[0], atom1[1], atom1[2],
                               atom2[0], atom2[1], atom2[2], atom3[0], atom3[1], atom3[2]};
  std::vector<testing::ValenceTerm> terms = {
      {testing::ValenceTerm::Kind::kBond, {0, 1}, {0.5, length}},
      {testing::ValenceTerm::Kind::kBond, {1, 2}, {0.5, length}},
      {testing::ValenceTerm::Kind::kBond, {2, 3}, {0.5, length}},
      {testing::ValenceTerm::Kind::kAngle, {0, 1, 2}, {2.0, std::numbers::pi}},
      {testing::ValenceTerm::Kind::kAngle, {1, 2, 3}, {2.0, std::numbers::pi}},
  };
  testing::ValenceForceField surface({1, 1, 1, 1}, std::move(terms));
  OptimizerOptions options;
  options.coordinates = Coordinates::kTric;
  options.bonds = {{0, 1}, {1, 2}, {2, 3}};
  options.profile = Profile::kVeryTight;
  options.constraints = {DihedralConstraint(0, 1, 2, 3, TorsionAngle(start, 0, 1, 2, 3))};
  const std::vector<int> atoms = {1, 1, 1, 1};
  const OptimizationResult result = Optimize(surface, start, atoms, options);
  EXPECT_EQ(result.status, Status::kInvalidArgument);
  EXPECT_EQ(result.reason, Reason::kConstraintDegenerate);
  EXPECT_NE(result.message.find("linear"), std::string::npos);
}

TEST(Optimizer, AddsAMissingConstraintPrimitiveToTheCoordinateSet) {
  // A constraint on a coordinate the set does not hold (the H-H distance in
  // water, not a bond) appends its primitive and is held like any other.
  testing::ValenceForceField water = testing::WaterForceField();
  const std::vector<double> start = testing::WaterStart();
  const std::vector<int> atoms = {8, 1, 1};
  for (std::size_t k = 0; k < 3; ++k) {
    OptimizerOptions options;
    options.coordinates = kRfoSystems[k];
    options.profile = Profile::kVeryTight;
    options.constraints = {DistanceConstraint(1, 2, 3.0)};
    const OptimizationResult result = Optimize(water, start, atoms, options);
    ASSERT_EQ(result.status, Status::kOk)
        << kRfoSystemNames[k] << ": " << DescribeRun(result);
    EXPECT_LE(std::abs(PairDistance(result.coordinates, 1, 2) - 3.0), 1e-8)
        << kRfoSystemNames[k];
  }
}

#if defined(PROCRUSTICS_LONG_TESTS)
/// One M6 row: the SPC/Fw cluster of \p count molecules at the tight profile
/// in the three RFO coordinate systems. The bar: TRIC converges at tight; the
/// other rows are recorded. Returns the properties for the caller's test to
/// record. Each cluster is a test of its own so that a timeout names the row.
std::vector<std::pair<std::string, std::string>> RunSpcFwClusterRfo(std::size_t count) {
  testing::SpcFwCluster surface(count);
  const std::vector<double> start = testing::SpcFwStart(count, static_cast<unsigned>(count));
  std::vector<int> atomicNumbers;
  for (std::size_t m = 0; m < count; ++m) {
    atomicNumbers.push_back(8);
    atomicNumbers.push_back(1);
    atomicNumbers.push_back(1);
  }
  struct SystemRow {
    Coordinates coordinates;
    const char* name;
  };
  const SystemRow systems[] = {{Coordinates::kCartesian, "cartesian"},
                               {Coordinates::kRedundantInternal, "redundant"},
                               {Coordinates::kTric, "tric"}};
  std::vector<std::pair<std::string, std::string>> properties;
  for (const SystemRow& system : systems) {
    OptimizerOptions options;
    options.coordinates = system.coordinates;
    options.maxIterations = 400;
    const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
    const std::string prefix = "spcfw_" + std::to_string(count) + "_" + system.name;
    properties.emplace_back(prefix + "_status",
                            std::to_string(static_cast<int>(result.status)));
    properties.emplace_back(prefix + "_steps", std::to_string(result.trajectory.size() - 1));
    properties.emplace_back(prefix + "_calls", std::to_string(result.surfaceCalls));
    properties.emplace_back(prefix + "_rejected",
                            std::to_string(result.notes.rejectedSteps));
    properties.emplace_back(prefix + "_bt_fallbacks",
                            std::to_string(result.notes.backTransformFallbacks));
    properties.emplace_back(prefix + "_energy", std::to_string(result.energy));
    if (system.coordinates == Coordinates::kTric) {
      EXPECT_EQ(result.status, Status::kOk) << "(H2O)" << count << " tric: " << result.message;
    }
  }
  return properties;
}

TEST(Optimizer, RecordsTheSpcFwClusterRfoTwoWaters) {
  for (const auto& [key, value] : RunSpcFwClusterRfo(2)) {
    RecordProperty(key, value);
  }
}
TEST(Optimizer, RecordsTheSpcFwClusterRfoSixWaters) {
  for (const auto& [key, value] : RunSpcFwClusterRfo(6)) {
    RecordProperty(key, value);
  }
}
TEST(Optimizer, RecordsTheSpcFwClusterRfoTenWaters) {
  for (const auto& [key, value] : RunSpcFwClusterRfo(10)) {
    RecordProperty(key, value);
  }
}
TEST(Optimizer, RecordsTheSpcFwClusterRfoTwentyWaters) {
  for (const auto& [key, value] : RunSpcFwClusterRfo(20)) {
    RecordProperty(key, value);
  }
}

TEST(Optimizer, RecordsTheSpcFwClusterLbfgsSteps) {
  // L6 (record, long): flexible SPC/Fw water clusters at tight with the
  // identity L-BFGS and with the opt-in Lindh preconditioner.
  const std::size_t molecules[] = {2, 6, 10, 20};
  for (const std::size_t count : molecules) {
    testing::SpcFwCluster surface(count);
    const std::vector<double> start = testing::SpcFwStart(count, static_cast<unsigned>(count));
    std::vector<int> atomicNumbers;
    for (std::size_t m = 0; m < count; ++m) {
      atomicNumbers.push_back(8);
      atomicNumbers.push_back(1);
      atomicNumbers.push_back(1);
    }
    for (const LbfgsPreconditioner preconditioner :
         {LbfgsPreconditioner::kNone, LbfgsPreconditioner::kLindh}) {
      OptimizerOptions options;
      options.coordinates = Coordinates::kCartesianLbfgs;
      options.lbfgsPreconditioner = preconditioner;
      options.maxIterations = 3000;
      const OptimizationResult result = Optimize(surface, start, atomicNumbers, options);
      const std::string prefix = "spcfw_" + std::to_string(count) + "_lbfgs_" +
                                 (preconditioner == LbfgsPreconditioner::kNone ? "identity"
                                                                               : "lindh");
      RecordProperty(prefix + "_status", std::to_string(static_cast<int>(result.status)));
      RecordProperty(prefix + "_steps", std::to_string(AcceptedSteps(result)));
      RecordProperty(prefix + "_calls", std::to_string(result.surfaceCalls));
      RecordProperty(prefix + "_energy", std::to_string(result.energy));
      if (preconditioner == LbfgsPreconditioner::kNone) {
        EXPECT_EQ(result.status, Status::kOk)
            << "(H2O)" << count << " L-BFGS identity: " << result.message;
      }
    }
  }
}
#endif

}  // namespace
}  // namespace procrustics
