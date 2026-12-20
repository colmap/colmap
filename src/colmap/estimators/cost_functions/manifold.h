// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace colmap {

namespace internal {

// Shared per-coordinate specification and math for BoundedParameterManifold
// across both Ceres >= 2.1 Manifold and Ceres < 2.1 LocalParameterization.
struct BoundedParameterSpec {
  enum class CoordKind { UNBOUNDED, LOWER_BOUNDED, UPPER_BOUNDED, INTERVAL };

  struct FreeCoord {
    int ambient_idx;
    CoordKind kind;
    double lower;
    double upper;
  };

  static constexpr double kMinEps = 1e-12;
  static constexpr double kMaxExpStep = 30.0;

  int ambient_size = 0;
  std::vector<FreeCoord> free_coords;

  BoundedParameterSpec(const std::vector<double>& lower_bounds,
                       const std::vector<double>& upper_bounds,
                       const std::vector<int>& constant_params)
      : ambient_size(static_cast<int>(lower_bounds.size())) {
    THROW_CHECK_EQ(lower_bounds.size(), upper_bounds.size());
    THROW_CHECK_GT(ambient_size, 0);

    std::vector<bool> is_const(ambient_size, false);
    for (const int idx : constant_params) {
      THROW_CHECK_GE(idx, 0);
      THROW_CHECK_LT(idx, ambient_size);
      is_const[idx] = true;
    }

    for (int i = 0; i < ambient_size; ++i) {
      if (is_const[i]) {
        continue;
      }
      const double lo = lower_bounds[i];
      const double hi = upper_bounds[i];
      THROW_CHECK(!std::isnan(lo) && !std::isnan(hi));
      THROW_CHECK_LE(lo, hi);
      if (lo == hi) {
        continue;
      }
      if (std::isfinite(lo) && std::isfinite(hi)) {
        free_coords.push_back({i, CoordKind::INTERVAL, lo, hi});
      } else if (std::isfinite(lo)) {
        free_coords.push_back({i, CoordKind::LOWER_BOUNDED, lo, hi});
      } else if (std::isfinite(hi)) {
        free_coords.push_back({i, CoordKind::UPPER_BOUNDED, lo, hi});
      } else {
        free_coords.push_back({i, CoordKind::UNBOUNDED, lo, hi});
      }
    }
    THROW_CHECK(!free_coords.empty())
        << "BoundedParameterManifold requires at least one free coordinate";
  }

  static double Sigmoid(double z) {
    if (z >= 0.0) {
      return 1.0 / (1.0 + std::exp(-z));
    }
    const double ez = std::exp(z);
    return ez / (1.0 + ez);
  }

  double LocalScale(const double* x, const FreeCoord& c) const {
    const double xi = x[c.ambient_idx];
    switch (c.kind) {
      case CoordKind::UNBOUNDED:
        return 1.0;
      case CoordKind::LOWER_BOUNDED:
        return std::max(xi - c.lower, kMinEps);
      case CoordKind::UPPER_BOUNDED:
        return std::max(c.upper - xi, kMinEps);
      case CoordKind::INTERVAL: {
        const double span = c.upper - c.lower;
        const double t =
            std::clamp((xi - c.lower) / span, kMinEps, 1.0 - kMinEps);
        return 4.0 * t * (1.0 - t);
      }
    }
    return 1.0;
  }

  void Plus(const double* x, const double* delta, double* x_plus_delta) const {
    std::copy(x, x + ambient_size, x_plus_delta);
    for (size_t k = 0; k < free_coords.size(); ++k) {
      const FreeCoord& c = free_coords[k];
      const int i = c.ambient_idx;
      const double d = delta[k];
      switch (c.kind) {
        case CoordKind::UNBOUNDED:
          x_plus_delta[i] = x[i] + d;
          break;
        case CoordKind::LOWER_BOUNDED: {
          const double dist = std::max(x[i] - c.lower, kMinEps);
          x_plus_delta[i] = c.lower + dist * std::exp(std::clamp(
                                                 d, -kMaxExpStep, kMaxExpStep));
          break;
        }
        case CoordKind::UPPER_BOUNDED: {
          const double dist = std::max(c.upper - x[i], kMinEps);
          x_plus_delta[i] = c.upper - dist * std::exp(-std::clamp(
                                                 d, -kMaxExpStep, kMaxExpStep));
          break;
        }
        case CoordKind::INTERVAL: {
          const double span = c.upper - c.lower;
          const double t =
              std::clamp((x[i] - c.lower) / span, kMinEps, 1.0 - kMinEps);
          const double z = std::log(t / (1.0 - t)) + 4.0 * d / span;
          const double t_new = std::clamp(Sigmoid(z), kMinEps, 1.0 - kMinEps);
          x_plus_delta[i] = c.lower + span * t_new;
          break;
        }
      }
    }
  }

  void PlusJacobian(const double* x, double* jacobian) const {
    const int tangent_size = static_cast<int>(free_coords.size());
    std::fill(jacobian, jacobian + ambient_size * tangent_size, 0.0);
    for (int k = 0; k < tangent_size; ++k) {
      const FreeCoord& c = free_coords[k];
      jacobian[c.ambient_idx * tangent_size + k] = LocalScale(x, c);
    }
  }

  void RightMultiplyByPlusJacobian(const double* x,
                                   const int num_rows,
                                   const double* ambient_matrix,
                                   double* tangent_matrix) const {
    const int tangent_size = static_cast<int>(free_coords.size());
    for (int row = 0; row < num_rows; ++row) {
      const double* src = ambient_matrix + row * ambient_size;
      double* dst = tangent_matrix + row * tangent_size;
      for (int k = 0; k < tangent_size; ++k) {
        const FreeCoord& c = free_coords[k];
        dst[k] = src[c.ambient_idx] * LocalScale(x, c);
      }
    }
  }

  void Minus(const double* y, const double* x, double* y_minus_x) const {
    for (size_t k = 0; k < free_coords.size(); ++k) {
      const FreeCoord& c = free_coords[k];
      const int i = c.ambient_idx;
      switch (c.kind) {
        case CoordKind::UNBOUNDED:
          y_minus_x[k] = y[i] - x[i];
          break;
        case CoordKind::LOWER_BOUNDED:
          y_minus_x[k] = std::log(std::max(y[i] - c.lower, kMinEps) /
                                  std::max(x[i] - c.lower, kMinEps));
          break;
        case CoordKind::UPPER_BOUNDED:
          y_minus_x[k] = -std::log(std::max(c.upper - y[i], kMinEps) /
                                   std::max(c.upper - x[i], kMinEps));
          break;
        case CoordKind::INTERVAL: {
          const double span = c.upper - c.lower;
          const double tx =
              std::clamp((x[i] - c.lower) / span, kMinEps, 1.0 - kMinEps);
          const double ty =
              std::clamp((y[i] - c.lower) / span, kMinEps, 1.0 - kMinEps);
          y_minus_x[k] =
              0.25 * span *
              (std::log(ty / (1.0 - ty)) - std::log(tx / (1.0 - tx)));
          break;
        }
      }
    }
  }

  void MinusJacobian(const double* x, double* jacobian) const {
    const int tangent_size = static_cast<int>(free_coords.size());
    std::fill(jacobian, jacobian + tangent_size * ambient_size, 0.0);
    for (int k = 0; k < tangent_size; ++k) {
      const FreeCoord& c = free_coords[k];
      jacobian[k * ambient_size + c.ambient_idx] = 1.0 / LocalScale(x, c);
    }
  }
};

}  // namespace internal

// Clamps free coordinates strictly into the open interior of their bounds so
// BoundedParameterManifold has a well-conditioned PlusJacobian from iteration
// 0. Singleton intervals (lower == upper) are pinned to lower; constant
// coordinates are left untouched.
inline void ClampToBoundedManifoldInterior(
    const std::vector<double>& lower_bounds,
    const std::vector<double>& upper_bounds,
    const std::vector<int>& constant_params,
    double* params,
    double rel_margin = 1e-3) {
  THROW_CHECK_EQ(lower_bounds.size(), upper_bounds.size());
  THROW_CHECK_GT(rel_margin, 0.0);
  THROW_CHECK_LT(rel_margin, 0.5);

  const size_t n = lower_bounds.size();
  std::vector<bool> is_const(n, false);
  for (const int idx : constant_params) {
    THROW_CHECK_GE(idx, 0);
    THROW_CHECK_LT(static_cast<size_t>(idx), n);
    is_const[idx] = true;
  }

  for (size_t i = 0; i < n; ++i) {
    if (is_const[i]) {
      continue;
    }
    const double lo = lower_bounds[i];
    const double hi = upper_bounds[i];
    THROW_CHECK(!std::isnan(lo) && !std::isnan(hi));
    THROW_CHECK_LE(lo, hi);
    if (lo == hi) {
      params[i] = lo;
    } else if (std::isfinite(lo) && std::isfinite(hi)) {
      const double margin = rel_margin * (hi - lo);
      params[i] = std::clamp(params[i], lo + margin, hi - margin);
    } else if (std::isfinite(lo)) {
      params[i] = std::max(params[i], lo + rel_margin);
    } else if (std::isfinite(hi)) {
      params[i] = std::min(params[i], hi - rel_margin);
    }
  }
}

#if CERES_VERSION_MAJOR >= 3 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)

inline void SetManifold(ceres::Problem* problem,
                        double* params,
                        ceres::Manifold* manifold) {
  problem->SetManifold(params, manifold);
}

inline void SetManifold(ceres::Problem* problem,
                        double* params,
                        std::unique_ptr<ceres::Manifold> manifold) {
  problem->SetManifold(params, manifold.release());
}

template <int size>
inline std::unique_ptr<ceres::Manifold> CreateEuclideanManifold() {
  return std::make_unique<ceres::EuclideanManifold<size>>();
}

inline std::unique_ptr<ceres::Manifold> CreateEigenQuaternionManifold() {
  return std::make_unique<ceres::EigenQuaternionManifold>();
}

inline std::unique_ptr<ceres::Manifold> CreateSubsetManifold(
    int size, const std::vector<int>& constant_params) {
  return std::make_unique<ceres::SubsetManifold>(size, constant_params);
}

template <int size>
inline std::unique_ptr<ceres::Manifold> CreateSphereManifold() {
  return std::make_unique<ceres::SphereManifold<size>>();
}

template <typename... Args>
inline std::unique_ptr<ceres::Manifold> CreateProductManifold(
    Args&&... manifolds) {
  // Note: Does not support make_unique due to template constructor.
  return std::unique_ptr<ceres::Manifold>(
      new ceres::ProductManifold(std::forward<Args>(manifolds)...));
}

inline int ParameterBlockTangentSize(const ceres::Problem& problem,
                                     const double* param) {
  return problem.ParameterBlockTangentSize(param);
}

// Smooth Ceres Manifold enforcing per-coordinate open interval (l, u) via
// logistic reparameterization, half-open (l, +inf) / (-inf, u) via log-space
// reparameterization, Euclidean unbounded coordinates, and constant coordinates
// (including singleton intervals l == u). Keeps Ceres in unconstrained LM mode.
class BoundedParameterManifold : public ceres::Manifold {
 public:
  BoundedParameterManifold(const std::vector<double>& lower_bounds,
                           const std::vector<double>& upper_bounds,
                           const std::vector<int>& constant_params = {})
      : spec_(lower_bounds, upper_bounds, constant_params) {}

  int AmbientSize() const override { return spec_.ambient_size; }
  int TangentSize() const override {
    return static_cast<int>(spec_.free_coords.size());
  }

  bool Plus(const double* x,
            const double* delta,
            double* x_plus_delta) const override {
    spec_.Plus(x, delta, x_plus_delta);
    return true;
  }

  bool PlusJacobian(const double* x, double* jacobian) const override {
    spec_.PlusJacobian(x, jacobian);
    return true;
  }

  bool RightMultiplyByPlusJacobian(const double* x,
                                   const int num_rows,
                                   const double* ambient_matrix,
                                   double* tangent_matrix) const override {
    spec_.RightMultiplyByPlusJacobian(
        x, num_rows, ambient_matrix, tangent_matrix);
    return true;
  }

  bool Minus(const double* y,
             const double* x,
             double* y_minus_x) const override {
    spec_.Minus(y, x, y_minus_x);
    return true;
  }

  bool MinusJacobian(const double* x, double* jacobian) const override {
    spec_.MinusJacobian(x, jacobian);
    return true;
  }

 private:
  internal::BoundedParameterSpec spec_;
};

inline std::unique_ptr<ceres::Manifold> CreateBoundedParameterManifold(
    const std::vector<double>& lower_bounds,
    const std::vector<double>& upper_bounds,
    const std::vector<int>& constant_params = {}) {
  return std::make_unique<BoundedParameterManifold>(
      lower_bounds, upper_bounds, constant_params);
}

#else  // CERES_VERSION_MAJOR < 2.1.0

inline void SetManifold(ceres::Problem* problem,
                        double* params,
                        ceres::LocalParameterization* parameterization) {
  problem->SetParameterization(params, parameterization);
}

inline void SetManifold(
    ceres::Problem* problem,
    double* params,
    std::unique_ptr<ceres::LocalParameterization> parameterization) {
  problem->SetParameterization(params, parameterization.release());
}

template <int size>
inline std::unique_ptr<ceres::LocalParameterization> CreateEuclideanManifold() {
  return std::make_unique<ceres::IdentityParameterization>(size);
}

inline std::unique_ptr<ceres::LocalParameterization>
CreateEigenQuaternionManifold() {
  return std::make_unique<ceres::EigenQuaternionParameterization>();
}

inline std::unique_ptr<ceres::LocalParameterization> CreateSubsetManifold(
    int size, const std::vector<int>& constant_params) {
  return std::make_unique<ceres::SubsetParameterization>(size, constant_params);
}

template <int size>
inline std::unique_ptr<ceres::LocalParameterization> CreateSphereManifold() {
  return std::make_unique<ceres::HomogeneousVectorParameterization>(size);
}

template <typename... Args>
inline std::unique_ptr<ceres::LocalParameterization> CreateProductManifold(
    Args&&... parameterizations) {
  // Note: Does not support make_unique due to template constructor.
  return std::unique_ptr<ceres::ProductParameterization>(
      new ceres::ProductParameterization(parameterizations.release()...));
}

inline int ParameterBlockTangentSize(const ceres::Problem& problem,
                                     const double* param) {
  return problem.ParameterBlockLocalSize(param);
}

class BoundedParameterManifold : public ceres::LocalParameterization {
 public:
  BoundedParameterManifold(const std::vector<double>& lower_bounds,
                           const std::vector<double>& upper_bounds,
                           const std::vector<int>& constant_params = {})
      : spec_(lower_bounds, upper_bounds, constant_params) {}

  int GlobalSize() const override { return spec_.ambient_size; }
  int LocalSize() const override {
    return static_cast<int>(spec_.free_coords.size());
  }

  bool Plus(const double* x,
            const double* delta,
            double* x_plus_delta) const override {
    spec_.Plus(x, delta, x_plus_delta);
    return true;
  }

  bool ComputeJacobian(const double* x, double* jacobian) const override {
    spec_.PlusJacobian(x, jacobian);
    return true;
  }

  bool MultiplyByJacobian(const double* x,
                          const int num_rows,
                          const double* global_matrix,
                          double* local_matrix) const override {
    spec_.RightMultiplyByPlusJacobian(x, num_rows, global_matrix, local_matrix);
    return true;
  }

 private:
  internal::BoundedParameterSpec spec_;
};

inline std::unique_ptr<ceres::LocalParameterization>
CreateBoundedParameterManifold(const std::vector<double>& lower_bounds,
                               const std::vector<double>& upper_bounds,
                               const std::vector<int>& constant_params = {}) {
  return std::make_unique<BoundedParameterManifold>(
      lower_bounds, upper_bounds, constant_params);
}

#endif

}  // namespace colmap
