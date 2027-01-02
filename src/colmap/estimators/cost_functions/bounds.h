// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <ceres/ceres.h>

namespace colmap {

// Clamps refined camera parameters into validated bounds, freezing any
// parameter whose feasible interval is a singleton (lower == upper).
inline void ClampAndFreezeCameraParamBounds(const CameraParamBounds& bounds,
                                            span<double> params,
                                            std::vector<bool>& is_const) {
  const size_t num_params = bounds.lower.size();
  THROW_CHECK_EQ(bounds.upper.size(), num_params);
  THROW_CHECK_EQ(params.size(), num_params);
  THROW_CHECK_EQ(is_const.size(), num_params);
  for (size_t idx = 0; idx < num_params; ++idx) {
    if (is_const[idx]) {
      continue;
    }
    const double lo = bounds.lower[idx];
    const double hi = bounds.upper[idx];
    THROW_CHECK(!std::isnan(lo) && !std::isnan(hi))
        << "Camera parameter bounds must not be NaN at index " << idx;
    THROW_CHECK_LE(lo, hi) << "Inverted camera parameter bounds at index "
                           << idx << ": " << lo << " > " << hi;
    THROW_CHECK(!std::isnan(params[idx]))
        << "Camera parameter must not be NaN at index " << idx;
    params[idx] = std::clamp(params[idx], lo, hi);
    if (lo == hi) {
      is_const[idx] = true;
    }
  }
}

// One-sided linear buffer residual on the outer margins of bounded camera
// parameters (typically b = kBufferFrac * (u - l) with weight kWeight, capped
// asymmetrically relative to the neutral default so neutral/valid interior
// points remain strictly unaffected).
//
// Inside [lo_buf, hi_buf] both residual and Jacobian are identically zero,
// preserving exact interior optimization and covariance. Either side is
// omitted (lo_buf = -inf or hi_buf = +inf) when a neutral default sits directly
// on that boundary (such as EUCM alpha = 0), preserving zero residual at the
// neutral default and fast interior departure when optimizing away from it.
// Inside an active buffer margin (x < lo_buf or x > hi_buf), each coordinate
// adds a linear residual slope * (x - buf), contributing +slope^2 to J^T J to
// keep the coupled Schur complement well-conditioned and prevent Ceres's
// box-constrained projected line search from crawling along active walls.
class CameraParamBoundsBufferCostFunction : public ceres::CostFunction {
 public:
  struct Coord {
    int idx;
    double lo_buf = -std::numeric_limits<double>::infinity();
    double lo_slope = 0.0;
    double hi_buf = std::numeric_limits<double>::infinity();
    double hi_slope = 0.0;
  };

  static constexpr double kBufferFrac = 0.01;
  static constexpr double kWeight = 50.0;

  CameraParamBoundsBufferCostFunction(int num_params, std::vector<Coord> coords)
      : num_params_(num_params), coords_(std::move(coords)) {
    THROW_CHECK_GT(num_params_, 0);
    THROW_CHECK(!coords_.empty());
    for (const Coord& c : coords_) {
      THROW_CHECK_GE(c.idx, 0);
      THROW_CHECK_LT(c.idx, num_params_);
      const bool has_lo = std::isfinite(c.lo_buf);
      const bool has_hi = std::isfinite(c.hi_buf);
      THROW_CHECK(has_lo || has_hi);
      THROW_CHECK(!std::isnan(c.lo_buf) && !std::isnan(c.hi_buf));
      THROW_CHECK_LE(c.lo_buf, c.hi_buf);
      if (has_lo) {
        THROW_CHECK(std::isfinite(c.lo_slope) && c.lo_slope > 0.0);
      }
      if (has_hi) {
        THROW_CHECK(std::isfinite(c.hi_slope) && c.hi_slope > 0.0);
      }
    }
    set_num_residuals(static_cast<int>(coords_.size()));
    mutable_parameter_block_sizes()->push_back(num_params_);
  }

  static ceres::CostFunction* Create(int num_params,
                                     std::vector<Coord> coords) {
    return new CameraParamBoundsBufferCostFunction(num_params,
                                                   std::move(coords));
  }

  // Builds a buffer cost function for the non-constant finite-span parameters
  // of a camera model, or returns nullptr if no coordinate qualifies.
  //
  // Focal-length margins are sized directly from [lo, hi] (not anchored to a
  // heuristic default focal length, which breaks for wide-angle or telephoto
  // custom focal ranges). Non-focal parameters cap each side's margin relative
  // to the distance from the model's neutral default so neutral boundary
  // defaults (such as EUCM alpha = 0) remain strictly in the zero-residual
  // interior.
  static ceres::CostFunction* Create(CameraModelId model_id,
                                     size_t width,
                                     size_t height,
                                     const CameraParamBounds& bounds,
                                     const std::vector<bool>& is_const) {
    const size_t num_params = bounds.lower.size();
    THROW_CHECK_EQ(bounds.upper.size(), num_params);
    THROW_CHECK_EQ(is_const.size(), num_params);

    const double default_focal =
        1.2 * static_cast<double>(std::max(width, height));
    const std::vector<double> default_params =
        CameraModelInitializeParams(model_id, default_focal, width, height);
    std::vector<bool> is_focal(num_params, false);
    for (const size_t f_idx : CameraModelFocalLengthIdxs(model_id)) {
      is_focal[f_idx] = true;
    }

    constexpr double kMaxDefaultMarginFrac = 0.05;
    constexpr double kMaxFocalLowerFrac = 0.1;

    std::vector<Coord> coords;
    coords.reserve(num_params);
    for (size_t idx = 0; idx < num_params; ++idx) {
      if (is_const[idx]) {
        continue;
      }
      const double lo = bounds.lower[idx];
      const double hi = bounds.upper[idx];
      const double span = hi - lo;
      if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(span) ||
          span <= 0.0) {
        continue;
      }

      Coord coord{static_cast<int>(idx)};
      if (is_focal[idx]) {
        double b_lo = kBufferFrac * span;
        if (lo > 0.0) {
          b_lo = std::min(b_lo, kMaxFocalLowerFrac * lo);
        }
        const double b_hi = kBufferFrac * span;
        if (b_lo > 0.0) {
          coord.lo_buf = lo + b_lo;
          coord.lo_slope = kWeight / b_lo;
        }
        if (b_hi > 0.0) {
          coord.hi_buf = hi - b_hi;
          coord.hi_slope = kWeight / b_hi;
        }
      } else {
        const double def = std::clamp(default_params[idx], lo, hi);
        const double d_lo = def - lo;
        const double d_hi = hi - def;
        if (d_lo > 0.0) {
          const double b_lo =
              std::min(kBufferFrac * span, kMaxDefaultMarginFrac * d_lo);
          if (b_lo > 0.0) {
            coord.lo_buf = lo + b_lo;
            coord.lo_slope = kWeight / b_lo;
          }
        }
        if (d_hi > 0.0) {
          const double b_hi =
              std::min(kBufferFrac * span, kMaxDefaultMarginFrac * d_hi);
          if (b_hi > 0.0) {
            coord.hi_buf = hi - b_hi;
            coord.hi_slope = kWeight / b_hi;
          }
        }
      }
      if (std::isfinite(coord.lo_buf) || std::isfinite(coord.hi_buf)) {
        coords.push_back(coord);
      }
    }

    if (coords.empty()) {
      return nullptr;
    }
    return Create(static_cast<int>(num_params), std::move(coords));
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* x = parameters[0];
    double* J = (jacobians != nullptr && jacobians[0] != nullptr) ? jacobians[0]
                                                                  : nullptr;
    if (J != nullptr) {
      std::fill(J, J + coords_.size() * num_params_, 0.0);
    }
    for (size_t r = 0; r < coords_.size(); ++r) {
      const Coord& c = coords_[r];
      const double xi = x[c.idx];
      if (xi > c.hi_buf) {
        residuals[r] = c.hi_slope * (xi - c.hi_buf);
        if (J != nullptr) {
          J[r * num_params_ + c.idx] = c.hi_slope;
        }
      } else if (xi < c.lo_buf) {
        residuals[r] = c.lo_slope * (xi - c.lo_buf);
        if (J != nullptr) {
          J[r * num_params_ + c.idx] = c.lo_slope;
        }
      } else {
        residuals[r] = 0.0;
      }
    }
    return true;
  }

 private:
  const int num_params_;
  const std::vector<Coord> coords_;
};

}  // namespace colmap
