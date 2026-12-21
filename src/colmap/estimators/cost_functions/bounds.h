// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <ceres/ceres.h>

namespace colmap {

// One-sided linear buffer residual on the outer margin of bounded camera
// parameters (typically b = kBufferFrac * (u - l) with weight kWeight).
//
// Inside [lo_buf, hi_buf] both residual and Jacobian are identically zero,
// preserving exact interior optimization and covariance. Inside the outer
// buffer margins (x < lo_buf or x > hi_buf), each coordinate adds a linear
// residual slope * (x - buf), contributing +slope^2 to J^T J to keep the
// coupled Schur complement well-conditioned and prevent Ceres's box-constrained
// projected line search from crawling along active walls.
class CameraParamBoundsBufferCostFunction : public ceres::CostFunction {
 public:
  struct Coord {
    int idx;
    double lo_buf;
    double hi_buf;
    double slope;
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
      THROW_CHECK(std::isfinite(c.lo_buf) && std::isfinite(c.hi_buf));
      THROW_CHECK_LE(c.lo_buf, c.hi_buf);
      THROW_CHECK(std::isfinite(c.slope) && c.slope > 0.0);
    }
    set_num_residuals(static_cast<int>(coords_.size()));
    mutable_parameter_block_sizes()->push_back(num_params_);
  }

  static ceres::CostFunction* Create(int num_params,
                                     std::vector<Coord> coords) {
    return new CameraParamBoundsBufferCostFunction(num_params,
                                                   std::move(coords));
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
        residuals[r] = c.slope * (xi - c.hi_buf);
        if (J != nullptr) {
          J[r * num_params_ + c.idx] = c.slope;
        }
      } else if (xi < c.lo_buf) {
        residuals[r] = c.slope * (xi - c.lo_buf);
        if (J != nullptr) {
          J[r * num_params_ + c.idx] = c.slope;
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
