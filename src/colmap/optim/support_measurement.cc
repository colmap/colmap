// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/support_measurement.h"

#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"

#include <algorithm>

namespace colmap {

InlierSupportMeasurer::Support InlierSupportMeasurer::Evaluate(
    const std::vector<double>& residuals, const double max_residual) {
  Support support;
  support.num_inliers = 0;
  support.residual_sum = 0;

  for (const auto residual : residuals) {
    if (residual <= max_residual) {
      support.num_inliers += 1;
      support.residual_sum += residual;
    }
  }

  return support;
}

bool InlierSupportMeasurer::IsLeftBetter(const Support& left,
                                         const Support& right) {
  if (left.num_inliers > right.num_inliers) {
    return true;
  } else {
    return left.num_inliers == right.num_inliers &&
           left.residual_sum < right.residual_sum;
  }
}

UniqueInlierSupportMeasurer::UniqueInlierSupportMeasurer(
    std::vector<size_t> unique_sample_ids)
    : unique_sample_ids_(std::move(unique_sample_ids)) {
  FlatHashMap<size_t, size_t> dense_ids;
  dense_ids.reserve(unique_sample_ids_.size());
  for (size_t& id : unique_sample_ids_) {
    const auto it = dense_ids.try_emplace(id, dense_ids.size()).first;
    id = it->second;
  }
  num_unique_sample_ids_ = dense_ids.size();
}

UniqueInlierSupportMeasurer::Support UniqueInlierSupportMeasurer::Evaluate(
    const std::vector<double>& residuals, const double max_residual) {
  THROW_CHECK_EQ(residuals.size(), unique_sample_ids_.size());
  Support support;
  support.num_inliers = 0;
  support.num_unique_inliers = 0;
  support.residual_sum = 0;

  const auto first_inlier = std::find_if(
      residuals.begin(), residuals.end(), [max_residual](double r) {
        return r <= max_residual;
      });
  if (first_inlier == residuals.end()) {
    return support;
  }
  std::vector<char> is_inlier(num_unique_sample_ids_, false);
  for (size_t idx = first_inlier - residuals.begin(); idx < residuals.size();
       ++idx) {
    if (residuals[idx] <= max_residual) {
      support.num_inliers += 1;
      const size_t id = unique_sample_ids_[idx];
      support.num_unique_inliers += !is_inlier[id];
      is_inlier[id] = true;
      support.residual_sum += residuals[idx];
    }
  }
  return support;
}

bool UniqueInlierSupportMeasurer::IsLeftBetter(const Support& left,
                                               const Support& right) {
  if (left.num_unique_inliers > right.num_unique_inliers) {
    return true;
  } else if (left.num_unique_inliers == right.num_unique_inliers) {
    if (left.num_inliers > right.num_inliers) {
      return true;
    } else {
      return left.num_inliers == right.num_inliers &&
             left.residual_sum < right.residual_sum;
    }
  } else {
    return false;
  }
}

MEstimatorSupportMeasurer::Support MEstimatorSupportMeasurer::Evaluate(
    const std::vector<double>& residuals, const double max_residual) {
  Support support;
  support.num_inliers = 0;
  support.score = 0;

  for (const auto residual : residuals) {
    if (residual <= max_residual) {
      support.num_inliers += 1;
      support.score += residual;
    } else {
      support.score += max_residual;
    }
  }

  return support;
}

bool MEstimatorSupportMeasurer::IsLeftBetter(const Support& left,
                                             const Support& right) {
  return left.score < right.score;
}

}  // namespace colmap
