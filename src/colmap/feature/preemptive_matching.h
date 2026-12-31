// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/feature/types.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/types.h"

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace colmap {

// Options for preemptive coarse-feature matching based on:
//   Changchang Wu, "Towards Linear-Time Incremental Structure from Motion",
//   International Conference on 3D Vision (3DV), 2013.
struct PreemptiveMatchingOptions {
  // Maximum number of largest-scale (coarsest) features per image used for
  // preemptive coarse matching.
  int num_coarse_features = 256;

  // Maximum number of top-ranked neighbor images selected per image.
  int max_num_neighbors = 24;

  // Minimum number of coarse mutual matches required to select a pair.
  int min_num_matches = 4;

  // Always retain up to this many highest-scoring neighbors per image (with at
  // least 1 coarse match) even if below min_num_matches, to preserve graph
  // connectivity on weakly textured views.
  int min_num_neighbors = 4;

  // Maximum Lowe's ratio between best and second-best L2 descriptor distance
  // during coarse matching.
  double max_ratio = 0.8;

  // Maximum L2 distance between L2-normalized coarse descriptors.
  double max_distance = 0.7;

  // Number of images per GEMM tile during all-pairs coarse similarity voting.
  int block_size = 8;

  // Number of threads for coarse similarity voting (-1 for all available).
  int num_threads = -1;

  bool Check() const;
};

// Callback returning (keypoints, descriptors) for a given image ID.
using PreemptiveFeatureLoader =
    std::function<std::pair<std::shared_ptr<const FeatureKeypoints>,
                            std::shared_ptr<const FeatureDescriptors>>(
        image_t)>;

// Extracts up to `max_num_features` largest-scale (coarsest) descriptors for
// one image, converts only the selected rows to float, L2-normalizes each row,
// and drops any zero-norm or non-finite rows. Equal scales preserve input
// order, and non-finite scales are ranked last.
Eigen::RowMajorMatrixXf ExtractNormalizedCoarseDescriptors(
    const FeatureKeypoints& keypoints,
    const FeatureDescriptors& descriptors,
    size_t max_num_features);

// Selects candidate overlapping image pairs by matching only the coarsest
// features across all image pairs via OpenMP-parallel tiled SGEMM with mutual
// cross-checking, clamped maximum L2 distance, and strict Lowe's ratio test,
// then keeping each image's top-ranked eligible neighbors (symmetrized).
// Returns sorted unique (image_id1, image_id2) pairs with image_id1 <
// image_id2, or an empty vector if cancelled via `is_stopped`.
std::vector<std::pair<image_t, image_t>> SelectPreemptiveImagePairs(
    const PreemptiveMatchingOptions& options,
    const std::vector<image_t>& image_ids,
    const PreemptiveFeatureLoader& load_features,
    const std::function<bool(image_t, image_t)>& image_pair_filter = {},
    const std::function<bool()>& is_stopped = {});

}  // namespace colmap
