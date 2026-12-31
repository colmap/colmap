// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/preemptive_matching.h"

#include "colmap/util/logging.h"
#include "colmap/util/string.h"
#include "colmap/util/threading.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace colmap {
namespace {

struct CoarseMatchScratch {
  std::vector<float> row_best1;
  std::vector<float> row_best2;
  std::vector<int> row_argmax;
  std::vector<float> col_best1;
  std::vector<float> col_best2;
  std::vector<int> col_argmax;
};

struct CoarseDescriptorBlock {
  size_t img_begin = 0;
  size_t img_end = 0;
  Eigen::RowMajorMatrixXf mat;
  std::vector<Eigen::Index> row_offsets;
  std::vector<int> row_counts;
};

// Maps an unordered pair (i, j) with i < j in [0, num_images) to a compact
// upper-triangular index in [0, num_images * (num_images - 1) / 2).
inline size_t UpperTriangularIndex(const size_t i,
                                   const size_t j,
                                   const size_t num_images) {
  return i * num_images - (i * (i + 1)) / 2 + (j - i - 1);
}

inline bool PassesLoweRatioTest(const float best1_dot,
                                const float best2_dot,
                                const float max_ratio_sq) {
  const float d1 = std::max(0.0f, 1.0f - std::clamp(best1_dot, -1.0f, 1.0f));
  const float d2 = std::max(0.0f, 1.0f - std::clamp(best2_dot, -1.0f, 1.0f));
  // Strict inequality rejects exact duplicate descriptors (d1 == d2 == 0) and
  // equal-distance ties at max_ratio == 1.0, matching COLMAP's SIFT matcher.
  return d1 < max_ratio_sq * d2;
}

// Counts mutual cross-checked coarse matches passing both the maximum L2
// distance threshold (clamped dot >= min_dot) and Lowe's ratio test in both
// directions on the k_i x k_j sub-block of similarity matrix `sim`.
// For singleton images (k_i == 1 or k_j == 1), the ratio check is skipped only
// in the direction lacking a second neighbor.
uint32_t CountMutualCoarseMatches(const Eigen::RowMajorMatrixXf& sim,
                                  const Eigen::Index row_off,
                                  const int k_i,
                                  const Eigen::Index col_off,
                                  const int k_j,
                                  const bool check_distance,
                                  const float min_dot,
                                  const float max_ratio_sq,
                                  CoarseMatchScratch* scratch) {
  if (k_i <= 0 || k_j <= 0) {
    return 0;
  }

  scratch->row_best1.assign(k_i, -2.0f);
  scratch->row_best2.assign(k_i, -2.0f);
  scratch->row_argmax.assign(k_i, -1);
  scratch->col_best1.assign(k_j, -2.0f);
  scratch->col_best2.assign(k_j, -2.0f);
  scratch->col_argmax.assign(k_j, -1);

  float* col_b1 = scratch->col_best1.data();
  float* col_b2 = scratch->col_best2.data();
  int* col_arg = scratch->col_argmax.data();

  const Eigen::Index stride = sim.cols();
  const float* base_ptr = sim.data() + row_off * stride + col_off;

  for (int r = 0; r < k_i; ++r) {
    const float* row_ptr = base_ptr + r * stride;
    float rb1 = -2.0f;
    float rb2 = -2.0f;
    int rarg = -1;
    for (int c = 0; c < k_j; ++c) {
      const float v = row_ptr[c];
      if (v > rb1) {
        rb2 = rb1;
        rb1 = v;
        rarg = c;
      } else if (v > rb2) {
        rb2 = v;
      }
      if (v > col_b1[c]) {
        col_b2[c] = col_b1[c];
        col_b1[c] = v;
        col_arg[c] = r;
      } else if (v > col_b2[c]) {
        col_b2[c] = v;
      }
    }
    scratch->row_best1[r] = rb1;
    scratch->row_best2[r] = rb2;
    scratch->row_argmax[r] = rarg;
  }

  uint32_t num_matches = 0;
  for (int r = 0; r < k_i; ++r) {
    const int c = scratch->row_argmax[r];
    if (c < 0 || col_arg[c] != r) {
      continue;
    }
    const float b1 = std::clamp(scratch->row_best1[r], -1.0f, 1.0f);
    if (check_distance && b1 < min_dot) {
      continue;
    }
    if (k_j >= 2 &&
        !PassesLoweRatioTest(b1, scratch->row_best2[r], max_ratio_sq)) {
      continue;
    }
    if (k_i >= 2 && !PassesLoweRatioTest(col_b1[c], col_b2[c], max_ratio_sq)) {
      continue;
    }
    ++num_matches;
  }
  return num_matches;
}

// Loads and packs coarse descriptors one block at a time to avoid holding two
// full copies of all coarse descriptors in memory simultaneously.
std::vector<CoarseDescriptorBlock> LoadCoarseDescriptorBlocks(
    const PreemptiveMatchingOptions& options,
    const std::vector<image_t>& image_ids,
    const PreemptiveFeatureLoader& load_features,
    const std::function<bool()>& is_stopped,
    bool* cancelled) {
  const size_t num_images = image_ids.size();
  const size_t block_size = static_cast<size_t>(options.block_size);
  const size_t num_blocks = (num_images + block_size - 1) / block_size;

  std::vector<CoarseDescriptorBlock> blocks(num_blocks);
  Eigen::Index desc_dim = 0;
  FeatureExtractorType desc_type = FeatureExtractorType::UNDEFINED;
  bool saw_keypoints = false;

  std::vector<Eigen::RowMajorMatrixXf> block_descs;
  block_descs.reserve(block_size);

  for (size_t b = 0; b < num_blocks; ++b) {
    if (is_stopped && is_stopped()) {
      *cancelled = true;
      return {};
    }

    auto& blk = blocks[b];
    blk.img_begin = b * block_size;
    blk.img_end = std::min(num_images, blk.img_begin + block_size);
    const size_t count = blk.img_end - blk.img_begin;
    blk.row_offsets.resize(count);
    blk.row_counts.resize(count);

    block_descs.clear();
    Eigen::Index total_rows = 0;
    for (size_t k = 0; k < count; ++k) {
      if (is_stopped && is_stopped()) {
        *cancelled = true;
        return {};
      }
      const auto [keypoints, descriptors] =
          load_features(image_ids[blk.img_begin + k]);
      THROW_CHECK_NOTNULL(keypoints);
      THROW_CHECK_NOTNULL(descriptors);
      if (!keypoints->empty()) {
        saw_keypoints = true;
      }
      if (descriptors->data.rows() == 0 || descriptors->data.cols() == 0) {
        block_descs.emplace_back();
        blk.row_offsets[k] = total_rows;
        blk.row_counts[k] = 0;
        continue;
      }
      if (desc_type == FeatureExtractorType::UNDEFINED) {
        desc_type = descriptors->type;
      } else {
        THROW_CHECK_EQ(descriptors->type, desc_type)
            << "Preemptive matching requires uniform descriptor types.";
      }
      Eigen::RowMajorMatrixXf mat = ExtractNormalizedCoarseDescriptors(
          *keypoints,
          *descriptors,
          static_cast<size_t>(options.num_coarse_features));
      if (mat.rows() > 0) {
        if (desc_dim == 0) {
          desc_dim = mat.cols();
        } else {
          THROW_CHECK_EQ(mat.cols(), desc_dim);
        }
      }
      blk.row_offsets[k] = total_rows;
      blk.row_counts[k] = static_cast<int>(mat.rows());
      total_rows += mat.rows();
      block_descs.push_back(std::move(mat));
    }

    if (total_rows > 0) {
      blk.mat.resize(total_rows, desc_dim);
      for (size_t k = 0; k < count; ++k) {
        if (block_descs[k].rows() > 0) {
          blk.mat.middleRows(blk.row_offsets[k], block_descs[k].rows()) =
              block_descs[k];
        }
      }
    }
  }

  if (desc_dim == 0) {
    if (saw_keypoints) {
      LOG(WARNING)
          << "Preemptive matching requires feature descriptors, but none "
             "were found; returning 0 pairs.";
    }
    blocks.clear();
  }
  return blocks;
}

// Computes compact upper-triangular coarse match counts across all image pairs.
std::vector<uint32_t> ComputeUpperTriangularCoarseVotes(
    const PreemptiveMatchingOptions& options,
    const std::vector<CoarseDescriptorBlock>& blocks,
    const size_t num_images,
    const std::function<bool()>& is_stopped,
    bool* cancelled) {
  const size_t num_blocks = blocks.size();
  std::vector<std::pair<size_t, size_t>> tile_pairs;
  tile_pairs.reserve(num_blocks * (num_blocks + 1) / 2);
  for (size_t bi = 0; bi < num_blocks; ++bi) {
    if (blocks[bi].mat.rows() == 0) {
      continue;
    }
    for (size_t bj = bi; bj < num_blocks; ++bj) {
      if (blocks[bj].mat.rows() == 0) {
        continue;
      }
      tile_pairs.emplace_back(bi, bj);
    }
  }

  THROW_CHECK_LE(num_images,
                 std::numeric_limits<size_t>::max() / (num_images - 1));
  const size_t num_total_pairs = (num_images * (num_images - 1)) / 2;
  std::vector<uint32_t> votes(num_total_pairs, 0);

  const float max_ratio_sq =
      static_cast<float>(options.max_ratio * options.max_ratio);
  const bool check_distance = options.max_distance < 2.0;
  const float min_dot = static_cast<float>(
      1.0 - 0.5 * options.max_distance * options.max_distance);
  const int num_threads = GetEffectiveNumThreads(options.num_threads);

  std::atomic<bool> abort_flag{false};
  std::mutex exception_mutex;
  std::exception_ptr worker_exception;

#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
  {
#ifdef _OPENMP
    // Prevent Eigen from spawning nested OpenMP teams inside each worker,
    // including when num_threads == 1.
    omp_set_num_threads(1);
#endif
    Eigen::RowMajorMatrixXf sim;
    CoarseMatchScratch scratch;

#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
    for (int64_t t = 0; t < static_cast<int64_t>(tile_pairs.size()); ++t) {
      if (abort_flag.load(std::memory_order_relaxed)) {
        continue;
      }
      if (is_stopped && is_stopped()) {
        abort_flag.store(true, std::memory_order_relaxed);
        continue;
      }

      try {
        const size_t bi = tile_pairs[static_cast<size_t>(t)].first;
        const size_t bj = tile_pairs[static_cast<size_t>(t)].second;
        const auto& blk_a = blocks[bi];
        const auto& blk_b = blocks[bj];

        sim.noalias() = blk_a.mat * blk_b.mat.transpose();

        const size_t count_a = blk_a.img_end - blk_a.img_begin;
        const size_t count_b = blk_b.img_end - blk_b.img_begin;
        for (size_t ka = 0; ka < count_a; ++ka) {
          const size_t i = blk_a.img_begin + ka;
          const int k_i = blk_a.row_counts[ka];
          if (k_i == 0) {
            continue;
          }
          const size_t kb_start = (bi == bj) ? (ka + 1) : 0;
          for (size_t kb = kb_start; kb < count_b; ++kb) {
            const size_t j = blk_b.img_begin + kb;
            const int k_j = blk_b.row_counts[kb];
            if (k_j == 0) {
              continue;
            }
            votes[UpperTriangularIndex(i, j, num_images)] =
                CountMutualCoarseMatches(sim,
                                         blk_a.row_offsets[ka],
                                         k_i,
                                         blk_b.row_offsets[kb],
                                         k_j,
                                         check_distance,
                                         min_dot,
                                         max_ratio_sq,
                                         &scratch);
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(exception_mutex);
        if (!worker_exception) {
          worker_exception = std::current_exception();
        }
        abort_flag.store(true, std::memory_order_relaxed);
      }
    }
  }

  if (worker_exception) {
    std::rethrow_exception(worker_exception);
  }
  if (abort_flag.load(std::memory_order_relaxed)) {
    *cancelled = true;
    return {};
  }
  return votes;
}

// Selects each image's top-ranked eligible neighbors from upper-triangular
// vote counts, returning sorted unique (image_id1, image_id2) pairs.
std::vector<std::pair<image_t, image_t>> SelectTopKPreemptivePairs(
    const PreemptiveMatchingOptions& options,
    const std::vector<image_t>& image_ids,
    const std::vector<uint32_t>& votes,
    const std::function<bool(image_t, image_t)>& image_pair_filter,
    const std::function<bool()>& is_stopped,
    bool* cancelled) {
  const size_t num_images = image_ids.size();
  std::vector<std::pair<image_t, image_t>> selected_pairs;
  selected_pairs.reserve(num_images *
                         static_cast<size_t>(options.max_num_neighbors));
  std::vector<std::pair<uint32_t, size_t>> candidates;
  candidates.reserve(num_images);

  for (size_t i = 0; i < num_images; ++i) {
    if (is_stopped && is_stopped()) {
      *cancelled = true;
      return {};
    }
    candidates.clear();
    const image_t id_i = image_ids[i];
    for (size_t j = 0; j < num_images; ++j) {
      if (j == i) {
        continue;
      }
      const size_t lo = std::min(i, j);
      const size_t hi = std::max(i, j);
      const uint32_t count = votes[UpperTriangularIndex(lo, hi, num_images)];
      if (count == 0) {
        continue;
      }
      if (image_pair_filter && !image_pair_filter(id_i, image_ids[j])) {
        continue;
      }
      candidates.emplace_back(count, j);
    }

    const size_t limit = std::min(
        candidates.size(), static_cast<size_t>(options.max_num_neighbors));
    std::partial_sort(candidates.begin(),
                      candidates.begin() + limit,
                      candidates.end(),
                      [](const std::pair<uint32_t, size_t>& a,
                         const std::pair<uint32_t, size_t>& b) {
                        if (a.first != b.first) {
                          return a.first > b.first;
                        }
                        return a.second < b.second;
                      });
    for (size_t rank = 0; rank < limit; ++rank) {
      const uint32_t count = candidates[rank].first;
      if (rank >= static_cast<size_t>(options.min_num_neighbors) &&
          count < static_cast<uint32_t>(options.min_num_matches)) {
        break;
      }
      const image_t id_j = image_ids[candidates[rank].second];
      selected_pairs.emplace_back(std::min(id_i, id_j), std::max(id_i, id_j));
    }
  }

  std::sort(selected_pairs.begin(), selected_pairs.end());
  selected_pairs.erase(
      std::unique(selected_pairs.begin(), selected_pairs.end()),
      selected_pairs.end());
  return selected_pairs;
}

}  // namespace

bool PreemptiveMatchingOptions::Check() const {
  CHECK_OPTION_GT(num_coarse_features, 0);
  CHECK_OPTION_GT(max_num_neighbors, 0);
  CHECK_OPTION_IN(min_num_neighbors, 0, max_num_neighbors);
  CHECK_OPTION_GE(min_num_matches, 0);
  CHECK_OPTION_GT(max_ratio, 0.0);
  CHECK_OPTION_LE(max_ratio, 1.0);
  CHECK_OPTION_GT(max_distance, 0.0);
  CHECK_OPTION_GT(block_size, 0);
  return true;
}

Eigen::RowMajorMatrixXf ExtractNormalizedCoarseDescriptors(
    const FeatureKeypoints& keypoints,
    const FeatureDescriptors& descriptors,
    const size_t max_num_features) {
  const size_t num_rows = static_cast<size_t>(descriptors.data.rows());
  if (num_rows == 0 || descriptors.data.cols() == 0) {
    return Eigen::RowMajorMatrixXf();
  }
  THROW_CHECK_EQ(keypoints.size(), num_rows);

  const size_t num_selected = std::min(num_rows, max_num_features);
  FeatureDescriptors selected_bytes;
  selected_bytes.type = descriptors.type;
  if (num_selected < num_rows) {
    std::vector<std::pair<float, size_t>> scales;
    scales.reserve(num_rows);
    for (size_t i = 0; i < num_rows; ++i) {
      const float scale = keypoints[i].ComputeScale();
      scales.emplace_back(
          std::isfinite(scale) ? scale
                               : -std::numeric_limits<float>::infinity(),
          i);
    }
    std::partial_sort(scales.begin(),
                      scales.begin() + num_selected,
                      scales.end(),
                      [](const std::pair<float, size_t>& a,
                         const std::pair<float, size_t>& b) {
                        if (a.first != b.first) {
                          return a.first > b.first;
                        }
                        return a.second < b.second;
                      });
    selected_bytes.data.resize(num_selected, descriptors.data.cols());
    for (size_t i = 0; i < num_selected; ++i) {
      selected_bytes.data.row(i) = descriptors.data.row(scales[i].second);
    }
  } else {
    selected_bytes.data = descriptors.data;
  }

  FeatureDescriptorsFloat float_desc = selected_bytes.ToFloat();
  Eigen::RowMajorMatrixXf& mat = float_desc.data;
  Eigen::Index valid_rows = 0;
  for (Eigen::Index r = 0; r < mat.rows(); ++r) {
    const float norm = mat.row(r).norm();
    if (!std::isfinite(norm) || norm <= 1e-12f) {
      continue;
    }
    if (valid_rows != r) {
      mat.row(valid_rows) = mat.row(r) / norm;
    } else {
      mat.row(valid_rows) /= norm;
    }
    ++valid_rows;
  }
  if (valid_rows == 0) {
    return Eigen::RowMajorMatrixXf();
  }
  mat.conservativeResize(valid_rows, mat.cols());
  return std::move(mat);
}

std::vector<std::pair<image_t, image_t>> SelectPreemptiveImagePairs(
    const PreemptiveMatchingOptions& options,
    const std::vector<image_t>& image_ids,
    const PreemptiveFeatureLoader& load_features,
    const std::function<bool(image_t, image_t)>& image_pair_filter,
    const std::function<bool()>& is_stopped) {
  THROW_CHECK(options.Check());
  THROW_CHECK(static_cast<bool>(load_features));

  const size_t num_images = image_ids.size();
  if (num_images <= 1) {
    return {};
  }

  Timer timer;
  timer.Start();

  bool cancelled = false;
  std::vector<CoarseDescriptorBlock> blocks = LoadCoarseDescriptorBlocks(
      options, image_ids, load_features, is_stopped, &cancelled);
  if (cancelled || blocks.empty()) {
    return {};
  }

  std::vector<uint32_t> votes = ComputeUpperTriangularCoarseVotes(
      options, blocks, num_images, is_stopped, &cancelled);
  blocks.clear();
  blocks.shrink_to_fit();
  if (cancelled) {
    return {};
  }

  std::vector<std::pair<image_t, image_t>> image_pairs =
      SelectTopKPreemptivePairs(
          options, image_ids, votes, image_pair_filter, is_stopped, &cancelled);
  if (cancelled) {
    return {};
  }

  const size_t total_pairs = (num_images * (num_images - 1)) / 2;
  LOG(INFO) << StringPrintf(
      "Selected %zu / %zu image pairs (%.1f%%) in %.3fs",
      image_pairs.size(),
      total_pairs,
      total_pairs > 0 ? 100.0 * image_pairs.size() / total_pairs : 0.0,
      timer.ElapsedSeconds());
  return image_pairs;
}

}  // namespace colmap
