// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/pairing.h"

#include "colmap/feature/utils.h"
#include "colmap/geometry/gps.h"
#include "colmap/retrieval/resources.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <vector>

#include <faiss/IndexFlat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace colmap {
namespace {

std::vector<std::pair<image_t, image_t>> ReadImagePairsText(
    const std::filesystem::path& path,
    const NodeHashMap<std::string, image_t>& image_name_to_image_id) {
  std::ifstream file(path);
  THROW_CHECK_FILE_OPEN(file, path);

  std::string line;
  std::vector<std::pair<image_t, image_t>> image_pairs;
  FlatHashSet<image_pair_t> image_pairs_set;
  while (std::getline(file, line)) {
    StringTrim(&line);

    if (line.empty() || line[0] == '#') {
      continue;
    }

    std::stringstream line_stream(line);

    std::string image_name1;
    std::string image_name2;

    std::getline(line_stream, image_name1, ' ');
    StringTrim(&image_name1);
    std::getline(line_stream, image_name2, ' ');
    StringTrim(&image_name2);

    if (image_name_to_image_id.count(image_name1) == 0) {
      LOG(ERROR) << "Image " << image_name1 << " does not exist.";
      continue;
    }
    if (image_name_to_image_id.count(image_name2) == 0) {
      LOG(ERROR) << "Image " << image_name2 << " does not exist.";
      continue;
    }

    const image_t image_id1 = image_name_to_image_id.at(image_name1);
    const image_t image_id2 = image_name_to_image_id.at(image_name2);
    const image_pair_t image_pair = ImagePairToPairId(image_id1, image_id2);
    const bool image_pair_exists = image_pairs_set.insert(image_pair).second;
    if (image_pair_exists) {
      image_pairs.emplace_back(image_id1, image_id2);
    }
  }
  return image_pairs;
}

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

// Extracts up to `max_num_features` largest-scale (coarsest) descriptors for
// one image, converts only the selected rows to float, L2-normalizes each row,
// and drops any zero-norm or non-finite rows. Equal scales preserve input
// order, and non-finite scales are ranked last.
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
      scales.emplace_back(std::isfinite(scale)
                              ? scale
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
    const PreemptivePairingOptions& options,
    const std::vector<image_t>& image_ids,
    FeatureMatcherCache& cache,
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
      const image_t image_id = image_ids[blk.img_begin + k];
      const auto keypoints = cache.GetKeypoints(image_id);
      const auto descriptors = cache.GetDescriptors(image_id);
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
            << "PreemptivePairGenerator requires uniform descriptor types.";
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
          << "PreemptivePairGenerator requires feature descriptors, but none "
             "were found in the database; returning 0 pairs.";
    }
    blocks.clear();
  }
  return blocks;
}

// Computes compact upper-triangular coarse match counts across all image pairs.
std::vector<uint32_t> ComputeUpperTriangularCoarseVotes(
    const PreemptivePairingOptions& options,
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
  const float min_dot = static_cast<float>(1.0 - 0.5 * options.max_distance *
                                                     options.max_distance);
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
    const PreemptivePairingOptions& options,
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

bool ExistingMatchedPairingOptions::Check() const {
  CHECK_OPTION_GT(batch_size, 1);
  return true;
}

bool ExhaustivePairingOptions::Check() const {
  CHECK_OPTION_GT(block_size, 1);
  return true;
}

bool PreemptivePairingOptions::Check() const {
  CHECK_OPTION_GT(num_coarse_features, 0);
  CHECK_OPTION_GT(max_num_neighbors, 0);
  CHECK_OPTION_IN(min_num_neighbors, 0, max_num_neighbors);
  CHECK_OPTION_GE(min_num_matches, 0);
  CHECK_OPTION_GT(max_ratio, 0.0);
  CHECK_OPTION_LE(max_ratio, 1.0);
  CHECK_OPTION_GT(max_distance, 0.0);
  CHECK_OPTION_GT(batch_size, 0);
  CHECK_OPTION_GT(block_size, 0);
  return true;
}

bool VocabTreePairingOptions::Check() const {
  CHECK_OPTION_GT(num_images, 0);
  CHECK_OPTION_GT(num_nearest_neighbors, 0);
  CHECK_OPTION_GT(num_checks, 0);
  return true;
}

bool SequentialPairingOptions::Check() const {
  CHECK_OPTION_GT(overlap, 0);
  CHECK_OPTION_GT(loop_detection_period, 0);
  CHECK_OPTION_GT(loop_detection_num_images, 0);
  CHECK_OPTION_GE(loop_detection_min_index_distance, 0);
  CHECK_OPTION_GT(loop_detection_num_nearest_neighbors, 0);
  CHECK_OPTION_GT(loop_detection_num_checks, 0);
  return true;
}

VocabTreePairingOptions SequentialPairingOptions::VocabTreeOptions() const {
  VocabTreePairingOptions options;
  options.num_images = loop_detection_num_images;
  options.num_nearest_neighbors = loop_detection_num_nearest_neighbors;
  options.num_checks = loop_detection_num_checks;
  options.num_images_after_verification =
      loop_detection_num_images_after_verification;
  options.max_num_features = loop_detection_max_num_features;
  options.vocab_tree_path = vocab_tree_path;
  options.num_threads = num_threads;
  return options;
}

bool SpatialPairingOptions::Check() const {
  CHECK_OPTION_GE(max_distance, 0.0);
  CHECK_OPTION_GT(max_num_neighbors, 0);
  CHECK_OPTION_IN(min_num_neighbors, 0, max_num_neighbors);
  CHECK_OPTION(max_distance > 0.0 || min_num_neighbors > 0);
  return true;
}

bool TransitivePairingOptions::Check() const {
  CHECK_OPTION_GT(batch_size, 0);
  CHECK_OPTION_GT(num_iterations, 0);
  return true;
}

bool ImportedPairingOptions::Check() const {
  CHECK_OPTION_GT(block_size, 0);
  return true;
}

bool FeaturePairsMatchingOptions::Check() const { return true; }

std::vector<std::pair<image_t, image_t>> PairGenerator::AllPairs() {
  std::vector<std::pair<image_t, image_t>> image_pairs;
  while (!this->HasFinished()) {
    std::vector<std::pair<image_t, image_t>> image_pairs_block = this->Next();
    image_pairs.insert(image_pairs.end(),
                       std::make_move_iterator(image_pairs_block.begin()),
                       std::make_move_iterator(image_pairs_block.end()));
  }
  return image_pairs;
}

ExhaustivePairGenerator::ExhaustivePairGenerator(
    const ExhaustivePairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options),
      image_ids_(THROW_CHECK_NOTNULL(cache)->GetImageIds()),
      block_size_(static_cast<size_t>(options_.block_size)),
      num_blocks_(static_cast<size_t>(
          std::ceil(static_cast<double>(image_ids_.size()) / block_size_))) {
  THROW_CHECK(options.Check());
  LOG(INFO) << "Generating exhaustive image pairs...";
  const size_t num_pairs_per_block = block_size_ * (block_size_ - 1) / 2;
  image_pairs_.reserve(num_pairs_per_block);
}

ExhaustivePairGenerator::ExhaustivePairGenerator(
    const ExhaustivePairingOptions& options,
    const std::shared_ptr<Database>& database)
    : ExhaustivePairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void ExhaustivePairGenerator::Reset() {
  start_idx1_ = 0;
  start_idx2_ = 0;
}

bool ExhaustivePairGenerator::HasFinished() const {
  return start_idx1_ >= image_ids_.size();
}

std::vector<std::pair<image_t, image_t>> ExhaustivePairGenerator::Next() {
  image_pairs_.clear();
  if (HasFinished()) {
    return image_pairs_;
  }

  const size_t end_idx1 =
      std::min(image_ids_.size(), start_idx1_ + block_size_) - 1;
  const size_t end_idx2 =
      std::min(image_ids_.size(), start_idx2_ + block_size_) - 1;

  LOG(INFO) << StringPrintf("Processing block [%d/%d, %d/%d]",
                            start_idx1_ / block_size_ + 1,
                            num_blocks_,
                            start_idx2_ / block_size_ + 1,
                            num_blocks_);

  for (size_t idx1 = start_idx1_; idx1 <= end_idx1; ++idx1) {
    for (size_t idx2 = start_idx2_; idx2 <= end_idx2; ++idx2) {
      const size_t block_id1 = idx1 % block_size_;
      const size_t block_id2 = idx2 % block_size_;
      if ((idx1 > idx2 && block_id1 <= block_id2) ||
          (idx1 < idx2 && block_id1 < block_id2)) {  // Avoid duplicate pairs
        image_pairs_.emplace_back(image_ids_[idx1], image_ids_[idx2]);
      }
    }
  }
  start_idx2_ += block_size_;
  if (start_idx2_ >= image_ids_.size()) {
    start_idx2_ = 0;
    start_idx1_ += block_size_;
  }
  return image_pairs_;
}

PreemptivePairGenerator::PreemptivePairGenerator(
    const PreemptivePairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache,
    std::function<bool(image_t, image_t)> image_pair_filter,
    std::function<bool()> is_stopped)
    : options_(options) {
  THROW_CHECK(options.Check());
  THROW_CHECK_NOTNULL(cache);
  LOG(INFO) << "Generating preemptive coarse-feature image pairs...";

  Timer timer;
  timer.Start();

  const std::vector<image_t> image_ids = cache->GetImageIds();
  const size_t num_images = image_ids.size();
  if (num_images <= 1) {
    return;
  }

  bool cancelled = false;
  std::vector<CoarseDescriptorBlock> blocks = LoadCoarseDescriptorBlocks(
      options_, image_ids, *cache, is_stopped, &cancelled);
  if (cancelled || blocks.empty()) {
    return;
  }

  std::vector<uint32_t> votes = ComputeUpperTriangularCoarseVotes(
      options_, blocks, num_images, is_stopped, &cancelled);
  blocks.clear();
  blocks.shrink_to_fit();
  if (cancelled) {
    return;
  }

  image_pairs_ = SelectTopKPreemptivePairs(
      options_, image_ids, votes, image_pair_filter, is_stopped, &cancelled);
  if (cancelled) {
    image_pairs_.clear();
    return;
  }

  const size_t total_pairs = (num_images * (num_images - 1)) / 2;
  LOG(INFO) << StringPrintf(
      "Selected %zu / %zu image pairs (%.1f%%) in %.3fs",
      image_pairs_.size(),
      total_pairs,
      total_pairs > 0 ? 100.0 * image_pairs_.size() / total_pairs : 0.0,
      timer.ElapsedSeconds());
}

PreemptivePairGenerator::PreemptivePairGenerator(
    const PreemptivePairingOptions& options,
    const std::shared_ptr<Database>& database,
    std::function<bool(image_t, image_t)> image_pair_filter,
    std::function<bool()> is_stopped)
    : PreemptivePairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(options.CacheSize(),
                                                THROW_CHECK_NOTNULL(database)),
          std::move(image_pair_filter),
          std::move(is_stopped)) {}

void PreemptivePairGenerator::Reset() { current_idx_ = 0; }

bool PreemptivePairGenerator::HasFinished() const {
  return current_idx_ >= image_pairs_.size();
}

std::vector<std::pair<image_t, image_t>> PreemptivePairGenerator::Next() {
  if (HasFinished()) {
    return {};
  }
  const size_t max_pairs = static_cast<size_t>(options_.batch_size);
  const size_t max_distinct_images = options_.CacheSize();
  FlatHashSet<image_t> batch_images;
  batch_images.reserve(max_distinct_images);

  size_t end_idx = current_idx_;
  while (end_idx < image_pairs_.size() &&
         (end_idx - current_idx_) < max_pairs) {
    const auto [id1, id2] = image_pairs_[end_idx];
    const size_t added =
        static_cast<size_t>(!batch_images.count(id1)) +
        static_cast<size_t>(id2 != id1 && !batch_images.count(id2));
    if (end_idx > current_idx_ &&
        batch_images.size() + added > max_distinct_images) {
      break;
    }
    batch_images.insert(id1);
    batch_images.insert(id2);
    ++end_idx;
  }

  std::vector<std::pair<image_t, image_t>> batch(
      image_pairs_.begin() + current_idx_, image_pairs_.begin() + end_idx);
  current_idx_ = end_idx;
  return batch;
}

VocabTreePairGenerator::VocabTreePairGenerator(
    const VocabTreePairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache,
    const std::vector<image_t>& query_image_ids,
    std::function<bool(image_t, image_t)> image_pair_filter)
    : options_(options),
      cache_(THROW_CHECK_NOTNULL(cache)),
      thread_pool_(options_.num_threads),
      queue_(options_.num_threads),
      image_pair_filter_(std::move(image_pair_filter)) {
  THROW_CHECK(options.Check());
  LOG(INFO) << "Generating image pairs with vocabulary tree...";

  const std::vector<image_t> all_image_ids = cache_->GetImageIds();
  if (query_image_ids.size() > 0) {
    query_image_ids_ = query_image_ids;
  } else if (options_.match_list_path == "") {
    query_image_ids_ = cache_->GetImageIds();
  } else {
    // Map image names to image identifiers.
    NodeHashMap<std::string, image_t> image_name_to_image_id;
    image_name_to_image_id.reserve(all_image_ids.size());
    for (const auto image_id : all_image_ids) {
      const auto& image = cache_->GetImage(image_id);
      image_name_to_image_id.emplace(image.Name(), image_id);
    }

    // Read the match list path.
    std::ifstream file(options_.match_list_path);
    THROW_CHECK_FILE_OPEN(file, options_.match_list_path);
    std::string line;
    while (std::getline(file, line)) {
      StringTrim(&line);

      if (line.empty() || line[0] == '#') {
        continue;
      }

      if (image_name_to_image_id.count(line) == 0) {
        LOG(ERROR) << "Image " << line << " does not exist.";
      } else {
        query_image_ids_.push_back(image_name_to_image_id.at(line));
      }
    }
  }

  IndexImages(all_image_ids);

  // Since we parallelize over the query images, there is no need to parallelize
  // the nearest neighbor search over the query descriptors.
  query_options_.num_threads = 1;
  query_options_.max_num_images = options_.num_images;
  query_options_.num_neighbors = options_.num_nearest_neighbors;
  query_options_.num_checks = options_.num_checks;
  query_options_.num_images_after_verification =
      options_.num_images_after_verification;
}

VocabTreePairGenerator::VocabTreePairGenerator(
    const VocabTreePairingOptions& options,
    const std::shared_ptr<Database>& database,
    const std::vector<image_t>& query_image_ids,
    std::function<bool(image_t, image_t)> image_pair_filter)
    : VocabTreePairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(options.CacheSize(),
                                                THROW_CHECK_NOTNULL(database)),
          query_image_ids,
          std::move(image_pair_filter)) {}

void VocabTreePairGenerator::Reset() {
  query_idx_ = 0;
  result_idx_ = 0;
}

bool VocabTreePairGenerator::HasFinished() const {
  return result_idx_ >= query_image_ids_.size();
}

std::vector<std::pair<image_t, image_t>> VocabTreePairGenerator::Next() {
  image_pairs_.clear();
  if (HasFinished()) {
    return {};
  }
  if (query_idx_ == 0) {
    // Initially, make all retrieval threads busy and continue with the
    // matching.
    const size_t init_num_tasks =
        std::min(query_image_ids_.size(), 2 * thread_pool_.NumThreads());
    for (; query_idx_ < init_num_tasks; ++query_idx_) {
      thread_pool_.AddTask(
          &VocabTreePairGenerator::Query, this, query_image_ids_[query_idx_]);
    }
  }

  LOG(INFO) << StringPrintf(
      "Processing image [%d/%d]", result_idx_ + 1, query_image_ids_.size());

  // Push the next image to the retrieval queue.
  if (query_idx_ < query_image_ids_.size()) {
    thread_pool_.AddTask(
        &VocabTreePairGenerator::Query, this, query_image_ids_[query_idx_++]);
  }

  // Pop the next results from the retrieval queue.
  auto retrieval = queue_.Pop();
  THROW_CHECK(retrieval.IsValid());

  const auto& image_id = retrieval.Data().image_id;
  const auto& image_scores = retrieval.Data().image_scores;

  // Compose the image pairs from the scores.
  image_pairs_.reserve(image_scores.size());
  for (const auto& image_score : image_scores) {
    image_pairs_.emplace_back(image_id, image_score.image_id);
  }
  ++result_idx_;
  return image_pairs_;
}

void VocabTreePairGenerator::IndexImages(
    const std::vector<image_t>& image_ids) {
  retrieval::VisualIndex::IndexOptions index_options;
  // We only assign each feature to a single visual word in the indexing phase.
  // During the query phase, we check for overlap in possibly multiple nearest
  // neighbor visual words. We could do it symmetrically but experiments showed
  // only marginal improvements that do not justify the memory/compute increase.
  index_options.num_neighbors = 1;
  index_options.num_checks = options_.num_checks;
  index_options.num_threads = options_.num_threads;

  for (size_t i = 0; i < image_ids.size(); ++i) {
    Timer timer;
    timer.Start();
    LOG(INFO) << StringPrintf(
        "Indexing image [%d/%d]", i + 1, image_ids.size());
    auto keypoints = *cache_->GetKeypoints(image_ids[i]);
    auto descriptors = *cache_->GetDescriptors(image_ids[i]);
    if (visual_index_ == nullptr) {
      visual_index_ = retrieval::VisualIndex::Read(
          options_.vocab_tree_path.empty()
              ? GetVocabTreeUriForFeatureType(descriptors.type)
              : options_.vocab_tree_path);
    }
    if (options_.max_num_features > 0 &&
        descriptors.data.rows() > options_.max_num_features) {
      ExtractTopScaleFeatures(
          &keypoints, &descriptors, options_.max_num_features);
    }
    visual_index_->Add(
        index_options, image_ids[i], keypoints, descriptors.ToFloat());
    LOG(INFO) << StringPrintf(" in %.3fs", timer.ElapsedSeconds());
  }

  // Compute the TF-IDF weights, etc.
  visual_index_->Prepare();
}

void VocabTreePairGenerator::Query(const image_t image_id) {
  Retrieval retrieval;
  retrieval.image_id = image_id;

  // Each query must push exactly one result, because the consuming Next() pops
  // exactly one result per query. If a query fails (e.g., due to corrupt
  // features or an out-of-memory error during spatial verification), we still
  // push an empty result and skip retrieval for this image. Otherwise, the
  // consumer would block indefinitely waiting for a result that never arrives.
  try {
    auto keypoints = *cache_->GetKeypoints(image_id);
    auto descriptors = *cache_->GetDescriptors(image_id);
    if (options_.max_num_features > 0 &&
        descriptors.data.rows() > options_.max_num_features) {
      ExtractTopScaleFeatures(
          &keypoints, &descriptors, options_.max_num_features);
    }

    auto query_options = query_options_;
    if (image_pair_filter_) {
      query_options.image_id_filter = [this, image_id](const int candidate_id) {
        return image_pair_filter_(image_id, candidate_id);
      };
    }
    visual_index_->Query(query_options,
                         keypoints,
                         descriptors.ToFloat(),
                         &retrieval.image_scores);
  } catch (const std::exception& error) {
    LOG(ERROR) << "Failed to query image " << image_id
               << " against vocabulary tree, skipping: " << error.what();
    retrieval.image_scores.clear();
  }

  THROW_CHECK(queue_.Push(std::move(retrieval)));
}

SequentialPairGenerator::SequentialPairGenerator(
    const SequentialPairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options), cache_(THROW_CHECK_NOTNULL(cache)) {
  THROW_CHECK(options.Check());
  LOG(INFO) << "Generating sequential image pairs...";
  image_ids_ = GetOrderedImageIds();
  image_pairs_.reserve(options_.overlap);

  if (options_.loop_detection) {
    image_id_to_idx_.reserve(image_ids_.size());
    for (size_t i = 0; i < image_ids_.size(); ++i) {
      image_id_to_idx_.emplace(image_ids_[i], i);
    }
    std::vector<image_t> query_image_ids;
    for (size_t i = 0; i < image_ids_.size();
         i += options_.loop_detection_period) {
      query_image_ids.push_back(image_ids_[i]);
    }
    vocab_tree_pair_generator_ = std::make_unique<VocabTreePairGenerator>(
        options_.VocabTreeOptions(),
        cache_,
        query_image_ids,
        [this](const image_t image_id1, const image_t image_id2) {
          return IsValidLoopDetectionPair(image_id1, image_id2);
        });
  }

  if (options_.expand_rig_images) {
    const std::vector<frame_t> frame_ids = cache_->GetFrameIds();
    frame_to_image_ids_.reserve(frame_ids.size());
    image_to_frame_id_.reserve(image_ids_.size());
    for (const frame_t frame_id : frame_ids) {
      const Frame& frame = cache_->GetFrame(frame_id);
      auto& frame_image_ids = frame_to_image_ids_[frame_id];
      for (const data_t& data_id : frame.ImageIds()) {
        frame_image_ids.push_back(data_id.id);
        image_to_frame_id_[data_id.id] = frame_id;
      }
    }
  }
}

SequentialPairGenerator::SequentialPairGenerator(
    const SequentialPairingOptions& options,
    const std::shared_ptr<Database>& database)
    : SequentialPairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void SequentialPairGenerator::Reset() {
  image_idx_ = 0;
  if (vocab_tree_pair_generator_) {
    vocab_tree_pair_generator_->Reset();
  }
}

bool SequentialPairGenerator::HasFinished() const {
  return image_idx_ >= image_ids_.size() &&
         (vocab_tree_pair_generator_ ? vocab_tree_pair_generator_->HasFinished()
                                     : true);
}

void SequentialPairGenerator::MaybeExpandRigImages(image_t image_id1,
                                                   image_t image_id2) {
  if (!options_.expand_rig_images) {
    return;
  }
  const auto frame_id2_it = image_to_frame_id_.find(image_id2);
  if (frame_id2_it != image_to_frame_id_.end()) {
    // Pair with all images in second frame.
    for (const image_t frame_image_id2 :
         frame_to_image_ids_.at(frame_id2_it->second)) {
      if (image_id1 != frame_image_id2 && image_id2 != frame_image_id2) {
        image_pairs_.emplace_back(image_id1, frame_image_id2);
      }
    }
  }
}

bool SequentialPairGenerator::IsValidSequentialNeighbor(
    image_t image_id1, image_t image_id2) const {
  if (!options_.expand_rig_images) {
    return true;
  }

  const auto frame_id1_it = image_to_frame_id_.find(image_id1);
  const auto frame_id2_it = image_to_frame_id_.find(image_id2);
  if (frame_id1_it == image_to_frame_id_.end() ||
      frame_id2_it == image_to_frame_id_.end()) {
    return true;
  }

  const frame_t frame_id1 = frame_id1_it->second;
  const frame_t frame_id2 = frame_id2_it->second;
  if (frame_to_image_ids_.at(frame_id1).size() == 1 &&
      frame_to_image_ids_.at(frame_id2).size() == 1) {
    return true;
  }

  // Rig images are sorted by their sensor-prefixed names. Crossing from the
  // end of one sensor's sequence to the beginning of the next would create
  // a false temporal neighbor. Same-frame sensor pairs are added in Next(),
  // and temporal pairs are expanded to the other sensors by
  // MaybeExpandRigImages().
  return cache_->GetImage(image_id1).CameraId() ==
         cache_->GetImage(image_id2).CameraId();
}

bool SequentialPairGenerator::IsValidLoopDetectionPair(
    const image_t image_id1, const image_t image_id2) const {
  const size_t image_idx1 = image_id_to_idx_.at(image_id1);
  const size_t image_idx2 = image_id_to_idx_.at(image_id2);
  const size_t image_idx_distance = image_idx1 > image_idx2
                                        ? image_idx1 - image_idx2
                                        : image_idx2 - image_idx1;
  return image_idx_distance >=
         static_cast<size_t>(options_.loop_detection_min_index_distance);
}

std::vector<std::pair<image_t, image_t>> SequentialPairGenerator::Next() {
  image_pairs_.clear();
  if (image_idx_ >= image_ids_.size()) {
    if (vocab_tree_pair_generator_) {
      return vocab_tree_pair_generator_->Next();
    }
    return image_pairs_;
  }
  LOG(INFO) << StringPrintf(
      "Processing image [%d/%d]", image_idx_ + 1, image_ids_.size());

  const auto image_id1 = image_ids_.at(image_idx_);

  // If image is part of a rig, then pair the other images in the same frame.
  if (options_.expand_rig_images) {
    if (const auto frame_id1_it = image_to_frame_id_.find(image_id1);
        frame_id1_it != image_to_frame_id_.end()) {
      for (const image_t frame_image_id2 :
           frame_to_image_ids_.at(frame_id1_it->second)) {
        if (image_id1 != frame_image_id2) {
          image_pairs_.emplace_back(image_id1, frame_image_id2);
        }
      }
    }
  }

  for (int i = 0; i < options_.overlap; ++i) {
    if (options_.quadratic_overlap) {
      const size_t image_idx_2_quadratic = image_idx_ + (1ull << i);
      if (image_idx_2_quadratic < image_ids_.size()) {
        const image_t image_id2 = image_ids_.at(image_idx_2_quadratic);
        if (!IsValidSequentialNeighbor(image_id1, image_id2)) {
          continue;
        }
        image_pairs_.emplace_back(image_id1, image_id2);
        MaybeExpandRigImages(image_id1, image_id2);
      } else {
        break;
      }
    } else {
      const size_t image_idx_2 = image_idx_ + i + 1;
      if (image_idx_2 < image_ids_.size()) {
        const image_t image_id2 = image_ids_.at(image_idx_2);
        if (!IsValidSequentialNeighbor(image_id1, image_id2)) {
          continue;
        }
        image_pairs_.emplace_back(image_id1, image_id2);
        MaybeExpandRigImages(image_id1, image_id2);
      } else {
        break;
      }
    }
  }
  ++image_idx_;
  return image_pairs_;
}

std::vector<image_t> SequentialPairGenerator::GetOrderedImageIds() const {
  const std::vector<image_t> image_ids = cache_->GetImageIds();

  std::vector<Image> ordered_images;
  ordered_images.reserve(image_ids.size());
  for (const auto image_id : image_ids) {
    ordered_images.push_back(cache_->GetImage(image_id));
  }

  std::sort(ordered_images.begin(),
            ordered_images.end(),
            [](const Image& image1, const Image& image2) {
              return image1.Name() < image2.Name();
            });

  std::vector<image_t> ordered_image_ids;
  ordered_image_ids.reserve(image_ids.size());
  for (const auto& image : ordered_images) {
    ordered_image_ids.push_back(image.ImageId());
  }

  return ordered_image_ids;
}

SpatialPairGenerator::SpatialPairGenerator(
    const SpatialPairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options), image_ids_(THROW_CHECK_NOTNULL(cache)->GetImageIds()) {
  LOG(INFO) << "Generating spatial image pairs...";
  THROW_CHECK(options.Check());

  Timer timer;
  timer.Start();
  LOG(INFO) << "Indexing images...";

  Eigen::RowMajorMatrixXf position_matrix = ReadPositionPriorData(*cache);
  const int num_positions = position_idxs_.size();

  LOG(INFO) << StringPrintf(" in %.3fs", timer.ElapsedSeconds());
  if (num_positions == 0) {
    LOG(INFO) << "=> No images with location data.";
    return;
  }
  if (num_positions <= options_.min_num_neighbors) {
    LOG(WARNING) << StringPrintf(
        "min_num_neighbors (%d) exceeds number of images with location data "
        "(%zu), this may limit the number of matched pairs.",
        options_.min_num_neighbors,
        num_positions);
  }

  timer.Restart();
  LOG(INFO) << "Building search index...";

  faiss::IndexFlatL2 search_index(/*d=*/3);
  search_index.add(position_matrix.rows(), position_matrix.data());

  LOG(INFO) << StringPrintf(" in %.3fs", timer.ElapsedSeconds());

  timer.Restart();
  LOG(INFO) << "Searching for nearest neighbors...";

  knn_ = std::min(options_.max_num_neighbors + 1, num_positions);
  image_pairs_.reserve(knn_);

  index_matrix_.resize(num_positions, knn_);
  distance_squared_matrix_.resize(num_positions, knn_);

#ifdef _OPENMP
  omp_set_num_threads(GetEffectiveNumThreads(options_.num_threads));
#endif

  search_index.search(position_matrix.rows(),
                      position_matrix.data(),
                      knn_,
                      distance_squared_matrix_.data(),
                      index_matrix_.data());

  LOG(INFO) << StringPrintf(" in %.3fs", timer.ElapsedSeconds());
}

SpatialPairGenerator::SpatialPairGenerator(
    const SpatialPairingOptions& options,
    const std::shared_ptr<Database>& database)
    : SpatialPairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void SpatialPairGenerator::Reset() { current_idx_ = 0; }

bool SpatialPairGenerator::HasFinished() const {
  return current_idx_ >= position_idxs_.size();
}

std::vector<std::pair<image_t, image_t>> SpatialPairGenerator::Next() {
  image_pairs_.clear();
  if (HasFinished()) {
    return image_pairs_;
  }

  LOG(INFO) << StringPrintf(
      "Processing image [%d/%d]", current_idx_ + 1, position_idxs_.size());
  const float max_distance_squared =
      static_cast<float>(options_.max_distance * options_.max_distance);
  for (int j = 0; j < knn_; ++j) {
    // Check if query equals result.
    if (index_matrix_(current_idx_, j) == static_cast<int>(current_idx_)) {
      continue;
    }

    // Since the nearest neighbors are sorted by distance, we can break
    // once the distance is too large and enough neighbors are collected.
    if (distance_squared_matrix_(current_idx_, j) > max_distance_squared &&
        j > options_.min_num_neighbors) {
      break;
    }

    const image_t image_id = image_ids_.at(position_idxs_[current_idx_]);
    const size_t nn_idx = position_idxs_.at(index_matrix_(current_idx_, j));
    const image_t nn_image_id = image_ids_.at(nn_idx);
    image_pairs_.emplace_back(image_id, nn_image_id);
  }
  ++current_idx_;
  return image_pairs_;
}

Eigen::RowMajorMatrixXf SpatialPairGenerator::ReadPositionPriorData(
    FeatureMatcherCache& cache) {
  GPSTransform gps_transform;
  std::vector<Eigen::Vector3d> ells(1);

  Eigen::RowMajorMatrixXd position_matrix(image_ids_.size(), 3);
  position_idxs_.clear();
  position_idxs_.reserve(image_ids_.size());

  for (size_t i = 0; i < image_ids_.size(); ++i) {
    const PosePrior* pose_prior = cache.FindImagePosePriorOrNull(image_ids_[i]);
    if (pose_prior == nullptr) {
      continue;
    }

    if ((!options_.ignore_z && !pose_prior->HasPosition()) ||
        (options_.ignore_z && !pose_prior->position.head<2>().allFinite())) {
      continue;
    }

    const size_t position_idx = position_idxs_.size();
    position_idxs_.push_back(i);

    switch (pose_prior->coordinate_system) {
      case PosePrior::CoordinateSystem::WGS84: {
        ells[0](0) = pose_prior->position(0);
        ells[0](1) = pose_prior->position(1);
        ells[0](2) = options_.ignore_z ? 0 : pose_prior->position(2);

        const std::vector<Eigen::Vector3d> xyzs =
            gps_transform.EllipsoidToECEF(ells);
        position_matrix(position_idx, 0) = xyzs[0](0);
        position_matrix(position_idx, 1) = xyzs[0](1);
        position_matrix(position_idx, 2) = xyzs[0](2);
      } break;
      case PosePrior::CoordinateSystem::UNDEFINED:
      default:
        LOG(WARNING) << "Unknown coordinate system for image " << image_ids_[i]
                     << ", assuming cartesian.";
      case PosePrior::CoordinateSystem::CARTESIAN:
        position_matrix(position_idx, 0) = pose_prior->position(0);
        position_matrix(position_idx, 1) = pose_prior->position(1);
        position_matrix(position_idx, 2) =
            options_.ignore_z ? 0 : pose_prior->position(2);
    }
  }

  // Trim unused rows for images without a valid position before calculating
  // the mean coordinate below.
  const size_t num_populated_rows = position_idxs_.size();
  position_matrix.conservativeResize(num_populated_rows, Eigen::NoChange);

  // Subtract the mean coordinate before casting to float for better numerical
  // precision when dealing with large coordinates (e.g. GPS). This is
  // particularly important for projected Cartesian coordinate systems, which
  // can contain very large values in metres. For even better precision, we
  // could also rescale the coordinates.
  const Eigen::RowVector3d mean_position = position_matrix.colwise().mean();

  Eigen::IOFormat vec_fmt(Eigen::FullPrecision, Eigen::DontAlignCols, ", ");
  VLOG(1) << "Internally offsetting image pose priors by mean coordinate "
          << mean_position.format(vec_fmt) << " prior to spatial matching.";

  position_matrix.rowwise() -= mean_position;

  return position_matrix.cast<float>();
}

TransitivePairGenerator::TransitivePairGenerator(
    const TransitivePairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options), cache_(cache) {
  THROW_CHECK(options.Check());
}

TransitivePairGenerator::TransitivePairGenerator(
    const TransitivePairingOptions& options,
    const std::shared_ptr<Database>& database)
    : TransitivePairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void TransitivePairGenerator::Reset() {
  current_iteration_ = 0;
  current_batch_idx_ = 0;
  image_pairs_.clear();
  image_pair_ids_.clear();
}

bool TransitivePairGenerator::HasFinished() const {
  return current_iteration_ >= options_.num_iterations && image_pairs_.empty();
}

std::vector<std::pair<image_t, image_t>> TransitivePairGenerator::Next() {
  if (!image_pairs_.empty()) {
    current_batch_idx_++;
    std::vector<std::pair<image_t, image_t>> batch;
    while (!image_pairs_.empty() &&
           static_cast<int>(batch.size()) < options_.batch_size) {
      batch.push_back(image_pairs_.back());
      image_pairs_.pop_back();
    }
    LOG(INFO) << StringPrintf(
        "Processing batch [%d/%d]", current_batch_idx_, current_num_batches_);
    return batch;
  }

  if (current_iteration_ >= options_.num_iterations) {
    return {};
  }

  current_batch_idx_ = 0;
  current_num_batches_ = 0;
  current_iteration_++;

  LOG(INFO) << StringPrintf(
      "Iteration [%d/%d]", current_iteration_, options_.num_iterations);

  std::vector<std::pair<image_pair_t, int>> existing_pair_ids_and_num_inliers;
  cache_->AccessDatabase(
      [&existing_pair_ids_and_num_inliers](Database& database) {
        existing_pair_ids_and_num_inliers =
            database.ReadTwoViewGeometryNumInliers();
      });

  std::map<image_t, std::vector<image_t>> adjacency;
  for (const auto& [pair_id, _] : existing_pair_ids_and_num_inliers) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    adjacency[image_id1].push_back(image_id2);
    adjacency[image_id2].push_back(image_id1);
    image_pair_ids_.insert(pair_id);
  }

  for (const auto& image : adjacency) {
    const auto image_id1 = image.first;
    for (const auto& image_id2 : image.second) {
      const auto it = adjacency.find(image_id2);
      if (it == adjacency.end()) {
        continue;
      }
      for (const auto& image_id3 : it->second) {
        if (image_id1 == image_id3) {
          continue;
        }
        const auto image_pair_id = ImagePairToPairId(image_id1, image_id3);
        if (image_pair_ids_.count(image_pair_id) != 0) {
          continue;
        }
        image_pairs_.emplace_back(std::minmax(image_id1, image_id3));
        image_pair_ids_.insert(image_pair_id);
      }
    }
  }

  current_num_batches_ =
      std::ceil(static_cast<double>(image_pairs_.size()) / options_.batch_size);

  return Next();
}

ImportedPairGenerator::ImportedPairGenerator(
    const ImportedPairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options) {
  THROW_CHECK(options.Check());

  LOG(INFO) << "Importing image pairs...";
  const std::vector<image_t> image_ids = cache->GetImageIds();
  NodeHashMap<std::string, image_t> image_name_to_image_id;
  image_name_to_image_id.reserve(image_ids.size());
  for (const auto image_id : image_ids) {
    const auto& image = cache->GetImage(image_id);
    image_name_to_image_id.emplace(image.Name(), image_id);
  }
  image_pairs_ =
      ReadImagePairsText(options_.match_list_path, image_name_to_image_id);
  block_image_pairs_.reserve(options_.block_size);
}

ImportedPairGenerator::ImportedPairGenerator(
    const ImportedPairingOptions& options,
    const std::shared_ptr<Database>& database)
    : ImportedPairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void ImportedPairGenerator::Reset() { pair_idx_ = 0; }

bool ImportedPairGenerator::HasFinished() const {
  return pair_idx_ >= image_pairs_.size();
}

std::vector<std::pair<image_t, image_t>> ImportedPairGenerator::Next() {
  block_image_pairs_.clear();
  if (HasFinished()) {
    return block_image_pairs_;
  }

  LOG(INFO) << StringPrintf("Processing block [%d/%d]",
                            pair_idx_ / options_.block_size + 1,
                            image_pairs_.size() / options_.block_size + 1);

  const size_t block_end =
      std::min(pair_idx_ + options_.block_size, image_pairs_.size());
  for (size_t j = pair_idx_; j < block_end; ++j) {
    block_image_pairs_.push_back(image_pairs_[j]);
  }
  pair_idx_ += options_.block_size;
  return block_image_pairs_;
}

ExistingMatchedPairGenerator::ExistingMatchedPairGenerator(
    const ExistingMatchedPairingOptions& options,
    const std::shared_ptr<FeatureMatcherCache>& cache)
    : options_(options) {
  THROW_CHECK(options.Check());
  LOG(INFO) << "Generating existing image pairs...";
  cache->AccessDatabase([this](Database& database) {
    auto num_matches = database.ReadNumMatches();
    image_pairs_.reserve(num_matches.size());
    for (const auto& [pair_id, _] : num_matches) {
      image_pairs_.emplace_back(PairIdToImagePair(pair_id));
    }
  });
  num_batches_ =
      std::ceil(static_cast<double>(image_pairs_.size()) / options_.batch_size);
}

ExistingMatchedPairGenerator::ExistingMatchedPairGenerator(
    const ExistingMatchedPairingOptions& options,
    const std::shared_ptr<Database>& database)
    : ExistingMatchedPairGenerator(
          options,
          std::make_shared<FeatureMatcherCache>(
              options.CacheSize(), THROW_CHECK_NOTNULL(database))) {}

void ExistingMatchedPairGenerator::Reset() { start_idx_ = 0; }

bool ExistingMatchedPairGenerator::HasFinished() const {
  return start_idx_ >= image_pairs_.size();
}

std::vector<std::pair<image_t, image_t>> ExistingMatchedPairGenerator::Next() {
  if (HasFinished()) {
    return {};
  }

  const size_t end_idx =
      std::min(start_idx_ + options_.batch_size, image_pairs_.size());

  std::vector<std::pair<image_t, image_t>> batch;
  batch.reserve(end_idx - start_idx_);
  for (size_t idx = start_idx_; idx < end_idx; ++idx) {
    batch.emplace_back(image_pairs_[idx]);
  }

  LOG(INFO) << StringPrintf("Processing batch [%d/%d]",
                            start_idx_ / options_.batch_size + 1,
                            num_batches_);

  start_idx_ = end_idx;

  return batch;
}

}  // namespace colmap
