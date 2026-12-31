// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/controllers/matcher_cache.h"
#include "colmap/retrieval/visual_index.h"
#include "colmap/scene/database.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/threading.h"
#include "colmap/util/types.h"

#include <filesystem>
#include <functional>

namespace colmap {

struct ExhaustivePairingOptions {
  // Block size, i.e. number of images to simultaneously load into memory.
  int block_size = 50;

  bool Check() const;

  // Each block matches two sets of images with size block_size. To hold all
  // images in the block, the cache thus needs to hold 2 * block_size.
  inline size_t CacheSize() const { return 2 * block_size; }
};

struct PreemptivePairingOptions {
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

  // Number of selected image pairs emitted per Next() batch.
  int batch_size = 500;

  // Number of images per GEMM tile during all-pairs coarse similarity voting.
  int block_size = 8;

  // Number of threads for coarse similarity voting (-1 for all available).
  int num_threads = -1;

  bool Check() const;

  inline size_t CacheSize() const {
    return std::max<size_t>(5 * static_cast<size_t>(max_num_neighbors), 100);
  }
};

struct VocabTreePairingOptions {
  // Number of images to retrieve for each query image.
  int num_images = 100;

  // Number of nearest neighbors to retrieve per query feature.
  int num_nearest_neighbors = 5;

  // Number of nearest-neighbor checks to use in retrieval.
  int num_checks = 64;

  // How many images to return after spatial verification. Set to 0 to turn off
  // spatial verification.
  int num_images_after_verification = 0;

  // The maximum number of features to use for indexing an image. If an
  // image has more features, only the largest-scale features will be indexed.
  int max_num_features = -1;

  // Path to the vocabulary tree.
  std::filesystem::path vocab_tree_path;

  // Optional path to file with specific image names to match.
  std::filesystem::path match_list_path = "";

  // Number of threads for indexing and retrieval.
  int num_threads = -1;

  bool Check() const;

  inline size_t CacheSize() const { return 5 * num_images; }
};

struct SequentialPairingOptions {
  // Number of overlapping image pairs.
  int overlap = 10;

  // Whether to match images against their quadratic neighbors.
  bool quadratic_overlap = true;

  // Whether to match an image against all images within the same rig frame
  // and all images in neighboring rig frames. Note that this assumes that
  // images are appropriate named according to the following scheme:
  //
  //    rig1/
  //      camera1/
  //        image0001.jpg
  //        image0002.jpg
  //        image0003.jpg
  //        ...
  //      camera2/
  //        image0001.jpg
  //        image0002.jpg
  //        image0003.jpg
  //        ...
  //      camera3/
  //        image0001.jpg
  //        image0002.jpg
  //        image0003.jpg
  //        ...
  //      ...
  //
  // where, for overlap=1, rig1/camera1/image0001.jpg will be matched against:
  //
  //    rig1/camera2/image0001.jpg  # same frame
  //    rig1/camera3/image0001.jpg  # same frame
  //    rig1/camera1/image0002.jpg  # neighboring frame
  //    rig1/camera2/image0002.jpg  # neighboring frame
  //    rig1/camera3/image0002.jpg  # neighboring frame
  //
  // If no rigs/frames are configured in the database, this option is ignored.
  bool expand_rig_images = true;

  // Whether to enable vocabulary tree based loop detection.
  bool loop_detection = false;

  // The frequency at which loop detection is triggered, in number of images.
  int loop_detection_period = 10;

  // The number of images to retrieve in loop detection. This number should
  // be significantly larger than the sequential matching overlap.
  int loop_detection_num_images = 50;

  // The minimum image index distance between a loop detection query and a
  // retrieved image. The index is determined by the sequential image order.
  // Set to 0 to disable this restriction.
  int loop_detection_min_index_distance = 0;

  // Number of nearest neighbors to retrieve per query feature.
  int loop_detection_num_nearest_neighbors = 1;

  // Number of nearest-neighbor checks to use in retrieval.
  int loop_detection_num_checks = 64;

  // How many images to return after spatial verification. Set to 0 to turn off
  // spatial verification.
  int loop_detection_num_images_after_verification = 0;

  // The maximum number of features to use for indexing an image. If an
  // image has more features, only the largest-scale features will be indexed.
  int loop_detection_max_num_features = -1;

  // Number of threads for loop detection indexing and retrieval.
  int num_threads = -1;

  // Path to the vocabulary tree.
  std::filesystem::path vocab_tree_path;

  bool Check() const;

  VocabTreePairingOptions VocabTreeOptions() const;

  inline size_t CacheSize() const {
    return std::max(5 * loop_detection_num_images, 5 * overlap);
  }
};

struct SpatialPairingOptions {
  // Whether to ignore the Z-component of the location prior.
  bool ignore_z = true;

  // The maximum number of nearest neighbors to match.
  int max_num_neighbors = 50;

  // The minimum number of nearest neighbors to match. Neighbors include those
  // within max_distance or to satisfy min_num_neighbors.
  int min_num_neighbors = 0;

  // The maximum distance between the query and nearest neighbor. For GPS
  // coordinates the unit is Euclidean distance in meters.
  double max_distance = 100;

  // Number of threads for indexing and retrieval.
  int num_threads = -1;

  bool Check() const;

  inline size_t CacheSize() const { return 5 * max_num_neighbors; }
};

struct TransitivePairingOptions {
  // The maximum number of image pairs to process in one batch.
  int batch_size = 1000;

  // The number of transitive closure iterations.
  int num_iterations = 3;

  bool Check() const;

  inline size_t CacheSize() const { return 2 * batch_size; }
};

struct ImportedPairingOptions {
  // Number of image pairs to match in one batch.
  int block_size = 1225;

  // Path to the file with the matches.
  std::filesystem::path match_list_path = "";

  bool Check() const;

  inline size_t CacheSize() const { return block_size; }
};

struct FeaturePairsMatchingOptions {
  // Whether to geometrically verify the given matches.
  bool verify_matches = true;

  // Path to the file with the matches.
  std::filesystem::path match_list_path = "";

  bool Check() const;
};

struct ExistingMatchedPairingOptions {
  // The number of image pairs to match in one batch.
  int batch_size = 1000;

  bool Check() const;

  inline size_t CacheSize() const {
    return std::max<size_t>(10, static_cast<size_t>(2 * std::sqrt(batch_size)));
  }
};

class PairGenerator {
 public:
  virtual ~PairGenerator() = default;

  virtual void Reset() = 0;

  virtual bool HasFinished() const = 0;

  virtual std::vector<std::pair<image_t, image_t>> Next() = 0;

  std::vector<std::pair<image_t, image_t>> AllPairs();
};

class ExhaustivePairGenerator : public PairGenerator {
 public:
  using PairingOptions = ExhaustivePairingOptions;

  ExhaustivePairGenerator(const ExhaustivePairingOptions& options,
                          const std::shared_ptr<FeatureMatcherCache>& cache);

  ExhaustivePairGenerator(const ExhaustivePairingOptions& options,
                          const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  const ExhaustivePairingOptions options_;
  const std::vector<image_t> image_ids_;
  const size_t block_size_;
  const size_t num_blocks_;
  size_t start_idx1_ = 0;
  size_t start_idx2_ = 0;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
};

// Selects candidate image pairs by matching only the coarsest (largest-scale)
// features across all image pairs using tiled matrix multiplication, mutual
// cross-checking, and Lowe's ratio test, then keeping each image's top-ranked
// neighbors (symmetrized). Requires stored descriptors in the database (works
// with any descriptor type without an external vocabulary tree).
//
// Based on preemptive feature matching from:
//   Changchang Wu, "Towards Linear-Time Incremental Structure from Motion",
//   International Conference on 3D Vision (3DV), 2013.
class PreemptivePairGenerator : public PairGenerator {
 public:
  using PairingOptions = PreemptivePairingOptions;

  PreemptivePairGenerator(
      const PreemptivePairingOptions& options,
      const std::shared_ptr<FeatureMatcherCache>& cache,
      std::function<bool(image_t, image_t)> image_pair_filter = {},
      std::function<bool()> is_stopped = {});

  PreemptivePairGenerator(
      const PreemptivePairingOptions& options,
      const std::shared_ptr<Database>& database,
      std::function<bool(image_t, image_t)> image_pair_filter = {},
      std::function<bool()> is_stopped = {});

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  const PreemptivePairingOptions options_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  size_t current_idx_ = 0;
};

class VocabTreePairGenerator : public PairGenerator {
 public:
  using PairingOptions = VocabTreePairingOptions;

  VocabTreePairGenerator(
      const VocabTreePairingOptions& options,
      const std::shared_ptr<FeatureMatcherCache>& cache,
      const std::vector<image_t>& query_image_ids = {},
      std::function<bool(image_t, image_t)> image_pair_filter = {});

  VocabTreePairGenerator(
      const VocabTreePairingOptions& options,
      const std::shared_ptr<Database>& database,
      const std::vector<image_t>& query_image_ids = {},
      std::function<bool(image_t, image_t)> image_pair_filter = {});

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  void IndexImages(const std::vector<image_t>& image_ids);

  struct Retrieval {
    image_t image_id = kInvalidImageId;
    std::vector<retrieval::ImageScore> image_scores;
  };

  void Query(image_t image_id);

  const VocabTreePairingOptions options_;
  const std::shared_ptr<FeatureMatcherCache> cache_;
  ThreadPool thread_pool_;
  JobQueue<Retrieval> queue_;
  std::unique_ptr<retrieval::VisualIndex> visual_index_;
  retrieval::VisualIndex::QueryOptions query_options_;
  std::function<bool(image_t, image_t)> image_pair_filter_;
  std::vector<image_t> query_image_ids_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  size_t query_idx_ = 0;
  size_t result_idx_ = 0;
};

class SequentialPairGenerator : public PairGenerator {
 public:
  using PairingOptions = SequentialPairingOptions;

  SequentialPairGenerator(const SequentialPairingOptions& options,
                          const std::shared_ptr<FeatureMatcherCache>& cache);

  SequentialPairGenerator(const SequentialPairingOptions& options,
                          const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  void MaybeExpandRigImages(image_t image_id1, image_t image_id2);

  bool IsValidSequentialNeighbor(image_t image_id1, image_t image_id2) const;

  bool IsValidLoopDetectionPair(image_t image_id1, image_t image_id2) const;

  std::vector<image_t> GetOrderedImageIds() const;

  const SequentialPairingOptions options_;
  const std::shared_ptr<FeatureMatcherCache> cache_;
  std::vector<image_t> image_ids_;
  FlatHashMap<image_t, size_t> image_id_to_idx_;
  // Optional mapping from frames to images and vice versa.
  NodeHashMap<frame_t, std::vector<image_t>> frame_to_image_ids_;
  NodeHashMap<image_t, frame_t> image_to_frame_id_;
  std::unique_ptr<VocabTreePairGenerator> vocab_tree_pair_generator_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  size_t image_idx_ = 0;
};

class SpatialPairGenerator : public PairGenerator {
 public:
  using PairingOptions = SpatialPairingOptions;

  SpatialPairGenerator(const SpatialPairingOptions& options,
                       const std::shared_ptr<FeatureMatcherCache>& cache);

  SpatialPairGenerator(const SpatialPairingOptions& options,
                       const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

  Eigen::RowMajorMatrixXf ReadPositionPriorData(FeatureMatcherCache& cache);

 private:
  const SpatialPairingOptions options_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      index_matrix_;
  Eigen::RowMajorMatrixXf distance_squared_matrix_;
  std::vector<image_t> image_ids_;
  std::vector<size_t> position_idxs_;
  size_t current_idx_ = 0;
  int knn_ = 0;
};

class TransitivePairGenerator : public PairGenerator {
 public:
  using PairingOptions = TransitivePairingOptions;

  TransitivePairGenerator(const TransitivePairingOptions& options,
                          const std::shared_ptr<FeatureMatcherCache>& cache);

  TransitivePairGenerator(const TransitivePairingOptions& options,
                          const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  const TransitivePairingOptions options_;
  const std::shared_ptr<FeatureMatcherCache> cache_;
  int current_iteration_ = 0;
  int current_batch_idx_ = 0;
  int current_num_batches_ = 0;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  FlatHashSet<image_pair_t> image_pair_ids_;
};

class ImportedPairGenerator : public PairGenerator {
 public:
  using PairingOptions = ImportedPairingOptions;

  ImportedPairGenerator(const ImportedPairingOptions& options,
                        const std::shared_ptr<FeatureMatcherCache>& cache);

  ImportedPairGenerator(const ImportedPairingOptions& options,
                        const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  const ImportedPairingOptions options_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  std::vector<std::pair<image_t, image_t>> block_image_pairs_;
  size_t pair_idx_ = 0;
};

class ExistingMatchedPairGenerator : public PairGenerator {
 public:
  using PairingOptions = ExistingMatchedPairingOptions;

  ExistingMatchedPairGenerator(
      const ExistingMatchedPairingOptions& options,
      const std::shared_ptr<FeatureMatcherCache>& cache);

  ExistingMatchedPairGenerator(const ExistingMatchedPairingOptions& options,
                               const std::shared_ptr<Database>& database);

  void Reset() override;

  bool HasFinished() const override;

  std::vector<std::pair<image_t, image_t>> Next() override;

 private:
  const ExistingMatchedPairingOptions options_;
  std::vector<std::pair<image_t, image_t>> image_pairs_;
  size_t start_idx_ = 0;
  size_t num_batches_ = 0;
};

}  // namespace colmap
