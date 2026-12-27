// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/controllers/feature_matching.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/feature/matcher.h"
#include "colmap/util/opengl_utils.h"
#include "colmap/util/threading.h"

#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

namespace colmap {

struct FeatureMatcherData {
  enum class ExistingResult { kNone, kMatches, kGeometry };

  image_t image_id1 = kInvalidImageId;
  image_t image_id2 = kInvalidImageId;
  FeatureMatches matches;
  TwoViewGeometry two_view_geometry;
  // Exception thrown while matching the pair, if any. Jobs with an error pass
  // through the remaining workers untouched, and
  // FeatureMatcherController::Match rethrows it.
  std::exception_ptr error;
  // Whether a worker stopped (e.g., by a signal) before processing the pair.
  // Skipped jobs also pass through the remaining workers, because the
  // controller waits for the output of every job, but they are not stored.
  bool skipped = false;
  ExistingResult existing_result = ExistingResult::kNone;
};

// Synchronizes creation of a thread-safe FeatureMatcher shared across multiple
// FeatureMatcherWorker threads (e.g., multiple workers per GPU for FlexGlue).
// One designated creator worker calls Create() (or Fail() if worker setup fails
// beforehand, propagating any exception on that worker alone so Setup()
// rethrows once), while sibling workers call Wait() and receive the shared
// instance (or nullptr on failure).
class SharedFeatureMatcher {
 public:
  std::shared_ptr<FeatureMatcher> Create(const FeatureMatchingOptions& options);
  void Fail();
  std::shared_ptr<FeatureMatcher> Wait();

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  std::shared_ptr<FeatureMatcher> matcher_;
};

class FeatureMatcherWorker : public Thread {
 public:
  using Input = FeatureMatcherData;
  using Output = FeatureMatcherData;

  FeatureMatcherWorker(
      const FeatureMatchingOptions& matching_options,
      const TwoViewGeometryOptions& geometry_options,
      const std::shared_ptr<FeatureMatcherCache>& cache,
      JobQueue<Input>* input_queue,
      JobQueue<Output>* output_queue,
      std::shared_ptr<SharedFeatureMatcher> shared_matcher = nullptr,
      bool is_shared_creator = false);

 private:
  friend struct FeatureMatcherControllerTestPeer;

  void Run() override;

  // Matches the pair (unless it has no descriptors) and stores the result in
  // the data. Throws on errors, e.g., if the matcher cannot read an image.
  void MatchPair(FeatureMatcher& matcher, FeatureMatcherData& data);

  FeatureMatchingOptions matching_options_;
  TwoViewGeometryOptions geometry_options_;
  std::shared_ptr<FeatureMatcherCache> cache_;
  JobQueue<Input>* input_queue_;
  JobQueue<Output>* output_queue_;
  std::shared_ptr<SharedFeatureMatcher> shared_matcher_;
  bool is_shared_creator_;

  std::unique_ptr<OpenGLContextManager> opengl_context_;
};

// Multi-threaded and multi-GPU SIFT feature matcher, which writes the computed
// results to the database and skips already matched image pairs. To improve
// performance of the matching by taking advantage of caching and database
// transactions, pass multiple images to the `Match` function. Note that the
// database should be in an active transaction while calling `Match`.
class FeatureMatcherController {
 public:
  FeatureMatcherController(const FeatureMatchingOptions& matching_options,
                           const TwoViewGeometryOptions& geometry_options,
                           std::shared_ptr<FeatureMatcherCache> cache);

  ~FeatureMatcherController();

  // Setup the matchers and return if successful.
  bool Setup();

  // Match one batch of multiple image pairs.
  void Match(const std::vector<std::pair<image_t, image_t>>& image_pairs);

 private:
  friend struct FeatureMatcherControllerTestPeer;

  FeatureMatchingOptions matching_options_;
  TwoViewGeometryOptions geometry_options_;
  std::shared_ptr<FeatureMatcherCache> cache_;

  // Whether the matchers write directly to the output queue, bypassing the
  // verifier queue. In this case, no verifier workers exist.
  bool skip_geometric_verification_;

  bool is_setup_;

  std::vector<std::unique_ptr<FeatureMatcherWorker>> matchers_;
  std::vector<std::unique_ptr<FeatureMatcherWorker>> guided_matchers_;
  std::vector<std::unique_ptr<Thread>> verifiers_;

  JobQueue<FeatureMatcherData> matcher_queue_;
  JobQueue<FeatureMatcherData> verifier_queue_;
  JobQueue<FeatureMatcherData> guided_matcher_queue_;
  JobQueue<FeatureMatcherData> output_queue_;
};

class GeometricVerifierController {
 public:
  GeometricVerifierController(const GeometricVerifierOptions& verifier_options,
                              const TwoViewGeometryOptions& geometry_options,
                              std::shared_ptr<FeatureMatcherCache> cache);

  const GeometricVerifierOptions& Options() const;
  GeometricVerifierOptions& Options();

  ~GeometricVerifierController();

  // Setup the verifiers and return if successful.
  bool Setup();

  // Verify one batch of multiple image pairs.
  void Verify(const std::vector<std::pair<image_t, image_t>>& image_pairs);

 private:
  TwoViewGeometryOptions geometry_options_;
  std::shared_ptr<FeatureMatcherCache> cache_;
  GeometricVerifierOptions options_;

  bool is_setup_;

  std::vector<std::unique_ptr<Thread>> verifiers_;

  JobQueue<FeatureMatcherData> verifier_queue_;
  JobQueue<FeatureMatcherData> output_queue_;
};

}  // namespace colmap
