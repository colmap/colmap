// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/feature_matching_utils.h"

#include "colmap/estimators/two_view_geometry.h"
#include "colmap/feature/flexglue.h"
#include "colmap/feature/sift.h"
#include "colmap/feature/utils.h"
#include "colmap/util/cuda.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/misc.h"

namespace colmap {

std::shared_ptr<FeatureMatcher> SharedFeatureMatcher::Create(
    const FeatureMatchingOptions& options) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    THROW_CHECK(!done_);
  }
  std::shared_ptr<FeatureMatcher> matcher;
  std::exception_ptr error;
  try {
    matcher = FeatureMatcher::Create(options);
  } catch (...) {
    error = std::current_exception();
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    THROW_CHECK(!done_);
    matcher_ = matcher;
    done_ = true;
  }
  cv_.notify_all();
  if (error) {
    std::rethrow_exception(error);
  }
  return matcher;
}

void SharedFeatureMatcher::Fail() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    matcher_ = nullptr;
    done_ = true;
  }
  cv_.notify_all();
}

std::shared_ptr<FeatureMatcher> SharedFeatureMatcher::Wait() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this]() { return done_; });
  return matcher_;
}

FeatureMatcherWorker::FeatureMatcherWorker(
    const FeatureMatchingOptions& matching_options,
    const TwoViewGeometryOptions& geometry_options,
    const std::shared_ptr<FeatureMatcherCache>& cache,
    JobQueue<Input>* input_queue,
    JobQueue<Output>* output_queue,
    std::shared_ptr<SharedFeatureMatcher> shared_matcher,
    const bool is_shared_creator)
    : matching_options_(matching_options),
      geometry_options_(geometry_options),
      cache_(cache),
      input_queue_(input_queue),
      output_queue_(output_queue),
      shared_matcher_(std::move(shared_matcher)),
      is_shared_creator_(is_shared_creator) {
  THROW_CHECK(matching_options_.Check());

  if (matching_options_.RequiresOpenGL()) {
    opengl_context_ = std::make_unique<OpenGLContextManager>();
  }
}

void FeatureMatcherWorker::Run() {
  std::shared_ptr<FeatureMatcher> matcher;
  try {
    if (opengl_context_ != nullptr) {
      THROW_CHECK(opengl_context_->MakeCurrent());
    }

#if defined(COLMAP_CUDA_ENABLED) || defined(COLMAP_HIP_ENABLED)
    if (matching_options_.use_gpu) {
      // Initialize the GPU device for this worker thread
      const std::vector<int> gpu_indices =
          CSVToVector<int>(matching_options_.gpu_index);
      THROW_CHECK_EQ(gpu_indices.size(), 1)
          << "Each matching worker can only use one GPU";
      const int gpu_index = gpu_indices[0];

      if (gpu_index >= 0) {
        SetBestCudaDevice(gpu_index);
        LOG(INFO) << "Bind FeatureMatcherWorker to GPU device " << gpu_index;
      }
    }
#endif

    if (matching_options_.type == FeatureMatcherType::SIFT_BRUTEFORCE) {
      // TODO(jsch): This is a bit ugly, but currently cannot think of a better
      // way to inject the shared descriptor index cache.
      THROW_CHECK_NOTNULL(matching_options_.sift)->cpu_descriptor_index_cache =
          &cache_->GetFeatureDescriptorIndexCache();
      THROW_CHECK_NOTNULL(matching_options_.sift->cpu_descriptor_index_cache);
    }

    // Minimize the amount of allocated GPU memory by computing the maximum
    // number of descriptors for any image over the whole database.
    matching_options_.max_num_matches = std::min<int>(
        matching_options_.max_num_matches, cache_->MaxNumKeypoints());

    if (shared_matcher_ == nullptr) {
      matcher = FeatureMatcher::Create(matching_options_);
    } else if (is_shared_creator_) {
      matcher = shared_matcher_->Create(matching_options_);
    } else {
      matcher = shared_matcher_->Wait();
    }
  } catch (...) {
    if (shared_matcher_ != nullptr && is_shared_creator_) {
      shared_matcher_->Fail();
    }
    throw;
  }
  if (matcher == nullptr) {
    if (shared_matcher_ == nullptr || is_shared_creator_) {
      LOG(ERROR) << "Failed to create feature matcher.";
    }
    SignalInvalidSetup();
    return;
  }

  SignalValidSetup();

  while (true) {
    if (IsStopped()) {
      break;
    }

    auto input_job = input_queue_->Pop();
    if (input_job.IsValid()) {
      auto& data = input_job.Data();

      // Propagate errors (e.g., an unreadable image) to the controller
      // instead of terminating the process from this thread.
      if (!data.error) {
        try {
          MatchPair(*matcher, data);
        } catch (...) {
          data.error = std::current_exception();
        }
      }

      THROW_CHECK(output_queue_->Push(std::move(data)));
    }
  }
}

void FeatureMatcherWorker::MatchPair(FeatureMatcher& matcher,
                                     FeatureMatcherData& data) {
  // Matchers that only use the keypoints (FlexGlue) do not require
  // descriptors, which are then neither checked nor loaded.
  const bool uses_descriptors = matching_options_.UsesDescriptors();
  if (uses_descriptors) {
    if (!cache_->ExistsDescriptors(data.image_id1) ||
        !cache_->ExistsDescriptors(data.image_id2)) {
      return;
    }
  } else if (!cache_->ExistsKeypoints(data.image_id1) ||
             !cache_->ExistsKeypoints(data.image_id2)) {
    return;
  }
  const auto descriptors = [this, uses_descriptors](image_t image_id) {
    return uses_descriptors ? cache_->GetDescriptors(image_id) : nullptr;
  };

  const auto& camera1 =
      cache_->GetCamera(cache_->GetImage(data.image_id1).CameraId());
  const auto& camera2 =
      cache_->GetCamera(cache_->GetImage(data.image_id2).CameraId());

  if (matching_options_.guided_matching) {
    matcher.MatchGuided(geometry_options_.ransac_options.max_error,
                        {
                            data.image_id1,
                            &camera1,
                            cache_->GetKeypoints(data.image_id1),
                            descriptors(data.image_id1),
                            cache_->FindImagePosePriorOrNull(data.image_id1),
                            cache_->GetImage(data.image_id1).Name(),
                        },
                        {
                            data.image_id2,
                            &camera2,
                            cache_->GetKeypoints(data.image_id2),
                            descriptors(data.image_id2),
                            cache_->FindImagePosePriorOrNull(data.image_id2),
                            cache_->GetImage(data.image_id2).Name(),
                        },
                        &data.two_view_geometry);
  } else {
    matcher.Match(
        {
            data.image_id1,
            &camera1,
            cache_->GetKeypoints(data.image_id1),
            descriptors(data.image_id1),
            cache_->FindImagePosePriorOrNull(data.image_id1),
            cache_->GetImage(data.image_id1).Name(),
        },
        {
            data.image_id2,
            &camera2,
            cache_->GetKeypoints(data.image_id2),
            descriptors(data.image_id2),
            cache_->FindImagePosePriorOrNull(data.image_id2),
            cache_->GetImage(data.image_id2).Name(),
        },
        &data.matches);
  }
}

namespace {

class VerifierWorker : public Thread {
 public:
  using Input = FeatureMatcherData;
  using Output = FeatureMatcherData;

  VerifierWorker(const TwoViewGeometryOptions& options,
                 std::shared_ptr<FeatureMatcherCache> cache,
                 JobQueue<Input>* input_queue,
                 JobQueue<Output>* output_queue,
                 const bool use_existing_relative_pose = false)
      : options_(options),
        cache_(std::move(cache)),
        use_existing_relative_pose_(use_existing_relative_pose),
        input_queue_(input_queue),
        output_queue_(output_queue) {
    THROW_CHECK(options_.Check());
  }

 protected:
  void Run() override {
    while (true) {
      if (IsStopped()) {
        break;
      }

      auto input_job = input_queue_->Pop();
      if (input_job.IsValid()) {
        auto& data = input_job.Data();

        // Propagate errors (e.g., a corrupt database) to the controller
        // instead of terminating the process from this thread.
        if (!data.error) {
          try {
            Verify(data);
          } catch (...) {
            data.error = std::current_exception();
          }
        }

        THROW_CHECK(output_queue_->Push(std::move(data)));
      }
    }
  }

 private:
  // Estimates the two-view geometry of the pair and stores it in the data.
  void Verify(FeatureMatcherData& data) const {
    // Early abort pairs with too few matches to avoid data lookup,
    // labeling them DEGENERATE so the rejection is stored downstream.
    if (data.matches.size() < static_cast<size_t>(options_.min_num_inliers)) {
      data.two_view_geometry.config =
          TwoViewGeometry::ConfigurationType::DEGENERATE;
      return;
    }

    const auto& camera1 =
        cache_->GetCamera(cache_->GetImage(data.image_id1).CameraId());
    const auto& camera2 =
        cache_->GetCamera(cache_->GetImage(data.image_id2).CameraId());
    const auto keypoints1 = cache_->GetKeypoints(data.image_id1);
    const auto keypoints2 = cache_->GetKeypoints(data.image_id2);
    const std::vector<Eigen::Vector2d> points1 =
        FeatureKeypointsToPointsVector(*keypoints1);
    const std::vector<Eigen::Vector2d> points2 =
        FeatureKeypointsToPointsVector(*keypoints2);

    if (use_existing_relative_pose_ &&
        data.two_view_geometry.cam2_from_cam1.has_value()) {
      data.two_view_geometry = TwoViewGeometryFromKnownRelativePose(
          camera1,
          points1,
          camera2,
          points2,
          *data.two_view_geometry.cam2_from_cam1,
          data.matches,
          options_.min_num_inliers,
          options_.ransac_options.max_error);
    } else {
      data.two_view_geometry = EstimateTwoViewGeometry(
          camera1, points1, camera2, points2, data.matches, options_);
    }
  }

  const TwoViewGeometryOptions options_;
  std::shared_ptr<FeatureMatcherCache> cache_;
  const bool use_existing_relative_pose_;
  JobQueue<Input>* input_queue_;
  JobQueue<Output>* output_queue_;
};

// Stores the result of verifying an image pair. Pairs that were rejected are
// stored with their DEGENERATE diagnosis but without any payload, so that a
// rejected pair never leaves models, a pose, or inlier matches behind. Pairs
// that bypassed verification (UNDEFINED) are not stored at all.
void WriteVerifiedTwoViewGeometry(FeatureMatcherCache& cache,
                                  image_t image_id1,
                                  image_t image_id2,
                                  TwoViewGeometry two_view_geometry,
                                  int min_num_inliers) {
  if (two_view_geometry.config ==
      TwoViewGeometry::ConfigurationType::UNDEFINED) {
    return;
  }

  if (two_view_geometry.config ==
          TwoViewGeometry::ConfigurationType::DEGENERATE ||
      two_view_geometry.inlier_matches.size() <
          static_cast<size_t>(min_num_inliers)) {
    two_view_geometry = TwoViewGeometry();
    two_view_geometry.config = TwoViewGeometry::ConfigurationType::DEGENERATE;
  }

  cache.WriteTwoViewGeometry(image_id1, image_id2, two_view_geometry);
}

}  // namespace

FeatureMatcherController::FeatureMatcherController(
    const FeatureMatchingOptions& matching_options,
    const TwoViewGeometryOptions& geometry_options,
    std::shared_ptr<FeatureMatcherCache> cache)
    : matching_options_(matching_options),
      geometry_options_(geometry_options),
      cache_(std::move(cache)),
      // If skip_geometric_verification, match directly to output_queue_.
      // Guided matching always requires a verification pass beforehand.
      skip_geometric_verification_(
          matching_options.skip_geometric_verification &&
          !matching_options.guided_matching),
      is_setup_(false) {
  THROW_CHECK(matching_options_.Check());
  THROW_CHECK(geometry_options_.Check());
  THROW_CHECK_EQ(geometry_options_.ransac_options.num_threads, 1)
      << "Parallel RANSAC is not supported inside multi-threaded matching";

  const int num_threads = GetEffectiveNumThreads(matching_options_.num_threads);
  THROW_CHECK_GT(num_threads, 0);

  std::vector<int> gpu_indices = CSVToVector<int>(matching_options_.gpu_index);
  THROW_CHECK_GT(gpu_indices.size(), 0);

#if defined(COLMAP_CUDA_ENABLED) || defined(COLMAP_HIP_ENABLED)
  if (matching_options_.use_gpu && gpu_indices.size() == 1 &&
      gpu_indices[0] == -1) {
    const int num_gpu_devices = GetNumCudaDevices();
    THROW_CHECK_GT(num_gpu_devices, 0);
    gpu_indices.resize(num_gpu_devices);
    std::iota(gpu_indices.begin(), gpu_indices.end(), 0);
  }
#endif  // COLMAP_CUDA_ENABLED || COLMAP_HIP_ENABLED

  JobQueue<FeatureMatcherData>* matcher_output_queue =
      skip_geometric_verification_ ? &output_queue_ : &verifier_queue_;

  if (matching_options_.use_gpu) {
    auto worker_matching_options = matching_options_;
    // The first matching is always without guided matching.
    worker_matching_options.guided_matching = false;
    int num_workers_per_gpu = 1;
#ifdef COLMAP_CUDA_ENABLED
    if (matching_options_.type == FeatureMatcherType::FLEXGLUE) {
      num_workers_per_gpu =
          THROW_CHECK_NOTNULL(matching_options_.flexglue)->num_workers_per_gpu;
      worker_matching_options.num_threads = std::max(
          1,
          num_threads /
              (static_cast<int>(gpu_indices.size()) * num_workers_per_gpu));
    }
#endif
    matchers_.reserve(gpu_indices.size() * num_workers_per_gpu);
#ifdef COLMAP_CUDA_ENABLED
    FlatHashMap<int, std::shared_ptr<SharedFeatureMatcher>> shared_matchers;
#endif
    for (const auto& gpu_index : gpu_indices) {
      worker_matching_options.gpu_index = std::to_string(gpu_index);
      std::shared_ptr<SharedFeatureMatcher> shared_matcher;
      bool is_shared_creator = true;
#ifdef COLMAP_CUDA_ENABLED
      if (matching_options_.type == FeatureMatcherType::FLEXGLUE) {
        // ONNX maps negative indices to device 0. Share models, cached
        // features and the inference limit without dropping any workers.
        const int device = std::max(0, gpu_index);
        auto [it, inserted] = shared_matchers.try_emplace(device);
        if (inserted) {
          it->second = std::make_shared<SharedFeatureMatcher>();
        }
        shared_matcher = it->second;
        is_shared_creator = inserted;
      }
#endif
      for (int w = 0; w < num_workers_per_gpu; ++w) {
        matchers_.emplace_back(std::make_unique<FeatureMatcherWorker>(
            worker_matching_options,
            geometry_options_,
            cache_,
            &matcher_queue_,
            matcher_output_queue,
            shared_matcher,
            /*is_shared_creator=*/is_shared_creator && w == 0));
      }
    }
  } else {
    auto worker_matching_options = matching_options_;
    // The first matching is always without guided matching.
    worker_matching_options.guided_matching = false;
    // FlexGlue loads large models and caches dense features per matcher, so a
    // single worker runs them with all threads instead of one copy per thread.
    int num_workers = 1;
    if (matching_options_.type != FeatureMatcherType::FLEXGLUE) {
      // Prevent nested threading.
      worker_matching_options.num_threads = 1;
      num_workers = num_threads;
    }
    matchers_.reserve(num_workers);
    for (int i = 0; i < num_workers; ++i) {
      matchers_.emplace_back(
          std::make_unique<FeatureMatcherWorker>(worker_matching_options,
                                                 geometry_options_,
                                                 cache_,
                                                 &matcher_queue_,
                                                 matcher_output_queue));
    }
  }

  verifiers_.reserve(num_threads);
  if (matching_options_.guided_matching) {
    // Redirect the verification output to final round of guided matching.
    for (int i = 0; i < num_threads; ++i) {
      verifiers_.emplace_back(std::make_unique<VerifierWorker>(
          geometry_options_, cache_, &verifier_queue_, &guided_matcher_queue_));
    }

    if (matching_options_.use_gpu) {
      auto worker_matching_options = matching_options_;
      guided_matchers_.reserve(gpu_indices.size());
      for (const auto& gpu_index : gpu_indices) {
        worker_matching_options.gpu_index = std::to_string(gpu_index);
        guided_matchers_.emplace_back(
            std::make_unique<FeatureMatcherWorker>(worker_matching_options,
                                                   geometry_options_,
                                                   cache_,
                                                   &guided_matcher_queue_,
                                                   &output_queue_));
      }
    } else {
      auto worker_matching_options = matching_options_;
      // Prevent nested threading.
      worker_matching_options.num_threads = 1;
      guided_matchers_.reserve(num_threads);
      for (int i = 0; i < num_threads; ++i) {
        guided_matchers_.emplace_back(
            std::make_unique<FeatureMatcherWorker>(worker_matching_options,
                                                   geometry_options_,
                                                   cache_,
                                                   &guided_matcher_queue_,
                                                   &output_queue_));
      }
    }
  } else if (!matching_options.skip_geometric_verification) {
    for (int i = 0; i < num_threads; ++i) {
      verifiers_.emplace_back(std::make_unique<VerifierWorker>(
          geometry_options_, cache_, &verifier_queue_, &output_queue_));
    }
  }
}

FeatureMatcherController::~FeatureMatcherController() {
  matcher_queue_.Wait();
  verifier_queue_.Wait();
  guided_matcher_queue_.Wait();
  output_queue_.Wait();

  for (auto& matcher : matchers_) {
    matcher->Stop();
  }

  for (auto& verifier : verifiers_) {
    verifier->Stop();
  }

  for (auto& guided_matcher : guided_matchers_) {
    guided_matcher->Stop();
  }

  matcher_queue_.Stop();
  verifier_queue_.Stop();
  guided_matcher_queue_.Stop();
  output_queue_.Stop();

  for (auto& matcher : matchers_) {
    matcher->Wait();
  }

  for (auto& verifier : verifiers_) {
    verifier->Wait();
  }

  for (auto& guided_matcher : guided_matchers_) {
    guided_matcher->Wait();
  }
}

bool FeatureMatcherController::Setup() {
  for (auto& matcher : matchers_) {
    matcher->Start();
  }

  for (auto& verifier : verifiers_) {
    verifier->Start();
  }

  for (auto& guided_matcher : guided_matchers_) {
    guided_matcher->Start();
  }

  // If a worker failed to set up because it threw (e.g., a model that cannot be
  // loaded), Wait rethrows the exception here. The worker has finished, so Wait
  // returns immediately, and the destructor's Wait no longer throws.
  for (auto& matcher : matchers_) {
    if (!matcher->CheckValidSetup()) {
      matcher->Wait();
      return false;
    }
  }

  for (auto& guided_matcher : guided_matchers_) {
    if (!guided_matcher->CheckValidSetup()) {
      guided_matcher->Wait();
      return false;
    }
  }

  is_setup_ = true;

  return true;
}

void FeatureMatcherController::Match(
    const std::vector<std::pair<image_t, image_t>>& image_pairs) {
  THROW_CHECK_NOTNULL(cache_);
  THROW_CHECK(is_setup_);

  if (image_pairs.empty()) {
    return;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Match the image pairs
  //////////////////////////////////////////////////////////////////////////////

  FlatHashSet<image_pair_t> image_pair_ids;
  image_pair_ids.reserve(image_pairs.size());

  size_t num_outputs = 0;
  for (const auto& [image_id1, image_id2] : image_pairs) {
    // Avoid self-matches.
    if (image_id1 == image_id2) {
      continue;
    }

    // Avoid duplicate image pairs.
    const image_pair_t pair_id = ImagePairToPairId(image_id1, image_id2);
    if (!image_pair_ids.insert(pair_id).second) {
      continue;
    }

    // Avoid self-matches within a frame.
    if (matching_options_.skip_image_pairs_in_same_frame) {
      const Image& image1 = cache_->GetImage(image_id1);
      const Image& image2 = cache_->GetImage(image_id2);
      if (image1.HasFrameId() && image2.HasFrameId() &&
          image1.FrameId() == image2.FrameId()) {
        continue;
      }
    }

    const bool exists_matches = cache_->ExistsMatches(image_id1, image_id2);
    const bool exists_two_view_geometry =
        cache_->ExistsTwoViewGeometry(image_id1, image_id2);

    if (exists_matches && exists_two_view_geometry) {
      continue;
    }

    // Without geometric verification, no two-view geometry is ever stored, so
    // existing matches are all there is to compute for the pair. Pushing it to
    // the verifier queue below would block forever, because no verifier
    // workers exist in this configuration.
    if (exists_matches && skip_geometric_verification_) {
      continue;
    }

    num_outputs += 1;

    // If only one of the matches or inlier matches exist, we recompute them
    // from scratch and delete the existing results. This must be done before
    // pushing the jobs to the queue, otherwise database constraints might fail
    // when writing an existing result into the database.
    if (exists_two_view_geometry) {
      cache_->DeleteTwoViewGeometry(image_id1, image_id2);
    }

    FeatureMatcherData data;
    data.image_id1 = image_id1;
    data.image_id2 = image_id2;

    if (exists_matches) {
      data.matches = cache_->GetMatches(image_id1, image_id2);
      cache_->DeleteMatches(image_id1, image_id2);
      THROW_CHECK(verifier_queue_.Push(std::move(data)));
    } else {
      THROW_CHECK(matcher_queue_.Push(std::move(data)));
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Write results to database
  //////////////////////////////////////////////////////////////////////////////

  std::exception_ptr error;
  for (size_t i = 0; i < num_outputs; ++i) {
    auto output_job = output_queue_.Pop();
    THROW_CHECK(output_job.IsValid());
    auto& output = output_job.Data();

    if (output.error) {
      if (!error) {
        // Abort: drop the pairs queued for matching, which then never produce
        // an output, and wait for the pairs that are already being processed.
        // The jobs queued for verification are kept, since some of them carry
        // existing matches that were deleted from the database above.
        error = output.error;
        num_outputs -= matcher_queue_.Clear();
      }
      continue;
    }

    if (output.matches.size() <
        static_cast<size_t>(geometry_options_.min_num_inliers)) {
      output.matches = {};
    }

    cache_->WriteMatches(output.image_id1, output.image_id2, output.matches);

    WriteVerifiedTwoViewGeometry(*cache_,
                                 output.image_id1,
                                 output.image_id2,
                                 std::move(output.two_view_geometry),
                                 geometry_options_.min_num_inliers);
  }

  THROW_CHECK_EQ(output_queue_.Size(), 0);

  if (error) {
    std::rethrow_exception(error);
  }
}

GeometricVerifierController::GeometricVerifierController(
    const GeometricVerifierOptions& options,
    const TwoViewGeometryOptions& geometry_options,
    std::shared_ptr<FeatureMatcherCache> cache)
    : geometry_options_(geometry_options),
      cache_(std::move(cache)),
      options_(options),
      is_setup_(false) {
  THROW_CHECK(geometry_options_.Check());

  const int num_threads = GetEffectiveNumThreads(options_.num_threads);

  // Run geometric verification
  for (int i = 0; i < num_threads; ++i) {
    verifiers_.emplace_back(
        std::make_unique<VerifierWorker>(geometry_options_,
                                         cache_,
                                         &verifier_queue_,
                                         &output_queue_,
                                         options_.use_existing_relative_pose));
  }
}

GeometricVerifierController::~GeometricVerifierController() {
  verifier_queue_.Wait();
  output_queue_.Wait();

  for (auto& verifier : verifiers_) {
    verifier->Stop();
  }

  verifier_queue_.Stop();
  output_queue_.Stop();

  for (auto& verifier : verifiers_) {
    verifier->Wait();
  }
}

const GeometricVerifierOptions& GeometricVerifierController::Options() const {
  return options_;
}

GeometricVerifierOptions& GeometricVerifierController::Options() {
  return options_;
}

bool GeometricVerifierController::Setup() {
  for (auto& verifier : verifiers_) {
    verifier->Start();
  }

  is_setup_ = true;
  return true;
}

void GeometricVerifierController::Verify(
    const std::vector<std::pair<image_t, image_t>>& image_pairs) {
  THROW_CHECK_NOTNULL(cache_);
  THROW_CHECK(is_setup_);

  if (image_pairs.empty()) {
    return;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Verify the matches from the image pairs
  //////////////////////////////////////////////////////////////////////////////

  FlatHashSet<image_pair_t> image_pair_ids;
  image_pair_ids.reserve(image_pairs.size());

  size_t num_outputs = 0;
  for (const auto& [image_id1, image_id2] : image_pairs) {
    // Avoid self-matches.
    if (image_id1 == image_id2) {
      continue;
    }

    // Avoid duplicate image pairs.
    const image_pair_t pair_id = ImagePairToPairId(image_id1, image_id2);
    if (!image_pair_ids.insert(pair_id).second) {
      continue;
    }

    const bool exists_matches = cache_->ExistsMatches(image_id1, image_id2);
    const bool exists_inlier_matches =
        cache_->ExistsInlierMatches(image_id1, image_id2);

    if (exists_matches && exists_inlier_matches) {
      continue;
    }

    num_outputs += 1;

    // If only one of the matches or inlier matches exist, we recompute them
    // from scratch and delete the existing results. This must be done before
    // pushing the jobs to the queue, otherwise database constraints might fail
    // when writing an existing result into the database.
    if (exists_inlier_matches) {
      cache_->DeleteTwoViewGeometry(image_id1, image_id2);
    }

    FeatureMatcherData data;
    data.image_id1 = image_id1;
    data.image_id2 = image_id2;

    if (exists_matches) {
      data.matches = cache_->GetMatches(image_id1, image_id2);
      // There exists a two view geometry without inlier matches.
      if (cache_->ExistsTwoViewGeometry(image_id1, image_id2)) {
        data.two_view_geometry =
            cache_->GetTwoViewGeometry(image_id1, image_id2);
      }
      THROW_CHECK(verifier_queue_.Push(std::move(data)));
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Write results to database
  //////////////////////////////////////////////////////////////////////////////

  // The pairs keep their matches in the database, so an error does not abort
  // the other pairs; it is rethrown once all pairs are processed.
  std::exception_ptr error;
  for (size_t i = 0; i < num_outputs; ++i) {
    auto output_job = output_queue_.Pop();
    THROW_CHECK(output_job.IsValid());
    auto& output = output_job.Data();

    if (output.error) {
      if (!error) {
        error = output.error;
      }
      continue;
    }

    if (output.matches.size() <
        static_cast<size_t>(geometry_options_.min_num_inliers)) {
      output.matches = {};
    }

    if (cache_->ExistsTwoViewGeometry(output.image_id1, output.image_id2)) {
      cache_->DeleteTwoViewGeometry(output.image_id1, output.image_id2);
    }

    WriteVerifiedTwoViewGeometry(*cache_,
                                 output.image_id1,
                                 output.image_id2,
                                 std::move(output.two_view_geometry),
                                 geometry_options_.min_num_inliers);
  }

  THROW_CHECK_EQ(output_queue_.Size(), 0);

  if (error) {
    std::rethrow_exception(error);
  }
}

}  // namespace colmap
