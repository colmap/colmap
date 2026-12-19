// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/bundle_adjustment.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/scene/database.h"
#include "colmap/sfm/observation_manager.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/timer.h"

namespace colmap {
BundleAdjustmentController::BundleAdjustmentController(
    const OptionManager& options,
    std::shared_ptr<Reconstruction> reconstruction)
    : options_(options), reconstruction_(std::move(reconstruction)) {}

void BundleAdjustmentController::Run() {
  THROW_CHECK_NOTNULL(reconstruction_);

  LOG_HEADING1("Global bundle adjustment");
  Timer run_timer;
  run_timer.Start();

  if (reconstruction_->NumRegFrames() == 0) {
    LOG(ERROR) << "Need at least one registered frame.";
    return;
  }
  if (CheckIfStopped()) {
    return;
  }

  BundleAdjustmentOptions ba_options = *options_.bundle_adjustment;
  ba_options.check_if_stopped = [this]() { return CheckIfStopped(); };

  BundleAdjustmentPriors priors;
  const bool need_pose_priors = ba_options.pose_prior.use_position;
  const bool need_camera_priors =
      ba_options.refine_focal_length &&
      ba_options.camera_prior.focal_length_stddev > 0;
  if (need_pose_priors || need_camera_priors) {
    THROW_CHECK(!options_.database_path->empty())
        << "database_path must be specified when bundle adjustment priors are "
           "enabled.";
    THROW_CHECK_FILE_EXISTS(*options_.database_path);
    auto database = Database::Open(*options_.database_path);
    if (need_pose_priors) {
      priors.pose_priors = database->ReadAllPosePriors();
    }
    if (need_camera_priors) {
      std::vector<Camera> cameras = database->ReadAllCameras();
      priors.camera_priors.reserve(cameras.size());
      for (Camera& camera : cameras) {
        const camera_t camera_id = camera.camera_id;
        priors.camera_priors.emplace(camera_id, std::move(camera));
      }
    }
  }

  // Avoid degeneracies in bundle adjustment.
  ObservationManager(*reconstruction_).FilterObservationsWithNegativeDepth();

  // Configure bundle adjustment.
  BundleAdjustmentConfig ba_config;
  for (const image_t image_id : reconstruction_->RegImageIds()) {
    ba_config.AddImage(image_id);
  }

  // Run bundle adjustment.
  std::unique_ptr<BundleAdjuster> bundle_adjuster = CreateDefaultBundleAdjuster(
      ba_options, ba_config, *reconstruction_, priors);
  LOG_IF(WARNING,
         ba_options.pose_prior.use_position &&
             !dynamic_cast<const CeresBundleAdjuster&>(*bundle_adjuster)
                  .NormalizedFromMetric()
                  .has_value())
      << "Position priors were enabled, but insufficient valid priors were "
         "usable; running bundle adjustment without position priors.";
  bundle_adjuster->Solve();
  reconstruction_->UpdatePoint3DErrors();

  run_timer.PrintMinutes();
}

}  // namespace colmap
