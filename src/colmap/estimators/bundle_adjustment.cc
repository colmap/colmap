// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment.h"

#include "colmap/estimators/alignment.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/bundle_adjustment_cunls.h"
#include "colmap/math/math.h"
#include "colmap/sensor/models.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <cmath>

namespace colmap {

bool BundleAdjustmentSummary::IsSolutionUsable() const {
  return termination_type == BundleAdjustmentTerminationType::CONVERGENCE ||
         termination_type == BundleAdjustmentTerminationType::NO_CONVERGENCE ||
         termination_type == BundleAdjustmentTerminationType::USER_SUCCESS;
}

std::string BundleAdjustmentSummary::BriefReport() const {
  return "Bundle adjustment report: termination=" +
         std::string(
             BundleAdjustmentTerminationTypeToString(termination_type)) +
         ", num_residuals=" + std::to_string(num_residuals);
}

////////////////////////////////////////////////////////////////////////////////
// BundleAdjustmentConfig
////////////////////////////////////////////////////////////////////////////////

size_t BundleAdjustmentConfig::NumImages() const { return image_ids_.size(); }

size_t BundleAdjustmentConfig::NumPoints() const {
  return variable_point3D_ids_.size() + constant_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumConstantCamIntrinsics() const {
  return constant_cam_intrinsics_.size();
}

size_t BundleAdjustmentConfig::NumConstantSensorFromRigPoses() const {
  return constant_sensor_from_rig_poses_.size();
}

size_t BundleAdjustmentConfig::NumConstantRigFromWorldPoses() const {
  return constant_rig_from_world_poses_.size();
}

size_t BundleAdjustmentConfig::NumVariablePoints() const {
  return variable_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumConstantPoints() const {
  return constant_point3D_ids_.size();
}

size_t BundleAdjustmentConfig::NumResiduals(
    const Reconstruction& reconstruction) const {
  // Count the number of observations for all added images.
  size_t num_observations = 0;
  for (const image_t image_id : image_ids_) {
    const auto& image = reconstruction.Image(image_id);
    for (const auto& point2D : image.Points2D()) {
      if (point2D.HasPoint3D() && !IsIgnoredPoint(point2D.point3D_id)) {
        ++num_observations;
      }
    }
  }

  // Count the number of observations for all added 3D points that are not
  // already added as part of the images above.

  auto NumObservationsForPoint = [this,
                                  &reconstruction](const point3D_t point3D_id) {
    size_t num_observations_for_point = 0;
    const auto& point3D = reconstruction.Point3D(point3D_id);
    for (const auto& track_el : point3D.track.Elements()) {
      if (image_ids_.count(track_el.image_id) == 0) {
        ++num_observations_for_point;
      }
    }
    return num_observations_for_point;
  };

  for (const auto point3D_id : variable_point3D_ids_) {
    num_observations += NumObservationsForPoint(point3D_id);
  }
  for (const auto point3D_id : constant_point3D_ids_) {
    num_observations += NumObservationsForPoint(point3D_id);
  }

  CHECK_GE(num_observations, 0);

  return 2 * num_observations;
}

void BundleAdjustmentConfig::AddImage(const image_t image_id) {
  image_ids_.insert(image_id);
}

bool BundleAdjustmentConfig::HasImage(const image_t image_id) const {
  return image_ids_.find(image_id) != image_ids_.end();
}

void BundleAdjustmentConfig::RemoveImage(const image_t image_id) {
  image_ids_.erase(image_id);
}

void BundleAdjustmentConfig::SetConstantCamIntrinsics(
    const camera_t camera_id) {
  constant_cam_intrinsics_.insert(camera_id);
}

void BundleAdjustmentConfig::SetVariableCamIntrinsics(
    const camera_t camera_id) {
  constant_cam_intrinsics_.erase(camera_id);
}

bool BundleAdjustmentConfig::HasConstantCamIntrinsics(
    const camera_t camera_id) const {
  return constant_cam_intrinsics_.find(camera_id) !=
         constant_cam_intrinsics_.end();
}

void BundleAdjustmentConfig::SetConstantSensorFromRigPose(
    const sensor_t sensor_id) {
  constant_sensor_from_rig_poses_.insert(sensor_id);
}

void BundleAdjustmentConfig::SetVariableSensorFromRigPose(
    const sensor_t sensor_id) {
  constant_sensor_from_rig_poses_.erase(sensor_id);
}

bool BundleAdjustmentConfig::HasConstantSensorFromRigPose(
    const sensor_t sensor_id) const {
  return constant_sensor_from_rig_poses_.find(sensor_id) !=
         constant_sensor_from_rig_poses_.end();
}

void BundleAdjustmentConfig::SetConstantRigFromWorldPose(
    const frame_t frame_id) {
  constant_rig_from_world_poses_.insert(frame_id);
}

void BundleAdjustmentConfig::SetVariableRigFromWorldPose(
    const frame_t frame_id) {
  constant_rig_from_world_poses_.erase(frame_id);
}

bool BundleAdjustmentConfig::HasConstantRigFromWorldPose(
    const frame_t frame_id) const {
  return constant_rig_from_world_poses_.find(frame_id) !=
         constant_rig_from_world_poses_.end();
}

const FlatHashSet<image_t>& BundleAdjustmentConfig::Images() const {
  return image_ids_;
}

const FlatHashSet<point3D_t>& BundleAdjustmentConfig::VariablePoints() const {
  return variable_point3D_ids_;
}

const FlatHashSet<point3D_t>& BundleAdjustmentConfig::ConstantPoints() const {
  return constant_point3D_ids_;
}

const FlatHashSet<camera_t>& BundleAdjustmentConfig::ConstantCamIntrinsics()
    const {
  return constant_cam_intrinsics_;
}

const FlatHashSet<sensor_t>&
BundleAdjustmentConfig::ConstantSensorFromRigPoses() const {
  return constant_sensor_from_rig_poses_;
}

const FlatHashSet<frame_t>& BundleAdjustmentConfig::ConstantRigFromWorldPoses()
    const {
  return constant_rig_from_world_poses_;
}

void BundleAdjustmentConfig::AddVariablePoint(const point3D_t point3D_id) {
  THROW_CHECK(!HasConstantPoint(point3D_id));
  variable_point3D_ids_.insert(point3D_id);
}

void BundleAdjustmentConfig::AddConstantPoint(const point3D_t point3D_id) {
  THROW_CHECK(!HasVariablePoint(point3D_id));
  constant_point3D_ids_.insert(point3D_id);
}

void BundleAdjustmentConfig::IgnorePoint(const point3D_t point3D_id) {
  CHECK(!HasVariablePoint(point3D_id));
  CHECK(!HasConstantPoint(point3D_id));
  ignored_point3D_ids_.insert(point3D_id);
}

bool BundleAdjustmentConfig::HasPoint(const point3D_t point3D_id) const {
  return HasVariablePoint(point3D_id) || HasConstantPoint(point3D_id);
}

bool BundleAdjustmentConfig::HasVariablePoint(
    const point3D_t point3D_id) const {
  return variable_point3D_ids_.count(point3D_id);
}

bool BundleAdjustmentConfig::HasConstantPoint(
    const point3D_t point3D_id) const {
  return constant_point3D_ids_.count(point3D_id);
}

bool BundleAdjustmentConfig::IsIgnoredPoint(const point3D_t point3D_id) const {
  return ignored_point3D_ids_.count(point3D_id);
}

void BundleAdjustmentConfig::RemoveVariablePoint(const point3D_t point3D_id) {
  variable_point3D_ids_.erase(point3D_id);
}

void BundleAdjustmentConfig::RemoveConstantPoint(const point3D_t point3D_id) {
  constant_point3D_ids_.erase(point3D_id);
}

////////////////////////////////////////////////////////////////////////////////
// BundleAdjuster
////////////////////////////////////////////////////////////////////////////////

BundleAdjuster::BundleAdjuster(const BundleAdjustmentOptions& options,
                               const BundleAdjustmentConfig& config)
    : options_(options), config_(config) {
  THROW_CHECK(options_.Check());
}

const BundleAdjustmentOptions& BundleAdjuster::Options() const {
  return options_;
}

const BundleAdjustmentConfig& BundleAdjuster::Config() const { return config_; }

////////////////////////////////////////////////////////////////////////////////
// BundleAdjustmentOptions
////////////////////////////////////////////////////////////////////////////////

BundleAdjustmentBackendOptions::BundleAdjustmentBackendOptions()
    : ceres(std::make_shared<CeresBundleAdjustmentOptions>()),
      caspar(std::make_shared<CasparBundleAdjustmentOptions>()),
      cunls(std::make_shared<CuNLSBundleAdjustmentOptions>()) {}

BundleAdjustmentBackendOptions::BundleAdjustmentBackendOptions(
    const BundleAdjustmentBackendOptions& other) {
  if (other.ceres) {
    ceres = std::make_shared<CeresBundleAdjustmentOptions>(*other.ceres);
  }
  if (other.caspar) {
    caspar = std::make_shared<CasparBundleAdjustmentOptions>(*other.caspar);
  }
  if (other.cunls) {
    cunls = std::make_shared<CuNLSBundleAdjustmentOptions>(*other.cunls);
  }
}

BundleAdjustmentBackendOptions& BundleAdjustmentBackendOptions::operator=(
    const BundleAdjustmentBackendOptions& other) {
  if (this == &other) {
    return *this;
  }
  if (other.ceres) {
    ceres = std::make_shared<CeresBundleAdjustmentOptions>(*other.ceres);
  } else {
    ceres.reset();
  }
  if (other.caspar) {
    caspar = std::make_shared<CasparBundleAdjustmentOptions>(*other.caspar);
  } else {
    caspar.reset();
  }
  cunls = other.cunls
              ? std::make_shared<CuNLSBundleAdjustmentOptions>(*other.cunls)
              : nullptr;
  return *this;
}

bool ShouldBoundCameraParams(const CameraParamBoundsMode mode,
                             const CameraModelId model_id) {
  switch (mode) {
    case CameraParamBoundsMode::OFF:
      return false;
    case CameraParamBoundsMode::ON:
      return CameraModelIsPerspective(model_id);
    case CameraParamBoundsMode::AUTO:
      return model_id == EUCMCameraModel::model_id;
  }
  return false;
}

bool BundleAdjustmentPosePriorOptions::Check() const {
  CHECK_OPTION(position_stddev.allFinite() &&
               (position_stddev.array() > 0).all());
  return true;
}

bool BundleAdjustmentCameraPriorOptions::Check() const {
  CHECK_OPTION(std::isfinite(extra_params_weight) && extra_params_weight >= 0);
  return true;
}

bool BundleAdjustmentCameraBoundsOptions::Check() const {
  CHECK_OPTION(std::isfinite(min_focal_length_ratio) &&
               min_focal_length_ratio > 0);
  CHECK_OPTION(std::isfinite(max_focal_length_ratio) &&
               max_focal_length_ratio >= min_focal_length_ratio);
  CHECK_OPTION(std::isfinite(max_extra_param) && max_extra_param >= 0);
  return true;
}

bool IsBundleAdjustmentBackendAvailable(const BundleAdjustmentBackend backend) {
  switch (backend) {
    case BundleAdjustmentBackend::CERES:
      return true;
    case BundleAdjustmentBackend::CASPAR:
#ifdef CASPAR_ENABLED
      return true;
#else
      return false;
#endif
    case BundleAdjustmentBackend::CUNLS:
#ifdef COLMAP_CUNLS_ENABLED
      return true;
#else
      return false;
#endif
  }
  return false;
}

bool BundleAdjustmentOptions::Check() const {
  CHECK_OPTION(pose_prior.Check());
  CHECK_OPTION(camera_prior.Check());
  CHECK_OPTION(camera_bounds.Check());
  CHECK_OPTION(IsBundleAdjustmentBackendAvailable(backend));
  if (backend == BundleAdjustmentBackend::CUNLS) {
    CHECK_OPTION(cunls != nullptr);
    CHECK_OPTION(cunls->Check());
    return true;
  }
  CHECK_OPTION(!pose_prior.use_position ||
               backend != BundleAdjustmentBackend::CASPAR);
  CHECK_OPTION(camera_bounds.mode != CameraParamBoundsMode::ON ||
               backend != BundleAdjustmentBackend::CASPAR);
  return THROW_CHECK_NOTNULL(ceres)->Check();
}

std::vector<PosePrior> AlignReconstructionToPosePositionPriors(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    std::vector<PosePrior> pose_priors) {
  if (!options.pose_prior.use_position) {
    return {};
  }

  // Convert WGS84 priors to ENU before filtering so that the ENU origin does
  // not depend on which subset of images is optimized.
  ConvertPosePriorsToENU(pose_priors);
  pose_priors.erase(
      std::remove_if(pose_priors.begin(),
                     pose_priors.end(),
                     [&](const PosePrior& pose_prior) {
                       return !pose_prior.HasPosition() ||
                              pose_prior.corr_data_id.sensor_id.type !=
                                  SensorType::CAMERA ||
                              !config.HasImage(pose_prior.corr_data_id.id);
                     }),
      pose_priors.end());
  SetPosePriorPositionCovariances(
      options.pose_prior.position_stddev,
      options.pose_prior.overwrite_position_covariance,
      pose_priors);
  if (pose_priors.size() < 3) {
    return {};
  }

  const bool has_variable_rig_from_world =
      options.refine_rig_from_world &&
      !options.constant_rig_from_world_rotation &&
      std::any_of(config.Images().begin(),
                  config.Images().end(),
                  [&](const image_t image_id) {
                    return !config.HasConstantRigFromWorldPose(
                        reconstruction.Image(image_id).FrameId());
                  });
  if (!has_variable_rig_from_world) {
    LOG_IF(WARNING,
           options.refine_rig_from_world &&
               options.constant_rig_from_world_rotation)
        << "Position priors require variable rig_from_world rotations; "
           "ignoring position priors.";
    return {};
  }

  Sim3d metric_from_orig;
  if (!AlignReconstructionToPosePriors(
          reconstruction,
          pose_priors,
          options.pose_prior.position_alignment_ransac,
          &metric_from_orig)) {
    LOG(WARNING) << "Alignment w.r.t. prior positions failed";
    return {};
  }
  reconstruction.Transform(metric_from_orig);
  reconstruction.SetHasMetricScale(true);

  if (VLOG_IS_ON(2)) {
    std::vector<double> verr2_wrt_prior;
    verr2_wrt_prior.reserve(pose_priors.size());
    for (const auto& pose_prior : pose_priors) {
      const auto& image = reconstruction.Image(pose_prior.corr_data_id.id);
      verr2_wrt_prior.push_back(
          (image.ProjectionCenter() - pose_prior.position).squaredNorm());
    }
    VLOG(2) << "Alignment error w.r.t. prior positions:\n"
            << "  - rmse:   " << std::sqrt(Mean(verr2_wrt_prior)) << '\n'
            << "  - median: " << std::sqrt(Median(verr2_wrt_prior)) << '\n';
  }

  return pose_priors;
}

std::unique_ptr<BundleAdjuster> CreateDefaultBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  switch (options.backend) {
    case BundleAdjustmentBackend::CERES:
      return CreateDefaultCeresBundleAdjuster(
          options, config, reconstruction, priors);
    case BundleAdjustmentBackend::CASPAR:
      return CreateDefaultCasparBundleAdjuster(options, config, reconstruction);
    case BundleAdjustmentBackend::CUNLS:
      return CreateDefaultCuNLSBundleAdjuster(
          options, config, reconstruction, priors);
  }
  LOG(FATAL_THROW) << "Unknown bundle adjustment backend: "
                   << static_cast<int>(options.backend);
  return nullptr;
}

}  // namespace colmap
