// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/geometry/pose_prior.h"
#include "colmap/optim/ransac.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/enum_utils.h"
#include "colmap/util/hash_containers.h"

#include <functional>
#include <memory>

#include <Eigen/Core>

namespace colmap {

struct CeresBundleAdjustmentOptions;

// Termination type for bundle adjustment, independent of solver backend.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(BundleAdjustmentTerminationType,
                                0,
                                CONVERGENCE,
                                NO_CONVERGENCE,
                                FAILURE,
                                USER_SUCCESS,
                                USER_FAILURE);

// Backend for bundle adjustment solver.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    BundleAdjustmentBackend, 0, CERES, CASPAR, CUNLS);
MAKE_ENUM_CLASS_OVERLOAD_STREAM(CameraParamBoundsMode, 0, OFF, ON, AUTO);

// Returns whether camera parameter bounds should be applied for the given
// camera model under the selected mode. AUTO targets models whose ImgFromCam
// can fail outside a parameter domain (returning false and yielding zero
// reprojection residual — currently EUCM with alpha in [0, 1], beta > 0).
bool ShouldBoundCameraParams(CameraParamBoundsMode mode,
                             CameraModelId model_id);

// Summary of bundle adjustment results, independent of solver backend.
struct BundleAdjustmentSummary {
  BundleAdjustmentTerminationType termination_type =
      BundleAdjustmentTerminationType::FAILURE;
  // Number of residuals connected to at least one variable parameter block.
  // Excludes residuals where all connected parameters are constant.
  int num_residuals = 0;
  // Number of active 2D-3D reprojection observations connected to at least one
  // variable parameter block (excludes non-reprojection prior/buffer
  // residuals).
  int num_reprojection_observations = 0;

  bool IsSolutionUsable() const;
  virtual std::string BriefReport() const;

  virtual ~BundleAdjustmentSummary() = default;
};

// Configuration container to setup bundle adjustment problems.
class BundleAdjustmentConfig {
 public:
  BundleAdjustmentConfig() = default;

  size_t NumImages() const;

  size_t NumPoints() const;
  size_t NumVariablePoints() const;
  size_t NumConstantPoints() const;

  size_t NumConstantCamIntrinsics() const;

  size_t NumConstantSensorFromRigPoses() const;
  size_t NumConstantRigFromWorldPoses() const;

  // Determine the number of residuals for the given reconstruction. The number
  // of residuals equals the number of observations times two.
  size_t NumResiduals(const Reconstruction& reconstruction) const;

  // Add / remove images from the configuration.
  void AddImage(image_t image_id);
  bool HasImage(image_t image_id) const;
  void RemoveImage(image_t image_id);

  // Set cameras of added images as constant or variable. By default all
  // cameras of added images are variable. Note that the corresponding images
  // have to be added prior to calling these methods.
  void SetConstantCamIntrinsics(camera_t camera_id);
  void SetVariableCamIntrinsics(camera_t camera_id);
  bool HasConstantCamIntrinsics(camera_t camera_id) const;

  // Set the sensor-from-rig extrinsic pose as constant or variable.
  void SetConstantSensorFromRigPose(sensor_t sensor_id);
  void SetVariableSensorFromRigPose(sensor_t sensor_id);
  bool HasConstantSensorFromRigPose(sensor_t sensor_id) const;

  // Set the rig from world pose as constant.
  void SetConstantRigFromWorldPose(frame_t frame_id);
  void SetVariableRigFromWorldPose(frame_t frame_id);
  bool HasConstantRigFromWorldPose(frame_t frame_id) const;

  // Add / remove points from the configuration. Note that points can either
  // be variable or constant but not both at the same time.
  void AddVariablePoint(point3D_t point3D_id);
  void AddConstantPoint(point3D_t point3D_id);
  void IgnorePoint(point3D_t point3D_id);
  bool HasPoint(point3D_t point3D_id) const;
  bool HasVariablePoint(point3D_t point3D_id) const;
  bool HasConstantPoint(point3D_t point3D_id) const;
  bool IsIgnoredPoint(point3D_t point3D_id) const;
  void RemoveVariablePoint(point3D_t point3D_id);
  void RemoveConstantPoint(point3D_t point3D_id);

  // Access configuration data.
  const FlatHashSet<image_t>& Images() const;
  const FlatHashSet<point3D_t>& VariablePoints() const;
  const FlatHashSet<point3D_t>& ConstantPoints() const;
  const FlatHashSet<camera_t>& ConstantCamIntrinsics() const;
  const FlatHashSet<sensor_t>& ConstantSensorFromRigPoses() const;
  const FlatHashSet<frame_t>& ConstantRigFromWorldPoses() const;

 private:
  FlatHashSet<camera_t> constant_cam_intrinsics_;
  FlatHashSet<image_t> image_ids_;
  FlatHashSet<point3D_t> variable_point3D_ids_;
  FlatHashSet<point3D_t> constant_point3D_ids_;
  FlatHashSet<point3D_t> ignored_point3D_ids_;
  FlatHashSet<sensor_t> constant_sensor_from_rig_poses_;
  FlatHashSet<frame_t> constant_rig_from_world_poses_;
};

struct CasparBundleAdjustmentOptions;
struct CuNLSBundleAdjustmentOptions;

struct BundleAdjustmentBackendOptions {
  // Ceres-specific options (only used when backend == CERES).
  std::shared_ptr<CeresBundleAdjustmentOptions> ceres;

  // Caspar-specific options (only used when backend == CASPAR).
  // Type defined in bundle_adjustment_caspar.h.
  std::shared_ptr<CasparBundleAdjustmentOptions> caspar;

  // cuNLS-specific options (only used when backend == CUNLS).
  // Type defined in bundle_adjustment_cunls.h.
  std::shared_ptr<CuNLSBundleAdjustmentOptions> cunls;

  BundleAdjustmentBackendOptions();
  BundleAdjustmentBackendOptions(const BundleAdjustmentBackendOptions& other);
  BundleAdjustmentBackendOptions& operator=(
      const BundleAdjustmentBackendOptions& other);
  BundleAdjustmentBackendOptions(BundleAdjustmentBackendOptions&& other) =
      default;
  BundleAdjustmentBackendOptions& operator=(
      BundleAdjustmentBackendOptions&& other) = default;
};

// Solver-agnostic pose-prior options for bundle adjustment.
struct BundleAdjustmentPosePriorOptions {
  // Whether to use position priors on camera projection centers.
  bool use_position = false;

  // Per-axis fallback position standard deviation [m] (East, North, Up for ENU
  // / GPS priors) used when a PosePrior lacks a finite covariance matrix, or
  // unconditionally when overwrite_position_covariance is true.
  Eigen::Vector3d position_stddev = Eigen::Vector3d::Ones();

  // Whether to ignore per-prior covariances and overwrite them in memory with
  // diag(position_stddev^2). Does not mutate the database.
  bool overwrite_position_covariance = false;

  // Sim3 RANSAC options for AlignReconstructionToPosePriors when aligning the
  // reconstruction into the position-prior coordinate frame.
  RANSACOptions position_alignment_ransac;

  bool Check() const;
};

// Camera parameter bounds options for bundle adjustment.
struct BundleAdjustmentCameraBoundsOptions {
  // Whether to constrain refined camera parameters to bounds consistent with
  // Camera::HasBogusParams. AUTO targets models whose ImgFromCam can fail
  // outside a parameter domain (returning false and yielding zero reprojection
  // residual — currently EUCM with alpha in [0, 1], beta > 0) and leaves other
  // models unbounded to avoid box-constrained solver overhead.
  CameraParamBoundsMode mode = CameraParamBoundsMode::AUTO;

  // Bounds for the camera parameters, used when mode is active.
  // The focal length bounds are relative to the maximum image dimension.
  double min_focal_length_ratio = kDefaultMinFocalLengthRatio;
  double max_focal_length_ratio = kDefaultMaxFocalLengthRatio;
  double max_extra_param = kDefaultMaxExtraParam;

  bool Check() const;
};

// Camera parameter prior options for bundle adjustment.
struct BundleAdjustmentCameraPriorOptions {
  // Weight for a soft Gaussian (L2) prior pulling refined extra camera
  // parameters toward each camera model's neutral default (zero for distortion
  // models, alpha = 0 and beta = 1 for EUCM) — not toward a user-provided
  // initial calibration. The weight is the inverse standard deviation of the
  // dimensionless parameter residual (weight = 1 / stddev, e.g. weight = 5 =>
  // stddev = 0.2), so 0 disables the prior. For SkewedPinholeCameraModel, the
  // skew residual is normalized by |mean_focal_length| (consistent with
  // HasBogusExtraParams).
  double extra_params_weight = 5.0;

  bool Check() const;
};

// Solver-agnostic bundle adjustment options.
struct BundleAdjustmentOptions : public BundleAdjustmentBackendOptions {
  // Whether to refine the focal length parameter group.
  bool refine_focal_length = true;

  // Whether to refine the principal point parameter group.
  bool refine_principal_point = false;

  // Whether to refine the extra parameter group.
  bool refine_extra_params = true;

  // Whether to refine the extrinsic parameter group.
  bool refine_sensor_from_rig = true;
  bool refine_rig_from_world = true;

  // Whether to refine the 3D point positions. When false, all 3D points are
  // treated as constant, enabling refinement of only camera intrinsics and
  // poses. This is useful when 3D points come from a reference model and
  // should not be modified.
  bool refine_points3D = true;

  // Minimum track length for a 3D point to be included in bundle adjustment.
  // Points with fewer observations are ignored.
  int min_track_length = 0;

  // Whether to keep the rotation component of rig_from_world constant.
  // Only takes effect when refine_rig_from_world is true.
  // When true, only translation is refined.
  bool constant_rig_from_world_rotation = false;

  // Pose-prior options.
  BundleAdjustmentPosePriorOptions pose_prior;

  // Whether to print a final summary.
  bool print_summary = true;

  // Camera parameter prior options.
  BundleAdjustmentCameraPriorOptions camera_prior;

  // Camera parameter bounds options.
  BundleAdjustmentCameraBoundsOptions camera_bounds;

  // Solver backend to use for bundle adjustment.
  BundleAdjustmentBackend backend = BundleAdjustmentBackend::CERES;

  // Optional cooperative cancellation callback. Ceres evaluates this after
  // each iteration. Other backends may only evaluate it between solver runs.
  std::function<bool()> check_if_stopped;

  bool Check() const;
};

// Container for optional scene/sensor priors passed to bundle adjustment.
// WGS84 position priors are converted in memory to a local Cartesian ENU frame
// anchored at the first finite WGS84 position in `pose_priors`.
struct BundleAdjustmentPriors {
  std::vector<PosePrior> pose_priors;
};

// Abstract base class for bundle adjustment, independent of solver backend.
class BundleAdjuster {
 public:
  BundleAdjuster(const BundleAdjustmentOptions& options,
                 const BundleAdjustmentConfig& config);
  virtual ~BundleAdjuster() = default;

  virtual std::shared_ptr<BundleAdjustmentSummary> Solve() = 0;

  // Returns the Sim3d mapping from the metric prior frame into the solver's
  // internal frame when position priors are active, or std::nullopt otherwise.
  virtual std::optional<Sim3d> NormalizedFromMetric() const {
    return std::nullopt;
  }

  const BundleAdjustmentOptions& Options() const;
  const BundleAdjustmentConfig& Config() const;

 protected:
  BundleAdjustmentOptions options_;
  BundleAdjustmentConfig config_;
};

// Returns whether the given bundle adjustment backend was compiled into this
// build of COLMAP.
bool IsBundleAdjustmentBackendAvailable(BundleAdjustmentBackend backend);

// Converts WGS84 pose priors to ENU, filters them to configured camera images,
// fills/overwrites position covariances, checks that at least 3 priors and a
// variable rig_from_world pose exist, and Sim3d-aligns `reconstruction` into
// the metric prior frame (setting HasMetricScale(true)). Returns the active
// priors, or empty if disabled or alignment cannot proceed.
std::vector<PosePrior> AlignReconstructionToPosePositionPriors(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    std::vector<PosePrior> pose_priors);

// Factory function to create bundle adjusters. When
// `options.pose_prior.use_position` is enabled with at least 3 valid camera
// position priors and at least one variable rig_from_world pose (with variable
// rotation), `reconstruction` is Sim3d-aligned into the prior coordinate frame
// (Cartesian, or local ENU anchored at the first finite WGS84 prior).
std::unique_ptr<BundleAdjuster> CreateDefaultBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors = {});

}  // namespace colmap
