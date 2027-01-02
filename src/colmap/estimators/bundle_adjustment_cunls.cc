// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls.h"

#include "colmap/util/logging.h"
#include "colmap/util/misc.h"

#include <cmath>

#ifdef COLMAP_CUNLS_ENABLED
#include "colmap/estimators/bundle_adjustment_cunls_solver.h"
#include "colmap/estimators/cost_functions/bounds.h"
#include "colmap/estimators/cost_functions/camera_prior.h"
#include "colmap/estimators/cost_functions/utils.h"
#include "colmap/sensor/models.h"
#include "colmap/util/cuda.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#endif

namespace colmap {

bool CuNLSBundleAdjustmentOptions::Check() const {
  const std::vector<int> gpu_indices = CSVToVector<int>(gpu_index);
  CHECK_OPTION_GT(gpu_indices.size(), 0);
  CHECK_OPTION_GE(gpu_indices[0], -1);
  CHECK_OPTION_GT(max_num_iterations, 0);
  CHECK_OPTION(IsValidCeresLossFunction(
      loss_function_type, loss_function_scale, loss_function_weight));
  if (loss_function_type != CeresLossFunctionType::TRIVIAL) {
    CHECK_OPTION(std::isfinite(loss_function_scale) &&
                 loss_function_scale > 0.0);
  }
  CHECK_OPTION(std::isfinite(prior_position_loss_scale) &&
               prior_position_loss_scale > 0.0);
  CHECK_OPTION(IsValidCeresLossFunction(prior_position_loss_function_type,
                                        prior_position_loss_scale));
  return true;
}

#ifdef COLMAP_CUNLS_ENABLED
namespace {

using Matrix34 = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;

cunls_solver::LossFunctionType ToCuNLSLossType(
    const CeresLossFunctionType type) {
  switch (type) {
    case CeresLossFunctionType::TRIVIAL:
      return cunls_solver::LossFunctionType::kTrivial;
    case CeresLossFunctionType::SOFT_L1:
      return cunls_solver::LossFunctionType::kSoftL1;
    case CeresLossFunctionType::CAUCHY:
      return cunls_solver::LossFunctionType::kCauchy;
    case CeresLossFunctionType::HUBER:
      return cunls_solver::LossFunctionType::kHuber;
    case CeresLossFunctionType::GEMAN_MCCLURE:
      return cunls_solver::LossFunctionType::kGemanMcClure;
  }
  throw std::invalid_argument("Unsupported cuNLS loss function type");
}

std::optional<cunls_solver::CameraModel> ToCuNLSCameraModel(
    const CameraModelId model_id) {
  switch (model_id) {
    case CameraModelId::kSimplePinhole:
      return cunls_solver::CameraModel::kSimplePinhole;
    case CameraModelId::kPinhole:
      return cunls_solver::CameraModel::kPinhole;
    case CameraModelId::kSimpleRadial:
      return cunls_solver::CameraModel::kSimpleRadial;
    case CameraModelId::kRadial:
      return cunls_solver::CameraModel::kRadial;
    case CameraModelId::kOpenCV:
      return cunls_solver::CameraModel::kOpenCV;
    case CameraModelId::kOpenCVFisheye:
      return cunls_solver::CameraModel::kOpenCVFisheye;
    case CameraModelId::kFullOpenCV:
      return cunls_solver::CameraModel::kFullOpenCV;
    case CameraModelId::kThinPrismFisheye:
      return cunls_solver::CameraModel::kThinPrismFisheye;
    case CameraModelId::kRadTanThinPrismFisheye:
      return cunls_solver::CameraModel::kRadTanThinPrismFisheye;
    case CameraModelId::kEUCM:
      return cunls_solver::CameraModel::kEUCM;
    case CameraModelId::kSimpleRadialFisheye:
      return cunls_solver::CameraModel::kSimpleRadialFisheye;
    case CameraModelId::kRadialFisheye:
      return cunls_solver::CameraModel::kRadialFisheye;
    case CameraModelId::kSimpleDivision:
      return cunls_solver::CameraModel::kSimpleDivision;
    case CameraModelId::kDivision:
      return cunls_solver::CameraModel::kDivision;
    case CameraModelId::kSimpleFisheye:
      return cunls_solver::CameraModel::kSimpleFisheye;
    case CameraModelId::kFisheye:
      return cunls_solver::CameraModel::kFisheye;
    case CameraModelId::kFOV:
      return cunls_solver::CameraModel::kFOV;
    case CameraModelId::kEquirectangular:
      return cunls_solver::CameraModel::kEquirectangular;
    case CameraModelId::kSkewedPinhole:
      return cunls_solver::CameraModel::kSkewedPinhole;
    default:
      return std::nullopt;
  }
}

// Keep the GPU coordinates close to the origin, including for georeferenced
// models. The reconstruction stays in its original frame throughout the solve.
struct LocalFrame {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  double radius = 1.0;

  Eigen::Vector3d LocalPoint(const Eigen::Vector3d& xyz) const {
    return (xyz - center) / radius;
  }

  Matrix34 LocalPose(const Rigid3d& pose) const {
    Matrix34 matrix = pose.ToMatrix();
    matrix.col(3) = (pose * center) / radius;
    return matrix;
  }

  Matrix34 LocalSensorFromRig(const Rigid3d& sensor_from_rig) const {
    Matrix34 matrix = sensor_from_rig.ToMatrix();
    matrix.col(3) /= radius;
    return matrix;
  }
};

struct CandidateState {
  std::vector<Rigid3d> poses;
  std::vector<Rigid3d> sensor_from_rig;
  std::vector<Eigen::Vector3d> points;
  double cost = std::numeric_limits<double>::infinity();
  size_t num_invalid = 0;
};

struct WorldPositionPrior {
  int pose;
  int sensor_from_rig;
  Eigen::Vector3d position;
  Eigen::Matrix3d sqrt_info;
};

// Computes a percentile-based bounding span and median center so that a single
// distant outlier 3D point cannot destroy FP32 conditioning.
LocalFrame ComputeRobustLocalFrame(const std::vector<Eigen::Vector3d*>& points,
                                   const std::vector<Rigid3d*>& poses,
                                   const std::vector<Rigid3d>& external_poses) {
  LocalFrame frame;
  auto compute_span = [](const auto& coords_fn,
                         const size_t count,
                         Eigen::Vector3d* center,
                         double* extent) {
    if (count == 0) {
      return false;
    }
    constexpr double kMinPercentile = 0.2;
    constexpr double kMaxPercentile = 0.8;
    Eigen::Vector3d lo, hi, mid;
    std::vector<double> values;
    values.reserve(count);
    for (int d = 0; d < 3; ++d) {
      values.clear();
      for (size_t i = 0; i < count; ++i) {
        const double v = coords_fn(i, d);
        if (std::isfinite(v)) {
          values.push_back(v);
        }
      }
      if (values.empty()) {
        return false;
      }
      const size_t n = values.size();
      const size_t lo_idx =
          static_cast<size_t>(std::floor(kMinPercentile * (n - 1)));
      const size_t mid_idx = n / 2;
      const size_t hi_idx =
          static_cast<size_t>(std::ceil(kMaxPercentile * (n - 1)));
      std::nth_element(values.begin(), values.begin() + lo_idx, values.end());
      lo[d] = values[lo_idx];
      std::nth_element(
          values.begin() + lo_idx, values.begin() + mid_idx, values.end());
      mid[d] = values[mid_idx];
      std::nth_element(
          values.begin() + mid_idx, values.begin() + hi_idx, values.end());
      hi[d] = values[hi_idx];
    }
    *center = mid;
    *extent = (hi - lo).norm();
    return std::isfinite(*extent) && center->allFinite();
  };

  Eigen::Vector3d pt_center = Eigen::Vector3d::Zero();
  double pt_extent = 0.0;
  const bool has_valid_pts =
      compute_span([&](size_t i, int d) { return (*points[i])[d]; },
                   points.size(),
                   &pt_center,
                   &pt_extent);
  if (has_valid_pts) {
    frame.center = pt_center;
    if (pt_extent > 0.0) {
      frame.radius = pt_extent;
      return frame;
    }
  }
  Eigen::Vector3d cam_center = Eigen::Vector3d::Zero();
  double cam_extent = 0.0;
  const size_t total_poses = poses.size();
  auto pose_origin = [&](size_t i, int d) {
    const Rigid3d& p = poses[i] ? *poses[i] : external_poses[i];
    return p.TgtOriginInSrc()[d];
  };
  if (compute_span(pose_origin, total_poses, &cam_center, &cam_extent)) {
    if (!has_valid_pts) {
      frame.center = cam_center;
    }
    if (cam_extent > 0.0) {
      frame.radius = cam_extent;
    }
  }
  return frame;
}

// Only commit after evaluating the proposed parameters in COLMAP's original
// double precision, including camera extra-parameter and position priors.
struct Problem {
  cunls_solver::Scene scene;
  // Non-null for configured frame poses; nullptr for frozen external-image
  // snapshots (whose Rigid3d lives in `external_poses[i]`).
  std::vector<Rigid3d*> poses;
  std::vector<Rigid3d> external_poses;
  // Index 0 is nullptr (fixed identity for reference sensors).
  std::vector<Rigid3d*> sensor_from_rig_ptrs{nullptr};
  std::vector<Camera*> cameras;
  std::vector<Eigen::Vector3d*> points;
  std::vector<WorldPositionPrior> position_priors;
  LocalFrame frame;
  bool clamped_initial_cameras = false;

  const Rigid3d& OriginalPose(const size_t i) const {
    return poses[i] != nullptr ? *poses[i] : external_poses[i];
  }

  void Normalize() {
    frame = ComputeRobustLocalFrame(points, poses, external_poses);
    for (size_t i = 0; i < points.size(); ++i) {
      Eigen::Map<Eigen::Vector3d>(scene.points[i].xyz.data()) =
          frame.LocalPoint(*points[i]);
    }
    for (size_t i = 0; i < poses.size(); ++i) {
      Eigen::Map<Matrix34>(scene.poses[i].matrix.data()) =
          frame.LocalPose(OriginalPose(i));
    }
    for (size_t i = 1; i < sensor_from_rig_ptrs.size(); ++i) {
      Eigen::Map<Matrix34>(scene.sensor_from_rig[i].matrix.data()) =
          frame.LocalSensorFromRig(*sensor_from_rig_ptrs[i]);
    }
    scene.position_priors.resize(position_priors.size());
    for (size_t i = 0; i < position_priors.size(); ++i) {
      const auto& src = position_priors[i];
      auto& dst = scene.position_priors[i];
      dst.pose = src.pose;
      dst.sensor_from_rig = src.sensor_from_rig;
      Eigen::Map<Eigen::Vector3d>(dst.position.data()) =
          frame.LocalPoint(src.position);
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          dst.sqrt_info.data()) = frame.radius * src.sqrt_info;
    }
  }

  Rigid3d WorldPose(const size_t i) const {
    const Rigid3d& orig_pose = OriginalPose(i);
    if (poses[i] == nullptr) {
      return orig_pose;
    }
    const auto& pose = scene.poses[i];
    const Eigen::Map<const Matrix34> matrix(pose.matrix.data());
    const Matrix34 original = frame.LocalPose(orig_pose);
    if (matrix == original) {
      return orig_pose;
    }
    Rigid3d result = Rigid3d::FromMatrix(matrix);
    if (!pose.refine_rotation ||
        matrix.leftCols<3>() == original.leftCols<3>()) {
      result.rotation() = orig_pose.rotation();
    }
    result.translation() =
        frame.radius * matrix.col(3) - result.rotation() * frame.center;
    return result;
  }

  Rigid3d WorldSensorFromRig(const size_t i) const {
    if (i == 0) {
      return Rigid3d();
    }
    const auto& sfr = scene.sensor_from_rig[i];
    const Eigen::Map<const Matrix34> matrix(sfr.matrix.data());
    const Matrix34 original =
        frame.LocalSensorFromRig(*sensor_from_rig_ptrs[i]);
    if (matrix == original) {
      return *sensor_from_rig_ptrs[i];
    }
    Rigid3d result = Rigid3d::FromMatrix(matrix);
    if (!sfr.refine_rotation ||
        matrix.leftCols<3>() == original.leftCols<3>()) {
      result.rotation() = sensor_from_rig_ptrs[i]->rotation();
    }
    result.translation() = frame.radius * matrix.col(3);
    return result;
  }

  Eigen::Vector3d WorldPoint(const size_t i) const {
    const Eigen::Map<const Eigen::Vector3d> xyz(scene.points[i].xyz.data());
    if (scene.points[i].fixed || xyz == frame.LocalPoint(*points[i])) {
      return *points[i];
    }
    return frame.radius * xyz + frame.center;
  }

  CandidateState EvaluateCandidate(
      const ceres::LossFunction* reprojection_loss,
      const ceres::LossFunction* position_prior_loss) const {
    CandidateState state;
    state.poses.reserve(poses.size());
    for (size_t i = 0; i < poses.size(); ++i) {
      state.poses.push_back(WorldPose(i));
    }
    state.sensor_from_rig.reserve(sensor_from_rig_ptrs.size());
    for (size_t i = 0; i < sensor_from_rig_ptrs.size(); ++i) {
      state.sensor_from_rig.push_back(WorldSensorFromRig(i));
    }
    state.points.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
      state.points.push_back(WorldPoint(i));
    }

    double cost = 0.0;
    std::vector<std::vector<double>> cam_params(scene.cameras.size());
    for (size_t i = 0; i < scene.cameras.size(); ++i) {
      const CameraModelId model_id = cameras[i]->model_id;
      const auto& cam = scene.cameras[i];
      cam_params[i].assign(cam.params.begin(),
                           cam.params.begin() + cam.num_params);
      if (cam.has_bounds) {
        for (int j = 0; j < cam.num_params; ++j) {
          if (cam.refine[j]) {
            cam_params[i][j] = std::clamp(
                cam_params[i][j], cam.lower_bounds[j], cam.upper_bounds[j]);
          }
        }
      }
      for (const size_t f_idx : CameraModelFocalLengthIdxs(model_id)) {
        if (!(cam_params[i][f_idx] > 0.0)) {
          return state;
        }
      }
    }
    for (const auto& prior : scene.priors) {
      const double residual =
          prior.weight *
          (cam_params[prior.camera][prior.param_idx] - prior.target);
      cost += residual * residual;
    }
    for (const auto& prior : position_priors) {
      const Rigid3d cam_from_world =
          prior.sensor_from_rig > 0
              ? (state.sensor_from_rig[prior.sensor_from_rig] *
                 state.poses[prior.pose])
              : state.poses[prior.pose];
      const Eigen::Vector3d err =
          prior.position - cam_from_world.TgtOriginInSrc();
      const double sq_err = (prior.sqrt_info * err).squaredNorm();
      if (position_prior_loss != nullptr) {
        double rho[3];
        position_prior_loss->Evaluate(sq_err, rho);
        cost += rho[0];
      } else {
        cost += sq_err;
      }
    }
    for (const auto& obs : scene.observations) {
      const Eigen::Vector3d rig_xyz =
          state.poses[obs.pose] * state.points[obs.point];
      const Eigen::Vector3d cam_xyz =
          obs.sensor_from_rig > 0
              ? (state.sensor_from_rig[obs.sensor_from_rig] * rig_xyz)
              : rig_xyz;
      const CameraModelId model_id = cameras[obs.camera]->model_id;
      const std::vector<double>& params = cam_params[obs.camera];
      // Match GPU kMinDepth (1e-6 in normalized frame) so FP64 verification
      // agrees with the solver near the cheirality boundary.
      if (CameraModelIsPerspective(model_id) &&
          !(cam_xyz.z() >= 1e-6 * frame.radius)) {
        ++state.num_invalid;
        continue;
      }
      const std::optional<Eigen::Vector2d> proj =
          CameraModelImgFromCam(model_id, params, cam_xyz);
      if (!proj.has_value()) {
        // Count invalid (e.g. behind-camera) projections rather than rejecting
        // the entire solve; Solve() ensures the optimized state never creates
        // more invalid projections than the initial state.
        ++state.num_invalid;
        continue;
      }
      double dx = proj->x() - obs.x;
      const double dy = proj->y() - obs.y;
      if (model_id == CameraModelId::kEquirectangular) {
        dx = camera_kernels::WrapEquirectangularHorizontalSeam(params[0], dx);
      }
      const double sq_err = dx * dx + dy * dy;
      if (reprojection_loss != nullptr) {
        double rho[3];
        reprojection_loss->Evaluate(sq_err, rho);
        cost += rho[0];
      } else {
        cost += sq_err;
      }
    }
    state.cost = 0.5 * cost;
    return state;
  }

  void CommitClampedCameras() const {
    for (size_t i = 0; i < cameras.size(); ++i) {
      const auto& cam = scene.cameras[i];
      for (int j = 0; j < cam.num_params; ++j) {
        double val = cam.params[j];
        if (cam.has_bounds && cam.refine[j]) {
          val = std::clamp(val, cam.lower_bounds[j], cam.upper_bounds[j]);
        }
        cameras[i]->params[j] = val;
      }
    }
  }

  void Commit(const CandidateState& candidate) const {
    for (size_t i = 0; i < poses.size(); ++i) {
      if (poses[i] != nullptr) {
        *poses[i] = candidate.poses[i];
      }
    }
    for (size_t i = 1; i < sensor_from_rig_ptrs.size(); ++i) {
      if (scene.sensor_from_rig[i].refine_rotation ||
          scene.sensor_from_rig[i].refine_translation) {
        *sensor_from_rig_ptrs[i] = candidate.sensor_from_rig[i];
      }
    }
    CommitClampedCameras();
    for (size_t i = 0; i < points.size(); ++i) {
      *points[i] = candidate.points[i];
    }
  }
};

void CheckImageConsistency(const image_t image_id,
                           const Reconstruction& reconstruction) {
  THROW_CHECK(reconstruction.ExistsImage(image_id));
  const Image& image = reconstruction.Image(image_id);
  THROW_CHECK(reconstruction.ExistsCamera(image.CameraId()));
  const Camera* camera_ptr = image.CameraPtr();
  THROW_CHECK_EQ(camera_ptr, &reconstruction.Camera(image.CameraId()));
  THROW_CHECK(reconstruction.ExistsFrame(image.FrameId()));
  const Frame* frame_ptr = image.FramePtr();
  THROW_CHECK_EQ(frame_ptr, &reconstruction.Frame(image.FrameId()));
  THROW_CHECK(reconstruction.ExistsRig(frame_ptr->RigId()));
  const Rig* rig_ptr = frame_ptr->RigPtr();
  THROW_CHECK_EQ(rig_ptr, &reconstruction.Rig(frame_ptr->RigId()));
  THROW_CHECK(frame_ptr->HasDataId(image.DataId()));
  THROW_CHECK(rig_ptr->HasSensor(camera_ptr->SensorId()));
  THROW_CHECK(frame_ptr->HasPose());
}

std::array<bool, cunls_solver::kMaxCameraParams> BuildRefineMask(
    const BundleAdjustmentOptions& options,
    const Camera& camera,
    const bool constant_camera) {
  std::array<bool, cunls_solver::kMaxCameraParams> refine{};
  if (constant_camera) {
    return refine;
  }
  if (options.refine_focal_length) {
    for (const size_t idx : camera.FocalLengthIdxs()) {
      refine[idx] = true;
    }
  }
  if (options.refine_principal_point) {
    for (const size_t idx : camera.PrincipalPointIdxs()) {
      refine[idx] = true;
    }
  }
  if (options.refine_extra_params) {
    for (const size_t idx : camera.ExtraParamsIdxs()) {
      refine[idx] = true;
    }
  }
  for (const size_t idx : camera.MetaDataParamsIdxs()) {
    refine[idx] = false;
  }
  return refine;
}

bool HasSufficientTrackLength(const Point3D& point,
                              const BundleAdjustmentOptions& options) {
  return options.min_track_length <= 0 ||
         static_cast<int>(point.track.Length()) >= options.min_track_length;
}

Problem BuildProblem(const BundleAdjustmentOptions& options,
                     const BundleAdjustmentConfig& config,
                     Reconstruction& reconstruction,
                     const std::vector<PosePrior>& active_pose_priors) {
  Problem problem;
  auto& scene = problem.scene;

  // Count active observations per 3D point across configured images and
  // external track observations of explicitly added variable/constant points.
  FlatHashMap<point3D_t, size_t> point_num_observations;
  FlatHashSet<sensor_t> active_sensor_ids;
  std::vector<image_t> image_ids(config.Images().begin(),
                                 config.Images().end());
  std::sort(image_ids.begin(), image_ids.end());

  std::vector<point3D_t> variable_point_ids(config.VariablePoints().begin(),
                                            config.VariablePoints().end());
  std::sort(variable_point_ids.begin(), variable_point_ids.end());
  std::vector<point3D_t> constant_point_ids(config.ConstantPoints().begin(),
                                            config.ConstantPoints().end());
  std::sort(constant_point_ids.begin(), constant_point_ids.end());

  for (const image_t id : image_ids) {
    CheckImageConsistency(id, reconstruction);
    const Image& image = reconstruction.Image(id);
    const Camera& camera = *image.CameraPtr();
    if (!ToCuNLSCameraModel(camera.model_id).has_value() ||
        !camera.VerifyParams()) {
      throw std::invalid_argument("Unsupported camera model for cuNLS: " +
                                  camera.ModelName());
    }
    bool image_has_obs = false;
    for (const Point2D& observation : image.Points2D()) {
      if (!observation.HasPoint3D() ||
          config.IsIgnoredPoint(observation.point3D_id)) {
        continue;
      }
      THROW_CHECK(reconstruction.ExistsPoint3D(observation.point3D_id));
      const Point3D& point = reconstruction.Point3D(observation.point3D_id);
      THROW_CHECK_GT(point.track.Length(), 1);
      if (!HasSufficientTrackLength(point, options)) {
        continue;
      }
      point_num_observations[observation.point3D_id] += 1;
      image_has_obs = true;
    }
    if (image_has_obs) {
      active_sensor_ids.insert(image.CameraPtr()->SensorId());
    }
  }
  for (const PosePrior& pose_prior : active_pose_priors) {
    const Image& image = reconstruction.Image(pose_prior.corr_data_id.id);
    const Frame& frame = *image.FramePtr();
    if (options.refine_rig_from_world &&
        !config.HasConstantRigFromWorldPose(frame.FrameId())) {
      active_sensor_ids.insert(image.CameraPtr()->SensorId());
    }
  }

  auto count_external = [&](const point3D_t point_id) {
    THROW_CHECK(!config.IsIgnoredPoint(point_id));
    THROW_CHECK(reconstruction.ExistsPoint3D(point_id));
    const Point3D& point = reconstruction.Point3D(point_id);
    THROW_CHECK_GT(point.track.Length(), 1);
    if (!HasSufficientTrackLength(point, options)) {
      return;
    }
    for (const auto& el : point.track.Elements()) {
      if (config.HasImage(el.image_id)) {
        continue;
      }
      CheckImageConsistency(el.image_id, reconstruction);
      const Image& image = reconstruction.Image(el.image_id);
      THROW_CHECK_LT(el.point2D_idx, image.NumPoints2D());
      THROW_CHECK_EQ(image.Point2D(el.point2D_idx).point3D_id, point_id);
      const Camera& camera = *image.CameraPtr();
      if (!ToCuNLSCameraModel(camera.model_id).has_value() ||
          !camera.VerifyParams()) {
        throw std::invalid_argument("Unsupported camera model for cuNLS: " +
                                    camera.ModelName());
      }
      point_num_observations[point_id] += 1;
    }
    THROW_CHECK_LE(point_num_observations[point_id], point.track.Length());
  };
  for (const point3D_t point_id : variable_point_ids) {
    count_external(point_id);
  }
  for (const point3D_t point_id : constant_point_ids) {
    count_external(point_id);
  }
  for (const auto& [point_id, count] : point_num_observations) {
    THROW_CHECK_LE(count, reconstruction.Point3D(point_id).track.Length());
  }

  FlatHashMap<frame_t, int> frame_indices;
  FlatHashMap<image_t, int> external_pose_indices;
  FlatHashMap<camera_t, int> camera_indices;
  FlatHashMap<point3D_t, int> point_indices;
  FlatHashMap<std::pair<rig_t, sensor_t>, int, PairHash> sfr_indices;

  auto get_or_create_pose = [&](Frame& frame, const bool variable_pose) -> int {
    const auto [it, inserted] = frame_indices.try_emplace(
        frame.FrameId(), static_cast<int>(scene.poses.size()));
    if (inserted) {
      auto& pose = scene.poses.emplace_back();
      pose.refine_rotation =
          variable_pose && !options.constant_rig_from_world_rotation;
      pose.refine_translation = variable_pose;
      problem.poses.push_back(&frame.RigFromWorld());
      problem.external_poses.emplace_back();
    }
    return it->second;
  };

  // External observations snapshot a constant cam_from_world (matching Ceres),
  // never sharing or mutating configured frame poses or sensor_from_rig states.
  auto get_or_create_external_pose = [&](const Image& image) -> int {
    const auto [it, inserted] = external_pose_indices.try_emplace(
        image.ImageId(), static_cast<int>(scene.poses.size()));
    if (inserted) {
      auto& pose = scene.poses.emplace_back();
      pose.refine_rotation = false;
      pose.refine_translation = false;
      problem.poses.push_back(nullptr);
      Rigid3d cam_from_world = image.CamFromWorld();
      cam_from_world.rotation().normalize();
      problem.external_poses.push_back(cam_from_world);
    }
    return it->second;
  };

  auto prepare_camera_state = [&](const Camera& camera,
                                  const bool constant_camera,
                                  bool* clamped_out) -> cunls_solver::Camera {
    cunls_solver::Camera calib;
    calib.model = *ToCuNLSCameraModel(camera.model_id);
    calib.num_params = static_cast<int>(camera.params.size());
    for (int j = 0; j < calib.num_params; ++j) {
      calib.params[j] = camera.params[j];
    }
    calib.refine = BuildRefineMask(options, camera, constant_camera);
    const bool any_refined =
        std::any_of(calib.refine.begin(),
                    calib.refine.begin() + calib.num_params,
                    [](bool active) { return active; });
    if (any_refined &&
        ShouldBoundCameraParams(options.camera_bounds.mode, camera.model_id)) {
      const CameraParamBounds bounds =
          camera.ParamsBounds(options.camera_bounds.min_focal_length_ratio,
                              options.camera_bounds.max_focal_length_ratio,
                              options.camera_bounds.max_extra_param);
      std::vector<bool> is_const(calib.num_params, true);
      for (int j = 0; j < calib.num_params; ++j) {
        is_const[j] = !calib.refine[j];
      }
      ClampAndFreezeCameraParamBounds(
          bounds,
          span<double>(calib.params.data(), calib.num_params),
          is_const);
      calib.has_bounds = true;
      for (int j = 0; j < calib.num_params; ++j) {
        if (calib.params[j] != camera.params[j] && clamped_out != nullptr) {
          *clamped_out = true;
        }
        calib.refine[j] = !is_const[j];
        if (calib.refine[j]) {
          calib.lower_bounds[j] = bounds.lower[j];
          calib.upper_bounds[j] = bounds.upper[j];
        }
      }
    }
    return calib;
  };

  auto get_or_create_camera = [&](Camera& camera,
                                  const bool constant_camera) -> int {
    const auto [it, inserted] = camera_indices.try_emplace(
        camera.camera_id, static_cast<int>(scene.cameras.size()));
    if (inserted) {
      bool clamped = false;
      scene.cameras.push_back(
          prepare_camera_state(camera, constant_camera, &clamped));
      problem.clamped_initial_cameras =
          problem.clamped_initial_cameras || clamped;
      problem.cameras.push_back(&camera);
    }
    return it->second;
  };

  auto is_variable_sfr = [&](const Image& image) -> bool {
    if (image.IsRefInFrame() || !options.refine_sensor_from_rig) {
      return false;
    }
    const sensor_t sensor_id = image.CameraPtr()->SensorId();
    if (config.HasConstantSensorFromRigPose(sensor_id)) {
      return false;
    }
    // Keep sensor_from_rig constant when the rig's reference sensor is not
    // part of the problem, matching ParameterizeRigsAndFrames in Ceres BA.
    const Rig& rig = *image.FramePtr()->RigPtr();
    return active_sensor_ids.count(rig.RefSensorId()) != 0;
  };

  auto get_or_create_sfr = [&](Image& image, const bool variable_sfr) -> int {
    if (image.IsRefInFrame()) {
      return 0;
    }
    Frame& frame = *image.FramePtr();
    const sensor_t sensor_id = image.CameraPtr()->SensorId();
    const auto [it, inserted] = sfr_indices.try_emplace(
        {frame.RigId(), sensor_id},
        static_cast<int>(problem.sensor_from_rig_ptrs.size()));
    if (inserted) {
      Rigid3d& sfr = frame.RigPtr()->SensorFromRig(sensor_id);
      sfr.rotation().normalize();
      problem.sensor_from_rig_ptrs.push_back(&sfr);
      auto& pose = scene.sensor_from_rig.emplace_back();
      pose.refine_rotation = variable_sfr;
      pose.refine_translation = variable_sfr;
    } else if (variable_sfr) {
      auto& pose = scene.sensor_from_rig[it->second];
      pose.refine_rotation = true;
      pose.refine_translation = true;
    }
    return it->second;
  };

  auto is_point_fixed = [&](const point3D_t point_id) -> bool {
    if (!options.refine_points3D || config.HasConstantPoint(point_id)) {
      return true;
    }
    const Point3D& point = reconstruction.Point3D(point_id);
    const auto it = point_num_observations.find(point_id);
    return it == point_num_observations.end() ||
           it->second < point.track.Length();
  };

  auto get_or_create_point = [&](const point3D_t point_id,
                                 Point3D& point,
                                 const bool fixed_point) -> int {
    const auto [it, inserted] = point_indices.try_emplace(
        point_id, static_cast<int>(scene.points.size()));
    if (inserted) {
      scene.points.emplace_back().fixed = fixed_point;
      problem.points.push_back(&point.xyz);
    }
    return it->second;
  };

  // Add observations from configured images.
  for (const image_t id : image_ids) {
    Image& image = reconstruction.Image(id);
    Frame& frame = *image.FramePtr();
    frame.RigFromWorld().rotation().normalize();
    Camera& camera = *image.CameraPtr();
    const bool variable_pose =
        options.refine_rig_from_world &&
        !config.HasConstantRigFromWorldPose(frame.FrameId());
    const bool variable_sfr = is_variable_sfr(image);
    const bool constant_camera =
        config.HasConstantCamIntrinsics(camera.camera_id);

    // Prepare camera state (including singleton bound freezing) before deciding
    // whether an observation has any free DOFs, and commit clamped values even
    // if all parameters are frozen by singleton bounds.
    const int prepared_cam_idx = get_or_create_camera(camera, constant_camera);
    const auto& cam_refine = scene.cameras[prepared_cam_idx].refine;
    const bool fixed_camera = std::none_of(
        cam_refine.begin(),
        cam_refine.begin() + scene.cameras[prepared_cam_idx].num_params,
        [](bool active) { return active; });

    int pose_index = -1;
    int sfr_index = -1;
    for (const Point2D& observation : image.Points2D()) {
      const point3D_t point_id = observation.point3D_id;
      if (!observation.HasPoint3D() || config.IsIgnoredPoint(point_id)) {
        continue;
      }
      Point3D& point = reconstruction.Point3D(point_id);
      if (!HasSufficientTrackLength(point, options)) {
        continue;
      }
      const bool fixed_point = is_point_fixed(point_id);
      if (fixed_point && !variable_pose && fixed_camera && !variable_sfr) {
        continue;
      }
      if (pose_index < 0) {
        pose_index = get_or_create_pose(frame, variable_pose);
        sfr_index = get_or_create_sfr(image, variable_sfr);
      }
      const int point_index = get_or_create_point(point_id, point, fixed_point);
      scene.observations.push_back({pose_index,
                                    prepared_cam_idx,
                                    point_index,
                                    sfr_index,
                                    observation.xy.x(),
                                    observation.xy.y()});
    }
  }

  // Add external track observations for explicitly configured points.
  auto add_external_observations = [&](const point3D_t point_id) {
    Point3D& point = reconstruction.Point3D(point_id);
    if (!HasSufficientTrackLength(point, options)) {
      return;
    }
    const bool fixed_point = is_point_fixed(point_id);
    for (const auto& el : point.track.Elements()) {
      if (config.HasImage(el.image_id)) {
        continue;
      }
      Image& image = reconstruction.Image(el.image_id);
      Camera& camera = *image.CameraPtr();
      // External frames and external-only cameras are frozen; if the camera
      // was already added by a configured image, keep its configured mask.
      const auto cam_it = camera_indices.find(camera.camera_id);
      bool camera_is_fixed = true;
      if (cam_it != camera_indices.end()) {
        const auto& cam = scene.cameras[cam_it->second];
        camera_is_fixed = std::none_of(cam.refine.begin(),
                                       cam.refine.begin() + cam.num_params,
                                       [](bool active) { return active; });
      }
      if (fixed_point && camera_is_fixed) {
        continue;
      }
      const int camera_index =
          cam_it != camera_indices.end()
              ? cam_it->second
              : get_or_create_camera(camera, /*constant_camera=*/true);
      const int pose_index = get_or_create_external_pose(image);
      const int point_index = get_or_create_point(point_id, point, fixed_point);
      const Point2D& point2D = image.Point2D(el.point2D_idx);
      scene.observations.push_back({pose_index,
                                    camera_index,
                                    point_index,
                                    /*sensor_from_rig=*/0,
                                    point2D.xy.x(),
                                    point2D.xy.y()});
    }
  };
  for (const point3D_t point_id : variable_point_ids) {
    add_external_observations(point_id);
  }
  for (const point3D_t point_id : constant_point_ids) {
    add_external_observations(point_id);
  }

  // Add camera position priors (including images without visual observations).
  for (const PosePrior& pose_prior : active_pose_priors) {
    Image& image = reconstruction.Image(pose_prior.corr_data_id.id);
    Frame& frame = *image.FramePtr();
    frame.RigFromWorld().rotation().normalize();
    const bool variable_pose =
        options.refine_rig_from_world &&
        !config.HasConstantRigFromWorldPose(frame.FrameId());
    const bool variable_sfr = is_variable_sfr(image);
    if (!variable_pose && !variable_sfr) {
      continue;
    }
    const int pose_index = get_or_create_pose(frame, variable_pose);
    const int sfr_index = get_or_create_sfr(image, variable_sfr);
    problem.position_priors.push_back({pose_index,
                                       sfr_index,
                                       pose_prior.position,
                                       internal::ComputeLeftSqrtInformation<3>(
                                           pose_prior.position_covariance)});
  }

  // Add soft Gaussian priors on variable perspective extra parameters using
  // the same policy helper as Ceres BA (with clamped focal lengths).
  const double base_weight = options.camera_prior.extra_params_weight;
  if (options.refine_extra_params && base_weight > 0.0) {
    for (int cam_idx = 0; cam_idx < static_cast<int>(scene.cameras.size());
         ++cam_idx) {
      const Camera& camera = *problem.cameras[cam_idx];
      const auto& calib = scene.cameras[cam_idx];
      std::vector<bool> is_const(calib.num_params, true);
      for (int j = 0; j < calib.num_params; ++j) {
        is_const[j] = !calib.refine[j];
      }
      double clamped_mean_focal = 0.0;
      const auto focal_idxs = camera.FocalLengthIdxs();
      for (const size_t idx : focal_idxs) {
        clamped_mean_focal += calib.params[idx];
      }
      if (!focal_idxs.empty()) {
        clamped_mean_focal /= static_cast<double>(focal_idxs.size());
      }
      CameraParamBounds bounds;
      if (calib.has_bounds) {
        bounds.lower.assign(calib.lower_bounds.begin(),
                            calib.lower_bounds.begin() + calib.num_params);
        bounds.upper.assign(calib.upper_bounds.begin(),
                            calib.upper_bounds.begin() + calib.num_params);
      }
      for (const CameraExtraParamPrior& prior : ComputeCameraExtraParamPriors(
               camera.model_id,
               camera.width,
               camera.height,
               clamped_mean_focal,
               base_weight,
               is_const,
               calib.has_bounds ? &bounds : nullptr)) {
        scene.priors.push_back(
            {cam_idx, prior.idx, prior.weight, prior.target});
      }
    }
  }

  return problem;
}

class CuNLSBundleAdjuster final : public BundleAdjuster {
 public:
  CuNLSBundleAdjuster(const BundleAdjustmentOptions& options,
                      const BundleAdjustmentConfig& config,
                      Reconstruction& reconstruction,
                      const BundleAdjustmentPriors& priors)
      : BundleAdjuster(options, config), reconstruction_(reconstruction) {
    for (const image_t image_id : config_.Images()) {
      CheckImageConsistency(image_id, reconstruction_);
    }
    active_pose_priors_ = AlignReconstructionToPosePositionPriors(
        options_, config_, reconstruction_, priors.pose_priors);
  }

  std::optional<Sim3d> NormalizedFromMetric() const override {
    if (active_pose_priors_.empty()) {
      return std::nullopt;
    }
    return Sim3d();
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    auto summary = std::make_shared<BundleAdjustmentSummary>();
    if (options_.check_if_stopped && options_.check_if_stopped()) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_SUCCESS;
      return summary;
    }
    Problem problem =
        BuildProblem(options_, config_, reconstruction_, active_pose_priors_);
    const auto& scene = problem.scene;
    if (scene.observations.empty() && problem.position_priors.empty()) {
      if (problem.clamped_initial_cameras) {
        problem.CommitClampedCameras();
      }
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      return summary;
    }
    summary->num_reprojection_observations =
        static_cast<int>(scene.observations.size());
    summary->num_residuals =
        2 * summary->num_reprojection_observations +
        static_cast<int>(scene.priors.size()) +
        3 * static_cast<int>(problem.position_priors.size());

    problem.Normalize();
    const std::unique_ptr<ceres::LossFunction> reprojection_loss =
        scene.observations.empty()
            ? nullptr
            : CreateCeresLossFunction(options_.cunls->loss_function_type,
                                      options_.cunls->loss_function_scale,
                                      options_.cunls->loss_function_weight);
    const std::unique_ptr<ceres::LossFunction> position_prior_loss =
        problem.position_priors.empty()
            ? nullptr
            : CreateCeresLossFunction(
                  options_.cunls->prior_position_loss_function_type,
                  options_.cunls->prior_position_loss_scale);
    const CandidateState initial = problem.EvaluateCandidate(
        reprojection_loss.get(), position_prior_loss.get());
    const double initial_cost = initial.cost;
    THROW_CHECK(std::isfinite(initial_cost))
        << "Invalid initial cuNLS projection";

    const std::vector<int> gpu_indices =
        CSVToVector<int>(options_.cunls->gpu_index);
    THROW_CHECK_GT(gpu_indices.size(), 0);
    const int device =
        gpu_indices[0] >= 0 ? gpu_indices[0] : FindBestCudaDevice();

    cunls_solver::SolveOptions solve_options;
    solve_options.device = device;
    solve_options.max_iterations = options_.cunls->max_num_iterations;
    solve_options.loss_type =
        ToCuNLSLossType(options_.cunls->loss_function_type);
    solve_options.loss_scale = options_.cunls->loss_function_scale;
    solve_options.loss_weight = options_.cunls->loss_function_weight;
    solve_options.prior_position_loss_type =
        ToCuNLSLossType(options_.cunls->prior_position_loss_function_type);
    solve_options.prior_position_loss_scale =
        options_.cunls->prior_position_loss_scale;
    const auto result = cunls_solver::Solve(solve_options, problem.scene);
    if (options_.check_if_stopped && options_.check_if_stopped()) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_SUCCESS;
      return summary;
    }
    if (!result.success) {
      LOG(ERROR) << "cuNLS solve failed: " << result.message;
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      return summary;
    }

    const CandidateState candidate = problem.EvaluateCandidate(
        reprojection_loss.get(), position_prior_loss.get());
    const double final_cost = candidate.cost;
    // At or near a stationary point, rounding to FP32 can make a step slightly
    // worse in FP64. Never commit a non-improving step or one that creates more
    // behind-camera observations than the initial state.
    const bool valid_cheirality = candidate.num_invalid <= initial.num_invalid;
    const bool improved = valid_cheirality && final_cost < initial_cost;
    if (improved) {
      problem.Commit(candidate);
    } else if (!valid_cheirality || !std::isfinite(final_cost) ||
               final_cost - initial_cost >
                   std::max(1e-9, 1e-5 * initial_cost)) {
      LOG(ERROR) << "cuNLS failed FP64 cost check: " << initial_cost << " -> "
                 << final_cost;
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      return summary;
    } else if (problem.clamped_initial_cameras) {
      problem.CommitClampedCameras();
    }

    summary->termination_type =
        result.converged ? BundleAdjustmentTerminationType::CONVERGENCE
                         : BundleAdjustmentTerminationType::NO_CONVERGENCE;
    LOG_IF(INFO, options_.print_summary)
        << "cuNLS: " << result.iterations << " iterations, FP64 cost "
        << initial_cost << " -> " << (improved ? final_cost : initial_cost)
        << (improved ? "" : " (retained original parameters)") << ", "
        << summary->BriefReport();
    return summary;
  }

 private:
  Reconstruction& reconstruction_;
  std::vector<PosePrior> active_pose_priors_;
};

}  // namespace
#endif  // COLMAP_CUNLS_ENABLED

std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  THROW_CHECK(options.backend == BundleAdjustmentBackend::CUNLS);
#ifdef COLMAP_CUNLS_ENABLED
  return std::make_unique<CuNLSBundleAdjuster>(
      options, config, reconstruction, priors);
#else
  (void)priors;
  LOG(FATAL_THROW)
      << "cuNLS BA backend selected but COLMAP was built without "
         "CUNLS_ENABLED; rebuild with -DCUNLS_ENABLED=ON to use it";
  return nullptr;
#endif
}

}  // namespace colmap
