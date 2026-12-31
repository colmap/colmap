// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls.h"

#include "colmap/util/logging.h"
#include "colmap/util/misc.h"

#ifdef COLMAP_CUNLS_ENABLED
#include "colmap/estimators/bundle_adjustment_cunls_solver.h"
#include "colmap/sensor/models.h"
#include "colmap/util/cuda.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#endif

namespace colmap {

bool CuNLSBundleAdjustmentOptions::Check() const {
  const std::vector<int> gpu_indices = CSVToVector<int>(gpu_index);
  CHECK_OPTION_GT(gpu_indices.size(), 0);
  CHECK_OPTION_GE(gpu_indices[0], -1);
  CHECK_OPTION_GT(max_num_iterations, 0);
  return true;
}

#ifdef COLMAP_CUNLS_ENABLED
namespace {

using Matrix34 = Eigen::Matrix<double, 3, 4, Eigen::RowMajor>;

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
};

struct CandidateState {
  std::vector<Rigid3d> poses;
  std::vector<Eigen::Vector3d> points;
  double cost = std::numeric_limits<double>::infinity();
};

// Computes a percentile-based bounding span and median center so that a single
// distant outlier 3D point cannot destroy FP32 conditioning.
LocalFrame ComputeRobustLocalFrame(const std::vector<Eigen::Vector3d*>& points,
                                   const std::vector<Rigid3d*>& poses) {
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
    const size_t lo_idx =
        static_cast<size_t>(std::floor(kMinPercentile * (count - 1)));
    const size_t mid_idx = count / 2;
    const size_t hi_idx =
        static_cast<size_t>(std::ceil(kMaxPercentile * (count - 1)));
    Eigen::Vector3d lo, hi;
    std::vector<double> values(count);
    for (int d = 0; d < 3; ++d) {
      for (size_t i = 0; i < count; ++i) {
        values[i] = coords_fn(i, d);
      }
      std::nth_element(values.begin(), values.begin() + lo_idx, values.end());
      lo[d] = values[lo_idx];
      std::nth_element(
          values.begin() + lo_idx, values.begin() + mid_idx, values.end());
      (*center)[d] = values[mid_idx];
      std::nth_element(
          values.begin() + mid_idx, values.begin() + hi_idx, values.end());
      hi[d] = values[hi_idx];
    }
    *extent = (hi - lo).norm();
    return std::isfinite(*extent) && center->allFinite();
  };

  double extent = 0.0;
  if (!compute_span([&](size_t i, int d) { return (*points[i])[d]; },
                    points.size(),
                    &frame.center,
                    &extent)) {
    return frame;
  }
  if (extent > 1e-6) {
    frame.radius = extent;
    return frame;
  }
  Eigen::Vector3d cam_center = Eigen::Vector3d::Zero();
  double cam_extent = 0.0;
  if (compute_span(
          [&](size_t i, int d) { return poses[i]->TgtOriginInSrc()[d]; },
          poses.size(),
          &cam_center,
          &cam_extent) &&
      cam_extent > 1e-6) {
    frame.radius = cam_extent;
  }
  return frame;
}

// Only commit after evaluating the proposed parameters in COLMAP's original
// double precision, including the prior on the radial distortion coefficient.
struct Problem {
  cunls_solver::Scene scene;
  std::vector<Rigid3d*> poses;
  std::vector<Camera*> cameras;
  std::vector<Eigen::Vector3d*> points;
  LocalFrame frame;

  void Normalize() {
    frame = ComputeRobustLocalFrame(points, poses);
    for (size_t i = 0; i < points.size(); ++i) {
      Eigen::Map<Eigen::Vector3d>(scene.points[i].xyz.data()) =
          frame.LocalPoint(*points[i]);
    }
    for (size_t i = 0; i < poses.size(); ++i) {
      Eigen::Map<Matrix34>(scene.poses[i].matrix.data()) =
          frame.LocalPose(*poses[i]);
    }
  }

  Rigid3d WorldPose(const size_t i) const {
    const auto& pose = scene.poses[i];
    const Eigen::Map<const Matrix34> matrix(pose.matrix.data());
    const Matrix34 original = frame.LocalPose(*poses[i]);
    if (matrix == original) {
      return *poses[i];
    }
    Rigid3d result = Rigid3d::FromMatrix(matrix);
    if (!pose.refine_rotation ||
        matrix.leftCols<3>() == original.leftCols<3>()) {
      result.rotation() = poses[i]->rotation();
    }
    result.translation() =
        frame.radius * matrix.col(3) - result.rotation() * frame.center;
    return result;
  }

  Eigen::Vector3d WorldPoint(const size_t i) const {
    const Eigen::Map<const Eigen::Vector3d> xyz(scene.points[i].xyz.data());
    if (scene.points[i].fixed || xyz == frame.LocalPoint(*points[i])) {
      return *points[i];
    }
    return frame.radius * xyz + frame.center;
  }

  CandidateState EvaluateCandidate(const double prior_weight) const {
    CandidateState state;
    state.poses.reserve(poses.size());
    for (size_t i = 0; i < poses.size(); ++i) {
      state.poses.push_back(WorldPose(i));
    }
    state.points.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
      state.points.push_back(WorldPoint(i));
    }

    double cost = 0.0;
    for (const auto& camera : scene.cameras) {
      if (!(camera.params[0] > 0)) {
        return state;
      }
      if (camera.refine[3]) {
        const double prior = prior_weight * camera.params[3];
        cost += prior * prior;
      }
    }
    for (const auto& obs : scene.observations) {
      const Eigen::Vector3d xyz =
          state.poses[obs.pose] * state.points[obs.point];
      double x, y;
      if (!SimpleRadialCameraModel::ImgFromCam(
              scene.cameras[obs.camera].params.data(),
              xyz.x(),
              xyz.y(),
              xyz.z(),
              &x,
              &y)) {
        // A solution must not gain by moving points behind the camera.
        return state;
      }
      cost += (x - obs.x) * (x - obs.x) + (y - obs.y) * (y - obs.y);
    }
    state.cost = 0.5 * cost;
    return state;
  }

  void Commit(const CandidateState& candidate) const {
    for (size_t i = 0; i < poses.size(); ++i) {
      *poses[i] = candidate.poses[i];
    }
    for (size_t i = 0; i < cameras.size(); ++i) {
      const auto& params = scene.cameras[i].params;
      std::copy(params.begin(), params.end(), cameras[i]->params.begin());
    }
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

Problem BuildProblem(const BundleAdjustmentOptions& options,
                     const BundleAdjustmentConfig& config,
                     Reconstruction& reconstruction) {
  THROW_CHECK_EQ(config.NumImages(), reconstruction.NumRegImages())
      << "cuNLS requires a complete standalone BA problem";

  Problem problem;
  auto& scene = problem.scene;
  FlatHashMap<camera_t, int> camera_indices;
  FlatHashMap<point3D_t, int> point_indices;
  std::vector<size_t> num_observations;
  std::vector<image_t> image_ids(config.Images().begin(),
                                 config.Images().end());
  std::sort(image_ids.begin(), image_ids.end());

  for (const image_t id : image_ids) {
    CheckImageConsistency(id, reconstruction);
    Image& image = reconstruction.Image(id);
    THROW_CHECK(image.IsRefInFrame() &&
                image.FramePtr()->RigPtr()->NumSensors() == 1)
        << "cuNLS currently supports single-camera rigs only";
    Camera& camera = *image.CameraPtr();
    if (camera.model_id != SimpleRadialCameraModel::model_id ||
        !camera.VerifyParams()) {
      throw std::invalid_argument("cuNLS requires SIMPLE_RADIAL cameras");
    }

    const bool variable_pose =
        options.refine_rig_from_world &&
        !config.HasConstantRigFromWorldPose(image.FrameId());
    const bool variable_camera =
        !config.HasConstantCamIntrinsics(image.CameraId());
    const std::array<bool, 4> refine = {
        variable_camera && options.refine_focal_length,
        variable_camera && options.refine_principal_point,
        variable_camera && options.refine_principal_point,
        variable_camera && options.refine_extra_params};
    const bool fixed_camera = std::none_of(
        refine.begin(), refine.end(), [](bool active) { return active; });

    int pose_index = -1;
    int camera_index = -1;
    for (const Point2D& observation : image.Points2D()) {
      const point3D_t point_id = observation.point3D_id;
      if (!observation.HasPoint3D() || config.IsIgnoredPoint(point_id)) {
        continue;
      }
      THROW_CHECK(reconstruction.ExistsPoint3D(point_id));
      Point3D& point = reconstruction.Point3D(point_id);
      THROW_CHECK_GT(point.track.Length(), 1);
      if (static_cast<int>(point.track.Length()) < options.min_track_length) {
        continue;
      }
      const bool fixed_point =
          !options.refine_points3D || config.HasConstantPoint(point_id);
      if (fixed_point && !variable_pose && fixed_camera) {
        continue;
      }
      if (pose_index < 0) {
        pose_index = static_cast<int>(scene.poses.size());
        auto& pose = scene.poses.emplace_back();
        pose.refine_rotation =
            variable_pose && !options.constant_rig_from_world_rotation;
        pose.refine_translation = variable_pose;
        problem.poses.push_back(&image.FramePtr()->RigFromWorld());

        const auto [it, inserted] = camera_indices.try_emplace(
            image.CameraId(), static_cast<int>(scene.cameras.size()));
        camera_index = it->second;
        if (inserted) {
          auto& calibration = scene.cameras.emplace_back();
          std::copy(camera.params.begin(),
                    camera.params.end(),
                    calibration.params.begin());
          calibration.refine = refine;
          problem.cameras.push_back(&camera);
        }
      }
      const auto [it, inserted] = point_indices.try_emplace(
          point_id, static_cast<int>(scene.points.size()));
      if (inserted) {
        scene.points.emplace_back().fixed = fixed_point;
        problem.points.push_back(&point.xyz);
        num_observations.push_back(0);
      }
      ++num_observations[it->second];
      scene.observations.push_back({pose_index,
                                    camera_index,
                                    it->second,
                                    observation.xy.x(),
                                    observation.xy.y()});
    }
  }
  for (const auto& [id, index] : point_indices) {
    if (!scene.points[index].fixed) {
      THROW_CHECK_EQ(num_observations[index],
                     reconstruction.Point3D(id).track.Length())
          << "cuNLS requires complete tracks for variable points";
    }
  }
  return problem;
}

class CuNLSBundleAdjuster final : public BundleAdjuster {
 public:
  CuNLSBundleAdjuster(const BundleAdjustmentOptions& options,
                      const BundleAdjustmentConfig& config,
                      Reconstruction& reconstruction)
      : BundleAdjuster(options, config), reconstruction_(reconstruction) {}

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    auto summary = std::make_shared<BundleAdjustmentSummary>();
    if (options_.check_if_stopped && options_.check_if_stopped()) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_FAILURE;
      return summary;
    }
    Problem problem = BuildProblem(options_, config_, reconstruction_);
    const auto& scene = problem.scene;
    if (scene.observations.empty()) {
      summary->termination_type = BundleAdjustmentTerminationType::CONVERGENCE;
      return summary;
    }
    const double weight = options_.camera_prior.extra_params_weight;
    summary->num_reprojection_observations =
        static_cast<int>(scene.observations.size());
    summary->num_residuals = 2 * summary->num_reprojection_observations;
    if (weight > 0) {
      for (const auto& camera : scene.cameras) {
        summary->num_residuals += camera.refine[3];
      }
    }

    problem.Normalize();
    const double initial_cost = problem.EvaluateCandidate(weight).cost;
    THROW_CHECK(std::isfinite(initial_cost))
        << "Invalid initial cuNLS projection";

    const std::vector<int> gpu_indices =
        CSVToVector<int>(options_.cunls->gpu_index);
    THROW_CHECK_GT(gpu_indices.size(), 0);
    const int device =
        gpu_indices[0] >= 0 ? gpu_indices[0] : FindBestCudaDevice();

    const auto result = cunls_solver::Solve(
        {device, options_.cunls->max_num_iterations, weight}, problem.scene);
    if (options_.check_if_stopped && options_.check_if_stopped()) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_FAILURE;
      return summary;
    }
    if (!result.success) {
      LOG(ERROR) << "cuNLS solve failed: " << result.message;
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      return summary;
    }

    const CandidateState candidate = problem.EvaluateCandidate(weight);
    const double final_cost = candidate.cost;
    // At or near a stationary point, rounding to FP32 can make a step slightly
    // worse in FP64. Never commit a non-improving step, and report FAILURE if
    // the FP64 objective increased beyond rounding tolerance.
    const bool improved = final_cost < initial_cost;
    if (improved) {
      problem.Commit(candidate);
    } else if (!std::isfinite(final_cost) ||
               final_cost - initial_cost >
                   std::max(1e-9, 1e-5 * initial_cost)) {
      LOG(ERROR) << "cuNLS failed FP64 cost check: " << initial_cost << " -> "
                 << final_cost;
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      return summary;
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
};

}  // namespace
#endif  // COLMAP_CUNLS_ENABLED

std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  THROW_CHECK(options.backend == BundleAdjustmentBackend::CUNLS);
#ifdef COLMAP_CUNLS_ENABLED
  return std::make_unique<CuNLSBundleAdjuster>(options, config, reconstruction);
#else
  LOG(FATAL_THROW)
      << "cuNLS BA backend selected but COLMAP was built without "
         "CUNLS_ENABLED; rebuild with -DCUNLS_ENABLED=ON to use it";
  return nullptr;
#endif
}

}  // namespace colmap
