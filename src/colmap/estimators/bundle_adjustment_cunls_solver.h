// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace colmap::cunls_solver {

// The CUDA translation unit does not need COLMAP's host scene dependencies.
// All indices are local to this solve, with one Camera per shared calibration.
constexpr int kMaxCameraParams = 16;

// Matches colmap::CameraModelId values for all COLMAP camera models.
enum class CameraModel : int {
  kSimplePinhole = 0,
  kPinhole = 1,
  kSimpleRadial = 2,
  kRadial = 3,
  kOpenCV = 4,
  kOpenCVFisheye = 5,
  kFullOpenCV = 6,
  kFOV = 7,
  kSimpleRadialFisheye = 8,
  kRadialFisheye = 9,
  kThinPrismFisheye = 10,
  kRadTanThinPrismFisheye = 11,
  kSimpleDivision = 12,
  kDivision = 13,
  kSimpleFisheye = 14,
  kFisheye = 15,
  kEUCM = 16,
  kEquirectangular = 17,
  kSkewedPinhole = 18,
};

struct Pose {
  // Row-major 3x4 rig_from_world.
  std::array<double, 12> matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  bool refine_rotation = true;
  bool refine_translation = true;
};

struct Camera {
  CameraModel model = CameraModel::kSimpleRadial;
  int num_params = 4;
  std::array<double, kMaxCameraParams> params{};
  std::array<bool, kMaxCameraParams> refine{};
  bool has_bounds = false;
  std::array<double, kMaxCameraParams> lower_bounds{};
  std::array<double, kMaxCameraParams> upper_bounds{};

  Camera() {
    lower_bounds.fill(-std::numeric_limits<double>::infinity());
    upper_bounds.fill(std::numeric_limits<double>::infinity());
  }
};

struct Point {
  std::array<double, 3> xyz{};
  bool fixed = false;
};

struct Observation {
  int pose;
  int camera;
  int point;
  // Index into Scene::sensor_from_rig (0 is identity).
  int sensor_from_rig = 0;
  double x;
  double y;
};

struct ExtraParamPrior {
  int camera;
  int param_idx;
  double weight;
  double target;
};

struct PositionPrior {
  int pose;
  // Index into Scene::sensor_from_rig (0 is identity).
  int sensor_from_rig = 0;
  // Prior camera position in local normalized coordinates.
  std::array<double, 3> position{};
  // Row-major 3x3 left square-root information matrix scaled to local coords.
  std::array<double, 9> sqrt_info{};
};

struct Scene {
  std::vector<Pose> poses;
  // Row-major 3x4 sensor_from_rig transforms (index 0 = fixed identity).
  std::vector<Pose> sensor_from_rig{{}};
  std::vector<Camera> cameras;
  std::vector<Point> points;
  std::vector<Observation> observations;
  std::vector<ExtraParamPrior> priors;
  std::vector<PositionPrior> position_priors;

  Scene() {
    sensor_from_rig[0].refine_rotation = false;
    sensor_from_rig[0].refine_translation = false;
  }
};

enum class LossFunctionType : int {
  kTrivial = 0,
  kSoftL1 = 1,
  kCauchy = 2,
  kHuber = 3,
  kGemanMcClure = 4,
};

struct SolveOptions {
  int device = 0;
  int max_iterations = 50;
  LossFunctionType loss_type = LossFunctionType::kTrivial;
  double loss_scale = 1.0;
  double loss_weight = 1.0;
  LossFunctionType prior_position_loss_type = LossFunctionType::kTrivial;
  double prior_position_loss_scale = 1.0;
};

struct SolveResult {
  bool success = false;
  bool converged = false;
  std::string message;
  int iterations = 0;
  double initial_cost = 0;
  double final_cost = 0;
};

// On failure, leaves the input scene untouched. The caller checks the
// candidate in double precision before accepting it into the reconstruction.
SolveResult Solve(const SolveOptions& options, Scene& scene);

}  // namespace colmap::cunls_solver
