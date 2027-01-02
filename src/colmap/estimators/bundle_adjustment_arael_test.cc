// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_arael.h"

#include "colmap/estimators/bundle_adjustment_arael_internal.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/solvers/similarity_transform.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/random.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ba_problem.hpp>
#include <gtest/gtest.h>

namespace colmap {
namespace {

const AraelBundleAdjustmentSummary& GetAraelSummary(
    const BundleAdjustmentSummary* summary) {
  auto* arael_summary =
      dynamic_cast<const AraelBundleAdjustmentSummary*>(summary);
  CHECK_NOTNULL(arael_summary);
  return *arael_summary;
}

std::shared_ptr<BundleAdjustmentSummary> SolveArael(
    BundleAdjustmentOptions options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  options.backend = BundleAdjustmentBackend::ARAEL;
  options.print_summary = false;
  return CreateDefaultAraelBundleAdjuster(options, config, reconstruction)
      ->Solve();
}

// Whether the solver has the CPU device (ARAEL_GPU=cpu).
bool HasCpuDevice() {
  return colmap_arael::ba_problem::has_gpu_runtime(arael::GpuBackend::Cpu);
}

// A small noisy scene with every image in the config.
Reconstruction NoisyReconstruction(BundleAdjustmentConfig* config) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1.0;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config->AddImage(image_id);
  }
  return reconstruction;
}

// The Ceres backend's cost of the reconstruction under the options.
double CeresCost(const BundleAdjustmentOptions& options,
                 const BundleAdjustmentConfig& config,
                 const Reconstruction& reconstruction) {
  Reconstruction copy = reconstruction;
  auto bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, copy);
  double cost = 0.0;
  bundle_adjuster->Problem()->Evaluate(
      ceres::Problem::EvaluateOptions(), &cost, nullptr, nullptr, nullptr);
  return cost;
}

// The variable parameters of a solve of the Ceres backend.
int NumEffectiveParameters(const BundleAdjustmentSummary& ceres_summary) {
  return dynamic_cast<const CeresBundleAdjustmentSummary&>(ceres_summary)
      .ceres_summary.num_effective_parameters_reduced;
}

// Of the failed solves only a CostJump keeps the last accepted step, if its
// cost and the parameters are finite.
TEST(AraelBundleAdjuster, OnlyCostJumpCanKeepAPartial) {
  namespace ba = colmap_arael::ba_problem;
  ba::SolveError error{};
  error.status = arael::LmStatus::SolverFailed;
  error.message = "jumped cost";
  bool finite_parameters = true;
  int num_writes = 0;
  const auto is_kept = [&]() {
    AraelBundleAdjustmentSummary summary;
    num_writes = 0;
    internal::HandleAraelSolveFailure(error, summary, [&]() {
      num_writes += finite_parameters;
      return finite_parameters;
    });
    EXPECT_EQ(summary.termination_type,
              num_writes == 1 ? BundleAdjustmentTerminationType::NO_CONVERGENCE
                              : BundleAdjustmentTerminationType::FAILURE);
    EXPECT_NE(summary.termination_reason.find("jumped cost"),
              std::string::npos);
    return summary.IsSolutionUsable();
  };

  error.failure.kind = arael::SolveFailureKind::CostJump;
  EXPECT_FALSE(is_kept());

  ba::LmResult partial;
  partial.accepted_iterations = 1;
  partial.end_cost = 1.0;
  error.partial = partial;
  EXPECT_TRUE(is_kept());

  finite_parameters = false;
  EXPECT_FALSE(is_kept());
  finite_parameters = true;

  for (const double cost : {std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
    error.partial->end_cost = cost;
    EXPECT_FALSE(is_kept());
    EXPECT_EQ(num_writes, 0);
  }
  error.partial->end_cost = 1.0;

  for (const auto kind : {arael::SolveFailureKind::NanCost,
                          arael::SolveFailureKind::NonFiniteLambda,
                          arael::SolveFailureKind::Device,
                          arael::SolveFailureKind::DegenerateDiagonal,
                          arael::SolveFailureKind::Other}) {
    error.failure.kind = kind;
    EXPECT_FALSE(is_kept());
    EXPECT_EQ(num_writes, 0);
  }
}

TEST(AraelBundleAdjuster, HasFiniteAraelParameters) {
  namespace ba = colmap_arael::ba_problem;
  ba::BaProblem problem;
  auto pose = problem.poses().push();
  auto cam = problem.cams().push();
  auto rig = problem.rig_cams().push();
  std::vector<arael::vect3d> points = {{1, 2, 3}, {0, 0, 1}};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(internal::HasFiniteAraelParameters(problem, points));
  pose.world_from_rig().set_translation({nan, 0, 0});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  pose.world_from_rig().set_translation({1, 0, 0});
  cam.set_fx(inf);
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  cam.set_fx(1);
  rig.set_e11(nan);
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  rig.set_e11(0);
  rig.rig_from_cam().set_translation({0, inf, 0});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  rig.rig_from_cam().set_translation({1, 0, 0});
  pose.world_from_rig().set_rotation({0, {0, 0, 0}});
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  pose.world_from_rig().set_rotation(arael::quaternd::identity());
  points[1] = {0, 0, nan};
  EXPECT_FALSE(internal::HasFiniteAraelParameters(problem, points));
  points[1] = {0, 0, 1};
  EXPECT_TRUE(internal::HasFiniteAraelParameters(problem, points));
}

TEST(AraelBundleAdjuster, ConstantRigFromWorldRotation) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);

  BundleAdjustmentOptions options = BundleAdjustmentOptions();
  options.constant_rig_from_world_rotation = true;
  options.camera_prior.extra_params_weight = 0.0;
  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  // 100 points, 3 images, 2 residuals per point per image
  EXPECT_EQ(summary->num_residuals, 600);
  // 100 x 3 point parameters
  // + 3 x 3 translation parameters
  // + 3 x 2 camera parameters
  EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters, 315);

  // The rotations are constant and the translations variable in every image.
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    const auto& orig_image = orig_reconstruction.Image(image_id);
    EXPECT_LE(image.CamFromWorld().rotation().angularDistance(
                  orig_image.CamFromWorld().rotation()),
              1e-9);
    EXPECT_GT((image.CamFromWorld().translation() -
               orig_image.CamFromWorld().translation())
                  .norm(),
              1e-9);
  }
}

// The variable parameters of two rigs of two cameras with one frame each and
// 100 points: 300 for the points, 2 per camera, and 6 per variable pose.
// Without its reference camera in the problem, a rig's sensor_from_rig poses
// stay constant, as in the Ceres backend.
TEST(AraelBundleAdjuster, ParameterCounts) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  Reconstruction without_reference = reconstruction;
  for (const image_t image_id : {1, 3}) {
    Image& image = without_reference.Image(image_id);
    THROW_CHECK(image.IsRefInFrame());
    for (point2D_t i = 0; i < image.NumPoints2D(); ++i) {
      if (image.Point2D(i).HasPoint3D()) {
        without_reference.DeleteObservation(image_id, i);
      }
    }
  }

  struct Case {
    bool reference;
    bool refine_rig_from_world;
    bool refine_sensor_from_rig;
    std::vector<frame_t> constant_frames;
    int expected;
  };
  for (const Case& c : {Case{true, true, true, {}, 332},
                        Case{true, true, true, {1}, 326},
                        Case{true, true, true, {1, 2}, 320},
                        Case{true, false, true, {}, 320},
                        Case{true, true, false, {}, 320},
                        Case{true, false, false, {}, 308},
                        Case{false, true, true, {}, 316},
                        Case{false, false, true, {}, 304},
                        Case{false, true, false, {1}, 310}}) {
    SCOPED_TRACE(c.expected);
    BundleAdjustmentConfig config;
    for (const image_t image_id : {1, 2, 3, 4}) {
      if (c.reference || image_id % 2 == 0) {
        config.AddImage(image_id);
      }
    }
    for (const frame_t frame_id : c.constant_frames) {
      config.SetConstantRigFromWorldPose(frame_id);
    }
    BundleAdjustmentOptions options;
    options.refine_rig_from_world = c.refine_rig_from_world;
    options.refine_sensor_from_rig = c.refine_sensor_from_rig;
    Reconstruction solved = c.reference ? reconstruction : without_reference;
    const auto summary = SolveArael(options, config, solved);
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
              c.expected);
  }
}

// The problem has the variable parameters and the residuals they reach of the
// Ceres backend's: also with images outside the config, whose poses are
// constant whatever happens to the rig, and with half of the points constant.
TEST(AraelBundleAdjuster, CountsMatchCeres) {
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);

  enum class Points { VARIABLE, HALF_CONSTANT, CONSTANT };
  for (const bool all_frames : {true, false}) {
    for (const bool refine_poses : {true, false}) {
      for (const bool refine_sensor_from_rig : {true, false}) {
        for (const bool refine_focal_length : {true, false}) {
          for (const Points points :
               {Points::VARIABLE, Points::HALF_CONSTANT, Points::CONSTANT}) {
            if (!refine_poses && !refine_sensor_from_rig &&
                !refine_focal_length && points == Points::CONSTANT) {
              continue;  // Nothing to solve.
            }
            SCOPED_TRACE(testing::Message()
                         << "all_frames " << all_frames << ", refine_poses "
                         << refine_poses << ", refine_sensor_from_rig "
                         << refine_sensor_from_rig << ", refine_focal_length "
                         << refine_focal_length << ", points "
                         << static_cast<int>(points));
            BundleAdjustmentConfig config;
            for (const image_t image_id : orig_reconstruction.RegImageIds()) {
              if (all_frames ||
                  orig_reconstruction.Image(image_id).FrameId() == 1) {
                config.AddImage(image_id);
              }
            }
            size_t i = 0;
            for (const point3D_t point3D_id :
                 orig_reconstruction.Point3DIds()) {
              if (points == Points::VARIABLE ||
                  (points == Points::HALF_CONSTANT && i++ % 2 == 0)) {
                config.AddVariablePoint(point3D_id);
              } else {
                config.AddConstantPoint(point3D_id);
              }
            }
            BundleAdjustmentOptions options;
            options.print_summary = false;
            options.refine_rig_from_world = refine_poses;
            options.refine_sensor_from_rig = refine_sensor_from_rig;
            options.refine_focal_length = refine_focal_length;
            options.refine_extra_params = false;
            options.ceres->solver_options.max_num_iterations = 1;
            options.arael->max_num_iterations = 1;

            Reconstruction ceres_reconstruction = orig_reconstruction;
            const auto ceres_summary =
                CreateDefaultCeresBundleAdjuster(
                    options, config, ceres_reconstruction)
                    ->Solve();
            Reconstruction reconstruction = orig_reconstruction;
            const auto summary = SolveArael(options, config, reconstruction);
            EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
            EXPECT_EQ(summary->num_reprojection_observations,
                      ceres_summary->num_reprojection_observations);
            EXPECT_EQ(GetAraelSummary(summary.get()).num_effective_parameters,
                      NumEffectiveParameters(*ceres_summary));
          }
        }
      }
    }
  }
}

// The mapper's local problems: only what the config holds is constant, no point
// besides, and the result does not depend on the order of the images.
TEST(AraelBundleAdjuster, HoldsOnlyWhatTheConfigHolds) {
  SetPRNGSeed(0);
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 10;
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1.0;
  SynthesizeNoise(synthetic_noise_options, &orig_reconstruction);

  for (const int num_constant_frames : {0, 2}) {
    for (const int num_constant_points : {0, 1, 4}) {
      SCOPED_TRACE(testing::Message()
                   << num_constant_frames << " constant frames, "
                   << num_constant_points << " constant points");
      BundleAdjustmentOptions options;
      options.print_summary = false;
      options.refine_focal_length = num_constant_frames == 0;
      options.refine_extra_params = num_constant_frames == 0;
      std::optional<double> final_cost;
      std::vector<image_t> image_ids = {1, 2, 3, 4};
      for (const bool reverse : {false, true}) {
        if (reverse) {
          std::reverse(image_ids.begin(), image_ids.end());
        }
        BundleAdjustmentConfig config;
        for (const image_t image_id : image_ids) {
          config.AddImage(image_id);
        }
        for (int i = 1; i <= num_constant_frames; ++i) {
          config.SetConstantRigFromWorldPose(
              orig_reconstruction.Image(i).FrameId());
        }
        for (int i = 1; i <= num_constant_points; ++i) {
          config.AddConstantPoint(i);
        }
        Reconstruction ceres_reconstruction = orig_reconstruction;
        const auto ceres_summary = CreateDefaultCeresBundleAdjuster(
                                       options, config, ceres_reconstruction)
                                       ->Solve();
        Reconstruction reconstruction = orig_reconstruction;
        const auto summary = SolveArael(options, config, reconstruction);
        ASSERT_TRUE(summary->IsSolutionUsable());
        const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
        EXPECT_EQ(s.num_effective_parameters,
                  NumEffectiveParameters(*ceres_summary));
        EXPECT_EQ(summary->num_reprojection_observations,
                  ceres_summary->num_reprojection_observations);
        for (const auto& [point3D_id, point3D] :
             orig_reconstruction.Points3D()) {
          const bool constant =
              point3D_id <= static_cast<point3D_t>(num_constant_points);
          EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz == point3D.xyz,
                    constant)
              << point3D_id;
        }
        if (final_cost.has_value()) {
          EXPECT_NEAR(s.final_cost, *final_cost, 1e-3 * *final_cost);
        }
        final_cost = s.final_cost;
      }
    }
  }
}

// Without a variable point there is nothing to eliminate, and no reduced system
// for conjugate gradients: the solve factorizes.
TEST(AraelBundleAdjuster, AllPointsConstant) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.refine_points3D = false;
  options.arael->min_num_images_iterative_cpu = 1;
  for (const AraelSchurSolve schur_solve :
       {AraelSchurSolve::FACTORIZE,
        AraelSchurSolve::AUTO,
        AraelSchurSolve::ITERATIVE,
        AraelSchurSolve::ITERATIVE_IMPLICIT}) {
    SCOPED_TRACE(schur_solve);
    options.arael->schur_solve = schur_solve;
    Reconstruction solved = reconstruction;
    const auto summary = SolveArael(options, config, solved);
    ASSERT_TRUE(summary->IsSolutionUsable());
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_EQ(s.num_effective_parameters, 16);
    EXPECT_NE(s.linear_solver.find("no reduction"), std::string::npos)
        << s.linear_solver;
  }
}

// Conjugate gradients need the reduction: they take it where the policy
// leaves the choice, and the policy that forbids it is an error.
TEST(AraelBundleAdjuster, IterativeSchurSolveNeedsTheReduction) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  for (const AraelSchurSolve schur_solve :
       {AraelSchurSolve::ITERATIVE, AraelSchurSolve::ITERATIVE_IMPLICIT}) {
    SCOPED_TRACE(schur_solve);
    BundleAdjustmentOptions options;
    options.arael->schur_solve = schur_solve;
    options.arael->schur_policy = AraelSchurPolicy::AUTO;
    Reconstruction solved = reconstruction;
    const auto summary = SolveArael(options, config, solved);
    EXPECT_TRUE(summary->IsSolutionUsable());
    const std::string& route = GetAraelSummary(summary.get()).linear_solver;
    EXPECT_NE(route.find("conjugate gradients"), std::string::npos) << route;

    options.arael->schur_policy = AraelSchurPolicy::NEVER;
    EXPECT_FALSE(options.arael->Check());
  }
  // AUTO chooses, so it factorizes.
  BundleAdjustmentOptions options;
  options.arael->schur_solve = AraelSchurSolve::AUTO;
  options.arael->min_num_images_iterative_cpu = 1;
  options.arael->schur_policy = AraelSchurPolicy::NEVER;
  Reconstruction solved = reconstruction;
  const auto summary = SolveArael(options, config, solved);
  EXPECT_TRUE(summary->IsSolutionUsable());
  const std::string& route = GetAraelSummary(summary.get()).linear_solver;
  EXPECT_NE(route.find("no reduction"), std::string::npos) << route;
}

// The backend writes back only what the solve can move: a constant parameter
// keeps its value exactly, also in the single-precision model.
TEST(AraelBundleAdjuster, ConstantParametersKeepTheirValues) {
  SetPRNGSeed(0);
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_model_id = OpenCVCameraModel::model_id;
  // No value but the zeros has an exact f32 form.
  synthetic_dataset_options.camera_params = {
      1000.1, 1000.2, 512.3, 384.4, -0.1, 0.02, 0.001, -0.002};
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &orig_reconstruction);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantCamIntrinsics(2);
  config.AddConstantPoint(1);

  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    if (precision == AraelPrecision::F32 && !IsAraelF32Available()) {
      continue;
    }
    SCOPED_TRACE(precision);
    BundleAdjustmentOptions options;
    options.arael->precision = precision;
    options.refine_extra_params = false;
    Reconstruction reconstruction = orig_reconstruction;
    const auto summary = SolveArael(options, config, reconstruction);
    ASSERT_TRUE(summary->IsSolutionUsable());

    const Camera& camera = reconstruction.Camera(1);
    const Camera& orig_camera = orig_reconstruction.Camera(1);
    for (const size_t idx : camera.FocalLengthIdxs()) {
      EXPECT_NE(camera.params[idx], orig_camera.params[idx]);
    }
    for (const size_t idx : camera.PrincipalPointIdxs()) {
      EXPECT_EQ(camera.params[idx], orig_camera.params[idx]);
    }
    for (const size_t idx : camera.ExtraParamsIdxs()) {
      EXPECT_EQ(camera.params[idx], orig_camera.params[idx]);
    }
    for (const camera_t camera_id : {2, 3}) {
      EXPECT_EQ(reconstruction.Camera(camera_id).params,
                orig_reconstruction.Camera(camera_id).params);
    }
    for (const image_t image_id : {1, 3}) {
      EXPECT_THAT(
          reconstruction.Image(image_id).CamFromWorld(),
          Rigid3dEq(orig_reconstruction.Image(image_id).CamFromWorld()));
    }
    EXPECT_EQ(reconstruction.Point3D(1).xyz,
              orig_reconstruction.Point3D(1).xyz);
  }
}

// Every COLMAP camera model builds an adjuster.
TEST(AraelBundleAdjuster, SupportsEveryCameraModel) {
  for (int id = 0; ExistsCameraModelWithId(static_cast<CameraModelId>(id));
       ++id) {
    const CameraModelId model_id = static_cast<CameraModelId>(id);
    SCOPED_TRACE(CameraModelIdToName(model_id));
    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 3;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 1;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = model_id;
    synthetic_dataset_options.camera_params =
        CameraModelInitializeParams(model_id,
                                    /*focal_length=*/1000,
                                    synthetic_dataset_options.camera_width,
                                    synthetic_dataset_options.camera_height);
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);

    BundleAdjustmentConfig config;
    config.AddImage(1);
    config.AddImage(2);
    config.AddImage(3);

    BundleAdjustmentOptions options;
    options.camera_bounds.mode = CameraParamBoundsMode::OFF;
    EXPECT_NO_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, reconstruction));
  }
}

// Every damped attempt is accepted, not factorized, or rejected; the
// summary counts each.
TEST(AraelBundleAdjuster, AttemptsAddUp) {
  // Far from the optimum, where steps are rejected in about every second scene.
  // The same seed gives another scene with another compiler.
  int num_rejected_steps = 0;
  for (int seed = 0; seed < 20; ++seed) {
    SCOPED_TRACE(seed);
    SetPRNGSeed(seed);
    BundleAdjustmentConfig config;
    Reconstruction reconstruction = NoisyReconstruction(&config);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point3D_stddev = 1.0;
    synthetic_noise_options.rig_from_world_rotation_stddev = 5.0;
    synthetic_noise_options.rig_from_world_translation_stddev = 1.0;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);
    const auto summary =
        SolveArael(BundleAdjustmentOptions(), config, reconstruction);
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_GT(s.num_accepted_iterations, 0);
    EXPECT_EQ(s.num_iterations,
              s.num_accepted_iterations + s.num_factorization_failures +
                  s.num_rejected_steps);
    num_rejected_steps += s.num_rejected_steps;
  }
  EXPECT_GT(num_rejected_steps, 0);
}

// schur_solve AUTO factorizes the reduced system below an image count and
// solves it by conjugate gradients from it: one count for the host, another
// for a GPU, here arael's CPU device.
TEST(AraelBundleAdjuster, AutoSchurSolve) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  const int num_images = static_cast<int>(config.NumImages());
  for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU}) {
    if (gpu == AraelGpu::CPU && !HasCpuDevice()) {
      continue;
    }
    for (const bool iterative : {false, true}) {
      SCOPED_TRACE(iterative);
      BundleAdjustmentOptions options;
      options.arael->gpu = gpu;
      options.arael->precision = AraelPrecision::F64;
      options.arael->schur_solve = AraelSchurSolve::AUTO;
      const int applied = iterative ? num_images : num_images + 1;
      const int other = iterative ? 1000 : 0;
      const bool on_host = gpu == AraelGpu::NONE;
      options.arael->min_num_images_iterative_cpu = on_host ? applied : other;
      options.arael->min_num_images_iterative_gpu = on_host ? other : applied;
      Reconstruction solved = reconstruction;
      const auto summary = SolveArael(options, config, solved);
      EXPECT_EQ(summary->termination_type,
                BundleAdjustmentTerminationType::CONVERGENCE);
      const std::string& route = GetAraelSummary(summary.get()).linear_solver;
      EXPECT_EQ(route.find("conjugate gradients") != std::string::npos,
                iterative)
          << route;
    }
  }
}

// Both models reach the f64 result of the host on every kind of device the
// build has: the host, arael's CPU device, and the machine's preferred GPU.

// Factorized or by conjugate gradients, on the host or on arael's CPU device,
// which leaves the assembly to the host with gpu_assembly off: the solves reach
// the same cost.
TEST(AraelBundleAdjuster, SchurSolveAndAssembly) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  std::optional<double> final_cost;
  for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU}) {
    if (gpu == AraelGpu::CPU && !HasCpuDevice()) {
      continue;
    }
    for (const bool gpu_assembly : {true, false}) {
      for (const AraelSchurSolve schur_solve :
           {AraelSchurSolve::FACTORIZE, AraelSchurSolve::ITERATIVE}) {
        SCOPED_TRACE(testing::Message()
                     << gpu << " " << gpu_assembly << " " << schur_solve);
        BundleAdjustmentOptions options;
        options.arael->gpu = gpu;
        options.arael->gpu_assembly = gpu_assembly;
        options.arael->precision = AraelPrecision::F64;
        options.arael->schur_solve = schur_solve;
        Reconstruction solved = reconstruction;
        const auto summary = SolveArael(options, config, solved);
        EXPECT_EQ(summary->termination_type,
                  BundleAdjustmentTerminationType::CONVERGENCE);
        const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
        EXPECT_EQ(
            s.linear_solver.find("conjugate gradients") != std::string::npos,
            schur_solve == AraelSchurSolve::ITERATIVE)
            << s.linear_solver;
        if (gpu == AraelGpu::CPU) {
          EXPECT_EQ(
              s.gpu.find("assembly, solves and loop") != std::string::npos,
              gpu_assembly)
              << s.gpu;
        }
        if (!final_cost.has_value()) {
          final_cost = s.final_cost;
        }
        EXPECT_NEAR(s.final_cost, *final_cost, 1e-5 * *final_cost);
      }
    }
  }
}

// Both models reach the f64 result of the host on every kind of device the
// build has: the host, arael's CPU device, and the machine's preferred GPU.
// The gauge is free, so the results are compared after alignment.
TEST(AraelBundleAdjuster, DevicesAndPrecisionsReachTheSameResult) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  Reconstruction on_host = reconstruction;
  const auto host_summary =
      SolveArael(BundleAdjustmentOptions(), config, on_host);
  const AraelBundleAdjustmentSummary& host =
      GetAraelSummary(host_summary.get());
  ASSERT_EQ(host_summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_EQ(host.precision, AraelPrecision::F64);
  EXPECT_TRUE(host.gpu.empty());

  for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU, AraelGpu::AUTO}) {
    if (gpu == AraelGpu::CPU && !HasCpuDevice()) {
      continue;
    }
    for (const AraelPrecision precision :
         {AraelPrecision::F64, AraelPrecision::F32}) {
      if (precision == AraelPrecision::F32 && !IsAraelF32Available()) {
        continue;
      }
      std::ostringstream name;
      name << gpu << " " << precision;
      SCOPED_TRACE(name.str());
      Reconstruction solved = reconstruction;
      BundleAdjustmentOptions options;
      options.arael->gpu = gpu;
      options.arael->precision = precision;
      const auto summary = SolveArael(options, config, solved);
      const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
      const bool f64 = precision == AraelPrecision::F64;
      EXPECT_TRUE(summary->IsSolutionUsable());
      EXPECT_EQ(s.precision, precision);
      EXPECT_EQ(s.gpu.empty(),
                gpu == AraelGpu::NONE ||
                    (gpu == AraelGpu::AUTO && AraelAvailableGpus().empty()));
      EXPECT_NEAR(s.initial_cost,
                  host.initial_cost,
                  (f64 ? 1e-9 : 1e-5) * host.initial_cost);
      EXPECT_NEAR(
          s.final_cost, host.final_cost, (f64 ? 1e-6 : 1e-4) * host.final_cost);
      EXPECT_THAT(on_host,
                  ReconstructionNear(solved,
                                     /*max_rotation_error_deg=*/1e-2,
                                     /*max_proj_center_error=*/1e-3,
                                     /*max_scale_error=*/std::nullopt,
                                     /*num_obs_tolerance=*/0.0));
    }
  }
}

// precision AUTO, the default: f32 on a GPU, f64 on the host and for routes
// only the f64 model has.
TEST(AraelBundleAdjuster, AutoPrecision) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  const auto precision = [&config](const BundleAdjustmentOptions& options,
                                   Reconstruction solved) {
    const auto summary = SolveArael(options, config, solved);
    EXPECT_TRUE(summary->IsSolutionUsable());
    return GetAraelSummary(summary.get()).precision;
  };

  BundleAdjustmentOptions options;
  ASSERT_EQ(options.arael->precision, AraelPrecision::AUTO);
  EXPECT_EQ(precision(options, reconstruction), AraelPrecision::F64);

  if (!HasCpuDevice()) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  options.arael->gpu = AraelGpu::CPU;
  EXPECT_EQ(precision(options, reconstruction),
            IsAraelF32Available() ? AraelPrecision::F32 : AraelPrecision::F64);
  options.arael->mixed_precision = true;
  EXPECT_EQ(precision(options, reconstruction), AraelPrecision::F64);
  options.arael->mixed_precision = false;
  options.arael->schur_solve = AraelSchurSolve::ITERATIVE_IMPLICIT;
  EXPECT_EQ(precision(options, reconstruction), AraelPrecision::F64);
}

// The f32 model keeps its poses and points in f64: a scene ten thousand
// times its size from the origin starts and ends at the f64 model's costs.
TEST(AraelBundleAdjuster, F32ModelFarFromTheOrigin) {
  if (!IsAraelF32Available()) {
    GTEST_SKIP() << "this build has no single-precision model (ARAEL_F32)";
  }
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  reconstruction.Normalize();
  reconstruction.Transform(
      Sim3d(1.0, Eigen::Quaterniond::Identity(), Eigen::Vector3d(1e5, 0, 0)));
  Reconstruction in_f64 = reconstruction;
  const auto f64_summary =
      SolveArael(BundleAdjustmentOptions(), config, in_f64);
  const AraelBundleAdjustmentSummary& f64 = GetAraelSummary(f64_summary.get());

  BundleAdjustmentOptions options;
  options.arael->precision = AraelPrecision::F32;
  const auto summary = SolveArael(options, config, reconstruction);
  const AraelBundleAdjustmentSummary& f32 = GetAraelSummary(summary.get());
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(f32.initial_cost, f64.initial_cost, 1e-5 * f64.initial_cost);
  EXPECT_NEAR(f32.final_cost, f64.final_cost, 1e-4 * f64.final_cost);
}

// The poses of constant images are in f64 as well: a local bundle adjustment,
// whose points are also observed by images outside the config, starts at the
// f64 model's cost far from the origin.
TEST(AraelBundleAdjuster, F32ModelConstantImagesFarFromTheOrigin) {
  if (!IsAraelF32Available()) {
    GTEST_SKIP() << "this build has no single-precision model (ARAEL_F32)";
  }
  SetPRNGSeed(0);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1.0;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  reconstruction.Normalize();
  reconstruction.Transform(
      Sim3d(1.0, Eigen::Quaterniond::Identity(), Eigen::Vector3d(1e5, 0, 0)));

  BundleAdjustmentConfig config;
  const frame_t frame_id = *reconstruction.RegFrameIds().begin();
  for (const data_t& data_id : reconstruction.Frame(frame_id).ImageIds()) {
    config.AddImage(data_id.id);
  }
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    config.AddVariablePoint(point3D_id);
  }

  const auto solve = [&](const AraelPrecision precision,
                         Reconstruction solved) {
    BundleAdjustmentOptions options;
    options.arael->precision = precision;
    return SolveArael(options, config, solved);
  };
  const auto f64_summary = solve(AraelPrecision::F64, reconstruction);
  const auto f32_summary = solve(AraelPrecision::F32, reconstruction);
  const AraelBundleAdjustmentSummary& f64 = GetAraelSummary(f64_summary.get());
  const AraelBundleAdjustmentSummary& f32 = GetAraelSummary(f32_summary.get());
  EXPECT_TRUE(f32_summary->IsSolutionUsable());
  EXPECT_NEAR(f32.initial_cost, f64.initial_cost, 1e-5 * f64.initial_cost);
  EXPECT_NEAR(f32.final_cost, f64.final_cost, 1e-4 * f64.final_cost);
}

// Asking for the single-precision model in a build without it is an error.
TEST(AraelBundleAdjuster, F32ModelNeedsItsBuildOption) {
  if (IsAraelF32Available()) {
    GTEST_SKIP() << "this build has the single-precision model";
  }
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->precision = AraelPrecision::F32;
  EXPECT_THROW(SolveArael(options, config, reconstruction),
               std::invalid_argument);
}

// The route of an f64 solve on Metal, run on the CPU device: the host
// assembles, the GPU factorizes in f32, and mixed precision refines the steps.
// It reaches the host's result.
TEST(AraelBundleAdjuster, MetalRouteReachesTheHostsResult) {
  if (!HasCpuDevice()) {
    GTEST_SKIP() << "this build has no CPU device (ARAEL_GPU=cpu)";
  }
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  Reconstruction on_host = reconstruction;
  const auto host_summary =
      SolveArael(BundleAdjustmentOptions(), config, on_host);

  Reconstruction on_gpu = reconstruction;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->gpu_assembly = false;
  options.arael->mixed_precision = true;
  const auto summary = SolveArael(options, config, on_gpu);
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_NE(s.gpu.find("solves, f32 factor"), std::string::npos) << s.gpu;
  EXPECT_NEAR(s.final_cost,
              GetAraelSummary(host_summary.get()).final_cost,
              1e-6 * s.final_cost);
  // The gauge is free: the two differ by a similarity, and by nothing else.
  std::vector<Eigen::Vector3d> host_points;
  std::vector<Eigen::Vector3d> gpu_points;
  for (const auto& [point3D_id, point3D] : on_host.Points3D()) {
    host_points.push_back(point3D.xyz);
    gpu_points.push_back(on_gpu.Point3D(point3D_id).xyz);
  }
  Sim3d host_from_gpu;
  ASSERT_TRUE(EstimateSim3d(gpu_points, host_points, host_from_gpu));
  for (size_t i = 0; i < host_points.size(); ++i) {
    EXPECT_LT((host_from_gpu * gpu_points[i] - host_points[i]).norm(), 1e-6);
  }
}

TEST(AraelBundleAdjuster, GpuCanAssemble) {
  AraelBundleAdjustmentOptions options;
  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    SCOPED_TRACE(precision);
    options.precision = precision;
    options.gpu = AraelGpu::NONE;
    EXPECT_FALSE(AraelGpuCanAssemble(options));
    options.gpu = AraelGpu::CUDA;
    EXPECT_TRUE(AraelGpuCanAssemble(options));
    options.gpu = AraelGpu::METAL;
    EXPECT_EQ(AraelGpuCanAssemble(options), precision == AraelPrecision::F32);
  }
}

// AUTO solves on the machine's preferred GPU, which is of the first of the
// runtimes listed.
TEST(AraelBundleAdjuster, AvailableGpus) {
  const std::vector<AraelGpu>& gpus = AraelAvailableGpus();
  const auto preferred = colmap_arael::ba_problem::detect_gpu();
  EXPECT_EQ(gpus.empty(), !preferred.has_value());
  if (gpus.empty()) {
    GTEST_SKIP() << "the machine has no GPU of the build's runtimes";
  }
  for (const AraelGpu gpu : gpus) {
    EXPECT_NE(gpu, AraelGpu::NONE);
    EXPECT_NE(gpu, AraelGpu::AUTO);
    EXPECT_EQ(std::count(gpus.begin(), gpus.end(), gpu), 1);
  }
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  const auto solve_on = [&](const AraelGpu gpu, const int gpu_index) {
    BundleAdjustmentOptions options;
    options.arael->gpu = gpu;
    options.arael->gpu_index = gpu_index;
    return GetAraelSummary(SolveArael(options, config, reconstruction).get())
        .gpu;
  };
  const int index = static_cast<int>(preferred->index);
  const std::string on_preferred = solve_on(AraelGpu::AUTO, -1);
  EXPECT_NE(on_preferred.find(preferred->name), std::string::npos)
      << on_preferred;
  EXPECT_EQ(solve_on(AraelGpu::AUTO, index), on_preferred);
  EXPECT_EQ(solve_on(gpus.front(), index), on_preferred);
  EXPECT_THROW(solve_on(AraelGpu::AUTO, 1000), std::invalid_argument);
}

// The solver has the GPU runtimes the build was configured with, and no other.
// The tests above skip a runtime that is missing.
TEST(AraelBundleAdjuster, HasTheConfiguredGpuRuntimes) {
  const std::string configured = "," ARAEL_GPU_RUNTIMES ",";
  for (const auto& [name, backend] :
       {std::pair("cuda", arael::GpuBackend::Cuda),
        std::pair("hip", arael::GpuBackend::Hip),
        std::pair("metal", arael::GpuBackend::Metal),
        std::pair("cpu", arael::GpuBackend::Cpu)}) {
    EXPECT_EQ(
        colmap_arael::ba_problem::has_gpu_runtime(backend),
        configured.find("," + std::string(name) + ",") != std::string::npos)
        << name << " of ARAEL_GPU=" << ARAEL_GPU_RUNTIMES;
  }
}

// A GPU that the build or the machine does not have is an error: the solve
// throws and changes nothing.
TEST(AraelBundleAdjuster, MissingGpuThrows) {
  BundleAdjustmentConfig config;
  const Reconstruction orig_reconstruction = NoisyReconstruction(&config);
  Reconstruction reconstruction = orig_reconstruction;
  BundleAdjustmentOptions options;
  options.arael->gpu = AraelGpu::CPU;
  options.arael->gpu_index = 7;  // The CPU device only has index 0.
  EXPECT_THROW(SolveArael(options, config, reconstruction),
               std::invalid_argument);
#ifndef __APPLE__
  options.arael->gpu = AraelGpu::METAL;
  options.arael->gpu_index = 0;
  EXPECT_THROW(SolveArael(options, config, reconstruction),
               std::invalid_argument);
#endif
  for (const auto& [point3D_id, point3D] : orig_reconstruction.Points3D()) {
    EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz, point3D.xyz);
  }
}

TEST(AraelBundleAdjuster, OptionsCheck) {
  AraelBundleAdjustmentOptions options;
  EXPECT_TRUE(options.Check());
  for (double AraelBundleAdjustmentOptions::* const option :
       {&AraelBundleAdjustmentOptions::initial_lambda,
        &AraelBundleAdjustmentOptions::lambda_floor,
        &AraelBundleAdjustmentOptions::min_diagonal,
        &AraelBundleAdjustmentOptions::rel_precision,
        &AraelBundleAdjustmentOptions::cg_tol}) {
    for (const auto& [value, valid] :
         {std::pair(1e-3, true),
          std::pair(std::numeric_limits<double>::infinity(), false),
          std::pair(std::numeric_limits<double>::quiet_NaN(), false)}) {
      options = AraelBundleAdjustmentOptions();
      options.*option = value;
      EXPECT_EQ(options.Check(), valid) << value;
    }
  }
  for (const auto& [rel_precision, valid] :
       {std::pair(0.0, true), std::pair(-1e-3, false)}) {
    options = AraelBundleAdjustmentOptions();
    options.rel_precision = rel_precision;
    EXPECT_EQ(options.Check(), valid) << rel_precision;
  }
  for (const auto& [max_num_iterations, valid] :
       {std::pair(-1, false), std::pair(0, true), std::pair(1, true)}) {
    options = AraelBundleAdjustmentOptions();
    options.max_num_iterations = max_num_iterations;
    EXPECT_EQ(options.Check(), valid) << max_num_iterations;
  }
  // 0 is every core, as elsewhere in COLMAP.
  for (const auto& [num_threads, valid] : {std::pair(-2, false),
                                           std::pair(-1, true),
                                           std::pair(0, true),
                                           std::pair(1, true)}) {
    options = AraelBundleAdjustmentOptions();
    options.num_threads = num_threads;
    EXPECT_EQ(options.Check(), valid) << num_threads;
  }
}

// Each option of the damping and the stopping reaches the solver, in both
// precisions: it changes the solve in the way it is meant to.
TEST(AraelBundleAdjuster, DampingAndStoppingOptions) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  SetPRNGSeed(0);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    if (precision == AraelPrecision::F32 && !IsAraelF32Available()) {
      continue;
    }
    SCOPED_TRACE(precision);
    const auto solve =
        [&](const std::function<void(AraelBundleAdjustmentOptions&)>& set) {
          BundleAdjustmentOptions options;
          options.arael->precision = precision;
          set(*options.arael);
          Reconstruction solved = reconstruction;
          const auto summary = SolveArael(options, config, solved);
          EXPECT_TRUE(summary->IsSolutionUsable());
          return GetAraelSummary(summary.get());
        };
    const auto defaults = solve([](auto&) {});
    EXPECT_LT(defaults.final_cost, 0.1 * defaults.initial_cost);

    // Heavily damped, the steps are short.
    EXPECT_GT(solve([](auto& arael) {
                arael.initial_lambda = 1e6;
                arael.max_num_iterations = 1;
              }).final_cost,
              0.9 * defaults.initial_cost);
    EXPECT_GT(solve([](auto& arael) {
                arael.lambda_floor = 1e6;
                arael.max_num_iterations = 3;
              }).final_cost,
              0.9 * defaults.initial_cost);
    EXPECT_GT(solve([](auto& arael) {
                arael.min_diagonal = 1e20;
                arael.max_num_iterations = 3;
              }).final_cost,
              0.9 * defaults.initial_cost);

    // Every step but the first ones is small.
    const auto impatient = solve([](auto& arael) {
      arael.rel_precision = 0.5;
      arael.patience = 1;
    });
    const auto patient = solve([](auto& arael) {
      arael.rel_precision = 0.5;
      arael.patience = 3;
    });
    EXPECT_LT(impatient.num_iterations, patient.num_iterations);
    EXPECT_LT(impatient.num_iterations, defaults.num_iterations);

    // CONSERVATIVE takes five iterations at least.
    const auto conservative = solve([](auto& arael) {
      arael.preset = AraelBundleAdjustmentPreset::CONSERVATIVE;
      arael.rel_precision = 0.5;
    });
    EXPECT_GE(conservative.num_iterations, 5);
    EXPECT_LT(impatient.num_iterations, 5);

    // The default schedule is Nielsen's, for every preset.
    const auto two_steps = [&](const AraelBundleAdjustmentPreset preset,
                               const AraelDriver driver) {
      return solve([&](auto& arael) {
               arael.preset = preset;
               arael.driver = driver;
               arael.initial_lambda = 1.0;
               arael.max_num_iterations = 3;
             })
          .final_cost;
    };
    const double nielsen = two_steps(AraelBundleAdjustmentPreset::CONSERVATIVE,
                                     AraelDriver::NIELSEN);
    EXPECT_NEAR(two_steps(AraelBundleAdjustmentPreset::ILL_CONDITIONED,
                          AraelDriver::PRESET),
                nielsen,
                1e-4 * nielsen);
    EXPECT_GT(std::abs(two_steps(AraelBundleAdjustmentPreset::CONSERVATIVE,
                                 AraelDriver::PRESET) -
                       nielsen),
              1e-3 * nielsen);
  }
}

// The options of the linear solver change how a solve gets to its result, not
// the result.
TEST(AraelBundleAdjuster, LinearSolverOptions) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  const auto solve =
      [&](const std::function<void(AraelBundleAdjustmentOptions&)>& set) {
        BundleAdjustmentOptions options;
        set(*options.arael);
        Reconstruction solved = reconstruction;
        const auto summary = SolveArael(options, config, solved);
        EXPECT_TRUE(summary->IsSolutionUsable());
        return GetAraelSummary(summary.get());
      };
  const double final_cost = solve([](auto&) {}).final_cost;
  const auto expect_same = [&](const AraelBundleAdjustmentSummary& summary) {
    EXPECT_NEAR(summary.final_cost, final_cost, 1e-5 * final_cost);
  };

  for (const AraelOrdering ordering : {AraelOrdering::AUTO,
                                       AraelOrdering::AMD,
                                       AraelOrdering::MARGINALIZE_FIRST,
                                       AraelOrdering::NATURAL,
                                       AraelOrdering::NESTED_DISSECTION}) {
    SCOPED_TRACE(ordering);
    expect_same(solve([&](auto& arael) { arael.ordering = ordering; }));
  }
  for (const AraelSchurGrouping grouping :
       {AraelSchurGrouping::OFF, AraelSchurGrouping::AUTO}) {
    SCOPED_TRACE(grouping);
    expect_same(solve([&](auto& arael) { arael.schur_grouping = grouping; }));
  }
  const auto whole =
      solve([](auto& arael) { arael.schur_policy = AraelSchurPolicy::NEVER; });
  EXPECT_NE(whole.linear_solver.find("no reduction"), std::string::npos)
      << whole.linear_solver;
  expect_same(whole);

  // Conjugate gradients, on the assembled and on the implicit system. The
  // tolerance and the limit bound their iterations.
  const auto num_cg_iterations = [](const std::string& linear_solver) {
    const std::string key = "conjugate gradients, ";
    const size_t pos = linear_solver.find(key);
    EXPECT_NE(pos, std::string::npos) << linear_solver;
    return std::stoi(linear_solver.substr(pos + key.size()));
  };
  for (const AraelSchurSolve schur_solve :
       {AraelSchurSolve::ITERATIVE, AraelSchurSolve::ITERATIVE_IMPLICIT}) {
    SCOPED_TRACE(schur_solve);
    const auto exact = solve([&](auto& arael) {
      arael.schur_solve = schur_solve;
      arael.cg_tol = 1e-12;
    });
    expect_same(exact);
    EXPECT_EQ(exact.linear_solver.find("implicit") != std::string::npos,
              schur_solve == AraelSchurSolve::ITERATIVE_IMPLICIT);
    const auto limited = solve([&](auto& arael) {
      arael.schur_solve = schur_solve;
      arael.cg_tol = 1e-12;
      arael.max_cg_iterations = 1;
      arael.max_num_iterations = 1;
    });
    const auto unlimited = solve([&](auto& arael) {
      arael.schur_solve = schur_solve;
      arael.cg_tol = 1e-12;
      arael.max_num_iterations = 1;
    });
    const auto loose = solve([&](auto& arael) {
      arael.schur_solve = schur_solve;
      arael.cg_tol = 0.5;
      arael.max_num_iterations = 1;
    });
    EXPECT_EQ(num_cg_iterations(limited.linear_solver), 1);
    EXPECT_GT(num_cg_iterations(unlimited.linear_solver),
              num_cg_iterations(loose.linear_solver));
  }
}

// A value that f64 holds and f32 does not is an error of the f32 solve.
TEST(AraelBundleAdjuster, F32OptionRange) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  for (double AraelBundleAdjustmentOptions::* const option :
       {&AraelBundleAdjustmentOptions::initial_lambda,
        &AraelBundleAdjustmentOptions::lambda_floor,
        &AraelBundleAdjustmentOptions::min_diagonal,
        &AraelBundleAdjustmentOptions::rel_precision}) {
    for (const double value : {1e-50, 1e50}) {
      SCOPED_TRACE(value);
      BundleAdjustmentOptions options;
      options.arael.get()->*option = value;
      options.arael->max_num_iterations = 1;
      Reconstruction solved = reconstruction;
      options.arael->precision = AraelPrecision::F64;
      EXPECT_NO_THROW(SolveArael(options, config, solved));
      if (!IsAraelF32Available()) {
        continue;
      }
      solved = reconstruction;
      options.arael->precision = AraelPrecision::F32;
      EXPECT_THROW(SolveArael(options, config, solved), std::invalid_argument);
      EXPECT_THAT(solved, ReconstructionEq(reconstruction));
    }
  }
}

// Without iterations the solve evaluates the cost, as the Ceres backend, and
// leaves the reconstruction as it is.
TEST(AraelBundleAdjuster, NoIterations) {
  BundleAdjustmentConfig config;
  const Reconstruction orig_reconstruction = NoisyReconstruction(&config);
  for (const AraelPrecision precision :
       {AraelPrecision::F64, AraelPrecision::F32}) {
    if (precision == AraelPrecision::F32 && !IsAraelF32Available()) {
      continue;
    }
    SCOPED_TRACE(precision);
    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.arael->precision = precision;
    options.arael->max_num_iterations = 0;
    options.ceres->solver_options.max_num_iterations = 0;
    Reconstruction reconstruction = orig_reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
            ->Solve();
    reconstruction = orig_reconstruction;
    const auto summary = SolveArael(options, config, reconstruction);
    const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
    EXPECT_EQ(summary->termination_type, ceres_summary->termination_type);
    EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
    EXPECT_EQ(s.num_iterations, 0);
    const double cost = CeresCost(options, config, orig_reconstruction);
    EXPECT_NEAR(s.initial_cost,
                cost,
                (precision == AraelPrecision::F64 ? 1e-9 : 1e-5) * cost);
    EXPECT_EQ(s.final_cost, s.initial_cost);
    for (const auto& [point3D_id, point3D] : orig_reconstruction.Points3D()) {
      EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz, point3D.xyz);
    }
    for (const auto& [camera_id, camera] : orig_reconstruction.Cameras()) {
      EXPECT_EQ(reconstruction.Camera(camera_id).params, camera.params);
    }
    for (const frame_t frame_id : orig_reconstruction.RegFrameIds()) {
      EXPECT_EQ(reconstruction.Frame(frame_id).RigFromWorld().params,
                orig_reconstruction.Frame(frame_id).RigFromWorld().params);
    }
  }
}

TEST(AraelBundleAdjuster, NumThreads) {
  BundleAdjustmentConfig config;
  const Reconstruction reconstruction = NoisyReconstruction(&config);
  for (const int num_threads : {-1, 0, 1}) {
    SCOPED_TRACE(num_threads);
    BundleAdjustmentOptions options;
    options.arael->num_threads = num_threads;
    Reconstruction solved = reconstruction;
    EXPECT_EQ(SolveArael(options, config, solved)->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
  }
}

// The adjuster created directly rejects camera parameter bounds as the
// options' check does, whatever backend the options name.
TEST(AraelBundleAdjuster, RejectsCameraBounds) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  BundleAdjustmentOptions options;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  for (const BundleAdjustmentBackend backend :
       {BundleAdjustmentBackend::CERES, BundleAdjustmentBackend::ARAEL}) {
    options.backend = backend;
    EXPECT_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
  }
}

// Bounds that AUTO turns on for a camera model are an error where they apply to
// a variable parameter. Constant intrinsics have none, and with OFF the solve
// is the Ceres backend's without bounds.
TEST(AraelBundleAdjuster, RejectsAutomaticCameraBounds) {
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_model_id = EUCMCameraModel::model_id;
  synthetic_dataset_options.camera_params =
      CameraModelInitializeParams(EUCMCameraModel::model_id,
                                  /*focal_length=*/1000,
                                  synthetic_dataset_options.camera_width,
                                  synthetic_dataset_options.camera_height);
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
  BundleAdjustmentConfig config;
  for (const image_t image_id : orig_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  for (const size_t idx : orig_reconstruction.Camera(1).FocalLengthIdxs()) {
    orig_reconstruction.Camera(1).params[idx] = 950;
  }

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_extra_params = false;
  ASSERT_EQ(options.camera_bounds.mode, CameraParamBoundsMode::AUTO);
  Reconstruction reconstruction = orig_reconstruction;
  EXPECT_THROW(SolveArael(options, config, reconstruction),
               std::invalid_argument);
  EXPECT_THAT(reconstruction, ReconstructionEq(orig_reconstruction));

  // Constant by the config, then by the options.
  BundleAdjustmentConfig constant_config = config;
  constant_config.SetConstantCamIntrinsics(1);
  EXPECT_TRUE(
      SolveArael(options, constant_config, reconstruction)->IsSolutionUsable());
  options.refine_focal_length = false;
  EXPECT_TRUE(SolveArael(options, config, reconstruction)->IsSolutionUsable());
  EXPECT_EQ(reconstruction.Camera(1).params,
            orig_reconstruction.Camera(1).params);

  options.refine_focal_length = true;
  options.camera_bounds.mode = CameraParamBoundsMode::OFF;
  reconstruction = orig_reconstruction;
  EXPECT_TRUE(SolveArael(options, config, reconstruction)->IsSolutionUsable());
  Reconstruction ceres_reconstruction = orig_reconstruction;
  CreateDefaultCeresBundleAdjuster(options, config, ceres_reconstruction)
      ->Solve();
  EXPECT_NEAR(reconstruction.Camera(1).MeanFocalLength(), 1000, 1);
  EXPECT_NEAR(reconstruction.Camera(1).MeanFocalLength(),
              ceres_reconstruction.Camera(1).MeanFocalLength(),
              0.1);
}

// A camera whose images have no observation in the problem has no variable
// parameter there, and its bounds bound nothing.
TEST(AraelBundleAdjuster, AcceptsBoundsOfUnusedCameras) {
  SetPRNGSeed(0);
  Reconstruction orig_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.01;
  SynthesizeNoise(synthetic_noise_options, &orig_reconstruction);
  // The second camera gets bounds by AUTO.
  Camera& eucm_camera = orig_reconstruction.Camera(2);
  eucm_camera = Camera::CreateFromModelId(eucm_camera.camera_id,
                                          EUCMCameraModel::model_id,
                                          eucm_camera.MeanFocalLength(),
                                          eucm_camera.width,
                                          eucm_camera.height);
  BundleAdjustmentConfig config;
  for (const image_t image_id : orig_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  BundleAdjustmentOptions options;
  options.print_summary = false;
  ASSERT_EQ(options.camera_bounds.mode, CameraParamBoundsMode::AUTO);

  // The observations of the second camera, by point.
  std::vector<std::pair<image_t, point2D_t>> observations;
  for (const image_t image_id : orig_reconstruction.RegImageIds()) {
    const Image& image = orig_reconstruction.Image(image_id);
    if (image.CameraId() != 2) {
      continue;
    }
    for (point2D_t idx = 0; idx < image.NumPoints2D(); ++idx) {
      if (image.Point2D(idx).HasPoint3D()) {
        observations.emplace_back(image_id, idx);
      }
    }
  }
  ASSERT_GT(observations.size(), 1);
  const auto expect_solves = [&](const BundleAdjustmentConfig& config,
                                 const Reconstruction& orig) {
    Reconstruction reconstruction = orig;
    const auto summary = SolveArael(options, config, reconstruction);
    EXPECT_TRUE(summary->IsSolutionUsable());
    EXPECT_GT(summary->num_residuals, 0);
    EXPECT_EQ(reconstruction.Camera(2).params, orig.Camera(2).params);
    Reconstruction ceres_reconstruction = orig;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(options, config, ceres_reconstruction)
            ->Solve();
    EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
  };
  const auto expect_throws = [&](const BundleAdjustmentConfig& config,
                                 const Reconstruction& orig) {
    Reconstruction reconstruction = orig;
    EXPECT_THROW(SolveArael(options, config, reconstruction),
                 std::invalid_argument);
  };
  expect_throws(config, orig_reconstruction);

  // No observations. A single one that is left counts.
  Reconstruction without_observations = orig_reconstruction;
  for (const auto& [image_id, idx] : observations) {
    if (std::pair(image_id, idx) != observations.front()) {
      without_observations.DeleteObservation(image_id, idx);
    }
  }
  expect_throws(config, without_observations);
  without_observations.DeleteObservation(observations.front().first,
                                         observations.front().second);
  expect_solves(config, without_observations);

  // Only observations of ignored points. Every image sees every point, so the
  // points of the first half are ignored and the second camera loses the rest.
  Reconstruction half = orig_reconstruction;
  BundleAdjustmentConfig ignored = config;
  for (const auto& [image_id, idx] : observations) {
    const point3D_t point3D_id = half.Image(image_id).Point2D(idx).point3D_id;
    if (point3D_id > 25) {
      half.DeleteObservation(image_id, idx);
    } else if (!ignored.IsIgnoredPoint(point3D_id)) {
      ignored.IgnorePoint(point3D_id);
    }
  }
  expect_throws(config, half);
  expect_solves(ignored, half);

  // Only observations of tracks that are too short: the points of the first
  // half keep the four observations of the second camera and lose the others.
  for (const image_t image_id : half.RegImageIds()) {
    const Image& image = half.Image(image_id);
    if (image.CameraId() == 2) {
      continue;
    }
    for (point2D_t idx = 0; idx < image.NumPoints2D(); ++idx) {
      const Point2D& point2D = image.Point2D(idx);
      if (!point2D.HasPoint3D()) {
        continue;
      }
      if (point2D.point3D_id <= 25) {
        half.DeleteObservation(image_id, idx);
      }
    }
  }
  // Then the points with only four observations are those of the second camera,
  // or of the first camera alone.
  options.min_track_length = 4;
  expect_throws(config, half);
  for (const auto& [image_id, idx] : observations) {
    if (image_id == observations.front().first &&
        half.Image(image_id).Point2D(idx).HasPoint3D()) {
      half.DeleteObservation(image_id, idx);
    }
  }
  expect_solves(config, half);
}

// check_if_stopped is asked once per damped attempt. A stop ends the solve
// with a usable solution, USER_SUCCESS as in the Ceres backend.
TEST(AraelBundleAdjuster, Cancellation) {
  for (const bool stop : {false, true}) {
    SCOPED_TRACE(stop);
    BundleAdjustmentConfig config;
    Reconstruction reconstruction = NoisyReconstruction(&config);
    int num_checks = 0;
    BundleAdjustmentOptions options;
    options.check_if_stopped = [&num_checks, stop]() {
      ++num_checks;
      return stop;
    };
    const auto summary = SolveArael(options, config, reconstruction);
    EXPECT_EQ(summary->termination_type,
              stop ? BundleAdjustmentTerminationType::USER_SUCCESS
                   : BundleAdjustmentTerminationType::CONVERGENCE);
    EXPECT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(GetAraelSummary(summary.get()).num_iterations, num_checks);
    if (stop) {
      EXPECT_EQ(num_checks, 1);
    }
  }
}

// An exception of check_if_stopped ends the solve and reaches the caller; the
// reconstruction keeps its values. The adjuster does not solve again: its model
// holds steps that the reconstruction does not have.
TEST(AraelBundleAdjuster, CheckIfStoppedThrows) {
  BundleAdjustmentConfig config;
  const Reconstruction orig_reconstruction = NoisyReconstruction(&config);
  Reconstruction reconstruction = orig_reconstruction;
  int num_checks = 0;
  BundleAdjustmentOptions options;
  options.check_if_stopped = [&num_checks]() -> bool {
    ++num_checks;
    throw std::runtime_error("from check_if_stopped");
  };
  const auto bundle_adjuster =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction);
  EXPECT_THROW(bundle_adjuster->Solve(), std::runtime_error);
  EXPECT_EQ(num_checks, 1);
  EXPECT_THAT(reconstruction, ReconstructionEq(orig_reconstruction));
  EXPECT_THROW(bundle_adjuster->Solve(), std::invalid_argument);
  EXPECT_EQ(num_checks, 1);
  EXPECT_THAT(reconstruction, ReconstructionEq(orig_reconstruction));
}

// A second Solve() continues from the result of the first.
TEST(AraelBundleAdjuster, SolvesAgain) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  BundleAdjustmentOptions options;
  options.arael->max_num_iterations = 1;
  const auto bundle_adjuster =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction);
  const auto first = bundle_adjuster->Solve();
  const auto second = bundle_adjuster->Solve();
  EXPECT_NEAR(GetAraelSummary(second.get()).initial_cost,
              GetAraelSummary(first.get()).final_cost,
              1e-9 * GetAraelSummary(first.get()).final_cost);
}

// An image reads its camera, frame and rig through pointers, and a track refers
// back to the image's 2D points: what does not match is an error, as in the
// Ceres backend.
TEST(AraelBundleAdjuster, RejectsInconsistentReconstruction) {
  BundleAdjustmentConfig all_images;
  const Reconstruction orig_reconstruction = NoisyReconstruction(&all_images);
  const point3D_t point3D_id = *orig_reconstruction.Point3DIds().begin();
  const TrackElement track_el =
      orig_reconstruction.Point3D(point3D_id).track.Element(0);

  const BundleAdjustmentOptions options;

  // An image in the config, and one that only observes a point of it.
  BundleAdjustmentConfig one_point;
  one_point.AddVariablePoint(point3D_id);
  for (const BundleAdjustmentConfig& config : {all_images, one_point}) {
    for (const bool camera : {true, false}) {
      SCOPED_TRACE(camera);
      // The same ids, but the camera or the frame of another reconstruction.
      Reconstruction other = orig_reconstruction;
      Reconstruction reconstruction = orig_reconstruction;
      Image& image = reconstruction.Image(track_el.image_id);
      if (camera) {
        image.SetCameraPtr(&other.Camera(image.CameraId()));
      } else {
        image.SetFramePtr(&other.Frame(image.FrameId()));
      }
      EXPECT_THROW(
          CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
          std::invalid_argument);
      EXPECT_THROW(
          CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
          std::invalid_argument);
    }
  }

  // A track that names another 2D point of its image, with the image in the
  // config and without.
  BundleAdjustmentConfig all_images_and_point = all_images;
  all_images_and_point.AddVariablePoint(point3D_id);
  for (const BundleAdjustmentConfig& config :
       {all_images_and_point, one_point}) {
    Reconstruction reconstruction = orig_reconstruction;
    TrackElement& element = reconstruction.Point3D(point3D_id).track.Element(0);
    element.point2D_idx = element.point2D_idx == 0 ? 1 : 0;
    EXPECT_THROW(
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
    EXPECT_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
  }
}

// A 2D point that names a 3D point whose track does not have it, in a problem
// with images alone. The tracks of many points are checked on threads.
TEST(AraelBundleAdjuster, RejectsObservationsOfAnotherPoint) {
  for (const int num_points3D : {20, 12000}) {
    SCOPED_TRACE(num_points3D);
    Reconstruction orig_reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 1;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 3;
    synthetic_dataset_options.num_points3D = num_points3D;
    SynthesizeDataset(synthetic_dataset_options, &orig_reconstruction);
    BundleAdjustmentConfig config;
    for (const image_t image_id : orig_reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    const BundleAdjustmentOptions options;
    EXPECT_NO_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, orig_reconstruction));

    std::vector<point2D_t> with_point3D;
    std::optional<point2D_t> without_point3D;
    const Image& orig_image = orig_reconstruction.Image(1);
    for (point2D_t i = 0; i < orig_image.NumPoints2D(); ++i) {
      if (orig_image.Point2D(i).HasPoint3D()) {
        with_point3D.push_back(i);
      } else {
        without_point3D = i;
      }
    }
    ASSERT_GE(with_point3D.size(), 2);
    ASSERT_TRUE(without_point3D.has_value());

    // Two 2D points that name each other's 3D point: the numbers of
    // observations still match the tracks.
    Reconstruction swapped = orig_reconstruction;
    std::swap(swapped.Image(1).Point2D(with_point3D.front()).point3D_id,
              swapped.Image(1).Point2D(with_point3D.back()).point3D_id);
    // One observation more than the track has.
    Reconstruction added = orig_reconstruction;
    added.Image(1).Point2D(*without_point3D).point3D_id =
        added.Image(1).Point2D(with_point3D.back()).point3D_id;
    for (Reconstruction* reconstruction : {&swapped, &added}) {
      EXPECT_THROW(
          CreateDefaultCeresBundleAdjuster(options, config, *reconstruction),
          std::invalid_argument);
      EXPECT_THROW(
          CreateDefaultAraelBundleAdjuster(options, config, *reconstruction),
          std::invalid_argument);
    }
  }
}

// An image with the camera of the other image in its frame.
TEST(AraelBundleAdjuster, RejectsCameraOfAnotherImageInTheRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  Image& image = reconstruction.Image(1);
  image.SetCameraPtr(&reconstruction.Camera(image.CameraId() == 1 ? 2 : 1));
  ASSERT_FALSE(image.FramePtr()->HasDataId(image.DataId()));
  const BundleAdjustmentOptions options;
  EXPECT_THROW(
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
      std::invalid_argument);
  EXPECT_THROW(
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
      std::invalid_argument);
}

// The precisions of the build.
std::vector<AraelPrecision> Precisions() {
  std::vector<AraelPrecision> precisions = {AraelPrecision::F64};
  if (IsAraelF32Available()) {
    precisions.push_back(AraelPrecision::F32);
  }
  return precisions;
}

// A rig of two cameras with four frames, the poses and points off the optimum.
Reconstruction NoisyRigReconstruction() {
  SetPRNGSeed(0);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1.0;
  synthetic_noise_options.point3D_stddev = 0.01;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.01;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  return reconstruction;
}

// The images of the first two frames, with every point. The other frames
// observe the points with constant poses.
BundleAdjustmentConfig LocalConfig(const Reconstruction& reconstruction) {
  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    if (reconstruction.Image(image_id).FrameId() <= 2) {
      config.AddImage(image_id);
    }
  }
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    config.AddVariablePoint(point3D_id);
  }
  return config;
}

// Every pose and point of the reconstruction, as bytes: a NaN is equal to
// itself.
std::string GeometryBytes(const Reconstruction& reconstruction) {
  std::vector<double> values;
  const auto add = [&values](const auto& matrix) {
    values.insert(values.end(), matrix.data(), matrix.data() + matrix.size());
  };
  for (const frame_t frame_id : reconstruction.RegFrameIds()) {
    add(reconstruction.Frame(frame_id).RigFromWorld().params);
  }
  add(reconstruction.Rig(1).NonRefSensors().begin()->second->params);
  std::vector<point3D_t> point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
  }
  std::sort(point3D_ids.begin(), point3D_ids.end());
  for (const point3D_t point3D_id : point3D_ids) {
    add(reconstruction.Point3D(point3D_id).xyz);
  }
  return std::string(reinterpret_cast<const char*>(values.data()),
                     values.size() * sizeof(double));
}

// A pose or point in use that is not finite, or a zero quaternion, is an error
// and leaves the reconstruction as it is. A point the config ignores may be so.
TEST(AraelBundleAdjuster, RejectsUnusableGeometry) {
  const Reconstruction orig_reconstruction = NoisyRigReconstruction();
  const BundleAdjustmentConfig config = LocalConfig(orig_reconstruction);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const auto sensor_from_rig = [](Reconstruction& reconstruction) -> Rigid3d& {
    Rig& rig = reconstruction.Rig(1);
    return rig.SensorFromRig(rig.NonRefSensors().begin()->first);
  };
  const std::vector<std::function<void(Rigid3d&)>> changes = {
      [](Rigid3d& pose) { pose.rotation().coeffs().setZero(); },
      [=](Rigid3d& pose) { pose.rotation().x() = nan; },
      [=](Rigid3d& pose) { pose.translation().y() = nan; },
      [=](Rigid3d& pose) { pose.translation().z() = inf; }};

  for (const AraelPrecision precision : Precisions()) {
    SCOPED_TRACE(precision);
    BundleAdjustmentOptions options;
    options.arael->precision = precision;
    const auto expect_error = [&](Reconstruction reconstruction) {
      const std::string geometry = GeometryBytes(reconstruction);
      EXPECT_THROW(SolveArael(options, config, reconstruction),
                   std::invalid_argument);
      EXPECT_EQ(GeometryBytes(reconstruction), geometry);
    };
    for (size_t i = 0; i < changes.size(); ++i) {
      SCOPED_TRACE(i);
      // A variable frame, and one outside the config.
      for (const frame_t frame_id : {1, 4}) {
        Reconstruction reconstruction = orig_reconstruction;
        changes[i](reconstruction.Frame(frame_id).RigFromWorld());
        expect_error(reconstruction);
      }
      Reconstruction reconstruction = orig_reconstruction;
      changes[i](sensor_from_rig(reconstruction));
      expect_error(reconstruction);
    }
    for (const double value : {nan, inf}) {
      Reconstruction reconstruction = orig_reconstruction;
      reconstruction.Point3D(1).xyz.x() = value;
      expect_error(reconstruction);

      BundleAdjustmentConfig ignored_config = config;
      ignored_config.RemoveVariablePoint(1);
      ignored_config.IgnorePoint(1);
      EXPECT_TRUE(SolveArael(options, ignored_config, reconstruction)
                      ->IsSolutionUsable());
    }
  }
}

// The cost of a config with the trivial loss, by COLMAP's own projection of the
// reconstruction as it is.
double ProjectionCost(const BundleAdjustmentConfig& config,
                      const Reconstruction& reconstruction) {
  double cost = 0.0;
  const auto add = [&](const image_t image_id, const Point2D& point2D) {
    const std::optional<Eigen::Vector2d> xy =
        reconstruction.Image(image_id).ProjectPoint(
            reconstruction.Point3D(point2D.point3D_id).xyz);
    THROW_CHECK(xy.has_value());
    cost += 0.5 * (*xy - point2D.xy).squaredNorm();
  };
  for (const image_t image_id : config.Images()) {
    for (const Point2D& point2D : reconstruction.Image(image_id).Points2D()) {
      if (point2D.HasPoint3D()) {
        add(image_id, point2D);
      }
    }
  }
  for (const point3D_t point3D_id : config.VariablePoints()) {
    for (const TrackElement& track_el :
         reconstruction.Point3D(point3D_id).track.Elements()) {
      if (!config.HasImage(track_el.image_id)) {
        add(track_el.image_id,
            reconstruction.Image(track_el.image_id)
                .Point2D(track_el.point2D_idx));
      }
    }
  }
  return cost;
}

// Quaternions that are not of unit length: the images of the config get unit
// ones, also where they are constant, and the others project as they are. The
// costs of the solve are those of COLMAP's projection of the reconstruction,
// and the solve is that of the Ceres backend from the same unit quaternions.
TEST(AraelBundleAdjuster, NonUnitQuaternions) {
  const Reconstruction unit = NoisyRigReconstruction();
  BundleAdjustmentConfig all_images;
  for (const image_t image_id : unit.RegImageIds()) {
    all_images.AddImage(image_id);
  }
  Reconstruction scaled = unit;
  double scale = 1.001;
  for (const frame_t frame_id : scaled.RegFrameIds()) {
    scaled.Frame(frame_id).RigFromWorld().rotation().coeffs() *= scale;
    scale += 0.001;
  }
  Rig& rig = scaled.Rig(1);
  const sensor_t sensor_id = rig.NonRefSensors().begin()->first;
  rig.SensorFromRig(sensor_id).rotation().coeffs() *= scale;

  // Only the reference camera of the first two frames: nothing in the config
  // uses the pose of the other camera in the rig. The frames are constant, for
  // the images outside the config to keep their poses.
  BundleAdjustmentConfig ref_images = LocalConfig(unit);
  for (const image_t image_id : unit.RegImageIds()) {
    if (!unit.Image(image_id).IsRefInFrame()) {
      ref_images.RemoveImage(image_id);
    }
  }
  ref_images.SetConstantRigFromWorldPose(1);
  ref_images.SetConstantRigFromWorldPose(2);
  BundleAdjustmentConfig constant_frames = all_images;
  constant_frames.SetConstantRigFromWorldPose(1);
  constant_frames.SetConstantRigFromWorldPose(2);

  for (const AraelPrecision precision : Precisions()) {
    for (const auto& [name, config] :
         {std::pair("all images", all_images),
          std::pair("constant frames", constant_frames),
          std::pair("local", LocalConfig(unit)),
          std::pair("local, reference images", ref_images)}) {
      for (const bool constant_rotation : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << precision << ", " << name << ", constant rotation "
                     << constant_rotation);
        BundleAdjustmentOptions options;
        options.print_summary = false;
        options.arael->precision = precision;
        options.constant_rig_from_world_rotation = constant_rotation;
        options.refine_sensor_from_rig = false;
        options.camera_prior.extra_params_weight = 0;
        const double tolerance = precision == AraelPrecision::F64 ? 1e-9 : 1e-5;

        Reconstruction reconstruction = scaled;
        auto bundle_adjuster =
            CreateDefaultAraelBundleAdjuster(options, config, reconstruction);
        for (const image_t image_id : config.Images()) {
          const Image& image = reconstruction.Image(image_id);
          EXPECT_NEAR(image.CamFromWorld().rotation().norm(), 1, 1e-12);
        }
        // The Ceres backend reads constant poses before it normalizes them.
        Reconstruction ceres_reconstruction = reconstruction;
        const double initial_cost = ProjectionCost(config, reconstruction);
        const auto summary = bundle_adjuster->Solve();
        ASSERT_TRUE(summary->IsSolutionUsable());
        const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
        EXPECT_NEAR(s.initial_cost, initial_cost, tolerance * initial_cost);
        EXPECT_LT(s.final_cost, 0.9 * s.initial_cost);
        EXPECT_NEAR(s.final_cost,
                    ProjectionCost(config, reconstruction),
                    tolerance * s.final_cost);
        for (const frame_t frame_id : unit.RegFrameIds()) {
          if (config.HasConstantRigFromWorldPose(frame_id)) {
            EXPECT_LT((reconstruction.Frame(frame_id).RigFromWorld().params -
                       unit.Frame(frame_id).RigFromWorld().params)
                          .norm(),
                      1e-12);
          }
        }

        const auto ceres_summary = CreateDefaultCeresBundleAdjuster(
                                       options, config, ceres_reconstruction)
                                       ->Solve();
        ASSERT_TRUE(ceres_summary->IsSolutionUsable());
        EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
        EXPECT_NEAR(s.final_cost,
                    ProjectionCost(config, ceres_reconstruction),
                    1e-4 * s.final_cost);
      }
    }
  }
}

// The rounding of a unit quaternion is no reason to change a constant pose.
TEST(AraelBundleAdjuster, KeepsUnitQuaternions) {
  const Reconstruction orig_reconstruction = NoisyRigReconstruction();
  BundleAdjustmentConfig config;
  for (const image_t image_id : orig_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  BundleAdjustmentOptions options;
  options.refine_rig_from_world = false;
  options.refine_sensor_from_rig = false;
  Reconstruction reconstruction = orig_reconstruction;
  EXPECT_TRUE(SolveArael(options, config, reconstruction)->IsSolutionUsable());
  for (const frame_t frame_id : orig_reconstruction.RegFrameIds()) {
    EXPECT_EQ(reconstruction.Frame(frame_id).RigFromWorld().params,
              orig_reconstruction.Frame(frame_id).RigFromWorld().params);
  }
  const auto& [sensor_id, sensor_from_rig] =
      *orig_reconstruction.Rig(1).NonRefSensors().begin();
  EXPECT_EQ(reconstruction.Rig(1).SensorFromRig(sensor_id).params,
            sensor_from_rig->params);
}

// A point the config names has exactly the observations of its track: one
// element too many in the track is an error, as in the Ceres backend. For a
// point that only the images name it means a constant point.
TEST(AraelBundleAdjuster, RejectsTrackOfAnExplicitPoint) {
  BundleAdjustmentConfig images;
  Reconstruction reconstruction = NoisyReconstruction(&images);
  const Reconstruction orig_reconstruction = reconstruction;
  Track& track = reconstruction.Point3D(1).track;
  track.AddElement(track.Element(0));

  BundleAdjustmentConfig variable = images;
  variable.AddVariablePoint(1);
  BundleAdjustmentConfig constant = images;
  constant.AddConstantPoint(1);
  const BundleAdjustmentOptions options;
  for (const BundleAdjustmentConfig& config : {variable, constant}) {
    EXPECT_THROW(
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
    EXPECT_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
  }
  EXPECT_TRUE(SolveArael(options, images, reconstruction)->IsSolutionUsable());
  EXPECT_EQ(reconstruction.Point3D(1).xyz, orig_reconstruction.Point3D(1).xyz);
  EXPECT_NE(reconstruction.Point3D(2).xyz, orig_reconstruction.Point3D(2).xyz);
}

// A point with one observation has no depth: an error, as in the Ceres backend,
// also where min_track_length would leave the point out.
TEST(AraelBundleAdjuster, RejectsPointsWithOneObservation) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  Point3D& point3D = reconstruction.Point3D(1);
  while (point3D.track.Length() > 1) {
    const TrackElement track_el = point3D.track.Elements().back();
    reconstruction.Image(track_el.image_id)
        .ResetPoint3DForPoint2D(track_el.point2D_idx);
    point3D.track.DeleteElement(point3D.track.Length() - 1);
  }
  for (const int min_track_length : {0, 2, 3}) {
    SCOPED_TRACE(min_track_length);
    BundleAdjustmentOptions options;
    options.min_track_length = min_track_length;
    EXPECT_THROW(
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
    EXPECT_THROW(
        CreateDefaultAraelBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
  }
  BundleAdjustmentConfig ignored_config = config;
  ignored_config.IgnorePoint(1);
  EXPECT_NO_THROW(CreateDefaultAraelBundleAdjuster(
      BundleAdjustmentOptions(), ignored_config, reconstruction));
}

TEST(AraelBundleAdjuster, BriefReport) {
  BundleAdjustmentConfig config;
  Reconstruction reconstruction = NoisyReconstruction(&config);
  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  const std::string report = summary->BriefReport();
  EXPECT_NE(report.find("arael"), std::string::npos);
  EXPECT_NE(report.find("CONVERGENCE"), std::string::npos);
}

struct OptimumCase {
  std::string name;
  int num_rigs = 1;
  int num_cameras_per_rig = 1;
  int num_frames_per_rig = 1;
  CameraModelId camera_model_id = SimpleRadialCameraModel::model_id;
  std::vector<double> camera_params;
  // Whether three points are held constant.
  bool three_constant_points = false;
  CeresLossFunctionType loss = CeresLossFunctionType::TRIVIAL;
  // Scales the pose and point noise. A robust loss makes the cost
  // non-convex, so those cases start closer to the optimum for both
  // backends to reach the same one.
  double noise = 1.0;
  // Local bundle adjustment shape: only the first images are in the
  // config, with every point they observe variable, so the points'
  // other observations enter through images outside the config.
  int num_config_images = 0;
};

// Both backends minimize the same cost from the same start; their optima
// must agree to solver tolerance, so arael is held to Ceres' tolerances.
TEST(AraelBundleAdjuster, MatchesCeresOptimum) {
  std::vector<OptimumCase> cases;
  cases.push_back({"simple_radial/4frames", 1, 1, 4});
  cases.push_back({"simple_radial/rig", 2, 3, 5});
  cases.push_back({"simple_radial/3points/soft_l1",
                   1,
                   1,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/true,
                   CeresLossFunctionType::SOFT_L1,
                   0.1});
  cases.push_back({"pinhole/rig/cauchy",
                   1,
                   2,
                   4,
                   PinholeCameraModel::model_id,
                   {1000, 1000, 512, 384},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::CAUCHY,
                   0.1});
  cases.push_back({"simple_radial/huber",
                   1,
                   1,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::HUBER,
                   0.1});
  cases.push_back({"simple_radial/local",
                   1,
                   1,
                   6,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   2});
  cases.push_back({"simple_radial/rig/local",
                   1,
                   3,
                   4,
                   SimpleRadialCameraModel::model_id,
                   {},
                   /*three_constant_points=*/false,
                   CeresLossFunctionType::TRIVIAL,
                   1.0,
                   4});

  cases.push_back({"opencv/rig",
                   1,
                   3,
                   4,
                   OpenCVCameraModel::model_id,
                   {1000, 1000, 512, 384, -0.1, 0.02, 0.001, -0.002}});
  cases.push_back({"opencv_fisheye",
                   1,
                   1,
                   4,
                   OpenCVFisheyeCameraModel::model_id,
                   {600, 600, 512, 384, -0.02, 0.005, -0.001, 0.0005}});

  for (const OptimumCase& c : cases) {
    SCOPED_TRACE(c.name);
    SetPRNGSeed();

    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = c.num_rigs;
    synthetic_dataset_options.num_cameras_per_rig = c.num_cameras_per_rig;
    synthetic_dataset_options.num_frames_per_rig = c.num_frames_per_rig;
    synthetic_dataset_options.num_points3D = 200;
    synthetic_dataset_options.camera_model_id = c.camera_model_id;
    if (!c.camera_params.empty()) {
      synthetic_dataset_options.camera_width = 1024;
      synthetic_dataset_options.camera_height = 768;
      synthetic_dataset_options.camera_params = c.camera_params;
    }
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    synthetic_noise_options.point3D_stddev = 0.1 * c.noise;
    synthetic_noise_options.rig_from_world_rotation_stddev = 0.5 * c.noise;
    synthetic_noise_options.rig_from_world_translation_stddev = 0.1 * c.noise;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    BundleAdjustmentConfig config;
    const std::vector<image_t> reg_image_ids = reconstruction.RegImageIds();
    const size_t num_config_images =
        c.num_config_images > 0 ? static_cast<size_t>(c.num_config_images)
                                : reg_image_ids.size();
    ASSERT_LE(num_config_images, reg_image_ids.size());
    for (size_t i = 0; i < num_config_images; ++i) {
      config.AddImage(reg_image_ids[i]);
    }
    // A free gauge has no single optimum to compare. Constant parameters
    // hold it, the same for both backends:
    // three points, or the first frame's pose and one of its points.
    if (c.three_constant_points) {
      for (const point3D_t point3D_id : {1, 2, 3}) {
        config.AddConstantPoint(point3D_id);
      }
    } else {
      const Image& first_image = reconstruction.Image(reg_image_ids[0]);
      config.SetConstantRigFromWorldPose(first_image.FrameId());
      for (const Point2D& point2D : first_image.Points2D()) {
        if (point2D.HasPoint3D()) {
          config.AddConstantPoint(point2D.point3D_id);
          break;
        }
      }
    }
    if (c.num_config_images > 0) {
      for (const image_t image_id : config.Images()) {
        for (const Point2D& point2D :
             reconstruction.Image(image_id).Points2D()) {
          if (point2D.HasPoint3D() && !config.HasPoint(point2D.point3D_id)) {
            config.AddVariablePoint(point2D.point3D_id);
          }
        }
      }
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.ceres->loss_function_type = c.loss;
    options.ceres->loss_function_scale = 2.0;
    options.ceres->solver_options.max_num_iterations = 500;
    options.ceres->solver_options.function_tolerance = 1e-12;
    options.ceres->solver_options.gradient_tolerance = 1e-12;
    options.ceres->solver_options.parameter_tolerance = 1e-12;
    options.arael->max_num_iterations = 500;
    options.arael->rel_precision = 1e-12;

    Reconstruction ceres_reconstruction = reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(options, config, ceres_reconstruction)
            ->Solve();
    ASSERT_EQ(ceres_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);

    // Both backends report the cost of the problem they solved, with the
    // poses of images outside the config baked in at construction.
    const double ceres_final =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.final_cost;

    // With every image in the config nothing is baked in, so a fresh
    // evaluation of each written-back solution is its final cost.
    if (c.num_config_images == 0) {
      EXPECT_NEAR(CeresCost(options, config, ceres_reconstruction),
                  ceres_final,
                  1e-9 * ceres_final);
    }

    Reconstruction arael_reconstruction = reconstruction;
    const auto arael_summary =
        SolveArael(options, config, arael_reconstruction);
    ASSERT_EQ(arael_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const double arael_final = GetAraelSummary(arael_summary.get()).final_cost;
    EXPECT_NEAR(arael_final, ceres_final, 1e-5 * ceres_final);

    if (c.num_config_images == 0) {
      EXPECT_NEAR(CeresCost(options, config, arael_reconstruction),
                  arael_final,
                  1e-9 * arael_final);
    }

    EXPECT_THAT(ceres_reconstruction,
                ReconstructionNear(arael_reconstruction,
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

// arael's cost equals the Ceres backend's under every loss function
// COLMAP has, at a scale where the loss bends the noisy problem's
// residuals, with and without a weight.
TEST(AraelBundleAdjuster, LossesMatchCeres) {
  SetPRNGSeed();
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 2.0;
  synthetic_noise_options.point3D_stddev = 0.01;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions trivial;
  trivial.print_summary = false;
  const double trivial_cost = CeresCost(trivial, config, reconstruction);

  for (const CeresLossFunctionType loss : CeresLossFunctionTypeValues()) {
    for (const double weight : {1.0, 0.25}) {
      std::ostringstream name;
      name << loss << ", weight " << weight;
      SCOPED_TRACE(name.str());
      BundleAdjustmentOptions options;
      options.print_summary = false;
      options.ceres->loss_function_type = loss;
      options.ceres->loss_function_scale = 1.5;
      options.ceres->loss_function_weight = weight;
      options.arael->max_num_iterations = 1;
      const double ceres_cost = CeresCost(options, config, reconstruction);
      ASSERT_TRUE(std::isfinite(ceres_cost));
      if (loss != CeresLossFunctionType::TRIVIAL) {
        // the loss is at work on this problem
        EXPECT_LT(ceres_cost, 0.9 * weight * trivial_cost);
      }

      Reconstruction arael_reconstruction = reconstruction;
      const auto summary = SolveArael(options, config, arael_reconstruction);
      EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                  ceres_cost,
                  1e-9 * ceres_cost);
    }
  }
}

// A point moved to `in_cam` in the camera frame of the first image of
// its track; with `observed_x` set, that image's observation of it moves
// to that column.
struct PlacedPoint {
  Eigen::Vector3d in_cam;
  std::optional<double> observed_x;
};

struct ResidualCase {
  std::string name;
  CameraModelId camera_model_id;
  std::vector<double> camera_params;
  std::vector<PlacedPoint> placed;
};

// arael's cost equals the Ceres backend's on the same noisy problem, for
// every camera model, with points where the model's projection fails
// (a zero residual in both) or behaves at its edges: behind the camera,
// a negative division discriminant, EUCM's checks, FOV's series near
// omega = 0 and near the optical axis, the equirectangular seam.
TEST(AraelBundleAdjuster, ResidualsMatchCeres) {
  const std::vector<PlacedPoint> behind = {{{0.1, 0.1, -1.0}}};
  const std::vector<ResidualCase> cases = {
      {"pinhole", PinholeCameraModel::model_id, {1000, 1010, 512, 384}, behind},
      {"simple_pinhole",
       SimplePinholeCameraModel::model_id,
       {1000, 512, 384},
       behind},
      {"simple_radial",
       SimpleRadialCameraModel::model_id,
       {1000, 512, 384, -0.1},
       behind},
      {"radial",
       RadialCameraModel::model_id,
       {1000, 512, 384, -0.1, 0.02},
       behind},
      {"opencv",
       OpenCVCameraModel::model_id,
       {1000, 1010, 512, 384, -0.1, 0.02, 0.001, -0.002},
       behind},
      {"full_opencv",
       FullOpenCVCameraModel::model_id,
       {1000,
        1010,
        512,
        384,
        -0.1,
        0.02,
        0.001,
        -0.002,
        0.005,
        -0.05,
        0.01,
        0.002},
       behind},
      {"opencv_fisheye",
       OpenCVFisheyeCameraModel::model_id,
       {600, 610, 512, 384, -0.02, 0.005, -0.001, 0.0005},
       behind},
      {"thin_prism_fisheye",
       ThinPrismFisheyeCameraModel::model_id,
       {600,
        610,
        512,
        384,
        -0.02,
        0.005,
        0.001,
        -0.001,
        -0.001,
        0.0005,
        0.0005,
        -0.0005},
       behind},
      {"rad_tan_thin_prism_fisheye",
       RadTanThinPrismFisheyeModel::model_id,
       {600,
        610,
        512,
        384,
        -0.02,
        0.005,
        -0.001,
        0.0005,
        0.0001,
        -0.0001,
        0.001,
        -0.001,
        0.0005,
        -0.0005,
        0.0003,
        -0.0003},
       behind},
      {"simple_radial_fisheye",
       SimpleRadialFisheyeCameraModel::model_id,
       {600, 512, 384, -0.02},
       behind},
      {"radial_fisheye",
       RadialFisheyeCameraModel::model_id,
       {600, 512, 384, -0.02, 0.005},
       behind},
      {"fov", FOVCameraModel::model_id, {600, 610, 512, 384, 0.8}, behind},
      // Within 1e-2 of the optical axis: the series in the radius.
      {"fov/near_axis",
       FOVCameraModel::model_id,
       {600, 610, 512, 384, 0.8},
       {{{1e-3, 1e-3, 2.0}}}},
      // omega^2 below 1e-4: the series in omega.
      {"fov/small_omega",
       FOVCameraModel::model_id,
       {1000, 1010, 512, 384, 0.005},
       behind},
      {"simple_fisheye",
       SimpleFisheyeCameraModel::model_id,
       {600, 512, 384},
       behind},
      {"fisheye", FisheyeCameraModel::model_id, {600, 610, 512, 384}, behind},
      {"skewed_pinhole",
       SkewedPinholeCameraModel::model_id,
       {1000, 1010, 512, 384, 2.0},
       behind},
      {"simple_division",
       SimpleDivisionCameraModel::model_id,
       {1000, 512, 384, 0.1},
       {}},
      // Far off the axis: w^2 - 4 k (u^2 + v^2) < 0.
      {"simple_division/negative_discriminant",
       SimpleDivisionCameraModel::model_id,
       {1000, 512, 384, 0.1},
       {{{2.0, 1.0, 1.0}}}},
      // The division models check no depth: a point behind the camera
      // projects, far outside the image.
      {"division/behind",
       DivisionCameraModel::model_id,
       {1000, 1010, 512, 384, -0.1},
       {{{0.3, 0.2, -2.0}}}},
      {"eucm",
       EUCMCameraModel::model_id,
       {600, 610, 512, 384, 0.6, 1.1},
       behind},
      // A negative beta, far off the axis: beta (u^2 + v^2) + w^2 < 0.
      {"eucm/negative_radicand",
       EUCMCameraModel::model_id,
       {600, 610, 512, 384, 0.6, -0.5},
       {{{2.0, 1.0, 1.0}}}},
      // Behind the camera, near the seam at longitude pi: the projection
      // lands at the right edge and the observation at the left, so the
      // residual wraps across the seam.
      {"equirectangular",
       EquirectangularCameraModel::model_id,
       {1024, 768},
       {{{0.5, 0.1, -2.0}}, {{1e-3, 0.1, -2.0}, 0.5}}},
  };

  for (const ResidualCase& c : cases) {
    SCOPED_TRACE(c.name);
    SetPRNGSeed();

    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 1;
    synthetic_dataset_options.num_cameras_per_rig = 1;
    synthetic_dataset_options.num_frames_per_rig = 4;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = c.camera_model_id;
    synthetic_dataset_options.camera_width = 1024;
    synthetic_dataset_options.camera_height = 768;
    synthetic_dataset_options.camera_params = c.camera_params;
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    synthetic_noise_options.point3D_stddev = 0.1;
    synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
    synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    std::vector<point3D_t> point3D_ids;
    for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
      point3D_ids.push_back(point3D_id);
    }
    std::sort(point3D_ids.begin(), point3D_ids.end());
    ASSERT_LE(c.placed.size(), point3D_ids.size());
    for (size_t i = 0; i < c.placed.size(); ++i) {
      Point3D& point3D = reconstruction.Point3D(point3D_ids[i]);
      const TrackElement& element = point3D.track.Elements().front();
      Image& image = reconstruction.Image(element.image_id);
      point3D.xyz = Inverse(image.CamFromWorld()) * c.placed[i].in_cam;
      if (c.placed[i].observed_x) {
        image.Point2D(element.point2D_idx).xy.x() = *c.placed[i].observed_x;
      }
    }

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.mode = CameraParamBoundsMode::OFF;
    options.arael->max_num_iterations = 1;
    const double ceres_cost = CeresCost(options, config, reconstruction);
    ASSERT_TRUE(std::isfinite(ceres_cost));

    Reconstruction arael_reconstruction = reconstruction;
    const auto summary = SolveArael(options, config, arael_reconstruction);
    EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                ceres_cost,
                1e-9 * ceres_cost);
  }
}

// The prior on refined extra parameters is the Ceres backend's: its cost at
// the start and its optimum, for cameras of their own and in rigs, in both
// precisions, on the host and on arael's CPU device.
TEST(AraelBundleAdjuster, ExtraParamsPriorMatchesCeres) {
  for (const int num_cameras_per_rig : {1, 2}) {
    SCOPED_TRACE(num_cameras_per_rig);
    SetPRNGSeed(0);
    Reconstruction reconstruction;
    SyntheticDatasetOptions synthetic_dataset_options;
    synthetic_dataset_options.num_rigs = 1;
    synthetic_dataset_options.num_cameras_per_rig = num_cameras_per_rig;
    synthetic_dataset_options.num_frames_per_rig = 4;
    synthetic_dataset_options.num_points3D = 100;
    synthetic_dataset_options.camera_model_id = OpenCVCameraModel::model_id;
    synthetic_dataset_options.camera_width = 1024;
    synthetic_dataset_options.camera_height = 768;
    // The prior pulls towards zero. This much distortion makes it raise the
    // cost in every scene.
    synthetic_dataset_options.camera_params = {
        1000, 1010, 512, 384, -0.3, 0.1, 0.01, -0.01};
    SynthesizeDataset(synthetic_dataset_options, &reconstruction);
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 1.0;
    synthetic_noise_options.point3D_stddev = 0.01;
    SynthesizeNoise(synthetic_noise_options, &reconstruction);

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    for (const point3D_t point3D_id : {1, 2, 3}) {
      config.AddConstantPoint(point3D_id);
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.ceres->solver_options.max_num_iterations = 500;
    options.ceres->solver_options.function_tolerance = 1e-12;
    options.ceres->solver_options.gradient_tolerance = 1e-12;
    options.ceres->solver_options.parameter_tolerance = 1e-12;
    options.arael->max_num_iterations = 500;
    options.arael->rel_precision = 1e-12;

    double cost_without_prior = 0.0;
    // Strong enough to move the optimum.
    for (const double weight : {0.0, 1000.0}) {
      SCOPED_TRACE(weight);
      options.camera_prior.extra_params_weight = weight;
      Reconstruction ceres_reconstruction = reconstruction;
      const auto ceres_summary = CreateDefaultCeresBundleAdjuster(
                                     options, config, ceres_reconstruction)
                                     ->Solve();
      const auto& ceres =
          dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
              .ceres_summary;
      if (weight == 0.0) {
        cost_without_prior = ceres.final_cost;
      } else {
        ASSERT_GT(ceres.final_cost, 1.001 * cost_without_prior);
      }

      for (const AraelGpu gpu : {AraelGpu::NONE, AraelGpu::CPU}) {
        if (gpu == AraelGpu::CPU && !HasCpuDevice()) {
          continue;
        }
        for (const AraelPrecision precision :
             {AraelPrecision::F64, AraelPrecision::F32}) {
          if (precision == AraelPrecision::F32 && !IsAraelF32Available()) {
            continue;
          }
          std::ostringstream name;
          name << gpu << " " << precision;
          SCOPED_TRACE(name.str());
          Reconstruction arael_reconstruction = reconstruction;
          options.arael->gpu = gpu;
          options.arael->precision = precision;
          const auto summary =
              SolveArael(options, config, arael_reconstruction);
          const AraelBundleAdjustmentSummary& s =
              GetAraelSummary(summary.get());
          const double tolerance =
              precision == AraelPrecision::F64 ? 1e-6 : 1e-4;
          EXPECT_NEAR(s.initial_cost,
                      ceres.initial_cost,
                      tolerance * ceres.initial_cost);
          EXPECT_NEAR(
              s.final_cost, ceres.final_cost, tolerance * ceres.final_cost);
          EXPECT_EQ(s.num_residuals, ceres_summary->num_residuals);
          EXPECT_EQ(s.num_reprojection_observations,
                    ceres_summary->num_reprojection_observations);
        }
      }
    }
  }
}

// A pose-prior problem: a synthetic scene whose images carry position
// priors, changed as the fields say before both backends build their
// pose-prior adjusters from it.
struct PriorCase {
  std::string name;
  int num_cameras_per_rig = 1;
  // Noise on the prior positions, their covariance set to match; 0 keeps
  // them exact and without a covariance (the fallback standard deviation).
  double prior_position_stddev = 0.1;
  // Every n-th prior moved by 10 (0: none), under the robust prior loss.
  int outlier_every = 0;
  // Keep every n-th prior only.
  int keep_every = 1;
  // Hold every n-th frame's rig_from_world constant (0: none).
  int constant_frame_every = 0;
};

struct PriorProblem {
  Reconstruction reconstruction;
  BundleAdjustmentConfig config;
  BundleAdjustmentPriors priors;
  BundleAdjustmentOptions options;
};

PriorProblem MakePriorProblem(const PriorCase& c) {
  SetPRNGSeed();
  PriorProblem problem;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = c.num_cameras_per_rig;
  synthetic_dataset_options.num_frames_per_rig = 6;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.prior_position = true;
  // One database per case: the test's directory is shared by its cases.
  std::string database_name = c.name + ".db";
  std::replace(database_name.begin(), database_name.end(), '/', '_');
  auto database = Database::Open(CreateTestDir() / database_name);
  SynthesizeDataset(
      synthetic_dataset_options, &problem.reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  synthetic_noise_options.prior_position_stddev = c.prior_position_stddev;
  SynthesizeNoise(
      synthetic_noise_options, &problem.reconstruction, database.get());

  std::vector<PosePrior> pose_priors = database->ReadAllPosePriors();
  for (size_t i = 0; i < pose_priors.size(); ++i) {
    if (i % c.keep_every != 0) {
      continue;
    }
    PosePrior pose_prior = pose_priors[i];
    if (c.outlier_every > 0 && i % c.outlier_every == 0) {
      pose_prior.position += Eigen::Vector3d(10, 0, 0);
    }
    problem.priors.pose_priors.push_back(pose_prior);
  }

  for (const image_t image_id : problem.reconstruction.RegImageIds()) {
    problem.config.AddImage(image_id);
  }
  if (c.constant_frame_every > 0) {
    for (const frame_t frame_id : problem.reconstruction.RegFrameIds()) {
      if (frame_id % c.constant_frame_every == 0) {
        problem.config.SetConstantRigFromWorldPose(frame_id);
      }
    }
  }

  problem.options.print_summary = false;
  problem.options.ceres->solver_options.max_num_iterations = 500;
  problem.options.ceres->solver_options.function_tolerance = 1e-12;
  problem.options.ceres->solver_options.gradient_tolerance = 1e-12;
  problem.options.ceres->solver_options.parameter_tolerance = 1e-12;
  problem.options.arael->max_num_iterations = 500;
  problem.options.arael->rel_precision = 1e-12;
  problem.options.pose_prior.use_position = true;
  problem.options.pose_prior.position_alignment_ransac.random_seed = 0;
  if (c.outlier_every > 0) {
    problem.options.ceres->prior_position_loss_function_type =
        CeresLossFunctionType::CAUCHY;
  }
  return problem;
}

std::vector<PriorCase> PriorCases() {
  std::vector<PriorCase> cases;
  cases.push_back({"covariance"});
  cases.push_back({"fallback_stddev", 1, 0.0});
  cases.push_back({"rig", 3});
  cases.push_back({"outliers/robust_loss", 1, 0.1, 4});
  cases.push_back({"some_images", 1, 0.1, 0, 2});
  // Constant frame poses: the rig cameras' priors move only their rig
  // poses.
  cases.push_back({"rig/constant_frames", 3, 0.1, 0, 1, 2});
  // Fewer than three priors: no alignment and no prior residuals.
  cases.push_back({"two_priors", 1, 0.1, 0, 4});
  return cases;
}

// arael's adjuster starts a solve with position priors from the Ceres
// one's cost: the same alignment, normalization, prior residuals and
// weights.
TEST(AraelBundleAdjuster, PosePriorResidualsMatchCeres) {
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);

    // The Ceres backend's cost at the start: its problem is in the
    // normalized frame only during a solve, so a solve of no iterations
    // reports it.
    Reconstruction ceres_reconstruction = problem.reconstruction;
    BundleAdjustmentOptions ceres_options = problem.options;
    ceres_options.ceres->solver_options.max_num_iterations = 0;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(
            ceres_options, problem.config, ceres_reconstruction, problem.priors)
            ->Solve();
    const double ceres_cost =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.initial_cost;

    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;
    options.arael->max_num_iterations = 1;
    Reconstruction arael_reconstruction = problem.reconstruction;
    const auto summary =
        CreateDefaultAraelBundleAdjuster(
            options, problem.config, arael_reconstruction, problem.priors)
            ->Solve();
    EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
                ceres_cost,
                1e-9 * ceres_cost);
    EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
    EXPECT_EQ(summary->num_reprojection_observations,
              ceres_summary->num_reprojection_observations);
    // The alignment to the priors gives the reconstruction their metric
    // scale. The mapper rescales a reconstruction that is not marked so.
    const bool uses_priors = problem.priors.pose_priors.size() >= 3;
    EXPECT_EQ(ceres_reconstruction.HasMetricScale(), uses_priors);
    EXPECT_EQ(arael_reconstruction.HasMetricScale(), uses_priors);
  }
}

// A covariance that is not symmetric positive definite is an error, raised
// before the reconstruction is aligned to the priors.
TEST(AraelBundleAdjuster, PosePriorCovariances) {
  const PriorProblem problem = MakePriorProblem({"covariance"});
  BundleAdjustmentOptions options = problem.options;
  options.backend = BundleAdjustmentBackend::ARAEL;
  Eigen::Matrix3d asymmetric = Eigen::Matrix3d::Identity();
  asymmetric(0, 1) = 0.5;
  Eigen::Matrix3d singular = Eigen::Matrix3d::Identity();
  singular(2, 2) = 0.0;
  for (const Eigen::Matrix3d& covariance :
       {Eigen::Matrix3d(-Eigen::Matrix3d::Identity()),
        Eigen::Matrix3d(Eigen::Matrix3d::Zero()),
        singular,
        asymmetric}) {
    SCOPED_TRACE(covariance);
    BundleAdjustmentPriors priors = problem.priors;
    priors.pose_priors.back().position_covariance = covariance;
    Reconstruction reconstruction = problem.reconstruction;
    EXPECT_THROW(CreateDefaultAraelBundleAdjuster(
                     options, problem.config, reconstruction, priors),
                 std::invalid_argument);
    EXPECT_THAT(reconstruction, ReconstructionEq(problem.reconstruction));
    EXPECT_EQ(reconstruction.HasMetricScale(),
              problem.reconstruction.HasMetricScale());
  }

  // So is an inconsistent image, before the alignment to the priors.
  {
    Reconstruction other = problem.reconstruction;
    Reconstruction reconstruction = problem.reconstruction;
    Image& image = reconstruction.Image(1);
    image.SetCameraPtr(&other.Camera(image.CameraId()));
    EXPECT_THROW(CreateDefaultAraelBundleAdjuster(
                     options, problem.config, reconstruction, problem.priors),
                 std::invalid_argument);
    EXPECT_THAT(reconstruction, ReconstructionEq(problem.reconstruction));
    EXPECT_EQ(reconstruction.HasMetricScale(),
              problem.reconstruction.HasMetricScale());
  }

  // One that differs per axis, with correlations, weighs the priors as in the
  // Ceres backend.
  BundleAdjustmentPriors priors = problem.priors;
  for (PosePrior& prior : priors.pose_priors) {
    prior.position_covariance << 4e-2, 1e-2, 0, 1e-2, 1e-2, 2e-3, 0, 2e-3, 9e-2;
  }
  options.ceres->solver_options.max_num_iterations = 0;
  Reconstruction ceres_reconstruction = problem.reconstruction;
  const auto ceres_summary =
      CreateDefaultCeresBundleAdjuster(
          options, problem.config, ceres_reconstruction, priors)
          ->Solve();
  const double ceres_cost =
      dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
          .ceres_summary.initial_cost;
  Reconstruction arael_reconstruction = problem.reconstruction;
  const auto summary =
      CreateDefaultAraelBundleAdjuster(
          options, problem.config, arael_reconstruction, priors)
          ->Solve();
  EXPECT_NEAR(GetAraelSummary(summary.get()).initial_cost,
              ceres_cost,
              1e-9 * ceres_cost);
}

// A prior on a camera without observations keeps that camera in the
// problem, as in the Ceres backend: the priors are on the non-reference
// camera alone, whose images have lost their observations.
TEST(AraelBundleAdjuster, PosePriorOnRigCameraWithoutVisualObservations) {
  SetPRNGSeed();
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 60;
  synthetic_dataset_options.prior_position = true;
  auto database = Database::Open(CreateTestDir() / "database.db");
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  BundleAdjustmentConfig config;
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  FlatHashSet<image_t> non_ref_image_ids;
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    Image& image = gt_reconstruction.Image(image_id);
    if (!image.IsRefInFrame()) {
      non_ref_image_ids.insert(image_id);
      for (point2D_t j = 0; j < image.NumPoints2D(); ++j) {
        if (image.Point2D(j).HasPoint3D()) {
          gt_reconstruction.DeleteObservation(image_id, j);
        }
      }
    }
  }
  ASSERT_EQ(non_ref_image_ids.size(), 5);
  Reconstruction reconstruction = gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.01;
  noise_options.rig_from_world_rotation_stddev = 0.1;
  noise_options.rig_from_world_translation_stddev = 0.005;
  SynthesizeNoise(noise_options, &reconstruction);

  BundleAdjustmentPriors priors;
  for (PosePrior& prior : database->ReadAllPosePriors()) {
    if (non_ref_image_ids.count(prior.corr_data_id.id) > 0) {
      prior.position_covariance = 1e-4 * Eigen::Matrix3d::Identity();
      priors.pose_priors.push_back(prior);
    }
  }
  ASSERT_EQ(priors.pose_priors.size(), 5);

  reconstruction.Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_sensor_from_rig = false;
  options.pose_prior.use_position = true;
  options.pose_prior.position_alignment_ransac.random_seed = 0;

  // The Ceres backend's cost at the start, from a solve of no iterations.
  Reconstruction ceres_reconstruction = reconstruction;
  BundleAdjustmentOptions ceres_options = options;
  ceres_options.ceres->solver_options.max_num_iterations = 0;
  const auto ceres_summary =
      CreateDefaultCeresBundleAdjuster(
          ceres_options, config, ceres_reconstruction, priors)
          ->Solve();
  const double ceres_cost =
      dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
          .ceres_summary.initial_cost;

  options.backend = BundleAdjustmentBackend::ARAEL;
  const auto summary =
      CreateDefaultAraelBundleAdjuster(options, config, reconstruction, priors)
          ->Solve();
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(s.initial_cost, ceres_cost, 1e-9 * ceres_cost);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.05,
                                 /*max_proj_center_error=*/0.05,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

// Without the reference camera's images the poses within the rig are constant,
// also where refine_sensor_from_rig is on: a prior on an image of a constant
// frame then reaches no variable parameter, and is not counted.
TEST(AraelBundleAdjuster, PosePriorResidualCountsMatchCeres) {
  for (const bool refine_sensor_from_rig : {true, false}) {
    SCOPED_TRACE(refine_sensor_from_rig);
    PriorCase prior_case;
    prior_case.name = refine_sensor_from_rig ? "refined" : "constant";
    prior_case.num_cameras_per_rig = 2;
    PriorProblem problem = MakePriorProblem(prior_case);
    BundleAdjustmentConfig config;
    for (const image_t image_id : problem.reconstruction.RegImageIds()) {
      if (!problem.reconstruction.Image(image_id).IsRefInFrame()) {
        config.AddImage(image_id);
      }
    }
    config.SetConstantRigFromWorldPose(1);
    problem.options.refine_sensor_from_rig = refine_sensor_from_rig;
    problem.options.ceres->solver_options.max_num_iterations = 1;
    problem.options.arael->max_num_iterations = 1;

    Reconstruction ceres_reconstruction = problem.reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(
            problem.options, config, ceres_reconstruction, problem.priors)
            ->Solve();
    problem.options.backend = BundleAdjustmentBackend::ARAEL;
    const auto summary =
        CreateDefaultAraelBundleAdjuster(
            problem.options, config, problem.reconstruction, problem.priors)
            ->Solve();
    EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
    EXPECT_EQ(summary->num_reprojection_observations,
              ceres_summary->num_reprojection_observations);
  }
}

// Both backends' pose-prior adjusters reach the same optimum.
TEST(AraelBundleAdjuster, PosePriorMatchesCeresOptimum) {
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);

    Reconstruction ceres_reconstruction = problem.reconstruction;
    const auto ceres_summary =
        CreateDefaultCeresBundleAdjuster(problem.options,
                                         problem.config,
                                         ceres_reconstruction,
                                         problem.priors)
            ->Solve();
    ASSERT_EQ(ceres_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    const double ceres_final =
        dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
            .ceres_summary.final_cost;

    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;
    Reconstruction arael_reconstruction = problem.reconstruction;
    const auto arael_summary =
        CreateDefaultAraelBundleAdjuster(
            options, problem.config, arael_reconstruction, problem.priors)
            ->Solve();
    ASSERT_EQ(arael_summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    EXPECT_NEAR(GetAraelSummary(arael_summary.get()).final_cost,
                ceres_final,
                1e-5 * ceres_final);
    EXPECT_THAT(ceres_reconstruction,
                ReconstructionNear(arael_reconstruction,
                                   /*max_rotation_error_deg=*/1e-2,
                                   /*max_proj_center_error=*/1e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

// The f32 model with position priors, single cameras and rigs: it reaches
// the f64 model's result.
TEST(AraelBundleAdjuster, F32ModelPosePriors) {
  if (!IsAraelF32Available()) {
    GTEST_SKIP() << "this build has no single-precision model (ARAEL_F32)";
  }
  for (const PriorCase& c : PriorCases()) {
    SCOPED_TRACE(c.name);
    PriorProblem problem = MakePriorProblem(c);
    BundleAdjustmentOptions options = problem.options;
    options.backend = BundleAdjustmentBackend::ARAEL;

    const auto solve = [&](const AraelPrecision precision,
                           Reconstruction* reconstruction) {
      options.arael->precision = precision;
      return CreateDefaultAraelBundleAdjuster(
                 options, problem.config, *reconstruction, problem.priors)
          ->Solve();
    };
    Reconstruction in_f64 = problem.reconstruction;
    const auto f64_summary = solve(AraelPrecision::F64, &in_f64);
    ASSERT_TRUE(f64_summary->IsSolutionUsable());
    Reconstruction in_f32 = problem.reconstruction;
    const auto f32_summary = solve(AraelPrecision::F32, &in_f32);
    EXPECT_TRUE(f32_summary->IsSolutionUsable());
    const double f64_final = GetAraelSummary(f64_summary.get()).final_cost;
    EXPECT_NEAR(GetAraelSummary(f32_summary.get()).final_cost,
                f64_final,
                1e-3 * f64_final);
    EXPECT_THAT(in_f64,
                ReconstructionNear(in_f32,
                                   /*max_rotation_error_deg=*/5e-2,
                                   /*max_proj_center_error=*/5e-2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

// Smallest depth of any observation of a registered image.
double MinObservationDepth(const Reconstruction& reconstruction) {
  double min_depth = std::numeric_limits<double>::infinity();
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const Image& image = reconstruction.Image(image_id);
    const Rigid3d cam_from_world = image.CamFromWorld();
    for (const Point2D& point2D : image.Points2D()) {
      if (point2D.HasPoint3D()) {
        const Eigen::Vector3d point_in_cam =
            cam_from_world * reconstruction.Point3D(point2D.point3D_id).xyz;
        min_depth = std::min(min_depth, point_in_cam.z());
      }
    }
  }
  return min_depth;
}

// Points moved behind one of their cameras: that view's observation is
// zeroed, as in the Ceres backend, and the solve stays finite and lowers the
// cost. Whether the points' other views bring them back in front depends on
// the scene, for either backend, so it is not checked.
TEST(AraelBundleAdjuster, PointBehindCamera) {
  SetPRNGSeed(0);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  // Move five points behind the first camera of their track, at two
  // percent of their depth.
  std::vector<point3D_t> point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
  }
  std::sort(point3D_ids.begin(), point3D_ids.end());
  for (size_t i = 0; i < 5; ++i) {
    Point3D& point3D = reconstruction.Point3D(point3D_ids[i]);
    const image_t image_id = point3D.track.Elements().front().image_id;
    const Eigen::Vector3d proj_center =
        Inverse(reconstruction.Image(image_id).CamFromWorld()).translation();
    point3D.xyz = proj_center - 0.02 * (point3D.xyz - proj_center);
  }
  ASSERT_LT(MinObservationDepth(reconstruction), 0.0);

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.ceres->solver_options.max_num_iterations = 0;
  Reconstruction ceres_reconstruction = reconstruction;
  const auto ceres_summary =
      CreateDefaultCeresBundleAdjuster(options, config, ceres_reconstruction)
          ->Solve();
  const double ceres_initial_cost =
      dynamic_cast<const CeresBundleAdjustmentSummary&>(*ceres_summary)
          .ceres_summary.initial_cost;

  const auto summary = SolveArael(options, config, reconstruction);
  ASSERT_TRUE(summary->IsSolutionUsable());
  const AraelBundleAdjustmentSummary& s = GetAraelSummary(summary.get());
  EXPECT_NEAR(s.initial_cost, ceres_initial_cost, 1e-9 * ceres_initial_cost);
  EXPECT_LT(s.final_cost, s.initial_cost);
  for (const auto& [_, point3D] : reconstruction.Points3D()) {
    EXPECT_TRUE(point3D.xyz.allFinite());
  }
  for (const image_t image_id : reconstruction.RegImageIds()) {
    EXPECT_TRUE(
        reconstruction.Image(image_id).CamFromWorld().ToMatrix().allFinite());
  }
}

// A point behind every camera that observes it has all its observations
// zeroed and so no curvature. The solve converges and the point stays where it
// was.
TEST(AraelBundleAdjuster, PointWithoutActiveObservations) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Keep two observations of one point and move it behind both cameras,
  // far out along the opposite of their viewing directions.
  std::vector<point3D_t> point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
  }
  std::sort(point3D_ids.begin(), point3D_ids.end());
  const point3D_t point3D_id = point3D_ids.front();
  const std::vector<TrackElement> elements =
      reconstruction.Point3D(point3D_id).track.Elements();
  ASSERT_GE(elements.size(), 3);
  for (size_t i = 2; i < elements.size(); ++i) {
    reconstruction.DeleteObservation(elements[i].image_id,
                                     elements[i].point2D_idx);
  }
  Eigen::Vector3d viewing_sum = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < 2; ++i) {
    const Rigid3d world_from_cam =
        Inverse(reconstruction.Image(elements[i].image_id).CamFromWorld());
    viewing_sum += world_from_cam.rotation() * Eigen::Vector3d::UnitZ();
  }
  const Eigen::Vector3d xyz_behind = -1e3 * viewing_sum;
  reconstruction.Point3D(point3D_id).xyz = xyz_behind;
  for (size_t i = 0; i < 2; ++i) {
    const Rigid3d cam_from_world =
        reconstruction.Image(elements[i].image_id).CamFromWorld();
    ASSERT_LT((cam_from_world * xyz_behind).z(), 0.0);
  }

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  {
    // Without min_diagonal nothing damps the point.
    Reconstruction copy = reconstruction;
    BundleAdjustmentOptions options;
    options.arael->min_diagonal = 0;
    const auto summary = SolveArael(options, config, copy);
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::FAILURE);
    EXPECT_NE(GetAraelSummary(summary.get())
                  .termination_reason.find("Hessian diagonal"),
              std::string::npos);
  }

  const auto summary =
      SolveArael(BundleAdjustmentOptions(), config, reconstruction);
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_TRUE(std::isfinite(GetAraelSummary(summary.get()).final_cost));
  EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz, xyz_behind);
}

}  // namespace
}  // namespace colmap
