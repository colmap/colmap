// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/reprojection_error.h"

#include "colmap/geometry/rigid3.h"
#include "colmap/math/random.h"
#include "colmap/sensor/models.h"
#include "colmap/util/eigen_matchers.h"

#include <algorithm>
#include <cmath>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(ReprojErrorCostFunctor, Nominal) {
  using CostFunctor = ReprojErrorCostFunctor<SimplePinholeCameraModel>;
  std::unique_ptr<ceres::CostFunction> cost_function(
      CostFunctor::Create(Eigen::Vector2d::Zero()));
  double cam_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double point3D[3] = {0, 0, 1};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[3] = {point3D, cam_from_world, camera_params};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);

  point3D[1] = 1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 1);

  camera_params[0] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  point3D[0] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);

  point3D[2] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);
}

void ExpectZeroesResidualsAndJacobians(
    const ceres::CostFunction& cost_function,
    const std::vector<const double*>& parameters) {
  const std::vector<int32_t>& block_sizes =
      cost_function.parameter_block_sizes();
  double residuals[2] = {1.0, 1.0};
  std::vector<std::vector<double>> jac_storage(block_sizes.size());
  std::vector<double*> jacobians(block_sizes.size());
  for (size_t i = 0; i < block_sizes.size(); ++i) {
    jac_storage[i].assign(2 * block_sizes[i], 1.0);
    jacobians[i] = jac_storage[i].data();
  }
  EXPECT_TRUE(
      cost_function.Evaluate(parameters.data(), residuals, jacobians.data()));
  EXPECT_EQ(residuals[0], 0.0);
  EXPECT_EQ(residuals[1], 0.0);
  for (const auto& jac : jac_storage) {
    for (double v : jac) {
      EXPECT_EQ(v, 0.0);
    }
  }
}

TEST(AnalyticalReprojError, BehindCameraZeroesResidualsAndJacobians) {
  using CameraModel = SimplePinholeCameraModel;
  const Eigen::Vector2d kPoint2D = Eigen::Vector2d::Zero();
  const double identity_pose[7] = {0, 0, 0, 1, 0, 0, 0};
  const double point3D[3] = {0, 0, -1};
  const double camera_params[CameraModel::num_params] = {1, 0, 0};

  ExpectZeroesResidualsAndJacobians(
      AnalyticalReprojErrorCostFunction<CameraModel>(kPoint2D),
      {point3D, identity_pose, camera_params});
  ExpectZeroesResidualsAndJacobians(
      AnalyticalReprojErrorConstantPoseCostFunction<CameraModel>(kPoint2D,
                                                                 Rigid3d()),
      {point3D, camera_params});
  ExpectZeroesResidualsAndJacobians(
      AnalyticalReprojErrorConstantPoint3DCostFunction<CameraModel>(
          kPoint2D, Eigen::Vector3d(0, 0, -1)),
      {identity_pose, camera_params});
  ExpectZeroesResidualsAndJacobians(
      AnalyticalRigReprojErrorCostFunction<CameraModel>(kPoint2D),
      {point3D, identity_pose, identity_pose, camera_params});
  ExpectZeroesResidualsAndJacobians(
      AnalyticalRigReprojErrorConstantRigCostFunction<CameraModel>(kPoint2D,
                                                                   Rigid3d()),
      {point3D, identity_pose, camera_params});
  for (const bool use_log_scale : {true, false}) {
    const double scaled_pose[8] = {
        0, 0, 0, 1, 0, 0, 0, use_log_scale ? 0.0 : 1.0};
    ExpectZeroesResidualsAndJacobians(
        AnalyticalScaledRigReprojErrorCostFunction<CameraModel>(kPoint2D,
                                                                use_log_scale),
        {point3D, identity_pose, scaled_pose, camera_params});
  }
}

// Compares analytical residuals and full Jacobians against Ceres autodiff.
// When check_partial_jacobians is true, also verifies jacobians == nullptr and
// single-block-null Jacobian evaluations match the full-Jacobian result.
void ExpectAnalyticalMatchesAutoDiff(
    ceres::CostFunction* analytical,
    ceres::CostFunction* autodiff,
    const std::vector<double*>& parameter_blocks,
    bool check_partial_jacobians = false) {
  constexpr double kEps = 1e-10;

  const std::vector<int32_t>& block_sizes = analytical->parameter_block_sizes();
  const size_t num_blocks = block_sizes.size();
  ASSERT_EQ(block_sizes, autodiff->parameter_block_sizes());
  ASSERT_EQ(analytical->num_residuals(), 2);
  ASSERT_EQ(autodiff->num_residuals(), 2);
  ASSERT_EQ(parameter_blocks.size(), num_blocks);

  Eigen::Vector2d analytical_res;
  Eigen::Vector2d autodiff_res;
  std::vector<std::vector<double>> analytical_jac_storage(num_blocks);
  std::vector<std::vector<double>> autodiff_jac_storage(num_blocks);
  std::vector<double*> analytical_jacs(num_blocks);
  std::vector<double*> autodiff_jacs(num_blocks);
  for (size_t i = 0; i < num_blocks; ++i) {
    analytical_jac_storage[i].assign(2 * block_sizes[i], 0.0);
    autodiff_jac_storage[i].assign(2 * block_sizes[i], 0.0);
    analytical_jacs[i] = analytical_jac_storage[i].data();
    autodiff_jacs[i] = autodiff_jac_storage[i].data();
  }

  ASSERT_TRUE(analytical->Evaluate(
      parameter_blocks.data(), analytical_res.data(), analytical_jacs.data()));
  ASSERT_TRUE(autodiff->Evaluate(
      parameter_blocks.data(), autodiff_res.data(), autodiff_jacs.data()));
  EXPECT_THAT(analytical_res, EigenMatrixNear(autodiff_res, kEps));
  for (size_t i = 0; i < num_blocks; ++i) {
    const Eigen::Map<
        const Eigen::Matrix<double, 2, Eigen::Dynamic, Eigen::RowMajor>>
        j_an(analytical_jac_storage[i].data(), 2, block_sizes[i]);
    const Eigen::Map<
        const Eigen::Matrix<double, 2, Eigen::Dynamic, Eigen::RowMajor>>
        j_ad(autodiff_jac_storage[i].data(), 2, block_sizes[i]);
    EXPECT_THAT(j_an, EigenMatrixNear(j_ad, kEps)) << "Jacobian block " << i;
  }

  if (check_partial_jacobians) {
    Eigen::Vector2d res_no_jac;
    ASSERT_TRUE(analytical->Evaluate(
        parameter_blocks.data(), res_no_jac.data(), nullptr));
    EXPECT_EQ(res_no_jac, analytical_res);

    for (size_t skip = 0; skip < num_blocks; ++skip) {
      Eigen::Vector2d res;
      std::vector<std::vector<double>> sub_storage(num_blocks);
      std::vector<double*> sub_jacs(num_blocks, nullptr);
      for (size_t i = 0; i < num_blocks; ++i) {
        if (i != skip) {
          sub_storage[i].assign(2 * block_sizes[i], -12345.0);
          sub_jacs[i] = sub_storage[i].data();
        }
      }
      ASSERT_TRUE(analytical->Evaluate(
          parameter_blocks.data(), res.data(), sub_jacs.data()));
      EXPECT_EQ(res, analytical_res);
      for (size_t i = 0; i < num_blocks; ++i) {
        if (i != skip) {
          EXPECT_EQ(sub_storage[i], analytical_jac_storage[i]);
        }
      }
    }
  }
}

template <typename CameraModel>
struct CameraModelTag {
  using Model = CameraModel;
};

template <typename Func>
void RunForAllCameraModels(const Func& func) {
  func(CameraModelTag<SimplePinholeCameraModel>{}, {200, 100, 120});
  func(CameraModelTag<PinholeCameraModel>{}, {200, 210, 100, 120});
  func(CameraModelTag<SimpleRadialCameraModel>{}, {200, 100, 120, 0.1});
  func(CameraModelTag<RadialCameraModel>{}, {200, 100, 120, 0.1, 0.05});
  func(CameraModelTag<OpenCVCameraModel>{},
       {200, 210, 100, 120, -0.1, 0.05, -0.001, 0.002});
  func(
      CameraModelTag<FullOpenCVCameraModel>{},
      {200, 210, 100, 120, -0.1, 0.05, -0.001, 0.002, 0.01, 0.02, -0.02, 0.01});
  func(CameraModelTag<FOVCameraModel>{}, {200, 210, 100, 120, 0.9});
  func(CameraModelTag<SimpleRadialFisheyeCameraModel>{}, {200, 100, 120, 0.1});
  func(CameraModelTag<RadialFisheyeCameraModel>{}, {200, 100, 120, 0.1, 0.02});
  func(CameraModelTag<OpenCVFisheyeCameraModel>{},
       {200, 210, 100, 120, -0.05, 0.02, -0.001, 0.001});
  func(CameraModelTag<ThinPrismFisheyeCameraModel>{},
       {200,
        210,
        100,
        120,
        -0.05,
        0.02,
        -0.001,
        0.001,
        0.001,
        0.002,
        0.001,
        -0.001});
  func(CameraModelTag<RadTanThinPrismFisheyeModel>{},
       {200,
        210,
        100,
        120,
        -0.05,
        0.02,
        -0.005,
        0.001,
        0.0005,
        0.0002,
        -0.001,
        0.001,
        0.001,
        -0.001,
        0.0005,
        -0.0005});
  func(CameraModelTag<SimpleFisheyeCameraModel>{}, {200, 100, 120});
  func(CameraModelTag<FisheyeCameraModel>{}, {200, 210, 100, 120});
  func(CameraModelTag<SimpleDivisionCameraModel>{}, {200, 100, 120, 0.1});
  func(CameraModelTag<DivisionCameraModel>{}, {200, 210, 100, 120, 0.1});
  func(CameraModelTag<EUCMCameraModel>{}, {200, 210, 100, 120, 0.6, 1.2});
  func(CameraModelTag<SkewedPinholeCameraModel>{}, {200, 210, 100, 120, 0.5});
  func(CameraModelTag<EquirectangularCameraModel>{}, {1000, 500});
}

template <typename Func>
void ForEachValidCameraSample(const Func& func) {
  SetPRNGSeed(42);
  int checked = 0;
  for (const double x : {-1, 0, 1}) {
    for (const double y : {-1, 0, 1}) {
      for (const double z : {0, 1, 2, 3}) {
        Rigid3d cam_from_world(Eigen::Quaterniond(Eigen::AngleAxisd(
                                   RandomUniformReal<double>(0, 2 * EIGEN_PI),
                                   Eigen::Vector3d(0.1, -0.1, 1).normalized())),
                               Eigen::Vector3d(1, 2, 3));
        Eigen::Vector3d point3D(x, y, z);
        const Eigen::Vector3d point3D_in_cam = cam_from_world * point3D;
        if (point3D_in_cam.z() < 0.5 ||
            point3D_in_cam.hnormalized().norm() > 0.8) {
          continue;
        }
        func(point3D, cam_from_world, checked);
        ++checked;
      }
    }
  }
  EXPECT_GT(checked, 0);
}

template <typename Func>
void ForEachValidRigSample(double scale,
                           const Eigen::Vector3d& rig_translation,
                           const Func& func) {
  SetPRNGSeed(42);
  int checked = 0;
  for (const double x : {-1, 0, 1}) {
    for (const double y : {-1, 0, 1}) {
      for (const double z : {1, 2, 3}) {
        Rigid3d cam_from_rig(Eigen::Quaterniond(Eigen::AngleAxisd(
                                 RandomUniformReal<double>(0, 2 * EIGEN_PI),
                                 Eigen::Vector3d(-0.2, 0.3, 1).normalized())),
                             Eigen::Vector3d(0.2, -0.1, 0.5));
        Rigid3d rig_from_world(Eigen::Quaterniond(Eigen::AngleAxisd(
                                   RandomUniformReal<double>(0, 2 * EIGEN_PI),
                                   Eigen::Vector3d(0.1, -0.1, 1).normalized())),
                               rig_translation);
        Eigen::Vector3d point3D(x, y, z);
        const Eigen::Vector3d point3D_in_rig =
            scale * (rig_from_world.rotation() * point3D) +
            rig_from_world.translation();
        const Eigen::Vector3d point3D_in_cam = cam_from_rig * point3D_in_rig;
        if (point3D_in_cam.z() < 0.5 ||
            point3D_in_cam.hnormalized().norm() > 0.8) {
          continue;
        }
        func(point3D, cam_from_rig, rig_from_world, checked);
        ++checked;
      }
    }
  }
  EXPECT_GT(checked, 0);
}

TEST(ReprojErrorCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  RunForAllCameraModels([&](auto tag,
                            const std::vector<double>& camera_params) {
    using CameraModel = typename decltype(tag)::Model;
    AnalyticalReprojErrorCostFunction<CameraModel> analytical(kPoint2D);
    std::unique_ptr<ceres::CostFunction> autodiff(
        ReprojErrorCostFunctor<CameraModel>::Create(kPoint2D));
    ForEachValidCameraSample(
        [&](Eigen::Vector3d& point3D, Rigid3d& cam_from_world, int checked) {
          std::vector<double> params = camera_params;
          ExpectAnalyticalMatchesAutoDiff(
              &analytical,
              autodiff.get(),
              {point3D.data(), cam_from_world.params.data(), params.data()},
              /*check_partial_jacobians=*/checked == 0);
        });
  });
}

TEST(ReprojErrorConstantPoseCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  RunForAllCameraModels([&](auto tag,
                            const std::vector<double>& camera_params) {
    using CameraModel = typename decltype(tag)::Model;
    ForEachValidCameraSample(
        [&](Eigen::Vector3d& point3D, Rigid3d& cam_from_world, int checked) {
          std::vector<double> params = camera_params;
          AnalyticalReprojErrorConstantPoseCostFunction<CameraModel> analytical(
              kPoint2D, cam_from_world);
          std::unique_ptr<ceres::CostFunction> autodiff(
              ReprojErrorConstantPoseCostFunctor<CameraModel>::Create(
                  kPoint2D, cam_from_world));
          ExpectAnalyticalMatchesAutoDiff(
              &analytical,
              autodiff.get(),
              {point3D.data(), params.data()},
              /*check_partial_jacobians=*/checked == 0);
        });
  });
}
TEST(ReprojErrorConstantPoseCostFunctor, Nominal) {
  Rigid3d cam_from_world;
  std::unique_ptr<ceres::CostFunction> cost_function(
      ReprojErrorConstantPoseCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero(), cam_from_world));
  double point3D[3] = {0, 0, 1};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[2] = {point3D, camera_params};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);

  point3D[1] = 1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 1);

  camera_params[0] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  point3D[0] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);
}

TEST(ReprojErrorConstantPoint3DCostFunctor, Nominal) {
  Eigen::Vector2d point2D = Eigen::Vector2d::Zero();
  Eigen::Vector3d point3D;
  point3D << 0, 0, 1;

  double cam_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[2] = {cam_from_world, camera_params};

  {
    std::unique_ptr<ceres::CostFunction> cost_function(
        ReprojErrorConstantPoint3DCostFunctor<SimplePinholeCameraModel>::Create(
            point2D, point3D));
    EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
    EXPECT_EQ(residuals[0], 0);
    EXPECT_EQ(residuals[1], 0);
  }

  {
    point3D[1] = 1;
    std::unique_ptr<ceres::CostFunction> cost_function(
        ReprojErrorConstantPoint3DCostFunctor<SimplePinholeCameraModel>::Create(
            point2D, point3D));
    EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
    EXPECT_EQ(residuals[0], 0);
    EXPECT_EQ(residuals[1], 1);
  }

  {
    camera_params[0] = 2;
    std::unique_ptr<ceres::CostFunction> cost_function(
        ReprojErrorConstantPoint3DCostFunctor<SimplePinholeCameraModel>::Create(
            point2D, point3D));
    EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
    EXPECT_EQ(residuals[0], 0);
    EXPECT_EQ(residuals[1], 2);
  }

  {
    point3D[0] = -1;
    std::unique_ptr<ceres::CostFunction> cost_function(
        ReprojErrorConstantPoint3DCostFunctor<SimplePinholeCameraModel>::Create(
            point2D, point3D));
    EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
    EXPECT_EQ(residuals[0], -2);
    EXPECT_EQ(residuals[1], 2);
  }
}

TEST(CovarianceWeightedCostFunctor, ReprojErrorCostFunctor) {
  using CostFunctor = ReprojErrorCostFunctor<SimplePinholeCameraModel>;
  double cam_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double point3D[3] = {-1, 1, 1};
  double camera_params[3] = {2, 0, 0};
  double residuals[2];
  const double* parameters[3] = {point3D, cam_from_world, camera_params};

  std::unique_ptr<ceres::CostFunction> cost_function1(
      CovarianceWeightedCostFunctor<CostFunctor>::Create(
          Eigen::Matrix2d::Identity(), Eigen::Vector2d::Zero()));
  EXPECT_TRUE(cost_function1->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);

  std::unique_ptr<ceres::CostFunction> cost_function2(
      CovarianceWeightedCostFunctor<CostFunctor>::Create(
          4 * Eigen::Matrix2d::Identity(), Eigen::Vector2d::Zero()));
  EXPECT_TRUE(cost_function2->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -1);
  EXPECT_EQ(residuals[1], 1);
}

// The weighted dispatch must agree with whitening the dispatched cost function
// by hand, for every camera model. This is what lets the inner cost function
// keep its analytical jacobian.
template <typename CameraModel>
void TestWeightedCameraCostFunction() {
  const Eigen::Vector2d point2D(0.7, -0.3);
  const double stddev = 2.0;
  const Eigen::Matrix2d covariance =
      stddev * stddev * Eigen::Matrix2d::Identity();

  double cam_from_world[7] = {0, 0, 0, 1, 0.1, 0.2, 3.0};
  double point3D[3] = {0.3, -0.2, 5.0};
  std::vector<double> camera_params(CameraModel::num_params, 0.0);
  for (size_t i = 0; i < camera_params.size(); ++i) {
    camera_params[i] = 0.1 * (i + 1);
  }
  camera_params[0] = 100.0;
  const double* parameters[3] = {point3D, cam_from_world, camera_params.data()};

  std::unique_ptr<ceres::CostFunction> unweighted(
      CreateCameraCostFunction<ReprojErrorCostFunctor>(CameraModel::model_id,
                                                       point2D));
  std::unique_ptr<ceres::CostFunction> cov_weighted(
      CreateCovarianceWeightedCameraCostFunction<ReprojErrorCostFunctor>(
          CameraModel::model_id, covariance, point2D));
  std::unique_ptr<ceres::CostFunction> scale_weighted(
      CreateScaleWeightedCameraCostFunction<ReprojErrorCostFunctor>(
          CameraModel::model_id, stddev, point2D));

  const int num_params = CameraModel::num_params;
  Eigen::Vector2d unweighted_residuals;
  Eigen::Vector2d cov_residuals;
  Eigen::Vector2d scale_residuals;
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> unweighted_jacobian_point;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> unweighted_jacobian_pose;
  Eigen::MatrixXd unweighted_jacobian_params(2, num_params);
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> cov_jacobian_point;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> cov_jacobian_pose;
  Eigen::MatrixXd cov_jacobian_params(2, num_params);
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> scale_jacobian_point;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> scale_jacobian_pose;
  Eigen::MatrixXd scale_jacobian_params(2, num_params);
  double* unweighted_jacobians[3] = {unweighted_jacobian_point.data(),
                                     unweighted_jacobian_pose.data(),
                                     unweighted_jacobian_params.data()};
  double* cov_jacobians[3] = {cov_jacobian_point.data(),
                              cov_jacobian_pose.data(),
                              cov_jacobian_params.data()};
  double* scale_jacobians[3] = {scale_jacobian_point.data(),
                                scale_jacobian_pose.data(),
                                scale_jacobian_params.data()};

  ASSERT_TRUE(unweighted->Evaluate(
      parameters, unweighted_residuals.data(), unweighted_jacobians));
  ASSERT_TRUE(
      cov_weighted->Evaluate(parameters, cov_residuals.data(), cov_jacobians));
  ASSERT_TRUE(scale_weighted->Evaluate(
      parameters, scale_residuals.data(), scale_jacobians));

  // Whitening by an isotropic covariance is a division by stddev.
  EXPECT_THAT(
      cov_residuals,
      EigenMatrixNear(Eigen::Vector2d(unweighted_residuals / stddev), 1e-10));
  EXPECT_THAT(cov_jacobian_point,
              EigenMatrixNear(Eigen::Matrix<double, 2, 3, Eigen::RowMajor>(
                                  unweighted_jacobian_point / stddev),
                              1e-10));
  EXPECT_THAT(cov_jacobian_pose,
              EigenMatrixNear(Eigen::Matrix<double, 2, 7, Eigen::RowMajor>(
                                  unweighted_jacobian_pose / stddev),
                              1e-10));
  EXPECT_THAT(cov_jacobian_params,
              EigenMatrixNear(
                  Eigen::MatrixXd(unweighted_jacobian_params / stddev), 1e-10));

  // The scale form must match the equivalent isotropic covariance.
  EXPECT_THAT(scale_residuals, EigenMatrixNear(cov_residuals, 1e-10));
  EXPECT_THAT(scale_jacobian_point, EigenMatrixNear(cov_jacobian_point, 1e-10));
  EXPECT_THAT(scale_jacobian_pose, EigenMatrixNear(cov_jacobian_pose, 1e-10));
  EXPECT_THAT(scale_jacobian_params,
              EigenMatrixNear(cov_jacobian_params, 1e-10));
}

TEST(WeightedCameraCostFunction, MatchesDispatchedCostFunction) {
  TestWeightedCameraCostFunction<SimplePinholeCameraModel>();
  TestWeightedCameraCostFunction<PinholeCameraModel>();
  TestWeightedCameraCostFunction<SimpleRadialCameraModel>();
  TestWeightedCameraCostFunction<RadialCameraModel>();
  TestWeightedCameraCostFunction<OpenCVCameraModel>();
  TestWeightedCameraCostFunction<FullOpenCVCameraModel>();
}

TEST(RigReprojErrorCostFunctor, Nominal) {
  std::unique_ptr<ceres::CostFunction> cost_function(
      RigReprojErrorCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero()));
  double cam_from_rig[7] = {0, 0, 0, 1, 0, 0, -1};
  double rig_from_world[7] = {0, 0, 0, 1, 0, 0, 1};
  double point3D[3] = {0, 0, 1};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[4] = {
      point3D, cam_from_rig, rig_from_world, camera_params};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);

  point3D[1] = 1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 1);

  camera_params[0] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  point3D[0] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);
}

TEST(ScaledRigReprojErrorCostFunctor, Nominal) {
  std::unique_ptr<ceres::CostFunction> cost_function(
      ScaledRigReprojErrorCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero()));
  double cam_from_rig[7] = {0, 0, 0, 1, 0, 0, -1};
  double rig_from_world[8] = {0, 0, 0, 1, 0, 0, 1, 0};
  double point3D[3] = {0, 0, 1};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[4] = {
      point3D, cam_from_rig, rig_from_world, camera_params};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);

  point3D[1] = 1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 1);

  camera_params[0] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  point3D[0] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);

  // Observations behind the camera contribute a zero residual.
  point3D[2] = -3;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);
}

TEST(ScaledRigReprojErrorCostFunctor, Scale) {
  double cam_from_rig[7] = {0, 0, 0, 1, 0, 0, 0};
  double rig_from_world[8] = {0, 0, 0, 1, 0, 0, 1, std::log(2.)};
  double point3D[3] = {0, 1, 0};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[4] = {
      point3D, cam_from_rig, rig_from_world, camera_params};

  std::unique_ptr<ceres::CostFunction> log_scale_cost_function(
      ScaledRigReprojErrorCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero(), /*use_log_scale=*/true));
  EXPECT_TRUE(
      log_scale_cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  // The same scale, stored directly instead of in log-space.
  std::unique_ptr<ceres::CostFunction> cost_function(
      ScaledRigReprojErrorCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero(), /*use_log_scale=*/false));
  rig_from_world[7] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);
}

TEST(RigReprojErrorConstantRigCostFunctor, Nominal) {
  Rigid3d cam_from_rig;
  cam_from_rig.translation() << 0, 0, -1;
  std::unique_ptr<ceres::CostFunction> cost_function(
      RigReprojErrorConstantRigCostFunctor<SimplePinholeCameraModel>::Create(
          Eigen::Vector2d::Zero(), cam_from_rig));

  double rig_from_world[7] = {0, 0, 0, 1, 0, 0, 1};
  double point3D[3] = {0, 0, 1};
  double camera_params[3] = {1, 0, 0};
  double residuals[2];
  const double* parameters[3] = {point3D, rig_from_world, camera_params};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 0);

  point3D[1] = 1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 1);

  camera_params[0] = 2;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);
  EXPECT_EQ(residuals[1], 2);

  point3D[0] = -1;
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);
  EXPECT_EQ(residuals[1], 2);
}

constexpr double kEquirectangularCameraWidth = 1000;
constexpr double kEquirectangularCameraHeight = 500;

TEST(WrapEquirectangularHorizontalSeam, Nominal) {
  const double camera_params[2] = {kEquirectangularCameraWidth,
                                   kEquirectangularCameraHeight};

  // No-op for non-periodic models, regardless of residual magnitude.
  {
    double residuals[2] = {993.0, -7.0};
    WrapEquirectangularHorizontalSeam<SimplePinholeCameraModel>(camera_params,
                                                                residuals);
    EXPECT_EQ(residuals[0], 993.0);
    EXPECT_EQ(residuals[1], -7.0);
  }

  // Equirectangular folds the x-residual into [-w/2, w/2); y is untouched.
  {
    double residuals[2] = {1000.0, 5.0};  // Exactly one period -> 0.
    WrapEquirectangularHorizontalSeam<EquirectangularCameraModel>(camera_params,
                                                                  residuals);
    EXPECT_EQ(residuals[0], 0.0);
    EXPECT_EQ(residuals[1], 5.0);
  }
  {
    double residuals[2] = {998.0, 0.0};  // Just under a period -> -2.
    WrapEquirectangularHorizontalSeam<EquirectangularCameraModel>(camera_params,
                                                                  residuals);
    EXPECT_EQ(residuals[0], -2.0);
  }
  {
    double residuals[2] = {-998.0, 0.0};
    WrapEquirectangularHorizontalSeam<EquirectangularCameraModel>(camera_params,
                                                                  residuals);
    EXPECT_EQ(residuals[0], 2.0);
  }
  {
    double residuals[2] = {-3.0, 0.0};  // Already minimal -> unchanged.
    WrapEquirectangularHorizontalSeam<EquirectangularCameraModel>(camera_params,
                                                                  residuals);
    EXPECT_EQ(residuals[0], -3.0);
  }
  {
    double residuals[2] = {500.0, 0.0};  // +w/2 boundary folds to -w/2.
    WrapEquirectangularHorizontalSeam<EquirectangularCameraModel>(camera_params,
                                                                  residuals);
    EXPECT_EQ(residuals[0], -500.0);
  }
}

template <template <typename> class CostFunctor, typename... Args>
void ExpectEquirectangularSeamWrap(const std::vector<double*>& parameters,
                                   const Args&... args) {
  const Eigen::Vector2d point2D(2, kEquirectangularCameraHeight / 2);
  std::unique_ptr<ceres::CostFunction> autodiff(
      CostFunctor<EquirectangularCameraModel>::Create(point2D, args...));
  std::unique_ptr<ceres::CostFunction> analytical(
      CreateCameraCostFunction<CostFunctor>(
          EquirectangularCameraModel::model_id, point2D, args...));
  double residuals[2];
  EXPECT_TRUE(autodiff->Evaluate(parameters.data(), residuals, nullptr));
  EXPECT_EQ(residuals[0], -2);  // Raw ~w folded into [-w/2, w/2).
  EXPECT_EQ(residuals[1], 0);
  ExpectAnalyticalMatchesAutoDiff(analytical.get(), autodiff.get(), parameters);
}

TEST(ReprojErrorCostFunctor, EquirectangularSeamWrap) {
  double cam_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double point3D[3] = {0, 0, -1};  // Azimuth = ±π -> projects to x = w.
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<ReprojErrorCostFunctor>(
      {point3D, cam_from_world, camera_params});
}

TEST(ReprojErrorConstantPoseCostFunctor, EquirectangularSeamWrap) {
  const Rigid3d cam_from_world;
  double point3D[3] = {0, 0, -1};
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<ReprojErrorConstantPoseCostFunctor>(
      {point3D, camera_params}, cam_from_world);
}

TEST(ReprojErrorConstantPoint3DCostFunctor, EquirectangularSeamWrap) {
  const Eigen::Vector3d point3D(0, 0, -1);
  double cam_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<ReprojErrorConstantPoint3DCostFunctor>(
      {cam_from_world, camera_params}, point3D);
}

TEST(RigReprojErrorCostFunctor, EquirectangularSeamWrap) {
  double cam_from_rig[7] = {0, 0, 0, 1, 0, 0, 0};
  double rig_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double point3D[3] = {0, 0, -1};
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<RigReprojErrorCostFunctor>(
      {point3D, cam_from_rig, rig_from_world, camera_params});
}

TEST(ScaledRigReprojErrorCostFunctor, EquirectangularSeamWrap) {
  double cam_from_rig[7] = {0, 0, 0, 1, 0, 0, 0};
  double rig_from_world[8] = {0, 0, 0, 1, 0, 0, 0, 0};
  double point3D[3] = {0, 0, -1};
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<ScaledRigReprojErrorCostFunctor>(
      {point3D, cam_from_rig, rig_from_world, camera_params});
}

TEST(RigReprojErrorConstantRigCostFunctor, EquirectangularSeamWrap) {
  const Rigid3d cam_from_rig;
  double rig_from_world[7] = {0, 0, 0, 1, 0, 0, 0};
  double point3D[3] = {0, 0, -1};
  double camera_params[2] = {kEquirectangularCameraWidth,
                             kEquirectangularCameraHeight};
  ExpectEquirectangularSeamWrap<RigReprojErrorConstantRigCostFunctor>(
      {point3D, rig_from_world, camera_params}, cam_from_rig);
}

TEST(ReprojErrorConstantPoint3DCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  RunForAllCameraModels([&](auto tag,
                            const std::vector<double>& camera_params) {
    using CameraModel = typename decltype(tag)::Model;
    ForEachValidCameraSample([&](Eigen::Vector3d& point3D,
                                 Rigid3d& cam_from_world,
                                 int checked) {
      std::vector<double> params = camera_params;
      AnalyticalReprojErrorConstantPoint3DCostFunction<CameraModel> analytical(
          kPoint2D, point3D);
      std::unique_ptr<ceres::CostFunction> autodiff(
          ReprojErrorConstantPoint3DCostFunctor<CameraModel>::Create(kPoint2D,
                                                                     point3D));
      ExpectAnalyticalMatchesAutoDiff(
          &analytical,
          autodiff.get(),
          {cam_from_world.params.data(), params.data()},
          /*check_partial_jacobians=*/checked == 0);
    });
  });
}

TEST(RigReprojErrorCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  RunForAllCameraModels(
      [&](auto tag, const std::vector<double>& camera_params) {
        using CameraModel = typename decltype(tag)::Model;
        AnalyticalRigReprojErrorCostFunction<CameraModel> analytical(kPoint2D);
        std::unique_ptr<ceres::CostFunction> autodiff(
            RigReprojErrorCostFunctor<CameraModel>::Create(kPoint2D));
        ForEachValidRigSample(
            /*scale=*/1.0,
            Eigen::Vector3d(0.5, -0.3, 3.0),
            [&](Eigen::Vector3d& point3D,
                Rigid3d& cam_from_rig,
                Rigid3d& rig_from_world,
                int checked) {
              std::vector<double> params = camera_params;
              ExpectAnalyticalMatchesAutoDiff(
                  &analytical,
                  autodiff.get(),
                  {point3D.data(),
                   cam_from_rig.params.data(),
                   rig_from_world.params.data(),
                   params.data()},
                  /*check_partial_jacobians=*/checked == 0);
            });
      });
}

TEST(RigReprojErrorConstantRigCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  RunForAllCameraModels(
      [&](auto tag, const std::vector<double>& camera_params) {
        using CameraModel = typename decltype(tag)::Model;
        ForEachValidRigSample(
            /*scale=*/1.0,
            Eigen::Vector3d(0.5, -0.3, 3.0),
            [&](Eigen::Vector3d& point3D,
                Rigid3d& cam_from_rig,
                Rigid3d& rig_from_world,
                int checked) {
              std::vector<double> params = camera_params;
              AnalyticalRigReprojErrorConstantRigCostFunction<CameraModel>
                  analytical(kPoint2D, cam_from_rig);
              std::unique_ptr<ceres::CostFunction> autodiff(
                  RigReprojErrorConstantRigCostFunctor<CameraModel>::Create(
                      kPoint2D, cam_from_rig));
              ExpectAnalyticalMatchesAutoDiff(
                  &analytical,
                  autodiff.get(),
                  {point3D.data(), rig_from_world.params.data(), params.data()},
                  /*check_partial_jacobians=*/checked == 0);
            });
      });
}

TEST(ScaledRigReprojErrorCostFunctor, AnalyticalVersusAutoDiff) {
  const Eigen::Vector2d kPoint2D(200, 300);
  constexpr double kScale = 1.3;
  RunForAllCameraModels([&](auto tag,
                            const std::vector<double>& camera_params) {
    using CameraModel = typename decltype(tag)::Model;
    for (const bool use_log_scale : {true, false}) {
      AnalyticalScaledRigReprojErrorCostFunction<CameraModel> analytical(
          kPoint2D, use_log_scale);
      std::unique_ptr<ceres::CostFunction> autodiff(
          ScaledRigReprojErrorCostFunctor<CameraModel>::Create(kPoint2D,
                                                               use_log_scale));
      ForEachValidRigSample(kScale,
                            Eigen::Vector3d(0.5, -0.3, 1.5),
                            [&](Eigen::Vector3d& point3D,
                                Rigid3d& cam_from_rig,
                                Rigid3d& rig_from_world_rigid,
                                int checked) {
                              double rig_from_world[8];
                              std::copy(rig_from_world_rigid.params.data(),
                                        rig_from_world_rigid.params.data() + 7,
                                        rig_from_world);
                              rig_from_world[7] =
                                  use_log_scale ? std::log(kScale) : kScale;
                              std::vector<double> params = camera_params;
                              ExpectAnalyticalMatchesAutoDiff(
                                  &analytical,
                                  autodiff.get(),
                                  {point3D.data(),
                                   cam_from_rig.params.data(),
                                   rig_from_world,
                                   params.data()},
                                  /*check_partial_jacobians=*/checked == 0);
                            });
    }
  });
}

template <typename Expected>
void ExpectCostFunctionType(ceres::CostFunction* raw) {
  std::unique_ptr<ceres::CostFunction> cf(raw);
  EXPECT_NE(dynamic_cast<Expected*>(cf.get()), nullptr);
}

template <typename CameraModel>
void ExpectAnalyticalDispatch() {
  const Eigen::Vector2d point2D(10.0, 20.0);
  const Eigen::Vector3d point3D(0.1, 0.2, 3.0);
  const Rigid3d pose;
  const CameraModelId id = CameraModel::model_id;

  ExpectCostFunctionType<AnalyticalReprojErrorCostFunction<CameraModel>>(
      CreateCameraCostFunction<ReprojErrorCostFunctor>(id, point2D));
  ExpectCostFunctionType<
      AnalyticalReprojErrorConstantPoseCostFunction<CameraModel>>(
      CreateCameraCostFunction<ReprojErrorConstantPoseCostFunctor>(
          id, point2D, pose));
  ExpectCostFunctionType<
      AnalyticalReprojErrorConstantPoint3DCostFunction<CameraModel>>(
      CreateCameraCostFunction<ReprojErrorConstantPoint3DCostFunctor>(
          id, point2D, point3D));
  ExpectCostFunctionType<AnalyticalRigReprojErrorCostFunction<CameraModel>>(
      CreateCameraCostFunction<RigReprojErrorCostFunctor>(id, point2D));
  ExpectCostFunctionType<
      AnalyticalRigReprojErrorConstantRigCostFunction<CameraModel>>(
      CreateCameraCostFunction<RigReprojErrorConstantRigCostFunctor>(
          id, point2D, pose));
  ExpectCostFunctionType<
      AnalyticalScaledRigReprojErrorCostFunction<CameraModel>>(
      CreateCameraCostFunction<ScaledRigReprojErrorCostFunctor>(
          id, point2D, /*use_log_scale=*/false));
}

TEST(AnalyticalReprojError, CreateCameraCostFunctionDispatch) {
  ExpectAnalyticalDispatch<OpenCVCameraModel>();
  ExpectAnalyticalDispatch<EquirectangularCameraModel>();
}
}  // namespace
}  // namespace colmap
