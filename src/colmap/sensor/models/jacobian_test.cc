// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sensor/models.h"

#include <ceres/ceres.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

// Validate ImgFromCamWithJac against ImgFromCam using Ceres Jets.
template <typename CameraModel>
void TestImgFromCamWithJac(const std::vector<double>& params,
                           const double u,
                           const double v,
                           const double w) {
  constexpr size_t kNumParams = CameraModel::num_params;
  constexpr size_t kNumUvw = 3;
  constexpr size_t kNumDerivs = kNumParams + kNumUvw;

  // Compute using ImgFromCamWithJac
  double x_jac = 0, y_jac = 0;
  double J_params[2 * kNumParams];
  double J_uvw[2 * kNumUvw];
  ASSERT_TRUE(CameraModel::ImgFromCamWithJac(
      params.data(), u, v, w, &x_jac, &y_jac, J_params, J_uvw));

  // Compute using ImgFromCam with Ceres Jets for auto-differentiation
  // Jets track derivatives: first kNumParams for params, next 3 for u, v, w.
  using JetT = ceres::Jet<double, kNumDerivs>;

  JetT params_jet[kNumParams];
  for (size_t i = 0; i < kNumParams; ++i) {
    params_jet[i] = JetT(params[i], i);
  }

  JetT u_jet(u, kNumParams);
  JetT v_jet(v, kNumParams + 1);
  JetT w_jet(w, kNumParams + 2);

  JetT x_jet, y_jet;
  ASSERT_TRUE(
      CameraModel::ImgFromCam(params_jet, u_jet, v_jet, w_jet, &x_jet, &y_jet));

  // Compare function values
  EXPECT_NEAR(x_jac, x_jet.a, 1e-10);
  EXPECT_NEAR(y_jac, y_jet.a, 1e-10);

  // Compare Jacobian w.r.t. params (2 x num_params, row-major)
  for (size_t i = 0; i < kNumParams; ++i) {
    EXPECT_NEAR(J_params[i], x_jet.v[i], 1e-10)
        << "J_params mismatch at dx/dparam[" << i << "]";
    EXPECT_NEAR(J_params[kNumParams + i], y_jet.v[i], 1e-10)
        << "J_params mismatch at dy/dparam[" << i << "]";
  }

  // Compare Jacobian w.r.t. uvw (2 x 3, row-major)
  for (size_t i = 0; i < kNumUvw; ++i) {
    EXPECT_NEAR(J_uvw[i], x_jet.v[kNumParams + i], 1e-10)
        << "J_uvw mismatch at dx/d(uvw)[" << i << "]";
    EXPECT_NEAR(J_uvw[kNumUvw + i], y_jet.v[kNumParams + i], 1e-10)
        << "J_uvw mismatch at dy/d(uvw)[" << i << "]";
  }

  // Also validate the float instantiation used by GPU backends against the
  // double autodiff reference.
  float params_f[kNumParams];
  for (size_t i = 0; i < kNumParams; ++i) {
    params_f[i] = static_cast<float>(params[i]);
  }
  float x_f = 0.0f, y_f = 0.0f;
  float J_params_f[2 * kNumParams];
  float J_uvw_f[2 * kNumUvw];
  ASSERT_TRUE(CameraModel::ImgFromCamWithJac(params_f,
                                             static_cast<float>(u),
                                             static_cast<float>(v),
                                             static_cast<float>(w),
                                             &x_f,
                                             &y_f,
                                             J_params_f,
                                             J_uvw_f));
  auto float_tol = [](const double ref) { return 1e-3 + 1e-4 * std::abs(ref); };
  EXPECT_NEAR(x_f, x_jet.a, float_tol(x_jet.a));
  EXPECT_NEAR(y_f, y_jet.a, float_tol(y_jet.a));
  for (size_t i = 0; i < kNumParams; ++i) {
    EXPECT_NEAR(J_params_f[i], x_jet.v[i], float_tol(x_jet.v[i]))
        << "float J_params mismatch at dx/dparam[" << i << "]";
    EXPECT_NEAR(J_params_f[kNumParams + i], y_jet.v[i], float_tol(y_jet.v[i]))
        << "float J_params mismatch at dy/dparam[" << i << "]";
  }
  for (size_t i = 0; i < kNumUvw; ++i) {
    EXPECT_NEAR(
        J_uvw_f[i], x_jet.v[kNumParams + i], float_tol(x_jet.v[kNumParams + i]))
        << "float J_uvw mismatch at dx/d(uvw)[" << i << "]";
    EXPECT_NEAR(J_uvw_f[kNumUvw + i],
                y_jet.v[kNumParams + i],
                float_tol(y_jet.v[kNumParams + i]))
        << "float J_uvw mismatch at dy/d(uvw)[" << i << "]";
  }
}

// Validate the runtime dispatch and the unprojection Jacobian derived from it.
template <typename CameraModel>
void TestCamRayJac(const std::vector<double>& params,
                   const double u,
                   const double v,
                   const double w) {
  const Eigen::Vector3d uvw(u, v, w);

  // Reference: the templated per-model kernel, written 2x3 row-major.
  double x_ref = 0, y_ref = 0;
  double J_ref_data[6];
  ASSERT_TRUE(CameraModel::ImgFromCamWithJac(params.data(),
                                             u,
                                             v,
                                             w,
                                             &x_ref,
                                             &y_ref,
                                             /*J_params=*/nullptr,
                                             J_ref_data));
  const Eigen::Matrix2x3d J_ref =
      Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>(
          J_ref_data);

  // 1. The runtime dispatch must agree with the templated kernel. The compiler
  // may round the separately optimized call paths slightly differently.
  Eigen::Matrix2x3d J_uvw;
  const std::optional<Eigen::Vector2d> xy =
      CameraModelImgFromCamWithJac(CameraModel::model_id, params, uvw, &J_uvw);
  ASSERT_TRUE(xy.has_value());
  EXPECT_NEAR(xy->x(), x_ref, 1e-10);
  EXPECT_NEAR(xy->y(), y_ref, 1e-10);
  EXPECT_TRUE(J_uvw.isApprox(J_ref, 1e-12));

  // Passing nullptr must skip the Jacobian but still project.
  const std::optional<Eigen::Vector2d> xy_no_jac = CameraModelImgFromCamWithJac(
      CameraModel::model_id, params, uvw, /*J_uvw=*/nullptr);
  ASSERT_TRUE(xy_no_jac.has_value());
  EXPECT_TRUE(xy_no_jac->isApprox(*xy, 1e-12));

  // 2. Central projection depends only on the ray direction, so the projection
  // is homogeneous of degree zero and Euler's identity gives J_uvw * uvw == 0.
  // This is the assumption that makes the pseudo-inverse below equal the
  // tangent-plane unprojection Jacobian; if it fails, that derivation is wrong.
  EXPECT_LE((J_uvw * uvw).norm(), 1e-10 * J_uvw.norm() * uvw.norm());

  // The closed-form pseudo-inverse is only valid at a unit bearing.
  const Eigen::Vector3d cam_ray = uvw.normalized();
  const std::optional<Eigen::Matrix3x2d> J_ray =
      CamRayFromImgJac(cam_ray, J_uvw);
  ASSERT_TRUE(J_ray.has_value());

  // 3. Pseudo-inverse round trip: J_uvw is surjective onto image space.
  EXPECT_LE((J_uvw * *J_ray - Eigen::Matrix2d::Identity()).norm(), 1e-10);

  // 4. The recovered Jacobian maps into the tangent plane at the ray.
  EXPECT_LE((J_ray->transpose() * uvw).norm(),
            1e-10 * J_ray->norm() * uvw.norm());
  EXPECT_LE((J_ray->transpose() * cam_ray).norm(), 1e-10 * J_ray->norm());
}

// Validate the analytic ImgFromCamWithJac over a grid of camera-space points.
template <typename CameraModel>
void TestModelImgFromCamWithJac(const std::vector<double>& params) {
  static_assert(CameraModel::has_img_from_cam_with_jac,
                "Model does not provide an analytic ImgFromCamWithJac");
  for (const double w : {0.5, 1.0, 2.0}) {
    TestImgFromCamWithJac<CameraModel>(params, 0.0, 0.0, w);
    TestCamRayJac<CameraModel>(params, 0.0, 0.0, w);
    // Near-axis point inside the FP32 fisheye Taylor threshold.
    TestImgFromCamWithJac<CameraModel>(params, 1e-4, 2e-4, w);
  }
  // NOLINTNEXTLINE(clang-analyzer-security.FloatLoopCounter)
  for (double u = -0.5; u <= 0.5; u += 0.1) {
    // NOLINTNEXTLINE(clang-analyzer-security.FloatLoopCounter)
    for (double v = -0.5; v <= 0.5; v += 0.1) {
      for (const double w : {0.5, 1.0, 2.0}) {
        TestImgFromCamWithJac<CameraModel>(params, u, v, w);
        TestCamRayJac<CameraModel>(params, u, v, w);
      }
    }
  }
}

TEST(SimplePinhole, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SimplePinholeCameraModel>(
      {655.123, 386.123, 511.123});
}

TEST(Pinhole, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<PinholeCameraModel>(
      {651.123, 655.123, 386.123, 511.123});
}

TEST(SimpleRadial, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SimpleRadialCameraModel>(
      {651.123, 386.123, 511.123, 0});
  TestModelImgFromCamWithJac<SimpleRadialCameraModel>(
      {651.123, 386.123, 511.123, 0.1});
}

TEST(Radial, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<RadialCameraModel>(
      {651.123, 386.123, 511.123, 0, 0});
  TestModelImgFromCamWithJac<RadialCameraModel>(
      {651.123, 386.123, 511.123, 0.1, 0});
  TestModelImgFromCamWithJac<RadialCameraModel>(
      {651.123, 386.123, 511.12, 0, 0.05});
  TestModelImgFromCamWithJac<RadialCameraModel>(
      {651.123, 386.123, 511.123, 0.05, 0.03});
}

TEST(OpenCV, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<OpenCVCameraModel>(
      {651.123, 655.123, 386.123, 511.123, -0.471, 0.223, -0.001, 0.001});
}

TEST(FullOpenCV, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<FullOpenCVCameraModel>({651.123,
                                                     655.123,
                                                     386.123,
                                                     511.123,
                                                     -0.471,
                                                     0.223,
                                                     -0.001,
                                                     0.001,
                                                     0.001,
                                                     0.02,
                                                     -0.02,
                                                     0.001});
}

TEST(FOV, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<FOVCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.9});
  TestModelImgFromCamWithJac<FOVCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.5});
  // 0.011 sits just above the |omega| < 0.01 small-omega branch threshold.
  for (const double omega :
       {0.0, -0.011, -0.009, -0.005, 0.005, 0.009, 0.011}) {
    TestModelImgFromCamWithJac<FOVCameraModel>(
        {651.123, 655.123, 386.123, 511.123, omega});
  }
}

TEST(SimpleRadialFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SimpleRadialFisheyeCameraModel>(
      {651.123, 386.123, 511.123, 0});
  TestModelImgFromCamWithJac<SimpleRadialFisheyeCameraModel>(
      {651.123, 386.123, 511.123, 0.1});
}

TEST(RadialFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<RadialFisheyeCameraModel>(
      {651.123, 386.123, 511.123, 0, 0});
  TestModelImgFromCamWithJac<RadialFisheyeCameraModel>(
      {651.123, 386.123, 511.123, 0.1, 0.02});
}

TEST(OpenCVFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<OpenCVFisheyeCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0, 0, 0, 0});
  TestModelImgFromCamWithJac<OpenCVFisheyeCameraModel>(
      {651.123, 655.123, 386.123, 511.123, -0.05, 0.02, -0.001, 0.001});
}

TEST(ThinPrismFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<ThinPrismFisheyeCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0, 0, 0, 0, 0, 0, 0, 0});
  TestModelImgFromCamWithJac<ThinPrismFisheyeCameraModel>({651.123,
                                                           655.123,
                                                           386.123,
                                                           511.123,
                                                           -0.05,
                                                           0.02,
                                                           -0.001,
                                                           0.001,
                                                           0.001,
                                                           0.002,
                                                           0.001,
                                                           -0.001});
}

TEST(RadTanThinPrismFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<RadTanThinPrismFisheyeModel>(
      {651.123, 655.123, 386.123, 511.123, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  TestModelImgFromCamWithJac<RadTanThinPrismFisheyeModel>({651.123,
                                                           655.123,
                                                           386.123,
                                                           511.123,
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
}

TEST(SimpleFisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SimpleFisheyeCameraModel>(
      {651.123, 386.123, 511.123});
}

TEST(Fisheye, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<FisheyeCameraModel>(
      {651.123, 655.123, 386.123, 511.123});
}

TEST(SimpleDivision, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SimpleDivisionCameraModel>(
      {651.123, 386.123, 511.123, 0});
  TestModelImgFromCamWithJac<SimpleDivisionCameraModel>(
      {651.123, 386.123, 511.123, 0.1});
  TestModelImgFromCamWithJac<SimpleDivisionCameraModel>(
      {651.123, 386.123, 511.123, -0.1});
}

TEST(Division, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<DivisionCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0});
  TestModelImgFromCamWithJac<DivisionCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.1});
  TestModelImgFromCamWithJac<DivisionCameraModel>(
      {651.123, 655.123, 386.123, 511.123, -0.1});
}

TEST(EUCM, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<EUCMCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.0, 1.0});
  TestModelImgFromCamWithJac<EUCMCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.6, 1.2});
}

TEST(Equirectangular, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<EquirectangularCameraModel>({1000, 500});
}

TEST(SkewedPinhole, ImgFromCamWithJac) {
  TestModelImgFromCamWithJac<SkewedPinholeCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.0});
  TestModelImgFromCamWithJac<SkewedPinholeCameraModel>(
      {651.123, 655.123, 386.123, 511.123, 0.8});
}

TEST(CamRayFromImgJac, RankDeficientReturnsNullopt) {
  // Rank 1: both image directions respond identically, so the projection is
  // not locally invertible and there is no unprojection Jacobian.
  const Eigen::Vector3d cam_ray(0.0, 0.0, 1.0);
  Eigen::Matrix2x3d rank1;
  rank1 << 1.0, 2.0, 3.0, 2.0, 4.0, 6.0;
  EXPECT_FALSE(CamRayFromImgJac(cam_ray, rank1).has_value());

  EXPECT_FALSE(
      CamRayFromImgJac(cam_ray, Eigen::Matrix2x3d::Zero()).has_value());

  // A well-conditioned Jacobian is accepted and inverts cleanly.
  Eigen::Matrix2x3d full_rank;
  full_rank << 100.0, 0.0, 0.0, 0.0, 100.0, 0.0;
  const std::optional<Eigen::Matrix3x2d> J_ray =
      CamRayFromImgJac(cam_ray, full_rank);
  ASSERT_TRUE(J_ray.has_value());
  EXPECT_LE((full_rank * *J_ray - Eigen::Matrix2d::Identity()).norm(), 1e-12);
}

TEST(FOV, FloatLargeRadiusSmallOmega) {
  // Regression test: small omega with large normalized radius r must NOT use
  // the Taylor expansion (which diverges for |r * omega| >= 1).
  for (const auto& [omega, r] :
       std::vector<std::pair<double, double>>{{0.031, 30.0}, {0.011, 1e4}}) {
    const double p_d[5] = {650.0, 650.0, 500.0, 400.0, omega};
    const float p_f[5] = {
        650.f, 650.f, 500.f, 400.f, static_cast<float>(omega)};
    double xd = 0, yd = 0, Jpd[10] = {}, Jud[6] = {};
    float xf = 0, yf = 0, Jpf[10] = {}, Juf[6] = {};
    ASSERT_TRUE(FOVCameraModel::ImgFromCamWithJac(
        p_d, r, 0.0, 1.0, &xd, &yd, Jpd, Jud));
    ASSERT_TRUE(FOVCameraModel::ImgFromCamWithJac(
        p_f, static_cast<float>(r), 0.f, 1.f, &xf, &yf, Jpf, Juf));
    EXPECT_NEAR(xf, xd, std::abs(xd) * 1e-4);
    EXPECT_NEAR(yf, yd, std::abs(yd) * 1e-4);
    EXPECT_NEAR(Jpf[4], Jpd[4], std::abs(Jpd[4]) * 1e-3);
  }
}

TEST(ProjectionKernels, ValidityIndependentOfJacobianPointers) {
  // Division camera at discriminant boundary (disc = 0) and Equirectangular
  // at poles (horizontal = 0): residual-only and Jacobian calls must agree.
  {
    const double params[4] = {500.0, 320.0, 240.0, 0.25};
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0, Jp[8] = {}, Ju[6] = {};
    const bool ok_res = SimpleDivisionCameraModel::ImgFromCamWithJac(
        params, 2, 0, 2, &x1, &y1, nullptr, nullptr);
    const bool ok_jac = SimpleDivisionCameraModel::ImgFromCamWithJac(
        params, 2, 0, 2, &x2, &y2, Jp, Ju);
    EXPECT_EQ(ok_res, ok_jac);
    EXPECT_FALSE(ok_res);
  }
  {
    const double params[2] = {1000.0, 500.0};
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0, Jp[4] = {}, Ju[6] = {};
    const bool ok_res = EquirectangularCameraModel::ImgFromCamWithJac(
        params, 0, 1, 0, &x1, &y1, nullptr, nullptr);
    const bool ok_jac = EquirectangularCameraModel::ImgFromCamWithJac(
        params, 0, 1, 0, &x2, &y2, Jp, Ju);
    EXPECT_EQ(ok_res, ok_jac);
    EXPECT_FALSE(ok_res);
  }
  // Verify integer literal u, v, w deduce cleanly on double params.
  {
    const double params[3] = {500.0, 320.0, 240.0};
    double x = 0, y = 0;
    EXPECT_TRUE(SimplePinholeCameraModel::ImgFromCamWithJac(
        params, 0, 0, 1, &x, &y, nullptr, nullptr));
    EXPECT_DOUBLE_EQ(x, 320.0);
    EXPECT_DOUBLE_EQ(y, 240.0);
  }
}

}  // namespace
}  // namespace colmap
