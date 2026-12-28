// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/image/warp.h"

#include "colmap/math/random.h"

#include <algorithm>
#include <stdexcept>
#include <tuple>

#include <gtest/gtest.h>

namespace colmap {
namespace {
namespace {

const Bitmap GenerateRandomBitmap(const int width,
                                  const int height,
                                  const bool as_rgb) {
  Bitmap bitmap(width, height, as_rgb);
  for (int x = 0; x < width; ++x) {
    for (int y = 0; y < height; ++y) {
      BitmapColor<uint8_t> color;
      color.r = RandomUniformInteger<int>(0, 255);
      color.g = RandomUniformInteger<int>(0, 255);
      color.b = RandomUniformInteger<int>(0, 255);
      bitmap.SetPixel(x, y, color);
    }
  }
  return bitmap;
}

void CheckBitmapsExactlyEqual(const Bitmap& bitmap1, const Bitmap& bitmap2) {
  EXPECT_EQ(bitmap1.Width(), bitmap2.Width());
  EXPECT_EQ(bitmap1.Height(), bitmap2.Height());
  EXPECT_EQ(bitmap1.IsRGB(), bitmap2.IsRGB());
  EXPECT_EQ(bitmap1.RowMajorData(), bitmap2.RowMajorData());
}

WarpImageOptions DirectWarpMinScaleOptions(const double min_scale) {
  WarpImageOptions options;
  options.direct_warp_min_scale = min_scale;
  return options;
}

void CheckBitmapsTransposed(const Bitmap& bitmap1, const Bitmap& bitmap2) {
  ASSERT_EQ(bitmap1.IsGrey(), bitmap2.IsGrey());
  ASSERT_EQ(bitmap1.IsRGB(), bitmap2.IsRGB());
  ASSERT_EQ(bitmap1.Width(), bitmap2.Width());
  ASSERT_EQ(bitmap1.Height(), bitmap2.Height());
  for (int x = 0; x < bitmap1.Width(); ++x) {
    for (int y = 0; y < bitmap1.Height(); ++y) {
      const auto color1 = bitmap1.GetPixel(x, y);
      const auto color2 = bitmap2.GetPixel(y, x);
      ASSERT_TRUE(color1.has_value());
      ASSERT_TRUE(color2.has_value());
      EXPECT_EQ(*color1, *color2);
    }
  }
}

}  // namespace

TEST(Warp, IdenticalCameras) {
  const Camera target =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 500.37, 4, 3);
  for (const auto model : {CameraModelId::kSimplePinhole,
                           CameraModelId::kPinhole,
                           CameraModelId::kSimpleRadial}) {
    const Camera source = Camera::CreateFromModelId(1, model, 500.37, 4, 3);
    for (const bool as_rgb : {false, true}) {
      const Bitmap image = GenerateRandomBitmap(4, 3, as_rgb);
      Bitmap warped;
      WarpImageBetweenCameras(
          WarpImageOptions(), source, target, image, &warped);
      CheckBitmapsExactlyEqual(image, warped);
    }
  }

  // Edge case: 1x1 image (grayscale and RGB).
  const Camera tiny_cam =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 1, 1);
  for (const bool as_rgb : {false, true}) {
    const Bitmap tiny_image = GenerateRandomBitmap(1, 1, as_rgb);
    Bitmap tiny_warped;
    WarpImageBetweenCameras(
        WarpImageOptions(), tiny_cam, tiny_cam, tiny_image, &tiny_warped);
    CheckBitmapsExactlyEqual(tiny_image, tiny_warped);
  }

  // Downsampling below direct_warp_min_scale warps at source resolution before
  // resizing; border pixels must not turn black and darken the downsampled
  // edges.
  const Camera full_cam =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 20, 20, 20);
  Camera small_cam = full_cam;
  small_cam.Rescale(8, 8);
  Bitmap uniform_image(20, 20, false);
  uniform_image.Fill(BitmapColor<uint8_t>(200));
  Bitmap downsampled;
  WarpImageBetweenCameras(
      WarpImageOptions(), full_cam, small_cam, uniform_image, &downsampled);
  ASSERT_EQ(downsampled.Width(), 8);
  ASSERT_EQ(downsampled.Height(), 8);
  for (int y = 0; y < downsampled.Height(); ++y) {
    for (int x = 0; x < downsampled.Width(); ++x) {
      EXPECT_EQ(downsampled.GetPixel(x, y), BitmapColor<uint8_t>(200));
    }
  }
}

TEST(Warp, BilinearOuterBorderClamping) {
  Bitmap src(2, 2, /*as_rgb=*/false);
  src.SetPixel(0, 0, BitmapColor<uint8_t>(20));
  src.SetPixel(1, 0, BitmapColor<uint8_t>(60));
  src.SetPixel(0, 1, BitmapColor<uint8_t>(100));
  src.SetPixel(1, 1, BitmapColor<uint8_t>(140));

  // Target pixel (0, 0) has center (0.5, 0.5); translation (tx, ty) shifts the
  // sampled grid coordinate to (tx, ty).
  auto sample_at = [&](const double sx, const double sy) {
    Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
    H(0, 2) = sx;
    H(1, 2) = sy;
    Bitmap dst(1, 1, /*as_rgb=*/false);
    WarpImageWithHomography(H, src, &dst);
    return dst.GetPixel(0, 0)->r;
  };

  // Exact half-pixel ties return black; outer strips clamp to edge pixels and
  // interpolate along the unclamped axis.
  EXPECT_EQ(sample_at(-0.5, 0.0), 0);
  EXPECT_EQ(sample_at(-0.25, 0.0), 20);
  EXPECT_EQ(sample_at(-0.25, 0.5), 60);
  EXPECT_EQ(sample_at(0.0, -0.5), 0);
  EXPECT_EQ(sample_at(0.5, -0.25), 40);
  EXPECT_EQ(sample_at(1.0, 1.0), 140);
  EXPECT_EQ(sample_at(1.25, 0.5), 100);
  EXPECT_EQ(sample_at(1.5, 0.0), 0);
  EXPECT_EQ(sample_at(0.5, 1.25), 120);
  EXPECT_EQ(sample_at(0.0, 1.5), 0);

  // Non-finite homography translations return black for both interpolation
  // modes.
  const Camera cam =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 2, 2);
  Eigen::Matrix3d H_nan = Eigen::Matrix3d::Identity();
  H_nan(0, 2) = std::numeric_limits<double>::quiet_NaN();
  for (const auto mode : {WarpImageOptions::Interpolation::kBilinear,
                          WarpImageOptions::Interpolation::kNearestNeighbor}) {
    WarpImageOptions options;
    options.interpolation = mode;
    Bitmap out;
    WarpImageWithHomographyBetweenCameras(options, H_nan, cam, cam, src, &out);
    EXPECT_EQ(out.GetPixel(0, 0)->r, 0);
  }
}

TEST(Warp, DirectWarpMinScale) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 100, 100, 100);
  const Bitmap source_image = GenerateRandomBitmap(100, 100, true);

  Camera target_camera = source_camera;
  target_camera.Rescale(50, 50);
  Bitmap default_image;
  WarpImageBetweenCameras(WarpImageOptions(),
                          source_camera,
                          target_camera,
                          source_image,
                          &default_image);
  Bitmap direct_image;
  WarpImageBetweenCameras(DirectWarpMinScaleOptions(0.0),
                          source_camera,
                          target_camera,
                          source_image,
                          &direct_image);
  Bitmap resized_image;
  WarpImageBetweenCameras(DirectWarpMinScaleOptions(1.0),
                          source_camera,
                          target_camera,
                          source_image,
                          &resized_image);
  CheckBitmapsExactlyEqual(default_image, direct_image);
  EXPECT_NE(default_image.RowMajorData(), resized_image.RowMajorData());

  target_camera = source_camera;
  target_camera.Rescale(49, 49);
  WarpImageBetweenCameras(WarpImageOptions(),
                          source_camera,
                          target_camera,
                          source_image,
                          &default_image);
  WarpImageBetweenCameras(DirectWarpMinScaleOptions(1.0),
                          source_camera,
                          target_camera,
                          source_image,
                          &resized_image);
  CheckBitmapsExactlyEqual(default_image, resized_image);

  target_camera = source_camera;
  target_camera.Rescale(95, 49);
  WarpImageBetweenCameras(WarpImageOptions(),
                          source_camera,
                          target_camera,
                          source_image,
                          &default_image);
  WarpImageBetweenCameras(DirectWarpMinScaleOptions(1.0),
                          source_camera,
                          target_camera,
                          source_image,
                          &resized_image);
  CheckBitmapsExactlyEqual(default_image, resized_image);

  EXPECT_ANY_THROW(WarpImageBetweenCameras(DirectWarpMinScaleOptions(-0.1),
                                           source_camera,
                                           target_camera,
                                           source_image,
                                           &default_image));

  target_camera.params = {1.0};
  EXPECT_THROW(WarpImageBetweenCameras(WarpImageOptions(),
                                       source_camera,
                                       target_camera,
                                       source_image,
                                       &default_image),
               std::invalid_argument);
  EXPECT_THROW(WarpImageBetweenCameras(WarpImageOptions(),
                                       target_camera,
                                       source_camera,
                                       Bitmap(95, 49, true),
                                       &default_image),
               std::invalid_argument);
  EXPECT_EQ(default_image.Width(), 95);
}

TEST(Warp, Interpolation) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 4, 4, 4);
  Camera target_camera = source_camera;
  target_camera.SetPrincipalPointX(1.5);

  Bitmap source_image(4, 4, /*as_rgb=*/false);
  for (int y = 0; y < source_image.Height(); ++y) {
    source_image.SetPixel(0, y, BitmapColor<uint8_t>(0));
    source_image.SetPixel(1, y, BitmapColor<uint8_t>(100));
  }

  WarpImageOptions options;
  Bitmap bilinear_image;
  WarpImageBetweenCameras(
      options, source_camera, target_camera, source_image, &bilinear_image);
  ASSERT_TRUE(bilinear_image.GetPixel(0, 0).has_value());
  EXPECT_EQ(bilinear_image.GetPixel(0, 0)->r, 50);

  options.interpolation = WarpImageOptions::Interpolation::kNearestNeighbor;
  Bitmap nearest_image;
  WarpImageBetweenCameras(
      options, source_camera, target_camera, source_image, &nearest_image);
  ASSERT_TRUE(nearest_image.GetPixel(0, 0).has_value());
  EXPECT_EQ(nearest_image.GetPixel(0, 0)->r, 100);

  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  options.interpolation = static_cast<WarpImageOptions::Interpolation>(-1);
  EXPECT_ANY_THROW(WarpImageBetweenCameras(
      options, source_camera, target_camera, source_image, &nearest_image));
}

TEST(Warp, ShiftedCameras) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 100, 100);
  Camera target_camera = source_camera;
  target_camera.SetPrincipalPointX(0.0);
  const Bitmap source_image_gray = GenerateRandomBitmap(100, 100, true);
  Bitmap target_image_gray;
  WarpImageBetweenCameras(WarpImageOptions(),
                          source_camera,
                          target_camera,
                          source_image_gray,
                          &target_image_gray);
  for (int x = 0; x < target_image_gray.Width(); ++x) {
    for (int y = 0; y < target_image_gray.Height(); ++y) {
      const auto color = target_image_gray.GetPixel(x, y);
      ASSERT_TRUE(color.has_value());
      if (x >= 50) {
        EXPECT_EQ(*color, BitmapColor<uint8_t>(0));
      } else {
        const auto source_color = source_image_gray.GetPixel(x + 50, y);
        ASSERT_TRUE(source_color.has_value());
        EXPECT_EQ(*color, *source_color);
      }
    }
  }
}

TEST(Warp, WarpImageWithHomographyIdentity) {
  const Bitmap source_image_gray = GenerateRandomBitmap(100, 100, false);
  Bitmap target_image_gray(100, 100, false);
  WarpImageWithHomography(
      Eigen::Matrix3d::Identity(), source_image_gray, &target_image_gray);
  CheckBitmapsExactlyEqual(source_image_gray, target_image_gray);

  const Bitmap source_image_rgb = GenerateRandomBitmap(100, 100, true);
  Bitmap target_image_rgb(100, 100, true);
  WarpImageWithHomography(
      Eigen::Matrix3d::Identity(), source_image_rgb, &target_image_rgb);
  CheckBitmapsExactlyEqual(source_image_rgb, target_image_rgb);
}

TEST(Warp, WarpImageWithHomographyTransposed) {
  Eigen::Matrix3d H;
  H << 0, 1, 0, 1, 0, 0, 0, 0, 1;

  const Bitmap source_image_gray = GenerateRandomBitmap(100, 100, false);
  Bitmap target_image_gray(100, 100, false);
  WarpImageWithHomography(H, source_image_gray, &target_image_gray);
  CheckBitmapsTransposed(source_image_gray, target_image_gray);

  const Bitmap source_image_rgb = GenerateRandomBitmap(100, 100, true);
  Bitmap target_image_rgb(100, 100, true);
  WarpImageWithHomography(H, source_image_rgb, &target_image_rgb);
  CheckBitmapsTransposed(source_image_rgb, target_image_rgb);
}

TEST(Warp, WarpImageWithHomographyBetweenCamerasIdentity) {
  const Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 100, 100);
  const Bitmap source_image_gray = GenerateRandomBitmap(100, 100, false);
  Bitmap target_image_gray;
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        Eigen::Matrix3d::Identity(),
                                        camera,
                                        camera,
                                        source_image_gray,
                                        &target_image_gray);
  CheckBitmapsExactlyEqual(source_image_gray, target_image_gray);

  const Bitmap source_image_rgb = GenerateRandomBitmap(100, 100, true);
  Bitmap target_image_rgb;
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        Eigen::Matrix3d::Identity(),
                                        camera,
                                        camera,
                                        source_image_rgb,
                                        &target_image_rgb);
  CheckBitmapsExactlyEqual(source_image_rgb, target_image_rgb);
}

TEST(Warp, HomographyDirectWarpMinScale) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 100, 100, 100);
  const Bitmap source_image = GenerateRandomBitmap(100, 100, false);

  Camera target_camera = source_camera;
  target_camera.Rescale(50, 50);
  Bitmap default_image;
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &default_image);
  Bitmap direct_image;
  WarpImageWithHomographyBetweenCameras(DirectWarpMinScaleOptions(0.0),
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &direct_image);
  Bitmap resized_image;
  WarpImageWithHomographyBetweenCameras(DirectWarpMinScaleOptions(1.0),
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &resized_image);
  CheckBitmapsExactlyEqual(default_image, direct_image);
  EXPECT_NE(default_image.RowMajorData(), resized_image.RowMajorData());

  target_camera = source_camera;
  target_camera.Rescale(49, 49);
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &default_image);
  WarpImageWithHomographyBetweenCameras(DirectWarpMinScaleOptions(1.0),
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &resized_image);
  CheckBitmapsExactlyEqual(default_image, resized_image);

  EXPECT_ANY_THROW(
      WarpImageWithHomographyBetweenCameras(DirectWarpMinScaleOptions(-0.1),
                                            Eigen::Matrix3d::Identity(),
                                            source_camera,
                                            target_camera,
                                            source_image,
                                            &default_image));
}

TEST(Warp, HomographyDownsamplingIdentity) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 100, 100, 80);
  const Bitmap source_image = GenerateRandomBitmap(100, 80, true);
  for (const size_t height : {20, 32}) {
    Camera target_camera = source_camera;
    target_camera.Rescale(40, height);
    for (const auto interpolation :
         {WarpImageOptions::Interpolation::kNearestNeighbor,
          WarpImageOptions::Interpolation::kBilinear}) {
      WarpImageOptions options;
      options.interpolation = interpolation;
      Bitmap expected;
      WarpImageBetweenCameras(
          options, source_camera, target_camera, source_image, &expected);
      Bitmap actual;
      WarpImageWithHomographyBetweenCameras(options,
                                            Eigen::Matrix3d::Identity(),
                                            source_camera,
                                            target_camera,
                                            source_image,
                                            &actual);
      CheckBitmapsExactlyEqual(expected, actual);
    }
  }
}

TEST(Warp, HomographyDownsamplingCoordinates) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 100, 100, 80);
  Bitmap source_image(100, 80, false);
  for (int y = 0; y < source_image.Height(); ++y) {
    for (int x = 0; x < source_image.Width(); ++x) {
      source_image.SetPixel(x, y, BitmapColor<uint8_t>(x + y));
    }
  }
  for (const size_t height : {20, 32}) {
    Camera target_camera = source_camera;
    target_camera.Rescale(40, height);
    for (const double perspective : {0.0, 0.001}) {
      Eigen::Matrix3d H;
      H << 1, 0.1, 2.5, -0.1, 1, 1.25, perspective, 0, 1;
      Bitmap direct_image;
      WarpImageWithHomographyBetweenCameras(DirectWarpMinScaleOptions(0.0),
                                            H,
                                            source_camera,
                                            target_camera,
                                            source_image,
                                            &direct_image);
      Bitmap resized_image;
      WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                            H,
                                            source_camera,
                                            target_camera,
                                            source_image,
                                            &resized_image);
      // Only compare the interior: resampling near the borders differs
      // between the direct and resize paths, and more so on the right where
      // H shifts samples out of bounds.
      for (int y = 4; y < resized_image.Height() - 4; ++y) {
        for (int x = 4; x < resized_image.Width() - 8; ++x) {
          EXPECT_NEAR(direct_image.GetPixel(x, y)->r,
                      resized_image.GetPixel(x, y)->r,
                      2);
        }
      }
    }
  }
}

TEST(Warp, HomographyInterpolation) {
  const Camera source_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 4, 4, 4);
  Camera target_camera = source_camera;
  target_camera.SetPrincipalPointX(1.5);

  Bitmap source_image(4, 4, /*as_rgb=*/false);
  for (int y = 0; y < source_image.Height(); ++y) {
    source_image.SetPixel(0, y, BitmapColor<uint8_t>(0));
    source_image.SetPixel(1, y, BitmapColor<uint8_t>(100));
  }

  WarpImageOptions options;
  Bitmap bilinear_image;
  WarpImageWithHomographyBetweenCameras(options,
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &bilinear_image);
  ASSERT_TRUE(bilinear_image.GetPixel(0, 0).has_value());
  EXPECT_EQ(bilinear_image.GetPixel(0, 0)->r, 50);

  options.interpolation = WarpImageOptions::Interpolation::kNearestNeighbor;
  Bitmap nearest_image;
  WarpImageWithHomographyBetweenCameras(options,
                                        Eigen::Matrix3d::Identity(),
                                        source_camera,
                                        target_camera,
                                        source_image,
                                        &nearest_image);
  ASSERT_TRUE(nearest_image.GetPixel(0, 0).has_value());
  EXPECT_EQ(nearest_image.GetPixel(0, 0)->r, 100);

  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  options.interpolation = static_cast<WarpImageOptions::Interpolation>(-1);
  EXPECT_ANY_THROW(
      WarpImageWithHomographyBetweenCameras(options,
                                            Eigen::Matrix3d::Identity(),
                                            source_camera,
                                            target_camera,
                                            source_image,
                                            &nearest_image));
}

TEST(Warp, WarpImageWithHomographyBetweenCamerasTransposed) {
  const Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 100, 100);

  Eigen::Matrix3d H;
  H << 0, 1, 0, 1, 0, 0, 0, 0, 1;

  const Bitmap source_image_gray = GenerateRandomBitmap(100, 100, false);
  Bitmap target_image_gray;
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        H,
                                        camera,
                                        camera,
                                        source_image_gray,
                                        &target_image_gray);
  CheckBitmapsTransposed(source_image_gray, target_image_gray);

  const Bitmap source_image_rgb = GenerateRandomBitmap(100, 100, true);
  Bitmap target_image_rgb;
  WarpImageWithHomographyBetweenCameras(WarpImageOptions(),
                                        H,
                                        camera,
                                        camera,
                                        source_image_rgb,
                                        &target_image_rgb);
  CheckBitmapsTransposed(source_image_rgb, target_image_rgb);
}

TEST(Warp, ResampleImageBilinear) {
  std::vector<float> image(16);
  for (size_t i = 0; i < image.size(); ++i) {
    image[i] = i;
  }

  std::vector<float> resampled(4);
  ResampleImageBilinear(image.data(), 4, 4, 2, 2, resampled.data());

  EXPECT_EQ(resampled[0], 2.5);
  EXPECT_EQ(resampled[1], 4.5);
  EXPECT_EQ(resampled[2], 10.5);
  EXPECT_EQ(resampled[3], 12.5);
}

TEST(Warp, SmoothImage) {
  std::vector<float> image(16);
  for (size_t i = 0; i < image.size(); ++i) {
    image[i] = i;
  }

  std::vector<float> smoothed(16);
  SmoothImage(image.data(), 4, 4, 1, 1, smoothed.data());

  EXPECT_NEAR(smoothed[0], 1.81673253, 1e-3);
  EXPECT_NEAR(smoothed[1], 2.51182437, 1e-3);
  EXPECT_NEAR(smoothed[2], 3.39494729, 1e-3);
  EXPECT_NEAR(smoothed[3], 4.09003973, 1e-3);
  EXPECT_NEAR(smoothed[4], 4.59710073, 1e-3);
  EXPECT_NEAR(smoothed[5], 5.29219341, 1e-3);
  EXPECT_NEAR(smoothed[6], 6.17531633, 1e-3);
  EXPECT_NEAR(smoothed[7], 6.87040806, 1e-3);
}

TEST(Warp, DownsampleImage) {
  std::vector<float> image(16);
  for (size_t i = 0; i < image.size(); ++i) {
    image[i] = i;
  }

  std::vector<float> downsampled(4);
  DownsampleImage(image.data(), 4, 4, 2, 2, downsampled.data());

  EXPECT_NEAR(downsampled[0], 2.76810598, 1e-3);
  EXPECT_NEAR(downsampled[1], 4.66086388, 1e-3);
  EXPECT_NEAR(downsampled[2], 10.3391361, 1e-3);
  EXPECT_NEAR(downsampled[3], 12.2318935, 1e-3);
}

TEST(Warp, CameraModelsMatchPerPixelProjection) {
  const Bitmap source_image = GenerateRandomBitmap(37, 29, /*as_rgb=*/true);
  const auto make_cam =
      [](CameraModelId model, size_t w, size_t h, double extra = 0.0) {
        Camera cam = Camera::CreateFromModelId(1, model, 20.0, w, h);
        if (!cam.ExtraParamsIdxs().empty()) {
          cam.params.at(cam.ExtraParamsIdxs()[0]) = extra;
        }
        return cam;
      };
  Camera pinhole_tgt = make_cam(CameraModelId::kPinhole, 31, 23);
  pinhole_tgt.SetFocalLengthY(19.1);
  pinhole_tgt.SetPrincipalPointX(14.0);

  Eigen::Matrix3d H;
  // Exact dyadic rationals so column x = 10 hits warped.z() == 0 with or
  // without FMA contraction (-0.125 * 10.5 + 1.3125 == 0).
  H << 1.0, 0.05, 1.5, -0.05, 1.0, -0.75, -0.125, 0.0, 1.3125;

  const auto warp_reference = [&](const WarpImageOptions& options,
                                  const Eigen::Matrix3d* homography,
                                  const Camera& src_cam,
                                  const Camera& tgt_cam) {
    const bool direct = options.direct_warp_min_scale == 0.0;
    Camera warp_tgt = tgt_cam;
    Eigen::Matrix3d warp_H;
    if (homography != nullptr) {
      warp_H = *homography;
      if (!direct) {
        warp_H *= Eigen::Vector3d(
                      static_cast<double>(tgt_cam.width) / src_cam.width,
                      static_cast<double>(tgt_cam.height) / src_cam.height,
                      1.0)
                      .asDiagonal();
      }
    } else if (!direct) {
      warp_tgt.Rescale(src_cam.width, src_cam.height);
    }
    Bitmap expected(direct ? tgt_cam.width : src_cam.width,
                    direct ? tgt_cam.height : src_cam.height,
                    source_image.IsRGB());
    for (int y = 0; y < expected.Height(); ++y) {
      for (int x = 0; x < expected.Width(); ++x) {
        Eigen::Vector3d img_pt(x + 0.5, y + 0.5, 1.0);
        if (homography != nullptr) {
          img_pt = warp_H * img_pt;
          if (img_pt.z() == 0) {
            continue;
          }
        }
        const auto cam_pt = warp_tgt.CamFromImg(img_pt.hnormalized());
        const auto src_pt =
            cam_pt ? src_cam.ImgFromCam(cam_pt->homogeneous()) : std::nullopt;
        if (!src_pt) {
          continue;
        }
        const double sx = src_pt->x() - 0.5;
        const double sy = src_pt->y() - 0.5;
        if (options.interpolation ==
            WarpImageOptions::Interpolation::kNearestNeighbor) {
          if (const auto c = source_image.InterpolateNearestNeighbor(sx, sy)) {
            expected.SetPixel(x, y, *c);
          }
        } else if (sx > -0.5 && sx < source_image.Width() - 0.5 && sy > -0.5 &&
                   sy < source_image.Height() - 0.5) {
          if (const auto c = source_image.InterpolateBilinear(
                  std::clamp(
                      sx, 0.0, static_cast<double>(source_image.Width() - 1)),
                  std::clamp(sy,
                             0.0,
                             static_cast<double>(source_image.Height() - 1)))) {
            expected.SetPixel(x, y, c->Cast<uint8_t>());
          }
        }
      }
    }
    if (!direct) {
      expected.Rescale(tgt_cam.width, tgt_cam.height);
    }
    return expected;
  };

  // SimpleDivision fails ImgFromCam on wide rays; Equirectangular fails
  // CamFromImg on back-hemisphere pixels.
  for (const auto& [src_cam, tgt_cam, expect_partial] :
       std::vector<std::tuple<Camera, Camera, bool>>{
           {make_cam(CameraModelId::kOpenCV, 37, 29, -0.15),
            pinhole_tgt,
            false},
           {make_cam(CameraModelId::kSimpleDivision, 37, 29, 0.5),
            make_cam(CameraModelId::kFOV, 31, 23, 0.8),
            true},
           {make_cam(CameraModelId::kSimpleRadial, 37, 29, 0.1),
            make_cam(CameraModelId::kEquirectangular, 31, 23),
            true}}) {
    for (const auto interpolation :
         {WarpImageOptions::Interpolation::kNearestNeighbor,
          WarpImageOptions::Interpolation::kBilinear}) {
      for (const double min_scale : {0.0, 1.0}) {
        WarpImageOptions options;
        options.interpolation = interpolation;
        options.direct_warp_min_scale = min_scale;
        for (const Eigen::Matrix3d* homography :
             {static_cast<Eigen::Matrix3d*>(nullptr), &H}) {
          Bitmap actual;
          if (homography == nullptr) {
            WarpImageBetweenCameras(
                options, src_cam, tgt_cam, source_image, &actual);
          } else {
            WarpImageWithHomographyBetweenCameras(
                options, H, src_cam, tgt_cam, source_image, &actual);
            if (min_scale == 0.0) {
              EXPECT_EQ(actual.GetPixel(10, 11), BitmapColor<uint8_t>(0));
            }
          }
          CheckBitmapsExactlyEqual(
              actual, warp_reference(options, homography, src_cam, tgt_cam));
          const auto& data = actual.RowMajorData();
          const size_t zeros = std::count(data.begin(), data.end(), uint8_t{0});
          EXPECT_LT(zeros, data.size());
          if (expect_partial || homography != nullptr) {
            EXPECT_GT(zeros, 0);
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace colmap
