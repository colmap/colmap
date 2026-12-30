// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"

#include "colmap/util/cuda.h"

#include <cmath>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

// Render a textured fronto-parallel plane at z = plane_depth from a pinhole
// camera translated along X by cam_x.
Image SynthesizePlaneImage(const size_t width,
                           const size_t height,
                           const float focal,
                           const float plane_depth,
                           const float cam_x) {
  const float cx = 0.5f * static_cast<float>(width);
  const float cy = 0.5f * static_cast<float>(height);
  const float K[9] = {focal, 0.0f, cx, 0.0f, focal, cy, 0.0f, 0.0f, 1.0f};
  const float R[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  const float T[3] = {-cam_x, 0.0f, 0.0f};

  Bitmap bitmap(
      static_cast<int>(width), static_cast<int>(height), /*as_rgb=*/false);
  for (size_t y = 0; y < height; ++y) {
    const float Y = ((static_cast<float>(y) + 0.5f - cy) / focal) * plane_depth;
    for (size_t x = 0; x < width; ++x) {
      const float X =
          ((static_cast<float>(x) + 0.5f - cx) / focal) * plane_depth + cam_x;
      const float v =
          0.5f + 0.2f * std::sin(17.0f * X + 11.0f * Y) +
          0.15f * std::cos(29.0f * X - 23.0f * Y) +
          0.15f * std::sin(43.0f * X * Y + 7.0f * X - 13.0f * Y);
      const auto gray = static_cast<uint8_t>(20.0f + 215.0f * v);
      bitmap.SetPixel(
          static_cast<int>(x), static_cast<int>(y), BitmapColor<uint8_t>(gray));
    }
  }

  Image image("", width, height, K, R, T);
  image.SetBitmap(std::move(bitmap));
  return image;
}

TEST(PatchMatch, RectangularMultiSweepAndConcurrentWorkers) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // Rectangular dimensions with distinct row pitches across orientations
  // (130 * 4 -> 1024 B vs. 64 * 4 -> 512 B) and 2 source images (depth = 2).
  constexpr size_t kWidth = 130;
  constexpr size_t kHeight = 64;
  constexpr float kFocal = 120.0f;
  constexpr float kPlaneDepth = 2.0f;

  std::vector<Image> images;
  images.push_back(
      SynthesizePlaneImage(kWidth, kHeight, kFocal, kPlaneDepth, 0.0f));
  images.push_back(
      SynthesizePlaneImage(kWidth, kHeight, kFocal, kPlaneDepth, -0.25f));
  images.push_back(
      SynthesizePlaneImage(kWidth, kHeight, kFocal, kPlaneDepth, 0.25f));

  PatchMatchOptions options;
  options.gpu_index = "0";
  options.depth_min = 1.2f;
  options.depth_max = 3.0f;
  options.num_iterations = 2;
  options.window_radius = 2;
  options.sigma_spatial = options.window_radius;
  options.filter = true;
  options.filter_min_num_consistent = 1;
  options.geom_consistency = false;

  PatchMatch::Problem problem;
  problem.ref_image_idx = 0;
  problem.src_image_idxs = {1, 2};
  problem.images = &images;

  PatchMatch ref_pm(options, problem);
  ref_pm.Run();

  const DepthMap depth_map = ref_pm.GetDepthMap();
  const NormalMap normal_map = ref_pm.GetNormalMap();
  const Mat<float> sel_prob_map = ref_pm.GetSelProbMap();

  ASSERT_EQ(depth_map.GetWidth(), kWidth);
  ASSERT_EQ(depth_map.GetHeight(), kHeight);
  ASSERT_EQ(normal_map.GetWidth(), kWidth);
  ASSERT_EQ(normal_map.GetHeight(), kHeight);
  ASSERT_EQ(normal_map.GetDepth(), 3);
  ASSERT_EQ(sel_prob_map.GetWidth(), kWidth);
  ASSERT_EQ(sel_prob_map.GetHeight(), kHeight);
  ASSERT_EQ(sel_prob_map.GetDepth(), 2);

  size_t num_interior = 0;
  size_t num_accurate = 0;
  double interior_sel_prob_sum = 0.0;
  for (size_t r = 10; r < kHeight - 10; ++r) {
    for (size_t c = 25; c < kWidth - 25; ++c) {
      ++num_interior;
      const float d = depth_map.Get(r, c);
      const float nz = normal_map.Get(r, c, 2);
      if (std::abs(d - kPlaneDepth) < 0.05f && nz < -0.95f) {
        ++num_accurate;
      }
      for (size_t s = 0; s < 2; ++s) {
        const float p = sel_prob_map.Get(r, c, s);
        ASSERT_TRUE(std::isfinite(p));
        ASSERT_GE(p, 0.0f);
        ASSERT_LE(p, 1.0f);
        interior_sel_prob_sum += p;
      }
    }
  }
  EXPECT_GT(num_accurate, (num_interior * 4) / 5);
  EXPECT_GT(interior_sel_prob_sum / (2.0 * num_interior), 0.5);

  // Two concurrent workers on the same GPU must produce identical outputs.
  std::vector<DepthMap> concurrent_depths(2);
  std::vector<NormalMap> concurrent_normals(2);
  std::vector<Mat<float>> concurrent_sel_probs(2);
  std::vector<std::thread> workers;
  workers.reserve(2);
  for (int i = 0; i < 2; ++i) {
    workers.emplace_back([&, i]() {
      PatchMatch pm(options, problem);
      pm.Run();
      concurrent_depths[i] = pm.GetDepthMap();
      concurrent_normals[i] = pm.GetNormalMap();
      concurrent_sel_probs[i] = pm.GetSelProbMap();
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }

  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(concurrent_depths[i].GetData(), depth_map.GetData());
    EXPECT_EQ(concurrent_normals[i].GetData(), normal_map.GetData());
    EXPECT_EQ(concurrent_sel_probs[i].GetData(), sel_prob_map.GetData());
  }
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
