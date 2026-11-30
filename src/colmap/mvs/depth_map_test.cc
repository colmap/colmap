// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/depth_map.h"

#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(DepthMap, Empty) {
  DepthMap depth_map;
  EXPECT_EQ(depth_map.GetWidth(), 0);
  EXPECT_EQ(depth_map.GetHeight(), 0);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), -1);
  EXPECT_EQ(depth_map.GetDepthMax(), -1);
}

TEST(DepthMap, NonEmpty) {
  DepthMap depth_map(1, 2, 0, 1);
  EXPECT_EQ(depth_map.GetWidth(), 1);
  EXPECT_EQ(depth_map.GetHeight(), 2);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, TakesTemporaryMatStorage) {
  Mat<float> mat(2, 1, 1);
  mat.Set(0, 0, 1.0f);
  mat.Set(0, 1, 2.0f);
  const auto values = mat.GetData();
  const float* const data = mat.GetPtr();

  const DepthMap copied(mat, 0.5f, 4.0f);
  const DepthMap moved(std::move(mat), 0.5f, 4.0f);
  EXPECT_NE(copied.GetPtr(), data);
  EXPECT_EQ(copied.GetData(), values);
  EXPECT_EQ(moved.GetPtr(), data);
  EXPECT_EQ(moved.GetData(), values);
  EXPECT_EQ(moved.GetWidth(), 2);
  EXPECT_EQ(moved.GetHeight(), 1);
  EXPECT_EQ(moved.GetDepth(), 1);
  EXPECT_EQ(moved.GetDepthMin(), 0.5f);
  EXPECT_EQ(moved.GetDepthMax(), 4.0f);
}

TEST(DepthMap, WrongChannelsPreserveTemporaryMatStorage) {
  Mat<float> mat(1, 1, 3);
  const float* const data = mat.GetPtr();
  EXPECT_THROW((DepthMap{std::move(mat), 0.5f, 4.0f}), std::invalid_argument);
  // Channel validation throws before consuming mat.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_EQ(mat.GetPtr(), data);
}

TEST(DepthMap, Rescale) {
  DepthMap depth_map(6, 7, 0, 1);
  depth_map.Rescale(0.5);
  EXPECT_EQ(depth_map.GetWidth(), 3);
  EXPECT_EQ(depth_map.GetHeight(), 4);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, Downsize) {
  DepthMap depth_map(6, 7, 0, 1);
  depth_map.Downsize(2, 4);
  EXPECT_EQ(depth_map.GetWidth(), 2);
  EXPECT_EQ(depth_map.GetHeight(), 2);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, ToBitmap) {
  DepthMap depth_map(2, 2, 0.1, 0.9);
  depth_map.Fill(0.9);
  depth_map.Set(0, 0, 0, 0.1);
  depth_map.Set(0, 1, 0, 0.5);
  const Bitmap bitmap = depth_map.ToBitmap(0, 100);
  EXPECT_EQ(bitmap.Width(), depth_map.GetWidth());
  EXPECT_EQ(bitmap.Height(), depth_map.GetHeight());
  EXPECT_TRUE(bitmap.IsRGB());
  EXPECT_EQ(bitmap.GetPixel(0, 0).value(), BitmapColor<uint8_t>(0, 0, 128));
  EXPECT_EQ(bitmap.GetPixel(0, 1).value(), BitmapColor<uint8_t>(128, 0, 0));
  EXPECT_EQ(bitmap.GetPixel(1, 0).value(), BitmapColor<uint8_t>(128, 255, 127));
  EXPECT_EQ(bitmap.GetPixel(1, 1).value(), BitmapColor<uint8_t>(128, 0, 0));
}

TEST(DepthMap, ToBitmapConstantDepth) {
  DepthMap depth_map(2, 2, 0, 2);
  depth_map.Fill(1);
  depth_map.Set(0, 0, 0, 0);
  const Bitmap bitmap = depth_map.ToBitmap(0, 100);
  EXPECT_EQ(bitmap.GetPixel(0, 0).value(), BitmapColor<uint8_t>(0));
  const BitmapColor<uint8_t> valid_color = JetColormap::ToBitmapColor(0.5f);
  EXPECT_EQ(bitmap.GetPixel(1, 0).value(), valid_color);
  EXPECT_EQ(bitmap.GetPixel(0, 1).value(), valid_color);
  EXPECT_EQ(bitmap.GetPixel(1, 1).value(), valid_color);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
