// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/depth_map.h"

#include "colmap/util/testing.h"

#include <stdexcept>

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

TEST(DepthMap, ReadRequiresOneChannel) {
  const auto path = CreateTestDir() / "depth.bin";
  DepthMap map(1, 2, 0.25f, 100.0f);
  map.Fill(7.0f);
  const auto before = map.GetData();

  Mat<float>(3, 1, 3).Write(path);
  Mat<float> generic(1, 2, 1);
  generic.Read(path);
  EXPECT_EQ(generic.GetDepth(), 3);

  Mat<float>& reader = map;
  EXPECT_THROW(reader.Read(path), std::invalid_argument);
  EXPECT_EQ(map.GetWidth(), 1);
  EXPECT_EQ(map.GetHeight(), 2);
  EXPECT_EQ(map.GetDepth(), 1);
  EXPECT_EQ(map.GetData(), before);

  DepthMap replacement(3, 1, 0.0f, 1.0f);
  replacement.Fill(2.0f);
  replacement.Write(path);
  reader.Read(path);
  EXPECT_EQ(map.GetWidth(), 3);
  EXPECT_EQ(map.GetHeight(), 1);
  EXPECT_EQ(map.GetDepth(), 1);
  EXPECT_EQ(map.GetData(), replacement.GetData());
  EXPECT_EQ(map.GetDepthMin(), 0.25f);
  EXPECT_EQ(map.GetDepthMax(), 100.0f);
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
