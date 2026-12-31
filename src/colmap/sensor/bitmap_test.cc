// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sensor/bitmap.h"

#include "colmap/util/testing.h"

#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/imageio.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

void WriteImageOIIO(const int width,
                    const int height,
                    const int channels,
                    const std::filesystem::path& path,
                    const uint8_t* data) {
  OIIO::ImageSpec spec(width, height, channels, OIIO::TypeDesc::UINT8);
  if (channels == 2 || channels == 4) {
    spec["oiio:UnassociatedAlpha"] = 1;
  }
  auto output = OIIO::ImageOutput::create(path.string());
  ASSERT_NE(output, nullptr);
  ASSERT_TRUE(output->open(path.string(), spec));
  ASSERT_TRUE(output->write_image(OIIO::TypeDesc::UINT8, data));
  ASSERT_TRUE(output->close());
}

bool AddIptcMetadataToJpeg(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }

  const std::istreambuf_iterator<char> begin(input);
  const std::istreambuf_iterator<char> end;
  std::string jpeg(begin, end);
  input.close();
  if (jpeg.size() < 2 || static_cast<uint8_t>(jpeg[0]) != 0xff ||
      static_cast<uint8_t>(jpeg[1]) != 0xd8) {
    return false;
  }

  // Add an empty IPTC ObjectName followed by a populated City tag.
  const std::string city = "Chapel Hill";
  std::vector<uint8_t> iptc_data = {0x1c,
                                    0x02,
                                    0x05,
                                    0x00,
                                    0x00,
                                    0x1c,
                                    0x02,
                                    0x5a,
                                    0x00,
                                    static_cast<uint8_t>(city.size())};
  iptc_data.insert(iptc_data.end(), city.begin(), city.end());

  std::vector<uint8_t> resource;
  const std::string resource_signature = "8BIM";
  resource.insert(
      resource.end(), resource_signature.begin(), resource_signature.end());
  resource.insert(resource.end(), {0x04, 0x04, 0x00, 0x00});
  const uint32_t resource_size = static_cast<uint32_t>(iptc_data.size());
  resource.push_back(static_cast<uint8_t>(resource_size >> 24));
  resource.push_back(static_cast<uint8_t>(resource_size >> 16));
  resource.push_back(static_cast<uint8_t>(resource_size >> 8));
  resource.push_back(static_cast<uint8_t>(resource_size));
  resource.insert(resource.end(), iptc_data.begin(), iptc_data.end());
  if (iptc_data.size() % 2 != 0) {
    resource.push_back(0);
  }

  std::vector<uint8_t> payload;
  const std::string photoshop_header = "Photoshop 3.0";
  payload.insert(
      payload.end(), photoshop_header.begin(), photoshop_header.end());
  payload.push_back(0);
  payload.insert(payload.end(), resource.begin(), resource.end());

  const uint16_t segment_size = static_cast<uint16_t>(payload.size() + 2);
  std::vector<uint8_t> app13 = {0xff,
                                0xed,
                                static_cast<uint8_t>(segment_size >> 8),
                                static_cast<uint8_t>(segment_size)};
  app13.insert(app13.end(), payload.begin(), payload.end());
  jpeg.insert(2, reinterpret_cast<const char*>(app13.data()), app13.size());

  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    return false;
  }
  output.write(jpeg.data(), static_cast<std::streamsize>(jpeg.size()));
  return output.good();
}

TEST(BitmapColor, Empty) {
  BitmapColor<uint8_t> color;
  EXPECT_EQ(color.r, 0);
  EXPECT_EQ(color.g, 0);
  EXPECT_EQ(color.b, 0);
  EXPECT_EQ(color, BitmapColor<uint8_t>(0));
  EXPECT_EQ(color, BitmapColor<uint8_t>(0, 0, 0));
}

TEST(BitmapColor, Gray) {
  BitmapColor<uint8_t> color(5);
  EXPECT_EQ(color.r, 5);
  EXPECT_EQ(color.g, 5);
  EXPECT_EQ(color.b, 5);
}

TEST(BitmapColor, RGB) {
  BitmapColor<uint8_t> color(1, 2, 3);
  EXPECT_EQ(color.r, 1);
  EXPECT_EQ(color.g, 2);
  EXPECT_EQ(color.b, 3);
}

TEST(BitmapColor, Cast) {
  BitmapColor<float> color1(1.1f, 2.9f, -3.0f);
  BitmapColor<uint8_t> color2 = color1.Cast<uint8_t>();
  EXPECT_EQ(color2.r, 1);
  EXPECT_EQ(color2.g, 3);
  EXPECT_EQ(color2.b, 0);
}

TEST(BitmapColor, PrintUint8) {
  BitmapColor<uint8_t> color(1, 2, 3);
  std::ostringstream stream;
  stream << color;
  EXPECT_EQ(stream.str(), "RGB(1, 2, 3)");
}

TEST(BitmapColor, PrintFloat) {
  BitmapColor<float> color(1.3f, 2.4f, 3.5f);
  std::ostringstream stream;
  stream << color;
  EXPECT_EQ(stream.str(), "RGB(1.3, 2.4, 3.5)");
}

TEST(Bitmap, Empty) {
  Bitmap bitmap;
  EXPECT_EQ(bitmap.Width(), 0);
  EXPECT_EQ(bitmap.Height(), 0);
  EXPECT_EQ(bitmap.Channels(), 0);
  EXPECT_FALSE(bitmap.IsRGB());
  EXPECT_FALSE(bitmap.IsGrey());
  EXPECT_TRUE(bitmap.IsEmpty());
}

TEST(Bitmap, Print) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  std::ostringstream stream;
  stream << bitmap;
  EXPECT_EQ(stream.str(), "Bitmap(width=100, height=80, channels=3)");
}

TEST(Bitmap, AllocateRGB) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  EXPECT_EQ(bitmap.Width(), 100);
  EXPECT_EQ(bitmap.Height(), 80);
  EXPECT_EQ(bitmap.Channels(), 3);
  EXPECT_TRUE(bitmap.IsRGB());
  EXPECT_FALSE(bitmap.IsGrey());
  EXPECT_FALSE(bitmap.IsEmpty());
}

TEST(Bitmap, AllocateGrey) {
  Bitmap bitmap(100, 80, /*as_rgb=*/false);
  EXPECT_EQ(bitmap.Width(), 100);
  EXPECT_EQ(bitmap.Height(), 80);
  EXPECT_EQ(bitmap.Channels(), 1);
  EXPECT_FALSE(bitmap.IsRGB());
  EXPECT_TRUE(bitmap.IsGrey());
  EXPECT_FALSE(bitmap.IsEmpty());
}

TEST(Bitmap, MoveConstructEmpty) {
  Bitmap bitmap;
  Bitmap moved_bitmap(std::move(bitmap));
  EXPECT_EQ(moved_bitmap.Width(), 0);
  EXPECT_EQ(moved_bitmap.Height(), 0);
  EXPECT_EQ(moved_bitmap.Channels(), 0);
  EXPECT_TRUE(moved_bitmap.IsEmpty());
}

TEST(Bitmap, MoveConstruct) {
  Bitmap bitmap(2, 1, /*as_rgb=*/true);
  Bitmap moved_bitmap(std::move(bitmap));
  EXPECT_EQ(moved_bitmap.Width(), 2);
  EXPECT_EQ(moved_bitmap.Height(), 1);
  EXPECT_EQ(moved_bitmap.Channels(), 3);
  // NOLINTBEGIN(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(bitmap.Width(), 0);
  EXPECT_EQ(bitmap.Height(), 0);
  EXPECT_EQ(bitmap.Channels(), 0);
  EXPECT_TRUE(bitmap.IsEmpty());
  // NOLINTEND(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST(Bitmap, MoveAssignEmpty) {
  Bitmap bitmap;
  Bitmap moved_bitmap = std::move(bitmap);
  EXPECT_EQ(moved_bitmap.Width(), 0);
  EXPECT_EQ(moved_bitmap.Height(), 0);
  EXPECT_EQ(moved_bitmap.Channels(), 0);
}

TEST(Bitmap, MoveAssign) {
  Bitmap bitmap(2, 1, /*as_rgb=*/true);
  Bitmap moved_bitmap = std::move(bitmap);
  EXPECT_EQ(moved_bitmap.Width(), 2);
  EXPECT_EQ(moved_bitmap.Height(), 1);
  EXPECT_EQ(moved_bitmap.Channels(), 3);
  // NOLINTBEGIN(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  EXPECT_EQ(bitmap.Width(), 0);
  EXPECT_EQ(bitmap.Height(), 0);
  EXPECT_EQ(bitmap.Channels(), 0);
  EXPECT_TRUE(bitmap.IsEmpty());
  // NOLINTEND(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST(Bitmap, ConstructCopyEmpty) {
  Bitmap bitmap;
  const Bitmap& copied_bitmap(bitmap);
  EXPECT_EQ(copied_bitmap.Width(), 0);
  EXPECT_EQ(copied_bitmap.Height(), 0);
  EXPECT_EQ(copied_bitmap.Channels(), 0);
}

TEST(Bitmap, ConstructCopy) {
  Bitmap bitmap(2, 1, /*as_rgb=*/true);
  const Bitmap& copied_bitmap(bitmap);
  EXPECT_EQ(copied_bitmap.Width(), 2);
  EXPECT_EQ(copied_bitmap.Height(), 1);
  EXPECT_EQ(copied_bitmap.Channels(), 3);
  EXPECT_EQ(bitmap.Width(), 2);
  EXPECT_EQ(bitmap.Height(), 1);
  EXPECT_EQ(bitmap.Channels(), 3);
}

TEST(Bitmap, AssignCopyEmpty) {
  Bitmap bitmap;
  // Warning: Do not simplify the following line to `Bitmap copied_bitmap =
  // bitmap;` otherwise the compiler will not necessarily generate a copy
  // assignment.
  Bitmap copied_bitmap;
  copied_bitmap = bitmap;
  EXPECT_EQ(copied_bitmap.Width(), 0);
  EXPECT_EQ(copied_bitmap.Height(), 0);
  EXPECT_EQ(copied_bitmap.Channels(), 0);
}

TEST(Bitmap, AssignCopy) {
  Bitmap bitmap(2, 1, /*as_rgb=*/true);
  // Warning: Do not simplify the following line to `Bitmap copied_bitmap =
  // bitmap;` otherwise the compiler will not necessarily generate a copy
  // assignment.
  Bitmap copied_bitmap;
  copied_bitmap = bitmap;
  EXPECT_EQ(copied_bitmap.Width(), 2);
  EXPECT_EQ(copied_bitmap.Height(), 1);
  EXPECT_EQ(copied_bitmap.Channels(), 3);
  EXPECT_EQ(bitmap.Width(), 2);
  EXPECT_EQ(bitmap.Height(), 1);
  EXPECT_EQ(bitmap.Channels(), 3);
}

TEST(Bitmap, BitsPerPixel) {
  Bitmap bitmap(1, 1, /*as_rgb=*/true);
  EXPECT_EQ(bitmap.BitsPerPixel(), 24);
  bitmap = Bitmap(1, 1, /*as_rgb=*/false);
  EXPECT_EQ(bitmap.BitsPerPixel(), 8);
}

TEST(Bitmap, NumBytes) {
  Bitmap bitmap;
  EXPECT_EQ(bitmap.NumBytes(), 0);
  bitmap = Bitmap(100, 80, /*as_rgb=*/true);
  EXPECT_EQ(bitmap.NumBytes(), 3 * 100 * 80);
  bitmap = Bitmap(100, 80, /*as_rgb=*/false);
  EXPECT_EQ(bitmap.NumBytes(), 100 * 80);
}

TEST(Bitmap, RowMajorDataRGB) {
  Bitmap bitmap(2, 3, /*as_rgb=*/true);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(1, 0, 0));
  bitmap.SetPixel(0, 2, BitmapColor<uint8_t>(2, 0, 0));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(3, 0, 0));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(4, 0, 0));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(5, 0, 0));
  EXPECT_THAT(bitmap.RowMajorData(),
              testing::ElementsAre(
                  0, 0, 0, 3, 0, 0, 1, 0, 0, 4, 0, 0, 2, 0, 0, 5, 0, 0));
}

TEST(Bitmap, RowMajorDataGrey) {
  Bitmap bitmap(2, 3, /*as_rgb=*/false);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(1, 0, 0));
  bitmap.SetPixel(0, 2, BitmapColor<uint8_t>(2, 0, 0));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(3, 0, 0));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(4, 0, 0));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(5, 0, 0));
  EXPECT_THAT(bitmap.RowMajorData(), testing::ElementsAre(0, 3, 1, 4, 2, 5));
}

TEST(Bitmap, GetAndSetPixelRGB) {
  Bitmap bitmap(2, 3, /*as_rgb=*/true);
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(1, 2, 3));
  const auto color = bitmap.GetPixel(1, 1);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 2, 3));
}

TEST(Bitmap, GetAndSetPixelGrey) {
  Bitmap bitmap(2, 3, /*as_rgb=*/false);
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(0, 2, 3));
  auto color = bitmap.GetPixel(1, 1);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(1, 2, 3));
  color = bitmap.GetPixel(1, 1);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 1, 1));
}

TEST(Bitmap, Fill) {
  Bitmap bitmap(100, 100, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(1, 2, 3));
  for (int y = 0; y < bitmap.Height(); ++y) {
    for (int x = 0; x < bitmap.Width(); ++x) {
      const auto color = bitmap.GetPixel(x, y);
      ASSERT_TRUE(color.has_value());
      EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 2, 3));
    }
  }
}

TEST(Bitmap, FillGrey) {
  Bitmap bitmap(10, 10, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(42));
  for (int y = 0; y < bitmap.Height(); ++y) {
    for (int x = 0; x < bitmap.Width(); ++x) {
      const auto color = bitmap.GetPixel(x, y);
      ASSERT_TRUE(color.has_value());
      EXPECT_EQ(color->r, 42);
    }
  }
}

TEST(Bitmap, InterpolateNearestNeighbor) {
  Bitmap bitmap(11, 10, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(5, 4, BitmapColor<uint8_t>(1, 2, 3));
  auto color = bitmap.InterpolateNearestNeighbor(5, 4);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 2, 3));
  color = bitmap.InterpolateNearestNeighbor(5.4999, 4.4999);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 2, 3));
  color = bitmap.InterpolateNearestNeighbor(5.5, 4.5);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(0, 0, 0));
  color = bitmap.InterpolateNearestNeighbor(4.5, 4.4999);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<uint8_t>(1, 2, 3));
  // Boundary ties and non-finite / huge coordinates return std::nullopt.
  for (const auto& [x, y] : std::initializer_list<std::pair<double, double>>{
           {-0.5, 4.0},
           {10.5, 4.0},
           {4.0, -0.5},
           {4.0, 9.5},
           {std::numeric_limits<double>::quiet_NaN(), 4.0},
           {std::numeric_limits<double>::infinity(), 4.0},
           {1e32, 4.0}}) {
    EXPECT_FALSE(bitmap.InterpolateNearestNeighbor(x, y).has_value());
  }
}

TEST(Bitmap, InterpolateBilinear) {
  Bitmap bitmap(11, 10, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(5, 4, BitmapColor<uint8_t>(1, 2, 3));
  auto color = bitmap.InterpolateBilinear(5, 4);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<float>(1, 2, 3));
  color = bitmap.InterpolateBilinear(5.5, 4);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<float>(0.5, 1, 1.5));
  color = bitmap.InterpolateBilinear(5.5, 4.5);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(*color, BitmapColor<float>(0.25, 0.5, 0.75));
}

TEST(Bitmap, InterpolateBilinearGrey) {
  Bitmap bitmap(11, 10, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(5, 4, BitmapColor<uint8_t>(100));
  auto color = bitmap.InterpolateBilinear(5, 4);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(color->r, 100.0f);
  color = bitmap.InterpolateBilinear(5.5, 4);
  ASSERT_TRUE(color.has_value());
  EXPECT_NEAR(color->r, 50.0f, 1e-5);
  color = bitmap.InterpolateBilinear(5.5, 4.5);
  ASSERT_TRUE(color.has_value());
  EXPECT_NEAR(color->r, 25.0f, 1e-5);
}

TEST(Bitmap, InterpolateBilinearGreyWithGradients) {
  Bitmap bitmap(11, 10, /*as_rgb=*/false);
  for (int y = 0; y < bitmap.Height(); ++y) {
    for (int x = 0; x < bitmap.Width(); ++x) {
      bitmap.SetPixel(x, y, BitmapColor<uint8_t>(2 * x + 3 * y + 10));
    }
  }
  double dx = 0.0;
  double dy = 0.0;
  auto val = bitmap.InterpolateBilinearGrey(4.35, 3.65, &dx, &dy);
  ASSERT_TRUE(val.has_value());
  EXPECT_DOUBLE_EQ(*val, 2.0 * 4.35 + 3.0 * 3.65 + 10.0);
  EXPECT_DOUBLE_EQ(dx, 2.0);
  EXPECT_DOUBLE_EQ(dy, 3.0);

  // Finite-difference check on a non-linear pixel neighborhood.
  bitmap.SetPixel(5, 4, BitmapColor<uint8_t>(200));
  val = bitmap.InterpolateBilinearGrey(4.35, 3.65, &dx, &dy);
  ASSERT_TRUE(val.has_value());
  const double eps = 1e-5;
  const auto vp_x = bitmap.InterpolateBilinearGrey(4.35 + eps, 3.65);
  const auto vm_x = bitmap.InterpolateBilinearGrey(4.35 - eps, 3.65);
  ASSERT_TRUE(vp_x.has_value() && vm_x.has_value());
  EXPECT_NEAR(dx, (*vp_x - *vm_x) / (2.0 * eps), 1e-8);
  const auto vp_y = bitmap.InterpolateBilinearGrey(4.35, 3.65 + eps);
  const auto vm_y = bitmap.InterpolateBilinearGrey(4.35, 3.65 - eps);
  ASSERT_TRUE(vp_y.has_value() && vm_y.has_value());
  EXPECT_NEAR(dy, (*vp_y - *vm_y) / (2.0 * eps), 1e-8);

  // Right/bottom boundaries use inward derivatives; singleton axes have zero
  // derivative along the degenerate dimension.
  for (const auto& [w, h] : std::initializer_list<std::pair<int, int>>{
           {1, 1}, {1, 4}, {4, 1}, {2, 2}}) {
    Bitmap ramp(w, h, /*as_rgb=*/false);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        ramp.SetPixel(x, y, BitmapColor<uint8_t>(5 * x + 7 * y + 10));
      }
    }
    const double last_x = w - 1;
    const double last_y = h - 1;
    for (const auto& [sx, sy] :
         std::initializer_list<std::pair<double, double>>{
             {last_x, last_y},
             {0.5 * last_x, last_y},
             {last_x, 0.5 * last_y}}) {
      const auto border_val = ramp.InterpolateBilinearGrey(sx, sy, &dx, &dy);
      ASSERT_TRUE(border_val.has_value());
      EXPECT_DOUBLE_EQ(*border_val, 5.0 * sx + 7.0 * sy + 10.0);
      EXPECT_DOUBLE_EQ(dx, w > 1 ? 5.0 : 0.0);
      EXPECT_DOUBLE_EQ(dy, h > 1 ? 7.0 : 0.0);
    }
  }

  // Strictly out-of-bounds and NaN return std::nullopt; RGB and empty throw.
  EXPECT_FALSE(bitmap.InterpolateBilinearGrey(-0.1, 3.0).has_value());
  EXPECT_FALSE(bitmap.InterpolateBilinearGrey(10.1, 3.0).has_value());
  EXPECT_FALSE(bitmap.InterpolateBilinearGrey(3.0, 9.1).has_value());
  EXPECT_FALSE(bitmap
                   .InterpolateBilinearGrey(
                       std::numeric_limits<double>::quiet_NaN(), 3.0)
                   .has_value());
  Bitmap rgb(11, 10, /*as_rgb=*/true);
  EXPECT_THROW(rgb.InterpolateBilinearGrey(3.0, 3.0, &dx, &dy),
               std::invalid_argument);
  Bitmap empty;
  EXPECT_THROW(empty.InterpolateBilinearGrey(0.0, 0.0), std::invalid_argument);
}

TEST(Bitmap, InterpolateBilinearOutOfBounds) {
  Bitmap bitmap(11, 10, /*as_rgb=*/true);
  for (int y = 0; y < bitmap.Height(); ++y) {
    for (int x = 0; x < bitmap.Width(); ++x) {
      bitmap.SetPixel(x, y, BitmapColor<uint8_t>(2 * x, 3 * y, x + y));
    }
  }
  EXPECT_EQ(bitmap.InterpolateBilinear(10.0, 5.5),
            BitmapColor<float>(20.0f, 16.5f, 15.5f));
  EXPECT_EQ(bitmap.InterpolateBilinear(5.5, 9.0),
            BitmapColor<float>(11.0f, 27.0f, 14.5f));
  EXPECT_EQ(bitmap.InterpolateBilinear(10.0, 9.0),
            BitmapColor<float>(20.0f, 27.0f, 19.0f));
  // Singleton RGB axis (1x2).
  Bitmap single_col(1, 2, /*as_rgb=*/true);
  single_col.RowMajorData() = {10, 20, 30, 30, 40, 50};
  EXPECT_EQ(single_col.InterpolateBilinear(0.0, 0.5),
            BitmapColor<float>(20.0f, 30.0f, 40.0f));
  EXPECT_EQ(single_col.InterpolateBilinear(0.0, 1.0),
            BitmapColor<float>(30.0f, 40.0f, 50.0f));
  for (const auto& [x, y] : std::initializer_list<std::pair<double, double>>{
           {10.1, 5.0}, {5.0, 9.1}, {-0.5, 5.0}, {5.0, -0.5}}) {
    EXPECT_FALSE(bitmap.InterpolateBilinear(x, y).has_value());
  }
  EXPECT_FALSE(Bitmap().InterpolateBilinear(0.0, 0.0).has_value());
}

TEST(Bitmap, RescaleRGB) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  Bitmap bitmap1 = bitmap.Clone();
  bitmap1.Rescale(50, 25);
  EXPECT_EQ(bitmap1.Width(), 50);
  EXPECT_EQ(bitmap1.Height(), 25);
  EXPECT_EQ(bitmap1.Channels(), 3);
  Bitmap bitmap2 = bitmap.Clone();
  bitmap2.Rescale(150, 20);
  EXPECT_EQ(bitmap2.Width(), 150);
  EXPECT_EQ(bitmap2.Height(), 20);
  EXPECT_EQ(bitmap2.Channels(), 3);
}

TEST(Bitmap, RescaleGrey) {
  Bitmap bitmap(100, 80, /*as_rgb=*/false);
  Bitmap bitmap1 = bitmap.Clone();
  bitmap1.Rescale(50, 25);
  EXPECT_EQ(bitmap1.Width(), 50);
  EXPECT_EQ(bitmap1.Height(), 25);
  EXPECT_EQ(bitmap1.Channels(), 1);
  Bitmap bitmap2 = bitmap.Clone();
  bitmap2.Rescale(150, 20);
  EXPECT_EQ(bitmap2.Width(), 150);
  EXPECT_EQ(bitmap2.Height(), 20);
  EXPECT_EQ(bitmap2.Channels(), 1);
}

TEST(Bitmap, RescaleFilters) {
  Bitmap bitmap(4, 4, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(255));

  Bitmap bilinear = bitmap.Clone();
  bilinear.Rescale(1, 1, Bitmap::RescaleFilter::kBilinear);
  Bitmap box = bitmap.Clone();
  box.Rescale(1, 1, Bitmap::RescaleFilter::kBox);

  EXPECT_NE(bilinear.GetPixel(0, 0)->r, box.GetPixel(0, 0)->r);
}

TEST(Bitmap, Thumbnail) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  // Landscape: width is the limiting dimension.
  Bitmap landscape = bitmap.Clone();
  const double landscape_scale = landscape.Thumbnail(/*max_image_size=*/50);
  EXPECT_DOUBLE_EQ(landscape_scale, 0.5);
  EXPECT_EQ(landscape.Width(), 50);
  EXPECT_EQ(landscape.Height(), 40);

  // Portrait: height is the limiting dimension.
  Bitmap portrait(80, 100, /*as_rgb=*/true);
  const double portrait_scale = portrait.Thumbnail(/*max_image_size=*/50);
  EXPECT_DOUBLE_EQ(portrait_scale, 0.5);
  EXPECT_EQ(portrait.Width(), 40);
  EXPECT_EQ(portrait.Height(), 50);

  // Non-integer scale: dimensions are rounded to the nearest integer, so the
  // limiting dimension fits exactly into max_image_size (300 * 100/300 rounds
  // to 100 rather than truncating to 99) and the other is rounded (200 *
  // 100/300 = 66.67 rounds to 67).
  Bitmap non_integer(300, 200, /*as_rgb=*/true);
  non_integer.Thumbnail(/*max_image_size=*/100);
  EXPECT_EQ(non_integer.Width(), 100);
  EXPECT_EQ(non_integer.Height(), 67);

  // Thin images: the short side is clamped to at least 1 pixel instead of
  // rounding to 0.
  Bitmap thin_landscape(100, 1, /*as_rgb=*/true);
  EXPECT_DOUBLE_EQ(thin_landscape.Thumbnail(/*max_image_size=*/10), 0.1);
  EXPECT_EQ(thin_landscape.Width(), 10);
  EXPECT_EQ(thin_landscape.Height(), 1);

  Bitmap thin_portrait(1, 100, /*as_rgb=*/true);
  EXPECT_DOUBLE_EQ(thin_portrait.Thumbnail(/*max_image_size=*/10), 0.1);
  EXPECT_EQ(thin_portrait.Width(), 1);
  EXPECT_EQ(thin_portrait.Height(), 10);
}

TEST(Bitmap, ThumbnailNoOp) {
  Bitmap bitmap(100, 80, /*as_rgb=*/false);

  // Bound larger than both dimensions leaves the image unchanged.
  Bitmap larger = bitmap.Clone();
  EXPECT_DOUBLE_EQ(larger.Thumbnail(/*max_image_size=*/200), 1.0);
  EXPECT_EQ(larger.Width(), 100);
  EXPECT_EQ(larger.Height(), 80);

  // Bound equal to the largest dimension is also a no-op.
  Bitmap equal = bitmap.Clone();
  EXPECT_DOUBLE_EQ(equal.Thumbnail(/*max_image_size=*/100), 1.0);
  EXPECT_EQ(equal.Width(), 100);
  EXPECT_EQ(equal.Height(), 80);
}

TEST(Bitmap, Rot90) {
  Bitmap bitmap(10, 5, /*as_rgb=*/false);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(255));
  bitmap.SetPixel(9, 0, BitmapColor<uint8_t>(128));
  bitmap.SetPixel(9, 4, BitmapColor<uint8_t>(64));

  Bitmap rotated1 = bitmap.Clone();
  rotated1.Rot90(1);  // 90 CCW
  EXPECT_EQ(rotated1.Width(), 5);
  EXPECT_EQ(rotated1.Height(), 10);
  // Top-left (0,0) -> Bottom-left (0,9)
  EXPECT_EQ(rotated1.GetPixel(0, 9).value().r, 255);
  // Top-right (9,0) -> Top-left (0,0)
  EXPECT_EQ(rotated1.GetPixel(0, 0).value().r, 128);
  // Bottom-right (9,4) -> Top-right (4,0)
  EXPECT_EQ(rotated1.GetPixel(4, 0).value().r, 64);

  Bitmap rotated2 = bitmap.Clone();
  rotated2.Rot90(2);  // 180 CCW
  EXPECT_EQ(rotated2.Width(), 10);
  EXPECT_EQ(rotated2.Height(), 5);
  EXPECT_EQ(rotated2.GetPixel(9, 4).value().r, 255);

  Bitmap rotated3 = bitmap.Clone();
  rotated3.Rot90(3);  // 270 CCW
  EXPECT_EQ(rotated3.Width(), 5);
  EXPECT_EQ(rotated3.Height(), 10);
  // Top-left (0,0) -> Top-right (4,0)
  EXPECT_EQ(rotated3.GetPixel(4, 0).value().r, 255);
}

TEST(Bitmap, Rot90Empty) {
  Bitmap bitmap;
  bitmap.Rot90(1);
  EXPECT_TRUE(bitmap.IsEmpty());
  EXPECT_EQ(bitmap.Width(), 0);
  EXPECT_EQ(bitmap.Height(), 0);
}

TEST(Bitmap, Rot90NegativeK) {
  Bitmap bitmap(10, 5, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(255));
  bitmap.SetPixel(9, 0, BitmapColor<uint8_t>(128));

  // Rot90(-1) should be equivalent to Rot90(3) (270 CCW = 90 CW).
  Bitmap rotated_neg = bitmap.Clone();
  rotated_neg.Rot90(-1);

  Bitmap rotated_3 = bitmap.Clone();
  rotated_3.Rot90(3);

  EXPECT_EQ(rotated_neg.Width(), rotated_3.Width());
  EXPECT_EQ(rotated_neg.Height(), rotated_3.Height());
  EXPECT_EQ(rotated_neg.RowMajorData(), rotated_3.RowMajorData());
}

TEST(Bitmap, Rot90NoOp) {
  Bitmap bitmap(10, 5, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(255));
  const auto original_data = bitmap.RowMajorData();

  Bitmap rotated0 = bitmap.Clone();
  rotated0.Rot90(0);
  EXPECT_EQ(rotated0.Width(), 10);
  EXPECT_EQ(rotated0.Height(), 5);
  EXPECT_EQ(rotated0.RowMajorData(), original_data);

  Bitmap rotated4 = bitmap.Clone();
  rotated4.Rot90(4);
  EXPECT_EQ(rotated4.Width(), 10);
  EXPECT_EQ(rotated4.Height(), 5);
  EXPECT_EQ(rotated4.RowMajorData(), original_data);
}

TEST(Bitmap, Crop) {
  Bitmap bitmap(10, 6, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 20, 30));
  bitmap.SetPixel(9, 0, BitmapColor<uint8_t>(40, 50, 60));
  bitmap.SetPixel(0, 5, BitmapColor<uint8_t>(70, 80, 90));
  bitmap.SetPixel(9, 5, BitmapColor<uint8_t>(100, 110, 120));
  bitmap.SetPixel(4, 3, BitmapColor<uint8_t>(130, 140, 150));

  bitmap.Crop(2, 1, 5, 4);
  EXPECT_EQ(bitmap.Width(), 5);
  EXPECT_EQ(bitmap.Height(), 4);
  EXPECT_EQ(bitmap.Channels(), 3);
  // Top-left (2,1) -> (0,0), (4,3) -> (2,2).
  EXPECT_EQ(bitmap.GetPixel(0, 0).value(), BitmapColor<uint8_t>(0, 0, 0));
  EXPECT_EQ(bitmap.GetPixel(2, 2).value(), BitmapColor<uint8_t>(130, 140, 150));
  EXPECT_EQ(bitmap.RowMajorData().size(), 5 * 4 * 3);
}

TEST(Bitmap, CropGrey) {
  Bitmap bitmap(10, 6, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(9, 5, BitmapColor<uint8_t>(255));

  bitmap.Crop(5, 2, 5, 4);
  EXPECT_EQ(bitmap.Width(), 5);
  EXPECT_EQ(bitmap.Height(), 4);
  EXPECT_EQ(bitmap.Channels(), 1);
  // Bottom-right (9,5) -> (4,3).
  EXPECT_EQ(bitmap.GetPixel(4, 3).value().r, 255);
  EXPECT_EQ(bitmap.GetPixel(0, 0).value().r, 0);
}

TEST(Bitmap, CropFullImageNoOp) {
  Bitmap bitmap(10, 6, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(1, 2, 3));
  const auto original_data = bitmap.RowMajorData();

  bitmap.Crop(0, 0, 10, 6);
  EXPECT_EQ(bitmap.Width(), 10);
  EXPECT_EQ(bitmap.Height(), 6);
  EXPECT_EQ(bitmap.RowMajorData(), original_data);
}

TEST(Bitmap, CropOutOfBounds) {
  Bitmap bitmap(10, 6, /*as_rgb=*/true);
  EXPECT_THROW(bitmap.Crop(-1, 0, 5, 5), std::invalid_argument);
  EXPECT_THROW(bitmap.Crop(0, -1, 5, 5), std::invalid_argument);
  EXPECT_THROW(bitmap.Crop(0, 0, 0, 5), std::invalid_argument);
  EXPECT_THROW(bitmap.Crop(0, 0, 5, 0), std::invalid_argument);
  EXPECT_THROW(bitmap.Crop(6, 0, 5, 5), std::invalid_argument);
  EXPECT_THROW(bitmap.Crop(0, 2, 5, 5), std::invalid_argument);
  // Failed crops leave the bitmap unmodified.
  EXPECT_EQ(bitmap.Width(), 10);
  EXPECT_EQ(bitmap.Height(), 6);
}

TEST(Bitmap, Clone) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 20, 30));
  const Bitmap cloned_bitmap = bitmap.Clone();
  EXPECT_EQ(cloned_bitmap.Width(), 100);
  EXPECT_EQ(cloned_bitmap.Height(), 80);
  EXPECT_EQ(cloned_bitmap.Channels(), 3);
  EXPECT_EQ(cloned_bitmap.GetPixel(0, 0).value(),
            BitmapColor<uint8_t>(10, 20, 30));
}

TEST(Bitmap, CloneAsRGB) {
  Bitmap bitmap(100, 80, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 0, 0));
  const Bitmap cloned_bitmap = bitmap.CloneAsRGB();
  EXPECT_EQ(cloned_bitmap.Width(), 100);
  EXPECT_EQ(cloned_bitmap.Height(), 80);
  EXPECT_EQ(cloned_bitmap.Channels(), 3);
  EXPECT_EQ(cloned_bitmap.GetPixel(0, 0).value(),
            BitmapColor<uint8_t>(10, 10, 10));
  const auto filename = CreateTestDir() / "bitmap.png";
  EXPECT_TRUE(cloned_bitmap.Write(filename));
  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(filename, /*as_rgb=*/true));
  EXPECT_EQ(read_bitmap.RowMajorData(), cloned_bitmap.RowMajorData());
}

TEST(Bitmap, CloneAsRGBFromRGB) {
  Bitmap bitmap(4, 3, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 20, 30));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(40, 50, 60));

  const Bitmap cloned = bitmap.CloneAsRGB();
  EXPECT_EQ(cloned.Width(), 4);
  EXPECT_EQ(cloned.Height(), 3);
  EXPECT_EQ(cloned.Channels(), 3);
  EXPECT_TRUE(cloned.IsRGB());
  EXPECT_EQ(cloned.RowMajorData(), bitmap.RowMajorData());
}

TEST(Bitmap, CloneAsGrey) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 20, 30));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(1, 0, 4));
  bitmap.SetPixel(2, 0, BitmapColor<uint8_t>(0, 0, 6));
  bitmap.SetPixel(3, 0, BitmapColor<uint8_t>(255, 255, 255));
  const Bitmap cloned_bitmap = bitmap.CloneAsGrey();
  EXPECT_EQ(cloned_bitmap.Width(), 100);
  EXPECT_EQ(cloned_bitmap.Height(), 80);
  EXPECT_EQ(cloned_bitmap.Channels(), 1);
  EXPECT_EQ(cloned_bitmap.GetPixel(0, 0).value(),
            BitmapColor<uint8_t>(19, 19, 19));
  EXPECT_EQ(cloned_bitmap.GetPixel(1, 0).value(),
            BitmapColor<uint8_t>(1, 1, 1));
  EXPECT_EQ(cloned_bitmap.GetPixel(2, 0).value(),
            BitmapColor<uint8_t>(0, 0, 0));
  EXPECT_EQ(cloned_bitmap.GetPixel(3, 0).value(),
            BitmapColor<uint8_t>(255, 255, 255));
  const auto filename = CreateTestDir() / "bitmap.png";
  EXPECT_TRUE(cloned_bitmap.Write(filename));
  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(read_bitmap.RowMajorData(), cloned_bitmap.RowMajorData());
}

TEST(Bitmap, CloneAsGreyFromGrey) {
  Bitmap bitmap(4, 3, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(42));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(100));

  const Bitmap cloned = bitmap.CloneAsGrey();
  EXPECT_EQ(cloned.Width(), 4);
  EXPECT_EQ(cloned.Height(), 3);
  EXPECT_EQ(cloned.Channels(), 1);
  EXPECT_TRUE(cloned.IsGrey());
  EXPECT_EQ(cloned.RowMajorData(), bitmap.RowMajorData());
}

TEST(Bitmap, SetGetMetaData) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  const float kValue = 1.f;
  bitmap.SetMetaData("foobar", "float", &kValue);
  float value = 0.f;
  EXPECT_TRUE(bitmap.GetMetaData("foobar", "float", &value));
  EXPECT_EQ(value, kValue);
  EXPECT_FALSE(bitmap.GetMetaData("does_not_exist", "float", &value));
  EXPECT_FALSE(bitmap.GetMetaData("foobar", "int8", &value));
  bitmap.SetMetaData("foobar_str", "string");
  EXPECT_EQ(bitmap.GetMetaData("foobar_str").value(), "string");
  EXPECT_FALSE(bitmap.GetMetaData("foobar_str", "int8", &value));
  EXPECT_FALSE(bitmap.GetMetaData("foobar_str", "float", &value));
  EXPECT_FALSE(bitmap.GetMetaData("does_not_exist").has_value());
}

TEST(Bitmap, WriteJpegAndTiffWithEmptyIptcMetadata) {
  const auto input_path = CreateTestDir() / "empty_iptc.jpg";
  Bitmap source_bitmap(2, 2, /*as_rgb=*/true);
  ASSERT_TRUE(source_bitmap.Write(input_path));
  ASSERT_TRUE(AddIptcMetadataToJpeg(input_path));

  Bitmap bitmap;
  ASSERT_TRUE(bitmap.Read(input_path));
  // OIIO versions differ in whether they surface empty IPTC tags on read, so
  // set the empty field explicitly to exercise the write path
  // deterministically.
  bitmap.SetMetaData("IPTC:ObjectName", "");
  const auto city = bitmap.GetMetaData("IPTC:City");
  ASSERT_TRUE(city.has_value());
  EXPECT_EQ(city.value(), "Chapel Hill");

  const auto output_path = CreateTestDir() / "written_iptc.jpg";
  ASSERT_TRUE(bitmap.Write(output_path));

  Bitmap output_bitmap;
  ASSERT_TRUE(output_bitmap.Read(output_path));
  EXPECT_FALSE(output_bitmap.GetMetaData("IPTC:ObjectName").has_value());
  const auto output_city = output_bitmap.GetMetaData("IPTC:City");
  ASSERT_TRUE(output_city.has_value());
  EXPECT_EQ(output_city.value(), "Chapel Hill");

  // TIFF IPTC writing is opt-in, so enable it to exercise the same encoder.
  const int write_iptc = 1;
  bitmap.SetMetaData("tiff:write_iptc", "int", &write_iptc);
  const auto tiff_output_path = CreateTestDir() / "written_iptc.tif";
  ASSERT_TRUE(bitmap.Write(tiff_output_path));

  Bitmap tiff_output_bitmap;
  ASSERT_TRUE(tiff_output_bitmap.Read(tiff_output_path));
  EXPECT_FALSE(tiff_output_bitmap.GetMetaData("IPTC:ObjectName").has_value());
  const auto tiff_output_city = tiff_output_bitmap.GetMetaData("IPTC:City");
  ASSERT_TRUE(tiff_output_city.has_value());
#if OIIO_VERSION >= OIIO_MAKE_VERSION(2, 4, 0)
  EXPECT_EQ(tiff_output_city.value(), "Chapel Hill");
#else
  // OIIO 2.2 corrupts TIFF IPTC string values on roundtrip, so only verify
  // presence (i.e. populated fields are preserved, not filtered) there. The
  // exact value is checked where TIFF IPTC is known to roundtrip correctly.
  // The JPEG assertions above cover the exact-value preservation on all OIIO
  // versions.
#endif
}

TEST(Bitmap, CloneMetaData) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  const float kValue = 1.f;
  bitmap.SetMetaData("foobar", "float", &kValue);

  Bitmap bitmap2(100, 80, /*as_rgb=*/true);
  float value = 0.f;
  EXPECT_FALSE(bitmap2.GetMetaData("foobar", "float", &value));
  bitmap.CloneMetadata(&bitmap2);
  EXPECT_TRUE(bitmap2.GetMetaData("foobar", "float", &value));
  EXPECT_EQ(value, kValue);
}

TEST(Bitmap, CloneMetaDataPreservesTargetChannels) {
  for (const bool as_rgb : {false, true}) {
    SCOPED_TRACE(as_rgb);
    const Bitmap source(3, 2, /*as_rgb=*/!as_rgb);
    Bitmap target(5, 4, as_rgb);
    target.Fill(BitmapColor<uint8_t>(12, 34, 56));
    source.CloneMetadata(&target);
    int metadata_channels = 0;
    ASSERT_TRUE(target.GetMetaData("nchannels", "int", &metadata_channels));
    ASSERT_EQ(metadata_channels, target.Channels());

    const auto path = CreateTestDir() / "cloned_metadata.png";
    ASSERT_TRUE(target.Write(path));
    Bitmap read_bitmap;
    ASSERT_TRUE(read_bitmap.Read(path, as_rgb));
    EXPECT_EQ(read_bitmap.RowMajorData(), target.RowMajorData());
  }
}

TEST(Bitmap, ExifOrientation) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifOrientation().has_value());

  int orientation = 6;
  bitmap.SetMetaData("Orientation", "int", &orientation);

  const auto exif_orientation = bitmap.ExifOrientation();
  EXPECT_TRUE(exif_orientation.has_value());
  EXPECT_EQ(exif_orientation.value(), 6);
}

TEST(Bitmap, ExifCameraModel) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifCameraModel().has_value());

  bitmap.SetMetaData("Make", "make");
  bitmap.SetMetaData("Model", "model");
  const float focal_length_in_35mm_film = 50.f;
  bitmap.SetMetaData(
      "Exif:FocalLengthIn35mmFilm", "float", &focal_length_in_35mm_film);

  const auto camera_model = bitmap.ExifCameraModel();
  EXPECT_TRUE(camera_model.has_value());
  EXPECT_EQ(camera_model.value(), "make-model-50.000000-100x80");
}

TEST(Bitmap, ExifCameraModelNoModel) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  bitmap.SetMetaData("Make", "make");
  // Do not set Model.
  const float focal_length_in_35mm_film = 50.f;
  bitmap.SetMetaData(
      "Exif:FocalLengthIn35mmFilm", "float", &focal_length_in_35mm_film);

  EXPECT_FALSE(bitmap.ExifCameraModel().has_value());
}

TEST(Bitmap, ExifCameraModelUnknownFocalLength) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  bitmap.SetMetaData("Make", "make");
  bitmap.SetMetaData("Model", "model");
  const float unknown_focal_length = 0.f;
  bitmap.SetMetaData(
      "Exif:FocalLengthIn35mmFilm", "float", &unknown_focal_length);
  bitmap.SetMetaData("Exif:FocalLength", "float", &unknown_focal_length);
  EXPECT_FALSE(bitmap.ExifCameraModel().has_value());

  const float focal_length = 35.f;
  bitmap.SetMetaData("Exif:FocalLength", "float", &focal_length);
  EXPECT_EQ(bitmap.ExifCameraModel(), "make-model-35.000000-100x80");
}

TEST(Bitmap, ExifCameraModelNoFocalLength) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  bitmap.SetMetaData("Make", "make");
  bitmap.SetMetaData("Model", "model");
  // Do not set any focal length metadata.

  EXPECT_FALSE(bitmap.ExifCameraModel().has_value());
}

TEST(Bitmap, GetExifCameraInfo) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);
  const Bitmap::ExifCameraInfo empty_info = bitmap.GetExifCameraInfo();
  EXPECT_FALSE(empty_info.make.has_value());
  EXPECT_FALSE(empty_info.model.has_value());
  EXPECT_FALSE(empty_info.focal_length_in_35mm.has_value());
  EXPECT_FALSE(empty_info.focal_length.has_value());

  bitmap.SetMetaData("Make", "Canon");
  const float zero = 0.f;
  const float neg = -5.f;
  bitmap.SetMetaData("Exif:FocalLengthIn35mmFilm", "float", &zero);
  bitmap.SetMetaData("Exif:FocalLength", "float", &neg);
  const Bitmap::ExifCameraInfo partial_info = bitmap.GetExifCameraInfo();
  EXPECT_EQ(partial_info.make, "Canon");
  EXPECT_FALSE(partial_info.model.has_value());
  EXPECT_FALSE(partial_info.focal_length_in_35mm.has_value());
  EXPECT_FALSE(partial_info.focal_length.has_value());

  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  bitmap.SetMetaData("Exif:FocalLengthIn35mmFilm", "float", &inf);
  bitmap.SetMetaData("Exif:FocalLength", "float", &nan);
  const Bitmap::ExifCameraInfo non_finite_info = bitmap.GetExifCameraInfo();
  EXPECT_FALSE(non_finite_info.focal_length_in_35mm.has_value());
  EXPECT_FALSE(non_finite_info.focal_length.has_value());

  bitmap.SetMetaData("Model", "EOS 5D");
  const float f35 = 50.f;
  const float fmm = 35.f;
  bitmap.SetMetaData("Exif:FocalLengthIn35mmFilm", "float", &f35);
  bitmap.SetMetaData("Exif:FocalLength", "float", &fmm);
  const Bitmap::ExifCameraInfo full_info = bitmap.GetExifCameraInfo();
  EXPECT_EQ(full_info.make, "Canon");
  EXPECT_EQ(full_info.model, "EOS 5D");
  EXPECT_EQ(full_info.focal_length_in_35mm, 50.f);
  EXPECT_EQ(full_info.focal_length, 35.f);
  EXPECT_NE(full_info, partial_info);
}

TEST(Bitmap, ExifFocalLengthIn35mm) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifFocalLength().has_value());

  const float focal_length_in_35mm_film = 70.f;
  bitmap.SetMetaData(
      "Exif:FocalLengthIn35mmFilm", "float", &focal_length_in_35mm_film);

  const auto focal_length = bitmap.ExifFocalLength();
  EXPECT_TRUE(focal_length.has_value());
  EXPECT_NEAR(focal_length.value(), 207.17, 0.1);

  Bitmap large_bitmap(50000, 2, /*as_rgb=*/false);
  large_bitmap.SetMetaData(
      "Exif:FocalLengthIn35mmFilm", "float", &focal_length_in_35mm_film);
  EXPECT_NEAR(large_bitmap.ExifFocalLength().value(), 80887.45, 0.1);
}

TEST(Bitmap, ExifFocalLengthWithPlane) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifFocalLength().has_value());

  const float kFocalLengthVal = 72.f;
  bitmap.SetMetaData("Exif:FocalLength", "float", &kFocalLengthVal);
  bitmap.SetMetaData("Make", "canon");
  bitmap.SetMetaData("Model", "eos1dsmarkiii");

  const auto focal_length = bitmap.ExifFocalLength();
  EXPECT_TRUE(focal_length.has_value());
  EXPECT_EQ(focal_length.value(), 200);
}

TEST(Bitmap, ExifFocalLengthWithDatabaseLookup) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifFocalLength().has_value());

  const float kFocalLengthVal = 120.f;
  bitmap.SetMetaData("Exif:FocalLength", "float", &kFocalLengthVal);
  const int kPixelXDim = 100;
  bitmap.SetMetaData("Exif:PixelXDimension", "int", &kPixelXDim);
  const float kPlaneXRes = 1.f;
  bitmap.SetMetaData("Exif:FocalPlaneXResolution", "float", &kPlaneXRes);
  const int kPlanResUnit = 4;
  bitmap.SetMetaData("Exif:FocalPlaneResolutionUnit", "int", &kPlanResUnit);

  const auto focal_length = bitmap.ExifFocalLength();
  EXPECT_TRUE(focal_length.has_value());
  EXPECT_EQ(focal_length.value(), 120);
}

TEST(Bitmap, ExifFocalLengthUnits) {
  // Initialize a dummy bitmap
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  // Set the base focal length and resolution values
  const float focal_length_mm = 50.0f;
  const float focal_x_res = 100.0f;
  bitmap.SetMetaData("Exif:FocalLength", "float", &focal_length_mm);
  bitmap.SetMetaData("Exif:FocalPlaneXResolution", "float", &focal_x_res);

  // Case 2: Inches (25.4 mm per inch)
  int unit = 2;
  bitmap.SetMetaData("Exif:FocalPlaneResolutionUnit", "int", &unit);
  EXPECT_NEAR(bitmap.ExifFocalLength().value(), 50.0 * (100.0 / 25.4), 1e-4);

  // Case 3: Centimeters (10 mm per cm)
  unit = 3;
  bitmap.SetMetaData("Exif:FocalPlaneResolutionUnit", "int", &unit);
  EXPECT_NEAR(bitmap.ExifFocalLength().value(), 50.0 * (100.0 / 10.0), 1e-4);

  // Case 4: Millimeters (1 mm per mm)
  unit = 4;
  bitmap.SetMetaData("Exif:FocalPlaneResolutionUnit", "int", &unit);
  EXPECT_NEAR(bitmap.ExifFocalLength().value(), 50.0 * (100.0 * 1.0), 1e-4);

  // Case 5: Micrometers (1000 um per mm)
  unit = 5;
  bitmap.SetMetaData("Exif:FocalPlaneResolutionUnit", "int", &unit);
  EXPECT_NEAR(bitmap.ExifFocalLength().value(), 50.0 * (100.0 * 1000.0), 1e-4);
}

TEST(Bitmap, ExifLatitude) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifLatitude().has_value());

  bitmap.SetMetaData("GPS:LatitudeRef", "N");
  const float kDegMinSec[3] = {46, 30, 900};
  bitmap.SetMetaData("GPS:Latitude", "point", kDegMinSec);

  auto latitude = bitmap.ExifLatitude();
  EXPECT_TRUE(latitude.has_value());
  EXPECT_EQ(latitude.value(), 46.75);

  bitmap.SetMetaData("GPS:LatitudeRef", "S");

  latitude = bitmap.ExifLatitude();
  EXPECT_TRUE(latitude.has_value());
  EXPECT_EQ(latitude.value(), -46.75);
}

TEST(Bitmap, ExifLongitude) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifLongitude().has_value());

  bitmap.SetMetaData("GPS:LongitudeRef", "W");
  const float kDegMinSec[3] = {92, 30, 900};
  bitmap.SetMetaData("GPS:Longitude", "point", kDegMinSec);

  auto longitude = bitmap.ExifLongitude();
  EXPECT_TRUE(longitude.has_value());
  EXPECT_EQ(longitude.value(), -92.75);

  bitmap.SetMetaData("GPS:LongitudeRef", "E");

  longitude = bitmap.ExifLongitude();
  EXPECT_TRUE(longitude.has_value());
  EXPECT_EQ(longitude.value(), 92.75);
}

TEST(Bitmap, ExifAltitude) {
  Bitmap bitmap(100, 80, /*as_rgb=*/true);

  EXPECT_FALSE(bitmap.ExifAltitude().has_value());

  bitmap.SetMetaData("GPS:AltitudeRef", "0");
  const float kAltitudeVal = 123.456;
  bitmap.SetMetaData("GPS:Altitude", "float", &kAltitudeVal);

  auto altitude = bitmap.ExifAltitude();
  EXPECT_TRUE(altitude.has_value());
  EXPECT_EQ(altitude.value(), kAltitudeVal);

  bitmap.SetMetaData("GPS:AltitudeRef", "1");

  altitude = bitmap.ExifAltitude();
  EXPECT_TRUE(altitude.has_value());
  EXPECT_EQ(altitude.value(), -kAltitudeVal);
}

TEST(Bitmap, ReadWriteAsRGB) {
  Bitmap bitmap(2, 3, /*as_rgb=*/true);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(0, 0, 0));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(1, 0, 0));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(2, 0, 0));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(3, 0, 0));
  bitmap.SetPixel(0, 2, BitmapColor<uint8_t>(4, 2, 0));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(5, 2, 1));

  const auto filename = CreateTestDir() / "bitmap.png";

  EXPECT_TRUE(bitmap.Write(filename));

  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(filename));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.Channels(), 3);
  EXPECT_EQ(read_bitmap.BitsPerPixel(), 24);
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.RowMajorData());

  EXPECT_TRUE(read_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.Channels(), 1);
  EXPECT_EQ(read_bitmap.BitsPerPixel(), 8);
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.CloneAsGrey().RowMajorData());
}

TEST(Bitmap, ReadWriteUnicodePath) {
  Bitmap bitmap(2, 3, /*as_rgb=*/true);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(10, 20, 30));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(40, 50, 60));

  // Use a non-ASCII filename to ensure the path is round-tripped through OIIO
  // as UTF-8. On Windows, path.string() would mangle these characters using
  // the system locale and the read/write would fail.
  const std::filesystem::path filename =
      CreateTestDir() / std::filesystem::u8path(u8"éü中文-bitmap.png");

  EXPECT_TRUE(bitmap.Write(filename));

  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(filename));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.RowMajorData());
}

TEST(Bitmap, ReadWriteAsGrey) {
  Bitmap bitmap(2, 3, /*as_rgb=*/false);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(1));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(2));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(3));
  bitmap.SetPixel(0, 2, BitmapColor<uint8_t>(4));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(5));

  const auto filename = CreateTestDir() / "bitmap.png";

  EXPECT_TRUE(bitmap.Write(filename));

  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(filename));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.Channels(), 3);
  EXPECT_EQ(read_bitmap.BitsPerPixel(), 24);
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.CloneAsRGB().RowMajorData());

  EXPECT_TRUE(read_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.Channels(), 1);
  EXPECT_EQ(read_bitmap.BitsPerPixel(), 8);
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.RowMajorData());
}

TEST(Bitmap, ReadWriteAsGreyNonLinear) {
  Bitmap bitmap(2, 3, /*as_rgb=*/false, /*linear_colorspace=*/false);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(0));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(1));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(2));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(3));
  bitmap.SetPixel(0, 2, BitmapColor<uint8_t>(4));
  bitmap.SetPixel(1, 2, BitmapColor<uint8_t>(5));

  const auto filename = CreateTestDir() / "bitmap.png";

  EXPECT_TRUE(bitmap.Write(filename, /*delinearize_colorspace=*/false));

  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(
      filename, /*as_rgb=*/false, /*linearize_colorspace=*/false));
  EXPECT_EQ(read_bitmap.Width(), bitmap.Width());
  EXPECT_EQ(read_bitmap.Height(), bitmap.Height());
  EXPECT_EQ(read_bitmap.Channels(), 1);
  EXPECT_EQ(read_bitmap.BitsPerPixel(), 8);
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.RowMajorData());
}

TEST(Bitmap, ReadWriteLinearColorspace) {
  Bitmap bitmap(4, 3, /*as_rgb=*/true, /*linear_colorspace=*/true);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(50, 100, 150));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(200, 180, 160));
  bitmap.SetPixel(0, 1, BitmapColor<uint8_t>(10, 20, 30));
  bitmap.SetPixel(1, 1, BitmapColor<uint8_t>(80, 90, 100));

  const auto filename = CreateTestDir() / "linear.png";

  // Write with delinearize (exercises the delinearize path).
  EXPECT_TRUE(bitmap.Write(filename, /*delinearize_colorspace=*/true));

  // Read back with linearize (exercises the linearize path).
  Bitmap read_bitmap;
  EXPECT_TRUE(read_bitmap.Read(
      filename, /*as_rgb=*/true, /*linearize_colorspace=*/true));
  EXPECT_EQ(read_bitmap.Width(), 4);
  EXPECT_EQ(read_bitmap.Height(), 3);
  EXPECT_EQ(read_bitmap.Channels(), 3);

  // The colorspace metadata is "linear", so the write converts linear->linear
  // (a no-op) and the read skips conversion. Combined with lossless
  // PNG, pixel data should round-trip exactly.
  EXPECT_EQ(read_bitmap.RowMajorData(), bitmap.RowMajorData());
}

// Reference conversion of a single row of RGB pixels.
std::vector<uint8_t> ConvertColorSpaceOIIO(std::vector<uint8_t> pixels,
                                           const char* from,
                                           const char* to) {
  const OIIO::ImageSpec spec(
      static_cast<int>(pixels.size() / 3), 1, 3, OIIO::TypeDesc::UINT8);
  OIIO::ImageBuf buf(spec, pixels.data());
  EXPECT_TRUE(OIIO::ImageBufAlgo::colorconvert(buf, buf, from, to));
  return pixels;
}

TEST(Bitmap, ReadLinearizationAndInverseWriteMatchOIIO) {
  const auto dir = CreateTestDir();
  const auto source = dir / "source.png";
  const auto output = dir / "output.png";
  const std::vector<uint8_t> pixels = {48, 96, 144, 80, 128, 192};
  WriteImageOIIO(2, 1, 3, source, pixels.data());
  const auto linear = ConvertColorSpaceOIIO(pixels, "sRGB", "linear");
  ASSERT_NE(linear, pixels);

  Bitmap bitmap;
  ASSERT_TRUE(
      bitmap.Read(source, /*as_rgb=*/true, /*linearize_colorspace=*/true));
  EXPECT_EQ(bitmap.RowMajorData(), linear);

  Bitmap decoded;
  ASSERT_TRUE(bitmap.Write(output, /*delinearize_colorspace=*/true));
  ASSERT_TRUE(decoded.Read(output));
  EXPECT_EQ(decoded.RowMajorData(),
            ConvertColorSpaceOIIO(linear, "linear", "sRGB"));

  // Without delinearization, the linear pixels are written with a linear tag.
  ASSERT_TRUE(bitmap.Write(output, /*delinearize_colorspace=*/false));
  ASSERT_TRUE(
      decoded.Read(output, /*as_rgb=*/true, /*linearize_colorspace=*/true));
  EXPECT_EQ(decoded.RowMajorData(), linear);

  // Rereading without linearization resets the linear state.
  ASSERT_TRUE(
      bitmap.Read(source, /*as_rgb=*/true, /*linearize_colorspace=*/false));
  ASSERT_TRUE(bitmap.Write(output));
  ASSERT_TRUE(decoded.Read(output));
  EXPECT_EQ(decoded.RowMajorData(), pixels);
}

TEST(Bitmap, WriteJpegWithQuality) {
  Bitmap bitmap(20, 30, /*as_rgb=*/true);
  for (int y = 0; y < bitmap.Height(); ++y) {
    for (int x = 0; x < bitmap.Width(); ++x) {
      const uint8_t r = static_cast<uint8_t>((x + y * bitmap.Width()) * 20);
      const uint8_t g = static_cast<uint8_t>((x + y * bitmap.Width()) * 15);
      const uint8_t b = static_cast<uint8_t>((x + y * bitmap.Width()) * 10);
      bitmap.SetPixel(x, y, BitmapColor<uint8_t>(r, g, b));
    }
  }

  const auto test_dir = CreateTestDir();
  const auto filename_default = test_dir / "bitmap_default.jpg";
  const auto filename_100 = test_dir / "bitmap_100.jpg";
  const auto filename_10 = test_dir / "bitmap_10.jpg";

  EXPECT_TRUE(bitmap.Write(filename_default));

  bitmap.SetJpegQuality(100);
  EXPECT_TRUE(bitmap.Write(filename_100));

  bitmap.SetJpegQuality(10);
  EXPECT_TRUE(bitmap.Write(filename_10));

  EXPECT_EQ(std::filesystem::file_size(filename_default),
            std::filesystem::file_size(filename_100));
  EXPECT_LT(std::filesystem::file_size(filename_10),
            std::filesystem::file_size(filename_100));
}

TEST(Bitmap, WriteInvalidFormat) {
  Bitmap bitmap(4, 3, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(1, 2, 3));

  const auto filename = CreateTestDir() / "image.xyz";
  EXPECT_FALSE(bitmap.Write(filename));
}

class ParameterizedBitmapFormatTests
    : public ::testing::TestWithParam<
          std::tuple</*extension=*/std::string,
                     /*is_lossless=*/bool,
                     /*supports_native_grey=*/bool,
                     /*supports_rgba=*/bool,
                     /*supports_grey_alpha=*/bool>> {};

TEST_P(ParameterizedBitmapFormatTests, ReadWriteRGB) {
  const auto [kExtension,
              kIsLossless,
              kSupportsNativeGrey,
              kSupportsRGBA,
              kSupportsGreyAlpha] = GetParam();

  constexpr int kWidth = 4;
  constexpr int kHeight = 3;
  Bitmap write_bitmap(kWidth, kHeight, /*as_rgb=*/true);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const uint8_t r = static_cast<uint8_t>((x + y * kWidth) * 20);
      const uint8_t g = static_cast<uint8_t>((x + y * kWidth) * 15);
      const uint8_t b = static_cast<uint8_t>((x + y * kWidth) * 10);
      write_bitmap.SetPixel(x, y, BitmapColor<uint8_t>(r, g, b));
    }
  }

  const auto filename = CreateTestDir() / ("image" + kExtension);
  EXPECT_TRUE(write_bitmap.Write(filename));

  Bitmap rgb_bitmap;
  EXPECT_TRUE(rgb_bitmap.Read(filename));
  EXPECT_EQ(rgb_bitmap.Width(), kWidth);
  EXPECT_EQ(rgb_bitmap.Height(), kHeight);
  EXPECT_EQ(rgb_bitmap.Channels(), 3);
  EXPECT_EQ(rgb_bitmap.BitsPerPixel(), 24);

  if (kIsLossless) {
    EXPECT_EQ(rgb_bitmap.RowMajorData(), write_bitmap.RowMajorData());
  }

  Bitmap grey_bitmap;
  EXPECT_TRUE(grey_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(grey_bitmap.Width(), kWidth);
  EXPECT_EQ(grey_bitmap.Height(), kHeight);
  EXPECT_EQ(grey_bitmap.Channels(), 1);
  EXPECT_EQ(grey_bitmap.BitsPerPixel(), 8);
}

TEST_P(ParameterizedBitmapFormatTests, ReadWriteGrey) {
  const auto [kExtension,
              kIsLossless,
              kSupportsNativeGrey,
              kSupportsRGBA,
              kSupportsGreyAlpha] = GetParam();

  constexpr int kWidth = 4;
  constexpr int kHeight = 3;
  const std::vector<uint8_t> grey_values = {
      0, 64, 128, 192, 32, 96, 160, 224, 50, 100, 150, 200};

  Bitmap write_bitmap;
  if (kSupportsNativeGrey) {
    write_bitmap = Bitmap(kWidth, kHeight, /*as_rgb=*/false);
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        write_bitmap.SetPixel(
            x, y, BitmapColor<uint8_t>(grey_values[y * kWidth + x]));
      }
    }
  } else {
    // Write RGB with uniform values for formats that don't support grey.
    write_bitmap = Bitmap(kWidth, kHeight, /*as_rgb=*/true);
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const uint8_t v = grey_values[y * kWidth + x];
        write_bitmap.SetPixel(x, y, BitmapColor<uint8_t>(v, v, v));
      }
    }
  }

  const auto filename = CreateTestDir() / ("image" + kExtension);
  EXPECT_TRUE(write_bitmap.Write(filename));

  Bitmap grey_bitmap;
  EXPECT_TRUE(grey_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(grey_bitmap.Width(), kWidth);
  EXPECT_EQ(grey_bitmap.Height(), kHeight);
  EXPECT_EQ(grey_bitmap.Channels(), 1);
  EXPECT_EQ(grey_bitmap.BitsPerPixel(), 8);

  if (kIsLossless) {
    const std::vector<uint8_t> expected_grey = {
        0, 64, 128, 192, 32, 96, 160, 224, 50, 100, 150, 200};
    EXPECT_EQ(grey_bitmap.RowMajorData(), expected_grey);
  }

  Bitmap rgb_bitmap;
  EXPECT_TRUE(rgb_bitmap.Read(filename, /*as_rgb=*/true));
  EXPECT_EQ(rgb_bitmap.Width(), kWidth);
  EXPECT_EQ(rgb_bitmap.Height(), kHeight);
  EXPECT_EQ(rgb_bitmap.Channels(), 3);
  EXPECT_EQ(rgb_bitmap.BitsPerPixel(), 24);
}

TEST_P(ParameterizedBitmapFormatTests, ReadRGBA) {
  const auto [kExtension,
              kIsLossless,
              kSupportsNativeGrey,
              kSupportsRGBA,
              kSupportsGreyAlpha] = GetParam();

  if (!kSupportsRGBA) {
    return;
  }

  constexpr int kWidth = 2;
  constexpr int kHeight = 3;
  constexpr int kChannels = 4;
  const std::vector<uint8_t> rgba_data = {0,  0, 0, 255, 2,  0,  0,  255,
                                          10, 0, 0, 128, 30, 0,  0,  200,
                                          40, 2, 0, 255, 5,  20, 10, 100};

  const auto filename = CreateTestDir() / ("image" + kExtension);
  WriteImageOIIO(kWidth, kHeight, kChannels, filename, rgba_data.data());

  Bitmap rgb_bitmap;
  EXPECT_TRUE(rgb_bitmap.Read(filename));
  EXPECT_EQ(rgb_bitmap.Width(), kWidth);
  EXPECT_EQ(rgb_bitmap.Height(), kHeight);
  EXPECT_EQ(rgb_bitmap.Channels(), 3);
  EXPECT_EQ(rgb_bitmap.BitsPerPixel(), 24);

  if (kIsLossless) {
    const std::vector<uint8_t> expected_rgb = {
        0, 0, 0, 2, 0, 0, 10, 0, 0, 30, 0, 0, 40, 2, 0, 5, 20, 10};
    for (size_t i = 0; i < expected_rgb.size(); ++i) {
      // Older OIIO versions seem to have a off-by-one error due to rounding.
      EXPECT_NEAR(rgb_bitmap.RowMajorData()[i], expected_rgb[i], 1);
    }
  }

  Bitmap grey_bitmap;
  EXPECT_TRUE(grey_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(grey_bitmap.Width(), kWidth);
  EXPECT_EQ(grey_bitmap.Height(), kHeight);
  EXPECT_EQ(grey_bitmap.Channels(), 1);
}

TEST_P(ParameterizedBitmapFormatTests, ReadGreyAlpha) {
  const auto [kExtension,
              kIsLossless,
              kSupportsNativeGrey,
              kSupportsRGBA,
              kSupportsGreyAlpha] = GetParam();

  if (!kSupportsGreyAlpha) {
    return;
  }

  constexpr int kWidth = 2;
  constexpr int kHeight = 3;
  constexpr int kChannels = 2;  // Gray + Alpha
  const std::vector<uint8_t> grey_alpha_data = {
      10, 255, 30, 200, 20, 255, 40, 128, 50, 255, 60, 100};

  const auto filename = CreateTestDir() / ("image" + kExtension);
  WriteImageOIIO(kWidth, kHeight, kChannels, filename, grey_alpha_data.data());

  Bitmap grey_bitmap;
  EXPECT_TRUE(grey_bitmap.Read(filename, /*as_rgb=*/false));
  EXPECT_EQ(grey_bitmap.Width(), kWidth);
  EXPECT_EQ(grey_bitmap.Height(), kHeight);
  EXPECT_EQ(grey_bitmap.Channels(), 1);
  EXPECT_EQ(grey_bitmap.BitsPerPixel(), 8);

  if (kIsLossless) {
    const std::vector<uint8_t> expected_grey = {10, 30, 20, 40, 50, 60};
    for (size_t i = 0; i < expected_grey.size(); ++i) {
      // Older OIIO versions seem to have a off-by-one error due to rounding.
      EXPECT_NEAR(grey_bitmap.RowMajorData()[i], expected_grey[i], 1);
    }
  }

  Bitmap rgb_bitmap;
  EXPECT_TRUE(rgb_bitmap.Read(filename, /*as_rgb=*/true));
  EXPECT_EQ(rgb_bitmap.Width(), kWidth);
  EXPECT_EQ(rgb_bitmap.Height(), kHeight);
  EXPECT_EQ(rgb_bitmap.Channels(), 3);
}

TEST(Bitmap, ReadNonImageFile) {
  const auto filename = CreateTestDir() / "not_an_image.txt";

  // Create a non-image file
  std::ofstream file(filename);
  file << "This is not an image file";
  file.close();

  Bitmap bitmap;
  EXPECT_FALSE(bitmap.Read(filename));

  // Verify that OIIO error was cleared.
  const std::string pending_error = OIIO::geterror();
  EXPECT_TRUE(pending_error.empty())
      << "OIIO error was not cleared: " << pending_error;
}

TEST(Bitmap, ReadNonExistentFile) {
  Bitmap bitmap;
  EXPECT_FALSE(bitmap.Read(CreateTestDir() / "non_existent_file.png"));

  // Verify that OIIO error was cleared.
  const std::string pending_error = OIIO::geterror();
  EXPECT_TRUE(pending_error.empty())
      << "OIIO error was not cleared: " << pending_error;
}

TEST(Bitmap, ReadFailureKeepsBitmap) {
  const auto dir = CreateTestDir();
  const auto truncated = dir / "truncated.ppm";
  std::ofstream(truncated, std::ios::binary) << "P6\n2 2\n255\n\n";
  const auto unsupported = dir / "5channel.tif";
  const std::vector<uint8_t> data(2 * 2 * 5, 128);
  WriteImageOIIO(2, 2, 5, unsupported, data.data());

  Bitmap bitmap(3, 4, /*as_rgb=*/true);
  for (const auto& path : {truncated, unsupported}) {
    EXPECT_FALSE(bitmap.Read(path)) << path;
    EXPECT_EQ(bitmap.Width(), 3);
    EXPECT_EQ(bitmap.Height(), 4);
    EXPECT_EQ(bitmap.Channels(), 3);
  }
}

TEST(Bitmap, ReadMetaData) {
  const auto dir = CreateTestDir();
  const auto jpg_path = dir / "exif.jpg";

  Bitmap src(20, 10, /*as_rgb=*/true);
  src.Fill(BitmapColor<uint8_t>(42, 84, 126));
  src.SetMetaData("Make", "Canon");
  src.SetMetaData("Model", "EOS 5D");
  const int focal_35mm = 50;
  src.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35mm);
  ASSERT_TRUE(src.Write(jpg_path));

  Bitmap meta_bitmap(4, 4, /*as_rgb=*/true);
  ASSERT_TRUE(meta_bitmap.ReadMetaData(jpg_path));
  EXPECT_TRUE(meta_bitmap.IsEmpty());
  EXPECT_EQ(meta_bitmap.Channels(), 0);
  EXPECT_EQ(meta_bitmap.Width(), 20);
  EXPECT_EQ(meta_bitmap.Height(), 10);
  EXPECT_EQ(meta_bitmap.ExifCameraModel(), "Canon-EOS 5D-50.000000-20x10");

  // Copying a metadata-only bitmap must preserve its metadata.
  Bitmap copied_ctor(meta_bitmap);
  EXPECT_TRUE(copied_ctor.IsEmpty());
  EXPECT_EQ(copied_ctor.ExifCameraModel(), "Canon-EOS 5D-50.000000-20x10");
  Bitmap copied_assign;
  copied_assign = meta_bitmap;
  EXPECT_TRUE(copied_assign.IsEmpty());
  EXPECT_EQ(copied_assign.ExifCameraModel(), "Canon-EOS 5D-50.000000-20x10");

  // Pixel-consuming operations must fail loudly on a metadata-only bitmap.
  EXPECT_THROW(meta_bitmap.Write(dir / "out.png"), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.CloneAsGrey(), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.CloneAsRGB(), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.Rescale(10, 5), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.Crop(0, 0, 10, 5), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.Thumbnail(100), std::invalid_argument);
  EXPECT_THROW(meta_bitmap.Fill(BitmapColor<uint8_t>(0)),
               std::invalid_argument);
  EXPECT_THROW(meta_bitmap.Rot90(1), std::invalid_argument);

  // Missing and invalid files fail without mutating the bitmap or leaking
  // pending OIIO errors.
  const auto invalid_path = dir / "invalid.jpg";
  std::ofstream(invalid_path) << "not an image";
  for (const auto& bad_path : {dir / "missing.jpg", invalid_path}) {
    EXPECT_FALSE(meta_bitmap.ReadMetaData(bad_path));
    EXPECT_EQ(meta_bitmap.Width(), 20);
    EXPECT_EQ(meta_bitmap.Height(), 10);
    EXPECT_EQ(meta_bitmap.ExifCameraModel(), "Canon-EOS 5D-50.000000-20x10");
    EXPECT_TRUE(OIIO::geterror().empty());
  }
}

TEST(Bitmap, ReadScaledJpegAndFallback) {
  const auto dir = CreateTestDir();
  const auto jpg_path = dir / "large.jpg";
  const auto png_path = dir / "large.png";

  Bitmap src(400, 300, /*as_rgb=*/true);
  for (int y = 0; y < 300; ++y) {
    for (int x = 0; x < 400; ++x) {
      src.SetPixel(x,
                   y,
                   BitmapColor<uint8_t>(static_cast<uint8_t>((x * 255) / 399),
                                        static_cast<uint8_t>((y * 255) / 299),
                                        120));
    }
  }
  src.SetMetaData("Make", "Canon");
  src.SetMetaData("Model", "EOS 5D");
  ASSERT_TRUE(src.Write(jpg_path));
  ASSERT_TRUE(src.Write(png_path));

  // RGB & grayscale scaled JPEG decoding.
  for (const bool as_rgb : {true, false}) {
    Bitmap scaled;
    ASSERT_TRUE(scaled.ReadScaled(jpg_path, /*max_image_size=*/200, as_rgb));
    EXPECT_EQ(scaled.Channels(), as_rgb ? 3 : 1);
    EXPECT_GE(std::max(scaled.Width(), scaled.Height()), 200);
    EXPECT_LE(scaled.Width(), 400);
    EXPECT_LE(scaled.Height(), 300);
#ifdef COLMAP_JPEG_ENABLED
    EXPECT_EQ(scaled.Width(), 200);
    EXPECT_EQ(scaled.Height(), 150);
#endif
    EXPECT_EQ(scaled.GetMetaData("Make"), "Canon");
    EXPECT_EQ(scaled.GetMetaData("Model"), "EOS 5D");

    Bitmap ref;
    ASSERT_TRUE(ref.Read(jpg_path, as_rgb));
    ref.Thumbnail(200);
    scaled.Thumbnail(200);
    ASSERT_EQ(scaled.Width(), ref.Width());
    ASSERT_EQ(scaled.Height(), ref.Height());
    double max_diff = 0.0;
    for (int y = 0; y < ref.Height(); ++y) {
      for (int x = 0; x < ref.Width(); ++x) {
        const auto p1 = scaled.GetPixel(x, y);
        const auto p2 = ref.GetPixel(x, y);
        ASSERT_TRUE(p1.has_value() && p2.has_value());
        max_diff =
            std::max<double>(max_diff, std::abs(int(p1->r) - int(p2->r)));
        if (as_rgb) {
          max_diff =
              std::max<double>(max_diff, std::abs(int(p1->g) - int(p2->g)));
          max_diff =
              std::max<double>(max_diff, std::abs(int(p1->b) - int(p2->b)));
        }
      }
    }
    EXPECT_LT(max_diff, 8.0);
  }

  // Linearized scaled read matches linearized full read + Thumbnail.
  Bitmap linear_scaled;
  ASSERT_TRUE(linear_scaled.ReadScaled(
      jpg_path, /*max_image_size=*/100, /*as_rgb=*/true, /*linearize=*/true));
  EXPECT_GE(std::max(linear_scaled.Width(), linear_scaled.Height()), 100);
#ifdef COLMAP_JPEG_ENABLED
  EXPECT_EQ(linear_scaled.Width(), 100);
  EXPECT_EQ(linear_scaled.Height(), 75);
#endif
  Bitmap linear_ref;
  ASSERT_TRUE(linear_ref.Read(jpg_path, /*as_rgb=*/true, /*linearize=*/true));
  linear_ref.Thumbnail(100);
  linear_scaled.Thumbnail(100);
  ASSERT_EQ(linear_scaled.Width(), linear_ref.Width());
  ASSERT_EQ(linear_scaled.Height(), linear_ref.Height());
  EXPECT_LT(std::abs(int(linear_scaled.GetPixel(50, 37)->r) -
                     int(linear_ref.GetPixel(50, 37)->r)),
            8);

  // max_image_size <= 0 or >= image size reads full resolution.
  Bitmap full_zero;
  ASSERT_TRUE(full_zero.ReadScaled(jpg_path, /*max_image_size=*/0));
  EXPECT_EQ(full_zero.Width(), 400);
  EXPECT_EQ(full_zero.Height(), 300);

  Bitmap full_large;
  ASSERT_TRUE(full_large.ReadScaled(jpg_path, /*max_image_size=*/500));
  EXPECT_EQ(full_large.Width(), 400);
  EXPECT_EQ(full_large.Height(), 300);

  // Non-JPEG formats fall back cleanly to full-resolution Read().
  Bitmap png_bitmap;
  ASSERT_TRUE(png_bitmap.ReadScaled(png_path, /*max_image_size=*/100));
  EXPECT_EQ(png_bitmap.Width(), 400);
  EXPECT_EQ(png_bitmap.Height(), 300);

  // Native grayscale JPEG scaled read (both as_rgb=false and as_rgb=true).
  const auto gray_jpg = dir / "gray.jpg";
  Bitmap gray_src(400, 300, /*as_rgb=*/false);
  for (int y = 0; y < 300; ++y) {
    for (int x = 0; x < 400; ++x) {
      gray_src.SetPixel(
          x, y, BitmapColor<uint8_t>(static_cast<uint8_t>((x * 255) / 399)));
    }
  }
  ASSERT_TRUE(gray_src.Write(gray_jpg));
  for (const bool as_rgb : {false, true}) {
    Bitmap gray_scaled;
    Bitmap orig_meta;
    ASSERT_TRUE(gray_scaled.ReadScaled(gray_jpg,
                                       /*max_image_size=*/200,
                                       as_rgb,
                                       /*linearize_colorspace=*/false,
                                       &orig_meta));
    EXPECT_EQ(gray_scaled.Channels(), as_rgb ? 3 : 1);
#ifdef COLMAP_JPEG_ENABLED
    EXPECT_EQ(gray_scaled.Width(), 200);
    EXPECT_EQ(gray_scaled.Height(), 150);
    EXPECT_EQ(orig_meta.Width(), 400);
    EXPECT_EQ(orig_meta.Height(), 300);
#endif
  }

  // Non-divisible odd dimensions fall back to full resolution to avoid
  // partial-block DCT coordinate shift.
  const auto odd_jpg = dir / "odd.jpg";
  Bitmap odd_src(401, 301, /*as_rgb=*/true);
  odd_src.Fill(BitmapColor<uint8_t>(90, 120, 150));
  ASSERT_TRUE(odd_src.Write(odd_jpg));
  Bitmap odd_scaled;
  Bitmap odd_meta;
  ASSERT_TRUE(odd_scaled.ReadScaled(odd_jpg,
                                    /*max_image_size=*/200,
                                    /*as_rgb=*/true,
                                    /*linearize_colorspace=*/false,
                                    &odd_meta));
  EXPECT_EQ(odd_scaled.Width(), 401);
  EXPECT_EQ(odd_scaled.Height(), 301);
  EXPECT_EQ(odd_meta.Width(), 0);

  // Truncated scan JPEG falls back to OIIO's Read() policy instead of silently
  // returning libjpeg's fabricated gray-filled scanlines.
  const auto truncated_jpg = dir / "truncated_scan.jpg";
  {
    std::ifstream in(jpg_path, std::ios::binary | std::ios::ate);
    const std::streamsize full_size = in.tellg();
    const std::streamsize trunc_size = (full_size * 65) / 100;
    in.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(trunc_size));
    ASSERT_TRUE(in.read(buf.data(), trunc_size));
    std::ofstream out(truncated_jpg, std::ios::binary);
    out.write(buf.data(), trunc_size);
  }
  Bitmap trunc_ref;
  const bool oiio_accepts = trunc_ref.Read(truncated_jpg, /*as_rgb=*/true);
  Bitmap trunc_scaled(3, 4, /*as_rgb=*/true);
  Bitmap trunc_meta;
  const bool scaled_accepts = trunc_scaled.ReadScaled(truncated_jpg,
                                                      /*max_image_size=*/200,
                                                      /*as_rgb=*/true,
                                                      false,
                                                      &trunc_meta);
  EXPECT_EQ(scaled_accepts, oiio_accepts);
  EXPECT_EQ(trunc_meta.Width(), 0);
  if (!oiio_accepts) {
    EXPECT_EQ(trunc_scaled.Width(), 3);
    EXPECT_EQ(trunc_scaled.Height(), 4);
  } else {
    EXPECT_EQ(trunc_scaled.Width(), trunc_ref.Width());
    EXPECT_EQ(trunc_scaled.Height(), trunc_ref.Height());
  }

  // Corrupt JPEG leaves existing bitmap unchanged and returns false.
  const auto bad_jpg = dir / "corrupt.jpg";
  {
    std::ofstream out(bad_jpg, std::ios::binary);
    const unsigned char bytes[] = {0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00};
    out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
  }
  Bitmap keep(3, 4, /*as_rgb=*/true);
  EXPECT_FALSE(keep.ReadScaled(bad_jpg, /*max_image_size=*/100));
  EXPECT_EQ(keep.Width(), 3);
  EXPECT_EQ(keep.Height(), 4);
}

INSTANTIATE_TEST_SUITE_P(
    BitmapFormatTests,
    ParameterizedBitmapFormatTests,
    ::testing::Values(std::make_tuple(/*extension=*/".jpg",
                                      /*is_lossless=*/false,
                                      /*supports_native_grey=*/true,
                                      /*supports_rgba=*/false,
                                      /*supports_grey_alpha=*/false),
                      std::make_tuple(/*extension=*/".png",
                                      /*is_lossless=*/true,
                                      /*supports_native_grey=*/true,
                                      /*supports_rgba=*/true,
                                      /*supports_grey_alpha=*/true),
                      std::make_tuple(/*extension=*/".tif",
                                      /*is_lossless=*/true,
                                      /*supports_native_grey=*/true,
                                      /*supports_rgba=*/true,
                                      /*supports_grey_alpha=*/true),
                      std::make_tuple(/*extension=*/".bmp",
                                      /*is_lossless=*/true,
                                      /*supports_native_grey=*/true,
                                      /*supports_rgba=*/false,
                                      /*supports_grey_alpha=*/false)));

}  // namespace
}  // namespace colmap
