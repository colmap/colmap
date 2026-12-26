// SPDX-License-Identifier: BSD-3-Clause

#include "thirdparty/VLFeat/imopv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace {

class VLFeatConvolution : public testing::Test {
 protected:
  void SetUp() override { simd_enabled_ = vl_get_simd_enabled(); }
  void TearDown() override { vl_set_simd_enabled(simd_enabled_); }

 private:
  vl_bool simd_enabled_;
};

template <typename T>
constexpr auto Convolution = [] {
  if constexpr (std::is_same_v<T, float>) {
    return vl_imconvcol_vf;
  } else {
    return vl_imconvcol_vd;
  }
}();

struct Layout {
  int width;
  int height;
  int stride;
  int step = 1;
  bool transpose = false;

  int OutputStride() const { return (transpose ? OutputHeight() : width) + 3; }

  int OutputSize() const {
    return (transpose ? width : OutputHeight()) * OutputStride();
  }

  int OutputHeight() const { return (height - 1) / step + 1; }
};

template <typename T, size_t N>
void Convolve(const Layout& layout,
              const T* source,
              const T (&filter)[N],
              int first_tap,
              unsigned int pad,
              T* dest) {
  Convolution<T>(dest,
                 layout.OutputStride(),
                 source,
                 layout.width,
                 layout.height,
                 layout.stride,
                 filter,
                 first_tap,
                 first_tap + static_cast<int>(N) - 1,
                 layout.step,
                 pad | (layout.transpose ? VL_TRANSPOSE : 0));
}

template <typename T>
void CheckSupportsAndLayouts() {
  const Layout layouts[] = {
      {128, 32, 128}, {129, 33, 144, 3, true}, {129, 33, 145}, {13, 5, 16}};
  alignas(16) std::array<T, 33 * 145> source;
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = T(int(i % 29) - 14) / T(8);
  }
  const auto original = source;
  const T filter[] = {T(0.125), T(0.5), T(0.375)};
  for (const auto& layout : layouts) {
    SCOPED_TRACE(layout.stride);
    for (unsigned int pad : {VL_PAD_BY_ZERO, VL_PAD_BY_CONTINUITY}) {
      std::vector<T> expected(layout.OutputSize() + 16, T(-999));
      auto actual = expected;
      vl_set_simd_enabled(0);
      Convolve(layout, source.data(), filter, -1, pad, expected.data());
      vl_set_simd_enabled(1);
      Convolve(layout, source.data(), filter, -1, pad, actual.data());
      EXPECT_EQ(actual, expected);
    }
  }
  EXPECT_EQ(source, original);
}

TEST_F(VLFeatConvolution, FloatSupportsAndLayouts) {
  CheckSupportsAndLayouts<float>();
}

TEST_F(VLFeatConvolution, DoubleSupportsAndLayouts) {
  CheckSupportsAndLayouts<double>();
}

template <typename T, int width = 9, int height = 3>
void CheckWhollyOutsidePadding() {
  constexpr int src_stride = (width + 15) / 16 * 16;
  alignas(16) std::array<T, height * src_stride> source{};
  for (int x = 0; x < width; ++x) {
    source[x] = T(-3);
    source[(height - 1) * src_stride + x] = T(x + 1);
  }
  const T filter[] = {T(0.25), T(0.75)};
  for (const int simd : {1}) {
    vl_set_simd_enabled(simd);
    for (const vl_index begin : {vl_index(-height - 1), vl_index(height + 1)}) {
      for (const unsigned int mode : {VL_PAD_BY_ZERO, VL_PAD_BY_CONTINUITY}) {
        SCOPED_TRACE(testing::Message()
                     << "element bytes=" << sizeof(T) << " simd=" << simd
                     << " begin=" << begin << " padding=" << mode);
        std::vector<T> actual(width * height, T(-999));
        Convolution<T>(actual.data(),
                       width,
                       source.data(),
                       width,
                       height,
                       src_stride,
                       filter,
                       begin,
                       begin + 1,
                       1,
                       mode);
        // All taps are outside. Their unit sum reproduces the edge row,
        // without subtracting extreme indices in the reference itself.
        for (int y = 0; y < height; ++y) {
          for (int x = 0; x < width; ++x) {
            const T expected =
                mode == VL_PAD_BY_ZERO
                    ? T(0)
                    : source[(begin < 0 ? (height - 1) * src_stride : 0) + x];
            EXPECT_EQ(actual[y * width + x], expected);
          }
        }
      }
    }
  }
}

TEST_F(VLFeatConvolution, Sse2WhollyOutsidePaddingUsesEdgeRows) {
#ifdef VL_DISABLE_SSE2
  GTEST_SKIP() << "SSE2 convolution is disabled";
#else
  if (!vl_cpu_has_sse2()) GTEST_SKIP() << "SSE2 is unavailable";
  CheckWhollyOutsidePadding<float, 129, 33>();
  CheckWhollyOutsidePadding<double>();
#endif
}

TEST_F(VLFeatConvolution, ShiftedOverlapKeepsColumnOrder) {
  constexpr int width = 160, height = 33, offset = 4;
  alignas(16) std::array<float, width * height + offset> actual;
  for (size_t i = 0; i < actual.size(); ++i) {
    actual[i] = float(i % 19) / 8;
  }
  auto expected = actual;
  const float filter[] = {0.125f, 0.25f, 0.125f};
  const auto convolve = [&](float* buffer) {
    vl_imconvcol_vf(buffer + offset,
                    width,
                    buffer,
                    width,
                    height,
                    width,
                    filter,
                    -1,
                    1,
                    1,
                    VL_PAD_BY_CONTINUITY);
  };
  vl_set_simd_enabled(0);
  convolve(expected.data());
  vl_set_simd_enabled(1);
  convolve(actual.data());
  EXPECT_EQ(actual, expected);
}

template <typename T>
void CheckRounding() {
  constexpr Layout layout{std::is_same_v<T, float> ? 128 : 13,
                          33,
                          std::is_same_v<T, float> ? 128 : 16};
  alignas(16) std::array<T, layout.height * layout.stride> source;
  for (size_t i = 0; i < source.size(); ++i) {
    // Exact products isolate summation order from multiply-add contraction.
    source[i] = std::ldexp(i % 3 == 0 ? T(1) : T(-1), 6 * int(i % 7) - 18);
  }
  const T filter[] = {T(0.1), T(-0.7), T(1.3), T(0.9), T(-0.1)};
  std::vector<T> expected(layout.OutputSize()), actual(layout.OutputSize());
  vl_set_simd_enabled(0);
  Convolve(
      layout, source.data(), filter, -2, VL_PAD_BY_CONTINUITY, expected.data());
  vl_set_simd_enabled(1);
  Convolve(
      layout, source.data(), filter, -2, VL_PAD_BY_CONTINUITY, actual.data());
  // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
  EXPECT_EQ(
      std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)),
      0);
}

TEST_F(VLFeatConvolution, NonDyadicCancellationRetainsTapOrderBits) {
  CheckRounding<float>();
  CheckRounding<double>();
}

}  // namespace
