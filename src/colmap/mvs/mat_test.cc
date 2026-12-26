// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/mat.h"

#include "colmap/util/endian.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(Mat, Empty) {
  Mat<int> mat;
  EXPECT_EQ(mat.GetWidth(), 0);
  EXPECT_EQ(mat.GetHeight(), 0);
  EXPECT_EQ(mat.GetDepth(), 0);
  EXPECT_EQ(mat.GetNumBytes(), 0);
}

TEST(Mat, NonEmpty) {
  Mat<int> mat(1, 2, 3);
  EXPECT_EQ(mat.GetWidth(), 1);
  EXPECT_EQ(mat.GetHeight(), 2);
  EXPECT_EQ(mat.GetDepth(), 3);
  EXPECT_EQ(mat.GetNumBytes(), 24);
}

TEST(Mat, GetSet) {
  Mat<int> mat(1, 2, 3);

  EXPECT_EQ(mat.GetNumBytes(), 24);

  mat.Set(0, 0, 0, 1);
  mat.Set(0, 0, 1, 2);
  mat.Set(0, 0, 2, 3);
  mat.Set(1, 0, 0, 4);
  mat.Set(1, 0, 1, 5);
  mat.Set(1, 0, 2, 6);

  EXPECT_EQ(mat.Get(0, 0, 0), 1);
  EXPECT_EQ(mat.Get(0, 0, 1), 2);
  EXPECT_EQ(mat.Get(0, 0, 2), 3);
  EXPECT_EQ(mat.Get(1, 0, 0), 4);
  EXPECT_EQ(mat.Get(1, 0, 1), 5);
  EXPECT_EQ(mat.Get(1, 0, 2), 6);

  int slice[3];
  mat.GetSlice(0, 0, slice);
  EXPECT_EQ(slice[0], 1);
  EXPECT_EQ(slice[1], 2);
  EXPECT_EQ(slice[2], 3);
  mat.GetSlice(1, 0, slice);
  EXPECT_EQ(slice[0], 4);
  EXPECT_EQ(slice[1], 5);
  EXPECT_EQ(slice[2], 6);
}

TEST(Mat, Fill) {
  Mat<int> mat(1, 2, 3);

  EXPECT_EQ(mat.GetNumBytes(), 24);

  mat.Fill(10);
  mat.Set(0, 0, 0, 10);
  mat.Set(0, 0, 1, 10);
  mat.Set(0, 0, 2, 10);
  mat.Set(1, 0, 0, 10);
  mat.Set(1, 0, 1, 10);
  mat.Set(1, 0, 2, 10);
}

TEST(Mat, WritePreservesPlanarFloatBytes) {
  Mat<float> mat(2, 1, 2);
  mat.Set(0, 0, 0, 1.0f);
  mat.Set(0, 1, 0, 2.0f);
  mat.Set(0, 0, 1, -0.0f);
  mat.Set(0, 1, 1, -1.0f);
  const auto path = CreateTestDir() / "mat.bin";
  mat.Write(path);

  constexpr char kExpected[] =
      "2&1&2&"
      "\x00\x00\x80\x3f"
      "\x00\x00\x00\x40"
      "\x00\x00\x00\x80"
      "\x00\x00\x80\xbf";
  std::vector<char> bytes;
  ReadBinaryBlob(path, &bytes);
  EXPECT_EQ(std::string(bytes.begin(), bytes.end()),
            std::string(kExpected, sizeof(kExpected) - 1));
}

TEST(Mat, WriteEmptyPreservesHeader) {
  const auto path = CreateTestDir() / "empty.bin";
  Mat<float>(0, 2, 3).Write(path);
  std::vector<char> bytes;
  ReadBinaryBlob(path, &bytes);
  EXPECT_EQ(std::string(bytes.begin(), bytes.end()), "0&2&3&");
}

TEST(Mat, ReadFloatBitPatterns) {
  const auto path = CreateTestDir() / "mat.bin";
  constexpr std::array<uint32_t, 6> bits = {
      0x80000000, 0x00000001, 0x3f800000, 0x7f800000, 0xff800000, 0x7fc12345};
  {
    std::ofstream file(path, std::ios::binary);
    ASSERT_TRUE(file);
    file << "2&1&3&";
    for (const uint32_t pattern : bits) {
      WriteBinaryLittleEndian<uint32_t>(&file, pattern);
    }
    ASSERT_TRUE(file);
  }

  Mat<float> mat;
  mat.Read(path);
  ASSERT_EQ(mat.GetNumBytes(), sizeof(bits));
  std::array<uint32_t, bits.size()> actual_bits{};
  std::memcpy(actual_bits.data(), mat.GetPtr(), sizeof(bits));
  EXPECT_EQ(actual_bits, bits);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
