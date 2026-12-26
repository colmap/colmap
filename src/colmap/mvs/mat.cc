// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/mat.h"

#include "colmap/util/endian.h"
#include "colmap/util/file.h"
#include "colmap/util/string.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

namespace colmap {
namespace mvs {
namespace {

constexpr auto kMaxFloats =
    static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()) /
    sizeof(float);

}  // namespace

template <>
void Mat<float>::Read(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);

  size_t width, height, depth;
  char unused_char;
  THROW_CHECK(file >> width >> unused_char >> height >> unused_char >> depth >>
              unused_char)
      << path;
  THROW_CHECK_GT(width, 0) << path;
  THROW_CHECK_GT(height, 0) << path;
  THROW_CHECK_GT(depth, 0) << path;
  const size_t required_depth = RequiredReadDepth();
  if (required_depth != 0) {
    THROW_CHECK_EQ(depth, required_depth) << path;
  }
  data_.resize(width * height * depth);
  width_ = width;
  height_ = height;
  depth_ = depth;

  if (IsLittleEndian() && data_.size() <= kMaxFloats) {
    file.read(reinterpret_cast<char*>(data_.data()),
              static_cast<std::streamsize>(data_.size() * sizeof(float)));
  } else {
    ReadBinaryLittleEndian<float>(&file, &data_);
  }
  file.close();
}

template <>
void Mat<float>::Write(const std::filesystem::path& path) const {
  std::ofstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);
  file << width_ << "&" << height_ << "&" << depth_ << "&";
  if (IsLittleEndian() && !data_.empty() && data_.size() <= kMaxFloats) {
    file.write(reinterpret_cast<const char*>(data_.data()),
               static_cast<std::streamsize>(data_.size() * sizeof(float)));
  } else {
    WriteBinaryLittleEndian<float>(&file, {data_.data(), data_.size()});
  }
  file.close();
}

}  // namespace mvs
}  // namespace colmap
