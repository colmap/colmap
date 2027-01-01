// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/mat.h"

#include "colmap/util/endian.h"
#include "colmap/util/file.h"
#include "colmap/util/string.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

namespace colmap {
namespace mvs {

template <>
void Mat<float>::Read(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);

  std::array<size_t, 3> dimensions;
  for (size_t& dimension : dimensions) {
    file >> std::ws;
    THROW_CHECK_NE(file.peek(), '-') << "Invalid matrix header in " << path;
    char separator;
    THROW_CHECK(file >> dimension >> separator)
        << "Invalid matrix header in " << path;
    THROW_CHECK_EQ(separator, '&') << path;
    THROW_CHECK_GT(dimension, 0) << path;
  }
  const auto [width, height, depth] = dimensions;
  const size_t required_depth = RequiredReadDepth();
  if (required_depth != 0) {
    THROW_CHECK_EQ(depth, required_depth) << path;
  }

  const auto data_start = file.tellg();
  file.seekg(0, std::ios::end);
  const std::streamoff num_bytes = file.tellg() - data_start;
  THROW_CHECK_GE(num_bytes, 0) << path;
  const auto available = static_cast<std::uintmax_t>(num_bytes) / sizeof(float);
  THROW_CHECK_LE(width, available / height / depth)
      << "Matrix dimensions exceed the data in " << path;
  file.seekg(data_start);
  data_.resize(width * height * depth);
  ReadBinaryLittleEndian<float>(&file, &data_);
  THROW_CHECK(file) << path;
  width_ = width;
  height_ = height;
  depth_ = depth;
  file.close();
}

template <>
void Mat<float>::Write(const std::filesystem::path& path) const {
  std::ofstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  SetFullPrecTextStream(file);
  file << width_ << "&" << height_ << "&" << depth_ << "&";
  constexpr auto kMaxFloats =
      static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()) /
      sizeof(float);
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
