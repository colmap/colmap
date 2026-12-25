// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/geometry/sim3.h"

#include "colmap/util/logging.h"
#include "colmap/util/string.h"

#include <array>
#include <fstream>

namespace colmap {

void Sim3d::ToFile(const std::filesystem::path& path) const {
  std::ofstream file(path, std::ios::trunc);
  THROW_CHECK(file.good()) << path;
  SetFullPrecTextStream(file);
  file << scale() << " " << rotation().w() << " " << rotation().x() << " "
       << rotation().y() << " " << rotation().z() << " " << translation().x()
       << " " << translation().y() << " " << translation().z() << '\n';
}

Sim3d Sim3d::FromFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  THROW_CHECK(file.good()) << path;
  SetFullPrecTextStream(file);
  std::array<double, 16> values;
  size_t count = 0;
  while (!(file >> std::ws).eof()) {
    THROW_CHECK_LT(count, values.size())
        << "Too many transform values: " << path;
    THROW_CHECK(file >> values[count]) << "Invalid transform value: " << path;
    ++count;
  }

  if (count == 8) {
    return Sim3d(values[0],
                 Eigen::Quaterniond(values[1], values[2], values[3], values[4]),
                 Eigen::Vector3d(values[5], values[6], values[7]));
  }

  THROW_CHECK(count == 12 || count == 16)
      << "Expected 8, 12 or 16 transform values: " << path;
  using RowMajorMatrix4d = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  const Eigen::Map<const RowMajorMatrix4d> matrix(values.data());
  if (count == 16) {
    THROW_CHECK(matrix.row(3) == Eigen::RowVector4d::UnitW())
        << "Expected homogeneous last row [0 0 0 1]: " << path;
  }
  return FromMatrix(matrix.topRows<3>());
}

std::ostream& operator<<(std::ostream& stream, const Sim3d& tform) {
  const static Eigen::IOFormat kVecFmt(
      Eigen::StreamPrecision, Eigen::DontAlignCols, ", ", ", ");
  stream << "Sim3d(scale=" << tform.scale() << ", rotation_xyzw=["
         << tform.rotation().coeffs().format(kVecFmt) << "], translation=["
         << tform.translation().format(kVecFmt) << "])";
  return stream;
}

}  // namespace colmap
