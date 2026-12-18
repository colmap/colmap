// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
#include "colmap/geometry/proto/geometry.pb.h"
// clang-format on

#include "colmap/geometry/proto/conversion.h"

#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(GeometryProtoConversion, Vector3dRoundtrip) {
  const Eigen::Vector3d orig(1.25, -2.5, 3.75);
  proto::Vector3d msg;
  ToProto(orig, &msg);
  EXPECT_EQ(FromProto(msg), orig);
}

TEST(GeometryProtoConversion, QuaterniondRoundtrip) {
  const Eigen::Quaterniond orig =
      Eigen::Quaterniond(0.1, -0.2, 0.3, 0.4).normalized();
  proto::Quaterniond msg;
  ToProto(orig, &msg);
  EXPECT_EQ(FromProto(msg).coeffs(), orig.coeffs());
}

TEST(GeometryProtoConversion, Rigid3dRoundtrip) {
  const Rigid3d orig(Eigen::Quaterniond(0.1, -0.2, 0.3, 0.4).normalized(),
                     Eigen::Vector3d(1.5, -2.25, 3.125));
  proto::Rigid3d msg;
  ToProto(orig, &msg);
  const Rigid3d loaded = FromProto(msg);
  EXPECT_EQ(loaded.rotation().coeffs(), orig.rotation().coeffs());
  EXPECT_EQ(loaded.translation(), orig.translation());
}

TEST(GeometryProtoConversion, Rigid3dRejectsMissingFields) {
  proto::Rigid3d missing_rot;
  ToProto(Eigen::Vector3d::Zero(), missing_rot.mutable_translation());
  EXPECT_THROW(FromProto(missing_rot), std::invalid_argument);

  proto::Rigid3d missing_trans;
  missing_trans.mutable_rotation()->set_w(1.0);
  EXPECT_THROW(FromProto(missing_trans), std::invalid_argument);
}

}  // namespace
}  // namespace colmap
