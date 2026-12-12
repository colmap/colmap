// SPDX-License-Identifier: BSD-3-Clause

#define _USE_MATH_DEFINES

#include "colmap/retrieval/vote_and_verify.h"

#include "colmap/math/random.h"
#include "colmap/retrieval/geometry.h"

#include <cmath>
#include <initializer_list>
#include <limits>

#include <gtest/gtest.h>

namespace colmap {
namespace retrieval {
namespace {

struct SyntheticData {
  FeatureGeometryTransform img2_from_img1;
  std::vector<FeatureGeometryMatch> matches;
};

SyntheticData SynthesizeData(size_t num_inliers, size_t num_outliers) {
  SyntheticData data;
  data.img2_from_img1.scale = RandomUniformReal<float>(0.1, 10);
  data.img2_from_img1.angle = RandomUniformReal<float>(0, 2 * M_PI);
  data.img2_from_img1.tx = RandomUniformReal<float>(-100, 100);
  data.img2_from_img1.ty = RandomUniformReal<float>(-100, 100);

  const float sin_angle = std::sin(data.img2_from_img1.angle);
  const float cos_angle = std::cos(data.img2_from_img1.angle);

  data.matches.resize(num_inliers + num_outliers);
  for (size_t i = 0; i < num_inliers; ++i) {
    FeatureGeometryMatch& match = data.matches[i];
    match.geometry1.scale = RandomUniformReal<float>(0.5, 2);
    // Wrap orientations to [-pi, pi] like real features (atan2).
    match.geometry1.orientation = RandomUniformReal<float>(-M_PI, M_PI);
    match.geometry1.x = RandomUniformReal<float>(-100, 100);
    match.geometry1.y = RandomUniformReal<float>(-100, 100);
    match.geometry2.scale = data.img2_from_img1.scale * match.geometry1.scale;
    match.geometry2.orientation = std::remainder(
        data.img2_from_img1.angle + match.geometry1.orientation, 2 * M_PI);
    match.geometry2.x =
        data.img2_from_img1.scale *
            (cos_angle * match.geometry1.x - sin_angle * match.geometry1.y) +
        data.img2_from_img1.tx;
    match.geometry2.y =
        data.img2_from_img1.scale *
            (sin_angle * match.geometry1.x + cos_angle * match.geometry1.y) +
        data.img2_from_img1.ty;
  }

  for (size_t i = 0; i < num_outliers; ++i) {
    FeatureGeometryMatch& match = data.matches[i + num_inliers];
    match.geometry1.scale = RandomUniformReal<float>(0.5, 2);
    match.geometry1.orientation = RandomUniformReal<float>(-M_PI, M_PI);
    match.geometry1.x = RandomUniformReal<float>(-100, 100);
    match.geometry1.y = RandomUniformReal<float>(-100, 100);
    match.geometry2.scale = RandomUniformReal<float>(0.5, 2);
    match.geometry2.orientation = RandomUniformReal<float>(-M_PI, M_PI);
    match.geometry2.x = RandomUniformReal<float>(-100, 100);
    match.geometry2.y = RandomUniformReal<float>(-100, 100);
  }

  return data;
}

TEST(VoteAndVerify, NoMatches) {
  EXPECT_EQ(VoteAndVerify(VoteAndVerifyOptions(), {}), 0);
}

TEST(VoteAndVerify, NoEffectiveInliers) {
  const size_t kNumInliers = 100;
  const size_t kNumOutliers = 50;
  const auto data = SynthesizeData(kNumInliers, kNumOutliers);
  VoteAndVerifyOptions options;
  options.eff_inlier_count = false;
  const int num_inliers = VoteAndVerify(options, data.matches);
  EXPECT_EQ(num_inliers, kNumInliers);
}

TEST(VoteAndVerify, EffectiveInliers) {
  const size_t kNumInliers = 100;
  const size_t kNumOutliers = 50;
  const auto data = SynthesizeData(kNumInliers, kNumOutliers);
  VoteAndVerifyOptions options;
  options.eff_inlier_count = true;
  const int num_inliers = VoteAndVerify(options, data.matches);
  EXPECT_GT(num_inliers, 0.8 * kNumInliers);
}

TEST(VoteAndVerify, WrappedOrientations) {
  // Wrapped orientation differences of one rotation must vote for one bin.
  const size_t kNumInliers = 100;
  const auto data = SynthesizeData(kNumInliers, /*num_outliers=*/50);
  VoteAndVerifyOptions options;
  options.min_num_votes = kNumInliers;
  options.eff_inlier_count = false;
  EXPECT_GE(VoteAndVerify(options, data.matches), kNumInliers);
}

std::vector<FeatureGeometryMatch> IdentityMatches(
    std::initializer_list<Eigen::Vector2f> points) {
  std::vector<FeatureGeometryMatch> matches;
  for (const auto& point : points) {
    const FeatureGeometry geometry{point.x(), point.y(), 1, 0};
    matches.push_back({geometry, geometry});
  }
  return matches;
}

TEST(VoteAndVerify, EffectiveInliersWithSignedCoordinates) {
  for (const float offset : {0.0f, -100.0f}) {
    SCOPED_TRACE(offset);
    EXPECT_EQ(VoteAndVerify({},
                            IdentityMatches({{offset, offset},
                                             {offset + 1, offset},
                                             {offset, offset + 1},
                                             {offset + 1, offset + 1}})),
              4);
  }
}

TEST(VoteAndVerify, EffectiveInliersWithDegenerateBounds) {
  EXPECT_EQ(VoteAndVerify({}, IdentityMatches({{16, 16}, {16, 17}, {16, 18}})),
            3);
  EXPECT_EQ(VoteAndVerify({}, IdentityMatches({{16, 16}, {16, 16}, {16, 16}})),
            1);

  VoteAndVerifyOptions options;
  options.local_optimization = false;
  constexpr float kSmall = std::numeric_limits<float>::min();
  constexpr float kLarge = std::numeric_limits<float>::max();
  EXPECT_EQ(
      VoteAndVerify(options,
                    IdentityMatches({{0, 0}, {kSmall, 0}, {2 * kSmall, 0}})),
      3);
  EXPECT_EQ(VoteAndVerify(options,
                          IdentityMatches({{0, -kLarge}, {0, 0}, {0, kLarge}})),
            3);
}

}  // namespace
}  // namespace retrieval
}  // namespace colmap
