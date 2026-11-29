// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/model.h"

#include "colmap/geometry/pose.h"
#include "colmap/math/math.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

std::vector<std::vector<int>> ReferenceOverlappingImages(
    const Model& model,
    const size_t num_images,
    const double min_triangulation_angle) {
  std::vector<std::vector<int>> overlapping_images(model.images.size());

  const float min_triangulation_angle_rad = DegToRad(min_triangulation_angle);

  const auto shared_num_points = model.ComputeSharedPoints();

  const float kTriangulationAnglePercentile = 75;
  const auto triangulation_angles =
      model.ComputeTriangulationAngles(kTriangulationAnglePercentile);

  for (size_t image_idx = 0; image_idx < model.images.size(); ++image_idx) {
    const auto& shared_images = shared_num_points.at(image_idx);
    const auto& overlapping_triangulation_angles =
        triangulation_angles.at(image_idx);

    std::vector<std::pair<int, int>> ordered_images;
    ordered_images.reserve(shared_images.size());
    for (const auto& [image_idx, count] : shared_images) {
      if (overlapping_triangulation_angles.at(image_idx) >=
          min_triangulation_angle_rad) {
        ordered_images.emplace_back(image_idx, count);
      }
    }

    const size_t eff_num_images = std::min(ordered_images.size(), num_images);
    if (eff_num_images < shared_images.size()) {
      std::partial_sort(ordered_images.begin(),
                        ordered_images.begin() + eff_num_images,
                        ordered_images.end(),
                        [](const std::pair<int, int> image1,
                           const std::pair<int, int> image2) {
                          return image1.second > image2.second;
                        });
    } else {
      std::sort(ordered_images.begin(),
                ordered_images.end(),
                [](const std::pair<int, int> image1,
                   const std::pair<int, int> image2) {
                  return image1.second > image2.second;
                });
    }

    overlapping_images[image_idx].reserve(eff_num_images);
    for (size_t i = 0; i < eff_num_images; ++i) {
      overlapping_images[image_idx].push_back(ordered_images[i].first);
    }
  }

  return overlapping_images;
}

Model MakeOverlapModel() {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int i = 0; i < 7; ++i) {
    const float T[3] = {-static_cast<float>(i), 0, 0};
    model.images.emplace_back("img.jpg", 100, 100, K, R, T);
  }
  model.points = {{0, 0, 0, {0, 1, 2, 2}},
                  {1, 0, 2, {4, 3, 2, 1, 0}},
                  {-1, 2, 8, {0, 2, 4}},
                  {3, 0, 0, {3, 1}},
                  {2, 1, 4, {5, 5, 5}}};
  return model;
}

void ExpectReferenceOverlap(const Model& model) {
  for (const size_t limit : {size_t(0), size_t(1), size_t(3), size_t(100)}) {
    for (const double threshold : {0.0,
                                   -0.0,
                                   std::numeric_limits<double>::denorm_min(),
                                   -std::numeric_limits<double>::denorm_min(),
                                   0.01,
                                   -1.0,
                                   180.0,
                                   std::numeric_limits<double>::quiet_NaN()}) {
      EXPECT_EQ(model.GetMaxOverlappingImages(limit, threshold),
                ReferenceOverlappingImages(model, limit, threshold))
          << "limit=" << limit << " threshold=" << threshold;
    }
  }
}

TEST(Model, OverlapThresholdRetainsOrderedNeighbors) {
  ExpectReferenceOverlap(Model());
  auto model = MakeOverlapModel();
  ExpectReferenceOverlap(model);
  for (auto& point : model.points) {
    std::reverse(point.track.begin(), point.track.end());
  }
  ExpectReferenceOverlap(model);
  model.points.push_back({std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::denorm_min(),
                          {0, 1, 4}});
  ExpectReferenceOverlap(model);
}

TEST(Model, PositiveSubnormalOverlapThresholdRejectsZeroAngle) {
  auto model = MakeOverlapModel();
  // Nonzero parallel rays produce an exactly zero triangulation angle.
  model.points = {{3, 0, 0, {0, 1}}};
  ASSERT_EQ(model.ComputeTriangulationAngles().at(0).at(1), 0.0f);

  const double degrees =
      RadToDeg(static_cast<double>(std::numeric_limits<float>::denorm_min()));
  const float radians = DegToRad(degrees);
  ASSERT_GT(radians, 0.0f);
  ASSERT_EQ(std::fpclassify(radians), FP_SUBNORMAL);

  std::vector<std::vector<int>> expected(model.images.size());
  expected[0] = {1};
  expected[1] = {0};
  EXPECT_EQ(model.GetMaxOverlappingImages(model.images.size(), 0.0), expected);
  EXPECT_EQ(model.GetMaxOverlappingImages(model.images.size(), degrees),
            std::vector<std::vector<int>>(model.images.size()));
}

TEST(Model, OverlapMalformedGeometryRetainsFallback) {
  for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
    auto model = MakeOverlapModel();
    model.points = {{value, value, value, {0, 1}}};
    ExpectReferenceOverlap(model);
    const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
    const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float T[3] = {value, 0, 0};
    model.images[0] = Image("nonfinite.jpg", 100, 100, K, R, T);
    model.points = {{0, 1, 3, {0, 1}}};
    ExpectReferenceOverlap(model);
  }
  auto model = MakeOverlapModel();
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {2, 0, 0, 0, 2, 0, 0, 0, 2};
  const float T[3] = {std::numeric_limits<float>::max(), 0, 0};
  model.images[0] = Image("overflow.jpg", 100, 100, K, R, T);
  float center[3];
  ComputeProjectionCenter(R, T, center);
  ASSERT_FALSE(std::isfinite(center[0]));
  model.points = {{0, 1, 3, {0, 1}}};
  ExpectReferenceOverlap(model);
}

TEST(Model, OverlapInvalidIndicesRetainExistingContract) {
  for (const int invalid : {-1, 7}) {
    auto model = MakeOverlapModel();
    model.points = {{0, 0, 1, {0, invalid}}};
    EXPECT_THROW(model.GetMaxOverlappingImages(3, 0), std::out_of_range);
    EXPECT_THROW(ReferenceOverlappingImages(model, 3, 0), std::out_of_range);
    model.points[0].track = {invalid, invalid};
    ExpectReferenceOverlap(model);
  }
}

std::filesystem::path CreateRawPMVSWorkspace() {
  const auto path = CreateTestDir();
  CreateDirIfNotExists(path / "visualize");
  CreateDirIfNotExists(path / "txt");
  for (int i = 0; i < 2; ++i) {
    Bitmap bitmap(32, 24, true);
    bitmap.Fill(BitmapColor<uint8_t>(10, 20, 30));
    THROW_CHECK(bitmap.Write(path / "visualize" / StringPrintf("%08d.jpg", i)));
    std::ofstream projection(path / "txt" / StringPrintf("%08d.txt", i));
    projection << "CONTOUR\n32 0 16 " << -32 * i << "\n0 32 12 0\n0 0 1 0\n";
  }
  return path;
}

TEST(Model, ReadRawPMVSVisibility) {
  const auto path = CreateRawPMVSWorkspace();
  std::ofstream(path / "vis.dat") << "VISDATA\n2\n1 2 1 0\n0 0";
  Model model;
  model.Read(path, "PMVS");
  EXPECT_EQ(model.GetMaxOverlappingImagesFromPMVS(),
            (std::vector<std::vector<int>>{{}, {0}}));

  // Malformed or truncated records must be rejected.
  for (const std::string contents : {"VISDATA\n2\n0 1 1\n1 invalid\n",
                                     "VISDATA\n2\n0 1 1\n1 1 invalid\n",
                                     "VISDATA\n2\n0 1 1\n1 1\n",
                                     "VISDATA\n2\n0 1 1\n1\n",
                                     "VISDATA\n2\n0 1 1\n"}) {
    SCOPED_TRACE(contents);
    std::ofstream(path / "vis.dat") << contents;
    EXPECT_THROW(Model().Read(path, "PMVS"), std::exception);
  }
}

TEST(Model, ReadCOLMAP) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 10;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto sparse_path = test_dir / "sparse";
  std::filesystem::create_directories(sparse_path);
  reconstruction.WriteBinary(sparse_path);

  Model model;
  model.ReadFromCOLMAP(test_dir);
  EXPECT_EQ(model.images.size(), reconstruction.NumRegImages());
  EXPECT_EQ(model.points.size(), reconstruction.NumPoints3D());

  Model model_lower;
  model_lower.Read(test_dir, "colmap");
  EXPECT_EQ(model_lower.images.size(), reconstruction.NumRegImages());
  EXPECT_EQ(model_lower.points.size(), reconstruction.NumPoints3D());

  // Verify case insensitivity.
  Model model_upper;
  model_upper.Read(test_dir, "COLMAP");
  EXPECT_EQ(model_upper.images.size(), reconstruction.NumRegImages());
  EXPECT_EQ(model_upper.points.size(), reconstruction.NumPoints3D());

  const std::string name = model.GetImageName(0);
  EXPECT_FALSE(name.empty());
  EXPECT_EQ(model.GetImageIdx(name), 0);

  EXPECT_THROW(model.GetImageIdx("nonexistent"), std::exception);
  EXPECT_THROW(model.GetImageName(-1), std::exception);
  EXPECT_THROW(model.GetImageName(model.images.size()), std::exception);
}

TEST(Model, ReadCOLMAPReplacesPreviousModel) {
  const auto test_dir = CreateTestDir();
  const auto sparse_path = test_dir / "sparse";
  std::filesystem::create_directories(sparse_path);
  Model model;
  for (const int num_images : {3, 2}) {
    Reconstruction reconstruction;
    SyntheticDatasetOptions options;
    options.num_rigs = 1;
    options.num_cameras_per_rig = 1;
    options.num_frames_per_rig = num_images;
    options.num_points3D = 2 * num_images;
    SynthesizeDataset(options, &reconstruction);
    reconstruction.WriteBinary(sparse_path);
    model.ReadFromCOLMAP(test_dir);
    EXPECT_EQ(model.images.size(), num_images);
    EXPECT_EQ(model.points.size(), 2 * num_images);
    EXPECT_THROW(model.GetImageName(num_images), std::exception);
  }
}

TEST(Model, ComputeSharedPoints) {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // Projection center = -R^T * T = -T (for R=I).
  const float T1[3] = {0, 0, 0};
  const float T2[3] = {-1, 0, 0};
  const float T3[3] = {-2, 0, 0};
  model.images.emplace_back("img0.jpg", 100, 100, K, R, T1);
  model.images.emplace_back("img1.jpg", 100, 100, K, R, T2);
  model.images.emplace_back("img2.jpg", 100, 100, K, R, T3);
  model.points.emplace_back(Model::Point{5.0f, 0.0f, 10.0f, {0, 1}});

  // Point seen by images 0, 1, and 2.
  model.points.emplace_back(Model::Point{6.0f, 0.0f, 10.0f, {0, 1, 2}});

  const std::vector<std::map<int, int>> shared = model.ComputeSharedPoints();
  EXPECT_EQ(shared.size(), 3);
  EXPECT_EQ(shared[0].at(1), 2);  // images 0,1 share 2 points
  EXPECT_EQ(shared[1].at(0), 2);
  EXPECT_EQ(shared[0].at(2), 1);  // images 0,2 share 1 point
  EXPECT_EQ(shared[2].at(0), 1);
  EXPECT_EQ(shared[1].at(2), 1);  // images 1,2 share 1 point
  EXPECT_EQ(shared[2].at(1), 1);
}

TEST(Model, ComputeDepthRanges) {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const float T[3] = {0, 0, 0};
  model.images.emplace_back("img0.jpg", 100, 100, K, R, T);

  for (int i = 1; i <= 100; ++i) {
    model.points.emplace_back(
        Model::Point{0.0f, 0.0f, static_cast<float>(i), {0}});
  }

  const std::vector<std::pair<float, float>> depth_ranges =
      model.ComputeDepthRanges();
  EXPECT_EQ(depth_ranges.size(), 1);

  // The points span depths in the range [1..100] and
  // the range is computed at percentiles 1% and 99%
  // with some additional padding.
  EXPECT_FLOAT_EQ(depth_ranges[0].first, 1.5f);
  EXPECT_FLOAT_EQ(depth_ranges[0].second, 125.0f);
}

TEST(Model, ComputeDepthRangesNoPoints) {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const float T[3] = {0, 0, 0};
  model.images.emplace_back("img0.jpg", 100, 100, K, R, T);

  const std::vector<std::pair<float, float>> depth_ranges =
      model.ComputeDepthRanges();
  EXPECT_EQ(depth_ranges.size(), 1);
  EXPECT_FLOAT_EQ(depth_ranges[0].first, -1.0f);
  EXPECT_FLOAT_EQ(depth_ranges[0].second, -1.0f);
}

TEST(Model, ComputeTriangulationAngles) {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // Projection center = -R^T * T = -T (for R=I).
  // Place cameras at (0,0,0) and (1,0,0).
  const float T1[3] = {0, 0, 0};
  const float T2[3] = {-1, 0, 0};
  model.images.emplace_back("img0.jpg", 100, 100, K, R, T1);
  model.images.emplace_back("img1.jpg", 100, 100, K, R, T2);

  // Point at midpoint between cameras, at depth 10.
  model.points.emplace_back(Model::Point{0.5f, 0.0f, 10.0f, {0, 1}});

  const std::vector<std::map<int, float>> angles =
      model.ComputeTriangulationAngles(50);
  EXPECT_EQ(angles.size(), 2);
  const float expected_angle = 2.0f * std::atan(0.5f / 10.0f);
  EXPECT_NEAR(angles[0].at(1), expected_angle, 1e-5f);
  // Angles should be symmetric.
  EXPECT_FLOAT_EQ(angles[0].at(1), angles[1].at(0));
}

TEST(Model, GetMaxOverlappingImages) {
  Model model;
  const float K[9] = {100, 0, 50, 0, 100, 50, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // Projection center = -R^T * T = -T (for R=I).
  const float T1[3] = {0, 0, 0};
  const float T2[3] = {-1, 0, 0};
  const float T3[3] = {-2, 0, 0};
  model.images.emplace_back("img0.jpg", 100, 100, K, R, T1);
  model.images.emplace_back("img1.jpg", 100, 100, K, R, T2);
  model.images.emplace_back("img2.jpg", 100, 100, K, R, T3);
  for (int i = 0; i < 10; ++i) {
    model.points.emplace_back(Model::Point{0.5f, 0.0f, 5.0f + i, {0, 1}});
  }
  model.points.emplace_back(Model::Point{1.0f, 0.0f, 10.0f, {0, 2}});

  const std::vector<std::vector<int>> overlapping =
      model.GetMaxOverlappingImages(2, 0.0);
  EXPECT_EQ(overlapping.size(), 3);
  // Image 0 should have image 1 as top overlap.
  EXPECT_FALSE(overlapping[0].empty());
  EXPECT_EQ(overlapping[0][0], 1);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
