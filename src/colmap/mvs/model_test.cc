// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/model.h"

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

  // Repeated observations contribute for each unequal pair; self-pairs do not.
  model.images.emplace_back("isolated.jpg", 100, 100, K, R, T3);
  model.points.emplace_back(Model::Point{5.0f, 0.0f, 10.0f, {2, 0, 2, 1, 0}});
  model.points.emplace_back(Model::Point{5.0f, 0.0f, 10.0f, {3, 3}});
  model.points.emplace_back(Model::Point{5.0f, 0.0f, 10.0f, {}});
  const std::vector<std::map<int, int>> expected = {
      {{1, 4}, {2, 5}}, {{0, 4}, {2, 3}}, {{0, 5}, {1, 3}}, {}};
  EXPECT_EQ(model.ComputeSharedPoints(), expected);
  for (auto& point : model.points) {
    std::reverse(point.track.begin(), point.track.end());
  }
  EXPECT_EQ(model.ComputeSharedPoints(), expected);

  for (const std::vector<int>& track :
       {std::vector<int>{-1, 0}, {0, -1}, {0, 4}, {4, 0}}) {
    model.points.back().track = track;
    EXPECT_THROW(model.ComputeSharedPoints(), std::out_of_range);
  }
  for (const std::vector<int>& track : {std::vector<int>{-1, -1}, {4, 4}}) {
    model.points.back().track = track;
    EXPECT_EQ(model.ComputeSharedPoints(), expected);
  }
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

  // The sorted samples are zero, zero, the midpoint angle, and a right angle.
  model.points.push_back({2, 0, 0, {1, 0, 1}});
  model.points.push_back({0.5f, 0.5f, 0, {1, 0}});
  const float p75 =
      0.75 * angles[0].at(1) + 0.25 * static_cast<float>(std::acos(0.0));
  EXPECT_EQ(model.ComputeTriangulationAngles(75),
            (std::vector<std::map<int, float>>{{{1, p75}}, {{0, p75}}}));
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
  // Cameras 0 and 2 both observe this point along the same ray direction.
  model.points.emplace_back(Model::Point{3.0f, 0.0f, 0.0f, {0, 2}});

  const std::vector<std::vector<int>> all_neighbors = {{1, 2}, {0}, {0}};
  EXPECT_EQ(model.GetMaxOverlappingImages(2, 0.0), all_neighbors);

  const double positive_threshold =
      RadToDeg(static_cast<double>(std::numeric_limits<float>::denorm_min()));
  ASSERT_GT(static_cast<float>(DegToRad(positive_threshold)), 0.0f);
  const std::vector<std::vector<int>> nonzero_angle_neighbors = {{1}, {0}, {}};
  EXPECT_EQ(model.GetMaxOverlappingImages(2, positive_threshold),
            nonzero_angle_neighbors);

  const float nan = std::numeric_limits<float>::quiet_NaN();
  model.points.back() = Model::Point{nan, nan, nan, {0, 2}};
  EXPECT_EQ(model.GetMaxOverlappingImages(2, 0.0), nonzero_angle_neighbors);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
