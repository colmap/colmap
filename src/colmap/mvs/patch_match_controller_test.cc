// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"
#include "colmap/mvs/workspace.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/cuda.h"
#include "colmap/util/testing.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(PatchMatchController, RejectsDuplicateReferences) {
  SyntheticDatasetOptions dataset;
  dataset.num_rigs = 1;
  dataset.num_cameras_per_rig = 1;
  dataset.num_frames_per_rig = 2;
  dataset.num_points3D = 10;
  Reconstruction reconstruction;
  SynthesizeDataset(dataset, &reconstruction);

  const auto workspace = CreateTestDir();
  std::filesystem::create_directory(workspace / "sparse");
  reconstruction.WriteBinary(workspace / "sparse");
  const auto stereo = workspace / "stereo";
  const auto& reference = reconstruction.Image(1).Name();
  const auto& source = reconstruction.Image(2).Name();

  // Existing outputs let the controller finish without a GPU.
  for (const char* folder : {"depth_maps", "normal_maps"}) {
    std::filesystem::create_directories(stereo / folder);
    ASSERT_TRUE(
        std::ofstream(stereo / folder / (reference + ".photometric.bin")));
  }
  const auto config = stereo / "patch-match.cfg";
  const std::string problem = reference + "\n" + source + "\n";
  PatchMatchOptions options;
  options.geom_consistency = false;
  options.gpu_index = "0";
  options.num_threads = 1;
  const auto run = [&] {
    PatchMatchController(options, workspace, "COLMAP", "").Run();
  };

  std::ofstream(config) << problem;
  ASSERT_NO_THROW(run());
  std::ofstream(config) << problem << problem;
  EXPECT_THAT(run,
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("Duplicate reference image")));
}

TEST(PatchMatchController, RetriesAfterGraphWriteFailure) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP() << "No GPU device";
  }
  SyntheticDatasetOptions dataset;
  dataset.num_rigs = 1;
  dataset.num_cameras_per_rig = 1;
  dataset.num_frames_per_rig = 2;
  dataset.num_points3D = 10;
  dataset.camera_width = 96;
  dataset.camera_height = 64;
  Reconstruction reconstruction;
  SynthesizeDataset(dataset, &reconstruction);

  const auto workspace = CreateTestDir();
  const auto stereo = workspace / "stereo";
  for (const char* directory :
       {"images", "sparse", "stereo/depth_maps", "stereo/normal_maps"}) {
    std::filesystem::create_directories(workspace / directory);
  }
  reconstruction.WriteBinary(workspace / "sparse");
  const auto& reference = reconstruction.Image(1).Name();
  const auto& source = reconstruction.Image(2).Name();
  Bitmap bitmap(96, 64, false);
  for (int y = 0; y < 64; ++y) {
    for (int x = 0; x < 96; ++x) {
      bitmap.SetPixel(x, y, BitmapColor<uint8_t>((17 * x + 29 * y) % 256));
    }
  }
  ASSERT_TRUE(bitmap.Write(workspace / "images" / reference));
  ASSERT_TRUE(bitmap.Write(workspace / "images" / source));
  std::ofstream(stereo / "patch-match.cfg") << reference << '\n'
                                            << source << '\n';

  PatchMatchOptions options;
  options.gpu_index = "0";
  options.num_threads = 1;
  options.geom_consistency = false;
  options.depth_min = 1;
  options.depth_max = 10;
  options.filter_min_num_consistent = 1;
  options.write_consistency_graph = true;
  const auto run = [&] {
    PatchMatchController(options, workspace, "COLMAP", "").Run();
  };

  const std::string output = reference + ".photometric.bin";
  const auto depth = stereo / "depth_maps" / output;
  const auto normal = stereo / "normal_maps" / output;
  const auto graph = stereo / "consistency_graphs" / output;
  DepthMap(96, 64, 1, 10).Write(depth);
  NormalMap(96, 64).Write(normal);

  EXPECT_THAT(run,
              testing::ThrowsMessage<AggregateException>(testing::AllOf(
                  testing::HasSubstr("Could not open"),
                  testing::HasSubstr(graph.filename().string()))));
  EXPECT_TRUE(std::filesystem::is_regular_file(depth));
  EXPECT_FALSE(std::filesystem::exists(normal));

  ASSERT_TRUE(std::filesystem::create_directory(graph.parent_path()));
  ASSERT_NO_THROW(run());
  ASSERT_TRUE(std::filesystem::is_regular_file(graph));
  const auto earlier =
      std::filesystem::last_write_time(normal) - std::chrono::hours(1);
  std::filesystem::last_write_time(normal, earlier);
  const auto marker = std::filesystem::last_write_time(normal);
  ASSERT_NO_THROW(run());
  EXPECT_EQ(std::filesystem::last_write_time(normal), marker);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
