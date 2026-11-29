// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"
#include "colmap/mvs/workspace.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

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

}  // namespace
}  // namespace mvs
}  // namespace colmap
