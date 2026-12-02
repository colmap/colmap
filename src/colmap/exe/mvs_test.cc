// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/mvs.h"

#include "colmap/scene/reconstruction.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/ply.h"
#include "colmap/util/testing.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(MeshTexturer, ReportsEmptyAtlasBeforeCreatingOutput) {
  const auto workspace = CreateTestDir();
  const auto input = workspace / "empty.ply";
  const auto output = workspace / "output";
  CreateDirIfNotExists(workspace / "sparse");
  CreateDirIfNotExists(workspace / "images");

  Reconstruction reconstruction;
  reconstruction.AddCameraWithTrivialRig(
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 64, 64, 64));
  Image image;
  image.SetImageId(1);
  image.SetCameraId(1);
  image.SetName("image.png");
  reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  reconstruction.WriteBinary(workspace / "sparse");
  ASSERT_TRUE(Bitmap(64, 64, /*as_rgb=*/true)
                  .Write(workspace / "images" / "image.png"));
  WriteBinaryPlyMesh(input, PlyTexturedMesh{});

  std::vector<std::string> args = {"mesh_texturer",
                                   "--workspace_path",
                                   workspace.string(),
                                   "--input_path",
                                   input.string(),
                                   "--output_path",
                                   output.string()};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  EXPECT_THAT([&] { RunMeshTexturer(argv.size(), argv.data()); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("No texture atlas was generated")));
  EXPECT_FALSE(std::filesystem::exists(output));
}

}  // namespace
}  // namespace colmap
