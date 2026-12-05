// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/mvs.h"
#include "colmap/mvs/mat.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/ply.h"
#include "colmap/util/testing.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(StereoFuser, DefaultPlyCommandPreservesOutputAndReturningApi) {
  const auto path = CreateTestDir();
  for (const char* subdir :
       {"sparse", "images", "stereo/depth_maps", "stereo/normal_maps"}) {
    CreateDirIfNotExists(path / subdir, /*recursive=*/true);
  }

  const Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1.0, 1, 1);
  Reconstruction sparse;
  sparse.AddCameraWithTrivialRig(camera);
  Image image;
  image.SetImageId(1);
  image.SetName("image.png");
  image.SetCameraId(camera.camera_id);
  sparse.AddImageWithTrivialFrame(image, Rigid3d());
  sparse.Write(path / "sparse");

  Bitmap bitmap(1, 1, true);
  bitmap.Fill(BitmapColor<uint8_t>(31, 85, 127));
  ASSERT_TRUE(bitmap.Write(path / "images/image.png"));
  mvs::Mat<float> depth(1, 1, 1);
  depth.Fill(1.0f);
  depth.Write(path / "stereo/depth_maps/image.png.geometric.bin");
  mvs::Mat<float> normal(1, 1, 3);
  normal.Fill(0.0f);
  normal.Set(0, 0, 2, 1.0f);
  normal.Write(path / "stereo/normal_maps/image.png.geometric.bin");
  std::ofstream(path / "stereo/fusion.cfg") << "image.png\n";

  const auto ply_path = path / "cli.ply";
  std::string workspace = path.string();
  std::string output = ply_path.string();
  char command[] = "stereo_fusion";
  char workspace_flag[] = "--workspace_path";
  char output_flag[] = "--output_path";
  char workers[] = "--StereoFusion.num_threads=1";
  char min_pixels[] = "--StereoFusion.min_num_pixels=1";
  std::array argv = {command,
                     workspace_flag,
                     workspace.data(),
                     output_flag,
                     output.data(),
                     workers,
                     min_pixels};
  ASSERT_EQ(RunStereoFuser(argv.size(), argv.data()), EXIT_SUCCESS);
  ASSERT_EQ(ReadPly(ply_path).size(), 1);
  EXPECT_EQ(mvs::ReadPointsVisibility(path / "cli.ply.vis", 1),
            std::vector<std::vector<int>>{{0}});

  mvs::StereoFusionOptions options;
  options.num_threads = 1;
  options.min_num_pixels = 1;
  const Reconstruction dense = RunStereoFuserImpl(
      path / "api.ply", path, "COLMAP", "", "geometric", options, "PLY");
  EXPECT_EQ(dense.NumPoints3D(), 1);
  EXPECT_EQ(dense.NumRegImages(), 1);
}

}  // namespace
}  // namespace colmap
