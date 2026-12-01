// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/mvs.h"
#include "colmap/mvs/mat.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/ply.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(StereoFuser, DefaultPlyCommandPreservesOutputAndReturningApi) {
  constexpr int kWidth = 4;
  constexpr int kHeight = 3;
  constexpr int kNumPixels = kWidth * kHeight;
  const auto path = CreateTestDir();
  for (const char* subdir :
       {"sparse", "images", "stereo/depth_maps", "stereo/normal_maps"}) {
    CreateDirIfNotExists(path / subdir, /*recursive=*/true);
  }

  Camera camera;
  camera.camera_id = 1;
  camera.model_id = CameraModelId::kPinhole;
  camera.width = kWidth;
  camera.height = kHeight;
  camera.params = {1.0, 1.0, 0.5, 0.5};
  Reconstruction sparse;
  sparse.AddCameraWithTrivialRig(camera);
  Image image;
  image.SetImageId(1);
  image.SetName("image.png");
  image.SetCameraId(camera.camera_id);
  sparse.AddImageWithTrivialFrame(image, Rigid3d());
  sparse.Write(path / "sparse");

  Bitmap bitmap(kWidth, kHeight, true);
  bitmap.Fill(BitmapColor<uint8_t>(31, 85, 127));
  ASSERT_TRUE(bitmap.Write(path / "images/image.png"));
  mvs::Mat<float> depth(kWidth, kHeight, 1);
  depth.Fill(1.0f);
  depth.Write(path / "stereo/depth_maps/image.png.geometric.bin");
  mvs::Mat<float> normal(kWidth, kHeight, 3);
  normal.Fill(0.0f);
  std::fill_n(normal.GetPtr() + 2 * kNumPixels, kNumPixels, 1.0f);
  normal.Write(path / "stereo/normal_maps/image.png.geometric.bin");
  std::ofstream(path / "stereo/fusion.cfg") << "image.png\n";

  const auto ply_path = path / "cli.ply";
  std::vector<std::string> args = {"stereo_fusion",
                                   "--workspace_path",
                                   path.string(),
                                   "--output_path",
                                   ply_path.string(),
                                   "--StereoFusion.num_threads",
                                   "1",
                                   "--StereoFusion.min_num_pixels",
                                   "1",
                                   "--StereoFusion.use_cache",
                                   "0"};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  ASSERT_EQ(RunStereoFuser(argv.size(), argv.data()), EXIT_SUCCESS);
  ASSERT_EQ(ReadPly(ply_path).size(), kNumPixels);
  EXPECT_EQ(mvs::ReadPointsVisibility(path / "cli.ply.vis", kNumPixels),
            std::vector<std::vector<int>>(kNumPixels, {0}));

  mvs::StereoFusionOptions options;
  options.num_threads = 1;
  options.min_num_pixels = 1;
  options.use_cache = false;
  const Reconstruction dense = RunStereoFuserImpl(
      path / "api.ply", path, "COLMAP", "", "geometric", options, "PLY");
  EXPECT_EQ(dense.NumPoints3D(), kNumPixels);
  EXPECT_EQ(dense.NumRegImages(), 1);
}

}  // namespace
}  // namespace colmap
