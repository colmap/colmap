// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/workspace.h"

#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/testing.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

class WorkspaceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    temp_dir_ = CreateTestDir();
    CreateDirIfNotExists(temp_dir_ / "sparse");
    CreateDirIfNotExists(temp_dir_ / "images");
    CreateDirIfNotExists(temp_dir_ / "stereo");
    CreateDirIfNotExists(temp_dir_ / "stereo" / "depth_maps");
    CreateDirIfNotExists(temp_dir_ / "stereo" / "normal_maps");

    SyntheticDatasetOptions options;
    options.num_rigs = 1;
    options.num_cameras_per_rig = 1;
    options.num_frames_per_rig = 1;
    options.camera_width = 10;
    options.camera_height = 5;
    Reconstruction reconstruction;
    SynthesizeDataset(options, &reconstruction);
    reconstruction.Write(temp_dir_ / "sparse");

    image_name_ = reconstruction.Image(1).Name();

    Mat<float> depth_map(options.camera_width, options.camera_height, 1);
    depth_map.Fill(1.0f);
    depth_map.Write(temp_dir_ / "stereo" / "depth_maps" /
                    (image_name_ + ".geometric.bin"));

    Mat<float> normal_map(options.camera_width, options.camera_height, 3);
    normal_map.Fill(1.0f);
    normal_map.Write(temp_dir_ / "stereo" / "normal_maps" /
                     (image_name_ + ".geometric.bin"));

    Bitmap bitmap(options.camera_width, options.camera_height, true);
    bitmap.Fill(BitmapColor<uint8_t>(0, 0, 0));
    bitmap.Write(temp_dir_ / "images" / image_name_);
  }

  Workspace::Options GetOptions() {
    Workspace::Options options;
    options.workspace_path = temp_dir_;
    options.workspace_format = "COLMAP";
    options.input_type = "geometric";
    return options;
  }

  std::filesystem::path temp_dir_;
  std::string image_name_;
};

class ParameterizedWorkspaceTests
    : public WorkspaceTest,
      public ::testing::WithParamInterface<std::function<
          std::unique_ptr<Workspace>(const Workspace::Options&)>> {};

TEST_F(WorkspaceTest, ReleaseEagerInputsAllowsReload) {
  Workspace workspace(GetOptions());
  workspace.Load({image_name_});
  workspace.ReleaseEagerImageInputs(0);
  EXPECT_THROW(workspace.GetBitmap(0), std::invalid_argument);
  EXPECT_THROW(workspace.GetDepthMap(0), std::invalid_argument);
  EXPECT_THROW(workspace.GetNormalMap(0), std::invalid_argument);

  workspace.Load({image_name_});
  EXPECT_FALSE(workspace.GetBitmap(0).IsEmpty());
  EXPECT_GT(workspace.GetDepthMap(0).GetNumBytes(), 0);
  EXPECT_GT(workspace.GetNormalMap(0).GetNumBytes(), 0);
}

TEST_F(WorkspaceTest, CacheHandlesSurviveReplacement) {
  CachedWorkspace workspace(GetOptions());
  const auto bitmap = workspace.GetBitmapLease(0);
  const auto depth = workspace.GetDepthMapLease(0);
  const auto normal = workspace.GetNormalMapLease(0);
  EXPECT_EQ(bitmap.get(), &workspace.GetBitmap(0));
  EXPECT_EQ(depth.get(), &workspace.GetDepthMap(0));
  EXPECT_EQ(normal.get(), &workspace.GetNormalMap(0));

  workspace.ClearCache();
  EXPECT_NE(bitmap.get(), &workspace.GetBitmap(0));
  EXPECT_NE(depth.get(), &workspace.GetDepthMap(0));
  EXPECT_NE(normal.get(), &workspace.GetNormalMap(0));
  EXPECT_EQ(bitmap->Width(), 10);
  EXPECT_FLOAT_EQ(depth->Get(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(normal->Get(0, 0, 0), 1.0f);
}

TEST_P(ParameterizedWorkspaceTests, GetData) {
  auto workspace = GetParam()(GetOptions());
  const auto& model = workspace->GetModel();
  EXPECT_EQ(model.images.size(), 1);
  workspace->Load({image_name_});
  EXPECT_TRUE(workspace->HasBitmap(0));
  EXPECT_THAT(workspace->GetBitmapPath(0).string(),
              testing::HasSubstr(image_name_));
  EXPECT_FALSE(workspace->GetBitmap(0).IsEmpty());
  EXPECT_TRUE(workspace->HasDepthMap(0));
  EXPECT_THAT(workspace->GetDepthMapPath(0).string(),
              testing::HasSubstr(image_name_));
  EXPECT_GT(workspace->GetDepthMap(0).GetNumBytes(), 0);
  EXPECT_TRUE(workspace->HasNormalMap(0));
  EXPECT_THAT(workspace->GetNormalMapPath(0).string(),
              testing::HasSubstr(image_name_));
  EXPECT_GT(workspace->GetNormalMap(0).GetNumBytes(), 0);
}

TEST_P(ParameterizedWorkspaceTests, MaxImageSize) {
  Workspace::Options options = GetOptions();
  options.max_image_size = 4;
  auto workspace = GetParam()(options);
  workspace->Load({image_name_});
  ASSERT_EQ(workspace->GetModel().images.size(), 1);
  EXPECT_EQ(workspace->GetModel().images[0].GetWidth(), 4);
  EXPECT_EQ(workspace->GetModel().images[0].GetHeight(), 2);
  EXPECT_EQ(workspace->GetBitmap(0).Width(), 4);
  EXPECT_EQ(workspace->GetBitmap(0).Height(), 2);
  EXPECT_EQ(workspace->GetDepthMap(0).GetWidth(), 4);
  EXPECT_EQ(workspace->GetDepthMap(0).GetHeight(), 2);
  EXPECT_EQ(workspace->GetNormalMap(0).GetWidth(), 4);
  EXPECT_EQ(workspace->GetNormalMap(0).GetHeight(), 2);
}

TEST_P(ParameterizedWorkspaceTests, Load) {
  auto workspace = GetParam()(GetOptions());
  workspace->Load({image_name_});
}

TEST_P(ParameterizedWorkspaceTests, FailedLoadIsNotCached) {
  auto workspace = GetParam()(GetOptions());
  const auto check_failed_load = [&](const std::filesystem::path& path,
                                     auto read) {
    const auto backup = AddFileExtension(path, ".bak");
    std::filesystem::rename(path, backup);
    std::ofstream(path, std::ios::binary) << "invalid";
    EXPECT_THAT(
        [&] {
          workspace->Load({image_name_});
          read();
        },
        testing::ThrowsMessage<std::exception>(
            testing::HasSubstr(path.filename().string())));
    std::filesystem::remove(path);
    std::filesystem::rename(backup, path);
    workspace->Load({image_name_});
    EXPECT_TRUE(read());
  };
  check_failed_load(workspace->GetBitmapPath(0),
                    [&] { return workspace->GetBitmap(0).Width() == 10; });
  check_failed_load(workspace->GetDepthMapPath(0),
                    [&] { return workspace->GetDepthMap(0).GetWidth() == 10; });
  check_failed_load(workspace->GetNormalMapPath(0), [&] {
    return workspace->GetNormalMap(0).GetWidth() == 10;
  });
}

INSTANTIATE_TEST_SUITE_P(WorkspaceTests,
                         ParameterizedWorkspaceTests,
                         ::testing::Values(
                             [](const Workspace::Options& options) {
                               return std::make_unique<Workspace>(options);
                             },
                             [](const Workspace::Options& options) {
                               return std::make_unique<CachedWorkspace>(
                                   options);
                             }));

TEST(Workspace, ImportPMVSClusterVisibility) {
  const auto path = CreateTestDir();
  CreateDirIfNotExists(path / "visualize");
  CreateDirIfNotExists(path / "txt");
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(Bitmap(32, 24, true)
                    .Write(path / "visualize" / StringPrintf("%08d.jpg", i)));
    std::ofstream projection(path / "txt" / StringPrintf("%08d.txt", i));
    projection << "CONTOUR\n32 0 16 " << -32 * i << "\n0 32 12 0\n0 0 1 0\n";
  }
  std::ofstream(path / "vis.dat") << "VISDATA\n2\n0 1 1\n1 1 0\n";
  std::ofstream(path / "option-cluster") << "timages 1 1\n";
  Workspace::Options options;
  options.workspace_path = path;
  options.workspace_format = "PMVS";
  Workspace workspace(options);
  ImportPMVSWorkspace(workspace, "option-cluster");
  const auto config = ReadTextFileLines(path / "stereo" / "patch-match.cfg");
  ASSERT_EQ(config.size(), 2);
  EXPECT_EQ(config[0], "00000001.jpg");
  EXPECT_THAT(CSVToVector<std::string>(config[1]),
              testing::ElementsAre("00000000.jpg"));
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
