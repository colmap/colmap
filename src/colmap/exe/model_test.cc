// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/scene/reconstruction.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

int RunConverter(const std::filesystem::path& input_path,
                 const std::filesystem::path& output_path,
                 const std::string& output_type) {
  std::vector<std::string> args = {
      "model_converter",
      "--input_path",
      input_path.string(),
      "--output_path",
      output_path.string(),
      "--output_type",
      output_type,
  };
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  return RunModelConverter(static_cast<int>(argv.size()), argv.data());
}

TEST(ModelConverter, RoundtripProto) {
  const auto test_dir = CreateTestDir();
  const auto bin_dir = test_dir / "bin";
  const auto proto_dir = test_dir / "proto";
  const auto txt_dir = test_dir / "txt";
  CreateDirIfNotExists(bin_dir);
  CreateDirIfNotExists(proto_dir);
  CreateDirIfNotExists(txt_dir);

  Reconstruction orig;
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 2;
  options.num_frames_per_rig = 3;
  options.num_points3D = 25;
  SynthesizeDataset(options, &orig);
  orig.WriteBinary(bin_dir);

  ASSERT_EQ(RunConverter(bin_dir, proto_dir, "PROTO"), EXIT_SUCCESS);
  EXPECT_TRUE(ExistsFile(proto_dir / "reconstruction.pb"));
  EXPECT_TRUE(ExistsFile(proto_dir / "images.pb"));
  EXPECT_TRUE(ExistsFile(proto_dir / "points3D.pb"));

  ASSERT_EQ(RunConverter(proto_dir, txt_dir, "TXT"), EXIT_SUCCESS);
  Reconstruction loaded;
  loaded.ReadText(txt_dir);
  EXPECT_THAT(loaded, ReconstructionEq(orig));
}

}  // namespace
}  // namespace colmap
