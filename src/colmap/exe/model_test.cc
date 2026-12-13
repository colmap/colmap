// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/exe/image.h"
#include "colmap/exe/sfm.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

int RunCommand(int (*fn)(int, char**), std::vector<std::string> args) {
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  return fn(argv.size(), argv.data());
}

TEST(ExePathValidation, FailsBeforeReadingInput) {
  const auto test_path = CreateTestDir();
  const auto empty_dir = test_path / "empty";
  const auto out_dir = test_path / "out";
  const auto missing_dir = test_path / "missing";
  const auto dummy_ply = test_path / "empty.ply";
  CreateDirIfNotExists(empty_dir);
  CreateDirIfNotExists(out_dir);
  std::ofstream(dummy_ply).close();

  const std::string img = test_path.string();
  const std::string in = empty_dir.string();
  const std::string out = out_dir.string();
  const std::string miss = missing_dir.string();
  const std::string ply = dummy_ply.string();
  const std::string miss_ply = (missing_dir / "out.ply").string();
  const std::string miss_tf = (test_path / "missing_tf.txt").string();

  auto check_io = [&](const char* name,
                      int (*fn)(int, char**),
                      const std::vector<std::string>& extra) {
    for (const auto& [src, dst] :
         std::vector<std::pair<std::string, std::string>>{{in, miss},
                                                          {miss, out}}) {
      SCOPED_TRACE(std::string(name) + " (" + src + " -> " + dst + ")");
      std::vector<std::string> args = {
          name, "--input_path", src, "--output_path", dst};
      args.insert(args.end(), extra.begin(), extra.end());
      EXPECT_EQ(RunCommand(fn, args), EXIT_FAILURE);
    }
  };

  check_io("model_orientation_aligner",
           RunModelOrientationAligner,
           {"--image_path", img, "--method", "IMAGE-ORIENTATION"});
  check_io("model_aligner", RunModelAligner, {"--alignment_type", "plane"});
  check_io("model_converter/BIN", RunModelConverter, {"--output_type", "BIN"});
  check_io("model_converter/TXT", RunModelConverter, {"--output_type", "TXT"});
  check_io("model_converter/CAM", RunModelConverter, {"--output_type", "CAM"});
  check_io("color_extractor", RunColorExtractor, {"--image_path", img});
  check_io("point_filtering", RunPointFiltering, {});
  check_io("image_deleter", RunImageDeleter, {});
  check_io("image_filterer", RunImageFilterer, {});

  for (const auto& [in1, in2, dst] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {in, in, miss}, {miss, in, out}, {in, miss, out}}) {
    EXPECT_EQ(RunCommand(RunModelMerger,
                         {"model_merger",
                          "--input_path1",
                          in1,
                          "--input_path2",
                          in2,
                          "--output_path",
                          dst}),
              EXIT_FAILURE);
  }

  for (const auto& [src, dst] :
       std::vector<std::pair<std::string, std::string>>{
           {in, miss}, {miss_ply, ply}, {ply, miss_ply}, {ply, out}}) {
    EXPECT_EQ(RunCommand(RunModelTransformer,
                         {"model_transformer",
                          "--input_path",
                          src,
                          "--output_path",
                          dst,
                          "--transform_path",
                          miss_tf}),
              EXIT_FAILURE);
  }
}

TEST(ModelCommands, NominalOrientationAlignerAndPlyConverter) {
  const auto test_path = CreateTestDir();
  const auto input_path = test_path / "input";
  const auto output_path = test_path / "output";
  CreateDirIfNotExists(input_path);
  CreateDirIfNotExists(output_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 20;
  SynthesizeDataset(synthetic_options, &reconstruction);
  reconstruction.Write(input_path);

  EXPECT_EQ(RunCommand(RunModelOrientationAligner,
                       {"model_orientation_aligner",
                        "--image_path",
                        test_path.string(),
                        "--input_path",
                        input_path.string(),
                        "--output_path",
                        output_path.string(),
                        "--method",
                        "IMAGE-ORIENTATION"}),
            EXIT_SUCCESS);
  Reconstruction aligned;
  aligned.Read(output_path);
  EXPECT_EQ(aligned.NumRegImages(), reconstruction.NumRegImages());

  const auto ply_output_path = test_path / "model.ply";
  EXPECT_EQ(RunCommand(RunModelConverter,
                       {"model_converter",
                        "--input_path",
                        input_path.string(),
                        "--output_path",
                        ply_output_path.string(),
                        "--output_type",
                        "PLY"}),
            EXIT_SUCCESS);
  EXPECT_TRUE(ExistsFile(ply_output_path));
}

}  // namespace
}  // namespace colmap
