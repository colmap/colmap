// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/model.h"

#include "colmap/scene/reconstruction.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <cstdlib>
#include <string>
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

TEST(ModelOrientationAligner, MissingPathsFailBeforeReadingInput) {
  const auto test_path = CreateTestDir();
  const auto empty_input_path = test_path / "empty_input";
  const auto existing_output_path = test_path / "existing_output";
  const auto missing_path = test_path / "missing";
  CreateDirIfNotExists(empty_input_path);
  CreateDirIfNotExists(existing_output_path);

  EXPECT_EQ(RunCommand(RunModelOrientationAligner,
                       {
                           "model_orientation_aligner",
                           "--image_path",
                           test_path.string(),
                           "--input_path",
                           empty_input_path.string(),
                           "--output_path",
                           missing_path.string(),
                           "--method",
                           "IMAGE-ORIENTATION",
                       }),
            EXIT_FAILURE);

  EXPECT_EQ(RunCommand(RunModelOrientationAligner,
                       {
                           "model_orientation_aligner",
                           "--image_path",
                           test_path.string(),
                           "--input_path",
                           missing_path.string(),
                           "--output_path",
                           existing_output_path.string(),
                           "--method",
                           "IMAGE-ORIENTATION",
                       }),
            EXIT_FAILURE);
}

TEST(ModelOrientationAligner, NominalImageOrientation) {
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
                       {
                           "model_orientation_aligner",
                           "--image_path",
                           test_path.string(),
                           "--input_path",
                           input_path.string(),
                           "--output_path",
                           output_path.string(),
                           "--method",
                           "IMAGE-ORIENTATION",
                       }),
            EXIT_SUCCESS);

  Reconstruction aligned;
  aligned.Read(output_path);
  EXPECT_EQ(aligned.NumRegImages(), reconstruction.NumRegImages());
}

TEST(ModelAligner, MissingPathsFailBeforeReadingInput) {
  const auto test_path = CreateTestDir();
  const auto empty_input_path = test_path / "empty_input";
  const auto existing_output_path = test_path / "existing_output";
  const auto missing_path = test_path / "missing";
  CreateDirIfNotExists(empty_input_path);
  CreateDirIfNotExists(existing_output_path);

  EXPECT_EQ(RunCommand(RunModelAligner,
                       {
                           "model_aligner",
                           "--input_path",
                           empty_input_path.string(),
                           "--output_path",
                           missing_path.string(),
                           "--alignment_type",
                           "plane",
                       }),
            EXIT_FAILURE);

  EXPECT_EQ(RunCommand(RunModelAligner,
                       {
                           "model_aligner",
                           "--input_path",
                           missing_path.string(),
                           "--output_path",
                           existing_output_path.string(),
                           "--alignment_type",
                           "plane",
                       }),
            EXIT_FAILURE);
}

TEST(ModelConverter, MissingPathsFailBeforeReadingInput) {
  const auto test_path = CreateTestDir();
  const auto empty_input_path = test_path / "empty_input";
  const auto existing_output_path = test_path / "existing_output";
  const auto missing_path = test_path / "missing";
  CreateDirIfNotExists(empty_input_path);
  CreateDirIfNotExists(existing_output_path);

  for (const std::string& output_type : {"BIN", "TXT"}) {
    EXPECT_EQ(RunCommand(RunModelConverter,
                         {
                             "model_converter",
                             "--input_path",
                             empty_input_path.string(),
                             "--output_path",
                             missing_path.string(),
                             "--output_type",
                             output_type,
                         }),
              EXIT_FAILURE);
  }

  EXPECT_EQ(RunCommand(RunModelConverter,
                       {
                           "model_converter",
                           "--input_path",
                           missing_path.string(),
                           "--output_path",
                           existing_output_path.string(),
                           "--output_type",
                           "BIN",
                       }),
            EXIT_FAILURE);

  const auto valid_input_path = test_path / "valid_input";
  CreateDirIfNotExists(valid_input_path);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 2;
  synthetic_options.num_points3D = 10;
  SynthesizeDataset(synthetic_options, &reconstruction);
  reconstruction.Write(valid_input_path);

  const auto ply_output_path = test_path / "model.ply";
  EXPECT_EQ(RunCommand(RunModelConverter,
                       {
                           "model_converter",
                           "--input_path",
                           valid_input_path.string(),
                           "--output_path",
                           ply_output_path.string(),
                           "--output_type",
                           "PLY",
                       }),
            EXIT_SUCCESS);
  EXPECT_TRUE(ExistsFile(ply_output_path));
}

TEST(ModelMerger, MissingPathsFailBeforeReadingInput) {
  const auto test_path = CreateTestDir();
  const auto empty_input1 = test_path / "empty_input1";
  const auto empty_input2 = test_path / "empty_input2";
  const auto existing_output = test_path / "existing_output";
  const auto missing_path = test_path / "missing";
  CreateDirIfNotExists(empty_input1);
  CreateDirIfNotExists(empty_input2);
  CreateDirIfNotExists(existing_output);

  EXPECT_EQ(RunCommand(RunModelMerger,
                       {
                           "model_merger",
                           "--input_path1",
                           empty_input1.string(),
                           "--input_path2",
                           empty_input2.string(),
                           "--output_path",
                           missing_path.string(),
                       }),
            EXIT_FAILURE);

  EXPECT_EQ(RunCommand(RunModelMerger,
                       {
                           "model_merger",
                           "--input_path1",
                           missing_path.string(),
                           "--input_path2",
                           empty_input2.string(),
                           "--output_path",
                           existing_output.string(),
                       }),
            EXIT_FAILURE);

  EXPECT_EQ(RunCommand(RunModelMerger,
                       {
                           "model_merger",
                           "--input_path1",
                           empty_input1.string(),
                           "--input_path2",
                           missing_path.string(),
                           "--output_path",
                           existing_output.string(),
                       }),
            EXIT_FAILURE);
}

TEST(ModelTransformer, MissingOutputDirFailsForSparseInput) {
  const auto test_path = CreateTestDir();
  const auto empty_input_path = test_path / "empty_input";
  const auto missing_path = test_path / "missing";
  CreateDirIfNotExists(empty_input_path);

  EXPECT_EQ(RunCommand(RunModelTransformer,
                       {
                           "model_transformer",
                           "--input_path",
                           empty_input_path.string(),
                           "--output_path",
                           missing_path.string(),
                           "--transform_path",
                           (test_path / "missing_transform.txt").string(),
                       }),
            EXIT_FAILURE);
}

}  // namespace
}  // namespace colmap
