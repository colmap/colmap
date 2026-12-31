// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/option_manager.h"

#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/image_reader.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/feature/flexglue.h"
#include "colmap/feature/sift.h"
#include "colmap/mvs/patch_match_options.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <fstream>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(OptionManager, Reset) {
  OptionManager options;
  *options.database_path = "/test/path";
  *options.image_path = "/test/images";
  options.AddDatabaseOptions();
  options.AddImageOptions();
  EXPECT_EQ(*options.database_path, "/test/path");
  EXPECT_EQ(*options.image_path, "/test/images");

  options.Reset();

  EXPECT_EQ(*options.database_path, "");
  EXPECT_EQ(*options.image_path, "");
}

TEST(OptionManager, ResetOptions) {
  OptionManager options;
  *options.database_path = "/test/path";
  *options.image_path = "/test/images";
  const int original_num_threads = options.feature_extraction->num_threads;
  options.feature_extraction->num_threads = original_num_threads + 42;

  options.ResetOptions(/*reset_paths=*/true);
  EXPECT_EQ(*options.database_path, "");
  EXPECT_EQ(*options.image_path, "");
  EXPECT_EQ(options.feature_extraction->num_threads, original_num_threads);

  *options.database_path = "/test/path";
  *options.image_path = "/test/images";
  options.feature_extraction->num_threads = original_num_threads + 42;
  options.ResetOptions(/*reset_paths=*/false);
  EXPECT_EQ(*options.database_path, "/test/path");
  EXPECT_EQ(*options.image_path, "/test/images");
  EXPECT_EQ(options.feature_extraction->num_threads, original_num_threads);
}

TEST(OptionManager, AddOptionsIdempotent) {
  OptionManager options;

  // Adding options multiple times should not cause issues
  options.AddLogOptions();
  options.AddLogOptions();

  options.AddRandomOptions();
  options.AddRandomOptions();

  options.AddFeatureExtractionOptions();
  options.AddFeatureExtractionOptions();

  options.AddFeatureMatchingOptions();
  options.AddFeatureMatchingOptions();

  options.AddMapperOptions();
  options.AddMapperOptions();

  // If idempotency is not maintained, the above would cause errors
  SUCCEED();
}

TEST(OptionManager, AddAllOptions) {
  OptionManager options;
  options.AddAllOptions();

  // Verify that at least some key options are initialized
  EXPECT_NE(options.image_reader, nullptr);
  EXPECT_NE(options.feature_extraction, nullptr);
  EXPECT_NE(options.feature_matching, nullptr);
  EXPECT_NE(options.bundle_adjustment, nullptr);
  EXPECT_NE(options.mapper, nullptr);
#if defined(COLMAP_MVS_ENABLED)
  EXPECT_NE(options.patch_match_stereo, nullptr);
#endif
}

TEST(OptionManager, WriteAndRead) {
  const auto test_dir = CreateTestDir();
  const auto config_path = test_dir / "config.ini";

  // Create necessary directories
  CreateDirIfNotExists(test_dir / "images");

  // Create and configure an OptionManager
  OptionManager options_write;
  options_write.AddDatabaseOptions();
  options_write.AddImageOptions();
  options_write.AddFeatureExtractionOptions();
  options_write.AddMapperOptions();
  options_write.AddGlobalMapperOptions();

  *options_write.database_path = test_dir / "database.db";
  *options_write.image_path = test_dir / "images";
  options_write.feature_extraction->max_image_size = 2048;
  options_write.feature_extraction->sift->max_num_features = 4096;
  options_write.mapper->min_num_matches = 20;

  // Write to file
  options_write.Write(config_path);
  EXPECT_TRUE(ExistsFile(config_path));

  // Read from file
  OptionManager options_read;
  options_read.AddDatabaseOptions();
  options_read.AddImageOptions();
  options_read.AddFeatureExtractionOptions();
  options_read.AddMapperOptions();
  options_read.AddGlobalMapperOptions();

  EXPECT_TRUE(options_read.Read(config_path));

  // Verify that values were read correctly
  EXPECT_EQ(*options_read.database_path, *options_write.database_path);
  EXPECT_EQ(*options_read.image_path, *options_write.image_path);
  EXPECT_EQ(options_read.feature_extraction->max_image_size,
            options_write.feature_extraction->max_image_size);
  EXPECT_EQ(options_read.feature_extraction->sift->max_num_features,
            options_write.feature_extraction->sift->max_num_features);
  EXPECT_EQ(options_read.mapper->min_num_matches,
            options_write.mapper->min_num_matches);
}

TEST(OptionManager, MapperSolverThresholds) {
  OptionManager options;
  options.AddMapperOptions();
  std::vector<std::string> args = {
      "colmap",
      "--Mapper.ba_min_num_images_gpu_solver=7",
      "--Mapper.ba_max_num_images_direct_dense_cpu_solver=11",
      "--Mapper.ba_max_num_images_direct_sparse_cpu_solver=101",
      "--Mapper.ba_max_num_images_direct_dense_gpu_solver=23",
      "--Mapper.ba_max_num_images_direct_sparse_gpu_solver=1001"};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  ASSERT_TRUE(options.Parse(argv.size(), argv.data()));
  EXPECT_EQ(options.mapper->ba_min_num_images_gpu_solver, 7);
  EXPECT_EQ(options.mapper->ba_max_num_images_direct_dense_cpu_solver, 11);
  EXPECT_EQ(options.mapper->ba_max_num_images_direct_sparse_cpu_solver, 101);
  EXPECT_EQ(options.mapper->ba_max_num_images_direct_dense_gpu_solver, 23);
  EXPECT_EQ(options.mapper->ba_max_num_images_direct_sparse_gpu_solver, 1001);

  const auto config_path = CreateTestDir() / "mapper.ini";
  options.Write(config_path);
  OptionManager options_read;
  options_read.AddMapperOptions();
  ASSERT_TRUE(options_read.Read(config_path));
  EXPECT_EQ(options_read.mapper->ba_min_num_images_gpu_solver, 7);
  EXPECT_EQ(options_read.mapper->ba_max_num_images_direct_dense_cpu_solver, 11);
  EXPECT_EQ(options_read.mapper->ba_max_num_images_direct_sparse_cpu_solver,
            101);
  EXPECT_EQ(options_read.mapper->ba_max_num_images_direct_dense_gpu_solver, 23);
  EXPECT_EQ(options_read.mapper->ba_max_num_images_direct_sparse_gpu_solver,
            1001);
}

TEST(OptionManager, ReRead) {
  const auto test_dir = CreateTestDir();
  const auto config_path = test_dir / "config.ini";

  // Create necessary directories
  CreateDirIfNotExists(test_dir / "images");

  // Create and write initial config
  OptionManager options_write;
  options_write.AddAllOptions();
  *options_write.database_path = test_dir / "database.db";
  *options_write.image_path = test_dir / "images";
  options_write.feature_extraction->max_image_size = 2048;
  options_write.Write(config_path);

  // Read with ReRead
  OptionManager options_read;
  EXPECT_TRUE(options_read.ReRead(config_path));

  // Verify values
  EXPECT_EQ(*options_read.database_path, *options_write.database_path);
  EXPECT_EQ(*options_read.image_path, *options_write.image_path);
  EXPECT_EQ(options_read.feature_extraction->max_image_size, 2048);
}

#ifdef COLMAP_ONNX_ENABLED
TEST(OptionManager, ReadDefaultsFlexGlueImagePath) {
  const auto test_dir = CreateTestDir();
  const auto config_path = test_dir / "config.ini";
  CreateDirIfNotExists(test_dir / "images");

  // A project file that selects FlexGlue with only the global image path.
  {
    std::ofstream file(config_path);
    file << "database_path=" << (test_dir / "database.db").string() << "\n"
         << "image_path=" << (test_dir / "images").string() << "\n"
         << "[FeatureMatching]\n"
         << "type=FLEXGLUE\n";
  }

  OptionManager options_read;
  options_read.AddAllOptions();
  ASSERT_TRUE(options_read.Read(config_path));
  EXPECT_EQ(options_read.feature_matching->type, FeatureMatcherType::FLEXGLUE);
  EXPECT_EQ(options_read.feature_matching->flexglue->image_path,
            (test_dir / "images").string());
}
#endif

TEST(OptionManager, ReadNonExistentFile) {
  OptionManager options;
  options.AddAllOptions();

  EXPECT_FALSE(options.Read("/path/that/does/not/exist.ini"));
}

TEST(OptionManager, Check) {
  const auto test_dir = CreateTestDir();

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();

  // Should fail with non-existent paths
  *options.database_path = test_dir / "database.db";
  *options.image_path = "/path/that/does/not/exist";
  EXPECT_FALSE(options.Check());

  // Should succeed with valid paths
  CreateDirIfNotExists(test_dir / "images");
  *options.image_path = test_dir / "images";
  EXPECT_TRUE(options.Check());
}

TEST(OptionManager, CheckDatabaseParentDir) {
  const auto test_dir = CreateTestDir();

  OptionManager options;
  options.AddDatabaseOptions();

  // Should succeed when database parent dir exists
  *options.database_path = test_dir / "database.db";
  EXPECT_TRUE(options.Check());

  // Should fail when database path is a directory
  CreateDirIfNotExists(test_dir / "bad_database");
  *options.database_path = test_dir / "bad_database";
  EXPECT_FALSE(options.Check());
}

TEST(OptionManager, ParseWithOptions) {
  const auto test_dir = CreateTestDir();
  CreateDirIfNotExists(test_dir / "images");

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddFeatureExtractionOptions();

  const auto database_path = test_dir / "database.db";
  const auto image_path = test_dir / "images";

  // Create argv with additional options
  const std::vector<std::string> args = {
      "colmap",
      "--database_path",
      database_path.string(),
      "--image_path",
      image_path.string(),
      "--FeatureExtraction.max_image_size",
      "1024",
      "--SiftExtraction.max_num_features",
      "2048",
  };

  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }

  EXPECT_TRUE(options.Parse(argv.size(), argv.data()));

  // Verify parsed values
  EXPECT_EQ(*options.database_path, database_path);
  EXPECT_EQ(*options.image_path, image_path);
  EXPECT_EQ(options.feature_extraction->max_image_size, 1024);
  EXPECT_EQ(options.feature_extraction->sift->max_num_features, 2048);
}

TEST(OptionManager, ParseWithProjectPath) {
  const auto test_dir = CreateTestDir();
  const auto config_path = test_dir / "config.ini";
  CreateDirIfNotExists(test_dir / "images");

  // Create and write a config file
  OptionManager options_write;
  options_write.AddDatabaseOptions();
  options_write.AddImageOptions();
  options_write.AddFeatureExtractionOptions();

  *options_write.database_path = test_dir / "database.db";
  *options_write.image_path = test_dir / "images";
  options_write.feature_extraction->max_image_size = 3000;
  options_write.Write(config_path);

  // Parse using project_path
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddFeatureExtractionOptions();

  const std::vector<std::string> args = {
      "colmap",
      "--project_path",
      config_path.string(),
  };

  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }

  EXPECT_TRUE(options.Parse(argv.size(), argv.data()));

  // Verify values were loaded from config file
  EXPECT_EQ(*options.database_path, *options_write.database_path);
  EXPECT_EQ(*options.image_path, *options_write.image_path);
  EXPECT_EQ(options.feature_extraction->max_image_size, 3000);
}

TEST(OptionManager, ParseEmptyArguments) {
  OptionManager options;

  const std::vector<std::string> args = {"colmap"};
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }

  // Should succeed with no required options
  EXPECT_TRUE(options.Parse(argv.size(), argv.data()));
}

TEST(OptionManager, ParseUnknownArgumentsFails) {
  const auto test_dir = CreateTestDir();

  OptionManager options;
  options.AddDatabaseOptions();

  const auto database_path = test_dir / "database.db";

  // Create argv with an unknown option
  const std::vector<std::string> args = {
      "colmap",
      "--database_path",
      database_path.string(),
      "--unknown_option",
      "value",
  };

  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }

  // Should return false when encountering unknown option
  EXPECT_FALSE(options.Parse(argv.size(), argv.data()));
}

TEST(OptionManager, WriteAfterResetOptions) {
  const auto test_dir = CreateTestDir();
  const auto config_path = test_dir / "config.ini";

  OptionManager options;
  options.AddAllOptions();
  *options.database_path = test_dir / "database.db";
  CreateDirIfNotExists(test_dir / "images");
  *options.image_path = test_dir / "images";

  // ResetOptions reassigns option structs, which reallocates sub-objects
  // (e.g., feature_matching->sift, bundle_adjustment->ceres). This must not
  // invalidate the raw pointers registered by AddAllOptions, otherwise
  // Write() will dereference dangling pointers.
  options.ResetOptions(/*reset_paths=*/false);

  EXPECT_NO_THROW(options.Write(config_path));
  EXPECT_TRUE(ExistsFile(config_path));
}

TEST(OptionManager, ImageReaderCameraModeAndLegacyAliases) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  auto parse_args = [&](OptionManager& options,
                        const std::vector<std::string>& extra_args) {
    options.AddDatabaseOptions();
    options.AddImageOptions();
    options.AddFeatureExtractionOptions();
    std::vector<std::string> args = {
        "colmap",
        "--database_path",
        database_path.string(),
        "--image_path",
        image_path.string(),
    };
    args.insert(args.end(), extra_args.begin(), extra_args.end());
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& arg : args) {
      argv.push_back(const_cast<char*>(arg.c_str()));
    }
    return options.Parse(argv.size(), argv.data());
  };

  // Canonical enum option.
  {
    OptionManager options;
    ASSERT_TRUE(parse_args(
        options, {"--ImageReader.camera_mode", "PER_FOLDER_AND_RESOLUTION"}));
    EXPECT_EQ(options.image_reader->camera_mode,
              CameraMode::PER_FOLDER_AND_RESOLUTION);
  }

  // Deprecated CLI flags map to CameraMode.
  for (const auto& [flag, expected_mode] :
       std::vector<std::pair<std::string, CameraMode>>{
           {"--ImageReader.single_camera", CameraMode::SINGLE},
           {"--ImageReader.single_camera_per_folder", CameraMode::PER_FOLDER},
           {"--ImageReader.single_camera_per_image", CameraMode::PER_IMAGE},
       }) {
    SCOPED_TRACE(flag);
    OptionManager options;
    ASSERT_TRUE(parse_args(options, {flag, "1"}));
    EXPECT_EQ(options.image_reader->camera_mode, expected_mode);
  }

  // Conflicting deprecated flags or conflicting camera_mode fail.
  {
    OptionManager options;
    EXPECT_FALSE(parse_args(options,
                            {"--ImageReader.single_camera",
                             "1",
                             "--ImageReader.single_camera_per_folder",
                             "1"}));
  }
  {
    OptionManager options;
    EXPECT_FALSE(parse_args(options,
                            {"--ImageReader.camera_mode",
                             "PER_RESOLUTION",
                             "--ImageReader.single_camera",
                             "1"}));
  }
  {
    OptionManager options;
    EXPECT_FALSE(parse_args(options,
                            {"--ImageReader.camera_mode",
                             "AUTO",
                             "--ImageReader.single_camera",
                             "1"}));
  }

  // Reset() clears failed legacy state for subsequent unrelated parses.
  {
    OptionManager options;
    EXPECT_FALSE(parse_args(options,
                            {"--ImageReader.single_camera",
                             "1",
                             "--ImageReader.single_camera_per_folder",
                             "1"}));
    options.Reset(/*reset_logging=*/false);
    options.AddDatabaseOptions();
    std::vector<std::string> db_args = {
        "colmap", "--database_path", database_path.string()};
    std::vector<char*> argv;
    argv.reserve(db_args.size());
    for (auto& arg : db_args) {
      argv.push_back(const_cast<char*>(arg.c_str()));
    }
    EXPECT_TRUE(options.Parse(argv.size(), argv.data()));
  }

  // Legacy .ini file maps on Read() and Write() emits only camera_mode.
  const auto legacy_ini = test_dir / "legacy.ini";
  {
    std::ofstream file(legacy_ini);
    file << "database_path=" << database_path.string() << "\n"
         << "image_path=" << image_path.string() << "\n"
         << "[ImageReader]\n"
         << "single_camera_per_folder=true\n";
  }
  OptionManager options_read;
  options_read.AddDatabaseOptions();
  options_read.AddImageOptions();
  options_read.AddFeatureExtractionOptions();
  ASSERT_TRUE(options_read.Read(legacy_ini));
  EXPECT_EQ(options_read.image_reader->camera_mode, CameraMode::PER_FOLDER);

  const auto saved_ini = test_dir / "saved.ini";
  options_read.Write(saved_ini);
  std::ifstream saved_file(saved_ini);
  const std::string saved_contents((std::istreambuf_iterator<char>(saved_file)),
                                   std::istreambuf_iterator<char>());
  EXPECT_NE(saved_contents.find("camera_mode=PER_FOLDER"), std::string::npos);
  EXPECT_EQ(saved_contents.find("single_camera"), std::string::npos);

  // ReRead() switching between legacy .ini files (and back to all-false AUTO)
  // must not leak or conflict with the previously loaded camera_mode.
  const auto legacy_single_ini = test_dir / "legacy_single.ini";
  {
    std::ofstream file(legacy_single_ini);
    file << "database_path=" << database_path.string() << "\n"
         << "image_path=" << image_path.string() << "\n"
         << "[ImageReader]\n"
         << "single_camera=true\n";
  }
  const auto legacy_auto_ini = test_dir / "legacy_auto.ini";
  {
    std::ofstream file(legacy_auto_ini);
    file << "database_path=" << database_path.string() << "\n"
         << "image_path=" << image_path.string() << "\n"
         << "[ImageReader]\n"
         << "single_camera=false\n"
         << "single_camera_per_folder=false\n"
         << "single_camera_per_image=false\n";
  }
  ASSERT_TRUE(options_read.ReRead(legacy_single_ini, /*reset_logging=*/false));
  EXPECT_EQ(options_read.image_reader->camera_mode, CameraMode::SINGLE);
  ASSERT_TRUE(options_read.ReRead(legacy_ini, /*reset_logging=*/false));
  EXPECT_EQ(options_read.image_reader->camera_mode, CameraMode::PER_FOLDER);
  ASSERT_TRUE(options_read.ReRead(legacy_auto_ini, /*reset_logging=*/false));
  EXPECT_EQ(options_read.image_reader->camera_mode, CameraMode::AUTO);

  // CLI flags must cleanly override --project_path config files even when CLI
  // and .ini use different (new vs. deprecated) flag names.
  {
    OptionManager options;
    ASSERT_TRUE(parse_args(options,
                           {"--project_path",
                            saved_ini.string(),
                            "--ImageReader.single_camera",
                            "1"}));
    EXPECT_EQ(options.image_reader->camera_mode, CameraMode::SINGLE);
  }
  {
    OptionManager options;
    ASSERT_TRUE(parse_args(options,
                           {"--project_path",
                            legacy_single_ini.string(),
                            "--ImageReader.camera_mode",
                            "PER_FOLDER"}));
    EXPECT_EQ(options.image_reader->camera_mode, CameraMode::PER_FOLDER);
  }
  {
    OptionManager options;
    ASSERT_TRUE(parse_args(options,
                           {"--project_path",
                            legacy_single_ini.string(),
                            "--ImageReader.single_camera_per_folder",
                            "1"}));
    EXPECT_EQ(options.image_reader->camera_mode, CameraMode::PER_FOLDER);
  }
  {
    OptionManager options;
    ASSERT_TRUE(parse_args(options,
                           {"--project_path",
                            saved_ini.string(),
                            "--ImageReader.single_camera",
                            "0"}));
    EXPECT_EQ(options.image_reader->camera_mode, CameraMode::AUTO);
  }
}

// Every option of the arael solver is on the command line.
TEST(OptionManager, AraelSolverOptions) {
  if (!IsAraelAvailable()) {
    GTEST_SKIP() << "COLMAP is built without the arael backend";
  }
  OptionManager options;
  options.AddBundleAdjustmentOptions();
  const std::vector<std::pair<std::string, std::string>> values = {
      {"preset", "CONSERVATIVE"},
      {"driver", "PRESET"},
      {"initial_lambda", "1e-3"},
      {"lambda_floor", "1e-7"},
      {"min_diagonal", "1e-5"},
      {"max_num_iterations", "7"},
      {"rel_precision", "1e-4"},
      {"patience", "2"},
      {"num_threads", "3"},
      {"schur_policy", "AUTO"},
      {"schur_grouping", "OFF"},
      {"schur_solve", "AUTO"},
      {"min_num_images_iterative_cpu", "11"},
      {"min_num_images_iterative_gpu", "12"},
      {"cg_tol", "1e-2"},
      {"max_cg_iterations", "13"},
      {"ordering", "AMD"},
      {"precision", "F64"},
      {"mixed_precision", "1"},
      {"gpu", "CUDA"},
      {"gpu_index", "1"},
      {"gpu_assembly", "0"}};
  std::vector<std::string> args = {"colmap"};
  for (const auto& [name, value] : values) {
    args.push_back("--BundleAdjustmentArael." + name);
    args.push_back(value);
  }
  std::vector<char*> argv;
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }
  ASSERT_TRUE(options.Parse(argv.size(), argv.data()));
  const AraelBundleAdjustmentOptions& arael = *options.bundle_adjustment->arael;
  EXPECT_EQ(arael.preset, AraelBundleAdjustmentPreset::CONSERVATIVE);
  EXPECT_EQ(arael.driver, AraelDriver::PRESET);
  EXPECT_EQ(arael.initial_lambda, 1e-3);
  EXPECT_EQ(arael.lambda_floor, 1e-7);
  EXPECT_EQ(arael.min_diagonal, 1e-5);
  EXPECT_EQ(arael.max_num_iterations, 7);
  EXPECT_EQ(arael.rel_precision, 1e-4);
  EXPECT_EQ(arael.patience, 2);
  EXPECT_EQ(arael.num_threads, 3);
  EXPECT_EQ(arael.schur_policy, AraelSchurPolicy::AUTO);
  EXPECT_EQ(arael.schur_grouping, AraelSchurGrouping::OFF);
  EXPECT_EQ(arael.schur_solve, AraelSchurSolve::AUTO);
  EXPECT_EQ(arael.min_num_images_iterative_cpu, 11);
  EXPECT_EQ(arael.min_num_images_iterative_gpu, 12);
  EXPECT_EQ(arael.cg_tol, 1e-2);
  EXPECT_EQ(arael.max_cg_iterations, 13);
  EXPECT_EQ(arael.ordering, AraelOrdering::AMD);
  EXPECT_EQ(arael.precision, AraelPrecision::F64);
  EXPECT_TRUE(arael.mixed_precision);
  EXPECT_EQ(arael.gpu, AraelGpu::CUDA);
  EXPECT_EQ(arael.gpu_index, 1);
  EXPECT_FALSE(arael.gpu_assembly);
}

// The arael options are part of every group with bundle adjustment, and one
// set of values reaches the bundle adjuster and both mappers, also after a
// reset.
TEST(OptionManager, AraelOptionsAreShared) {
  if (!IsAraelAvailable()) {
    GTEST_SKIP() << "COLMAP is built without the arael backend";
  }
  for (void (OptionManager::*add_options)() :
       {&OptionManager::AddBundleAdjustmentOptions,
        &OptionManager::AddMapperOptions,
        &OptionManager::AddGlobalMapperOptions}) {
    OptionManager options;
    (options.*add_options)();
    std::vector<std::string> args = {
        "colmap", "--BundleAdjustmentArael.gpu", "CUDA"};
    std::vector<char*> argv;
    for (auto& arg : args) {
      argv.push_back(arg.data());
    }
    ASSERT_TRUE(options.Parse(argv.size(), argv.data()));

    AraelBundleAdjustmentOptions& arael = *options.bundle_adjustment->arael;
    const auto expect_gpu = [&options](const AraelGpu gpu) {
      EXPECT_EQ(options.bundle_adjustment->arael->gpu, gpu);
      EXPECT_EQ(options.mapper->ba_arael->gpu, gpu);
      EXPECT_EQ(options.global_mapper->mapper.bundle_adjustment.arael->gpu,
                gpu);
    };
    expect_gpu(AraelGpu::CUDA);
    options.ResetOptions(/*reset_paths=*/false);
    expect_gpu(AraelGpu::NONE);
    arael.gpu = AraelGpu::HIP;
    expect_gpu(AraelGpu::HIP);
  }
}

TEST(OptionManager, CreatesMissingAraelOptions) {
  const auto expect_shared = [](const OptionManager& options) {
    ASSERT_NE(options.bundle_adjustment->arael, nullptr);
    EXPECT_EQ(options.mapper->ba_arael, options.bundle_adjustment->arael);
    EXPECT_EQ(options.global_mapper->mapper.bundle_adjustment.arael,
              options.bundle_adjustment->arael);
  };
  OptionManager options;
  options.bundle_adjustment->arael.reset();
  options.ResetOptions(/*reset_paths=*/false);
  expect_shared(options);

  if (!IsAraelAvailable()) {
    return;
  }
  for (void (OptionManager::*add_options)() :
       {&OptionManager::AddBundleAdjustmentOptions,
        &OptionManager::AddMapperOptions,
        &OptionManager::AddGlobalMapperOptions}) {
    // The options that the mappers still share are kept.
    OptionManager kept;
    const std::shared_ptr<AraelBundleAdjustmentOptions> arael =
        kept.bundle_adjustment->arael;
    arael->max_num_iterations = 37;
    kept.bundle_adjustment->arael.reset();
    (kept.*add_options)();
    expect_shared(kept);
    EXPECT_EQ(kept.bundle_adjustment->arael, arael);
    EXPECT_EQ(arael->max_num_iterations, 37);

    // Without any they are created.
    OptionManager created;
    created.bundle_adjustment->arael.reset();
    created.mapper->ba_arael.reset();
    created.global_mapper->mapper.bundle_adjustment.arael.reset();
    (created.*add_options)();
    expect_shared(created);
  }
}

}  // namespace
}  // namespace colmap
