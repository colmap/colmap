// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/exe/feature.h"

#include "colmap/controllers/feature_extraction.h"
#include "colmap/controllers/feature_matching.h"
#include "colmap/controllers/image_reader.h"
#include "colmap/controllers/option_manager.h"
#include "colmap/exe/gui.h"
#include "colmap/feature/sift.h"
#include "colmap/sensor/models.h"
#include "colmap/util/cancellation.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/opengl_utils.h"
#include "colmap/util/threading.h"

#include <chrono>

namespace colmap {

bool VerifyCameraParams(const std::string& camera_model,
                        const std::string& params) {
  if (!ExistsCameraModelWithName(camera_model)) {
    LOG(ERROR) << "Camera model does not exist";
    return false;
  }

  const std::vector<double> camera_params = CSVToVector<double>(params);
  const CameraModelId camera_model_id = CameraModelNameToId(camera_model);

  if (camera_params.size() > 0 &&
      !CameraModelVerifyParams(camera_model_id, camera_params)) {
    LOG(ERROR) << "Invalid camera parameters";
    return false;
  }
  return true;
}

namespace {

bool ApplyLegacyCameraMode(int camera_mode,
                           const OptionManager& options,
                           CameraMode* target) {
  if (camera_mode == -1) {
    return true;
  }
  if (camera_mode < 0 ||
      static_cast<size_t>(camera_mode) >= CameraModeValues().size()) {
    LOG(ERROR) << "Invalid --camera_mode value: " << camera_mode;
    return false;
  }
  const auto mode = static_cast<CameraMode>(camera_mode);
  const auto cli_src = options.GetOptionSource("camera_mode");
  const auto ir_src = std::max(
      {options.GetOptionSource("ImageReader.camera_mode"),
       options.GetOptionSource("ImageReader.single_camera"),
       options.GetOptionSource("ImageReader.single_camera_per_folder"),
       options.GetOptionSource("ImageReader.single_camera_per_image")});
  if (ir_src > cli_src) {
    // Higher-precedence CLI ImageReader option overrides config-file
    // camera_mode.
    return true;
  }
  LOG(WARNING) << "--camera_mode is deprecated; use --ImageReader.camera_mode "
               << CameraModeToString(mode) << " instead.";
  const bool has_same_source_ir_mode =
      options.GetOptionSource("ImageReader.camera_mode") == cli_src ||
      (ir_src == cli_src && *target != CameraMode::AUTO);
  if (has_same_source_ir_mode && *target != mode) {
    LOG(ERROR) << "Conflicting --camera_mode (" << CameraModeToString(mode)
               << ") and ImageReader camera mode ("
               << CameraModeToString(*target) << ").";
    return false;
  }
  *target = mode;
  return true;
}

}  // namespace

int RunFeatureExtractor(int argc, char** argv) {
  std::filesystem::path image_list_path;
  int camera_mode = -1;
  std::string descriptor_normalization = "L1_ROOT";

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddDefaultOption(
      "camera_mode", &camera_mode, "Deprecated: use --ImageReader.camera_mode");
  options.AddDefaultOption("image_list_path", &image_list_path);
  options.AddDefaultOption(
      "descriptor_normalization",
      &descriptor_normalization,
      "{" + VectorToCSV(SiftExtractionOptions::NormalizationStrings()) + "}");
  options.AddFeatureExtractionOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  ImageReaderOptions reader_options = *options.image_reader;
  reader_options.image_path = *options.image_path;
  reader_options.as_rgb = options.feature_extraction->RequiresRGB();

  if (!ApplyLegacyCameraMode(
          camera_mode, options, &reader_options.camera_mode) ||
      !reader_options.Check()) {
    return EXIT_FAILURE;
  }

  // Accept lowercase values (e.g. from existing config files), as
  // NormalizationFromString is case-sensitive.
  StringToUpper(&descriptor_normalization);
  options.feature_extraction->sift->normalization =
      SiftExtractionOptions::NormalizationFromString(descriptor_normalization);

  if (!image_list_path.empty()) {
    reader_options.image_names = ReadTextFileLines(image_list_path);
    if (reader_options.image_names.empty()) {
      return EXIT_SUCCESS;
    }
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_extraction->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto feature_extractor = CreateFeatureExtractorController(
      *options.database_path, reader_options, *options.feature_extraction);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(feature_extractor.get());
  } else {
    feature_extractor->Start();
    feature_extractor->Wait();
  }

  return EXIT_SUCCESS;
}

int RunFeatureImporter(int argc, char** argv) {
  std::filesystem::path import_path;
  std::filesystem::path image_list_path;
  int camera_mode = -1;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddDefaultOption(
      "camera_mode", &camera_mode, "Deprecated: use --ImageReader.camera_mode");
  options.AddRequiredOption("import_path", &import_path);
  options.AddDefaultOption("image_list_path", &image_list_path);
  options.AddFeatureExtractionOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  ImageReaderOptions reader_options = *options.image_reader;
  reader_options.image_path = *options.image_path;

  if (!ApplyLegacyCameraMode(
          camera_mode, options, &reader_options.camera_mode) ||
      !reader_options.Check()) {
    return EXIT_FAILURE;
  }

  if (!image_list_path.empty()) {
    reader_options.image_names = ReadTextFileLines(image_list_path);
    if (reader_options.image_names.empty()) {
      return EXIT_SUCCESS;
    }
  }

  auto feature_importer = CreateFeatureImporterController(
      *options.database_path, reader_options, import_path);
  feature_importer->Start();
  feature_importer->Wait();

  return EXIT_SUCCESS;
}

int RunExhaustiveMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddExhaustivePairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreateExhaustiveFeatureMatcher(*options.exhaustive_pairing,
                                                *options.feature_matching,
                                                *options.two_view_geometry,
                                                *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunPreemptiveMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddPreemptivePairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreatePreemptiveFeatureMatcher(*options.preemptive_pairing,
                                                *options.feature_matching,
                                                *options.two_view_geometry,
                                                *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunMatchesImporter(int argc, char** argv) {
  std::filesystem::path match_list_path;
  std::string match_type = "pairs";

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddRequiredOption("match_list_path", &match_list_path);
  options.AddDefaultOption(
      "match_type", &match_type, "{'pairs', 'raw', 'inliers'}");
  options.AddFeatureMatchingOptions();
  options.AddTwoViewGeometryOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  std::unique_ptr<Thread> matcher;
  if (match_type == "pairs") {
    ImportedPairingOptions pairing_options;
    pairing_options.match_list_path = match_list_path;
    matcher = CreateImagePairsFeatureMatcher(pairing_options,
                                             *options.feature_matching,
                                             *options.two_view_geometry,
                                             *options.database_path);
  } else if (match_type == "raw" || match_type == "inliers") {
    FeaturePairsMatchingOptions pairing_options;
    pairing_options.match_list_path = match_list_path;
    pairing_options.verify_matches = match_type == "raw";
    matcher = CreateFeaturePairsFeatureMatcher(pairing_options,
                                               *options.feature_matching,
                                               *options.two_view_geometry,
                                               *options.database_path);
  } else {
    LOG(ERROR) << "Invalid `match_type`";
    return EXIT_FAILURE;
  }

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunSequentialMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddSequentialPairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreateSequentialFeatureMatcher(*options.sequential_pairing,
                                                *options.feature_matching,
                                                *options.two_view_geometry,
                                                *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunSpatialMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddSpatialPairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreateSpatialFeatureMatcher(*options.spatial_pairing,
                                             *options.feature_matching,
                                             *options.two_view_geometry,
                                             *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunTransitiveMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddTransitivePairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreateTransitiveFeatureMatcher(*options.transitive_pairing,
                                                *options.feature_matching,
                                                *options.two_view_geometry,
                                                *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunVocabTreeMatcher(int argc, char** argv) {
  OptionManager options;
  options.AddDatabaseOptions();
  options.AddVocabTreePairingOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  std::unique_ptr<QApplication> app;
  if (options.feature_matching->RequiresOpenGL()) {
    app = std::make_unique<QApplication>(argc, argv);
  }

  auto matcher = CreateVocabTreeFeatureMatcher(*options.vocab_tree_pairing,
                                               *options.feature_matching,
                                               *options.two_view_geometry,
                                               *options.database_path);

  if (app != nullptr) {
    RunThreadWithOpenGLContext(matcher.get());
  } else {
    matcher->Start();
    matcher->Wait();
  }

  return EXIT_SUCCESS;
}

int RunGeometricVerifier(int argc, char** argv) {
  ExistingMatchedPairingOptions pairing_options;
  GeometricVerifierOptions verifier_options;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddTwoViewGeometryOptions();
  options.AddDefaultOption("batch_size", &pairing_options.batch_size);
  options.AddDefaultOption("num_threads", &verifier_options.num_threads);
  options.AddDefaultOption("rig_verification",
                           &verifier_options.rig_verification);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  auto verifier = CreateGeometricVerifier(verifier_options,
                                          pairing_options,
                                          *options.two_view_geometry,
                                          *options.database_path);
  verifier->Start();
  verifier->Wait();

  return EXIT_SUCCESS;
}

void RunGuidedGeometricVerifierImpl(
    const Reconstruction& reconstruction,
    const std::filesystem::path& database_path,
    const ExistingMatchedPairingOptions& pairing_options,
    const TwoViewGeometryOptions& geometry_options,
    int num_threads,
    std::function<bool()> check_if_stopped) {
  const auto should_stop = [&]() {
    return ScopedSignalHandler::IsInterruptRequested() ||
           (check_if_stopped && check_if_stopped());
  };

  // Set all relative poses from a given reconstruction.
  auto database = Database::Open(database_path);
  std::vector<std::pair<image_t, image_t>> verified_image_pairs;
  {
    const std::vector<std::pair<image_pair_t, int>> all_matches =
        database->ReadNumMatches();
    if (should_stop()) {
      return;
    }

    verified_image_pairs.reserve(all_matches.size());
    for (const auto& [pair_id, num_matches] : all_matches) {
      if (should_stop()) {
        return;
      }
      if (num_matches < geometry_options.min_num_inliers) {
        continue;
      }
      const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
      if (!reconstruction.ExistsImage(image_id1) ||
          !reconstruction.ExistsImage(image_id2)) {
        continue;
      }
      const Image& image1 = reconstruction.Image(image_id1);
      const Image& image2 = reconstruction.Image(image_id2);
      if (!image1.HasPose() || !image2.HasPose()) {
        continue;
      }
      verified_image_pairs.emplace_back(image_id1, image_id2);
    }
  }

  if (should_stop()) {
    return;
  }

  {
    DatabaseTransaction database_transaction(database.get());
    database->ClearTwoViewGeometries();
    for (const auto& [image_id1, image_id2] : verified_image_pairs) {
      const Rigid3d cam1_from_world =
          reconstruction.Image(image_id1).CamFromWorld();
      const Rigid3d cam2_from_world =
          reconstruction.Image(image_id2).CamFromWorld();

      TwoViewGeometry two_view_geometry;
      two_view_geometry.config = TwoViewGeometry::ConfigurationType::CALIBRATED;
      two_view_geometry.cam2_from_cam1 =
          cam2_from_world * Inverse(cam1_from_world);
      database->WriteTwoViewGeometry(image_id1, image_id2, two_view_geometry);
    }
  }

  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = num_threads;
  // We do not need rig verification in this case.
  verifier_options.rig_verification = false;
  verifier_options.use_existing_relative_pose = true;

  auto verifier = CreateGeometricVerifier(
      verifier_options, pairing_options, geometry_options, database_path);
  verifier->Start();
  while (verifier->IsRunning()) {
    if (should_stop()) {
      verifier->Stop();
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  verifier->Wait();
}

int RunGuidedGeometricVerifier(int argc, char** argv) {
  std::filesystem::path input_path;
  ExistingMatchedPairingOptions pairing_options;
  int num_threads = -1;

  OptionManager options;
  options.AddRequiredOption("input_path", &input_path);
  options.AddDatabaseOptions();
  options.AddTwoViewGeometryOptions();
  options.AddDefaultOption("batch_size", &pairing_options.batch_size);
  options.AddDefaultOption("num_threads", &num_threads);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(input_path)) {
    LOG(ERROR) << "`input_path` is not a directory";
    return EXIT_FAILURE;
  }

  Reconstruction reconstruction;
  reconstruction.Read(input_path);

  RunGuidedGeometricVerifierImpl(reconstruction,
                                 *options.database_path,
                                 pairing_options,
                                 *options.two_view_geometry,
                                 num_threads);

  return EXIT_SUCCESS;
}

}  // namespace colmap
