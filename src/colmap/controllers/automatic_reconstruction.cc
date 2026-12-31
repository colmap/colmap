// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/automatic_reconstruction.h"

#include "colmap/controllers/feature_extraction.h"
#include "colmap/controllers/feature_matching.h"
#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/hierarchical_pipeline.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/controllers/option_manager.h"
#include "colmap/controllers/single_view_calibration.h"
#include "colmap/controllers/undistorters.h"
#include "colmap/estimators/view_graph_calibration.h"
#include "colmap/feature/aliked.h"
#include "colmap/feature/flexglue.h"
#include "colmap/feature/loma.h"
#include "colmap/feature/sift.h"
#if defined(COLMAP_MVS_ENABLED)
#include "colmap/mvs/advancing_front_meshing.h"
#include "colmap/mvs/delaunay_meshing.h"
#include "colmap/mvs/fusion.h"
#include "colmap/mvs/patch_match.h"
#include "colmap/mvs/poisson_meshing.h"
#endif
#include "colmap/retrieval/resources.h"
#include "colmap/scene/database.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"

namespace colmap {

AutomaticReconstructionController::AutomaticReconstructionController(
    const Options& options,
    std::shared_ptr<ReconstructionManager> reconstruction_manager)
    : options_(options),
      reconstruction_manager_(std::move(reconstruction_manager)),
      active_thread_(nullptr) {
  THROW_CHECK_DIR_EXISTS(options_.workspace_path);
  THROW_CHECK_DIR_EXISTS(options_.image_path);
  THROW_CHECK_NOTNULL(reconstruction_manager_);

  option_manager_.AddAllOptions();

  *option_manager_.image_path = options_.image_path;
  *option_manager_.database_path = options_.workspace_path / "database.db";

  if (options_.data_type == DataType::VIDEO) {
    option_manager_.ModifyForVideoData();
  } else if (options_.data_type == DataType::INDIVIDUAL) {
    option_manager_.ModifyForIndividualData();
  } else if (options_.data_type == DataType::INTERNET) {
    option_manager_.ModifyForInternetData();
  } else {
    LOG(FATAL_THROW) << "Data type not supported";
  }

  THROW_CHECK(ExistsCameraModelWithName(options_.camera_model));

  // Set feature type first so quality modifiers can query EffMaxImageSize().
  if (options_.feature == Feature::SIFT) {
    option_manager_.feature_extraction->type = FeatureExtractorType::SIFT;
    option_manager_.feature_matching->type =
        FeatureMatcherType::SIFT_BRUTEFORCE;
  } else if (options_.feature == Feature::ALIKED) {
    option_manager_.feature_extraction->type =
        FeatureExtractorType::ALIKED_N16ROT;
    option_manager_.feature_matching->type =
        FeatureMatcherType::ALIKED_BRUTEFORCE;
  } else if (options_.feature == Feature::LOMA) {
    option_manager_.feature_extraction->type = FeatureExtractorType::LOMA_B;
    option_manager_.feature_matching->type = FeatureMatcherType::LOMA_B;
  } else if (options_.feature == Feature::LOMA128) {
    option_manager_.feature_extraction->type = FeatureExtractorType::LOMA_B128;
    option_manager_.feature_matching->type = FeatureMatcherType::LOMA_B128;
  } else if (options_.feature == Feature::FLEXGLUE) {
    // FlexGlue only uses the keypoint locations. Use the same DaD keypoints as
    // the LoMa presets, with the lightweight descriptor (unused by FlexGlue).
    option_manager_.feature_extraction->type = FeatureExtractorType::LOMA_B128;
    option_manager_.feature_matching->type = FeatureMatcherType::FLEXGLUE;
    // FlexGlue reads the image pixels during matching.
    option_manager_.feature_matching->flexglue->image_path =
        options_.image_path.string();
  }

  // Apply quality preset (scales max_image_size relative to extractor default).
  if (options_.quality == Quality::LOW) {
    option_manager_.ModifyForLowQuality();
  } else if (options_.quality == Quality::MEDIUM) {
    option_manager_.ModifyForMediumQuality();
  } else if (options_.quality == Quality::HIGH) {
    option_manager_.ModifyForHighQuality();
  } else if (options_.quality == Quality::EXTREME) {
    option_manager_.ModifyForExtremeQuality();
  }

  // Apply the requested image scope after presets, which can reset options.
  option_manager_.image_reader->image_names = options_.image_names;
  option_manager_.global_mapper->image_names = options_.image_names;
  option_manager_.mapper->image_names = {options_.image_names.begin(),
                                         options_.image_names.end()};

  // Must come after quality, which sets the feature count per extractor.
  if (options_.max_num_features > 0) {
    option_manager_.feature_extraction->sift->max_num_features =
        options_.max_num_features;
    option_manager_.feature_extraction->aliked->max_num_features =
        options_.max_num_features;
    option_manager_.feature_extraction->loma->max_num_features =
        options_.max_num_features;
  }

  // Feature-specific overrides that must come after quality.
  if (options_.feature == Feature::ALIKED ||
      options_.feature == Feature::LOMA ||
      options_.feature == Feature::LOMA128 ||
      options_.feature == Feature::FLEXGLUE) {
    // Guided matching is not supported for ALIKED/LoMa/FlexGlue
    option_manager_.feature_matching->guided_matching = false;
  }
  option_manager_.feature_extraction->num_threads = options_.num_threads;
  option_manager_.feature_matching->num_threads = options_.num_threads;
  option_manager_.sequential_pairing->num_threads = options_.num_threads;
  option_manager_.vocab_tree_pairing->num_threads = options_.num_threads;
  option_manager_.mapper->num_threads = options_.num_threads;
#if defined(COLMAP_MVS_ENABLED)
  option_manager_.patch_match_stereo->num_threads = options_.num_threads;
  option_manager_.poisson_meshing->num_threads = options_.num_threads;
  option_manager_.delaunay_meshing->num_threads = options_.num_threads;
#endif

  // Use the given vocabulary tree or otherwise the default one for the
  // feature type, which is empty if downloads are disabled.
  const std::filesystem::path& vocab_tree_path =
      options_.vocab_tree_path.empty()
          ? GetVocabTreeUriForFeatureType(
                option_manager_.feature_extraction->type)
          : options_.vocab_tree_path;
  option_manager_.vocab_tree_pairing->vocab_tree_path = vocab_tree_path;
  option_manager_.sequential_pairing->vocab_tree_path = vocab_tree_path;
  option_manager_.sequential_pairing->loop_detection = !vocab_tree_path.empty();

  // Apply mapper-appropriate two-view geometry defaults.
  // Global uses stricter thresholds; Incremental/Hierarchical use standard.
  TwoViewGeometryOptions& two_view_geometry_options =
      *option_manager_.two_view_geometry;
  two_view_geometry_options.ransac_options.random_seed = options_.random_seed;
  if (options_.mapper == Mapper::GLOBAL) {
    two_view_geometry_options.ransac_options.max_error = 1.0;
    two_view_geometry_options.min_num_inliers = 30;
    two_view_geometry_options.min_inlier_ratio = 0.25;
    // Disable guided matching for global mapper to avoid regression issues.
    // Currently the guided matching leads to significantly worse results of the
    // global pipeline.
    // TODO: Write to database matches instead of inlier matches in guided
    // matching and figure out a good min_num_inliers and min_inlier_ratio
    // threshold for it.
    option_manager_.feature_matching->guided_matching = false;
  }

  option_manager_.mapper->random_seed = options_.random_seed;

  if (!options_.refine_intrinsics) {
    option_manager_.mapper->ba_refine_focal_length = false;
    option_manager_.mapper->ba_refine_principal_point = false;
    option_manager_.mapper->ba_refine_extra_params = false;
    BundleAdjustmentOptions& global_ba_options =
        option_manager_.global_mapper->mapper.bundle_adjustment;
    global_ba_options.refine_focal_length = false;
    global_ba_options.refine_principal_point = false;
    global_ba_options.refine_extra_params = false;
  }

#if defined(COLMAP_MVS_ENABLED)
  if (!options_.mask_path.empty()) {
    option_manager_.stereo_fusion->mask_path = options_.mask_path;
  }
#endif

  option_manager_.feature_extraction->use_gpu = options_.use_gpu;
  option_manager_.feature_matching->use_gpu = options_.use_gpu;
  option_manager_.mapper->ba_use_gpu = options_.use_gpu;
  option_manager_.mapper->ba_local_backend = options_.ba_backend;
  option_manager_.mapper->ba_global_backend = options_.ba_backend;
  if (option_manager_.bundle_adjustment->ceres) {
    option_manager_.bundle_adjustment->ceres->use_gpu = options_.use_gpu;
  }

  option_manager_.feature_extraction->gpu_index = options_.gpu_index;
  option_manager_.feature_matching->gpu_index = options_.gpu_index;
#if defined(COLMAP_MVS_ENABLED)
  option_manager_.patch_match_stereo->gpu_index = options_.gpu_index;
#endif
  option_manager_.mapper->ba_gpu_index = options_.gpu_index;
  if (option_manager_.bundle_adjustment->ceres) {
    option_manager_.bundle_adjustment->ceres->gpu_index = options_.gpu_index;
  }
}

bool AutomaticReconstructionController::RequiresOpenGL() const {
  return (options_.extraction &&
          option_manager_.feature_extraction->RequiresOpenGL()) ||
         (options_.matching &&
          option_manager_.feature_matching->RequiresOpenGL());
}

void AutomaticReconstructionController::Setup() {
  if (options_.extraction) {
    ImageReaderOptions& reader_options = *option_manager_.image_reader;
    reader_options.mask_path = options_.mask_path;
    reader_options.camera_mode = options_.camera_mode;
    reader_options.camera_model = options_.camera_model;
    reader_options.camera_params = options_.camera_params;
    reader_options.image_path = *option_manager_.image_path;
    reader_options.as_rgb = option_manager_.feature_extraction->RequiresRGB();
    feature_extractor_ =
        CreateFeatureExtractorController(*option_manager_.database_path,
                                         reader_options,
                                         *option_manager_.feature_extraction);
  }

  if (options_.single_view_calibration) {
    if (!options_.camera_params.empty()) {
      // Explicit intrinsics are written to the database by the image reader
      // and must not be overwritten by the calibration.
      LOG(WARNING) << "Skipping single-view calibration, because explicit "
                      "camera parameters were provided";
    } else {
      SingleViewCalibrationOptions& calibration_options =
          *option_manager_.single_view_calibration;
      calibration_options.camera_model = options_.camera_model;
      calibration_options.num_threads = options_.num_threads;
      calibration_options.use_gpu = options_.use_gpu;
      const std::vector<int> gpu_indices = CSVToVector<int>(options_.gpu_index);
      THROW_CHECK(!gpu_indices.empty());
      calibration_options.gpu_index = std::to_string(gpu_indices.front());
      single_view_calibrator_ =
          CreateSingleViewCalibrationController(*option_manager_.database_path,
                                                *option_manager_.image_path,
                                                calibration_options,
                                                options_.image_names);
    }
  }

  if (options_.matching) {
    exhaustive_matcher_ =
        CreateExhaustiveFeatureMatcher(*option_manager_.exhaustive_pairing,
                                       *option_manager_.feature_matching,
                                       *option_manager_.two_view_geometry,
                                       *option_manager_.database_path);

    sequential_matcher_ =
        CreateSequentialFeatureMatcher(*option_manager_.sequential_pairing,
                                       *option_manager_.feature_matching,
                                       *option_manager_.two_view_geometry,
                                       *option_manager_.database_path);

    if (!option_manager_.vocab_tree_pairing->vocab_tree_path.empty()) {
      vocab_tree_matcher_ =
          CreateVocabTreeFeatureMatcher(*option_manager_.vocab_tree_pairing,
                                        *option_manager_.feature_matching,
                                        *option_manager_.two_view_geometry,
                                        *option_manager_.database_path);
    }
  }
}

void AutomaticReconstructionController::Stop() {
  if (active_thread_ != nullptr) {
    active_thread_->Stop();
  }
  Thread::Stop();
}

void AutomaticReconstructionController::Run() {
  if (IsStopped()) {
    return;
  }

  if (options_.extraction) {
    RunFeatureExtraction();
  }

  if (IsStopped()) {
    return;
  }

  if (single_view_calibrator_ != nullptr) {
    RunSingleViewCalibration();
  }

  if (IsStopped()) {
    return;
  }

  if (options_.matching) {
    RunFeatureMatching();
  }

  if (IsStopped()) {
    return;
  }

  if (options_.sparse) {
    RunSparseMapper();
  }

  if (IsStopped()) {
    return;
  }

  if (options_.dense) {
    RunDenseMapper();
  }
}

void AutomaticReconstructionController::RunFeatureExtraction() {
  LOG_HEADING1("Feature extraction");

  THROW_CHECK_NOTNULL(feature_extractor_);
  active_thread_ = feature_extractor_.get();
  feature_extractor_->Start();
  feature_extractor_->Wait();
  feature_extractor_.reset();
  active_thread_ = nullptr;
}

void AutomaticReconstructionController::RunSingleViewCalibration() {
  LOG_HEADING1("Single-view calibration");

  THROW_CHECK_NOTNULL(single_view_calibrator_);
  active_thread_ = single_view_calibrator_.get();
  single_view_calibrator_->Start();
  single_view_calibrator_->Wait();
  single_view_calibrator_.reset();
  active_thread_ = nullptr;
}

void AutomaticReconstructionController::RunFeatureMatching() {
  LOG_HEADING1("Feature matching");

  Thread* matcher = nullptr;
  if (options_.data_type == DataType::VIDEO) {
    matcher = sequential_matcher_.get();
  } else if (options_.data_type == DataType::INDIVIDUAL ||
             options_.data_type == DataType::INTERNET) {
    auto database = Database::Open(*option_manager_.database_path);
    const size_t num_images = database->NumImages();
    // Use vocabulary-tree retrieval once the database image count exceeds 2 * k
    // (both exhaustive and vocab-tree matchers operate on all database images;
    // below 2 * k, symmetrized top-k retrieval keeps nearly all N*(N-1)/2 pairs
    // while paying vocab-tree load/indexing overhead).
    const size_t max_num_exhaustive_images =
        2 * static_cast<size_t>(option_manager_.vocab_tree_pairing->num_images);
    if (vocab_tree_matcher_ == nullptr ||
        num_images <= max_num_exhaustive_images) {
      matcher = exhaustive_matcher_.get();
    } else if (options_.vocab_tree_path.empty() && !options_.extraction) {
      // When reusing precomputed features without an explicit vocab tree (e.g.,
      // FlexGlue with keypoint-only, partially populated, or non-LoMa
      // databases), verify every indexed image has valid descriptors of a
      // single consistent type before choosing automatic retrieval.
      bool all_have_valid_descriptors = (database->NumDescriptors() > 0);
      FeatureExtractorType stored_type = FeatureExtractorType::UNDEFINED;
      if (all_have_valid_descriptors) {
        for (const Image& image : database->ReadAllImages()) {
          if (!database->ExistsDescriptors(image.ImageId())) {
            all_have_valid_descriptors = false;
            break;
          }
          const FeatureDescriptors desc =
              database->ReadDescriptors(image.ImageId());
          if (desc.type == FeatureExtractorType::UNDEFINED ||
              (stored_type != FeatureExtractorType::UNDEFINED &&
               desc.type != stored_type)) {
            all_have_valid_descriptors = false;
            break;
          }
          stored_type = desc.type;
        }
      }
      if (!all_have_valid_descriptors ||
          stored_type == FeatureExtractorType::UNDEFINED) {
        matcher = exhaustive_matcher_.get();
      } else if (stored_type != option_manager_.feature_extraction->type) {
        const std::filesystem::path resolved_tree =
            GetVocabTreeUriForFeatureType(stored_type);
        if (resolved_tree.empty()) {
          matcher = exhaustive_matcher_.get();
        } else {
          VocabTreePairingOptions pairing_options =
              *option_manager_.vocab_tree_pairing;
          pairing_options.vocab_tree_path = resolved_tree;
          vocab_tree_matcher_ =
              CreateVocabTreeFeatureMatcher(pairing_options,
                                            *option_manager_.feature_matching,
                                            *option_manager_.two_view_geometry,
                                            *option_manager_.database_path);
          matcher = vocab_tree_matcher_.get();
        }
      } else {
        matcher = vocab_tree_matcher_.get();
      }
    } else {
      matcher = vocab_tree_matcher_.get();
    }
  }

  THROW_CHECK_NOTNULL(matcher);
  active_thread_ = matcher;
  matcher->Start();
  matcher->Wait();
  exhaustive_matcher_.reset();
  sequential_matcher_.reset();
  vocab_tree_matcher_.reset();
  active_thread_ = nullptr;
}

void AutomaticReconstructionController::RunSparseMapper() {
  LOG_HEADING1("Sparse reconstruction");

  const auto sparse_path = options_.workspace_path / "sparse";
  if (ExistsDir(sparse_path)) {
    auto dir_list = GetDirList(sparse_path);
    std::sort(dir_list.begin(), dir_list.end());
    if (dir_list.size() > 0) {
      LOG(INFO)
          << "Skipping sparse reconstruction because it is already computed";
      for (const auto& dir : dir_list) {
        reconstruction_manager_->Read(dir);
      }
      return;
    }
  }

  std::unique_ptr<BaseController> mapper;
  auto database = Database::Open(*option_manager_.database_path);
  switch (options_.mapper) {
    case Mapper::INCREMENTAL: {
      auto options =
          std::make_shared<IncrementalPipelineOptions>(*option_manager_.mapper);
      options->image_path = *option_manager_.image_path;
      mapper = std::make_unique<IncrementalPipeline>(
          options, std::move(database), reconstruction_manager_);
      break;
    }
    case Mapper::HIERARCHICAL: {
      HierarchicalPipelineOptions options;
      options.image_path = *option_manager_.image_path;
      options.incremental_options = *option_manager_.mapper;
      mapper = std::make_unique<HierarchicalPipeline>(
          options, std::move(database), reconstruction_manager_);
      break;
    }
    case Mapper::GLOBAL: {
      // View graph calibration would estimate the focal lengths of cameras
      // without a prior focal length.
      if (options_.refine_intrinsics) {
        ViewGraphCalibrationOptions vgc_options;
        vgc_options.random_seed = options_.random_seed;
        vgc_options.solver_options.num_threads = options_.num_threads;
        CalibrateViewGraph(vgc_options, database.get());
      }
      GlobalPipelineOptions global_options = *option_manager_.global_mapper;
      global_options.image_path = *option_manager_.image_path;
      global_options.num_threads = options_.num_threads;
      global_options.random_seed = options_.random_seed;
      mapper = std::make_unique<GlobalPipeline>(std::move(global_options),
                                                std::move(database),
                                                reconstruction_manager_);
      break;
    }
    default:
      LOG(FATAL_THROW) << "Mapper not supported";
  }

  mapper->SetCheckIfStoppedFunc([&]() { return IsStopped(); });
  mapper->Run();

  CreateDirIfNotExists(sparse_path);
  reconstruction_manager_->Write(sparse_path);
  option_manager_.Write(sparse_path / "project.ini");
}

void AutomaticReconstructionController::RunDenseMapper() {
#if !defined(COLMAP_MVS_ENABLED)
  LOG(WARNING) << "Skipping dense reconstruction because the MVS module is "
                  "not available";
  return;
#else
  LOG_HEADING1("Dense reconstruction");

  CreateDirIfNotExists(options_.workspace_path / "dense");

  for (size_t i = 0; i < reconstruction_manager_->Size(); ++i) {
    if (IsStopped()) {
      return;
    }

    const auto dense_path =
        options_.workspace_path / "dense" / std::to_string(i);
    const auto fused_path = dense_path / "fused.ply";

    std::filesystem::path meshing_path;
    if (options_.mesher == Mesher::POISSON) {
      meshing_path = dense_path / "meshed-poisson.ply";
    } else if (options_.mesher == Mesher::DELAUNAY) {
      meshing_path = dense_path / "meshed-delaunay.ply";
    } else if (options_.mesher == Mesher::ADVANCING_FRONT) {
      meshing_path = dense_path / "meshed-advancing-front.ply";
    }

    if (ExistsFile(fused_path) && ExistsFile(meshing_path)) {
      LOG(INFO) << "Skipping dense reconstruction for model " << i
                << " as it already exists.";
      continue;
    }

    // Image undistortion.

    if (!ExistsDir(dense_path)) {
      CreateDirIfNotExists(dense_path);

      UndistortCameraOptions undistortion_options;
      undistortion_options.max_image_size =
          option_manager_.patch_match_stereo->max_image_size;
      COLMAPUndistorter::Options undistorter_options;
      undistorter_options.num_threads = options_.num_threads;
      COLMAPUndistorter undistorter(std::move(undistorter_options),
                                    undistortion_options,
                                    *reconstruction_manager_->Get(i),
                                    *option_manager_.image_path,
                                    dense_path);
      undistorter.SetCheckIfStoppedFunc([&]() { return IsStopped(); });
      undistorter.Run();
    }

    if (IsStopped()) {
      return;
    }

    // Patch match stereo.

#if defined(COLMAP_CUDA_ENABLED) || defined(COLMAP_HIP_ENABLED)
    {
      mvs::PatchMatchController patch_match_controller(
          *option_manager_.patch_match_stereo, dense_path, "COLMAP", "");
      patch_match_controller.SetCheckIfStoppedFunc(
          [&]() { return IsStopped(); });
      patch_match_controller.Run();
    }
#else
    LOG(WARNING)
        << "Skipping patch match stereo because no GPU backend is available";
    return;
#endif  // COLMAP_CUDA_ENABLED || COLMAP_HIP_ENABLED

    if (IsStopped()) {
      return;
    }

    // Stereo fusion.

    if (!ExistsFile(fused_path)) {
      auto fusion_options = *option_manager_.stereo_fusion;
      const int num_reg_images =
          reconstruction_manager_->Get(i)->NumRegImages();
      fusion_options.min_num_pixels =
          std::min(num_reg_images + 1, fusion_options.min_num_pixels);
      mvs::StereoFusion fuser(
          fusion_options,
          dense_path,
          "COLMAP",
          "",
          option_manager_.patch_match_stereo->geom_consistency ? "geometric"
                                                               : "photometric");
      fuser.SetCheckIfStoppedFunc([&]() { return IsStopped(); });
      fuser.Run();

      LOG(INFO) << "Writing output: " << fused_path;
      WriteBinaryPlyPoints(fused_path, fuser.GetFusedPoints());
      mvs::WritePointsVisibility(AddFileExtension(fused_path, ".vis"),
                                 fuser.GetFusedPointsVisibility());
    }

    if (IsStopped()) {
      return;
    }

    // Surface meshing.

    if (!ExistsFile(meshing_path)) {
      if (options_.mesher == Mesher::POISSON) {
        mvs::PoissonMeshing(
            *option_manager_.poisson_meshing, fused_path, meshing_path);
      } else if (options_.mesher == Mesher::DELAUNAY) {
#if defined(COLMAP_CGAL_ENABLED)
        mvs::DenseDelaunayMeshing(
            *option_manager_.delaunay_meshing, dense_path, meshing_path);
#else   // COLMAP_CGAL_ENABLED
        LOG(WARNING)
            << "Skipping Delaunay meshing because CGAL is not available";
        return;
#endif  // COLMAP_CGAL_ENABLED
      } else if (options_.mesher == Mesher::ADVANCING_FRONT) {
#if defined(COLMAP_CGAL_ENABLED)
        mvs::AdvancingFrontMeshing(
            *option_manager_.advancing_front_meshing, dense_path, meshing_path);
#else   // COLMAP_CGAL_ENABLED
        LOG(WARNING) << "Skipping advancing front meshing because CGAL is "
                        "not available";
        return;
#endif  // COLMAP_CGAL_ENABLED
      }
    }
  }
#endif  // COLMAP_MVS_ENABLED
}

}  // namespace colmap
