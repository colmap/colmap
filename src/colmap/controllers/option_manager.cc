// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/option_manager.h"

#include "colmap/calibration/anycalib.h"
#include "colmap/calibration/single_view_calibrator.h"
#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/hierarchical_pipeline.h"
#include "colmap/controllers/image_reader.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/controllers/pairing.h"
#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/sensor/models.h"
#ifdef CASPAR_ENABLED
#include "colmap/estimators/bundle_adjustment_caspar.h"
#endif
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/global_positioning.h"
#include "colmap/estimators/gravity_refinement.h"
#include "colmap/estimators/rotation_averaging_ceres.h"
#include "colmap/estimators/rotation_averaging_l1_irls.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/feature/aliked.h"
#include "colmap/feature/flexglue.h"
#include "colmap/feature/loma.h"
#include "colmap/feature/sift.h"
#if defined(COLMAP_MVS_ENABLED)
#include "colmap/mvs/advancing_front_meshing.h"
#include "colmap/mvs/delaunay_meshing.h"
#include "colmap/mvs/fusion.h"
#include "colmap/mvs/mesh_simplification.h"
#include "colmap/mvs/patch_match_options.h"
#include "colmap/mvs/poisson_meshing.h"
#include "colmap/mvs/texture_mapping.h"
#endif
#include "colmap/scene/reconstruction_clustering.h"
#include "colmap/ui/render_options.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/version.h"

namespace config = boost::program_options;

namespace colmap {
namespace {

// Formats values as a help text listing all valid values of an option,
// e.g. "{C1, C2, C3}".
template <typename T>
std::string EnumHelpText(const std::vector<T>& values) {
  return "{" + VectorToCSV(values) + "}";
}

// The user-facing camera model names (e.g. "SIMPLE_PINHOLE") differ from the
// CameraModelId enumerator names (kSimplePinhole) for every model, so this
// cannot use CameraModelIdStrings().
std::string MakeCameraModelsHelpText() {
  const std::vector<CameraModelId> model_ids =
      CameraModelIdValues([](CameraModelId model_id) {
        return model_id != CameraModelId::kInvalid;
      });
  std::vector<std::string> model_names;
  model_names.reserve(model_ids.size());
  for (const CameraModelId model_id : model_ids) {
    model_names.push_back(CameraModelIdToName(model_id));
  }
  return EnumHelpText(model_names);
}
}  // namespace

OptionManager::OptionManager(bool add_project_options)
    : BaseOptionManager(add_project_options) {
  image_reader = std::make_shared<ImageReaderOptions>();
  single_view_calibration = std::make_shared<SingleViewCalibrationOptions>();
  feature_extraction = std::make_shared<FeatureExtractionOptions>();
  feature_matching = std::make_shared<FeatureMatchingOptions>();
  two_view_geometry = std::make_shared<TwoViewGeometryOptions>();
  exhaustive_pairing = std::make_shared<ExhaustivePairingOptions>();
  sequential_pairing = std::make_shared<SequentialPairingOptions>();
  vocab_tree_pairing = std::make_shared<VocabTreePairingOptions>();
  spatial_pairing = std::make_shared<SpatialPairingOptions>();
  transitive_pairing = std::make_shared<TransitivePairingOptions>();
  imported_pairing = std::make_shared<ImportedPairingOptions>();
  bundle_adjustment = std::make_shared<BundleAdjustmentOptions>();
  mapper = std::make_shared<IncrementalPipelineOptions>();
  global_mapper = std::make_shared<GlobalPipelineOptions>();
  ShareAraelOptions();
  hierarchical_mapper = std::make_shared<HierarchicalPipelineOptions>();
  gravity_refiner = std::make_shared<GravityRefinerOptions>();
  reconstruction_clusterer =
      std::make_shared<ReconstructionClusteringOptions>();
#if defined(COLMAP_MVS_ENABLED)
  patch_match_stereo = std::make_shared<mvs::PatchMatchOptions>();
  stereo_fusion = std::make_shared<mvs::StereoFusionOptions>();
  poisson_meshing = std::make_shared<mvs::PoissonMeshingOptions>();
  delaunay_meshing = std::make_shared<mvs::DelaunayMeshingOptions>();
  advancing_front_meshing =
      std::make_shared<mvs::AdvancingFrontMeshingOptions>();
  mesh_texture_mapping = std::make_shared<mvs::MeshTextureMappingOptions>();
  mesh_simplification = std::make_shared<mvs::MeshSimplificationOptions>();
#endif
  render = std::make_shared<RenderOptions>();
}

void OptionManager::ModifyForIndividualData() {
  mapper->min_focal_length_ratio = 0.1;
  mapper->max_focal_length_ratio = 10;
  mapper->max_extra_param = std::numeric_limits<double>::max();
}

void OptionManager::ModifyForVideoData() {
  const bool kResetPaths = false;
  ResetOptions(kResetPaths);
  mapper->mapper.init_min_tri_angle /= 2;
  mapper->ba_global_frames_ratio = 1.4;
  mapper->ba_global_points_ratio = 1.4;
  mapper->min_focal_length_ratio = 0.1;
  mapper->max_focal_length_ratio = 10;
  mapper->max_extra_param = std::numeric_limits<double>::max();
#if defined(COLMAP_MVS_ENABLED)
  stereo_fusion->min_num_pixels = 15;
#endif
}

void OptionManager::ModifyForInternetData() {
#if defined(COLMAP_MVS_ENABLED)
  stereo_fusion->min_num_pixels = 10;
#endif
}

void OptionManager::ModifyForLowQuality() {
  feature_extraction->max_image_size =
      static_cast<int>(0.3125 * feature_extraction->EffMaxImageSize());
  feature_extraction->sift->max_num_features = 2048;
  feature_extraction->aliked->max_num_features = 1024;
  feature_extraction->loma->max_num_features = 1024;
  feature_extraction->loma->use_fast_resize = true;
  sequential_pairing->loop_detection_num_images /= 2;
  vocab_tree_pairing->max_num_features = 256;
  vocab_tree_pairing->num_images /= 2;
  mapper->ba_local_max_num_iterations =
      mapper->EffBaLocalMaxNumIterations() / 2;
  mapper->ba_global_max_num_iterations =
      mapper->EffBaGlobalMaxNumIterations() / 2;
  mapper->ba_global_frames_ratio *= 1.2;
  mapper->ba_global_points_ratio *= 1.2;
  mapper->ba_global_max_refinements = 2;
#if defined(COLMAP_MVS_ENABLED)
  patch_match_stereo->max_image_size = 1000;
  patch_match_stereo->window_radius = 4;
  patch_match_stereo->window_step = 2;
  patch_match_stereo->num_samples /= 2;
  patch_match_stereo->num_iterations = 3;
  patch_match_stereo->geom_consistency = false;
  stereo_fusion->check_num_images /= 2;
  stereo_fusion->max_image_size = 1000;
#endif
}

void OptionManager::ModifyForMediumQuality() {
  feature_extraction->max_image_size =
      static_cast<int>(0.5 * feature_extraction->EffMaxImageSize());
  feature_extraction->sift->max_num_features = 4096;
  feature_extraction->aliked->max_num_features = 2048;
  feature_extraction->loma->max_num_features = 2048;
  sequential_pairing->loop_detection_num_images /= 1.5;
  vocab_tree_pairing->max_num_features = 1024;
  vocab_tree_pairing->num_images /= 1.5;
  mapper->ba_local_max_num_iterations =
      static_cast<int>(mapper->EffBaLocalMaxNumIterations() / 1.5);
  mapper->ba_global_max_num_iterations =
      static_cast<int>(mapper->EffBaGlobalMaxNumIterations() / 1.5);
  mapper->ba_global_frames_ratio *= 1.1;
  mapper->ba_global_points_ratio *= 1.1;
  mapper->ba_global_max_refinements = 2;
#if defined(COLMAP_MVS_ENABLED)
  patch_match_stereo->max_image_size = 1600;
  patch_match_stereo->window_radius = 4;
  patch_match_stereo->window_step = 2;
  patch_match_stereo->num_samples /= 1.5;
  patch_match_stereo->num_iterations = 5;
  patch_match_stereo->geom_consistency = false;
  stereo_fusion->check_num_images /= 1.5;
  stereo_fusion->max_image_size = 1600;
#endif
}

void OptionManager::ModifyForHighQuality() {
  feature_extraction->sift->estimate_affine_shape = true;
  feature_extraction->max_image_size =
      static_cast<int>(0.75 * feature_extraction->EffMaxImageSize());
  feature_extraction->sift->max_num_features = 8192;
  feature_extraction->aliked->max_num_features = 4096;
  feature_extraction->loma->max_num_features = 4096;
  feature_matching->guided_matching = true;
  vocab_tree_pairing->max_num_features = 4096;
  mapper->ba_local_max_num_iterations = 30;
  mapper->ba_local_max_refinements = 3;
  mapper->ba_global_max_num_iterations = 75;
#if defined(COLMAP_MVS_ENABLED)
  patch_match_stereo->max_image_size = 2400;
  stereo_fusion->max_image_size = 2400;
#endif
}

void OptionManager::ModifyForExtremeQuality() {
  // Most of the options are set to extreme quality by default.
  feature_extraction->sift->estimate_affine_shape = true;
  feature_extraction->sift->domain_size_pooling = true;
  feature_extraction->aliked->max_num_features = 4096;
  feature_extraction->loma->max_num_features = 4096;
  feature_matching->guided_matching = true;
  mapper->ba_local_max_num_iterations = 40;
  mapper->ba_local_max_refinements = 3;
  mapper->ba_global_max_num_iterations = 100;
}

void OptionManager::AddAllOptions() {
  BaseOptionManager::AddAllOptions();
  AddSingleViewCalibrationOptions();
  AddFeatureExtractionOptions();
  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();
  AddExhaustivePairingOptions();
  AddSequentialPairingOptions();
  AddVocabTreePairingOptions();
  AddSpatialPairingOptions();
  AddTransitivePairingOptions();
  AddImportedPairingOptions();
  AddBundleAdjustmentOptions();
  AddMapperOptions();
  AddGlobalMapperOptions();
#if defined(COLMAP_MVS_ENABLED)
  AddPatchMatchStereoOptions();
  AddStereoFusionOptions();
  AddPoissonMeshingOptions();
  AddDelaunayMeshingOptions();
  AddAdvancingFrontMeshingOptions();
  AddMeshTextureMappingOptions();
  AddMeshSimplificationOptions();
#endif
  AddRenderOptions();
}

void OptionManager::AddSingleViewCalibrationOptions() {
  if (!RegisterOptionGroupOnce("single_view_calibration")) {
    return;
  }

  AddDefaultEnumOption("SingleViewCalibration.type",
                       &single_view_calibration->type,
                       SingleViewCalibratorTypeToString,
                       SingleViewCalibratorTypeFromString);
  AddDefaultOption("SingleViewCalibration.camera_model",
                   &single_view_calibration->camera_model);
  AddDefaultOption("SingleViewCalibration.num_threads",
                   &single_view_calibration->num_threads);
  AddDefaultOption("SingleViewCalibration.use_gpu",
                   &single_view_calibration->use_gpu);
  AddDefaultOption("SingleViewCalibration.gpu_index",
                   &single_view_calibration->gpu_index);
  AddDefaultOption("SingleViewCalibration.min_focal_length_ratio",
                   &single_view_calibration->min_focal_length_ratio);
  AddDefaultOption("SingleViewCalibration.max_focal_length_ratio",
                   &single_view_calibration->max_focal_length_ratio);
  AddDefaultOption("SingleViewCalibration.max_extra_param",
                   &single_view_calibration->max_extra_param);
  AddDefaultOption("SingleViewCalibration.anycalib_model_path",
                   &single_view_calibration->anycalib->model_path);
  AddDefaultOption(
      "SingleViewCalibration.max_num_iterations",
      &single_view_calibration->anycalib->fitting.max_num_iterations);
  AddDefaultOption("SingleViewCalibration.max_num_points",
                   &single_view_calibration->anycalib->fitting.max_num_points);
  AddDefaultOption(
      "SingleViewCalibration.prior_focal_length_weight",
      &single_view_calibration->anycalib->fitting.prior_focal_length_weight);
}

void OptionManager::AddFeatureExtractionOptions() {
  if (!RegisterOptionGroupOnce("feature_extraction")) {
    return;
  }

  AddDefaultOption("ImageReader.mask_path", &image_reader->mask_path);
  AddDefaultOption("ImageReader.camera_model",
                   &image_reader->camera_model,
                   MakeCameraModelsHelpText());
  AddDefaultEnumOption("ImageReader.camera_mode",
                       &image_reader->camera_mode,
                       CameraModeToString,
                       CameraModeFromString,
                       EnumHelpText(CameraModeStrings()));
  // Deprecated CLI/INI aliases (not registered for Write()).
  desc_->add_options()(
      "ImageReader.single_camera",
      config::value<bool>(&legacy_single_camera_)->default_value(false),
      "Deprecated: use --ImageReader.camera_mode SINGLE")(
      "ImageReader.single_camera_per_folder",
      config::value<bool>(&legacy_single_camera_per_folder_)
          ->default_value(false),
      "Deprecated: use --ImageReader.camera_mode PER_FOLDER")(
      "ImageReader.single_camera_per_image",
      config::value<bool>(&legacy_single_camera_per_image_)
          ->default_value(false),
      "Deprecated: use --ImageReader.camera_mode PER_IMAGE");
  AddDefaultOption("ImageReader.existing_camera_id",
                   &image_reader->existing_camera_id);
  AddDefaultOption("ImageReader.camera_params", &image_reader->camera_params);
  AddDefaultOption("ImageReader.default_focal_length_factor",
                   &image_reader->default_focal_length_factor);
  AddDefaultOption("ImageReader.camera_mask_path",
                   &image_reader->camera_mask_path);

  AddDefaultEnumOption(
      "FeatureExtraction.type",
      &feature_extraction->type,
      FeatureExtractorTypeToString,
      FeatureExtractorTypeFromString,
      EnumHelpText(FeatureExtractorTypeStrings([](FeatureExtractorType type) {
        return type != FeatureExtractorType::UNDEFINED;
      })));
  AddDefaultOption("FeatureExtraction.num_threads",
                   &feature_extraction->num_threads);
  AddDefaultOption("FeatureExtraction.use_gpu", &feature_extraction->use_gpu);
  AddDefaultOption("FeatureExtraction.gpu_index",
                   &feature_extraction->gpu_index);
  AddDefaultOption("FeatureExtraction.max_image_size",
                   &feature_extraction->max_image_size);

  AddDefaultOption("SiftExtraction.max_num_features",
                   &feature_extraction->sift->max_num_features);
  AddDefaultOption("SiftExtraction.first_octave",
                   &feature_extraction->sift->first_octave);
  AddDefaultOption("SiftExtraction.num_octaves",
                   &feature_extraction->sift->num_octaves);
  AddDefaultOption("SiftExtraction.octave_resolution",
                   &feature_extraction->sift->octave_resolution);
  AddDefaultOption("SiftExtraction.peak_threshold",
                   &feature_extraction->sift->peak_threshold);
  AddDefaultOption("SiftExtraction.edge_threshold",
                   &feature_extraction->sift->edge_threshold);
  AddDefaultOption("SiftExtraction.estimate_affine_shape",
                   &feature_extraction->sift->estimate_affine_shape);
  AddDefaultOption("SiftExtraction.max_num_orientations",
                   &feature_extraction->sift->max_num_orientations);
  AddDefaultOption("SiftExtraction.upright",
                   &feature_extraction->sift->upright);
  AddDefaultOption("SiftExtraction.domain_size_pooling",
                   &feature_extraction->sift->domain_size_pooling);
  AddDefaultOption("SiftExtraction.dsp_min_scale",
                   &feature_extraction->sift->dsp_min_scale);
  AddDefaultOption("SiftExtraction.dsp_max_scale",
                   &feature_extraction->sift->dsp_max_scale);
  AddDefaultOption("SiftExtraction.dsp_num_scales",
                   &feature_extraction->sift->dsp_num_scales);

  AddDefaultOption("AlikedExtraction.max_num_features",
                   &feature_extraction->aliked->max_num_features);
  AddDefaultOption("AlikedExtraction.min_score",
                   &feature_extraction->aliked->min_score);
  AddDefaultOption("AlikedExtraction.n16rot_model_path",
                   &feature_extraction->aliked->n16rot_model_path);
  AddDefaultOption("AlikedExtraction.n32_model_path",
                   &feature_extraction->aliked->n32_model_path);

  AddDefaultOption("LomaExtraction.max_num_features",
                   &feature_extraction->loma->max_num_features);
  AddDefaultOption("LomaExtraction.min_score",
                   &feature_extraction->loma->min_score);
  AddDefaultOption("LomaExtraction.use_bf16",
                   &feature_extraction->loma->use_bf16);
  AddDefaultOption("LomaExtraction.use_fast_resize",
                   &feature_extraction->loma->use_fast_resize);
  AddDefaultOption("LomaExtraction.detector_model_path",
                   &feature_extraction->loma->detector_model_path);
  AddDefaultOption("LomaExtraction.descriptor_model_path",
                   &feature_extraction->loma->descriptor_model_path);
  AddDefaultOption("LomaExtraction.descriptor_model_path_bf16",
                   &feature_extraction->loma->descriptor_model_path_bf16);
  AddDefaultOption("LomaExtraction.descriptor_b128_model_path",
                   &feature_extraction->loma->descriptor_b128_model_path);
}

void OptionManager::AddFeatureMatchingOptions() {
  if (!RegisterOptionGroupOnce("feature_matching")) {
    return;
  }

  AddDefaultEnumOption(
      "FeatureMatching.type",
      &feature_matching->type,
      FeatureMatcherTypeToString,
      FeatureMatcherTypeFromString,
      EnumHelpText(FeatureMatcherTypeStrings([](FeatureMatcherType type) {
        return type != FeatureMatcherType::UNDEFINED;
      })));
  AddDefaultOption("FeatureMatching.num_threads",
                   &feature_matching->num_threads);
  AddDefaultOption("FeatureMatching.use_gpu", &feature_matching->use_gpu);
  AddDefaultOption("FeatureMatching.gpu_index", &feature_matching->gpu_index);
  AddDefaultOption("FeatureMatching.guided_matching",
                   &feature_matching->guided_matching);
  AddDefaultOption("FeatureMatching.skip_geometric_verification",
                   &feature_matching->skip_geometric_verification);
  AddDefaultOption("FeatureMatching.rig_verification",
                   &feature_matching->rig_verification);
  AddDefaultOption("FeatureMatching.skip_image_pairs_in_same_frame",
                   &feature_matching->skip_image_pairs_in_same_frame);
  AddDefaultOption("FeatureMatching.max_num_matches",
                   &feature_matching->max_num_matches);

  AddDefaultOption("SiftMatching.max_ratio",
                   &feature_matching->sift->max_ratio);
  AddDefaultOption("SiftMatching.max_distance",
                   &feature_matching->sift->max_distance);
  AddDefaultOption("SiftMatching.cross_check",
                   &feature_matching->sift->cross_check);
  AddDefaultOption("SiftMatching.cpu_brute_force_matcher",
                   &feature_matching->sift->cpu_brute_force_matcher);
  AddDefaultOption("SiftMatching.lightglue_min_score",
                   &feature_matching->sift->lightglue.min_score);
  AddDefaultOption("SiftMatching.lightglue_model_path",
                   &feature_matching->sift->lightglue.model_path);

  AddDefaultOption("AlikedMatching.brute_force_min_cossim",
                   &feature_matching->aliked->brute_force.min_cossim);
  AddDefaultOption("AlikedMatching.brute_force_max_ratio",
                   &feature_matching->aliked->brute_force.max_ratio);
  AddDefaultOption("AlikedMatching.brute_force_cross_check",
                   &feature_matching->aliked->brute_force.cross_check);
  AddDefaultOption("AlikedMatching.bruteforce_model_path",
                   &feature_matching->aliked->brute_force.model_path);
  AddDefaultOption("AlikedMatching.lightglue_min_score",
                   &feature_matching->aliked->lightglue.min_score);
  AddDefaultOption("AlikedMatching.lightglue_model_path",
                   &feature_matching->aliked->lightglue.model_path);

  AddDefaultOption("LomaMatching.min_score",
                   &feature_matching->loma->min_score);
  AddDefaultOption("LomaMatching.use_bf16", &feature_matching->loma->use_bf16);
  AddDefaultOption("LomaMatching.b_model_path",
                   &feature_matching->loma->b.model_path);
  AddDefaultOption("LomaMatching.b_model_path_bf16",
                   &feature_matching->loma->b.model_path_bf16);
  AddDefaultOption("LomaMatching.b128_model_path",
                   &feature_matching->loma->b128.model_path);
  AddDefaultOption("LomaMatching.b128_model_path_bf16",
                   &feature_matching->loma->b128.model_path_bf16);
  AddDefaultOption("LomaMatching.r_model_path",
                   &feature_matching->loma->r.model_path);
  AddDefaultOption("LomaMatching.r_model_path_bf16",
                   &feature_matching->loma->r.model_path_bf16);
  AddDefaultOption("LomaMatching.l_model_path",
                   &feature_matching->loma->l.model_path);
  AddDefaultOption("LomaMatching.l_model_path_bf16",
                   &feature_matching->loma->l.model_path_bf16);
  AddDefaultOption("LomaMatching.g_model_path",
                   &feature_matching->loma->g.model_path);
  AddDefaultOption("LomaMatching.g_model_path_bf16",
                   &feature_matching->loma->g.model_path_bf16);
  AddDefaultOption("LomaMatching.brute_force_min_cossim",
                   &feature_matching->loma->brute_force.min_cossim);
  AddDefaultOption("LomaMatching.brute_force_max_ratio",
                   &feature_matching->loma->brute_force.max_ratio);
  AddDefaultOption("LomaMatching.brute_force_cross_check",
                   &feature_matching->loma->brute_force.cross_check);
  AddDefaultOption("LomaMatching.brute_force_model_path",
                   &feature_matching->loma->brute_force.model_path);

  AddDefaultOption("FlexGlueMatching.image_path",
                   &feature_matching->flexglue->image_path);
  AddDefaultOption("FlexGlueMatching.filter_threshold",
                   &feature_matching->flexglue->filter_threshold);
  AddDefaultOption("FlexGlueMatching.max_distance_px",
                   &feature_matching->flexglue->max_distance_px);
  AddDefaultOption("FlexGlueMatching.min_covisibility",
                   &feature_matching->flexglue->min_covisibility);
  AddDefaultOption("FlexGlueMatching.early_stop_decay",
                   &feature_matching->flexglue->early_stop_decay);
  AddDefaultOption("FlexGlueMatching.feature_cache_size",
                   &feature_matching->flexglue->feature_cache_size);
  AddDefaultOption("FlexGlueMatching.descriptor_model_path",
                   &feature_matching->flexglue->descriptor_model_path);
  AddDefaultOption("FlexGlueMatching.matcher_model_path",
                   &feature_matching->flexglue->matcher_model_path);
  AddDefaultOption("FlexGlueMatching.matcher_model_path_fp16",
                   &feature_matching->flexglue->matcher_model_path_fp16);
  AddDefaultOption("FlexGlueMatching.use_fp16",
                   &feature_matching->flexglue->use_fp16);
  AddDefaultOption("FlexGlueMatching.num_workers_per_gpu",
                   &feature_matching->flexglue->num_workers_per_gpu);
  AddDefaultOption("FlexGlueMatching.num_inferences_per_gpu",
                   &feature_matching->flexglue->num_inferences_per_gpu);
}

void OptionManager::AddTwoViewGeometryOptions() {
  if (!RegisterOptionGroupOnce("two_view_geometry")) {
    return;
  }
  AddDefaultOption("TwoViewGeometry.min_num_inliers",
                   &two_view_geometry->min_num_inliers);
  AddDefaultOption("TwoViewGeometry.multiple_models",
                   &two_view_geometry->multiple_models);
  AddDefaultOption("TwoViewGeometry.compute_relative_pose",
                   &two_view_geometry->compute_relative_pose);
  AddDefaultOption("TwoViewGeometry.detect_watermark",
                   &two_view_geometry->detect_watermark);
  AddDefaultOption("TwoViewGeometry.multiple_ignore_watermark",
                   &two_view_geometry->multiple_ignore_watermark);
  AddDefaultOption("TwoViewGeometry.watermark_detection_max_error",
                   &two_view_geometry->watermark_detection_max_error);
  AddDefaultOption("TwoViewGeometry.filter_stationary_matches",
                   &two_view_geometry->filter_stationary_matches);
  AddDefaultOption("TwoViewGeometry.stationary_matches_max_error",
                   &two_view_geometry->stationary_matches_max_error);
  AddDefaultOption("TwoViewGeometry.use_degensac",
                   &two_view_geometry->use_degensac);
  AddDefaultOption("TwoViewGeometry.use_sampson_refinement",
                   &two_view_geometry->use_sampson_refinement);
  AddDefaultOption("TwoViewGeometry.max_error",
                   &two_view_geometry->ransac_options.max_error);
  AddDefaultOption("TwoViewGeometry.confidence",
                   &two_view_geometry->ransac_options.confidence);
  AddDefaultOption("TwoViewGeometry.max_num_trials",
                   &two_view_geometry->ransac_options.max_num_trials);
  AddDefaultOption("TwoViewGeometry.min_inlier_ratio",
                   &two_view_geometry->min_inlier_ratio);
  AddDefaultOption("TwoViewGeometry.random_seed",
                   &two_view_geometry->ransac_options.random_seed);
}

void OptionManager::AddExhaustivePairingOptions() {
  if (!RegisterOptionGroupOnce("exhaustive_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("ExhaustiveMatching.block_size",
                   &exhaustive_pairing->block_size);
}

void OptionManager::AddSequentialPairingOptions() {
  if (!RegisterOptionGroupOnce("sequential_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("SequentialMatching.overlap", &sequential_pairing->overlap);
  AddDefaultOption("SequentialMatching.quadratic_overlap",
                   &sequential_pairing->quadratic_overlap);
  AddDefaultOption("SequentialMatching.expand_rig_images",
                   &sequential_pairing->expand_rig_images);
  AddDefaultOption("SequentialMatching.loop_detection",
                   &sequential_pairing->loop_detection);
  AddDefaultOption("SequentialMatching.loop_detection_period",
                   &sequential_pairing->loop_detection_period);
  AddDefaultOption("SequentialMatching.loop_detection_num_images",
                   &sequential_pairing->loop_detection_num_images);
  AddDefaultOption("SequentialMatching.loop_detection_min_index_distance",
                   &sequential_pairing->loop_detection_min_index_distance);
  AddDefaultOption("SequentialMatching.loop_detection_num_nearest_neighbors",
                   &sequential_pairing->loop_detection_num_nearest_neighbors);
  AddDefaultOption("SequentialMatching.loop_detection_num_checks",
                   &sequential_pairing->loop_detection_num_checks);
  AddDefaultOption(
      "SequentialMatching.loop_detection_num_images_after_verification",
      &sequential_pairing->loop_detection_num_images_after_verification);
  AddDefaultOption("SequentialMatching.loop_detection_max_num_features",
                   &sequential_pairing->loop_detection_max_num_features);
  AddDefaultOption("SequentialMatching.vocab_tree_path",
                   &sequential_pairing->vocab_tree_path);
  AddDefaultOption("SequentialMatching.num_threads",
                   &sequential_pairing->num_threads);
}

void OptionManager::AddVocabTreePairingOptions() {
  if (!RegisterOptionGroupOnce("vocab_tree_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("VocabTreeMatching.num_images",
                   &vocab_tree_pairing->num_images);
  AddDefaultOption("VocabTreeMatching.num_nearest_neighbors",
                   &vocab_tree_pairing->num_nearest_neighbors);
  AddDefaultOption("VocabTreeMatching.num_checks",
                   &vocab_tree_pairing->num_checks);
  AddDefaultOption("VocabTreeMatching.num_images_after_verification",
                   &vocab_tree_pairing->num_images_after_verification);
  AddDefaultOption("VocabTreeMatching.max_num_features",
                   &vocab_tree_pairing->max_num_features);
  AddDefaultOption("VocabTreeMatching.vocab_tree_path",
                   &vocab_tree_pairing->vocab_tree_path);
  AddDefaultOption("VocabTreeMatching.match_list_path",
                   &vocab_tree_pairing->match_list_path);
  AddDefaultOption("VocabTreeMatching.num_threads",
                   &vocab_tree_pairing->num_threads);
}

void OptionManager::AddSpatialPairingOptions() {
  if (!RegisterOptionGroupOnce("spatial_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("SpatialMatching.ignore_z", &spatial_pairing->ignore_z);
  AddDefaultOption("SpatialMatching.max_num_neighbors",
                   &spatial_pairing->max_num_neighbors);
  AddDefaultOption("SpatialMatching.min_num_neighbors",
                   &spatial_pairing->min_num_neighbors);
  AddDefaultOption("SpatialMatching.max_distance",
                   &spatial_pairing->max_distance);
}

void OptionManager::AddTransitivePairingOptions() {
  if (!RegisterOptionGroupOnce("transitive_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("TransitiveMatching.batch_size",
                   &transitive_pairing->batch_size);
  AddDefaultOption("TransitiveMatching.num_iterations",
                   &transitive_pairing->num_iterations);
}

void OptionManager::AddImportedPairingOptions() {
  if (!RegisterOptionGroupOnce("imported_pairing")) {
    return;
  }

  AddFeatureMatchingOptions();
  AddTwoViewGeometryOptions();

  AddDefaultOption("ImagePairsMatching.block_size",
                   &imported_pairing->block_size);
}

void OptionManager::AddBundleAdjustmentOptions() {
  if (!RegisterOptionGroupOnce("bundle_adjustment")) {
    return;
  }

  // Solver-agnostic options
  AddDefaultOption("BundleAdjustment.refine_focal_length",
                   &bundle_adjustment->refine_focal_length);
  AddDefaultOption("BundleAdjustment.refine_principal_point",
                   &bundle_adjustment->refine_principal_point);
  AddDefaultOption("BundleAdjustment.refine_extra_params",
                   &bundle_adjustment->refine_extra_params);
  AddDefaultOption("BundleAdjustment.refine_rig_from_world",
                   &bundle_adjustment->refine_rig_from_world);
  AddDefaultOption("BundleAdjustment.refine_sensor_from_rig",
                   &bundle_adjustment->refine_sensor_from_rig);
  AddDefaultOption("BundleAdjustment.refine_points3D",
                   &bundle_adjustment->refine_points3D);
  AddDefaultOption("BundleAdjustment.constant_rig_from_world_rotation",
                   &bundle_adjustment->constant_rig_from_world_rotation);
  AddDefaultOption("BundleAdjustment.min_track_length",
                   &bundle_adjustment->min_track_length);
  AddDefaultOption("BundleAdjustment.use_prior_position",
                   &bundle_adjustment->pose_prior.use_position);
  AddDefaultOption("BundleAdjustment.prior_position_stddev_x",
                   &bundle_adjustment->pose_prior.position_stddev.x());
  AddDefaultOption("BundleAdjustment.prior_position_stddev_y",
                   &bundle_adjustment->pose_prior.position_stddev.y());
  AddDefaultOption("BundleAdjustment.prior_position_stddev_z",
                   &bundle_adjustment->pose_prior.position_stddev.z());
  AddDefaultOption(
      "BundleAdjustment.overwrite_prior_position_covariance",
      &bundle_adjustment->pose_prior.overwrite_position_covariance);
  AddDefaultOption("BundleAdjustment.extra_params_prior_weight",
                   &bundle_adjustment->camera_prior.extra_params_weight);
  AddDefaultEnumOption("BundleAdjustment.bound_camera_params",
                       &bundle_adjustment->camera_bounds.mode,
                       CameraParamBoundsModeToString,
                       CameraParamBoundsModeFromString,
                       EnumHelpText(CameraParamBoundsModeStrings()));
  AddDefaultOption("BundleAdjustment.min_focal_length_ratio",
                   &bundle_adjustment->camera_bounds.min_focal_length_ratio);
  AddDefaultOption("BundleAdjustment.max_focal_length_ratio",
                   &bundle_adjustment->camera_bounds.max_focal_length_ratio);
  AddDefaultOption("BundleAdjustment.max_extra_param",
                   &bundle_adjustment->camera_bounds.max_extra_param);
  AddDefaultEnumOption("BundleAdjustment.backend",
                       &bundle_adjustment->backend,
                       BundleAdjustmentBackendToString,
                       BundleAdjustmentBackendFromString,
                       EnumHelpText(BundleAdjustmentBackendStrings()));

  // Ceres-specific options
  AddDefaultEnumOption(
      "BundleAdjustmentCeres.prior_position_loss_function_type",
      &bundle_adjustment->ceres->prior_position_loss_function_type,
      CeresLossFunctionTypeToString,
      CeresLossFunctionTypeFromString,
      EnumHelpText(CeresLossFunctionTypeStrings()));
  AddDefaultOption("BundleAdjustmentCeres.prior_position_loss_scale",
                   &bundle_adjustment->ceres->prior_position_loss_scale);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_num_iterations",
      &bundle_adjustment->ceres->solver_options.max_num_iterations);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_linear_solver_iterations",
      &bundle_adjustment->ceres->solver_options.max_linear_solver_iterations);
  AddDefaultOption(
      "BundleAdjustmentCeres.function_tolerance",
      &bundle_adjustment->ceres->solver_options.function_tolerance);
  AddDefaultOption(
      "BundleAdjustmentCeres.gradient_tolerance",
      &bundle_adjustment->ceres->solver_options.gradient_tolerance);
  AddDefaultOption(
      "BundleAdjustmentCeres.parameter_tolerance",
      &bundle_adjustment->ceres->solver_options.parameter_tolerance);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_trust_region_radius",
      &bundle_adjustment->ceres->solver_options.max_trust_region_radius);
  AddDefaultOption("BundleAdjustmentCeres.use_gpu",
                   &bundle_adjustment->ceres->use_gpu);
  AddDefaultOption("BundleAdjustmentCeres.gpu_index",
                   &bundle_adjustment->ceres->gpu_index);
  AddDefaultOption("BundleAdjustmentCeres.min_num_images_gpu_solver",
                   &bundle_adjustment->ceres->min_num_images_gpu_solver);
  AddDefaultOption(
      "BundleAdjustmentCeres.min_num_residuals_for_cpu_multi_threading",
      &bundle_adjustment->ceres->min_num_residuals_for_cpu_multi_threading);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_num_images_direct_dense_cpu_solver",
      &bundle_adjustment->ceres->max_num_images_direct_dense_cpu_solver);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_num_images_direct_sparse_cpu_solver",
      &bundle_adjustment->ceres->max_num_images_direct_sparse_cpu_solver);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_num_images_direct_dense_gpu_solver",
      &bundle_adjustment->ceres->max_num_images_direct_dense_gpu_solver);
  AddDefaultOption(
      "BundleAdjustmentCeres.max_num_images_direct_sparse_gpu_solver",
      &bundle_adjustment->ceres->max_num_images_direct_sparse_gpu_solver);

#ifdef CASPAR_ENABLED
  // Caspar-specific options
  AddDefaultOption("BundleAdjustmentCaspar.solver_iter_max",
                   &bundle_adjustment->caspar->solver_iter_max);
  AddDefaultOption("BundleAdjustmentCaspar.pcg_iter_max",
                   &bundle_adjustment->caspar->pcg_iter_max);
  AddDefaultOption("BundleAdjustmentCaspar.diag_init",
                   &bundle_adjustment->caspar->diag_init);
  AddDefaultOption("BundleAdjustmentCaspar.diag_min",
                   &bundle_adjustment->caspar->diag_min);
  AddDefaultOption("BundleAdjustmentCaspar.diag_scaling_up",
                   &bundle_adjustment->caspar->diag_scaling_up);
  AddDefaultOption("BundleAdjustmentCaspar.diag_scaling_down",
                   &bundle_adjustment->caspar->diag_scaling_down);
  AddDefaultOption("BundleAdjustmentCaspar.diag_exit_value",
                   &bundle_adjustment->caspar->diag_exit_value);
  AddDefaultOption("BundleAdjustmentCaspar.score_exit_value",
                   &bundle_adjustment->caspar->score_exit_value);
  AddDefaultOption("BundleAdjustmentCaspar.pcg_rel_error_exit",
                   &bundle_adjustment->caspar->pcg_rel_error_exit);
  AddDefaultOption("BundleAdjustmentCaspar.pcg_rel_score_exit",
                   &bundle_adjustment->caspar->pcg_rel_score_exit);
  AddDefaultOption("BundleAdjustmentCaspar.pcg_rel_decrease_min",
                   &bundle_adjustment->caspar->pcg_rel_decrease_min);
  AddDefaultOption("BundleAdjustmentCaspar.solver_rel_decrease_min",
                   &bundle_adjustment->caspar->solver_rel_decrease_min);
  AddDefaultOption("BundleAdjustmentCaspar.gpu_index",
                   &bundle_adjustment->caspar->gpu_index);
#endif  // CASPAR_ENABLED

  AddBundleAdjustmentAraelOptions();
}

void OptionManager::AddBundleAdjustmentAraelOptions() {
  if (!IsAraelAvailable() ||
      !RegisterOptionGroupOnce("bundle_adjustment_arael")) {
    return;
  }

  if (!bundle_adjustment->arael) {
    // The mappers can still share the options that were set.
    if (mapper->ba_arael == global_mapper->mapper.bundle_adjustment.arael) {
      bundle_adjustment->arael = mapper->ba_arael;
    }
    if (!bundle_adjustment->arael) {
      bundle_adjustment->arael =
          std::make_shared<AraelBundleAdjustmentOptions>();
    }
    ShareAraelOptions();
  }

  AddDefaultEnumOption("BundleAdjustmentArael.preset",
                       &bundle_adjustment->arael->preset,
                       AraelBundleAdjustmentPresetToString,
                       AraelBundleAdjustmentPresetFromString,
                       EnumHelpText(AraelBundleAdjustmentPresetStrings()));
  AddDefaultEnumOption("BundleAdjustmentArael.driver",
                       &bundle_adjustment->arael->driver,
                       AraelDriverToString,
                       AraelDriverFromString,
                       EnumHelpText(AraelDriverStrings()));
  AddDefaultOption("BundleAdjustmentArael.initial_lambda",
                   &bundle_adjustment->arael->initial_lambda);
  AddDefaultOption("BundleAdjustmentArael.lambda_floor",
                   &bundle_adjustment->arael->lambda_floor);
  AddDefaultOption("BundleAdjustmentArael.min_diagonal",
                   &bundle_adjustment->arael->min_diagonal);
  AddDefaultOption("BundleAdjustmentArael.max_num_iterations",
                   &bundle_adjustment->arael->max_num_iterations);
  AddDefaultOption("BundleAdjustmentArael.rel_precision",
                   &bundle_adjustment->arael->rel_precision);
  AddDefaultOption("BundleAdjustmentArael.patience",
                   &bundle_adjustment->arael->patience);
  AddDefaultOption("BundleAdjustmentArael.num_threads",
                   &bundle_adjustment->arael->num_threads);
  AddDefaultEnumOption("BundleAdjustmentArael.schur_policy",
                       &bundle_adjustment->arael->schur_policy,
                       AraelSchurPolicyToString,
                       AraelSchurPolicyFromString,
                       EnumHelpText(AraelSchurPolicyStrings()));
  AddDefaultEnumOption("BundleAdjustmentArael.schur_grouping",
                       &bundle_adjustment->arael->schur_grouping,
                       AraelSchurGroupingToString,
                       AraelSchurGroupingFromString,
                       EnumHelpText(AraelSchurGroupingStrings()));
  AddDefaultEnumOption("BundleAdjustmentArael.schur_solve",
                       &bundle_adjustment->arael->schur_solve,
                       AraelSchurSolveToString,
                       AraelSchurSolveFromString,
                       EnumHelpText(AraelSchurSolveStrings()));
  AddDefaultOption("BundleAdjustmentArael.min_num_images_iterative_cpu",
                   &bundle_adjustment->arael->min_num_images_iterative_cpu);
  AddDefaultOption("BundleAdjustmentArael.min_num_images_iterative_gpu",
                   &bundle_adjustment->arael->min_num_images_iterative_gpu);
  AddDefaultOption("BundleAdjustmentArael.cg_tol",
                   &bundle_adjustment->arael->cg_tol);
  AddDefaultOption("BundleAdjustmentArael.max_cg_iterations",
                   &bundle_adjustment->arael->max_cg_iterations);
  AddDefaultEnumOption("BundleAdjustmentArael.ordering",
                       &bundle_adjustment->arael->ordering,
                       AraelOrderingToString,
                       AraelOrderingFromString,
                       EnumHelpText(AraelOrderingStrings()));
  AddDefaultEnumOption("BundleAdjustmentArael.precision",
                       &bundle_adjustment->arael->precision,
                       AraelPrecisionToString,
                       AraelPrecisionFromString,
                       EnumHelpText(AraelPrecisionStrings()));
  AddDefaultOption("BundleAdjustmentArael.mixed_precision",
                   &bundle_adjustment->arael->mixed_precision);
  AddDefaultEnumOption("BundleAdjustmentArael.gpu",
                       &bundle_adjustment->arael->gpu,
                       AraelGpuToString,
                       AraelGpuFromString,
                       EnumHelpText(AraelGpuStrings([](const AraelGpu gpu) {
                         return gpu != AraelGpu::CPU;  // For the tests only.
                       })));
  AddDefaultOption("BundleAdjustmentArael.gpu_index",
                   &bundle_adjustment->arael->gpu_index);
  AddDefaultOption("BundleAdjustmentArael.gpu_assembly",
                   &bundle_adjustment->arael->gpu_assembly);
}

void OptionManager::ShareAraelOptions() {
  mapper->ba_arael = bundle_adjustment->arael;
  global_mapper->mapper.bundle_adjustment.arael = bundle_adjustment->arael;
}

void OptionManager::AddMapperOptions() {
  if (!RegisterOptionGroupOnce("mapper")) {
    return;
  }

  AddBundleAdjustmentAraelOptions();

  AddDefaultOption("Mapper.min_num_matches", &mapper->min_num_matches);
  AddDefaultOption("Mapper.ignore_watermarks", &mapper->ignore_watermarks);
  AddDefaultOption("Mapper.multiple_models", &mapper->multiple_models);
  AddDefaultOption("Mapper.max_num_models", &mapper->max_num_models);
  AddDefaultOption("Mapper.max_model_overlap", &mapper->max_model_overlap);
  AddDefaultOption("Mapper.min_model_size", &mapper->min_model_size);
  AddDefaultOption("Mapper.init_image_id1", &mapper->init_image_id1);
  AddDefaultOption("Mapper.init_image_id2", &mapper->init_image_id2);
  AddDefaultOption("Mapper.init_num_trials", &mapper->init_num_trials);
  AddDefaultOption("Mapper.structure_less_registration_fallback",
                   &mapper->structure_less_registration_fallback);
  AddDefaultOption("Mapper.structure_less_registration_only",
                   &mapper->structure_less_registration_only);
  AddDefaultOption("Mapper.extract_colors", &mapper->extract_colors);
  AddDefaultOption("Mapper.num_threads", &mapper->num_threads);
  AddDefaultOption("Mapper.random_seed", &mapper->random_seed);
  AddDefaultOption("Mapper.min_focal_length_ratio",
                   &mapper->min_focal_length_ratio);
  AddDefaultOption("Mapper.max_focal_length_ratio",
                   &mapper->max_focal_length_ratio);
  AddDefaultOption("Mapper.max_extra_param", &mapper->max_extra_param);
  AddDefaultOption("Mapper.ba_refine_focal_length",
                   &mapper->ba_refine_focal_length);
  AddDefaultOption("Mapper.ba_refine_principal_point",
                   &mapper->ba_refine_principal_point);
  AddDefaultOption("Mapper.ba_refine_extra_params",
                   &mapper->ba_refine_extra_params);
  AddDefaultOption("Mapper.ba_refine_sensor_from_rig",
                   &mapper->ba_refine_sensor_from_rig);
  AddDefaultOption("Mapper.ba_extra_params_prior_weight",
                   &mapper->ba_extra_params_prior_weight);
  AddDefaultEnumOption("Mapper.ba_bound_camera_params",
                       &mapper->ba_bound_camera_params,
                       CameraParamBoundsModeToString,
                       CameraParamBoundsModeFromString,
                       EnumHelpText(CameraParamBoundsModeStrings()));
  AddDefaultOption("Mapper.ba_local_function_tolerance",
                   &mapper->ba_local_function_tolerance);
  AddDefaultOption("Mapper.ba_local_max_num_iterations",
                   &mapper->ba_local_max_num_iterations);
  AddDefaultOption("Mapper.ba_global_frames_ratio",
                   &mapper->ba_global_frames_ratio);
  AddDefaultOption("Mapper.ba_global_points_ratio",
                   &mapper->ba_global_points_ratio);
  AddDefaultOption("Mapper.ba_global_frames_freq",
                   &mapper->ba_global_frames_freq);
  AddDefaultOption("Mapper.ba_global_points_freq",
                   &mapper->ba_global_points_freq);
  AddDefaultOption("Mapper.ba_global_function_tolerance",
                   &mapper->ba_global_function_tolerance);
  AddDefaultOption("Mapper.ba_global_max_num_iterations",
                   &mapper->ba_global_max_num_iterations);
  AddDefaultOption("Mapper.ba_global_max_refinements",
                   &mapper->ba_global_max_refinements);
  AddDefaultOption("Mapper.ba_global_max_refinement_change",
                   &mapper->ba_global_max_refinement_change);
  AddDefaultOption("Mapper.ba_local_max_refinements",
                   &mapper->ba_local_max_refinements);
  AddDefaultOption("Mapper.ba_local_max_refinement_change",
                   &mapper->ba_local_max_refinement_change);
  AddDefaultOption("Mapper.ba_use_gpu", &mapper->ba_use_gpu);
  AddDefaultOption("Mapper.ba_gpu_index", &mapper->ba_gpu_index);
  AddDefaultOption("Mapper.ba_min_num_images_gpu_solver",
                   &mapper->ba_min_num_images_gpu_solver);
  AddDefaultOption("Mapper.ba_max_num_images_direct_dense_cpu_solver",
                   &mapper->ba_max_num_images_direct_dense_cpu_solver);
  AddDefaultOption("Mapper.ba_max_num_images_direct_sparse_cpu_solver",
                   &mapper->ba_max_num_images_direct_sparse_cpu_solver);
  AddDefaultOption("Mapper.ba_max_num_images_direct_dense_gpu_solver",
                   &mapper->ba_max_num_images_direct_dense_gpu_solver);
  AddDefaultOption("Mapper.ba_max_num_images_direct_sparse_gpu_solver",
                   &mapper->ba_max_num_images_direct_sparse_gpu_solver);
  AddDefaultEnumOption("Mapper.ba_local_backend",
                       &mapper->ba_local_backend,
                       BundleAdjustmentBackendToString,
                       BundleAdjustmentBackendFromString,
                       EnumHelpText(BundleAdjustmentBackendStrings()));
  AddDefaultEnumOption("Mapper.ba_global_backend",
                       &mapper->ba_global_backend,
                       BundleAdjustmentBackendToString,
                       BundleAdjustmentBackendFromString,
                       EnumHelpText(BundleAdjustmentBackendStrings()));
  AddDefaultOption("Mapper.ba_min_num_residuals_for_cpu_multi_threading",
                   &mapper->ba_min_num_residuals_for_cpu_multi_threading);
  AddDefaultOption("Mapper.snapshot_path", &mapper->snapshot_path);
  AddDefaultOption("Mapper.snapshot_frames_freq",
                   &mapper->snapshot_frames_freq);
  AddDefaultOption("Mapper.fix_existing_frames", &mapper->fix_existing_frames);
  AddDefaultOption("Mapper.use_prior_position", &mapper->use_prior_position);
  AddDefaultOption("Mapper.prior_position_stddev_x",
                   &mapper->prior_position_stddev.x());
  AddDefaultOption("Mapper.prior_position_stddev_y",
                   &mapper->prior_position_stddev.y());
  AddDefaultOption("Mapper.prior_position_stddev_z",
                   &mapper->prior_position_stddev.z());
  AddDefaultOption("Mapper.overwrite_prior_position_covariance",
                   &mapper->overwrite_prior_position_covariance);
  AddDefaultOption("Mapper.use_robust_loss_on_prior_position",
                   &mapper->use_robust_loss_on_prior_position);
  AddDefaultOption("Mapper.prior_position_loss_scale",
                   &mapper->prior_position_loss_scale);

  // IncrementalMapper.
  AddDefaultOption("Mapper.init_min_num_inliers",
                   &mapper->mapper.init_min_num_inliers);
  AddDefaultOption("Mapper.init_max_error", &mapper->mapper.init_max_error);
  AddDefaultOption("Mapper.init_max_forward_motion",
                   &mapper->mapper.init_max_forward_motion);
  AddDefaultOption("Mapper.init_min_tri_angle",
                   &mapper->mapper.init_min_tri_angle);
  AddDefaultOption("Mapper.init_max_reg_trials",
                   &mapper->mapper.init_max_reg_trials);
  AddDefaultOption("Mapper.abs_pose_max_error",
                   &mapper->mapper.abs_pose_max_error);
  AddDefaultOption("Mapper.abs_pose_min_num_inliers",
                   &mapper->mapper.abs_pose_min_num_inliers);
  AddDefaultOption("Mapper.abs_pose_min_inlier_ratio",
                   &mapper->mapper.abs_pose_min_inlier_ratio);
  AddDefaultOption("Mapper.filter_max_reproj_error",
                   &mapper->mapper.filter_max_reproj_error);
  AddDefaultOption("Mapper.filter_min_tri_angle",
                   &mapper->mapper.filter_min_tri_angle);
  AddDefaultOption("Mapper.max_reg_trials", &mapper->mapper.max_reg_trials);
  AddDefaultOption("Mapper.ba_local_num_images",
                   &mapper->mapper.ba_local_num_images);
  AddDefaultOption("Mapper.ba_local_min_tri_angle",
                   &mapper->mapper.ba_local_min_tri_angle);
  AddDefaultOption("Mapper.ba_global_ignore_redundant_points3D",
                   &mapper->mapper.ba_global_ignore_redundant_points3D);
  AddDefaultOption(
      "Mapper.ba_global_ignore_redundant_points3D_min_coverage_gain",
      &mapper->mapper.ba_global_ignore_redundant_points3D_min_coverage_gain);

  AddDefaultOption("Mapper.image_list_path", &mapper_image_list_path_);
  AddDefaultOption("Mapper.constant_rig_list_path",
                   &mapper_constant_rig_list_path_);
  AddDefaultOption("Mapper.constant_camera_list_path",
                   &mapper_constant_camera_list_path_);
  AddDefaultOption("Mapper.max_runtime_seconds", &mapper->max_runtime_seconds);

  // IncrementalTriangulator.
  AddDefaultOption("Mapper.tri_max_transitivity",
                   &mapper->triangulation.max_transitivity);
  AddDefaultOption("Mapper.tri_create_max_angle_error",
                   &mapper->triangulation.create_max_angle_error);
  AddDefaultOption("Mapper.tri_continue_max_angle_error",
                   &mapper->triangulation.continue_max_angle_error);
  AddDefaultOption("Mapper.tri_merge_max_reproj_error",
                   &mapper->triangulation.merge_max_reproj_error);
  AddDefaultOption("Mapper.tri_complete_max_reproj_error",
                   &mapper->triangulation.complete_max_reproj_error);
  AddDefaultOption("Mapper.tri_complete_max_transitivity",
                   &mapper->triangulation.complete_max_transitivity);
  AddDefaultOption("Mapper.tri_re_max_angle_error",
                   &mapper->triangulation.re_max_angle_error);
  AddDefaultOption("Mapper.tri_re_min_ratio",
                   &mapper->triangulation.re_min_ratio);
  AddDefaultOption("Mapper.tri_re_max_trials",
                   &mapper->triangulation.re_max_trials);
  AddDefaultOption("Mapper.tri_min_angle", &mapper->triangulation.min_angle);
  AddDefaultOption("Mapper.tri_ignore_two_view_tracks",
                   &mapper->triangulation.ignore_two_view_tracks);
}

void OptionManager::AddGlobalMapperOptions() {
  if (!RegisterOptionGroupOnce("global_mapper")) {
    return;
  }

  AddBundleAdjustmentAraelOptions();

  // Global mapper options.
  AddDefaultOption("GlobalMapper.image_list_path",
                   &global_mapper_image_list_path_);
  AddDefaultOption("GlobalMapper.min_num_matches",
                   &global_mapper->min_num_matches);
  AddDefaultOption("GlobalMapper.ignore_watermarks",
                   &global_mapper->ignore_watermarks);
  AddDefaultOption("GlobalMapper.num_threads", &global_mapper->num_threads);
  AddDefaultOption("GlobalMapper.random_seed", &global_mapper->random_seed);
  AddDefaultOption("GlobalMapper.decompose_relative_pose",
                   &global_mapper->decompose_relative_pose);
  AddDefaultOption("GlobalMapper.multiple_models",
                   &global_mapper->multiple_models);
  AddDefaultOption("GlobalMapper.min_model_size",
                   &global_mapper->min_model_size);
  AddDefaultOption("GlobalMapper.ba_num_iterations",
                   &global_mapper->mapper.ba_num_iterations);
  AddDefaultOption("GlobalMapper.skip_rotation_averaging",
                   &global_mapper->mapper.skip_rotation_averaging);
  AddDefaultOption("GlobalMapper.skip_track_establishment",
                   &global_mapper->mapper.skip_track_establishment);
  AddDefaultOption("GlobalMapper.skip_global_positioning",
                   &global_mapper->mapper.skip_global_positioning);
  AddDefaultOption("GlobalMapper.skip_bundle_adjustment",
                   &global_mapper->mapper.skip_bundle_adjustment);
  AddDefaultOption("GlobalMapper.skip_retriangulation",
                   &global_mapper->mapper.skip_retriangulation);

  // Track establishment options.
  AddDefaultOption(
      "GlobalMapper.track_intra_image_consistency_threshold",
      &global_mapper->mapper.track_intra_image_consistency_threshold);
  AddDefaultOption("GlobalMapper.track_required_tracks_per_view",
                   &global_mapper->mapper.track_required_tracks_per_view);
  AddDefaultOption("GlobalMapper.track_min_num_views_per_track",
                   &global_mapper->mapper.track_min_num_views_per_track);
  AddDefaultOption("GlobalMapper.track_max_num_views_per_track",
                   &global_mapper->mapper.track_max_num_views_per_track);
  AddDefaultOption("GlobalMapper.keep_max_num_tracks",
                   &global_mapper->mapper.keep_max_num_tracks);

  // Global positioning options.
  AddDefaultOption("GlobalMapper.gp_use_gpu",
                   &global_mapper->mapper.global_positioning.use_gpu);
  AddDefaultOption("GlobalMapper.gp_gpu_index",
                   &global_mapper->mapper.global_positioning.gpu_index);
  AddDefaultOption(
      "GlobalMapper.gp_optimize_positions",
      &global_mapper->mapper.global_positioning.optimize_positions);
  AddDefaultOption("GlobalMapper.gp_optimize_points",
                   &global_mapper->mapper.global_positioning.optimize_points);
  AddDefaultOption("GlobalMapper.gp_optimize_scales",
                   &global_mapper->mapper.global_positioning.optimize_scales);
  AddDefaultOption(
      "GlobalMapper.gp_loss_function_scale",
      &global_mapper->mapper.global_positioning.loss_function_scale);
  AddDefaultOption("GlobalMapper.gp_max_num_iterations",
                   &global_mapper->mapper.global_positioning.solver_options
                        .max_num_iterations);

  // Bundle adjustment options (solver-agnostic).
  AddDefaultOption(
      "GlobalMapper.ba_refine_focal_length",
      &global_mapper->mapper.bundle_adjustment.refine_focal_length);
  AddDefaultOption(
      "GlobalMapper.ba_refine_principal_point",
      &global_mapper->mapper.bundle_adjustment.refine_principal_point);
  AddDefaultOption(
      "GlobalMapper.ba_refine_extra_params",
      &global_mapper->mapper.bundle_adjustment.refine_extra_params);
  AddDefaultOption("GlobalMapper.refine_sensor_from_rig",
                   &global_mapper->mapper.refine_sensor_from_rig);
  AddDefaultOption(
      "GlobalMapper.ba_refine_rig_from_world",
      &global_mapper->mapper.bundle_adjustment.refine_rig_from_world);
  AddDefaultOption("GlobalMapper.ba_refine_points3D",
                   &global_mapper->mapper.bundle_adjustment.refine_points3D);
  AddDefaultOption("GlobalMapper.ba_min_track_length",
                   &global_mapper->mapper.bundle_adjustment.min_track_length);
  AddDefaultOption("GlobalMapper.ba_extra_params_prior_weight",
                   &global_mapper->mapper.bundle_adjustment.camera_prior
                        .extra_params_weight);
  AddDefaultEnumOption(
      "GlobalMapper.ba_bound_camera_params",
      &global_mapper->mapper.bundle_adjustment.camera_bounds.mode,
      CameraParamBoundsModeToString,
      CameraParamBoundsModeFromString,
      EnumHelpText(CameraParamBoundsModeStrings()));
  AddDefaultOption("GlobalMapper.ba_min_focal_length_ratio",
                   &global_mapper->mapper.bundle_adjustment.camera_bounds
                        .min_focal_length_ratio);
  AddDefaultOption("GlobalMapper.ba_max_focal_length_ratio",
                   &global_mapper->mapper.bundle_adjustment.camera_bounds
                        .max_focal_length_ratio);
  AddDefaultOption(
      "GlobalMapper.ba_max_extra_param",
      &global_mapper->mapper.bundle_adjustment.camera_bounds.max_extra_param);
  AddDefaultEnumOption("GlobalMapper.ba_backend",
                       &global_mapper->mapper.bundle_adjustment.backend,
                       BundleAdjustmentBackendToString,
                       BundleAdjustmentBackendFromString,
                       EnumHelpText(BundleAdjustmentBackendStrings()));
  AddDefaultOption("GlobalMapper.ba_gpu_index",
                   &global_mapper->mapper.ba_gpu_index);
  // Bundle adjustment options (Ceres-specific).
  AddDefaultOption("GlobalMapper.ba_ceres_use_gpu",
                   &global_mapper->mapper.bundle_adjustment.ceres->use_gpu);
  AddDefaultOption(
      "GlobalMapper.ba_ceres_loss_function_scale",
      &global_mapper->mapper.bundle_adjustment.ceres->loss_function_scale);
  AddDefaultOption("GlobalMapper.ba_ceres_max_num_iterations",
                   &global_mapper->mapper.bundle_adjustment.ceres
                        ->solver_options.max_num_iterations);
  AddDefaultOption("GlobalMapper.ba_skip_fixed_rotation_stage",
                   &global_mapper->mapper.ba_skip_fixed_rotation_stage);
  AddDefaultOption("GlobalMapper.ba_skip_joint_optimization_stage",
                   &global_mapper->mapper.ba_skip_joint_optimization_stage);

  // Retriangulation options.
  AddDefaultOption(
      "GlobalMapper.tri_complete_max_reproj_error",
      &global_mapper->mapper.retriangulation.complete_max_reproj_error);
  AddDefaultOption(
      "GlobalMapper.tri_merge_max_reproj_error",
      &global_mapper->mapper.retriangulation.merge_max_reproj_error);
  AddDefaultOption("GlobalMapper.tri_min_angle",
                   &global_mapper->mapper.retriangulation.min_angle);

  // Rotation averaging options.
  AddDefaultEnumOption("GlobalMapper.ra_backend",
                       &global_mapper->mapper.rotation_averaging.backend,
                       RotationAveragingBackendToString,
                       RotationAveragingBackendFromString,
                       EnumHelpText(RotationAveragingBackendStrings()));
  // L1-IRLS-specific rotation averaging options.
  AddDefaultOption(
      "GlobalMapper.ra_max_num_l1_iterations",
      &global_mapper->mapper.rotation_averaging.l1_irls->max_num_l1_iterations);
  AddDefaultOption("GlobalMapper.ra_max_num_irls_iterations",
                   &global_mapper->mapper.rotation_averaging.l1_irls
                        ->max_num_irls_iterations);
  AddDefaultOption("GlobalMapper.ra_irls_loss_parameter_sigma",
                   &global_mapper->mapper.rotation_averaging.l1_irls
                        ->irls_loss_parameter_sigma);
  // Ceres-specific rotation averaging options.
  AddDefaultEnumOption(
      "GlobalMapper.ra_ceres_loss_function_type",
      &global_mapper->mapper.rotation_averaging.ceres->loss_function_type,
      CeresLossFunctionTypeToString,
      CeresLossFunctionTypeFromString,
      EnumHelpText(CeresLossFunctionTypeStrings()));
  AddDefaultOption(
      "GlobalMapper.ra_ceres_loss_function_scale",
      &global_mapper->mapper.rotation_averaging.ceres->loss_function_scale);
  AddDefaultOption(
      "GlobalMapper.ra_ceres_covariance_loss_scale",
      &global_mapper->mapper.rotation_averaging.ceres->covariance_loss_scale);
  AddDefaultOption("GlobalMapper.ra_ceres_covariance_sigma_floor_deg",
                   &global_mapper->mapper.rotation_averaging.ceres
                        ->covariance_sigma_floor_deg);
  AddDefaultOption("GlobalMapper.ra_ceres_max_num_warm_start_iterations",
                   &global_mapper->mapper.rotation_averaging.ceres
                        ->max_num_warm_start_iterations);
  AddDefaultOption("GlobalMapper.ra_ceres_max_num_iterations",
                   &global_mapper->mapper.rotation_averaging.ceres
                        ->solver_options.max_num_iterations);
  AddDefaultOption("GlobalMapper.ra_use_gravity",
                   &global_mapper->mapper.rotation_averaging.use_gravity);
  AddDefaultOption("GlobalMapper.ra_use_stratified",
                   &global_mapper->mapper.rotation_averaging.use_stratified);
  AddDefaultOption(
      "GlobalMapper.ra_max_rotation_error_deg",
      &global_mapper->mapper.rotation_averaging.max_rotation_error_deg);
  AddDefaultEnumOption("GlobalMapper.ra_reweighting",
                       &global_mapper->mapper.rotation_averaging.reweighting,
                       RotationAveragingReweightingToString,
                       RotationAveragingReweightingFromString,
                       EnumHelpText(RotationAveragingReweightingStrings()));

  // Threshold options.
  AddDefaultOption("GlobalMapper.max_angular_reproj_error_deg",
                   &global_mapper->mapper.max_angular_reproj_error_deg);
  AddDefaultOption("GlobalMapper.max_normalized_reproj_error",
                   &global_mapper->mapper.max_normalized_reproj_error);
  AddDefaultOption("GlobalMapper.min_tri_angle_deg",
                   &global_mapper->mapper.min_tri_angle_deg);
}

void OptionManager::AddHierarchicalMapperOptions() {
  if (!RegisterOptionGroupOnce("hierarchical_mapper")) {
    return;
  }

  // The per-cluster reconstruction is configured through the incremental mapper
  // options (Mapper.*), so only the hierarchical-specific options are added
  // here. The incremental_options member is populated from `mapper` by callers.
  AddDefaultOption("HierarchicalMapper.init_num_trials",
                   &hierarchical_mapper->init_num_trials);
  AddDefaultOption("HierarchicalMapper.num_threads",
                   &hierarchical_mapper->num_threads);
  AddDefaultOption("HierarchicalMapper.num_workers",
                   &hierarchical_mapper->num_workers);
  AddDefaultOption("HierarchicalMapper.is_hierarchical",
                   &hierarchical_mapper->clustering_options.is_hierarchical);
  AddDefaultOption("HierarchicalMapper.branching",
                   &hierarchical_mapper->clustering_options.branching);
  AddDefaultOption("HierarchicalMapper.image_overlap",
                   &hierarchical_mapper->clustering_options.image_overlap);
  AddDefaultOption("HierarchicalMapper.num_image_matches",
                   &hierarchical_mapper->clustering_options.num_image_matches);
  AddDefaultOption(
      "HierarchicalMapper.leaf_max_num_images",
      &hierarchical_mapper->clustering_options.leaf_max_num_images);
}

void OptionManager::AddGravityRefinerOptions() {
  if (!RegisterOptionGroupOnce("gravity_refiner")) {
    return;
  }

  AddDefaultOption("GravityRefiner.max_outlier_ratio",
                   &gravity_refiner->max_outlier_ratio);
  AddDefaultOption("GravityRefiner.max_gravity_error",
                   &gravity_refiner->max_gravity_error);
  AddDefaultOption("GravityRefiner.min_num_neighbors",
                   &gravity_refiner->min_num_neighbors);
}

void OptionManager::AddReconstructionClustererOptions() {
  if (!RegisterOptionGroupOnce("reconstruction_clusterer")) {
    return;
  }

  AddDefaultOption("ReconstructionClusterer.min_covisibility_count",
                   &reconstruction_clusterer->min_covisibility_count);
  AddDefaultOption("ReconstructionClusterer.min_edge_weight_threshold",
                   &reconstruction_clusterer->min_edge_weight_threshold);
  AddDefaultOption("ReconstructionClusterer.min_num_reg_frames",
                   &reconstruction_clusterer->min_num_reg_frames);
}

#if defined(COLMAP_MVS_ENABLED)
void OptionManager::AddPatchMatchStereoOptions() {
  if (!RegisterOptionGroupOnce("patch_match_stereo")) {
    return;
  }

  AddDefaultOption("PatchMatchStereo.max_image_size",
                   &patch_match_stereo->max_image_size);
  AddDefaultOption("PatchMatchStereo.gpu_index",
                   &patch_match_stereo->gpu_index);
  AddDefaultOption("PatchMatchStereo.depth_min",
                   &patch_match_stereo->depth_min);
  AddDefaultOption("PatchMatchStereo.depth_max",
                   &patch_match_stereo->depth_max);
  AddDefaultOption("PatchMatchStereo.window_radius",
                   &patch_match_stereo->window_radius);
  AddDefaultOption("PatchMatchStereo.window_step",
                   &patch_match_stereo->window_step);
  AddDefaultOption("PatchMatchStereo.sigma_spatial",
                   &patch_match_stereo->sigma_spatial);
  AddDefaultOption("PatchMatchStereo.sigma_color",
                   &patch_match_stereo->sigma_color);
  AddDefaultOption("PatchMatchStereo.num_samples",
                   &patch_match_stereo->num_samples);
  AddDefaultOption("PatchMatchStereo.ncc_sigma",
                   &patch_match_stereo->ncc_sigma);
  AddDefaultOption("PatchMatchStereo.min_triangulation_angle",
                   &patch_match_stereo->min_triangulation_angle);
  AddDefaultOption("PatchMatchStereo.incident_angle_sigma",
                   &patch_match_stereo->incident_angle_sigma);
  AddDefaultOption("PatchMatchStereo.num_iterations",
                   &patch_match_stereo->num_iterations);
  AddDefaultOption("PatchMatchStereo.geom_consistency",
                   &patch_match_stereo->geom_consistency);
  AddDefaultOption("PatchMatchStereo.geom_consistency_regularizer",
                   &patch_match_stereo->geom_consistency_regularizer);
  AddDefaultOption("PatchMatchStereo.geom_consistency_max_cost",
                   &patch_match_stereo->geom_consistency_max_cost);
  AddDefaultOption("PatchMatchStereo.filter", &patch_match_stereo->filter);
  AddDefaultOption("PatchMatchStereo.filter_min_ncc",
                   &patch_match_stereo->filter_min_ncc);
  AddDefaultOption("PatchMatchStereo.filter_min_triangulation_angle",
                   &patch_match_stereo->filter_min_triangulation_angle);
  AddDefaultOption("PatchMatchStereo.filter_min_num_consistent",
                   &patch_match_stereo->filter_min_num_consistent);
  AddDefaultOption("PatchMatchStereo.filter_geom_consistency_max_cost",
                   &patch_match_stereo->filter_geom_consistency_max_cost);
  AddDefaultOption("PatchMatchStereo.cache_size",
                   &patch_match_stereo->cache_size);
  AddDefaultOption("PatchMatchStereo.allow_missing_files",
                   &patch_match_stereo->allow_missing_files);
  AddDefaultOption("PatchMatchStereo.write_consistency_graph",
                   &patch_match_stereo->write_consistency_graph);
  AddDefaultOption("PatchMatchStereo.num_threads",
                   &patch_match_stereo->num_threads);
}

void OptionManager::AddStereoFusionOptions() {
  if (!RegisterOptionGroupOnce("stereo_fusion")) {
    return;
  }

  AddDefaultOption("StereoFusion.mask_path", &stereo_fusion->mask_path);
  AddDefaultOption("StereoFusion.num_threads", &stereo_fusion->num_threads);
  AddDefaultOption("StereoFusion.max_image_size",
                   &stereo_fusion->max_image_size);
  AddDefaultOption("StereoFusion.min_num_pixels",
                   &stereo_fusion->min_num_pixels);
  AddDefaultOption("StereoFusion.max_num_pixels",
                   &stereo_fusion->max_num_pixels);
  AddDefaultOption("StereoFusion.max_traversal_depth",
                   &stereo_fusion->max_traversal_depth);
  AddDefaultOption("StereoFusion.max_reproj_error",
                   &stereo_fusion->max_reproj_error);
  AddDefaultOption("StereoFusion.max_depth_error",
                   &stereo_fusion->max_depth_error);
  AddDefaultOption("StereoFusion.max_normal_error",
                   &stereo_fusion->max_normal_error);
  AddDefaultOption("StereoFusion.check_num_images",
                   &stereo_fusion->check_num_images);
  AddDefaultOption("StereoFusion.cache_size", &stereo_fusion->cache_size);
  AddDefaultOption("StereoFusion.use_cache", &stereo_fusion->use_cache);
}

void OptionManager::AddPoissonMeshingOptions() {
  if (!RegisterOptionGroupOnce("poisson_meshing")) {
    return;
  }

  AddDefaultOption("PoissonMeshing.point_weight",
                   &poisson_meshing->point_weight);
  AddDefaultOption("PoissonMeshing.depth", &poisson_meshing->depth);
  AddDefaultOption("PoissonMeshing.color", &poisson_meshing->color);
  AddDefaultOption("PoissonMeshing.trim", &poisson_meshing->trim);
  AddDefaultOption("PoissonMeshing.num_threads", &poisson_meshing->num_threads);
}

void OptionManager::AddDelaunayMeshingOptions() {
  if (!RegisterOptionGroupOnce("delaunay_meshing")) {
    return;
  }

  AddDefaultOption("DelaunayMeshing.max_proj_dist",
                   &delaunay_meshing->max_proj_dist);
  AddDefaultOption("DelaunayMeshing.max_depth_dist",
                   &delaunay_meshing->max_depth_dist);
  AddDefaultOption("DelaunayMeshing.visibility_sigma",
                   &delaunay_meshing->visibility_sigma);
  AddDefaultOption("DelaunayMeshing.distance_sigma_factor",
                   &delaunay_meshing->distance_sigma_factor);
  AddDefaultOption("DelaunayMeshing.quality_regularization",
                   &delaunay_meshing->quality_regularization);
  AddDefaultOption("DelaunayMeshing.max_side_length_factor",
                   &delaunay_meshing->max_side_length_factor);
  AddDefaultOption("DelaunayMeshing.max_side_length_percentile",
                   &delaunay_meshing->max_side_length_percentile);
  AddDefaultOption("DelaunayMeshing.num_threads",
                   &delaunay_meshing->num_threads);
}

void OptionManager::AddAdvancingFrontMeshingOptions() {
  if (!RegisterOptionGroupOnce("advancing_front_meshing")) {
    return;
  }

  AddDefaultOption("AdvancingFrontMeshing.max_edge_length",
                   &advancing_front_meshing->max_edge_length);
  AddDefaultOption("AdvancingFrontMeshing.visibility_filtering",
                   &advancing_front_meshing->visibility_filtering);
  AddDefaultOption(
      "AdvancingFrontMeshing.visibility_filtering_max_intersections",
      &advancing_front_meshing->visibility_filtering_max_intersections);
  AddDefaultOption("AdvancingFrontMeshing.visibility_post_filtering",
                   &advancing_front_meshing->visibility_post_filtering);
  AddDefaultOption("AdvancingFrontMeshing.visibility_ray_trim_offset",
                   &advancing_front_meshing->visibility_ray_trim_offset);
  AddDefaultOption("AdvancingFrontMeshing.block_size",
                   &advancing_front_meshing->block_size);
  AddDefaultOption("AdvancingFrontMeshing.block_overlap",
                   &advancing_front_meshing->block_overlap);
  AddDefaultOption("AdvancingFrontMeshing.num_threads",
                   &advancing_front_meshing->num_threads);
}

void OptionManager::AddMeshTextureMappingOptions() {
  if (!RegisterOptionGroupOnce("mesh_texture_mapping")) {
    return;
  }

  AddDefaultOption("MeshTextureMapping.min_cos_normal_angle",
                   &mesh_texture_mapping->min_cos_normal_angle);
  AddDefaultOption("MeshTextureMapping.min_visible_vertices",
                   &mesh_texture_mapping->min_visible_vertices);
  AddDefaultOption("MeshTextureMapping.view_selection_smoothing_iterations",
                   &mesh_texture_mapping->view_selection_smoothing_iterations);
  AddDefaultOption("MeshTextureMapping.atlas_patch_padding",
                   &mesh_texture_mapping->atlas_patch_padding);
  AddDefaultOption("MeshTextureMapping.inpaint_radius",
                   &mesh_texture_mapping->inpaint_radius);
  AddDefaultOption("MeshTextureMapping.apply_color_correction",
                   &mesh_texture_mapping->apply_color_correction);
  AddDefaultOption("MeshTextureMapping.color_correction_regularization",
                   &mesh_texture_mapping->color_correction_regularization);
  AddDefaultOption("MeshTextureMapping.num_threads",
                   &mesh_texture_mapping->num_threads);
  AddDefaultOption("MeshTextureMapping.texture_scale_factor",
                   &mesh_texture_mapping->texture_scale_factor);
}

void OptionManager::AddMeshSimplificationOptions() {
  if (!RegisterOptionGroupOnce("mesh_simplification")) {
    return;
  }

  AddDefaultOption("MeshSimplification.target_face_ratio",
                   &mesh_simplification->target_face_ratio);
  AddDefaultOption("MeshSimplification.max_error",
                   &mesh_simplification->max_error);
  AddDefaultOption("MeshSimplification.boundary_weight",
                   &mesh_simplification->boundary_weight);
  AddDefaultOption("MeshSimplification.interpolate_colors",
                   &mesh_simplification->interpolate_colors);
  AddDefaultOption("MeshSimplification.num_threads",
                   &mesh_simplification->num_threads);
}
#endif  // COLMAP_MVS_ENABLED

void OptionManager::AddRenderOptions() {
  if (!RegisterOptionGroupOnce("render")) {
    return;
  }

  AddDefaultOption("Render.min_track_len", &render->min_track_len);
  AddDefaultOption("Render.max_error", &render->max_error);
  AddDefaultOption("Render.refresh_rate", &render->refresh_rate);
  AddDefaultOption("Render.adapt_refresh_rate", &render->adapt_refresh_rate);
  AddDefaultOption("Render.image_connections", &render->image_connections);
  AddDefaultOption("Render.projection_type", &render->projection_type);
}

void OptionManager::Reset(bool reset_logging) {
  legacy_single_camera_ = false;
  legacy_single_camera_per_folder_ = false;
  legacy_single_camera_per_image_ = false;
  legacy_image_reader_options_valid_ = true;
  // BaseOptionManager::Reset() clears the shared set of added option groups.
  BaseOptionManager::Reset(reset_logging);
}

void OptionManager::ResetOptions(const bool reset_paths) {
  *image_reader = ImageReaderOptions();
  *single_view_calibration = SingleViewCalibrationOptions();
  *feature_extraction = FeatureExtractionOptions();
  *feature_matching = FeatureMatchingOptions();
  *exhaustive_pairing = ExhaustivePairingOptions();
  *sequential_pairing = SequentialPairingOptions();
  *vocab_tree_pairing = VocabTreePairingOptions();
  *spatial_pairing = SpatialPairingOptions();
  *transitive_pairing = TransitivePairingOptions();
  *imported_pairing = ImportedPairingOptions();
  // The arael options are reset in place: the widgets of the GUI point to them.
  const std::shared_ptr<AraelBundleAdjustmentOptions> arael =
      bundle_adjustment->arael;
  *bundle_adjustment = BundleAdjustmentOptions();
  if (arael) {
    *arael = AraelBundleAdjustmentOptions();
    bundle_adjustment->arael = arael;
  }
  *mapper = IncrementalPipelineOptions();
  *global_mapper = GlobalPipelineOptions();
  ShareAraelOptions();
  *hierarchical_mapper = HierarchicalPipelineOptions();
  *gravity_refiner = GravityRefinerOptions();
  *reconstruction_clusterer = ReconstructionClusteringOptions();
#if defined(COLMAP_MVS_ENABLED)
  *patch_match_stereo = mvs::PatchMatchOptions();
  *stereo_fusion = mvs::StereoFusionOptions();
  *poisson_meshing = mvs::PoissonMeshingOptions();
  *delaunay_meshing = mvs::DelaunayMeshingOptions();
  *mesh_texture_mapping = mvs::MeshTextureMappingOptions();
  *mesh_simplification = mvs::MeshSimplificationOptions();
#endif
  *render = RenderOptions();

  BaseOptionManager::ResetOptions(reset_paths);
}

bool OptionManager::Check() {
  if (!BaseOptionManager::Check()) {
    return false;
  }

  bool success = legacy_image_reader_options_valid_;

  if (image_reader) success = success && image_reader->Check();
  if (single_view_calibration)
    success = success && single_view_calibration->Check();
  if (feature_extraction) success = success && feature_extraction->Check();

  if (feature_matching) success = success && feature_matching->Check();
  if (two_view_geometry) success = success && two_view_geometry->Check();
  if (exhaustive_pairing) success = success && exhaustive_pairing->Check();
  if (sequential_pairing) success = success && sequential_pairing->Check();
  if (vocab_tree_pairing) success = success && vocab_tree_pairing->Check();
  if (spatial_pairing) success = success && spatial_pairing->Check();
  if (transitive_pairing) success = success && transitive_pairing->Check();
  if (imported_pairing) success = success && imported_pairing->Check();

  if (bundle_adjustment) success = success && bundle_adjustment->Check();
  if (mapper) success = success && mapper->Check();
  if (global_mapper) {
    success = success && global_mapper->mapper.bundle_adjustment.Check();
  }

#if defined(COLMAP_MVS_ENABLED)
  if (patch_match_stereo) success = success && patch_match_stereo->Check();
  if (stereo_fusion) success = success && stereo_fusion->Check();
  if (poisson_meshing) success = success && poisson_meshing->Check();
  if (delaunay_meshing) success = success && delaunay_meshing->Check();
  if (mesh_texture_mapping) success = success && mesh_texture_mapping->Check();
#endif

#if defined(COLMAP_GUI_ENABLED)
  if (render) success = success && render->Check();
#endif

  return success;
}

bool OptionManager::Read(const std::filesystem::path& path,
                         bool allow_unregistered) {
  legacy_single_camera_ = false;
  legacy_single_camera_per_folder_ = false;
  legacy_single_camera_per_image_ = false;
  legacy_image_reader_options_valid_ = true;
  if (!BaseOptionManager::Read(path, allow_unregistered)) {
    return false;
  }
  ApplyLegacyImageReaderOptions();
  SetDefaultFlexGlueImagePath();
  return Check();
}

void OptionManager::PostParse() {
  ApplyLegacyImageReaderOptions();
  if (!mapper_image_list_path_.empty()) {
    mapper->image_names = ReadTextFileLines(mapper_image_list_path_);
  }
  if (!global_mapper_image_list_path_.empty()) {
    global_mapper->image_names =
        ReadTextFileLines(global_mapper_image_list_path_);
  }
  if (!mapper_constant_rig_list_path_.empty()) {
    for (const std::string& line :
         ReadTextFileLines(mapper_constant_rig_list_path_)) {
      mapper->constant_rigs.insert(std::stoi(line));
    }
  }
  if (!mapper_constant_camera_list_path_.empty()) {
    for (const std::string& line :
         ReadTextFileLines(mapper_constant_camera_list_path_)) {
      mapper->constant_cameras.insert(std::stoi(line));
    }
  }
  SetDefaultFlexGlueImagePath();
}

bool ResolveLegacyCameraModeFlags(
    const BaseOptionManager& options,
    const std::string& camera_mode_option,
    const std::vector<LegacyCameraModeFlag>& legacy_flags,
    CameraMode* camera_mode) {
  const auto camera_mode_src = options.GetOptionSource(camera_mode_option);
  auto max_src = camera_mode_src;
  for (const auto& flag : legacy_flags) {
    max_src = std::max(max_src, options.GetOptionSource(flag.name));
  }
  if (max_src == BaseOptionManager::OptionSource::DEFAULT) {
    return true;
  }

  // Only inspect options from the highest-precedence source so CLI flags
  // cleanly override a --project_path config file.
  std::optional<CameraMode> legacy_mode;
  for (const auto& flag : legacy_flags) {
    if (options.GetOptionSource(flag.name) != max_src || !flag.value) {
      continue;
    }
    LOG(WARNING) << "--" << flag.name << " is deprecated; use --"
                 << camera_mode_option << " " << CameraModeToString(flag.mode)
                 << " instead.";
    if (legacy_mode.has_value()) {
      LOG(ERROR) << "Cannot combine multiple deprecated single_camera* "
                    "options; use --"
                 << camera_mode_option << ".";
      return false;
    }
    legacy_mode = flag.mode;
  }

  if (legacy_mode.has_value()) {
    if (camera_mode_src == max_src && *camera_mode != *legacy_mode) {
      LOG(ERROR) << "Conflicting --" << camera_mode_option << " ("
                 << CameraModeToString(*camera_mode)
                 << ") and deprecated single_camera* option ("
                 << CameraModeToString(*legacy_mode) << ").";
      return false;
    }
    *camera_mode = *legacy_mode;
  } else if (camera_mode_src != max_src) {
    // Only legacy single_camera* options were set at `max_src` and all are
    // false (e.g. a legacy .ini across ReRead() or `--ImageReader.single_camera
    // 0` overriding a config file).
    *camera_mode = CameraMode::AUTO;
  }
  return true;
}

void OptionManager::ApplyLegacyImageReaderOptions() {
  legacy_image_reader_options_valid_ = true;
  if (!HasOptionGroup("feature_extraction") || !image_reader) {
    return;
  }
  legacy_image_reader_options_valid_ = ResolveLegacyCameraModeFlags(
      *this,
      "ImageReader.camera_mode",
      {{"ImageReader.single_camera", legacy_single_camera_, CameraMode::SINGLE},
       {"ImageReader.single_camera_per_folder",
        legacy_single_camera_per_folder_,
        CameraMode::PER_FOLDER},
       {"ImageReader.single_camera_per_image",
        legacy_single_camera_per_image_,
        CameraMode::PER_IMAGE}},
      &image_reader->camera_mode);
}

void OptionManager::SetDefaultFlexGlueImagePath() {
  if (feature_matching && feature_matching->flexglue &&
      feature_matching->flexglue->image_path.empty() && image_path &&
      !image_path->empty()) {
    feature_matching->flexglue->image_path = image_path->string();
  }
}

void OptionManager::PrintHelp() const {
  LOG(INFO) << StringPrintf(
      "%s (%s)", GetVersionInfo().c_str(), GetBuildInfo().c_str());
  LOG(INFO) << "Options can either be specified via command-line or by "
               "defining them in a .ini project file passed to "
               "`--project_path`.\n"
            << *desc_;
}

}  // namespace colmap
