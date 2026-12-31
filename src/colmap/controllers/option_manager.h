// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/controllers/base_option_manager.h"

#include <memory>

namespace colmap {

enum class CameraMode;
struct ImageReaderOptions;
struct SingleViewCalibrationOptions;
struct FeatureExtractionOptions;
struct FeatureMatchingOptions;
struct SiftMatchingOptions;
struct TwoViewGeometryOptions;
struct ExhaustivePairingOptions;
struct SequentialPairingOptions;
struct VocabTreePairingOptions;
struct SpatialPairingOptions;
struct TransitivePairingOptions;
struct ImportedPairingOptions;
struct ExistingMatchedPairingOptions;
struct BundleAdjustmentOptions;
struct IncrementalPipelineOptions;
struct GlobalPipelineOptions;
struct HierarchicalPipelineOptions;
struct RenderOptions;
struct ReconstructionClusteringOptions;

#if defined(COLMAP_MVS_ENABLED)
namespace mvs {
struct PatchMatchOptions;
struct StereoFusionOptions;
struct PoissonMeshingOptions;
struct DelaunayMeshingOptions;
struct AdvancingFrontMeshingOptions;
struct MeshTextureMappingOptions;
struct MeshSimplificationOptions;
}  // namespace mvs
#endif

struct GravityRefinerOptions;

}  // namespace colmap

namespace colmap {

class OptionManager : public BaseOptionManager {
 public:
  explicit OptionManager(bool add_project_options = true);

  // Create "optimal" set of options for different reconstruction scenarios.
  void ModifyForIndividualData();
  void ModifyForVideoData();
  void ModifyForInternetData();

  // Create "optimal" set of options for different quality settings.
  // Note that the existing options are modified, so if your parameters are
  // already low quality, they will be further degraded.
  void ModifyForLowQuality();
  void ModifyForMediumQuality();
  void ModifyForHighQuality();
  void ModifyForExtremeQuality();

  void AddAllOptions() override;
  void AddSingleViewCalibrationOptions();
  void AddFeatureExtractionOptions();
  void AddFeatureMatchingOptions();
  void AddTwoViewGeometryOptions();
  void AddExhaustivePairingOptions();
  void AddSequentialPairingOptions();
  void AddVocabTreePairingOptions();
  void AddSpatialPairingOptions();
  void AddTransitivePairingOptions();
  void AddImportedPairingOptions();
  void AddBundleAdjustmentOptions();
  // The arael backend's options, also part of the bundle adjustment and mapper
  // groups, which all read the same values.
  void AddBundleAdjustmentAraelOptions();
  void AddMapperOptions();
  void AddGlobalMapperOptions();
  void AddHierarchicalMapperOptions();
  void AddGravityRefinerOptions();
  void AddReconstructionClustererOptions();
#if defined(COLMAP_MVS_ENABLED)
  void AddPatchMatchStereoOptions();
  void AddStereoFusionOptions();
  void AddPoissonMeshingOptions();
  void AddDelaunayMeshingOptions();
  void AddAdvancingFrontMeshingOptions();
  void AddMeshTextureMappingOptions();
  void AddMeshSimplificationOptions();
#endif
  void AddRenderOptions();

  void Reset(bool reset_logging = true) override;
  void ResetOptions(bool reset_paths) override;
  bool Check() override;
  bool Read(const std::filesystem::path& path,
            bool allow_unregistered = true) override;

  std::shared_ptr<ImageReaderOptions> image_reader;
  std::shared_ptr<SingleViewCalibrationOptions> single_view_calibration;
  std::shared_ptr<FeatureExtractionOptions> feature_extraction;
  std::shared_ptr<FeatureMatchingOptions> feature_matching;
  std::shared_ptr<TwoViewGeometryOptions> two_view_geometry;
  std::shared_ptr<ExhaustivePairingOptions> exhaustive_pairing;
  std::shared_ptr<SequentialPairingOptions> sequential_pairing;
  std::shared_ptr<VocabTreePairingOptions> vocab_tree_pairing;
  std::shared_ptr<SpatialPairingOptions> spatial_pairing;
  std::shared_ptr<TransitivePairingOptions> transitive_pairing;
  std::shared_ptr<ImportedPairingOptions> imported_pairing;

  std::shared_ptr<BundleAdjustmentOptions> bundle_adjustment;
  std::shared_ptr<IncrementalPipelineOptions> mapper;
  std::shared_ptr<GlobalPipelineOptions> global_mapper;
  std::shared_ptr<HierarchicalPipelineOptions> hierarchical_mapper;
  std::shared_ptr<ReconstructionClusteringOptions> reconstruction_clusterer;
  std::shared_ptr<GravityRefinerOptions> gravity_refiner;

#if defined(COLMAP_MVS_ENABLED)
  std::shared_ptr<mvs::PatchMatchOptions> patch_match_stereo;
  std::shared_ptr<mvs::StereoFusionOptions> stereo_fusion;
  std::shared_ptr<mvs::PoissonMeshingOptions> poisson_meshing;
  std::shared_ptr<mvs::DelaunayMeshingOptions> delaunay_meshing;
  std::shared_ptr<mvs::AdvancingFrontMeshingOptions> advancing_front_meshing;
  std::shared_ptr<mvs::MeshTextureMappingOptions> mesh_texture_mapping;
  std::shared_ptr<mvs::MeshSimplificationOptions> mesh_simplification;
#endif

  std::shared_ptr<RenderOptions> render;

 protected:
  void PostParse() override;
  void PrintHelp() const override;

  // FlexGlue reads the image pixels during matching. Default its image path to
  // the global image path, if it was not set explicitly. Applied after parsing
  // the command line and after reading a project file. This only has an effect
  // if the global image path is registered (AddImageOptions), e.g., in the GUI.
  // The matcher commands do not register it, so FlexGlueMatching.image_path
  // must be set explicitly there, also in project files.
  void SetDefaultFlexGlueImagePath();

  void ApplyLegacyImageReaderOptions();

  // Makes the mappers use bundle_adjustment's arael options.
  void ShareAraelOptions();

  std::filesystem::path mapper_image_list_path_;
  std::filesystem::path mapper_constant_rig_list_path_;
  std::filesystem::path mapper_constant_camera_list_path_;
  std::filesystem::path global_mapper_image_list_path_;

  // Deprecated CLI/INI aliases mapped to `image_reader->camera_mode`.
  bool legacy_single_camera_ = false;
  bool legacy_single_camera_per_folder_ = false;
  bool legacy_single_camera_per_image_ = false;
  bool legacy_image_reader_options_valid_ = true;
};

struct LegacyCameraModeFlag {
  const char* name;
  bool value;
  CameraMode mode;
};

// Resolve deprecated boolean `single_camera*` flags against a canonical
// `camera_mode` option using OptionSource precedence (CLI overrides config
// files; same-source conflicts fail).
bool ResolveLegacyCameraModeFlags(
    const BaseOptionManager& options,
    const std::string& camera_mode_option,
    const std::vector<LegacyCameraModeFlag>& legacy_flags,
    CameraMode* camera_mode);

}  // namespace colmap
