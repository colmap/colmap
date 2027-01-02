// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/feature_matching.h"

#include "colmap/feature/types.h"
#include "colmap/retrieval/visual_index.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/cancellation.h"
#include "colmap/util/testing.h"

#include <chrono>
#include <csignal>
#include <fstream>
#include <optional>
#include <thread>

#include <gtest/gtest.h>

namespace colmap {
namespace {

void CreateTestDatabase(int num_images, Database& database) {
  Reconstruction unused_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = num_images;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 20;
  synthetic_dataset_options.num_points2D_without_point3D = 3;
  synthetic_dataset_options.prior_position = true;
  SynthesizeDataset(
      synthetic_dataset_options, &unused_reconstruction, &database);
}

std::unique_ptr<retrieval::VisualIndex> CreateSyntheticVisualIndex() {
  auto visual_index = retrieval::VisualIndex::Create();
  retrieval::VisualIndex::BuildOptions build_options;
  build_options.num_visual_words = 5;
  visual_index->Build(
      build_options,
      FeatureDescriptorsFloat(FeatureExtractorType::SIFT,
                              FeatureDescriptorsFloatData::Random(50, 128)));
  return visual_index;
}

TEST(CreateExhaustiveFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  ExhaustivePairingOptions pairing_options;
  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;
  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateExhaustiveFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  EXPECT_EQ(database->ReadAllMatches().size(), 6);
  EXPECT_EQ(database->ReadTwoViewGeometries().size(), 6);
}

TEST(CreateVocabTreeFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto vocab_tree_path = test_dir / "vocab_tree.bin";

  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  // Create vocab tree
  CreateSyntheticVisualIndex()->Write(vocab_tree_path);

  VocabTreePairingOptions pairing_options;
  pairing_options.vocab_tree_path = vocab_tree_path;
  pairing_options.num_images = 2;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateVocabTreeFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  // Each image should match with num_images others,
  // while some of the pairs may be redundant.
  EXPECT_GE(database->ReadAllMatches().size(), 4);
  EXPECT_GE(database->ReadTwoViewGeometries().size(), 4);
}

TEST(CreateSequentialFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/5, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  SequentialPairingOptions pairing_options;
  pairing_options.overlap = 2;
  pairing_options.quadratic_overlap = false;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateSequentialFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  // With 5 images and overlap=2:
  // (0,1), (0,2), (1,2), (1,3), (2,3), (2,4), (3,4)
  EXPECT_EQ(database->ReadAllMatches().size(), 7);
  EXPECT_EQ(database->ReadTwoViewGeometries().size(), 7);
}

TEST(CreateSpatialFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  SpatialPairingOptions pairing_options;
  pairing_options.max_num_neighbors = 2;
  pairing_options.max_distance = 1e6;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateSpatialFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  EXPECT_GT(database->ReadAllMatches().size(), 0);
  EXPECT_GT(database->ReadTwoViewGeometries().size(), 0);
}

TEST(CreateTransitiveFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  const std::vector<Image> images = database->ReadAllImages();
  ASSERT_GE(images.size(), 3);

  // Create initial matches: 1-2 and 2-3
  TwoViewGeometry two_view_geometry;
  two_view_geometry.config = TwoViewGeometry::CALIBRATED;
  two_view_geometry.inlier_matches = FeatureMatches(10);

  database->WriteTwoViewGeometry(
      images[0].ImageId(), images[1].ImageId(), two_view_geometry);
  database->WriteTwoViewGeometry(
      images[1].ImageId(), images[2].ImageId(), two_view_geometry);

  TransitivePairingOptions pairing_options;
  pairing_options.batch_size = 100;
  pairing_options.num_iterations = 1;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateTransitiveFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  // Should create transitive match 1-3
  const size_t final_matches = database->ReadTwoViewGeometries().size();
  EXPECT_GE(final_matches, 2);  // At least the original 2 matches
}

TEST(CreateImagePairsFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto match_list_path = test_dir / "match_list.txt";

  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  const std::vector<Image> images = database->ReadAllImages();
  ASSERT_GE(images.size(), 3);

  // Create match list file with specific image pairs
  std::ofstream file(match_list_path);
  file << images[0].Name() << " " << images[1].Name() << "\n";
  file << images[1].Name() << " " << images[2].Name() << "\n";
  file << images[2].Name() << " " << images[3].Name() << "\n";
  file.close();

  ImportedPairingOptions pairing_options;
  pairing_options.match_list_path = match_list_path;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto matcher = CreateImagePairsFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  EXPECT_EQ(database->ReadAllMatches().size(), 3);
  EXPECT_EQ(database->ReadTwoViewGeometries().size(), 3);
}

TEST(CreateFeaturePairsFeatureMatcher, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto match_list_path = test_dir / "feature_match_list.txt";

  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/3, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  const std::vector<Image> images = database->ReadAllImages();
  ASSERT_GE(images.size(), 2);

  // Create feature match list file with many matches for better verification
  std::ofstream file(match_list_path);
  file << images[0].Name() << " " << images[1].Name() << "\n";
  for (int i = 0; i < 15; ++i) {
    file << i << " " << i << "\n";
  }
  file << "\n";  // Empty line separates pairs
  file << images[1].Name() << " " << images[2].Name() << "\n";
  for (int i = 0; i < 15; ++i) {
    file << i << " " << i << "\n";
  }
  file << "\n";
  file.close();

  FeaturePairsMatchingOptions pairing_options;
  pairing_options.match_list_path = match_list_path;
  pairing_options.verify_matches = true;

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;
  matching_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;
  geometry_options.min_num_inliers = 5;  // Lower threshold for testing

  auto matcher = CreateFeaturePairsFeatureMatcher(
      pairing_options, matching_options, geometry_options, database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  // Should have imported and verified the matches
  EXPECT_GE(database->ReadTwoViewGeometries().size(), 2);
}

TEST(CreateFeaturePairsFeatureMatcher, SkipsUnknownAndExistingPairs) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";

  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/3, *database);
  database->ClearMatches();
  database->ClearTwoViewGeometries();

  std::vector<Image> images = database->ReadAllImages();
  ASSERT_EQ(images.size(), 3);
  // With numeric names, the matches of a skipped pair look like image pairs.
  for (size_t i = 0; i < images.size(); ++i) {
    images[i].SetName(std::to_string(i));
    database->UpdateImage(images[i]);
  }

  TwoViewGeometry existing_geometry;
  existing_geometry.inlier_matches = {{7, 7}};
  database->WriteTwoViewGeometry(
      images[0].ImageId(), images[1].ImageId(), existing_geometry);

  FeaturePairsMatchingOptions pairing_options;
  pairing_options.match_list_path = test_dir / "feature_match_list.txt";
  pairing_options.verify_matches = false;

  std::ofstream file(pairing_options.match_list_path);
  file << "unknown 0\n0 2\n1 1\n\n";
  file << "0 2\n2 3\n4 5\n\n";
  file << "0 unknown\n1 2\n1 1\n\n";
  file << "0 1\n0 0\n1 1\n\n";
  file << "1 2\n6 7\n";
  file.close();

  FeatureMatchingOptions matching_options;
  matching_options.use_gpu = false;

  auto matcher = CreateFeaturePairsFeatureMatcher(pairing_options,
                                                  matching_options,
                                                  TwoViewGeometryOptions(),
                                                  database_path);
  ASSERT_NE(matcher, nullptr);
  matcher->Start();
  matcher->Wait();

  const auto read_inlier_matches = [&](int idx1, int idx2) {
    return database
        ->ReadTwoViewGeometry(images[idx1].ImageId(), images[idx2].ImageId())
        .inlier_matches;
  };
  EXPECT_EQ(database->ReadTwoViewGeometries().size(), 3);
  EXPECT_EQ(read_inlier_matches(0, 1), existing_geometry.inlier_matches);
  EXPECT_EQ(read_inlier_matches(0, 2), (FeatureMatches{{2, 3}, {4, 5}}));
  EXPECT_EQ(read_inlier_matches(1, 2), (FeatureMatches{{6, 7}}));
}

TEST(CreateGeometricVerifier, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  CreateTestDatabase(/*num_images=*/4, *database);
  database->ClearTwoViewGeometries();

  ExistingMatchedPairingOptions pairing_options;

  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = 1;

  TwoViewGeometryOptions geometry_options;

  auto verifier = CreateGeometricVerifier(
      verifier_options, pairing_options, geometry_options, database_path);
  ASSERT_NE(verifier, nullptr);
  verifier->Start();
  verifier->Wait();

  EXPECT_GE(database->ReadAllMatches().size(), 3);
  EXPECT_GE(database->ReadTwoViewGeometries().size(), 3);
}

void ExpectRigVerificationResults(const Database& database,
                                  int num_expected_matches,
                                  int num_expected_calibrated,
                                  int num_expected_calibrated_rig) {
  // Verify that two-view geometries were created.
  int num_calibrated = 0;
  int num_calibrated_rig = 0;
  int num_others = 0;
  for (const auto& [pair_id, two_view_geometry] :
       database.ReadTwoViewGeometries()) {
    EXPECT_EQ(two_view_geometry.inlier_matches.size(), num_expected_matches);
    switch (two_view_geometry.config) {
      case TwoViewGeometry::CALIBRATED:
        ++num_calibrated;
        break;
      case TwoViewGeometry::CALIBRATED_RIG:
        ++num_calibrated_rig;
        break;
      default:
        ++num_others;
    }
  }
  // Two calibrated pairs between images in the same frames.
  EXPECT_EQ(num_calibrated, num_expected_calibrated);
  // Four calibrated pairs between images in different frames.
  EXPECT_EQ(num_calibrated_rig, num_expected_calibrated_rig);
  EXPECT_EQ(num_others, 0);
}

TEST(CreateGeometricVerifier, RigVerificationWithNonTrivialFrames) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 25;
  synthetic_dataset_options.match_config =
      SyntheticDatasetOptions::MatchConfig::EXHAUSTIVE;
  synthetic_dataset_options.camera_has_prior_focal_length = true;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction, database.get());

  ExistingMatchedPairingOptions pairing_options;

  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = -1;
  verifier_options.rig_verification = true;

  TwoViewGeometryOptions geometry_options;
  geometry_options.min_num_inliers = 5;

  auto verifier = CreateGeometricVerifier(
      verifier_options, pairing_options, geometry_options, database_path);
  ASSERT_NE(verifier, nullptr);
  verifier->Start();
  verifier->Wait();

  // All pairs should be overwritten with calibrated rig pairs.
  ExpectRigVerificationResults(*database,
                               synthetic_dataset_options.num_points3D,
                               /*num_expected_calibrated=*/0,
                               /*num_expected_calibrated_rig=*/15);
}

TEST(CreateGeometricVerifier, RigVerificationStopsEarly) {
  const auto test_dir = CreateTestDir();
  constexpr int kNumPoints3D = 25;

  const auto create_rig_db = [&](const std::filesystem::path& database_path,
                                 const int num_frames) {
    auto database = Database::Open(database_path);
    Reconstruction reconstruction;
    SyntheticDatasetOptions options;
    options.num_rigs = 1;
    options.num_cameras_per_rig = 2;
    options.num_frames_per_rig = num_frames;
    options.num_points3D = kNumPoints3D;
    options.match_config = SyntheticDatasetOptions::MatchConfig::EXHAUSTIVE;
    options.camera_has_prior_focal_length = true;
    SynthesizeDataset(options, &reconstruction, database.get());
    return database;
  };

  const auto count_rig_geometries = [](const Database& database) {
    int count = 0;
    for (const auto& [pair_id, geom] : database.ReadTwoViewGeometries()) {
      if (geom.config == TwoViewGeometry::CALIBRATED_RIG) {
        ++count;
      }
    }
    return count;
  };

  const ExistingMatchedPairingOptions pairing_options;
  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = 1;
  verifier_options.rig_verification = true;
  TwoViewGeometryOptions geometry_options;
  geometry_options.min_num_inliers = 5;

  // 1. Pre-start SIGINT skips rig verification completely; rerun completes it.
  {
    const auto database_path = test_dir / "pre_start_signal.db";
    auto database = create_rig_db(database_path, /*num_frames=*/3);
    {
      ScopedSignalHandler signal_handler;
      std::raise(SIGINT);
      auto verifier = CreateGeometricVerifier(
          verifier_options, pairing_options, geometry_options, database_path);
      ASSERT_NE(verifier, nullptr);
      verifier->Start();
      verifier->Wait();
    }
    EXPECT_EQ(count_rig_geometries(*database), 0);

    auto verifier = CreateGeometricVerifier(
        verifier_options, pairing_options, geometry_options, database_path);
    ASSERT_NE(verifier, nullptr);
    verifier->Start();
    verifier->Wait();
    ExpectRigVerificationResults(*database,
                                 kNumPoints3D,
                                 /*num_expected_calibrated=*/3,
                                 /*num_expected_calibrated_rig=*/12);
  }

  // 2. Stopping during the final Verify() batch skips RigVerification on exit.
  {
    const auto database_path = test_dir / "stop_during_verify.db";
    auto database = create_rig_db(database_path, /*num_frames=*/3);
    database->ClearTwoViewGeometries();
    TwoViewGeometryOptions slow_verify_options = geometry_options;
    slow_verify_options.ransac_options.min_num_trials = 2000;
    auto verifier = CreateGeometricVerifier(
        verifier_options, pairing_options, slow_verify_options, database_path);
    ASSERT_NE(verifier, nullptr);
    verifier->Start();
    while (database->ReadTwoViewGeometries().empty() && verifier->IsRunning()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    verifier->Stop();
    verifier->Wait();
    EXPECT_EQ(database->ReadTwoViewGeometries().size(), 15);
    EXPECT_EQ(count_rig_geometries(*database), 0);
  }

  // 3. Mid-run SIGINT and Stop() abort remaining RigVerification frame pairs.
  for (const bool use_signal : {true, false}) {
    const auto database_path =
        test_dir / (use_signal ? "mid_run_signal.db" : "mid_run_stop.db");
    auto database = create_rig_db(database_path, /*num_frames=*/4);
    TwoViewGeometryOptions slow_rig_options = geometry_options;
    slow_rig_options.ransac_options.min_num_trials = 200;

    {
      std::optional<ScopedSignalHandler> signal_handler;
      if (use_signal) {
        signal_handler.emplace();
      }
      auto verifier = CreateGeometricVerifier(
          verifier_options, pairing_options, slow_rig_options, database_path);
      ASSERT_NE(verifier, nullptr);
      verifier->Start();
      while (count_rig_geometries(*database) == 0 && verifier->IsRunning()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if (use_signal) {
        std::raise(SIGINT);
      } else {
        verifier->Stop();
      }
      verifier->Wait();
    }

    const int num_rig_geometries = count_rig_geometries(*database);
    EXPECT_GT(num_rig_geometries, 0);
    EXPECT_LT(num_rig_geometries, 24);

    // A subsequent run completes rig verification for all inter-frame pairs.
    auto verifier = CreateGeometricVerifier(
        verifier_options, pairing_options, geometry_options, database_path);
    ASSERT_NE(verifier, nullptr);
    verifier->Start();
    verifier->Wait();
    ExpectRigVerificationResults(*database,
                                 kNumPoints3D,
                                 /*num_expected_calibrated=*/4,
                                 /*num_expected_calibrated_rig=*/24);
  }
}

TEST(CreateGeometricVerifier, RigVerificationWithTrivialFrames) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);

  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 25;
  synthetic_dataset_options.match_config =
      SyntheticDatasetOptions::MatchConfig::EXHAUSTIVE;
  synthetic_dataset_options.camera_has_prior_focal_length = true;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction, database.get());

  ExistingMatchedPairingOptions pairing_options;

  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = 1;
  verifier_options.rig_verification = true;

  TwoViewGeometryOptions geometry_options;
  geometry_options.min_num_inliers = 5;

  auto verifier = CreateGeometricVerifier(
      verifier_options, pairing_options, geometry_options, database_path);
  ASSERT_NE(verifier, nullptr);
  verifier->Start();
  verifier->Wait();

  // Trivial frames should be skipped and unmodified.
  ExpectRigVerificationResults(*database,
                               synthetic_dataset_options.num_points3D,
                               /*num_expected_calibrated=*/1,
                               /*num_expected_calibrated_rig=*/0);
}

TEST(CreateGeometricVerifier, Guided) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;

  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.inlier_match_ratio = 0.6;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  // Clear all inlier matches. cam2_from_cam1 is already gt from the synthesized
  // database.
  std::vector<std::pair<image_pair_t, TwoViewGeometry>> gt_two_view_geometries =
      database->ReadTwoViewGeometries();
  for (const auto& [pair_id, _] : gt_two_view_geometries) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    database->DeleteInlierMatches(image_id1, image_id2);
  }

  ExistingMatchedPairingOptions pairing_options;
  GeometricVerifierOptions verifier_options;
  verifier_options.num_threads = 1;
  verifier_options.use_existing_relative_pose = true;

  TwoViewGeometryOptions geometry_options;

  auto verifier = CreateGeometricVerifier(
      verifier_options, pairing_options, geometry_options, database_path);
  ASSERT_NE(verifier, nullptr);
  verifier->Start();
  verifier->Wait();

  // Check validity after guided geometric verification.
  std::vector<std::pair<image_pair_t, TwoViewGeometry>> two_view_geometries =
      database->ReadTwoViewGeometries();
  EXPECT_GE(two_view_geometries.size(), gt_two_view_geometries.size());
  for (size_t i = 0; i < two_view_geometries.size(); ++i) {
    EXPECT_EQ(two_view_geometries[i].first, gt_two_view_geometries[i].first);
    EXPECT_EQ(two_view_geometries[i].second.cam2_from_cam1,
              gt_two_view_geometries[i].second.cam2_from_cam1);
    EXPECT_TRUE(gt_two_view_geometries[i].second.E.value().isApprox(
        two_view_geometries[i].second.E.value()));
    // Should at least have all the original inliers. Some generated outliers
    // can be accidentally inliers as well.
    EXPECT_GE(two_view_geometries[i].second.inlier_matches.size(),
              gt_two_view_geometries[i].second.inlier_matches.size());
  }
}

}  // namespace
}  // namespace colmap
