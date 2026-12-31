// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/pairing.h"

#include "colmap/feature/types.h"
#include "colmap/retrieval/visual_index.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/eigen_matchers.h"
#include "colmap/util/testing.h"

#include <fstream>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

void CreateSyntheticDatabase(int num_images, Database& database) {
  Reconstruction unused_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = num_images;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  SynthesizeDataset(
      synthetic_dataset_options, &unused_reconstruction, &database);
}

TEST(ExhaustivePairGenerator, Nominal) {
  constexpr int kNumImages = 34;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  ExhaustivePairingOptions options;
  options.block_size = 10;
  ExhaustivePairGenerator generator(options, database);
  const int num_expected_blocks =
      std::ceil(static_cast<double>(kNumImages) / options.block_size) *
      std::ceil(static_cast<double>(kNumImages) / options.block_size);
  std::set<std::pair<image_t, image_t>> pairs;
  for (int i = 0; i < num_expected_blocks; ++i) {
    for (const auto& pair : generator.Next()) {
      pairs.insert(pair);
    }
  }
  EXPECT_EQ(pairs.size(), kNumImages * (kNumImages - 1) / 2);
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

std::unique_ptr<retrieval::VisualIndex> CreateSyntheticVisualIndex() {
  auto visual_index = retrieval::VisualIndex::Create();
  retrieval::VisualIndex::BuildOptions build_options;
  build_options.num_visual_words = 5;
  // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.VirtualCall)
  visual_index->Build(
      build_options,
      FeatureDescriptorsFloat(FeatureExtractorType::SIFT,
                              FeatureDescriptorsFloatData::Random(50, 128)));
  return visual_index;
}

TEST(VocabTreePairGenerator, Nominal) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  VocabTreePairingOptions options;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.txt";

  // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.VirtualCall)
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);

  {
    options.num_images = 3;
    VocabTreePairGenerator generator(options, database);
    for (int i = 0; i < kNumImages; ++i) {
      const auto pairs = generator.Next();
      EXPECT_EQ(pairs.size(), options.num_images);
      EXPECT_EQ(
          (std::set<std::pair<image_t, image_t>>(pairs.begin(), pairs.end())
               .size()),
          pairs.size());
    }
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  {
    options.num_images = 100;
    VocabTreePairGenerator generator(options, database);
    for (int i = 0; i < kNumImages; ++i) {
      const auto pairs = generator.Next();
      EXPECT_EQ(pairs.size(), kNumImages);
    }
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }
}

TEST(VocabTreePairGenerator, DoesNotDeadlockOnFailedQuery) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  VocabTreePairingOptions options;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.txt";
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);
  options.num_images = 3;

  // Query a set of images that includes an invalid image identifier. Querying
  // the invalid image fails inside the worker thread. Even so, the generator
  // must not deadlock and must produce one result per query image. Regression
  // test for a hang where a failing query never pushed a result and the
  // consumer blocked indefinitely on the result queue (GH #4456).
  std::vector<image_t> query_image_ids;
  query_image_ids.reserve(images.size() + 1);
  for (const auto& image : images) {
    query_image_ids.push_back(image.ImageId());
  }
  const image_t kInvalidQueryImageId = 1000;
  query_image_ids.push_back(kInvalidQueryImageId);

  VocabTreePairGenerator generator(options, database, query_image_ids);
  for (size_t i = 0; i < query_image_ids.size(); ++i) {
    generator.Next();
  }
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SequentialPairGenerator, Linear) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  SequentialPairingOptions options;
  options.overlap = 3;
  options.quadratic_overlap = false;
  SequentialPairGenerator generator(options, database);
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId()),
                  std::make_pair(images[0].ImageId(), images[2].ImageId()),
                  std::make_pair(images[0].ImageId(), images[3].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[1].ImageId(), images[2].ImageId()),
                  std::make_pair(images[1].ImageId(), images[3].ImageId()),
                  std::make_pair(images[1].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[3].ImageId()),
                  std::make_pair(images[2].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[3].ImageId(), images[4].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SequentialPairGenerator, LinearRig) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction unused_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 3;
  SynthesizeDataset(
      synthetic_dataset_options, &unused_reconstruction, database.get());
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(),
           synthetic_dataset_options.num_cameras_per_rig *
               synthetic_dataset_options.num_frames_per_rig);

  SequentialPairingOptions options;
  options.overlap = 1;
  options.quadratic_overlap = false;
  SequentialPairGenerator generator(options, database);
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId()),
                  std::make_pair(images[0].ImageId(), images[2].ImageId()),
                  std::make_pair(images[0].ImageId(), images[3].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[3].ImageId()),
                  std::make_pair(images[2].ImageId(), images[4].ImageId()),
                  std::make_pair(images[2].ImageId(), images[5].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[4].ImageId(), images[5].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[1].ImageId(), images[0].ImageId()),
                  std::make_pair(images[1].ImageId(), images[3].ImageId()),
                  std::make_pair(images[1].ImageId(), images[2].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[3].ImageId(), images[2].ImageId()),
                  std::make_pair(images[3].ImageId(), images[5].ImageId()),
                  std::make_pair(images[3].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[5].ImageId(), images[4].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SequentialPairGenerator, QuadraticRig) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction unused_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 3;
  SynthesizeDataset(
      synthetic_dataset_options, &unused_reconstruction, database.get());
  const std::vector<Image> images = database->ReadAllImages();

  SequentialPairingOptions options;
  options.overlap = 3;
  options.quadratic_overlap = true;
  SequentialPairGenerator generator(options, database);
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId()),
                  std::make_pair(images[0].ImageId(), images[2].ImageId()),
                  std::make_pair(images[0].ImageId(), images[3].ImageId()),
                  std::make_pair(images[0].ImageId(), images[4].ImageId()),
                  std::make_pair(images[0].ImageId(), images[5].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[3].ImageId()),
                  std::make_pair(images[2].ImageId(), images[4].ImageId()),
                  std::make_pair(images[2].ImageId(), images[5].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[4].ImageId(), images[5].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[1].ImageId(), images[0].ImageId()),
                  std::make_pair(images[1].ImageId(), images[3].ImageId()),
                  std::make_pair(images[1].ImageId(), images[2].ImageId()),
                  std::make_pair(images[1].ImageId(), images[5].ImageId()),
                  std::make_pair(images[1].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[3].ImageId(), images[2].ImageId()),
                  std::make_pair(images[3].ImageId(), images[5].ImageId()),
                  std::make_pair(images[3].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[5].ImageId(), images[4].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SequentialPairGenerator, Quadratic) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  SequentialPairingOptions options;
  options.overlap = 3;
  options.quadratic_overlap = true;
  SequentialPairGenerator generator(options, database);
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId()),
                  std::make_pair(images[0].ImageId(), images[2].ImageId()),
                  std::make_pair(images[0].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[1].ImageId(), images[2].ImageId()),
                  std::make_pair(images[1].ImageId(), images[3].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[3].ImageId()),
                  std::make_pair(images[2].ImageId(), images[4].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[3].ImageId(), images[4].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SequentialPairGenerator, LoopDetectionMinIndexDistance) {
  constexpr int kNumImages = 6;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  SequentialPairingOptions options;
  options.overlap = 1;
  options.quadratic_overlap = false;
  options.expand_rig_images = false;
  options.loop_detection = true;
  options.loop_detection_period = 2;
  options.loop_detection_num_images = 2;
  options.loop_detection_min_index_distance = 2;
  options.num_threads = 1;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.txt";
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);

  SequentialPairGenerator generator(options, database);
  for (int i = 0; i < kNumImages; ++i) {
    generator.Next();
  }

  FlatHashMap<image_t, size_t> image_id_to_idx;
  for (size_t i = 0; i < images.size(); ++i) {
    image_id_to_idx.emplace(images[i].ImageId(), i);
  }

  const int num_loop_detection_queries =
      (kNumImages + options.loop_detection_period - 1) /
      options.loop_detection_period;
  for (int i = 0; i < num_loop_detection_queries; ++i) {
    const auto pairs = generator.Next();
    ASSERT_EQ(pairs.size(), options.loop_detection_num_images);
    for (const auto& [image_id1, image_id2] : pairs) {
      const size_t image_idx1 = image_id_to_idx.at(image_id1);
      const size_t image_idx2 = image_id_to_idx.at(image_id2);
      const size_t image_idx_distance = image_idx1 > image_idx2
                                            ? image_idx1 - image_idx2
                                            : image_idx2 - image_idx1;
      EXPECT_GE(image_idx_distance, options.loop_detection_min_index_distance);
    }
  }
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SpatialPairGenerator, Nominal) {
  constexpr int kNumImages = 3;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  PosePrior pose_prior1;
  pose_prior1.corr_data_id = images[0].DataId();
  pose_prior1.position = Eigen::Vector3d(1, 2, 3);
  database->WritePosePrior(pose_prior1);

  PosePrior pose_prior2;
  pose_prior2.corr_data_id = images[1].DataId();
  pose_prior2.position = Eigen::Vector3d(2, 3, 4);
  database->WritePosePrior(pose_prior2);

  PosePrior pose_prior3;
  pose_prior3.corr_data_id = images[2].DataId();
  pose_prior3.position = Eigen::Vector3d(2, 4, 12);
  database->WritePosePrior(pose_prior3);

  SpatialPairingOptions options;
  options.max_num_neighbors = 1;
  options.max_distance = 1000;
  options.ignore_z = false;

  {
    SpatialPairGenerator generator(options, database);

    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  {
    options.ignore_z = true;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[2].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  {
    options.ignore_z = false;
    options.max_distance = 5;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  {
    options.max_num_neighbors = 2;
    options.max_distance = 1000;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId()),
                    std::make_pair(images[0].ImageId(), images[2].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId()),
                    std::make_pair(images[1].ImageId(), images[2].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId()),
                    std::make_pair(images[2].ImageId(), images[0].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }
}

TEST(SpatialPairGenerator, LargeCoordinates) {
  constexpr int kNumImages = 3;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  PosePrior pose_prior1;
  pose_prior1.corr_data_id = images[0].DataId();
  pose_prior1.position =
      Eigen::Vector3d(1, 2, 3) + Eigen::Vector3d::Constant(1e16);
  database->WritePosePrior(pose_prior1);

  PosePrior pose_prior2;
  pose_prior2.corr_data_id = images[1].DataId();
  pose_prior2.position =
      Eigen::Vector3d(2, 3, 4) + Eigen::Vector3d::Constant(1e16);
  database->WritePosePrior(pose_prior2);

  PosePrior pose_prior3;
  pose_prior3.corr_data_id = images[2].DataId();
  pose_prior3.position =
      Eigen::Vector3d(2, 4, 12) + Eigen::Vector3d::Constant(1e16);
  database->WritePosePrior(pose_prior3);

  SpatialPairingOptions options;
  options.max_num_neighbors = 1;
  options.max_distance = 1000;
  options.ignore_z = false;

  SpatialPairGenerator generator(options, database);

  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[1].ImageId(), images[0].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[1].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(SpatialPairGenerator, CentersLargeCoordinatesWithMissingPosePrior) {
  // Verifies that images with missing pose priors do not bias the internal
  // offset applied to position priors during spatial matching, i.e. by
  // including rows of zeros in the average position calculation.

  constexpr int kNumImages = 4;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  // Add pose priors for 3 of the 4 images, with large coordinate values.
  database->ClearPosePriors();

  const Eigen::Vector3d offset(1'600'000, 5'400'000, 100);

  PosePrior pose_prior1;
  pose_prior1.corr_data_id = images[0].DataId();
  pose_prior1.position = offset + Eigen::Vector3d(-1, -2, -3);
  pose_prior1.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
  database->WritePosePrior(pose_prior1);

  PosePrior pose_prior2;
  pose_prior2.corr_data_id = images[1].DataId();
  pose_prior2.position = offset + Eigen::Vector3d(0, 0, 0);
  pose_prior2.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
  database->WritePosePrior(pose_prior2);

  PosePrior pose_prior4;
  pose_prior4.corr_data_id = images[3].DataId();
  pose_prior4.position = offset + Eigen::Vector3d(1, 2, 3);
  pose_prior4.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
  database->WritePosePrior(pose_prior4);

  // Read the position prior data, with the expectation that positions will be
  // centered automatically around a local origin.
  SpatialPairingOptions options;
  options.ignore_z = false;

  auto cache = std::make_shared<FeatureMatcherCache>(
      options.CacheSize(), THROW_CHECK_NOTNULL(database));
  SpatialPairGenerator generator(options, cache);
  const Eigen::RowMajorMatrixXf position_matrix =
      generator.ReadPositionPriorData(*cache);

  // Verify that the missing pose prior did not bias the calculated offset.
  Eigen::RowMajorMatrixXf expected_position_matrix(3, 3);
  expected_position_matrix << -1, -2, -3, 0, 0, 0, 1, 2, 3;
  EXPECT_THAT(position_matrix, EigenMatrixNear(expected_position_matrix));
}

TEST(SpatialPairGenerator, MinNumNeighborsControlsMatchingDistance) {
  constexpr int kNumImages = 4;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const auto images = database->ReadAllImages();

  PosePrior pose_prior1;
  pose_prior1.corr_data_id = images[0].DataId();
  pose_prior1.position = Eigen::Vector3d(1, 1, 2);
  database->WritePosePrior(pose_prior1);

  PosePrior pose_prior2;
  pose_prior2.corr_data_id = images[1].DataId();
  pose_prior2.position = Eigen::Vector3d(1, 2, 3);
  database->WritePosePrior(pose_prior2);

  PosePrior pose_prior3;
  pose_prior3.corr_data_id = images[2].DataId();
  pose_prior3.position = Eigen::Vector3d(2, 3, 4);
  database->WritePosePrior(pose_prior3);

  PosePrior pose_prior4;
  pose_prior4.corr_data_id = images[3].DataId();
  pose_prior4.position = Eigen::Vector3d(2, 4, 12);
  database->WritePosePrior(pose_prior4);

  SpatialPairingOptions options;
  options.ignore_z = false;
  options.max_num_neighbors = kNumImages;
  options.max_distance = 0.0;

  {
    options.min_num_neighbors = 0;
    EXPECT_FALSE(options.Check());
  }
  {
    options.min_num_neighbors = 1;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[3].ImageId(), images[2].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
  }
  {
    options.min_num_neighbors = 2;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId()),
                    std::make_pair(images[0].ImageId(), images[2].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId()),
                    std::make_pair(images[1].ImageId(), images[2].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId()),
                    std::make_pair(images[2].ImageId(), images[0].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[3].ImageId(), images[2].ImageId()),
                    std::make_pair(images[3].ImageId(), images[1].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
  }
  {
    options.min_num_neighbors = 3;
    SpatialPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[0].ImageId(), images[1].ImageId()),
                    std::make_pair(images[0].ImageId(), images[2].ImageId()),
                    std::make_pair(images[0].ImageId(), images[3].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[1].ImageId(), images[0].ImageId()),
                    std::make_pair(images[1].ImageId(), images[2].ImageId()),
                    std::make_pair(images[1].ImageId(), images[3].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[1].ImageId()),
                    std::make_pair(images[2].ImageId(), images[0].ImageId()),
                    std::make_pair(images[2].ImageId(), images[3].ImageId())));
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[3].ImageId(), images[2].ImageId()),
                    std::make_pair(images[3].ImageId(), images[1].ImageId()),
                    std::make_pair(images[3].ImageId(), images[0].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
  }
}

TEST(SpatialPairGenerator, ReadPositionPriorData) {
  {
    constexpr int kNumImages = 3;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position = Eigen::Vector3d(1, 2, 3);
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior3;
    pose_prior3.corr_data_id = images[2].DataId();
    pose_prior3.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior3);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = false;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 3);
  }

  {
    // Test that the position prior data is read correctly when some images
    // don't have a pose prior.

    constexpr int kNumImages = 4;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    database->ClearPosePriors();

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position = Eigen::Vector3d(1, 2, 3);
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior4;
    pose_prior4.corr_data_id = images[3].DataId();
    pose_prior4.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior4);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = false;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 3);
  }

  {
    constexpr int kNumImages = 3;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position =
        Eigen::Vector3d(0, 0, std::numeric_limits<double>::quiet_NaN());
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior3;
    pose_prior3.corr_data_id = images[2].DataId();
    pose_prior3.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior3);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = false;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 2);
  }

  {
    constexpr int kNumImages = 3;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position =
        Eigen::Vector3d(0, 0, std::numeric_limits<double>::quiet_NaN());
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior3;
    pose_prior3.corr_data_id = images[2].DataId();
    pose_prior3.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior3);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = true;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 3);
  }

  {
    constexpr int kNumImages = 3;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position =
        Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::quiet_NaN());
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior3;
    pose_prior3.corr_data_id = images[2].DataId();
    pose_prior3.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior3);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = false;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 2);
  }

  {
    constexpr int kNumImages = 3;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    CreateSyntheticDatabase(kNumImages, *database);
    const std::vector<Image> images = database->ReadAllImages();
    CHECK_EQ(images.size(), kNumImages);

    PosePrior pose_prior1;
    pose_prior1.corr_data_id = images[0].DataId();
    pose_prior1.position =
        Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::quiet_NaN());
    database->WritePosePrior(pose_prior1);

    PosePrior pose_prior2;
    pose_prior2.corr_data_id = images[1].DataId();
    pose_prior2.position = Eigen::Vector3d(2, 3, 4);
    database->WritePosePrior(pose_prior2);

    PosePrior pose_prior3;
    pose_prior3.corr_data_id = images[2].DataId();
    pose_prior3.position = Eigen::Vector3d(2, 4, 12);
    database->WritePosePrior(pose_prior3);

    SpatialPairingOptions options;
    options.max_num_neighbors = 1;
    options.max_distance = 1000;
    options.ignore_z = true;

    auto cache = std::make_shared<FeatureMatcherCache>(
        options.CacheSize(), THROW_CHECK_NOTNULL(database));
    SpatialPairGenerator generator(options, cache);

    Eigen::RowMajorMatrixXf position_matrix =
        generator.ReadPositionPriorData(*cache);
    EXPECT_EQ(position_matrix.rows(), 2);
  }
}

TEST(TransitivePairGenerator, Nominal) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  TwoViewGeometry two_view_geometry;
  two_view_geometry.inlier_matches.resize(10);

  database->ClearTwoViewGeometries();
  database->WriteTwoViewGeometry(
      images[0].ImageId(), images[1].ImageId(), two_view_geometry);
  database->WriteTwoViewGeometry(
      images[0].ImageId(), images[2].ImageId(), two_view_geometry);
  database->WriteTwoViewGeometry(
      images[1].ImageId(), images[3].ImageId(), two_view_geometry);

  TransitivePairingOptions options;
  TransitivePairGenerator generator(options, database);
  const auto pairs1 = generator.Next();
  EXPECT_THAT(pairs1,
              testing::UnorderedElementsAre(
                  std::make_pair(images[1].ImageId(), images[2].ImageId()),
                  std::make_pair(images[0].ImageId(), images[3].ImageId())));
  for (const auto& pair : pairs1) {
    database->WriteTwoViewGeometry(pair.first, pair.second, two_view_geometry);
  }
  EXPECT_THAT(generator.Next(),
              testing::ElementsAre(
                  std::make_pair(images[2].ImageId(), images[3].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(ImportedPairGenerator, Nominal) {
  constexpr int kNumImages = 10;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  ImportedPairingOptions options;
  options.match_list_path = CreateTestDir() / "pairs.txt";

  {
    std::ofstream match_list_file(options.match_list_path);
    match_list_file.close();

    ImportedPairGenerator generator(options, database);
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  {
    std::ofstream match_list_file(options.match_list_path);
    match_list_file << images[2].Name() << " " << images[4].Name() << '\n';
    match_list_file << images[1].Name() << " " << images[3].Name() << '\n';
    match_list_file << images[2].Name() << " " << images[9].Name() << '\n';
    match_list_file.close();

    ImportedPairGenerator generator(options, database);
    EXPECT_THAT(generator.Next(),
                testing::ElementsAre(
                    std::make_pair(images[2].ImageId(), images[4].ImageId()),
                    std::make_pair(images[1].ImageId(), images[3].ImageId()),
                    std::make_pair(images[2].ImageId(), images[9].ImageId())));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }
}

TEST(ExistingMatchedPairGenerator, Nominal) {
  constexpr int kNumImages = 5;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);
  const std::vector<Image> images = database->ReadAllImages();
  CHECK_EQ(images.size(), kNumImages);

  database->ClearMatches();
  database->WriteMatches(
      images[0].ImageId(), images[1].ImageId(), FeatureMatches(1));
  database->WriteMatches(
      images[0].ImageId(), images[2].ImageId(), FeatureMatches(2));
  database->WriteMatches(
      images[1].ImageId(), images[3].ImageId(), FeatureMatches(3));
  database->WriteMatches(
      images[2].ImageId(), images[3].ImageId(), FeatureMatches(0));

  ExistingMatchedPairingOptions options;
  options.batch_size = 2;
  ExistingMatchedPairGenerator generator(options, database);
  EXPECT_THAT(generator.Next(),
              testing::UnorderedElementsAre(
                  std::make_pair(images[0].ImageId(), images[1].ImageId()),
                  std::make_pair(images[0].ImageId(), images[2].ImageId())));
  EXPECT_THAT(generator.Next(),
              testing::UnorderedElementsAre(
                  std::make_pair(images[1].ImageId(), images[3].ImageId())));
  EXPECT_TRUE(generator.Next().empty());
  EXPECT_TRUE(generator.HasFinished());
}

TEST(PreemptivePairGenerator, SelectsOverlappingClustersAndBatching) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 1000, 1000, 1000);
  const camera_t camera_id = database->WriteCamera(camera);

  // Create two disjoint clusters of 4 images each + 1 empty image (9 images),
  // using block_size=3 so diagonal and off-diagonal tiles are both exercised.
  std::vector<image_t> image_ids;
  for (int i = 0; i < 9; ++i) {
    Image image;
    image.SetName("img_" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    image_ids.push_back(database->WriteImage(image));
  }

  // Generate orthogonal-ish unit descriptors for cluster A (0..3) and B (4..7).
  // Put true shared features at large scale (10.0) and noisy distractors at
  // small scale (1.0) so top-scale selection must pick the shared features.
  auto make_cluster_desc = [](int cluster_id, int feat_idx) {
    Eigen::RowVectorXf v = Eigen::RowVectorXf::Zero(128);
    const int base = (cluster_id * 64 + feat_idx * 4) % 128;
    v(base) = 1.0f;
    v((base + 1) % 128) = 0.5f;
    v((base + 2) % 128) = 0.25f;
    v.normalize();
    return v;
  };

  for (int i = 0; i < 8; ++i) {
    const int cluster = i / 4;
    const int kShared = 12;
    const int kDistractors = 30;
    FeatureKeypoints kps;
    FeatureDescriptors desc(
        FeatureExtractorType::SIFT,
        FeatureDescriptorsData::Zero(kShared + kDistractors + 1, 128));
    // 1 zero-norm row at high scale (must be dropped cleanly).
    kps.emplace_back(10.0f, 10.0f, 20.0f, 0.0f);
    // Fine-scale distractors.
    for (int d = 0; d < kDistractors; ++d) {
      kps.emplace_back(20.0f + d, 20.0f, 1.0f, 0.0f);
      desc.data(1 + d, (i * 13 + d * 7) % 128) = 200;
    }
    // Coarse-scale shared descriptors for this cluster.
    for (int s = 0; s < kShared; ++s) {
      kps.emplace_back(50.0f + s, 50.0f, 10.0f + 0.1f * s, 0.0f);
      const Eigen::RowVectorXf v = make_cluster_desc(cluster, s);
      for (int c = 0; c < 128; ++c) {
        desc.data(1 + kDistractors + s, c) =
            static_cast<uint8_t>(std::round(255.0f * v(c)));
      }
    }
    database->WriteKeypoints(image_ids[i], kps);
    database->WriteDescriptors(image_ids[i], desc);
  }
  // Image 8 has zero features.
  database->WriteKeypoints(image_ids[8], FeatureKeypoints());
  database->WriteDescriptors(
      image_ids[8],
      FeatureDescriptors(FeatureExtractorType::SIFT,
                         FeatureDescriptorsData(0, 128)));

  PreemptivePairingOptions options;
  options.num_coarse_features = 16;
  options.max_num_neighbors = 10;
  options.min_num_matches = 6;
  options.min_num_neighbors = 0;
  options.block_size = 3;
  options.batch_size = 5;
  options.num_threads = 4;

  PreemptivePairGenerator gen_mt(options, database);
  std::vector<std::pair<image_t, image_t>> pairs_mt;
  int num_batches = 0;
  while (!gen_mt.HasFinished()) {
    const auto batch = gen_mt.Next();
    EXPECT_LE(batch.size(), static_cast<size_t>(options.batch_size));
    pairs_mt.insert(pairs_mt.end(), batch.begin(), batch.end());
    ++num_batches;
  }
  EXPECT_EQ(num_batches, 3);       // 12 pairs / batch_size 5 -> 5, 5, 2.
  EXPECT_EQ(pairs_mt.size(), 12);  // C(4,2) + C(4,2) = 12 within-cluster pairs.

  for (const auto& [id1, id2] : pairs_mt) {
    EXPECT_LT(id1, id2);
    // Cluster A is ids 1..4, cluster B is ids 5..8, empty is id 9.
    EXPECT_NE(id1, image_ids[8]);
    EXPECT_NE(id2, image_ids[8]);
    EXPECT_EQ((id1 - 1) / 4, (id2 - 1) / 4);
  }

  // Reset reproduces exact same sequence, and 1-thread output matches 4-thread.
  gen_mt.Reset();
  EXPECT_EQ(gen_mt.AllPairs(), pairs_mt);

  options.num_threads = 1;
  PreemptivePairGenerator gen_st(options, database);
  EXPECT_EQ(gen_st.AllPairs(), pairs_mt);
}

TEST(PreemptivePairGenerator, FloatNeuralDescriptorsAndOptionsCheck) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 1000, 1000, 1000);
  const camera_t camera_id = database->WriteCamera(camera);

  std::vector<image_t> image_ids;
  for (int i = 0; i < 4; ++i) {
    Image image;
    image.SetName("aliked_" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    image_ids.push_back(database->WriteImage(image));
  }

  // Pairs (0,1) share first 10 float ALIKED descriptors (all scale=1.0),
  // pairs (2,3) share a disjoint set of 10 descriptors.
  for (int i = 0; i < 4; ++i) {
    const int cluster = i / 2;
    FeatureKeypoints kps(20);
    FeatureDescriptorsFloatData fdata =
        FeatureDescriptorsFloatData::Zero(20, 128);
    for (int f = 0; f < 10; ++f) {
      kps[f] = FeatureKeypoint(10.0f + f, 10.0f, 1.0f, 0.0f);
      fdata(f, cluster * 64 + f * 3) = 1.0f;
      fdata(f, cluster * 64 + f * 3 + 1) = 0.4f;
    }
    for (int f = 10; f < 20; ++f) {
      kps[f] = FeatureKeypoint(50.0f + f, 50.0f, 1.0f, 0.0f);
      fdata(f, (i * 19 + f * 5) % 128) = 1.0f;
    }
    database->WriteKeypoints(image_ids[i], kps);
    database->WriteDescriptors(
        image_ids[i],
        FeatureDescriptorsFloat(FeatureExtractorType::ALIKED_N32, fdata)
            .ToBytes());
  }

  PreemptivePairingOptions options;
  options.num_coarse_features = 10;  // Tie-break by index keeps first 10!
  options.max_num_neighbors = 2;
  options.min_num_matches = 5;
  options.min_num_neighbors = 0;
  PreemptivePairGenerator generator(options, database);
  EXPECT_THAT(generator.AllPairs(),
              testing::ElementsAre(std::make_pair(image_ids[0], image_ids[1]),
                                   std::make_pair(image_ids[2], image_ids[3])));

  PreemptivePairingOptions bad_options;
  bad_options.min_num_neighbors = bad_options.max_num_neighbors + 1;
  EXPECT_FALSE(bad_options.Check());
}

TEST(PreemptivePairGenerator, EdgeCasesRankingFilterAndCancellation) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 1000, 1000, 1000);
  const camera_t camera_id = database->WriteCamera(camera);

  std::vector<image_t> ids;
  for (int i = 0; i < 6; ++i) {
    Image image;
    image.SetName("edge_" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    ids.push_back(database->WriteImage(image));
  }

  auto write_float_desc = [&](image_t id,
                              const std::vector<Eigen::RowVectorXf>& rows) {
    FeatureKeypoints kps(rows.size());
    FeatureDescriptorsFloatData fdata(rows.size(), 16);
    for (size_t r = 0; r < rows.size(); ++r) {
      kps[r] = FeatureKeypoint(1.0f + r, 1.0f, 1.0f, 0.0f);
      fdata.row(r) = rows[r];
    }
    database->WriteKeypoints(id, kps);
    database->WriteDescriptors(
        id,
        FeatureDescriptorsFloat(FeatureExtractorType::ALIKED_N32, fdata)
            .ToBytes());
  };

  auto basis = [](int idx, float sign = 1.0f) {
    Eigen::RowVectorXf v = Eigen::RowVectorXf::Zero(16);
    v(idx) = sign;
    return v;
  };

  // Image 0 has 6 basis features (0..5).
  // Image 1 shares 5 of them (0..4) -> 5 votes with image 0.
  // Image 2 shares 2 of them (0..1) -> 2 votes with image 0 (and 2 with 1).
  // Image 3 has exact DUPLICATE copies of basis(0) -> 0 votes (ratio rejects!).
  // Image 4 has single antipodal feature -basis(15), Image 5 has +basis(15):
  //   at max_distance == 2.0 (inclusive), singleton (4, 5) must match (1 vote)!
  write_float_desc(
      ids[0], {basis(0), basis(1), basis(2), basis(3), basis(4), basis(5)});
  write_float_desc(ids[1], {basis(0), basis(1), basis(2), basis(3), basis(4)});
  write_float_desc(ids[2], {basis(0), basis(1), basis(10)});
  write_float_desc(ids[3], {basis(0), basis(0)});
  write_float_desc(ids[4], {basis(15, -1.0f)});
  write_float_desc(ids[5], {basis(15, 1.0f)});

  // Verify duplicate rejection, top-1 selection, weak-neighbor fallback, and
  // antipodal distance == 2.0 boundary.
  {
    PreemptivePairingOptions opts;
    opts.num_coarse_features = 16;
    opts.max_num_neighbors = 1;
    opts.min_num_matches = 4;
    opts.min_num_neighbors = 1;
    opts.max_distance = 2.0;
    opts.num_threads = 1;
    PreemptivePairGenerator gen(opts, database);
    // Image 0 picks 1 (5 votes); Image 1 picks 0 (5 votes);
    // Image 2 picks 0 (2 votes via tie-break over 1, kept by
    // min_num_neighbors); Image 3 has 0 votes (duplicates rejected!); Image 4 &
    // 5 pick each other (1 vote at distance 2.0).
    EXPECT_THAT(gen.AllPairs(),
                testing::ElementsAre(std::make_pair(ids[0], ids[1]),
                                     std::make_pair(ids[0], ids[2]),
                                     std::make_pair(ids[4], ids[5])));
  }

  // Verify image_pair_filter excludes (ids[0], ids[1]) BEFORE consuming
  // image 0's max_num_neighbors = 1 budget, so image 0 selects ids[2] instead.
  {
    PreemptivePairingOptions opts;
    opts.num_coarse_features = 16;
    opts.max_num_neighbors = 1;
    opts.min_num_matches = 1;
    opts.min_num_neighbors = 0;
    opts.max_distance = 0.7;
    auto filter = [&](image_t a, image_t b) {
      return !((a == ids[0] && b == ids[1]) || (a == ids[1] && b == ids[0]));
    };
    PreemptivePairGenerator gen(opts, database, filter);
    EXPECT_THAT(gen.AllPairs(),
                testing::ElementsAre(std::make_pair(ids[0], ids[2]),
                                     std::make_pair(ids[1], ids[2])));
  }

  // Verify cancellation callback stops generation and produces no pairs.
  {
    PreemptivePairingOptions opts;
    opts.num_threads = 2;
    PreemptivePairGenerator gen(
        opts, database, /*image_pair_filter=*/{}, []() { return true; });
    EXPECT_TRUE(gen.HasFinished());
    EXPECT_TRUE(gen.Next().empty());
  }
}

}  // namespace
}  // namespace colmap
