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
    std::vector<std::pair<image_t, image_t>> all_pairs;
    while (!generator.HasFinished()) {
      const auto pairs = generator.Next();
      all_pairs.insert(all_pairs.end(), pairs.begin(), pairs.end());
    }
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
    EXPECT_GT(all_pairs.size(), 0u);
    EXPECT_LE(all_pairs.size(),
              static_cast<size_t>(kNumImages * (kNumImages - 1) / 2));
    // All pairs are non-self and globally unique as unordered pairs.
    FlatHashSet<image_pair_t> unique_pairs;
    for (const auto& [id1, id2] : all_pairs) {
      EXPECT_NE(id1, id2);
      EXPECT_TRUE(unique_pairs.insert(ImagePairToPairId(id1, id2)).second);
    }

    // Reset() cleanly replays the same generator.
    generator.Reset();
    EXPECT_FALSE(generator.HasFinished());
    EXPECT_EQ(generator.AllPairs().size(), all_pairs.size());
  }

  {
    options.num_images = 100;
    VocabTreePairGenerator generator(options, database);
    const auto all_pairs = generator.AllPairs();
    EXPECT_EQ(all_pairs.size(),
              static_cast<size_t>(kNumImages * (kNumImages - 1) / 2));
    EXPECT_TRUE(generator.Next().empty());
    EXPECT_TRUE(generator.HasFinished());
  }

  // Zero-thread config normalizes queue capacity and does not deadlock.
  {
    options.num_images = 3;
    options.num_threads = 0;
    VocabTreePairGenerator generator(options, database);
    EXPECT_GT(generator.AllPairs().size(), 0u);
  }
}

TEST(VocabTreePairGenerator, BatchesRespectCacheSizeAndMidStreamReset) {
  constexpr int kNumImages = 12;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(kNumImages, *database);

  VocabTreePairingOptions options;
  options.num_images = 2;  // CacheSize() == 10 < kNumImages -> multiple batches
  options.num_threads = 1;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.bin";
  // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.VirtualCall)
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);

  VocabTreePairGenerator generator(options, database);
  size_t num_batches = 0;
  FlatHashSet<image_pair_t> full_pairs;
  while (!generator.HasFinished()) {
    const auto batch = generator.Next();
    ++num_batches;
    FlatHashSet<image_t> batch_images;
    for (const auto& [id1, id2] : batch) {
      batch_images.insert(id1);
      batch_images.insert(id2);
      EXPECT_TRUE(full_pairs.insert(ImagePairToPairId(id1, id2)).second);
    }
    EXPECT_LE(batch_images.size(), options.CacheSize());
  }
  EXPECT_GE(num_batches, 2u);

  // Mid-stream Reset() drains in-flight work and reproduces the full pair set.
  generator.Reset();
  EXPECT_FALSE(generator.Next().empty());
  EXPECT_FALSE(generator.HasFinished());
  generator.Reset();
  FlatHashSet<image_pair_t> replayed_pairs;
  for (const auto& [id1, id2] : generator.AllPairs()) {
    replayed_pairs.insert(ImagePairToPairId(id1, id2));
  }
  EXPECT_EQ(replayed_pairs, full_pairs);

  // Destroying a partially consumed generator tears down workers cleanly.
  generator.Reset();
  EXPECT_FALSE(generator.Next().empty());
}

TEST(VocabTreePairGenerator, SkipsImagesWithoutDescriptors) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(/*num_images=*/4, *database);
  Image missing_desc_image;
  missing_desc_image.SetName("missing_desc.jpg");
  missing_desc_image.SetCameraId(database->ReadAllImages().front().CameraId());
  const image_t missing_id = database->WriteImage(missing_desc_image);

  VocabTreePairingOptions options;
  options.num_images = 3;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.bin";
  // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.VirtualCall)
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);

  {
    VocabTreePairGenerator generator(options, database);
    const auto pairs = generator.AllPairs();
    EXPECT_GT(pairs.size(), 0u);
    for (const auto& [id1, id2] : pairs) {
      EXPECT_NE(id1, missing_id);
      EXPECT_NE(id2, missing_id);
    }
  }

  database->ClearDescriptors();
  {
    VocabTreePairGenerator generator(options, database);
    EXPECT_TRUE(generator.HasFinished());
    EXPECT_TRUE(generator.Next().empty());
  }
}

TEST(VocabTreePairGenerator, SkipsImagesWithoutDescriptors) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  CreateSyntheticDatabase(/*num_images=*/4, *database);
  Image missing_desc_image;
  missing_desc_image.SetName("missing_desc.jpg");
  missing_desc_image.SetCameraId(database->ReadAllImages().front().CameraId());
  const image_t missing_id = database->WriteImage(missing_desc_image);

  VocabTreePairingOptions options;
  options.num_images = 3;
  options.vocab_tree_path = CreateTestDir() / "vocab_tree.bin";
  // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.VirtualCall)
  CreateSyntheticVisualIndex()->Write(options.vocab_tree_path);

  {
    VocabTreePairGenerator generator(options, database);
    size_t total_pairs = 0;
    while (!generator.HasFinished()) {
      for (const auto& [id1, id2] : generator.Next()) {
        EXPECT_NE(id1, missing_id);
        EXPECT_NE(id2, missing_id);
        ++total_pairs;
      }
    }
    EXPECT_EQ(total_pairs, 4u * 3u);
  }

  // All-descriptorless database finishes immediately without scheduling
  // queries.
  database->ClearDescriptors();
  {
    VocabTreePairGenerator generator(options, database);
    EXPECT_TRUE(generator.HasFinished());
    EXPECT_TRUE(generator.Next().empty());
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

  // Query a set of images where the pair filter throws on one image. Even so,
  // the generator must not deadlock and must finish cleanly (GH #4456).
  std::vector<image_t> query_image_ids;
  query_image_ids.reserve(images.size());
  for (const auto& image : images) {
    query_image_ids.push_back(image.ImageId());
  }
  const image_t failing_image_id = images.back().ImageId();
  VocabTreePairGenerator generator(
      options,
      database,
      query_image_ids,
      [failing_image_id](const image_t id1, const image_t /*id2*/) {
        if (id1 == failing_image_id) {
          throw std::runtime_error("simulated query failure");
        }
        return true;
      });
  while (!generator.HasFinished()) {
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

  size_t total_loop_pairs = 0;
  while (!generator.HasFinished()) {
    const auto pairs = generator.Next();
    total_loop_pairs += pairs.size();
    for (const auto& [image_id1, image_id2] : pairs) {
      const size_t image_idx1 = image_id_to_idx.at(image_id1);
      const size_t image_idx2 = image_id_to_idx.at(image_id2);
      const size_t image_idx_distance = image_idx1 > image_idx2
                                            ? image_idx1 - image_idx2
                                            : image_idx2 - image_idx1;
      EXPECT_GE(image_idx_distance, options.loop_detection_min_index_distance);
    }
  }
  EXPECT_GT(total_loop_pairs, 0u);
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

}  // namespace
}  // namespace colmap
