// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/index.h"

#include "colmap/feature/utils.h"
#include "colmap/math/random.h"

#if defined(COLMAP_METAL_ENABLED)
#include "colmap/feature/index_metal.h"
#endif

#include <gtest/gtest.h>
#include <omp.h>

namespace colmap {
namespace {

FeatureDescriptorsFloat CreateRandomFeatureDescriptors(
    const FeatureExtractorType type, const size_t num_features) {
  FeatureDescriptorsFloat descriptors;
  descriptors.type = type;
  descriptors.data.resize(num_features, 128);
  for (size_t i = 0; i < num_features; ++i) {
    for (size_t j = 0; j < 128; ++j) {
      descriptors.data(i, j) = std::pow(RandomUniformReal(0.0f, 1.0f), 2);
    }
  }
  L2NormalizeFeatureDescriptors(&descriptors.data);
  if (type == FeatureExtractorType::SIFT) {
    // Mimic the real SIFT pipeline: convert to uint8 [0,255] then back to
    // float. This ensures values are integer-valued floats in [0, 255],
    // which is required for QT_8bit_direct quantization.
    descriptors.data =
        FeatureDescriptorsToUnsignedByte(descriptors.data).cast<float>();
  }
  return descriptors;
}

struct FeatureDescriptorIndexTestParams {
  FeatureDescriptorIndex::Type index_type;
  FeatureExtractorType extractor_type;
  int num_descriptors;
};

class ParameterizedFeatureDescriptorIndexTests
    : public ::testing::TestWithParam<FeatureDescriptorIndexTestParams> {};

TEST_P(ParameterizedFeatureDescriptorIndexTests, Nominal) {
  const auto& params = GetParam();

#if defined(COLMAP_METAL_ENABLED)
  if (params.index_type == FeatureDescriptorIndex::Type::METAL &&
      !IsMetalFeatureDescriptorIndexAvailable()) {
    GTEST_SKIP() << "No Metal device available";
  }
#endif

  std::unique_ptr<FeatureDescriptorIndex> index;
  try {
    index = FeatureDescriptorIndex::Create(params.index_type);
  } catch (const std::runtime_error& e) {
    GTEST_SKIP() << "Skipping test due to: " << e.what();
  }

  EXPECT_NE(index, nullptr);

  const FeatureDescriptorsFloat index_descriptors =
      CreateRandomFeatureDescriptors(params.extractor_type,
                                     params.num_descriptors);
  const FeatureDescriptorsFloat& query_descriptors = index_descriptors;
  index->Build(index_descriptors);

  Eigen::RowMajorMatrixXi indices;
  Eigen::RowMajorMatrixXf distances;
  index->Search(/*num_neighbors=*/1, query_descriptors, indices, distances);

  ASSERT_EQ(indices.rows(), query_descriptors.data.rows());
  ASSERT_EQ(indices.cols(), 1);
  ASSERT_EQ(distances.rows(), query_descriptors.data.rows());
  ASSERT_EQ(distances.cols(), 1);

  for (int i = 0; i < query_descriptors.data.rows(); ++i) {
    EXPECT_EQ(indices(i, 0), i);
    EXPECT_NEAR(distances(i, 0), 0, 1e-6);
  }

  index->Search(/*num_neighbors=*/2, query_descriptors, indices, distances);
  ASSERT_EQ(indices.rows(), query_descriptors.data.rows());
  ASSERT_EQ(indices.cols(), 2);
  ASSERT_EQ(distances.rows(), query_descriptors.data.rows());
  ASSERT_EQ(distances.cols(), 2);

  for (int i = 0; i < query_descriptors.data.rows(); ++i) {
    EXPECT_EQ(indices(i, 0), i);
    EXPECT_NEAR(distances(i, 0), 0, 1e-6);
    EXPECT_NE(indices(i, 1), i);
    EXPECT_NEAR(distances(i, 1),
                (query_descriptors.data.row(i) -
                 index_descriptors.data.row(indices(i, 1)))
                    .squaredNorm(),
                1e-6);
  }

  // The Metal index supports at most 8 neighbors.
  if (params.index_type != FeatureDescriptorIndex::Type::METAL) {
    index->Search(/*num_neighbors=*/index_descriptors.data.rows() + 1,
                  query_descriptors,
                  indices,
                  distances);
    ASSERT_EQ(indices.rows(), query_descriptors.data.rows());
    ASSERT_EQ(indices.cols(), index_descriptors.data.rows());
    ASSERT_EQ(distances.rows(), query_descriptors.data.rows());
    ASSERT_EQ(distances.cols(), index_descriptors.data.rows());
  }

  FeatureDescriptorsFloat empty_queries;
  empty_queries.type = params.extractor_type;
  empty_queries.data.resize(0, query_descriptors.data.cols());
  index->Search(/*num_neighbors=*/2, empty_queries, indices, distances);
  EXPECT_EQ(indices.size(), 0);
  EXPECT_EQ(distances.size(), 0);
}

TEST(FeatureDescriptorIndexTests, TypeMismatch) {
  constexpr int kNumDescriptors = 100;

  std::unique_ptr<FeatureDescriptorIndex> index;
  try {
    index = FeatureDescriptorIndex::Create(FeatureDescriptorIndex::Type::FAISS);
  } catch (const std::runtime_error& e) {
    GTEST_SKIP() << "Skipping test due to: " << e.what();
  }
  ASSERT_NE(index, nullptr);

  // Prepare SIFT descriptors for index build.
  FeatureDescriptorsFloat sift_desc = CreateRandomFeatureDescriptors(
      FeatureExtractorType::SIFT, kNumDescriptors);

  // Prepare descriptors with a different type.
  FeatureDescriptorsFloat aliked_desc = CreateRandomFeatureDescriptors(
      FeatureExtractorType::ALIKED_N16ROT, kNumDescriptors);

  // Build should throw when descriptor types are inconsistent.
  index->Build(aliked_desc);

  // Build correctly with SIFT so we can test Query mismatch.
  index->Build(sift_desc);

  // Query should throw when descriptor types are inconsistent.
  Eigen::RowMajorMatrixXi indices;
  Eigen::RowMajorMatrixXf distances;
  EXPECT_THROW(index->Search(
                   /*num_neighbors=*/1, aliked_desc, indices, distances),
               std::invalid_argument);
}

std::vector<FeatureDescriptorIndexTestParams>
GetFeatureDescriptorIndexTestParams() {
  std::vector<FeatureDescriptorIndexTestParams> params = {
      {FeatureDescriptorIndex::Type::FAISS, FeatureExtractorType::SIFT, 100},
      {FeatureDescriptorIndex::Type::FAISS, FeatureExtractorType::SIFT, 1000},
      {FeatureDescriptorIndex::Type::FAISS,
       FeatureExtractorType::ALIKED_N16ROT,
       100},
      {FeatureDescriptorIndex::Type::FAISS,
       FeatureExtractorType::ALIKED_N16ROT,
       1000},
  };
#if defined(COLMAP_METAL_ENABLED)
  params.push_back(
      {FeatureDescriptorIndex::Type::METAL, FeatureExtractorType::SIFT, 100});
  params.push_back(
      {FeatureDescriptorIndex::Type::METAL, FeatureExtractorType::SIFT, 1000});
  params.push_back({FeatureDescriptorIndex::Type::METAL,
                    FeatureExtractorType::ALIKED_N16ROT,
                    100});
  params.push_back({FeatureDescriptorIndex::Type::METAL,
                    FeatureExtractorType::ALIKED_N16ROT,
                    1000});
#endif
  return params;
}

INSTANTIATE_TEST_SUITE_P(
    FeatureDescriptorIndexTests,
    ParameterizedFeatureDescriptorIndexTests,
    ::testing::ValuesIn(GetFeatureDescriptorIndexTestParams()));

}  // namespace
}  // namespace colmap
