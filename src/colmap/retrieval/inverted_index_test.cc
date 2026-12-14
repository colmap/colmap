// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/retrieval/inverted_index.h"

#include <gtest/gtest.h>

namespace colmap {
namespace retrieval {
namespace {

using Index = InvertedIndex<uint8_t, 128, 64>;

TEST(InvertedIndex, QueryRepeatedFeatures) {
  Index index;
  index.Initialize(2);
  Index::DescType training(10, 128);
  Index::WordIds training_words(10, 1);
  for (int i = 0; i < 10; ++i) {
    training.row(i).setConstant(i * 20);
    training_words(i) = i / 5;
  }
  index.ComputeHammingEmbedding(training, training_words);
  const Index::DescType descriptor = training.row(0);
  index.AddEntry(3, 0, 0, descriptor, {});
  index.AddEntry(7, 1, 0, Index::DescType(training.row(9)), {});
  index.Finalize();

  std::vector<ImageScore> scores;
  Index::WordIds words(1, 1);
  words(0) = 0;
  index.Query(descriptor, words, &scores);
  ASSERT_EQ(scores.size(), 1);
  EXPECT_EQ(scores[0].image_id, 3);
  EXPECT_FLOAT_EQ(scores[0].score, 1.0f);

  // Reusing a projection buffer must retain each feature's contribution.
  Index::DescType descriptors(4, 128);
  descriptors.row(0) = training.row(0);
  descriptors.row(1) = training.row(9);
  descriptors.row(2) = training.row(0);
  descriptors.row(3) = training.row(9);
  words.resize(4, 1);
  words << 0, 1, 0, Index::kInvalidWordId;
  index.Query(descriptors, words, &scores);
  ASSERT_EQ(scores.size(), 2);
  EXPECT_EQ(scores[0].image_id, 3);
  EXPECT_EQ(scores[1].image_id, 7);
  EXPECT_FLOAT_EQ(scores[0].score, 2.0f / std::sqrt(3.0f));
  EXPECT_FLOAT_EQ(scores[1].score, 1.0f / std::sqrt(3.0f));

  descriptors.resize(0, 128);
  words.resize(0, 1);
  index.Query(descriptors, words, &scores);
  EXPECT_TRUE(scores.empty());
}

}  // namespace
}  // namespace retrieval
}  // namespace colmap
