// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction_pruning.h"

#include "colmap/scene/synthetic.h"
#include "colmap/util/eigen_alignment.h"

#include <Eigen/Geometry>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(FindRedundantPoints3D, Empty) {
  Reconstruction reconstruction;
  EXPECT_THAT(FindRedundantPoints3D(/*min_coverage_gain=*/0, reconstruction),
              testing::IsEmpty());
}

TEST(FindRedundantPoints3D, VaryingCoverageGain) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.track_length = 5;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Give every point the same coverage so the number selected at each
  // threshold is independent of random image-tile occupancy.
  for (const auto& [image_id, _] : reconstruction.Images()) {
    Image& image = reconstruction.Image(image_id);
    for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
         ++point2D_idx) {
      image.Point2D(point2D_idx).xy = Eigen::Vector2d(
          image.CameraPtr()->width / 2., image.CameraPtr()->height / 2.);
    }
  }

  EXPECT_THAT(FindRedundantPoints3D(/*min_coverage_gain=*/0, reconstruction),
              testing::IsEmpty());
  for (const auto& [min_coverage_gain, expected_num_redundant_points3D] :
       std::vector<std::pair<double, size_t>>{
           {0.1, 92}, {0.4, 98}, {0.7, 99}, {10.0, 100}}) {
    const std::vector<point3D_t> redundant_point3D_ids =
        FindRedundantPoints3D(min_coverage_gain, reconstruction);
    EXPECT_EQ(redundant_point3D_ids.size(), expected_num_redundant_points3D);
  }
}

TEST(FindRedundantPoints3D, VaryingTrackLength) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 5;
  synthetic_dataset_options.num_points2D_without_point3D = 0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  std::vector<point3D_t> expected_redundant_point3D_ids;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    const auto track_el = point3D.track.Element(0);
    reconstruction.Image(track_el.image_id)
        .ResetPoint3DForPoint2D(track_el.point2D_idx);
    reconstruction.Point3D(point3D_id).track.DeleteElement(0);
    expected_redundant_point3D_ids.push_back(point3D_id);
    EXPECT_THAT(
        FindRedundantPoints3D(/*min_coverage_gain=*/0.1, reconstruction),
        testing::UnorderedElementsAreArray(expected_redundant_point3D_ids));
  }
}

TEST(FindRedundantPoints3D, VaryingSpatialDistribution) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 4;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 4;
  synthetic_dataset_options.num_points2D_without_point3D = 0;
  // Ensure all cameras in the rig have identical poses.
  synthetic_dataset_options.sensor_from_rig_translation_stddev = 0.0;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 0.0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Generate a synthetic dataset where all points are identically distributed
  // in a circle around the camera center, i.e., each of them has the same
  // coverage.
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CHECK_EQ(point3D.track.Length(),
             synthetic_dataset_options.num_cameras_per_rig);
    for (int i = 0; i < synthetic_dataset_options.num_cameras_per_rig; ++i) {
      const auto& track_el = point3D.track.Element(i);
      auto& point2D =
          reconstruction.Image(track_el.image_id).Point2D(track_el.point2D_idx);
      const double angle = EIGEN_PI / 4 + i * EIGEN_PI / 2;
      const double radius =
          0.25 * std::sqrt(synthetic_dataset_options.camera_width *
                               synthetic_dataset_options.camera_width +
                           synthetic_dataset_options.camera_height *
                               synthetic_dataset_options.camera_height);
      point2D.xy =
          Eigen::Vector2d(std::sin(angle) * radius +
                              synthetic_dataset_options.camera_width / 2.,
                          std::cos(angle) * radius +
                              synthetic_dataset_options.camera_height / 2.);
    }
  }

  auto get_point2D = [&reconstruction](point3D_t point3D_id,
                                       int track_el_idx) -> Point2D& {
    const auto& track_el =
        reconstruction.Point3D(point3D_id).track.Element(track_el_idx);
    return reconstruction.Image(track_el.image_id)
        .Point2D(track_el.point2D_idx);
  };

  // Make sure point 3 has the largest coverage and selected first.
  reconstruction.Point3D(3).track.AddElement(1, 4);
  Point2D point2D;
  point2D.xy = Eigen::Vector2d::Zero();
  point2D.point3D_id = 3;
  reconstruction.Image(1).Points2D().push_back(point2D);

  // Make sure point 1 has larger coverage gain by moving it to another
  // tile, while point 2 and 4 have redundant and thus smaller coverage.
  get_point2D(1, 0).xy *= 2;
  EXPECT_THAT(FindRedundantPoints3D(/*min_coverage_gain=*/0.6, reconstruction),
              testing::UnorderedElementsAre(2, 4));

  // Now change point 2 to have redundant coverage with point 1 and point 4 to
  // have unique coverage.
  get_point2D(2, 0).xy *= 2;
  get_point2D(4, 2).xy *= 2;
  EXPECT_THAT(FindRedundantPoints3D(/*min_coverage_gain=*/0.6, reconstruction),
              testing::UnorderedElementsAre(1, 2));
}

TEST(FindRedundantPoints3D, LargeTileCountFallbackAndDeterminism) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 1200;
  synthetic_dataset_options.track_length = 2;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Place all observations in the same tile so selection count exceeds the
  // precomputed 1024-entry lookup table when min_coverage_gain == 0.
  for (const auto& [image_id, _] : reconstruction.Images()) {
    Image& image = reconstruction.Image(image_id);
    for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
         ++point2D_idx) {
      image.Point2D(point2D_idx).xy = Eigen::Vector2d(
          image.CameraPtr()->width / 2., image.CameraPtr()->height / 2.);
    }
  }

  EXPECT_THAT(FindRedundantPoints3D(/*min_coverage_gain=*/0.0, reconstruction),
              testing::IsEmpty());

  const auto run1 =
      FindRedundantPoints3D(/*min_coverage_gain=*/0.05, reconstruction);
  const auto run2 =
      FindRedundantPoints3D(/*min_coverage_gain=*/0.05, reconstruction);
  EXPECT_FALSE(run1.empty());
  EXPECT_LT(run1.size(), reconstruction.NumPoints3D());
  EXPECT_EQ(run1, run2);
}

}  // namespace
}  // namespace colmap
