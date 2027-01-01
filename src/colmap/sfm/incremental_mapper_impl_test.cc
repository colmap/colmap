// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/incremental_mapper_impl.h"

#include <algorithm>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(IncrementalMapperImpl, FindStructureLessImagesWithoutTriangulatedPoints) {
  Reconstruction reconstruction;
  reconstruction.AddCameraWithTrivialRig(
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 100, 100, 100));
  auto graph = std::make_shared<CorrespondenceGraph>();
  for (image_t image_id = 1; image_id <= 4; ++image_id) {
    Image image;
    image.SetImageId(image_id);
    image.SetCameraId(1);
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(10, Eigen::Vector2d::Zero()));
    if (image_id <= 2) {
      reconstruction.AddImageWithTrivialFrame(std::move(image), Rigid3d());
    } else {
      reconstruction.AddImageWithTrivialFrame(std::move(image));
    }
    graph->AddImage(image_id, 10);
  }
  const auto add_matches =
      [&](image_t image_id1, image_t image_id2, int count) {
        TwoViewGeometry geometry;
        for (int i = 0; i < count; ++i) {
          geometry.inlier_matches.emplace_back(i, i);
        }
        graph->AddTwoViewGeometry(image_id1, image_id2, geometry);
      };
  add_matches(1, 3, 5);
  add_matches(2, 3, 5);
  add_matches(1, 4, 9);
  graph->Finalize();
  ObservationManager obs_manager(reconstruction, graph);

  IncrementalMapper::Options options;
  options.abs_pose_min_num_inliers = 5;
  FlatHashMap<image_t, size_t> num_reg_trials;
  const FlatHashSet<frame_t> filtered_frames;
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(3), 10);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(4), 9);

  EXPECT_TRUE(IncrementalMapperImpl::FindNextImages(
                  options, obs_manager, filtered_frames, num_reg_trials, false)
                  .empty());
  EXPECT_EQ(IncrementalMapperImpl::FindNextImages(
                options, obs_manager, filtered_frames, num_reg_trials, true),
            std::vector<image_t>{3});

  num_reg_trials[3] = options.max_reg_trials;
  EXPECT_TRUE(IncrementalMapperImpl::FindNextImages(
                  options, obs_manager, filtered_frames, num_reg_trials, true)
                  .empty());

  // The ordinary path still selects the image once it sees enough 3D points.
  for (point2D_t point2D_idx = 0; point2D_idx < 5; ++point2D_idx) {
    Track track;
    track.AddElement(1, point2D_idx);
    track.AddElement(2, point2D_idx);
    reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), std::move(track));
  }
  ObservationManager triangulated_obs_manager(reconstruction, graph);
  num_reg_trials.clear();
  EXPECT_EQ(triangulated_obs_manager.NumVisiblePoints3D(3), 5);
  EXPECT_EQ(triangulated_obs_manager.NumVisiblePoints3D(4), 5);
  auto image_ids =
      IncrementalMapperImpl::FindNextImages(options,
                                            triangulated_obs_manager,
                                            filtered_frames,
                                            num_reg_trials,
                                            false);
  std::sort(image_ids.begin(), image_ids.end());
  EXPECT_EQ(image_ids, (std::vector<image_t>{3, 4}));
}

}  // namespace
}  // namespace colmap
