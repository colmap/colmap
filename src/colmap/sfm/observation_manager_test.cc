// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/observation_manager.h"

#include "colmap/math/random_eigen.h"
#include "colmap/util/hash_containers.h"

#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

void GenerateReconstruction(const image_t num_images,
                            Reconstruction& reconstruction) {
  const size_t kNumPoints2D = 10;

  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 1, 1);
  reconstruction.AddCameraWithTrivialRig(camera);

  for (image_t image_id = 1; image_id <= num_images; ++image_id) {
    Image image;
    image.SetImageId(image_id);
    image.SetCameraId(camera.camera_id);
    image.SetName("image" + std::to_string(image_id));
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(kNumPoints2D, Eigen::Vector2d::Zero()));
    reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  }
}

TEST(ObservationManager, Print) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  std::ostringstream stream;
  stream << obs_manager;
  EXPECT_EQ(stream.str(),
            "ObservationManager(reconstruction=Reconstruction(num_rigs=1, "
            "num_cameras=1, num_frames=2, num_reg_frames=2, num_images=2, "
            "num_points3D=0), correspondence_graph=null)");
}

TEST(ObservationManager, FilterPoints3D) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterPoints3D(0.0, 0.0, FlatHashSet<point3D_t>{}), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterPoints3D(
                0.0, 0.0, FlatHashSet<point3D_t>{point3D_id1 + 1}),
            0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(
      obs_manager.FilterPoints3D(0.0, 0.0, FlatHashSet<point3D_t>{point3D_id1}),
      2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id2 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id2, TrackElement(1, 0));
  EXPECT_EQ(
      obs_manager.FilterPoints3D(0.0, 0.0, FlatHashSet<point3D_t>{point3D_id2}),
      1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id3 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.5, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id3, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id3, TrackElement(2, 0));
  EXPECT_EQ(
      obs_manager.FilterPoints3D(0.0, 0.0, FlatHashSet<point3D_t>{point3D_id3}),
      0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterPoints3D(
                0.0, 1e-3, FlatHashSet<point3D_t>{point3D_id3}),
            2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id4 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.6, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id4, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id4, TrackElement(2, 0));
  EXPECT_EQ(
      obs_manager.FilterPoints3D(0.1, 0.0, FlatHashSet<point3D_t>{point3D_id4}),
      0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterPoints3D(
                0.09, 0.0, FlatHashSet<point3D_t>{point3D_id4}),
            2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(ObservationManager, FindPoints3DWithSmallTriangulationAngle) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), Track());
  reconstruction.AddObservation(point3D_id, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id, TrackElement(2, 0));

  ObservationManager obs_manager(reconstruction);
  const auto point3D_ids = obs_manager.FindPoints3DWithSmallTriangulationAngle(
      1e-3, FlatHashSet<point3D_t>{point3D_id});
  EXPECT_EQ(point3D_ids, std::vector<point3D_t>{point3D_id});
  EXPECT_TRUE(reconstruction.ExistsPoint3D(point3D_id));
}

TEST(ObservationManager, FilterPoints3DWithLargeReprojectionErrorTypes) {
  Reconstruction reconstruction;
  const camera_t kCameraId = 1;
  // PINHOLE camera with f=100, image 100x100, so cx=cy=50
  // This gives: pixel_error = 100 * normalized_error
  Camera camera = Camera::CreateFromModelId(
      kCameraId, CameraModelId::kPinhole, 100, 100, 100);
  reconstruction.AddCameraWithTrivialRig(camera);

  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(kCameraId);
  frame.AddDataId(data_t(camera.SensorId(), 1));
  frame.AddDataId(data_t(camera.SensorId(), 2));
  frame.SetRigFromWorld(Rigid3d());
  reconstruction.AddFrame(frame);

  Image image1;
  image1.SetImageId(1);
  image1.SetCameraId(kCameraId);
  image1.SetFrameId(1);
  image1.SetPoints2D({Eigen::Vector2d(50, 50)});  // Principal point
  reconstruction.AddImage(image1);

  Image image2;
  image2.SetImageId(2);
  image2.SetCameraId(kCameraId);
  image2.SetFrameId(1);
  image2.SetPoints2D({Eigen::Vector2d(50, 50)});
  reconstruction.AddImage(image2);

  ObservationManager obs_manager(reconstruction);

  // Point (0, 0, 2) projects exactly to (50, 50). Point (0.02, 0, 2) projects
  // to (51, 50), giving 1px pixel error and 0.01 normalized error.
  const Eigen::Vector3d kPoint3D(0.02, 0, 2);

  // PIXEL: 1px error, passes at 1.0px, filtered at 0.9px
  const point3D_t id1 = reconstruction.AddPoint3D(kPoint3D, Track());
  reconstruction.AddObservation(id1, TrackElement(1, 0));
  reconstruction.AddObservation(id1, TrackElement(2, 0));
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                1.0, {id1}, ReprojectionErrorType::PIXEL),
            0);
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                0.9, {id1}, ReprojectionErrorType::PIXEL),
            2);

  // NORMALIZED: 0.01 normalized error, passes at 0.01, filtered at 0.009
  const point3D_t id2 = reconstruction.AddPoint3D(kPoint3D, Track());
  reconstruction.AddObservation(id2, TrackElement(1, 0));
  reconstruction.AddObservation(id2, TrackElement(2, 0));
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                0.01, {id2}, ReprojectionErrorType::NORMALIZED),
            0);
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                0.009, {id2}, ReprojectionErrorType::NORMALIZED),
            2);

  // ANGULAR: 0.57 degree error.
  const point3D_t id3 = reconstruction.AddPoint3D(kPoint3D, Track());
  reconstruction.AddObservation(id3, TrackElement(1, 0));
  reconstruction.AddObservation(id3, TrackElement(2, 0));
  // Threshold 0.6deg does not filter 0.57deg error.
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                0.6, {id3}, ReprojectionErrorType::ANGULAR),
            0);
  // Threshold 0.5deg filters the 0.57deg error.
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                0.5, {id3}, ReprojectionErrorType::ANGULAR),
            2);
}

TEST(ObservationManager, FilterPoints3DSphericalSeam) {
  Reconstruction reconstruction;
  const camera_t kCameraId = 1;
  Camera camera =
      Camera::CreateFromModelId(kCameraId,
                                EquirectangularCameraModel::model_id,
                                /*focal_length=*/0.0,
                                1000,
                                500);
  reconstruction.AddCameraWithTrivialRig(camera);

  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(kCameraId);
  frame.AddDataId(data_t(camera.SensorId(), 1));
  frame.AddDataId(data_t(camera.SensorId(), 2));
  frame.SetRigFromWorld(Rigid3d());
  reconstruction.AddFrame(frame);

  // Both images observe the back direction (0, 0, -1) at the x = 0 seam
  // representation; the point projects to x = w. A raw pixel error would be
  // ~width across the seam, but the spherical reprojection error is
  // seam-invariant and ~0.
  Image image1;
  image1.SetImageId(1);
  image1.SetCameraId(kCameraId);
  image1.SetFrameId(1);
  image1.SetPoints2D({Eigen::Vector2d(0, 250)});
  reconstruction.AddImage(image1);

  Image image2;
  image2.SetImageId(2);
  image2.SetCameraId(kCameraId);
  image2.SetFrameId(1);
  image2.SetPoints2D({Eigen::Vector2d(0, 250)});
  reconstruction.AddImage(image2);

  ObservationManager obs_manager(reconstruction);

  const point3D_t id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, -2), Track());
  reconstruction.AddObservation(id, TrackElement(1, 0));
  reconstruction.AddObservation(id, TrackElement(2, 0));

  // The seam-straddling exact match is not filtered (a pixel metric would
  // wrongly drop it with a ~width error).
  EXPECT_EQ(obs_manager.FilterPoints3DWithLargeReprojectionError(
                /*max_error=*/1.0, {id}, ReprojectionErrorType::PIXEL),
            0);
}

TEST(ObservationManager, FilterPoints3DInImages) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 0.0, FlatHashSet<image_t>{}), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 0.0, FlatHashSet<image_t>{1}), 2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);

  const point3D_t point3D_id2 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.4, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id2, TrackElement(1, 0));
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 0.0, FlatHashSet<image_t>{2}), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 0.0, FlatHashSet<image_t>{1}), 1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id3 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.5, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id3, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id3, TrackElement(2, 0));
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 0.0, FlatHashSet<image_t>{1}), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);

  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.0, 1e-3, FlatHashSet<image_t>{1}),
      2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id4 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.6, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id4, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id4, TrackElement(2, 0));

  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.1, 0.0, FlatHashSet<image_t>{1}), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(
      obs_manager.FilterPoints3DInImages(0.09, 0.0, FlatHashSet<image_t>{1}),
      2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(ObservationManager, FilterAllPoints) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.0, 0.0), 2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id2 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id2, TrackElement(1, 0));
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.0, 0.0), 1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id3 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.5, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id3, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id3, TrackElement(2, 0));
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.0, 0.0), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.0, 1e-3), 2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  const point3D_t point3D_id4 =
      reconstruction.AddPoint3D(Eigen::Vector3d(-0.6, -0.5, 1), Track());
  reconstruction.AddObservation(point3D_id4, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id4, TrackElement(2, 0));
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.1, 0.0), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterAllPoints3D(0.09, 0.0), 2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(ObservationManager, FilterPoints3DWithShortTracks) {
  Reconstruction reconstruction;
  GenerateReconstruction(4, reconstruction);
  ObservationManager obs_manager(reconstruction);

  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));

  const point3D_t point3D_id2 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id2, TrackElement(1, 1));
  reconstruction.AddObservation(point3D_id2, TrackElement(2, 1));

  const point3D_t point3D_id3 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id3, TrackElement(1, 2));
  reconstruction.AddObservation(point3D_id3, TrackElement(2, 2));
  reconstruction.AddObservation(point3D_id3, TrackElement(3, 2));

  EXPECT_EQ(reconstruction.NumPoints3D(), 3);

  EXPECT_EQ(obs_manager.FilterPoints3DWithShortTracks(2), 1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 2);

  EXPECT_EQ(obs_manager.FilterPoints3DWithShortTracks(3), 2);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);

  EXPECT_EQ(obs_manager.FilterPoints3DWithShortTracks(4), 3);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(ObservationManager, FilterObservationsWithNegativeDepth) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), Track());
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(obs_manager.FilterObservationsWithNegativeDepth(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  reconstruction.Point3D(point3D_id1).xyz(2) = 0.001;
  EXPECT_EQ(obs_manager.FilterObservationsWithNegativeDepth(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  reconstruction.Point3D(point3D_id1).xyz(2) = 0.0;
  EXPECT_EQ(obs_manager.FilterObservationsWithNegativeDepth(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  reconstruction.Point3D(point3D_id1).xyz(2) = 0.001;
  EXPECT_EQ(obs_manager.FilterObservationsWithNegativeDepth(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  reconstruction.Point3D(point3D_id1).xyz(2) = 0.0;
  EXPECT_EQ(obs_manager.FilterObservationsWithNegativeDepth(), 1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(ObservationManager, FilterFrames) {
  Reconstruction reconstruction;
  GenerateReconstruction(4, reconstruction);
  ObservationManager obs_manager(reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  obs_manager.AddObservation(point3D_id1, TrackElement(1, 0));
  obs_manager.AddObservation(point3D_id1, TrackElement(2, 0));
  obs_manager.AddObservation(point3D_id1, TrackElement(3, 0));
  auto filter_frames = [&obs_manager](double min_focal_length_ratio,
                                      double max_focal_length_ratio,
                                      double max_extra_param) {
    for (const frame_t frame_id : obs_manager.FindFramesToFilter(
             /*min_focal_length_ratio=*/min_focal_length_ratio,
             /*max_focal_length_ratio=*/max_focal_length_ratio,
             /*max_extra_param=*/max_extra_param,
             /*min_num_observations=*/1)) {
      obs_manager.DeRegisterFrame(frame_id);
    }
  };
  filter_frames(0.0, 10.0, 1.0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 3);
  reconstruction.DeleteObservation(3, 0);
  filter_frames(0.0, 10.0, 1.0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 2);
  filter_frames(0.0, 0.9, 1.0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
}

TEST(ObservationManager, NumVisiblePoints3D) {
  Reconstruction reconstruction;
  const image_t kImageId1 = 1;
  const image_t kImageId2 = 2;
  const camera_t kCameraId = 1;
  const Camera camera = Camera::CreateFromModelId(kCameraId,
                                                  CameraModelId::kPinhole,
                                                  /*focal_length=*/10,
                                                  /*width=*/10,
                                                  /*height=*/10);
  reconstruction.AddCameraWithTrivialRig(camera);
  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(kCameraId);
  frame.AddDataId(data_t(camera.SensorId(), kImageId1));
  frame.AddDataId(data_t(camera.SensorId(), kImageId2));
  reconstruction.AddFrame(frame);
  Image image;
  image.SetImageId(kImageId1);
  image.SetCameraId(kCameraId);
  image.SetFrameId(frame.FrameId());
  image.SetPoints2D(std::vector<Eigen::Vector2d>(10));
  reconstruction.AddImage(image);
  image.SetImageId(kImageId2);
  reconstruction.AddImage(image);
  auto correspondence_graph = std::make_shared<CorrespondenceGraph>();
  correspondence_graph->AddImage(kImageId1, 10);
  correspondence_graph->AddImage(kImageId2, 10);
  TwoViewGeometry two_view_geometry;
  for (size_t i = 0; i < 10; ++i) {
    two_view_geometry.inlier_matches.emplace_back(i, i);
  }
  correspondence_graph->AddTwoViewGeometry(
      kImageId1, kImageId2, two_view_geometry);
  correspondence_graph->Finalize();
  ObservationManager obs_manager(reconstruction, correspondence_graph);

  EXPECT_EQ(obs_manager.NumObservations(kImageId1), 10);
  EXPECT_EQ(obs_manager.NumCorrespondences(kImageId1), 10);

  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 0);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 1);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 0);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 1);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 2);
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 2);
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 1);
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 1);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 0);
}

TEST(ObservationManager, NumVisibleCorrespondences) {
  Reconstruction reconstruction;
  const image_t kImageId1 = 1;
  const image_t kImageId2 = 2;
  const image_t kImageId3 = 3;
  const camera_t kCameraId = 1;

  const Camera camera = Camera::CreateFromModelId(kCameraId,
                                                  CameraModelId::kPinhole,
                                                  /*focal_length=*/10,
                                                  /*width=*/10,
                                                  /*height=*/10);
  reconstruction.AddCameraWithTrivialRig(camera);

  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(kCameraId);
  frame.AddDataId(data_t(camera.SensorId(), kImageId1));
  frame.AddDataId(data_t(camera.SensorId(), kImageId2));
  frame.AddDataId(data_t(camera.SensorId(), kImageId3));
  reconstruction.AddFrame(frame);

  Image image1;
  image1.SetImageId(kImageId1);
  image1.SetCameraId(kCameraId);
  image1.SetFrameId(frame.FrameId());
  image1.SetPoints2D(std::vector<Eigen::Vector2d>(10));
  reconstruction.AddImage(image1);

  Image image2;
  image2.SetImageId(kImageId2);
  image2.SetCameraId(kCameraId);
  image2.SetFrameId(frame.FrameId());
  image2.SetPoints2D(std::vector<Eigen::Vector2d>(10));
  reconstruction.AddImage(image2);

  Image image3;
  image3.SetImageId(kImageId3);
  image3.SetCameraId(kCameraId);
  image3.SetFrameId(frame.FrameId());
  image3.SetPoints2D(std::vector<Eigen::Vector2d>(10));
  reconstruction.AddImage(image3);

  auto correspondence_graph = std::make_shared<CorrespondenceGraph>();
  correspondence_graph->AddImage(kImageId1, 10);
  correspondence_graph->AddImage(kImageId2, 10);
  correspondence_graph->AddImage(kImageId3, 10);

  TwoViewGeometry two_view_geometry12;
  for (size_t i = 0; i < 5; ++i) {
    two_view_geometry12.inlier_matches.emplace_back(i, i);
  }
  correspondence_graph->AddTwoViewGeometry(
      kImageId1, kImageId2, two_view_geometry12);

  TwoViewGeometry two_view_geometry13;
  for (size_t i = 5; i < 8; ++i) {
    two_view_geometry13.inlier_matches.emplace_back(i, i);
  }
  correspondence_graph->AddTwoViewGeometry(
      kImageId1, kImageId3, two_view_geometry13);

  TwoViewGeometry two_view_geometry23;
  for (size_t i = 0; i < 2; ++i) {
    two_view_geometry23.inlier_matches.emplace_back(i, i + 5);
  }
  correspondence_graph->AddTwoViewGeometry(
      kImageId2, kImageId3, two_view_geometry23);

  correspondence_graph->Finalize();

  ObservationManager obs_manager(reconstruction, correspondence_graph);

  // Initially, frame is not registered, so visible correspondences should be 0
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId1), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId2), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId3), 0);

  // Set pose and register the frame (contains all three images)
  reconstruction.Frame(1).SetRigFromWorld(Rigid3d());
  obs_manager.RegisterFrame(1);
  // All images now have visible correspondences with each other
  // Image 1: 5 (to image 2) + 3 (to image 3) = 8
  // Image 2: 5 (to image 1) + 2 (to image 3) = 7
  // Image 3: 3 (to image 1) + 2 (to image 2) = 5
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId1), 8);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId2), 7);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId3), 5);

  // Deregister the frame
  obs_manager.DeRegisterFrame(1);
  // All visible correspondences should drop back to 0
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId1), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId2), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(kImageId3), 0);
}

TEST(ObservationManager, NumVisibleCorrespondencesWithoutCorrespondenceGraph) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(1), 0);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(2), 0);
}

TEST(ObservationManager, Point3DVisibilityScore) {
  Reconstruction reconstruction;
  const image_t kImageId1 = 1;
  const camera_t kCameraId = 1;
  const image_t kImageId2 = 2;
  const Camera camera = Camera::CreateFromModelId(kCameraId,
                                                  CameraModelId::kPinhole,
                                                  /*focal_length=*/4,
                                                  /*width=*/4,
                                                  /*height=*/4);
  reconstruction.AddCameraWithTrivialRig(camera);
  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(kCameraId);
  frame.AddDataId(data_t(camera.SensorId(), kImageId1));
  frame.AddDataId(data_t(camera.SensorId(), kImageId2));
  reconstruction.AddFrame(frame);
  Image image;
  image.SetImageId(kImageId1);
  image.SetCameraId(kCameraId);
  image.SetFrameId(frame.FrameId());
  std::vector<Eigen::Vector2d> points2D;
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = 0; j < 4; ++j) {
      points2D.emplace_back(i, j);
    }
  }
  // Distinct features can occupy the same cell at every pyramid level.
  points2D.back() = points2D[1];
  image.SetPoints2D(points2D);
  reconstruction.AddImage(image);
  image.SetImageId(kImageId2);
  reconstruction.AddImage(image);

  auto correspondence_graph = std::make_shared<CorrespondenceGraph>();
  correspondence_graph->AddImage(kImageId1, 16);
  correspondence_graph->AddImage(kImageId2, 16);
  TwoViewGeometry two_view_geometry;
  for (size_t i = 0; i < 16; ++i) {
    two_view_geometry.inlier_matches.emplace_back(i, i);
  }
  correspondence_graph->AddTwoViewGeometry(
      kImageId1, kImageId2, two_view_geometry);
  correspondence_graph->Finalize();
  ObservationManager obs_manager(reconstruction, correspondence_graph);

  EXPECT_EQ(obs_manager.NumObservations(kImageId1), 16);
  EXPECT_EQ(obs_manager.NumCorrespondences(kImageId1), 16);

  Eigen::Matrix<size_t, Eigen::Dynamic, 1> scores(
      ObservationManager::kNumPoint3DVisibilityPyramidLevels, 1);
  for (int i = 1; i <= ObservationManager::kNumPoint3DVisibilityPyramidLevels;
       ++i) {
    scores(i - 1) = (1 << i) * (1 << i);
  }
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), 0);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), scores.sum());
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), scores.sum());
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 1);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            scores.sum() + scores.bottomRows(scores.size() - 1).sum());
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 1);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 1);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 4);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            scores.sum() + 2 * scores.bottomRows(scores.size() - 1).sum());
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 4);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 5);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            scores.sum() + 3 * scores.bottomRows(scores.size() - 1).sum());
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            scores.sum() + 3 * scores.bottomRows(scores.size() - 1).sum());
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 0);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            scores.sum() + 2 * scores.bottomRows(scores.size() - 1).sum());
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 2);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            2 * scores.sum() + 2 * scores.bottomRows(scores.size() - 1).sum());

  const size_t score = obs_manager.Point3DVisibilityScore(kImageId1);
  obs_manager.IncrementCorrespondenceHasPoint3D(kImageId1, 15);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), score);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 5);

  // Partial removals preserve visibility, including shared coarse cells.
  for (const point2D_t point2D_idx : {1, 4, 1}) {
    obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, point2D_idx);
    EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), score);
    EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 5);
  }
  // Removing one feature leaves its cell occupied by the colliding feature.
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 1);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), score);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 4);
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 15);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1),
            2 * scores.sum() + scores.bottomRows(scores.size() - 1).sum());
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 3);

  for (const point2D_t point2D_idx : {4, 5}) {
    obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, point2D_idx);
  }
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), scores.sum());
  obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 2);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 0);
  EXPECT_THROW(obs_manager.DecrementCorrespondenceHasPoint3D(kImageId1, 2),
               std::invalid_argument);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(kImageId1), 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(kImageId1), 0);
}

TEST(ObservationManager, AddImage) {
  // Images 1,2 start registered with a triangulated point. Image 3 arrives
  // incrementally with a match on a previously-unmatched point in image 1,
  // which increases image 1's num_observations in the correspondence graph.
  // AddImage must refresh the cached stats for existing images to stay in sync.

  auto graph = std::make_shared<CorrespondenceGraph>();
  graph->AddImage(1, 10);
  graph->AddImage(2, 10);
  TwoViewGeometry tvg12;
  tvg12.inlier_matches = {{0, 0}, {1, 1}};
  graph->AddTwoViewGeometry(1, 2, tvg12);

  Reconstruction reconstruction;
  GenerateReconstruction(2, reconstruction);
  ObservationManager obs_manager(reconstruction, graph);

  // Triangulate a point connecting image1:0 and image2:0.
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 0);
  const point3D_t point3D_id =
      obs_manager.AddPoint3D(Eigen::Vector3d(0, 0, 1), track);

  // Image 3 arrives. Match {2, 1} hits image1:2 which had no prior
  // correspondences, so image 1's num_observations in the correspondence graph
  // goes 2 -> 3.
  graph->AddImage(3, 10);
  TwoViewGeometry tvg13;
  tvg13.inlier_matches = {{0, 0}, {2, 1}};
  graph->AddTwoViewGeometry(1, 3, tvg13);
  TwoViewGeometry tvg23;
  tvg23.inlier_matches = {{0, 0}};
  graph->AddTwoViewGeometry(2, 3, tvg23);

  {
    Image image;
    image.SetImageId(3);
    image.SetCameraId(1);
    image.SetName("image3");
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(10, Eigen::Vector2d::Zero()));
    reconstruction.AddImageWithTrivialFrame(image);
  }
  obs_manager.AddImage(3);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(3), 3);

  // Image 3 sees the triangulated point via retroactive visibility.
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 1);
  EXPECT_EQ(obs_manager.NumObservations(3), 2);
  EXPECT_EQ(obs_manager.NumCorrespondences(3), 3);

  const size_t visibility_score = obs_manager.Point3DVisibilityScore(3);
  EXPECT_GT(visibility_score, 0);

  // Verify AddImage refreshed image 1's cached stats (was 2 obs, now 3).
  EXPECT_EQ(obs_manager.NumObservations(1), 3);
  EXPECT_EQ(obs_manager.NumCorrespondences(1), 4);

  // Register image 3 and add it to the existing track.
  reconstruction.Frame(3).SetRigFromWorld(Rigid3d());
  obs_manager.RegisterFrame(3);
  obs_manager.AddObservation(point3D_id, TrackElement(3, 0));
  EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 3);

  // Triangulate a new point on image1:2 <-> image3:1. This calls
  // IncrementCorrespondenceHasPoint3D on image 1, which would violate
  // THROW_CHECK_LE(num_visible_points3D, num_observations) if the cached
  // stats were stale.
  Track track2;
  track2.AddElement(1, 2);
  track2.AddElement(3, 1);
  const point3D_t point3D_id2 =
      obs_manager.AddPoint3D(Eigen::Vector3d(1, 0, 1), track2);
  // Both visible features occupy the same image-3 pyramid cell.
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 2);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(3), visibility_score);
  {
    ObservationManager rebuilt(reconstruction, graph);
    EXPECT_EQ(rebuilt.NumVisiblePoints3D(3), 2);
    EXPECT_EQ(rebuilt.Point3DVisibilityScore(3), visibility_score);
  }
  // Removing one of two supporting correspondences preserves visibility.
  obs_manager.DeleteObservation(1, 0);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 2);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(3), visibility_score);
  obs_manager.DeletePoint3D(point3D_id);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 1);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(3), visibility_score);
  obs_manager.DeletePoint3D(point3D_id2);
  EXPECT_EQ(obs_manager.NumVisiblePoints3D(3), 0);
  EXPECT_EQ(obs_manager.Point3DVisibilityScore(3), 0);

  obs_manager.DeRegisterFrame(1);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(3), 1);

  // Setting a neighbor's pose before RegisterFrame must not double-count.
  reconstruction.Frame(1).SetRigFromWorld(Rigid3d());
  {
    Image image;
    image.SetImageId(4);
    image.SetCameraId(1);
    image.SetName("image4");
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(10, Eigen::Vector2d::Zero()));
    reconstruction.AddImageWithTrivialFrame(image);
  }
  graph->AddImage(4, 10);
  TwoViewGeometry tvg14;
  tvg14.inlier_matches = {{0, 0}, {1, 1}};
  graph->AddTwoViewGeometry(1, 4, tvg14);
  obs_manager.AddImage(4);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(4), 0);
  obs_manager.RegisterFrame(1);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(4), 2);
  obs_manager.DeRegisterFrame(1);
  EXPECT_EQ(obs_manager.NumVisibleCorrespondences(4), 0);
}

class ObservationManagerRegisteredRigTest
    : public ::testing::TestWithParam<bool> {};

TEST_P(ObservationManagerRegisteredRigTest, CountsAndDeregisters) {
  const bool same_frame = GetParam();
  for (const bool matches_first : {true, false}) {
    SCOPED_TRACE(matches_first);
    Reconstruction reconstruction;
    auto graph = std::make_shared<CorrespondenceGraph>();
    ObservationManager manager(reconstruction, graph);

    const Camera camera1 =
        Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 1, 1);
    const Camera camera2 =
        Camera::CreateFromModelId(2, CameraModelId::kPinhole, 1, 1, 1);
    reconstruction.AddCamera(camera1);
    reconstruction.AddCamera(camera2);
    Rig rig;
    rig.SetRigId(1);
    rig.AddRefSensor(camera1.SensorId());
    rig.AddSensor(camera2.SensorId(), Rigid3d());
    reconstruction.AddRig(std::move(rig));

    for (const frame_t frame_id : {1, 2}) {
      if (same_frame && frame_id == 2) {
        break;
      }
      Frame frame;
      frame.SetFrameId(frame_id);
      frame.SetRigId(1);
      frame.AddDataId({reconstruction.Camera(frame_id).SensorId(), frame_id});
      if (same_frame) {
        frame.AddDataId({camera2.SensorId(), 2});
      }
      frame.SetRigFromWorld(Rigid3d());
      reconstruction.AddFrame(std::move(frame));
    }
    for (const image_t image_id : {1, 2}) {
      Image image;
      image.SetImageId(image_id);
      image.SetCameraId(image_id);
      image.SetFrameId(same_frame ? 1 : image_id);
      image.SetName(std::to_string(image_id));
      image.SetPoints2D(
          std::vector<Eigen::Vector2d>(2, Eigen::Vector2d::Zero()));
      reconstruction.AddImage(std::move(image));
      graph->AddImage(image_id, 2);
    }
    TwoViewGeometry matches;
    matches.inlier_matches = {{0, 0}, {1, 1}};
    if (matches_first) {
      graph->AddTwoViewGeometry(1, 2, matches);
    }
    manager.AddImage(1);
    if (matches_first) {
      EXPECT_EQ(manager.NumVisibleCorrespondences(1), 2);
    }
    if (!matches_first) {
      graph->AddTwoViewGeometry(1, 2, matches);
    }
    manager.AddImage(2);

    EXPECT_EQ(manager.NumVisibleCorrespondences(1), 2);
    EXPECT_EQ(manager.NumVisibleCorrespondences(2), 2);
    ASSERT_NO_THROW(manager.DeRegisterFrame(1));
    EXPECT_EQ(manager.NumVisibleCorrespondences(2), 0);
    if (!same_frame) {
      EXPECT_EQ(manager.NumVisibleCorrespondences(1), 2);
      ASSERT_NO_THROW(manager.DeRegisterFrame(2));
    }
    EXPECT_EQ(manager.NumVisibleCorrespondences(1), 0);
    EXPECT_EQ(manager.NumVisibleCorrespondences(2), 0);
  }
}

INSTANTIATE_TEST_SUITE_P(FrameLayouts,
                         ObservationManagerRegisteredRigTest,
                         ::testing::Bool());

TEST(ObservationManager, RegisterFrameAfterAddingPosedFrame) {
  Reconstruction reconstruction;
  GenerateReconstruction(1, reconstruction);
  reconstruction.DeRegisterFrame(1);
  auto graph = std::make_shared<CorrespondenceGraph>();
  graph->AddImage(1, 10);
  ObservationManager manager(reconstruction, graph);

  Image image;
  image.SetImageId(2);
  image.SetCameraId(1);
  image.SetName("image2");
  image.SetPoints2D(std::vector<Eigen::Vector2d>(2, Eigen::Vector2d::Zero()));
  reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  graph->AddImage(2, 2);
  reconstruction.Frame(1).SetRigFromWorld(Rigid3d());
  manager.RegisterFrame(1);

  TwoViewGeometry matches;
  matches.inlier_matches = {{0, 0}, {1, 1}};
  graph->AddTwoViewGeometry(1, 2, matches);
  manager.AddImage(2);
  EXPECT_EQ(manager.NumVisibleCorrespondences(1), 2);
  EXPECT_EQ(manager.NumVisibleCorrespondences(2), 2);
  manager.DeRegisterFrame(2);
  EXPECT_EQ(manager.NumVisibleCorrespondences(1), 0);
  manager.DeRegisterFrame(1);
  EXPECT_EQ(manager.NumVisibleCorrespondences(2), 0);
}

}  // namespace
}  // namespace colmap
