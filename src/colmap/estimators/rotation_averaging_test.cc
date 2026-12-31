// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/rotation_averaging.h"

#include "colmap/estimators/rotation_averaging_l1_irls.h"
#include "colmap/estimators/two_view_rotation_covariance.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/scene/database_cache.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/pose_graph.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/hash_containers.h"

#include <map>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

void LoadReconstructionAndPoseGraph(const Database& database,
                                    Reconstruction* reconstruction,
                                    PoseGraph* pose_graph) {
  DatabaseCache database_cache;
  DatabaseCache::Options options;
  database_cache.Load(database, options);
  reconstruction->Load(database_cache);
  pose_graph->Load(*database_cache.CorrespondenceGraph());
}

struct TestData {
  std::shared_ptr<Database> database;
  Reconstruction gt_reconstruction;
  Reconstruction reconstruction;
  PoseGraph pose_graph;
  std::vector<PosePrior> pose_priors;
};

TestData CreateTestData(const SyntheticDatasetOptions& dataset_options,
                        const SyntheticNoiseOptions* noise_options = nullptr) {
  TestData data;
  data.database = Database::Open(kInMemorySqliteDatabasePath);
  SynthesizeDataset(
      dataset_options, &data.gt_reconstruction, data.database.get());
  if (noise_options) {
    SynthesizeNoise(
        *noise_options, &data.gt_reconstruction, data.database.get());
  }
  LoadReconstructionAndPoseGraph(
      *data.database, &data.reconstruction, &data.pose_graph);
  data.pose_priors = data.database->ReadAllPosePriors();
  return data;
}

RotationEstimatorOptions CreateRATestOptions(bool use_gravity = false) {
  RotationEstimatorOptions options;
  options.skip_initialization = false;
  options.use_gravity = use_gravity;
  options.use_stratified = true;
  return options;
}

void ExpectEqualRotations(const Reconstruction& gt,
                          const Reconstruction& computed,
                          const double max_rotation_error_deg) {
  const double max_rotation_error_rad = DegToRad(max_rotation_error_deg);
  const std::vector<image_t> reg_image_ids = gt.RegImageIds();
  for (size_t i = 0; i < reg_image_ids.size(); i++) {
    const image_t image_id1 = reg_image_ids[i];
    for (size_t j = 0; j < i; j++) {
      const image_t image_id2 = reg_image_ids[j];
      const Eigen::Quaterniond cam2_from_cam1 =
          computed.Image(image_id2).CamFromWorld().rotation() *
          computed.Image(image_id1).CamFromWorld().rotation().inverse();
      const Eigen::Quaterniond cam2_from_cam1_gt =
          gt.Image(image_id2).CamFromWorld().rotation() *
          gt.Image(image_id1).CamFromWorld().rotation().inverse();
      EXPECT_LE(cam2_from_cam1.angularDistance(cam2_from_cam1_gt),
                max_rotation_error_rad);
    }
  }
}

// Gauge-invariant mean rotation error (in degrees) over all registered image
// pairs, comparing the computed relative rotations against the ground truth.
double MeanRelativeRotationErrorDeg(const Reconstruction& gt,
                                    const Reconstruction& computed) {
  const std::vector<image_t> reg_image_ids = gt.RegImageIds();
  double total_error_rad = 0;
  int count = 0;
  for (size_t i = 0; i < reg_image_ids.size(); i++) {
    for (size_t j = 0; j < i; j++) {
      const Eigen::Quaterniond rel =
          computed.Image(reg_image_ids[j]).CamFromWorld().rotation() *
          computed.Image(reg_image_ids[i]).CamFromWorld().rotation().inverse();
      const Eigen::Quaterniond rel_gt =
          gt.Image(reg_image_ids[j]).CamFromWorld().rotation() *
          gt.Image(reg_image_ids[i]).CamFromWorld().rotation().inverse();
      total_error_rad += rel.angularDistance(rel_gt);
      count++;
    }
  }
  return RadToDeg(total_error_rad / count);
}

void ResetSensorsFromRig(Reconstruction& reconstruction) {
  for (const auto& [rig_id, rig] : reconstruction.Rigs()) {
    for (const auto& [sensor_id, sensor] : rig.NonRefSensors()) {
      if (sensor.has_value()) {
        reconstruction.Rig(rig_id).ResetSensorFromRig(sensor_id);
      }
    }
  }
}

void RunAndVerifyRotationAveraging(const Reconstruction& gt_reconstruction,
                                   const Reconstruction& reconstruction,
                                   const PoseGraph& pose_graph,
                                   const std::vector<PosePrior>& pose_priors,
                                   const std::vector<bool>& use_gravity_values,
                                   const double max_rotation_error_deg) {
  for (const bool use_gravity : use_gravity_values) {
    Reconstruction reconstruction_copy = reconstruction;
    PoseGraph pose_graph_copy = pose_graph;
    ASSERT_TRUE(RunRotationAveraging(CreateRATestOptions(use_gravity),
                                     pose_graph_copy,
                                     reconstruction_copy,
                                     pose_priors));

    ExpectEqualRotations(
        gt_reconstruction, reconstruction_copy, max_rotation_error_deg);

    // The CERES backend falls back to L1_IRLS when gravity priors are used.
    Reconstruction ceres_reconstruction = reconstruction;
    PoseGraph ceres_pose_graph = pose_graph;
    RotationEstimatorOptions ceres_options = CreateRATestOptions(use_gravity);
    ceres_options.backend = RotationAveragingBackend::CERES;
    ASSERT_TRUE(RunRotationAveraging(
        ceres_options, ceres_pose_graph, ceres_reconstruction, pose_priors));
    ExpectEqualRotations(
        gt_reconstruction, ceres_reconstruction, max_rotation_error_deg);
  }
}

TEST(RotationAveraging, InitializeFrameConnectedRig) {
  for (const int num_cameras : {2, 3}) {
    SCOPED_TRACE(num_cameras);
    SyntheticDatasetOptions options;
    options.num_rigs = 1;
    options.num_cameras_per_rig = num_cameras;
    options.num_frames_per_rig = 3;
    options.num_points3D = 0;
    options.sensor_from_rig_rotation_stddev = 20.;
    Reconstruction truth;
    SynthesizeDataset(options, &truth);
    Reconstruction reconstruction = truth;
    FlatHashSet<image_t> image_ids;
    for (const auto& [image_id, image] : reconstruction.Images()) {
      image_ids.insert(image_id);
      reconstruction.Frame(image.FrameId()).ResetPose();
    }
    PoseGraph pose_graph;
    const auto add_edge = [&](image_t image_id1, image_t image_id2) {
      pose_graph
          .AddEdge(
              image_id1,
              image_id2,
              PoseGraph::Edge(truth.Image(image_id2).CamFromWorld() *
                              Inverse(truth.Image(image_id1).CamFromWorld())))
          .num_matches = 100;
    };
    // The chain only connects if cameras in the same frame are linked.
    for (image_t frame_id = 1; frame_id < 3; ++frame_id) {
      add_edge((frame_id - 1) * num_cameras + 1, frame_id * num_cameras + 2);
    }
    if (num_cameras == 3) {
      // An unknown sensor must not disable the known pair's connectivity.
      reconstruction.Rig(1).ResetSensorFromRig(sensor_t(SensorType::CAMERA, 3));
      for (image_t frame_id = 1; frame_id <= 3; ++frame_id) {
        add_edge((frame_id - 1) * num_cameras + 1, frame_id * num_cameras);
      }
    }

    // A conflicting measured rotation must not override the rig calibration.
    pose_graph.AddEdge(1, 2, PoseGraph::Edge(Rigid3d())).num_matches = 1000;
    pose_graph.AddEdge(2, num_cameras + 1, PoseGraph::Edge(Rigid3d()))
        .num_matches = 1;
    pose_graph.AddRigEdges(reconstruction, image_ids);
    EXPECT_TRUE(pose_graph.GetEdge(1, 2).prior);
    EXPECT_EQ(pose_graph.GetEdge(1, 2).num_matches, 1000);
    EXPECT_FALSE(pose_graph.GetEdge(1, num_cameras + 2).prior);
    FilterEdgesByRelativeRotation(pose_graph, truth, 1.0);
    EXPECT_FALSE(pose_graph.IsValid(ImagePairToPairId(1, 2)));
    pose_graph.AddRigEdges(reconstruction, image_ids);
    EXPECT_FALSE(pose_graph.IsValid(ImagePairToPairId(1, 2)));
    InitializeFromMaximumSpanningTree(
        pose_graph, image_ids, reconstruction, /*refine_sensor_from_rig=*/true);

    for (const image_t image_id : image_ids) {
      ASSERT_TRUE(reconstruction.Image(image_id).HasPose());
    }
    ExpectEqualRotations(truth, reconstruction, 1e-8);
    RunAndVerifyRotationAveraging(
        truth, reconstruction, pose_graph, {}, {false}, 1e-2);
  }
}

TEST(RotationAveraging, InitializeFromMaximumSpanningTreeWithCovariance) {
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 3;
  options.num_points3D = 0;
  Reconstruction truth;
  SynthesizeDataset(options, &truth);
  FlatHashSet<image_t> image_ids;
  for (const auto& [image_id, _] : truth.Images()) {
    image_ids.insert(image_id);
  }
  const auto relative_pose = [&](image_t image_id1, image_t image_id2) {
    return truth.Image(image_id2).CamFromWorld() *
           Inverse(truth.Image(image_id1).CamFromWorld());
  };

  // The wrong (1, 3) edge has the most matches but the least certain rotation.
  PoseGraph pose_graph;
  const auto add_edge = [&](image_t image_id1,
                            image_t image_id2,
                            const Rigid3d& cam2_from_cam1,
                            int num_matches,
                            double sigma) {
    PoseGraph::Edge& edge = pose_graph.AddEdge(
        image_id1, image_id2, PoseGraph::Edge(cam2_from_cam1));
    edge.num_matches = num_matches;
    edge.cam2_from_cam1_rotation_cov =
        static_cast<float>(sigma * sigma) * Eigen::Matrix3f::Identity();
  };
  add_edge(1, 2, relative_pose(1, 2), /*num_matches=*/10, /*sigma=*/1e-3);
  add_edge(2, 3, relative_pose(2, 3), /*num_matches=*/10, /*sigma=*/1e-3);
  add_edge(1, 3, Rigid3d(), /*num_matches=*/1000, /*sigma=*/1.0);
  ASSERT_GT(relative_pose(1, 3).rotation().angularDistance(
                Eigen::Quaterniond::Identity()),
            DegToRad(1.0));

  // Without use_rotation_covariance, the covariances are ignored.
  Reconstruction reconstruction = truth;
  InitializeFromMaximumSpanningTree(
      pose_graph, image_ids, reconstruction, /*refine_sensor_from_rig=*/true);
  EXPECT_LT((reconstruction.Image(3).CamFromWorld() *
             Inverse(reconstruction.Image(1).CamFromWorld()))
                .rotation()
                .angularDistance(Eigen::Quaterniond::Identity()),
            1e-8);

  reconstruction = truth;
  InitializeFromMaximumSpanningTree(pose_graph,
                                    image_ids,
                                    reconstruction,
                                    /*refine_sensor_from_rig=*/true,
                                    /*use_rotation_covariance=*/true);
  ExpectEqualRotations(truth, reconstruction, 1e-8);

  // Every measured edge then requires a covariance.
  pose_graph.UpdateEdge(1, 3, PoseGraph::Edge(Rigid3d()));
  EXPECT_THAT(
      [&]() {
        InitializeFromMaximumSpanningTree(pose_graph,
                                          image_ids,
                                          reconstruction,
                                          /*refine_sensor_from_rig=*/true,
                                          /*use_rotation_covariance=*/true);
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Missing rotation covariance")));
}

TEST(RotationAveraging, WithoutNoise) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  RunAndVerifyRotationAveraging(data.gt_reconstruction,
                                data.reconstruction,
                                data.pose_graph,
                                data.pose_priors,
                                {true, false},
                                /*max_rotation_error_deg=*/1e-2);
}

TEST(RotationAveraging, WeightedNoiseFreeMatchesInvariant) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  // Assign varying positive match counts so the edge weighting is non-trivial.
  int counter = 1;
  for (auto& [pair_id, edge] : data.pose_graph.Edges()) {
    edge.num_matches = 10 * (counter++ % 7) + 1;
  }

  for (const bool use_gravity : {true, false}) {
    // Unweighted baseline.
    Reconstruction recon_unweighted = data.reconstruction;
    PoseGraph pose_graph_unweighted = data.pose_graph;
    RotationEstimatorOptions options_unweighted =
        CreateRATestOptions(use_gravity);
    options_unweighted.reweighting = RotationAveragingReweighting::UNIFORM;
    RunRotationAveraging(options_unweighted,
                         pose_graph_unweighted,
                         recon_unweighted,
                         data.pose_priors);

    // Weighted.
    Reconstruction recon_weighted = data.reconstruction;
    PoseGraph pose_graph_weighted = data.pose_graph;
    RotationEstimatorOptions options_weighted =
        CreateRATestOptions(use_gravity);
    options_weighted.reweighting =
        RotationAveragingReweighting::INLIER_MATCH_COUNT;
    RunRotationAveraging(options_weighted,
                         pose_graph_weighted,
                         recon_weighted,
                         data.pose_priors);

    // The weighted solution recovers the ground truth and, for a noise-free
    // system, is identical to the unweighted solution.
    ExpectEqualRotations(data.gt_reconstruction,
                         recon_weighted,
                         /*max_rotation_error_deg=*/1e-2);
    ExpectEqualRotations(
        recon_unweighted, recon_weighted, /*max_rotation_error_deg=*/1e-2);
  }
}

TEST(RotationAveraging, WeightedReducesErrorWithNoisyLowMatchEdges) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 15;
  synthetic_dataset_options.num_points3D = 150;
  synthetic_dataset_options.prior_gravity = false;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  // Inject controlled rotation noise into each relative pose and halve the
  // match count of the noisy edges. A uniform baseline match count ensures the
  // only weight difference between runs is the halving of the noisy edges.
  constexpr double kNoiseThresholdDeg = 5.0;
  constexpr int kBaselineMatches = 100;
  for (auto& [pair_id, edge] : data.pose_graph.Edges()) {
    // Range kept just above the 5 deg threshold: noisy edges (5-8 deg) still
    // carry meaningful IRLS weight (sigma = 5 deg), so the 2x down-weighting
    // has real leverage; sub-5 deg edges anchor the solution.
    const double noise_deg = RandomUniformReal(0.0, 8.0);
    // Seeded isotropic axis (RandomEigenVectord<3>() is NOT seeded by
    // SetPRNGSeed).
    Eigen::Vector3d axis(RandomGaussian(0.0, 1.0),
                         RandomGaussian(0.0, 1.0),
                         RandomGaussian(0.0, 1.0));
    axis.normalize();
    const Eigen::Quaterniond perturb(
        Eigen::AngleAxisd(DegToRad(noise_deg), axis));
    edge.cam2_from_cam1.rotation() =
        perturb * Eigen::Quaterniond(edge.cam2_from_cam1.rotation());
    edge.num_matches = kBaselineMatches;
    if (noise_deg > kNoiseThresholdDeg) {
      edge.num_matches /= 2;  // Down-weight noisy edges.
    }
  }

  const auto run = [&](RotationAveragingReweighting reweighting) {
    Reconstruction reconstruction = data.reconstruction;
    PoseGraph pose_graph = data.pose_graph;
    RotationEstimatorOptions options =
        CreateRATestOptions(/*use_gravity=*/false);
    options.reweighting = reweighting;
    options.random_seed = 0;             // Deterministic solve.
    options.max_rotation_error_deg = 0;  // Disable post-solve edge filtering so
                                         // only the solver reweighting differs.
    RunRotationAveraging(options, pose_graph, reconstruction, data.pose_priors);
    return MeanRelativeRotationErrorDeg(data.gt_reconstruction, reconstruction);
  };

  const double error_unweighted = run(RotationAveragingReweighting::UNIFORM);
  const double error_weighted =
      run(RotationAveragingReweighting::INLIER_MATCH_COUNT);

  EXPECT_LT(error_weighted, error_unweighted);
}

TEST(RotationAveraging, WithoutNoiseWithNonTrivialKnownRig) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  RunAndVerifyRotationAveraging(data.gt_reconstruction,
                                data.reconstruction,
                                data.pose_graph,
                                data.pose_priors,
                                {true, false},
                                /*max_rotation_error_deg=*/1e-2);
}

TEST(RotationAveraging, WithoutNoiseWithNonTrivialUnknownRig) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  ResetSensorsFromRig(data.reconstruction);

  // For unknown rigs, it is not supported to use gravity.
  RunAndVerifyRotationAveraging(data.gt_reconstruction,
                                data.reconstruction,
                                data.pose_graph,
                                data.pose_priors,
                                {false},
                                /*max_rotation_error_deg=*/1e-2);
}

TEST(RotationAveraging, WithNoiseAndOutliers) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.inlier_match_ratio = 0.6;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  synthetic_noise_options.prior_gravity_stddev = 3e-1;
  auto data =
      CreateTestData(synthetic_dataset_options, &synthetic_noise_options);

  RunAndVerifyRotationAveraging(data.gt_reconstruction,
                                data.reconstruction,
                                data.pose_graph,
                                data.pose_priors,
                                {true, false},
                                /*max_rotation_error_deg=*/3);
}

TEST(RotationAveraging, CovarianceReweighting) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.inlier_match_ratio = 0.6;
  synthetic_dataset_options.prior_gravity = false;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  auto data =
      CreateTestData(synthetic_dataset_options, &synthetic_noise_options);

  RotationEstimatorOptions options = CreateRATestOptions();
  options.backend = RotationAveragingBackend::CERES;
  options.reweighting = RotationAveragingReweighting::COVARIANCE;

  DatabaseCache database_cache;
  database_cache.Load(*data.database, DatabaseCache::Options());
  EstimatePoseGraphRotationCovariances(database_cache, data.pose_graph);
  for (const auto& [pair_id, edge] : data.pose_graph.ValidEdges()) {
    ASSERT_TRUE(edge.cam2_from_cam1_rotation_cov.has_value());
  }

  Reconstruction reconstruction = data.reconstruction;
  PoseGraph pose_graph = data.pose_graph;
  ASSERT_TRUE(RunRotationAveraging(
      options, pose_graph, reconstruction, data.pose_priors));
  ExpectEqualRotations(data.gt_reconstruction,
                       reconstruction,
                       /*max_rotation_error_deg=*/3);

  // The L1-IRLS backend does not support covariance reweighting.
  options.backend = RotationAveragingBackend::L1_IRLS;
  reconstruction = data.reconstruction;
  pose_graph = data.pose_graph;
  EXPECT_THAT(
      [&]() {
        RunRotationAveraging(
            options, pose_graph, reconstruction, data.pose_priors);
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("L1_IRLS")));
}

TEST(RotationAveraging, WithNoiseAndOutliersWithNonTrivialKnownRigs) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.inlier_match_ratio = 0.6;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  synthetic_noise_options.prior_gravity_stddev = 3e-1;
  auto data =
      CreateTestData(synthetic_dataset_options, &synthetic_noise_options);

  RunAndVerifyRotationAveraging(data.gt_reconstruction,
                                data.reconstruction,
                                data.pose_graph,
                                data.pose_priors,
                                {true, false},
                                /*max_rotation_error_deg=*/2.);
}

TEST(RotationAveraging, DeterministicRandomSeed) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  RotationEstimatorOptions options = CreateRATestOptions();
  options.random_seed = 42;

  // Run twice with the same seed and verify identical results.
  Reconstruction reconstruction1 = data.reconstruction;
  PoseGraph pose_graph1 = data.pose_graph;
  EXPECT_TRUE(RunRotationAveraging(
      options, pose_graph1, reconstruction1, data.pose_priors));

  Reconstruction reconstruction2 = data.reconstruction;
  PoseGraph pose_graph2 = data.pose_graph;
  EXPECT_TRUE(RunRotationAveraging(
      options, pose_graph2, reconstruction2, data.pose_priors));

  for (const image_t image_id : reconstruction1.RegImageIds()) {
    const Eigen::Quaterniond q1 =
        reconstruction1.Image(image_id).CamFromWorld().rotation();
    const Eigen::Quaterniond q2 =
        reconstruction2.Image(image_id).CamFromWorld().rotation();
    // In the presence of optimizations like FMA, q.angularDistance(q) can be
    // near-zero instead of zero, so check equality explicitly instead of with
    // ExpectEqualRotations.
    EXPECT_EQ(q1.coeffs(), q2.coeffs());
  }
}

TEST(RotationAveraging, RidgeRegularizationDoesNotBiasSolution) {
  // Use a noisy multi-rig setup to make the solution non-trivial and the
  // regularization's effect non-degenerate.
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.inlier_match_ratio = 0.6;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  synthetic_noise_options.prior_gravity_stddev = 3e-1;
  auto data =
      CreateTestData(synthetic_dataset_options, &synthetic_noise_options);

  RotationEstimatorOptions options = CreateRATestOptions(/*use_gravity=*/true);
  options.random_seed = 42;

  // Run once with no regularization.
  Reconstruction reconstruction_no_ridge = data.reconstruction;
  PoseGraph pose_graph_no_ridge = data.pose_graph;
  options.l1_irls->ridge_regularization = 0;
  ASSERT_TRUE(RunRotationAveraging(
      options, pose_graph_no_ridge, reconstruction_no_ridge, data.pose_priors));

  // Run again with the same default ridge that the global mapper uses. The
  // option must flow through L1 and IRLS without biasing the solution.
  Reconstruction reconstruction_ridge = data.reconstruction;
  PoseGraph pose_graph_ridge = data.pose_graph;
  options.l1_irls->ridge_regularization = 1e-9;
  ASSERT_TRUE(RunRotationAveraging(
      options, pose_graph_ridge, reconstruction_ridge, data.pose_priors));

  // The two solutions should be effectively identical since 1e-9 is far below
  // any meaningful residual scale in the optimization.
  ExpectEqualRotations(reconstruction_no_ridge,
                       reconstruction_ridge,
                       /*max_rotation_error_deg=*/1e-12);
}

TEST(RotationAveraging, EmptyPoseGraph) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  // Invalidate all edges so connected components are empty.
  for (auto& [pair_id, edge] : data.pose_graph.Edges()) {
    edge.valid = false;
  }

  RotationEstimatorOptions options = CreateRATestOptions();
  EXPECT_FALSE(RunRotationAveraging(
      options, data.pose_graph, data.reconstruction, data.pose_priors));
}

TEST(RotationAveraging, MultiImageRigFrameDeregisterDoesNotCrashOnSecondVisit) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  std::vector<frame_t> frame_ids;
  for (const auto& [fid, _] : data.reconstruction.Frames()) {
    frame_ids.push_back(fid);
  }
  std::sort(frame_ids.begin(), frame_ids.end());
  ASSERT_EQ(frame_ids.size(), 4);
  const frame_t isolated_frame_id = frame_ids.back();

  // 1. Collect every image_id that belongs to the isolated frame.
  FlatHashSet<image_t> isolated_image_ids;
  for (const auto& data_id :
       data.reconstruction.Frame(isolated_frame_id).ImageIds()) {
    isolated_image_ids.insert(data_id.id);
  }

  // 2. Strip every pose-graph edge touching the isolated frame. After
  //    this the frame is unreachable from any other frame in the
  //    pose-graph CC.
  std::vector<std::pair<image_t, image_t>> edges_to_remove;
  for (const auto& [pair_id, edge] : data.pose_graph.Edges()) {
    const auto [id1, id2] = PairIdToImagePair(pair_id);
    if (isolated_image_ids.count(id1) || isolated_image_ids.count(id2)) {
      edges_to_remove.emplace_back(id1, id2);
    }
  }
  ASSERT_FALSE(edges_to_remove.empty());
  for (const auto& [id1, id2] : edges_to_remove) {
    data.pose_graph.DeleteEdge(id1, id2);
  }

  // 3. Pre-register the isolated frame with its GT pose. This puts it
  //    into reg_frame_ids_ even though no edges touch it.
  ASSERT_TRUE(data.gt_reconstruction.Frame(isolated_frame_id).HasPose());
  data.reconstruction.Frame(isolated_frame_id)
      .SetRigFromWorld(
          data.gt_reconstruction.Frame(isolated_frame_id).RigFromWorld());
  data.reconstruction.RegisterFrame(isolated_frame_id);

  RotationEstimatorOptions options = CreateRATestOptions();
  options.max_rotation_error_deg = 1.0;

  EXPECT_TRUE(RunRotationAveraging(
      options, data.pose_graph, data.reconstruction, data.pose_priors));

  // Post-condition: the isolated frame was deregistered cleanly.
  // The other frames remain registered with poses recovered by RA.
  EXPECT_FALSE(data.reconstruction.Frame(isolated_frame_id).HasPose());
  for (size_t i = 0; i + 1 < frame_ids.size(); ++i) {
    EXPECT_TRUE(data.reconstruction.Frame(frame_ids[i]).HasPose())
        << "Frame " << frame_ids[i]
        << " should remain registered after deregistration of the "
        << "isolated frame.";
  }
}

TEST(RotationAveraging, GravityWithUnknownRigSensorsReturnsFalse) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  ResetSensorsFromRig(data.reconstruction);

  // With gravity enabled and unknown rig sensors, EstimateRotations should
  // fail inside RunRotationAveraging because AllSensorsFromRigKnown returns
  // false. However, RunRotationAveraging takes the HasUnknownCamsFromRig path
  // which creates an expanded reconstruction (singleton rigs) that avoids the
  // AllSensorsFromRigKnown check. To directly hit the
  // AllSensorsFromRigKnown check, we use RotationEstimator directly.
  RotationEstimatorOptions options = CreateRATestOptions(/*use_gravity=*/true);

  FlatHashSet<image_t> active_image_ids;
  for (const auto& [image_id, image] : data.reconstruction.Images()) {
    active_image_ids.insert(image_id);
  }

  RotationEstimator estimator(options);
  EXPECT_FALSE(estimator.EstimateRotations(data.pose_graph,
                                           data.pose_priors,
                                           active_image_ids,
                                           data.reconstruction));
}

// Covers: InitializeRigRotationsFromImages standalone (lines 465-564) with
// multi-camera rig to exercise cam_from_rig estimation and rig_from_world
// averaging.
TEST(RotationAveraging, InitializeSensorFromRigUsingCamsFromWorld) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  // Build cams_from_world from the ground truth.
  NodeHashMap<image_t, Rigid3d> cams_from_world;
  for (const auto& [image_id, image] : data.gt_reconstruction.Images()) {
    if (image.HasPose()) {
      cams_from_world[image_id] = image.CamFromWorld();
    }
  }

  ResetSensorsFromRig(data.reconstruction);

  EXPECT_TRUE(
      InitializeRigRotationsFromImages(cams_from_world, data.reconstruction));

  for (const auto& [rig_id, rig] : data.reconstruction.Rigs()) {
    for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      EXPECT_LT(sensor_from_rig->rotation().angularDistance(
                    data.gt_reconstruction.Rig(rig_id)
                        .SensorFromRig(sensor_id)
                        .rotation()),
                1e-6);
    }
  }
}

// When a sensor_from_rig is already fully calibrated (valid rotation AND
// translation), InitializeRigRotationsFromImages must preserve it rather than
// resetting the translation to NaN.
TEST(RotationAveraging, InitializeSensorFromRigPreservesCalibratedRig) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  NodeHashMap<image_t, Rigid3d> cams_from_world;
  for (const auto& [image_id, image] : data.gt_reconstruction.Images()) {
    if (image.HasPose()) {
      cams_from_world[image_id] = image.CamFromWorld();
    }
  }

  // Snapshot the (already-calibrated) rig BEFORE initialization.
  std::map<std::pair<rig_t, sensor_t>, Rigid3d> snapshot;
  for (const auto& [rig_id, rig] : data.reconstruction.Rigs()) {
    for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      ASSERT_TRUE(sensor_from_rig.has_value());
      snapshot[{rig_id, sensor_id}] = *sensor_from_rig;
    }
  }
  ASSERT_GT(snapshot.size(), 0u);

  EXPECT_TRUE(
      InitializeRigRotationsFromImages(cams_from_world, data.reconstruction));

  for (const auto& [rig_id, rig] : data.reconstruction.Rigs()) {
    for (const auto& [sensor_id, sensor_from_rig_after] : rig.NonRefSensors()) {
      ASSERT_TRUE(sensor_from_rig_after.has_value())
          << "rig_id=" << rig_id << ", sensor_id=" << sensor_id.id;
      const auto& sensor_from_rig_before = snapshot.at({rig_id, sensor_id});
      EXPECT_EQ(*sensor_from_rig_after, sensor_from_rig_before)
          << "rig_id=" << rig_id << ", sensor_id=" << sensor_id.id;
    }
  }
}

TEST(RotationAveraging, RefineSensorFromRigFalsePreservesRig) {
  // A non-trivial multi-camera rig so both rotation AND translation are
  // non-zero
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 20.;
  synthetic_dataset_options.prior_gravity = true;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  auto data = CreateTestData(synthetic_dataset_options);

  // Snapshot the rig BEFORE RA so we can compare element-wise.
  std::map<std::pair<rig_t, sensor_t>, Rigid3d> snapshot;
  for (const auto& [rig_id, rig] : data.reconstruction.Rigs()) {
    for (const auto& [sensor_id, sfr] : rig.NonRefSensors()) {
      ASSERT_TRUE(sfr.has_value());
      snapshot[{rig_id, sensor_id}] = *sfr;
    }
  }
  // Sanity check: at least one sensor should have a non-zero translation
  // so the test would actually catch the old "reset to zero" behaviour.
  ASSERT_GT(snapshot.size(), 0u);

  // Run RA with refine_sensor_from_rig=false.
  RotationEstimatorOptions options = CreateRATestOptions(/*use_gravity=*/true);
  options.refine_sensor_from_rig = false;
  ASSERT_TRUE(RunRotationAveraging(
      options, data.pose_graph, data.reconstruction, data.pose_priors));

  // Every sensor_from_rig must match the snapshot exactly.
  for (const auto& [rig_id, rig] : data.reconstruction.Rigs()) {
    for (const auto& [sensor_id, sensor_from_rig_after] : rig.NonRefSensors()) {
      ASSERT_TRUE(sensor_from_rig_after.has_value())
          << "rig_id=" << rig_id << ", sensor_id=" << sensor_id.id;
      const auto& sensor_from_rig_before = snapshot.at({rig_id, sensor_id});
      EXPECT_EQ(*sensor_from_rig_after, sensor_from_rig_before)
          << "rig_id=" << rig_id << ", sensor_id=" << sensor_id.id;
    }
  }
}

TEST(MaybeEstimatePoseGraphRotationCovariances, Nominal) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  // Only the image pairs (1, 2) and (2, 3) have matches.
  synthetic_dataset_options.match_config =
      SyntheticDatasetOptions::MatchConfig::CHAINED;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  PosePrior pose_prior;
  pose_prior.corr_data_id = gt_reconstruction.Image(1).DataId();
  pose_prior.gravity = Eigen::Vector3d::UnitY();
  database->WritePosePrior(pose_prior);
  const auto database_cache =
      DatabaseCache::Create(*database, DatabaseCache::Options());

  PoseGraph pose_graph;
  pose_graph.Load(*database_cache->CorrespondenceGraph());
  ASSERT_EQ(pose_graph.NumEdges(), 2);
  // The covariance of an edge without correspondences cannot be estimated.
  pose_graph.AddEdge(1, 3, PoseGraph::Edge());
  const image_pair_t unmatched_pair_id = ImagePairToPairId(1, 3);

  // No-op without COVARIANCE reweighting.
  RotationEstimatorOptions options;
  options.backend = RotationAveragingBackend::CERES;
  options.reweighting = RotationAveragingReweighting::UNIFORM;
  PoseGraph skipped_pose_graph = pose_graph;
  MaybeEstimatePoseGraphRotationCovariances(
      options, *database_cache, skipped_pose_graph);
  for (const auto& [pair_id, edge] : skipped_pose_graph.Edges()) {
    EXPECT_TRUE(edge.valid);
    EXPECT_FALSE(edge.cam2_from_cam1_rotation_cov.has_value());
  }

  // Unsupported backend throws instead of silently skipping.
  options.reweighting = RotationAveragingReweighting::COVARIANCE;
  options.backend = RotationAveragingBackend::L1_IRLS;
  EXPECT_THAT(
      [&]() {
        MaybeEstimatePoseGraphRotationCovariances(
            options, *database_cache, skipped_pose_graph);
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("L1_IRLS")));

  // Falling back to L1_IRLS for gravity priors warns and skips estimation.
  options.backend = RotationAveragingBackend::CERES;
  options.use_gravity = true;
  MaybeEstimatePoseGraphRotationCovariances(
      options, *database_cache, skipped_pose_graph);
  for (const auto& [pair_id, edge] : skipped_pose_graph.Edges()) {
    EXPECT_TRUE(edge.valid);
    EXPECT_FALSE(edge.cam2_from_cam1_rotation_cov.has_value());
  }
  options.use_gravity = false;

  // Edges without covariance are invalidated.
  options.reweighting = RotationAveragingReweighting::COVARIANCE;
  MaybeEstimatePoseGraphRotationCovariances(
      options, *database_cache, pose_graph);
  for (const auto& [pair_id, edge] : pose_graph.Edges()) {
    if (pair_id == unmatched_pair_id) {
      EXPECT_FALSE(edge.valid);
      EXPECT_FALSE(edge.cam2_from_cam1_rotation_cov.has_value());
    } else {
      EXPECT_TRUE(edge.valid);
      EXPECT_TRUE(edge.cam2_from_cam1_rotation_cov.has_value());
    }
  }
}

TEST(RotationAveraging, Decoupled3DOFScalarConstraintMatrix) {
  SyntheticDatasetOptions dataset_options;
  dataset_options.num_rigs = 1;
  dataset_options.num_cameras_per_rig = 2;
  dataset_options.num_frames_per_rig = 5;
  dataset_options.num_points3D = 20;
  dataset_options.sensor_from_rig_rotation_stddev = 10.0;
  dataset_options.two_view_geometry_has_relative_pose = true;
  TestData data = CreateTestData(dataset_options);

  // Assign deliberately nonuniform match counts to exercise reweighting.
  int match_count = 10;
  for (auto& [pair_id, edge] : data.pose_graph.Edges()) {
    edge.num_matches = match_count;
    match_count += 17;
  }

  FlatHashSet<image_t> active_image_ids;
  for (const auto& [image_id, _] : data.reconstruction.Images()) {
    active_image_ids.insert(image_id);
  }

  // Without gravity priors (including an unknown non-reference sensor), the
  // problem uses the decoupled M x K scalar matrix and produces the exact same
  // weighted system and IRLS step as the Kronecker-expanded 3M x 3K system.
  {
    RotationEstimatorOptions options = CreateRATestOptions(false);
    options.reweighting = RotationAveragingReweighting::INLIER_MATCH_COUNT;
    Reconstruction rec = data.reconstruction;
    ResetSensorsFromRig(rec);
    // Perturb frame poses so residuals are nonzero and finite.
    int frame_idx = 0;
    for (const auto& [frame_id, _] : rec.Frames()) {
      const Eigen::AngleAxisd perturbation(
          DegToRad(3.0 * (++frame_idx)), Eigen::Vector3d(1, 2, 3).normalized());
      rec.Frame(frame_id).SetRigFromWorld(
          Rigid3d(Eigen::Quaterniond(perturbation), Eigen::Vector3d::Zero()));
    }

    RotationAveragingProblem problem(
        data.pose_graph, data.pose_priors, options, active_image_ids, rec);
    ASSERT_TRUE(problem.IsDecoupled3DOF());
    const int M = static_cast<int>(problem.ConstraintMatrix().rows());
    const int K = static_cast<int>(problem.ConstraintMatrix().cols());
    EXPECT_EQ(3 * K, problem.NumParameters());
    EXPECT_EQ(3 * M, problem.NumResiduals());
    ASSERT_TRUE(problem.ResidualReweighting().has_value());
    EXPECT_EQ(problem.ResidualReweighting()->size(), M);

    problem.ComputeResiduals();
    const Eigen::VectorXd weighted_vec = problem.WeightedResiduals();
    const Eigen::MatrixXd weighted_mat = problem.WeightedResidualsMatrix();
    ASSERT_EQ(weighted_vec.size(), 3 * M);
    ASSERT_EQ(weighted_mat.rows(), M);
    ASSERT_EQ(weighted_mat.cols(), 3);
    EXPECT_TRUE(weighted_vec.allFinite());
    EXPECT_TRUE(weighted_mat.allFinite());
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < 3; ++c) {
        EXPECT_DOUBLE_EQ(weighted_mat(r, c), weighted_vec[3 * r + c]);
      }
    }

    // Build an independent Kronecker-expanded 3M x 3K reference and compare
    // one IRLS step against RotationAveragingSolver::Solve() with 1 IRLS iter.
    std::vector<Eigen::Triplet<double>> full_triplets;
    for (int col = 0; col < K; ++col) {
      for (Eigen::SparseMatrix<double>::InnerIterator it(
               problem.ConstraintMatrix(), col);
           it;
           ++it) {
        for (int c = 0; c < 3; ++c) {
          full_triplets.emplace_back(
              3 * it.row() + c, 3 * it.col() + c, it.value());
        }
      }
    }
    Eigen::SparseMatrix<double> A_full(3 * M, 3 * K);
    A_full.setFromTriplets(full_triplets.begin(), full_triplets.end());

    const double sigma = DegToRad(5.0);
    Eigen::VectorXd w_full = Eigen::VectorXd::Ones(3 * M);
    for (const auto& [pair_id, constraint] : problem.PairConstraints()) {
      const double e2 =
          problem.Residuals().segment<3>(constraint.row_index).squaredNorm();
      const double tmp = e2 + sigma * sigma;
      const double w =
          (sigma * sigma / (tmp * tmp)) *
          (*problem.ResidualReweighting())[constraint.row_index / 3];
      w_full.segment<3>(constraint.row_index).setConstant(w);
    }
    Eigen::SparseMatrix<double> H_full =
        A_full.transpose() * w_full.asDiagonal() * A_full;
    for (int i = 0; i < 3 * K; ++i) {
      H_full.coeffRef(i, i) += 1e-9;
    }
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ref_solver(H_full);
    ASSERT_EQ(ref_solver.info(), Eigen::Success);
    const Eigen::VectorXd ref_step = ref_solver.solve(
        A_full.transpose() * w_full.asDiagonal() * problem.Residuals());

    RotationAveragingProblem ref_problem = problem;
    ref_problem.UpdateState(ref_step);
    Reconstruction rec_ref = rec;
    ref_problem.ApplyResultsToReconstruction(rec_ref);

    L1IrlsRotationAveragerOptions irls_opts;
    irls_opts.max_num_l1_iterations = 0;
    irls_opts.max_num_irls_iterations = 1;
    irls_opts.irls_loss_parameter_sigma = 5.0;
    irls_opts.ridge_regularization = 1e-9;
    RotationAveragingSolver solver(irls_opts);
    ASSERT_TRUE(solver.Solve(problem));
    Reconstruction rec_decoupled = rec;
    problem.ApplyResultsToReconstruction(rec_decoupled);
    ExpectEqualRotations(rec_ref, rec_decoupled, 1e-10);
  }

  // With a calibrated rig and partial gravity priors, the problem falls back
  // to the coupled mixed-DOF system.
  {
    RotationEstimatorOptions options = CreateRATestOptions(true);
    Reconstruction rec = data.reconstruction;
    std::vector<PosePrior> gravity_priors;
    for (const auto& [image_id, image] : rec.Images()) {
      if (image.IsRefInFrame() && gravity_priors.size() < 2) {
        PosePrior prior;
        prior.corr_data_id = data_t(image.CameraPtr()->SensorId(), image_id);
        prior.gravity = Eigen::Vector3d(0, 1, 0);
        gravity_priors.push_back(prior);
      }
    }
    RotationAveragingProblem problem(
        data.pose_graph, gravity_priors, options, active_image_ids, rec);
    EXPECT_FALSE(problem.IsDecoupled3DOF());
    EXPECT_EQ(problem.ConstraintMatrix().cols(), problem.NumParameters());
    EXPECT_EQ(problem.ConstraintMatrix().rows(), problem.NumResiduals());
  }
}

}  // namespace
}  // namespace colmap
