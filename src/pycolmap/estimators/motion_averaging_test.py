# SPDX-License-Identifier: BSD-3-Clause

from itertools import combinations

import numpy as np
import pytest

import pycolmap


def test_rotation_weight_type_enum() -> None:
    assert {
        k: int(v) for k, v in pycolmap.RotationWeightType.__members__.items()
    } == {
        "GEMAN_MCCLURE": 0,
        "HALF_NORM": 1,
    }


def test_rotation_averaging_reweighting_enum() -> None:
    assert {
        k: int(v)
        for k, v in pycolmap.RotationAveragingReweighting.__members__.items()
    } == {
        "UNIFORM": 0,
        "INLIER_MATCH_COUNT": 1,
        "COVARIANCE": 2,
    }


def test_rotation_averaging_backend_enum() -> None:
    assert {
        k: int(v)
        for k, v in pycolmap.RotationAveragingBackend.__members__.items()
    } == {
        "L1_IRLS": 0,
        "CERES": 1,
    }


def test_rotation_estimator_options_default_init() -> None:
    options = pycolmap.RotationEstimatorOptions()
    assert options is not None
    assert options.reweighting == pycolmap.RotationAveragingReweighting.UNIFORM
    assert options.backend == pycolmap.RotationAveragingBackend.L1_IRLS
    assert isinstance(options.l1_irls, pycolmap.L1IrlsRotationAveragerOptions)
    assert isinstance(options.ceres, pycolmap.CeresRotationAveragerOptions)
    assert options.ceres.loss_function_type == pycolmap.LossFunctionType.CAUCHY
    assert options.ceres.covariance_loss_scale == 3.0
    assert options.ceres.covariance_sigma_floor_deg == 0.02


def test_rotation_estimator_options_reweighting_readwrite() -> None:
    options = pycolmap.RotationEstimatorOptions()
    options.reweighting = (
        pycolmap.RotationAveragingReweighting.INLIER_MATCH_COUNT
    )
    assert (
        options.reweighting
        == pycolmap.RotationAveragingReweighting.INLIER_MATCH_COUNT
    )
    options.reweighting = "UNIFORM"  # type: ignore[assignment]
    assert options.reweighting == pycolmap.RotationAveragingReweighting.UNIFORM
    options.reweighting = "COVARIANCE"  # type: ignore[assignment]
    assert (
        options.reweighting == pycolmap.RotationAveragingReweighting.COVARIANCE
    )
    options.backend = "CERES"  # type: ignore[assignment]
    assert options.backend == pycolmap.RotationAveragingBackend.CERES
    options.ceres.loss_function_type = "HUBER"  # type: ignore[assignment]
    assert options.ceres.loss_function_type == pycolmap.LossFunctionType.HUBER


def test_rotation_estimator_options_l1_irls_readwrite() -> None:
    options = pycolmap.RotationEstimatorOptions()
    assert options.l1_irls.max_num_l1_iterations == 5
    assert (
        options.l1_irls.weight_type == pycolmap.RotationWeightType.GEMAN_MCCLURE
    )
    options.l1_irls.irls_loss_parameter_sigma = 2.0
    options.l1_irls.weight_type = "HALF_NORM"  # type: ignore[assignment]
    assert options.l1_irls.irls_loss_parameter_sigma == 2.0
    assert options.l1_irls.weight_type == pycolmap.RotationWeightType.HALF_NORM


def test_rotation_estimator_options_ceres_readwrite() -> None:
    options = pycolmap.RotationEstimatorOptions()
    assert options.ceres.max_num_warm_start_iterations == 5
    options.ceres.loss_function_scale = 0.1
    options.ceres.max_num_warm_start_iterations = 0
    options.ceres.covariance_loss_scale = 2.5
    options.ceres.covariance_sigma_floor_deg = 0.1
    assert options.ceres.loss_function_scale == 0.1
    assert options.ceres.max_num_warm_start_iterations == 0
    assert options.ceres.covariance_loss_scale == 2.5
    assert options.ceres.covariance_sigma_floor_deg == 0.1


def test_gravity_refiner_options_default_init() -> None:
    options = pycolmap.GravityRefinerOptions()
    assert options is not None


def test_gravity_refiner_options_max_outlier_ratio_readwrite() -> None:
    options = pycolmap.GravityRefinerOptions()
    assert isinstance(options.max_outlier_ratio, float)
    options.max_outlier_ratio = 0.5
    assert options.max_outlier_ratio == 0.5


def test_gravity_refiner_options_max_gravity_error_readwrite() -> None:
    options = pycolmap.GravityRefinerOptions()
    assert isinstance(options.max_gravity_error, float)
    options.max_gravity_error = 10.0
    assert options.max_gravity_error == 10.0


def test_gravity_refiner_options_min_num_neighbors_readwrite() -> None:
    options = pycolmap.GravityRefinerOptions()
    assert isinstance(options.min_num_neighbors, int)
    options.min_num_neighbors = 5
    assert options.min_num_neighbors == 5


def test_gravity_refinement_updates_original_priors(
    simple_camera: pycolmap.Camera,
) -> None:
    reconstruction = pycolmap.Reconstruction()
    reconstruction.add_camera_with_trivial_rig(simple_camera)
    priors = []
    for image_id in range(1, 5):
        image = pycolmap.Image(
            name=f"{image_id}.jpg", image_id=image_id, camera_id=1
        )
        reconstruction.add_image_with_trivial_frame(image, pycolmap.Rigid3d())
        priors.append(
            pycolmap.PosePrior(
                corr_data_id=image.data_id, gravity=np.array([0.0, 1.0, 0.0])
            )
        )
    pose_graph = pycolmap.PoseGraph()
    for image_id1, image_id2 in combinations(range(1, 5), 2):
        pose_graph.add_edge(
            image_id1, image_id2, pycolmap.PoseGraphEdge(pycolmap.Rigid3d())
        )
    priors[-1].gravity = np.array([1.0, 0.0, 0.0])
    pycolmap.run_gravity_refinement(
        pycolmap.GravityRefinerOptions(min_num_neighbors=3),
        pose_graph,
        reconstruction,
        priors,
    )
    np.testing.assert_allclose(priors[-1].gravity, [0, 1, 0], atol=1e-10)


def test_global_positioner_options_default_init() -> None:
    options = pycolmap.GlobalPositionerOptions()
    assert options.loss_function_scale == -1.0
    options.loss_function_scale = 0.1
    assert options.loss_function_scale == 0.1
    options.loss_function_scale = -1.0
    assert options.loss_function_scale == -1.0
    assert options.fix_first_scale
    assert options.uncalibrated_observation_weight == 0.5
    assert not options.initialize_scales_from_geometry
    options = pycolmap.GlobalPositionerOptions(
        fix_first_scale=False,
        uncalibrated_observation_weight=0.2,
        initialize_scales_from_geometry=True,
    )
    assert not options.fix_first_scale
    assert options.uncalibrated_observation_weight == 0.2
    assert options.initialize_scales_from_geometry


def test_global_positioner_prepared_problem() -> None:
    pyceres = pytest.importorskip("pyceres")
    dataset_options = pycolmap.SyntheticDatasetOptions()
    dataset_options.num_rigs = 1
    dataset_options.num_cameras_per_rig = 1
    dataset_options.num_frames_per_rig = 4
    dataset_options.num_points3D = 30
    reconstruction = pycolmap.synthesize_dataset(dataset_options)

    options = pycolmap.GlobalPositionerOptions()
    options.use_gpu = False
    options.random_seed = 42
    loss = pyceres.CauchyLoss(0.1)
    owner = pycolmap.create_default_global_positioner(
        options,
        pycolmap.PoseGraph(),
        reconstruction,
        loss_function=loss,
    )
    del loss
    point = next(iter(reconstruction.points3D.values())).xyz
    owner.extend_parameter_block_ordering()
    owner.extend_parameter_block_ordering([(point, 1)])
    with pytest.raises(ValueError, match="group assignment"):
        owner.extend_parameter_block_ordering([(point.copy(), 1)])
    assert owner.problem.num_residual_blocks() > 0
    assert owner.solve().IsSolutionUsable()


def test_global_positioner_observation_stddev() -> None:
    pyceres = pytest.importorskip("pyceres")
    dataset_options = pycolmap.SyntheticDatasetOptions()
    dataset_options.num_rigs = 1
    dataset_options.num_cameras_per_rig = 1
    dataset_options.num_frames_per_rig = 4
    dataset_options.num_points3D = 30
    reconstruction = pycolmap.synthesize_dataset(dataset_options)
    options = pycolmap.GlobalPositionerOptions()
    options.use_gpu = False
    options.generate_random_positions = False
    options.generate_random_points = False
    assert options.experimental_observation_stddev is None
    evaluation = pyceres.EvaluateOptions()
    evaluation.apply_loss_function = False
    costs = []
    for stddev in (1.0, 8.0):
        options.experimental_observation_stddev = stddev
        owner = pycolmap.create_default_global_positioner(
            options, pycolmap.PoseGraph(), reconstruction
        )
        residuals = np.asarray(owner.problem.evaluate_residuals(evaluation))
        assert residuals.size > 0
        costs.append(residuals @ residuals)
    np.testing.assert_allclose(costs[0], 64 * costs[1])
    options.experimental_observation_stddev = None
    assert options.experimental_observation_stddev is None


def test_global_positioner_frame_center_parameter_block() -> None:
    dataset_options = pycolmap.SyntheticDatasetOptions()
    dataset_options.num_rigs = 1
    dataset_options.num_cameras_per_rig = 1
    dataset_options.num_frames_per_rig = 4
    dataset_options.num_points3D = 30
    reconstruction = pycolmap.synthesize_dataset(dataset_options)
    options = pycolmap.GlobalPositionerOptions()
    options.use_gpu = False
    owner = pycolmap.create_default_global_positioner(
        options, pycolmap.PoseGraph(), reconstruction
    )
    frame_id = next(iter(reconstruction.frames))
    center = owner.frame_center_parameter_block(frame_id)
    assert center.shape == (3,)
    assert center.base is owner
    center[:] = [1.0, 2.0, 3.0]
    np.testing.assert_array_equal(
        owner.frame_center_parameter_block(frame_id), center
    )
    assert (
        owner.frame_center_parameter_block(max(reconstruction.frames) + 1)
        is None
    )
    del owner
    pytest.importorskip("pyceres")
    assert center.base.problem.has_parameter_block(center)


def test_maybe_estimate_pose_graph_rotation_covariances() -> None:
    dataset_options = pycolmap.SyntheticDatasetOptions()
    dataset_options.num_rigs = 1
    dataset_options.num_cameras_per_rig = 1
    dataset_options.num_frames_per_rig = 3
    dataset_options.num_points3D = 50
    dataset_options.two_view_geometry_has_relative_pose = True
    dataset_options.match_config = pycolmap.SyntheticDatasetMatchConfig.CHAINED
    with pycolmap.Database.open(":memory:") as database:
        pycolmap.synthesize_dataset(dataset_options, database)
        database_cache = pycolmap.DatabaseCache.create(
            database, pycolmap.DatabaseCacheOptions()
        )
    pose_graph = pycolmap.PoseGraph()
    pose_graph.load(database_cache.correspondence_graph)
    pose_graph.add_edge(1, 3, pycolmap.PoseGraphEdge())
    unmatched_pair_id = pycolmap.image_pair_to_pair_id(1, 3)

    options = pycolmap.RotationEstimatorOptions()
    options.reweighting = pycolmap.RotationAveragingReweighting.COVARIANCE
    with pytest.raises(ValueError, match="L1_IRLS"):
        pycolmap.maybe_estimate_pose_graph_rotation_covariances(
            options, database_cache, pose_graph
        )

    options.backend = pycolmap.RotationAveragingBackend.CERES
    pycolmap.maybe_estimate_pose_graph_rotation_covariances(
        options, database_cache, pose_graph
    )
    assert not pose_graph.edges[unmatched_pair_id].valid
    for pair_id, edge in pose_graph.edges.items():
        if pair_id != unmatched_pair_id:
            assert edge.valid
            assert edge.cam2_from_cam1_rotation_cov is not None

    reconstruction = pycolmap.Reconstruction()
    reconstruction.load(database_cache)
    assert pycolmap.run_rotation_averaging(
        options, pose_graph, reconstruction, []
    )
    assert reconstruction.num_reg_frames() == 3


def test_global_positioning_imu_options_default_init() -> None:
    options = pycolmap.GlobalPositioningImuOptions()
    assert options.imu_weight == 1.0
    assert options.loss_scale == 0.0
    assert options.estimate_accel_bias
    assert options.accel_bias_prior_stddev == 0.1
    assert options.min_num_edges == 10
    assert options.init_window_duration == 3.0
    assert options.inertial_only_refinement
    assert options.max_num_iterations == 500
    assert options.apply_metric_scale
    options = pycolmap.GlobalPositioningImuOptions(
        imu_weight=4.0, max_num_iterations=100
    )
    assert options.imu_weight == 4.0
    assert options.max_num_iterations == 100


def test_run_global_positioning_with_imu_without_edges() -> None:
    dataset_options = pycolmap.SyntheticDatasetOptions()
    dataset_options.num_rigs = 1
    dataset_options.num_cameras_per_rig = 1
    dataset_options.num_frames_per_rig = 4
    dataset_options.num_points3D = 30
    reconstruction = pycolmap.synthesize_dataset(dataset_options)
    options = pycolmap.GlobalPositionerOptions()
    options.use_gpu = False
    success, imu_states, summary = pycolmap.run_global_positioning_with_imu(
        options,
        pycolmap.GlobalPositioningImuOptions(),
        pycolmap.PoseGraph(),
        [pycolmap.inertial.RigImuEdges()],
        reconstruction,
    )
    assert not success
    assert imu_states == {}
    assert isinstance(summary, pycolmap.GlobalPositioningImuSummary)
    assert summary.num_edges == 0
    assert summary.num_vision_only_iterations > 0
    assert not reconstruction.has_metric_scale


@pytest.mark.parametrize(
    "name",
    [
        "maybe_estimate_pose_graph_rotation_covariances",
        "run_rotation_averaging",
        "run_gravity_refinement",
        "run_global_positioning",
        "run_global_positioning_with_imu",
    ],
)
def test_public_api_callable(name: str) -> None:
    assert callable(getattr(pycolmap, name))
