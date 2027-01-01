# SPDX-License-Identifier: BSD-3-Clause

import argparse
import copy
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pycolmap

from . import utils
from .utils import (
    OUTLIER_COMPONENT_ID,
    Metrics,
    SceneInfo,
    _pair_min_baseline,
    _parse_gpu_index,
    aggregate_scene_metrics,
    colmap_reconstruction,
    compute_abs_errors,
    compute_auc,
    compute_avg_metrics,
    compute_direction_scored_ratio,
    compute_grouped_abs_errors,
    compute_grouped_rel_errors,
    compute_image_depths,
    compute_recall,
    compute_rel_pose_error,
    compute_scene_errors,
    create_result_table,
    diff_metrics,
    filter_smallest_scenes_per_category,
    get_scores,
    is_threshold_noise_limited,
    panorama_reconstruction,
)


def _make_scene_info(category: str, scene: str, num_images: int) -> SceneInfo:
    return SceneInfo(
        dataset="dummy",
        category=category,
        scene=scene,
        num_images=num_images,
        workspace_path=Path("/tmp/workspace"),
        image_path=Path("/tmp/images"),
        sparse_gt_path=Path("/tmp/sparse_gt"),
        has_camera_priors=False,
        colmap_extra_args=[],
    )


def test_colmap_reconstruction_uses_scene_covisibility_min_shared_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene_info = SceneInfo(
        dataset="smerf-minimal",
        category="nyc",
        scene="nyc_minimal_0",
        num_images=2,
        workspace_path=tmp_path / "workspace",
        image_path=tmp_path / "images",
        sparse_gt_path=tmp_path / "sparse_gt",
        has_camera_priors=False,
        colmap_extra_args=[],
        covisibility_min_shared_points=1,
    )
    args = argparse.Namespace(
        colmap_path=Path("/usr/bin/colmap"),
        overwrite_database=False,
        overwrite_matches=False,
        overwrite_two_view_geometries=False,
        overwrite_reconstruction=False,
        use_gpu=False,
        random_seed=0,
        feature="sift",
        mapper="incremental",
        quality="high",
        max_num_features=-1,
        single_view_calibration=False,
        covisibility_frustum_near=None,
        covisibility_frustum_far=None,
        covisibility_max_viewing_angle=120.0,
        covisibility_min_shared_points=5,
    )
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(utils, "_run_with_log", lambda *a, **kw: 0)

    def fake_filter_covisibility(
        database_path: Path,
        sparse_gt: Any,
        near: float | None,
        far: float | None,
        max_angle: float,
        min_shared_points: int,
    ) -> None:
        recorded["min_shared_points"] = min_shared_points

    monkeypatch.setattr(utils, "filter_covisibility", fake_filter_covisibility)
    colmap_reconstruction(
        args,
        scene_info,
        covisibility_sparse_gt=pycolmap.Reconstruction(),
    )
    assert recorded["min_shared_points"] == 1


def test_panorama_reconstruction_uses_library_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    covisibility_path = tmp_path / "covisibility.npz"
    covisibility_path.touch()
    scene_info = SceneInfo(
        dataset="tartanair-v2-spherical",
        category="test",
        scene="scene",
        num_images=2,
        workspace_path=tmp_path / "workspace",
        image_path=tmp_path / "images",
        sparse_gt_path=tmp_path / "sparse_gt",
        has_camera_priors=False,
        colmap_extra_args=[],
        reconstruction_backend="panorama-spherical",
        covisibility_path=covisibility_path,
        covisibility_min_shared_points=1,
    )
    args = argparse.Namespace(
        overwrite_reconstruction=False,
        feature="sift",
        mapper="global",
        uncalibrated=False,
        single_view_calibration=False,
        filter_covisibility=True,
        covisibility_min_shared_points=5,
        random_seed=7,
        use_gpu=False,
    )
    call: dict[str, Any] = {}

    def reconstruct(
        input_image_path: Path, output_path: Path, options: Any
    ) -> dict[str, Any]:
        call.update(
            input_image_path=input_image_path,
            output_path=output_path,
            options=options,
        )
        return {}

    monkeypatch.setattr(utils.panorama, "reconstruct", reconstruct)
    panorama_reconstruction(args, scene_info, num_threads=3, gpu_index="2")

    assert call["input_image_path"] == scene_info.image_path
    assert call["output_path"] == scene_info.workspace_path
    options = call["options"]
    assert options.mapper.value == "global"
    assert options.render_type.value == "spherical"
    assert options.random_seed == 7
    assert options.num_threads == 3
    assert options.gpu_index == "2"
    assert not options.use_gpu
    assert options.covisibility_path == covisibility_path
    assert options.covisibility_min_shared_points == 1
    assert not options.show_progress


def test_panorama_reconstruction_rejects_calibration(tmp_path: Path) -> None:
    scene_info = SceneInfo(
        dataset="tartanair-v2-spherical",
        category="test",
        scene="scene",
        num_images=2,
        workspace_path=tmp_path / "workspace",
        image_path=tmp_path / "images",
        sparse_gt_path=tmp_path / "sparse_gt",
        has_camera_priors=False,
        colmap_extra_args=[],
        reconstruction_backend="panorama-spherical",
    )
    args = argparse.Namespace(
        overwrite_reconstruction=False,
        feature="sift",
        mapper="global",
        uncalibrated=False,
        single_view_calibration=True,
    )

    with pytest.raises(
        ValueError, match="does not support learned calibration"
    ):
        panorama_reconstruction(args, scene_info, num_threads=1, gpu_index="-1")


def test_learned_calibration_disables_gt_camera_priors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene_info = SceneInfo(
        dataset="dummy",
        category="test",
        scene="scene",
        num_images=1,
        workspace_path=tmp_path / "workspace",
        image_path=tmp_path / "images",
        sparse_gt_path=tmp_path / "sparse_gt",
        has_camera_priors=True,
        colmap_extra_args=[],
    )
    args = argparse.Namespace(
        uncalibrated=False,
        single_view_calibration=True,
        filter_covisibility=False,
    )

    dataset: Any = argparse.Namespace(
        position_accuracy_gt=0.0,
        rotation_accuracy_gt=0.0,
        supports_covisibility_filtering=False,
        prepare_scene=lambda _: None,
    )

    sparse_gt = object()
    call: dict[str, Any] = {}

    monkeypatch.setattr(utils.pycolmap, "Reconstruction", lambda _: sparse_gt)

    class StopAfterReconstruction(Exception):
        pass

    def reconstruct(**kwargs: Any) -> None:
        call.update(kwargs)
        raise StopAfterReconstruction

    monkeypatch.setattr(utils, "colmap_reconstruction", reconstruct)
    with pytest.raises(StopAfterReconstruction):
        utils.process_scene(args, scene_info, dataset, num_threads=1)

    assert call["camera_priors_sparse_gt"] is None


def test_set_cameras_from_gt_with_rig(tmp_path: Path) -> None:
    database_path = tmp_path / "database.db"
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_cameras_per_rig = 2
    options.num_frames_per_rig = 3
    options.prior_gravity = True
    with pycolmap.Database.open(str(database_path)) as database:
        sparse_gt = pycolmap.synthesize_dataset(options, database)
    # Only the USER source must be written, whatever the source of the GT.
    for camera in sparse_gt.cameras.values():
        camera.source = pycolmap.CameraSource.GUESS
    (gt_rig,) = [copy.copy(rig) for rig in sparse_gt.rigs.values()]
    (gt_sensor_id,) = gt_rig.non_ref_sensors
    gt_frame_ids = sorted(sparse_gt.frames)

    utils.set_cameras_from_gt(
        database_path, sparse_gt, ["camera000001_", "camera000002_"]
    )

    with pycolmap.Database.open(str(database_path)) as database:
        images = {image.image_id: image for image in database.read_all_images()}
        (rig,) = database.read_all_rigs()
        assert rig.ref_sensor_id == gt_rig.ref_sensor_id
        sensor_from_rig = rig.sensor_from_rig(gt_sensor_id)
        assert sensor_from_rig is not None
        np.testing.assert_allclose(
            sensor_from_rig.matrix(),
            gt_rig.sensor_from_rig(gt_sensor_id).matrix(),
            atol=1e-9,
        )
        frames = database.read_all_frames()
        assert len(frames) == options.num_frames_per_rig
        for frame in frames:
            frame_names = {
                images[data_id.id].name.split("_")[1]
                for data_id in frame.data_ids
            }
            assert frame.num_data_ids() == 2
            assert len(frame_names) == 1
        pose_priors = database.read_all_pose_priors()
        assert len(pose_priors) == len(images)
        for pose_prior in pose_priors:
            image = images[pose_prior.corr_data_id.id]
            assert pose_prior.corr_data_id == image.data_id
        for calibrations in database.read_all_camera_sources().values():
            assert list(calibrations) == [pycolmap.CameraSource.USER]
    # The rigs and frames of the GT are not modified.
    (rig,) = sparse_gt.rigs.values()
    assert rig.rig_id == gt_rig.rig_id
    assert rig.sensor_from_rig(gt_sensor_id) == gt_rig.sensor_from_rig(
        gt_sensor_id
    )
    assert sorted(sparse_gt.frames) == gt_frame_ids


def test_set_cameras_from_gt_rejects_images_missing_from_gt(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "database.db"
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 2
    with pycolmap.Database.open(str(database_path)) as database:
        sparse_gt = pycolmap.synthesize_dataset(options, database)
        cameras = database.read_all_cameras()
    # Rename one GT image, so that its database image is missing from the GT.
    gt_image = next(iter(sparse_gt.images.values()))
    missing_name = gt_image.name
    gt_image.name = "renamed.png"

    with pytest.raises(ValueError, match=missing_name):
        utils.set_cameras_from_gt(database_path, sparse_gt)

    # The database is not modified.
    with pycolmap.Database.open(str(database_path)) as database:
        assert database.read_all_cameras() == cameras


@pytest.mark.parametrize(
    ("has_camera_priors", "fix_camera_priors", "expect_fixed"),
    [(True, False, False), (True, True, True), (False, True, False)],
)
def test_colmap_reconstruction_fixes_camera_priors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_camera_priors: bool,
    fix_camera_priors: bool,
    expect_fixed: bool,
) -> None:
    args = argparse.Namespace(
        overwrite_database=False,
        overwrite_reconstruction=False,
        overwrite_matches=False,
        overwrite_two_view_geometries=False,
        colmap_path=Path("colmap"),
        use_gpu=False,
        random_seed=0,
        feature="sift",
        mapper="global",
        quality="high",
        max_num_features=-1,
        single_view_calibration=False,
    )
    commands: list[list[Any]] = []
    monkeypatch.setattr(
        utils,
        "_run_with_log",
        lambda cmd, *args, **kwargs: commands.append(cmd),
    )
    monkeypatch.setattr(utils, "set_cameras_from_gt", lambda *args: None)

    scene_info = SceneInfo(
        dataset="dummy",
        category="dslr",
        scene="scene",
        num_images=1,
        workspace_path=tmp_path,
        image_path=tmp_path / "images",
        sparse_gt_path=tmp_path / "sparse_gt",
        has_camera_priors=True,
        fix_camera_priors=fix_camera_priors,
        colmap_extra_args=[],
    )
    utils.colmap_reconstruction(
        args=args,
        scene_info=scene_info,
        camera_priors_sparse_gt=(
            pycolmap.Reconstruction() if has_camera_priors else None
        ),
    )

    extraction, matching, sparse = commands
    assert "--refine_intrinsics" not in extraction
    assert "--refine_intrinsics" not in matching
    assert (sparse[-2:] == ["--refine_intrinsics", "0"]) == expect_fixed


def test_set_cameras_from_gt(tmp_path: Path) -> None:
    database_path = tmp_path / "database.db"
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 4
    options.prior_gravity = True
    with pycolmap.Database.open(str(database_path)) as database:
        pycolmap.synthesize_dataset(options, database)
        images = database.read_all_images()
    # The extraction shares one camera, while the GT has two cameras.
    assert len({image.camera_id for image in images}) == 1

    sparse_gt = pycolmap.Reconstruction()
    gt_camera_ids = [5, 7]
    for camera_id, focal_length in zip(gt_camera_ids, [100, 200], strict=True):
        sparse_gt.add_camera_with_trivial_rig(
            pycolmap.Camera.create_from_model_id(
                camera_id, pycolmap.CameraModelId.PINHOLE, focal_length, 64, 48
            )
        )
    gt_camera_id_by_name = {}
    for image in images:
        gt_camera_id = gt_camera_ids[image.image_id % 2]
        gt_camera_id_by_name[image.name] = gt_camera_id
        sparse_gt.add_image_with_trivial_frame(
            pycolmap.Image(
                name=image.name,
                camera_id=gt_camera_id,
                image_id=image.image_id,
            ),
            pycolmap.Rigid3d(),
        )

    gt_cameras = {
        camera_id: copy.copy(camera)
        for camera_id, camera in sparse_gt.cameras.items()
    }

    utils.set_cameras_from_gt(database_path, sparse_gt)

    with pycolmap.Database.open(str(database_path)) as database:
        cameras = {
            camera.camera_id: camera for camera in database.read_all_cameras()
        }
        assert len(cameras) == 2
        images = database.read_all_images()
        for image in images:
            camera = cameras[image.camera_id]
            gt_camera = sparse_gt.cameras[gt_camera_id_by_name[image.name]]
            np.testing.assert_array_equal(camera.params, gt_camera.params)
            assert camera.source == pycolmap.CameraSource.USER
        frames = database.read_all_frames()
        assert len(frames) == len(images)
        rigs = {rig.rig_id: rig for rig in database.read_all_rigs()}
        assert len(rigs) == 2
        data_ids = {image.image_id: image.data_id for image in images}
        for frame in frames:
            (data_id,) = frame.data_ids
            assert data_id == data_ids[data_id.id]
            assert rigs[frame.rig_id].ref_sensor_id == data_id.sensor_id
        pose_priors = database.read_all_pose_priors()
        assert len(pose_priors) == len(images)
        for pose_prior in pose_priors:
            assert (
                pose_prior.corr_data_id == data_ids[pose_prior.corr_data_id.id]
            )
        # The database remains consistent for the mappers.
        cache = pycolmap.DatabaseCache.create(
            database, pycolmap.DatabaseCacheOptions()
        )
        assert cache.num_cameras() == 2
        assert cache.num_rigs() == 2
        assert cache.num_frames() == len(images)
        assert cache.num_images() == len(images)
    # The GT cameras are not modified, including their source.
    assert dict(sparse_gt.cameras) == gt_cameras


class TestFilterSmallestScenesPerCategory:
    def test_picks_smallest_per_category(self) -> None:
        scenes = [
            _make_scene_info("a", "a3", 30),
            _make_scene_info("a", "a1", 10),
            _make_scene_info("a", "a2", 20),
            _make_scene_info("b", "b2", 5),
            _make_scene_info("b", "b1", 1),
        ]
        result = filter_smallest_scenes_per_category(scenes, num_scenes=2)
        names = [(s.category, s.scene) for s in result]
        assert names == [("a", "a1"), ("a", "a2"), ("b", "b2"), ("b", "b1")]

    def test_preserves_input_order(self) -> None:
        scenes = [
            _make_scene_info("a", "a3", 30),
            _make_scene_info("a", "a1", 10),
            _make_scene_info("a", "a2", 20),
        ]
        result = filter_smallest_scenes_per_category(scenes, num_scenes=2)
        # Smallest are a1 and a2, but the original order (a3, a1, a2) must
        # be preserved among the kept scenes.
        assert [s.scene for s in result] == ["a1", "a2"]

    def test_num_scenes_larger_than_category_size(self) -> None:
        scenes = [
            _make_scene_info("a", "a1", 10),
            _make_scene_info("a", "a2", 20),
            _make_scene_info("b", "b1", 5),
        ]
        result = filter_smallest_scenes_per_category(scenes, num_scenes=10)
        # All scenes are kept since each category has fewer than num_scenes.
        assert [s.scene for s in result] == ["a1", "a2", "b1"]

    def test_num_scenes_one(self) -> None:
        scenes = [
            _make_scene_info("a", "a1", 10),
            _make_scene_info("a", "a2", 5),
            _make_scene_info("b", "b1", 100),
            _make_scene_info("b", "b2", 50),
        ]
        result = filter_smallest_scenes_per_category(scenes, num_scenes=1)
        assert sorted((s.category, s.scene) for s in result) == [
            ("a", "a2"),
            ("b", "b2"),
        ]

    def test_empty_input(self) -> None:
        assert filter_smallest_scenes_per_category([], num_scenes=3) == []

    def test_ties_broken_stably(self) -> None:
        # When several scenes share the same num_images, sorting must be
        # stable so we keep the ones that appeared first in the input.
        scenes = [
            _make_scene_info("a", "a1", 10),
            _make_scene_info("a", "a2", 10),
            _make_scene_info("a", "a3", 10),
        ]
        result = filter_smallest_scenes_per_category(scenes, num_scenes=2)
        assert [s.scene for s in result] == ["a1", "a2"]


class TestParseGpuIndex:
    @staticmethod
    def _make_args(gpu_index: str) -> argparse.Namespace:
        return argparse.Namespace(gpu_index=gpu_index)

    def test_single_gpu(self) -> None:
        assert _parse_gpu_index(self._make_args("0")) == [0]

    def test_multiple_gpus(self) -> None:
        assert _parse_gpu_index(self._make_args("0,1,2")) == [0, 1, 2]

    def test_trailing_comma(self) -> None:
        assert _parse_gpu_index(self._make_args("1,")) == [1]

    def test_empty_string(self) -> None:
        assert _parse_gpu_index(self._make_args("")) == [-1]

    def test_only_commas(self) -> None:
        assert _parse_gpu_index(self._make_args(",")) == [-1]

    def test_auto_detect(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pycolmap, "has_cuda", True)
        monkeypatch.setattr(
            pycolmap, "get_num_cuda_devices", lambda: 3, raising=False
        )
        assert _parse_gpu_index(self._make_args("-1")) == [0, 1, 2]

    def test_auto_detect_no_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pycolmap, "has_cuda", True)
        monkeypatch.setattr(
            pycolmap, "get_num_cuda_devices", lambda: 0, raising=False
        )
        assert _parse_gpu_index(self._make_args("-1")) == [-1]


@pytest.mark.parametrize("absolute", [False, True])
def test_pooled_auc_uses_a_distance_floor_only_for_absolute_errors(
    absolute: bool,
) -> None:
    errors = np.array([0.01, 0.02, 0.03])
    thresholds = np.array([0.1])
    error_type = "absolute_auc" if absolute else "relative_auc"
    expected = compute_auc(
        errors, thresholds, min_error=0.05 if absolute else 0
    )
    scene = Metrics(
        recalls=compute_recall(errors, thresholds),
        aucs=expected,
        error_thresholds=thresholds,
        error_type=error_type,
        num_images=3,
        num_reg_images=3,
        num_components=1,
        largest_component=3,
        errors=errors,
        position_accuracy_gt=0.05,
    )
    result = aggregate_scene_metrics([("scene", scene)], thresholds, error_type)
    np.testing.assert_allclose(result["__all__"].aucs, expected)


class TestComputeAuc:
    def test_simple_uniform_errors(self) -> None:
        errors = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        thresholds = np.array([0.25, 0.5, 1.0])
        aucs = compute_auc(errors, thresholds)
        np.testing.assert_almost_equal(aucs[0], 24.0, decimal=5)
        np.testing.assert_almost_equal(aucs[1], 50.0, decimal=5)
        np.testing.assert_almost_equal(aucs[2], 75.0, decimal=5)

    def test_all_errors_zero(self) -> None:
        errors = np.array([0.0, 0.0, 0.0])
        thresholds = np.array([0.5, 1.0])
        aucs = compute_auc(errors, thresholds)
        np.testing.assert_array_almost_equal(aucs, [100.0, 100.0])

    def test_empty_errors(self) -> None:
        errors = np.array([])
        thresholds = np.array([0.5, 1.0])
        with pytest.raises(ValueError, match="No errors to evaluate"):
            compute_auc(errors, thresholds)

    def test_all_errors_above_threshold(self) -> None:
        errors = np.array([10.0, 20.0, 30.0])
        thresholds = np.array([5.0])
        aucs = compute_auc(errors, thresholds)
        np.testing.assert_almost_equal(aucs[0], 0.0)

    def test_all_errors_below_threshold(self) -> None:
        errors = np.array([0.1, 0.2, 0.3])
        thresholds = np.array([1.0])
        aucs = compute_auc(errors, thresholds)
        np.testing.assert_almost_equal(aucs[0], 85.0, decimal=5)

    def test_inf_errors(self) -> None:
        errors = np.array([0.1, 0.2, np.inf, np.inf])
        thresholds = np.array([0.5, 1.0])
        aucs = compute_auc(errors, thresholds)
        assert np.all(aucs >= 0)
        assert np.all(aucs <= 100)

    def test_single_error(self) -> None:
        errors = np.array([0.5])
        thresholds = np.array([0.3, 1.0])
        aucs = compute_auc(errors, thresholds)
        assert len(aucs) == 2
        np.testing.assert_almost_equal(aucs[0], 0.0)
        np.testing.assert_almost_equal(aucs[1], 75.0)


class TestComputeRecall:
    def test_basic_recall(self) -> None:
        errors = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        thresholds = np.array([0.05, 0.25, 0.5, 1.0])
        recalls = compute_recall(errors, thresholds)
        assert len(recalls) == 4
        assert recalls[3] >= recalls[2] >= recalls[1] >= recalls[0]
        assert np.all(recalls >= 0)
        assert np.all(recalls <= 100)

    def test_empty_errors(self) -> None:
        errors = np.array([])
        thresholds = np.array([0.5, 1.0])
        with pytest.raises(ValueError, match="No errors to evaluate"):
            compute_recall(errors, thresholds)

    def test_all_errors_above_threshold(self) -> None:
        errors = np.array([10.0, 20.0, 30.0])
        thresholds = np.array([5.0])
        recalls = compute_recall(errors, thresholds)
        np.testing.assert_almost_equal(recalls[0], 0.0)

    def test_all_errors_below_threshold(self) -> None:
        errors = np.array([0.1, 0.2, 0.3])
        thresholds = np.array([1.0])
        recalls = compute_recall(errors, thresholds)
        np.testing.assert_almost_equal(recalls[0], 100.0)

    def test_exact_threshold(self) -> None:
        errors = np.array([0.1, 0.5, 0.9])
        thresholds = np.array([0.5])
        recalls = compute_recall(errors, thresholds)
        np.testing.assert_almost_equal(recalls[0], 200.0 / 3.0)

    def test_multiple_thresholds(self) -> None:
        errors = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        thresholds = np.array([2.0, 3.0, 4.0])
        recalls = compute_recall(errors, thresholds)
        np.testing.assert_almost_equal(recalls[0], 40.0)
        np.testing.assert_almost_equal(recalls[1], 60.0)
        np.testing.assert_almost_equal(recalls[2], 80.0)


class TestComputeAvgMetrics:
    def test_single_scene(self) -> None:
        scene_metrics = {
            "scene1": Metrics(
                aucs=np.array([10.0, 20.0, 30.0]),
                recalls=np.array([15.0, 25.0, 35.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            )
        }
        aucs, recalls = compute_avg_metrics(scene_metrics)
        np.testing.assert_array_equal(aucs, [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(recalls, [15.0, 25.0, 35.0])

    def test_multiple_scenes(self) -> None:
        scene_metrics = {
            "scene1": Metrics(
                aucs=np.array([10.0, 20.0, 30.0]),
                recalls=np.array([15.0, 25.0, 35.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            ),
            "scene2": Metrics(
                aucs=np.array([20.0, 30.0, 40.0]),
                recalls=np.array([25.0, 35.0, 45.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            ),
        }
        aucs, recalls = compute_avg_metrics(scene_metrics)
        np.testing.assert_array_equal(aucs, [15.0, 25.0, 35.0])
        np.testing.assert_array_equal(recalls, [20.0, 30.0, 40.0])

    def test_skip_special_scenes(self) -> None:
        scene_metrics = {
            "scene1": Metrics(
                aucs=np.array([10.0, 20.0, 30.0]),
                recalls=np.array([15.0, 25.0, 35.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            ),
            "__avg__": Metrics(
                aucs=np.array([50.0, 60.0, 70.0]),
                recalls=np.array([55.0, 65.0, 75.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            ),
            "__all__": Metrics(
                aucs=np.array([80.0, 90.0, 100.0]),
                recalls=np.array([85.0, 95.0, 105.0]),
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
                num_images=100,
                num_reg_images=90,
                num_components=1,
                largest_component=90,
            ),
        }
        aucs, recalls = compute_avg_metrics(scene_metrics)
        # Should only average scene1, not __avg__ or __all__
        np.testing.assert_array_equal(aucs, [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(recalls, [15.0, 25.0, 35.0])


class TestAggregateSceneMetrics:
    @staticmethod
    def _make_metrics(
        aucs: Sequence[float],
        recalls: Sequence[float],
        errors: Sequence[float],
        num_images: int = 100,
        num_reg_images: int = 90,
    ) -> Metrics:
        return Metrics(
            aucs=np.array(aucs, dtype=float),
            recalls=np.array(recalls, dtype=float),
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_auc",
            num_images=num_images,
            num_reg_images=num_reg_images,
            num_components=1,
            largest_component=num_reg_images,
            errors=np.array(errors, dtype=float),
            position_accuracy_gt=0.01,
        )

    def test_avg_and_all(self) -> None:
        scene_metrics = [
            (
                "scene1",
                self._make_metrics([10, 20, 30], [15, 25, 35], [0.1, 0.5]),
            ),
            (
                "scene2",
                self._make_metrics([20, 30, 40], [25, 35, 45], [0.2, 1.5]),
            ),
        ]
        summary = aggregate_scene_metrics(
            scene_metrics,
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_auc",
        )
        np.testing.assert_array_equal(
            summary["__avg__"].aucs, [15.0, 25.0, 35.0]
        )
        np.testing.assert_array_equal(
            summary["__avg__"].recalls, [20.0, 30.0, 40.0]
        )
        assert summary["__avg__"].num_images == 100
        assert summary["__avg__"].num_reg_images == 90
        np.testing.assert_array_equal(
            summary["__all__"].errors, [0.1, 0.5, 0.2, 1.5]
        )
        # __all__ aggregates totals (not means).
        assert summary["__all__"].num_images == 200
        assert summary["__all__"].num_reg_images == 180

    def test_skips_special_entries(self) -> None:
        real = self._make_metrics([10, 20, 30], [15, 25, 35], [0.1])
        special = self._make_metrics(
            [99, 99, 99], [99, 99, 99], [9.0], num_images=999
        )
        summary = aggregate_scene_metrics(
            [("scene1", real), ("__avg__", special), ("__all__", special)],
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_auc",
        )
        np.testing.assert_array_equal(summary["__avg__"].aucs, real.aucs)
        np.testing.assert_array_equal(summary["__all__"].errors, [0.1])

    def test_empty_input(self) -> None:
        assert (
            aggregate_scene_metrics(
                [],
                error_thresholds=np.array([0.5, 1.0, 2.0]),
                error_type="relative_auc",
            )
            == {}
        )

    def test_no_errors_omits_all(self) -> None:
        # When no scene carries raw errors (e.g. metrics restored without
        # the errors field), __all__ cannot be reconstructed.
        scene_metrics = [
            ("scene1", self._make_metrics([10, 20, 30], [15, 25, 35], [])),
            ("scene2", self._make_metrics([20, 30, 40], [25, 35, 45], [])),
        ]
        summary = aggregate_scene_metrics(
            scene_metrics,
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_auc",
        )
        assert "__all__" not in summary
        assert "__avg__" in summary


class TestGetScores:
    def test_get_auc_scores(self) -> None:
        metrics = Metrics(
            aucs=np.array([10.0, 20.0, 30.0]),
            recalls=np.array([15.0, 25.0, 35.0]),
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_auc",
            num_images=100,
            num_reg_images=90,
            num_components=1,
            largest_component=90,
        )
        scores = get_scores("relative_auc", metrics)
        np.testing.assert_array_equal(scores, metrics.aucs)

    def test_get_recall_scores(self) -> None:
        metrics = Metrics(
            aucs=np.array([10.0, 20.0, 30.0]),
            recalls=np.array([15.0, 25.0, 35.0]),
            error_thresholds=np.array([0.5, 1.0, 2.0]),
            error_type="relative_recall",
            num_images=100,
            num_reg_images=90,
            num_components=1,
            largest_component=90,
        )
        scores = get_scores("relative_recall", metrics)
        np.testing.assert_array_equal(scores, metrics.recalls)


class TestDiffMetrics:
    def test_nominal(self) -> None:
        metrics_a = {
            "dataset1": {
                "category1": {
                    "scene1": Metrics(
                        aucs=np.array([20.0, 30.0, 40.0]),
                        recalls=np.array([25.0, 35.0, 45.0]),
                        error_thresholds=np.array([0.5, 1.0, 2.0]),
                        error_type="relative_auc",
                        num_images=100,
                        num_reg_images=90,
                        num_components=2,
                        largest_component=80,
                    )
                }
            }
        }
        metrics_b = {
            "dataset1": {
                "category1": {
                    "scene1": Metrics(
                        aucs=np.array([10.0, 20.0, 30.0]),
                        recalls=np.array([15.0, 25.0, 35.0]),
                        error_thresholds=np.array([0.5, 1.0, 2.0]),
                        error_type="relative_auc",
                        num_images=100,
                        num_reg_images=85,
                        num_components=1,
                        largest_component=85,
                    )
                }
            }
        }
        diff = diff_metrics(metrics_a, metrics_b)

        scene_diff = diff["dataset1"]["category1"]["scene1"]
        np.testing.assert_array_equal(scene_diff.aucs, [10.0, 10.0, 10.0])
        np.testing.assert_array_equal(scene_diff.recalls, [10.0, 10.0, 10.0])
        assert scene_diff.num_reg_images == 5
        assert scene_diff.num_components == 1


@pytest.mark.parametrize(
    ("changed_report", "thresholds", "error_type"),
    [
        ("b0", [10.0, 20.0], "relative_auc"),
        ("a1", [10.0, 20.0], "relative_auc"),
        ("b0", [1.0, 2.0], "relative_recall"),
    ],
)
def test_compare_reports_rejects_incompatible_seeded_metrics(
    monkeypatch: pytest.MonkeyPatch,
    changed_report: str,
    thresholds: list[float],
    error_type: str,
) -> None:
    paths_a = [Path("a0"), Path("a1")]
    paths_b = [Path("b0"), Path("b1")]
    reports = {}
    for path in paths_a + paths_b:
        changed = path.name == changed_report
        metrics = Metrics(
            aucs=np.array([20.0, 30.0]),
            recalls=np.array([40.0, 50.0]),
            error_thresholds=np.array(thresholds if changed else [1.0, 2.0]),
            error_type=error_type if changed else "relative_auc",
            num_images=2,
            num_reg_images=2,
            num_components=1,
            largest_component=2,
        )
        reports[path] = {"toy": {"cat": {"scene": metrics}}}
    monkeypatch.setattr(utils, "load_report", reports.__getitem__)

    with pytest.raises(
        ValueError, match="Inconsistent error thresholds or types"
    ):
        utils.compare_reports(paths_a, paths_b)


def create_test_reconstruction() -> pycolmap.Reconstruction:
    pycolmap.set_random_seed(0)
    synthetic_dataset_options = pycolmap.SyntheticDatasetOptions()
    synthetic_dataset_options.num_cameras_per_rig = 1
    synthetic_dataset_options.num_frames_per_rig = 5
    synthetic_dataset_options.num_points3D = 0
    return pycolmap.synthesize_dataset(synthetic_dataset_options)


def extract_sub_reconstruction(
    reconstruction: pycolmap.Reconstruction, keep_names: Iterable[str]
) -> pycolmap.Reconstruction:
    """Build a copy of reconstruction containing only the given image names.

    Mirrors what a real sub-model loaded from disk looks like: its images map
    holds exactly the registered subset. Rebuilding from a private copy keeps
    the source reconstruction untouched.
    """
    keep_names = set(keep_names)
    source = pycolmap.Reconstruction(reconstruction)
    keep_frame_ids = {
        image.frame_id
        for image in source.images.values()
        if image.name in keep_names
    }
    sub = pycolmap.Reconstruction()
    for camera in source.cameras.values():
        sub.add_camera(camera)
    for rig in source.rigs.values():
        sub.add_rig(rig)
    for frame in source.frames.values():
        if frame.frame_id in keep_frame_ids:
            frame.reset_rig_ptr()
            sub.add_frame(frame)
    for image in source.images.values():
        if image.name in keep_names:
            image.reset_camera_ptr()
            image.reset_frame_ptr()
            sub.add_image(image)
    for frame_id in keep_frame_ids:
        sub.register_frame(frame_id)
    return sub


class TestComputeAbsErrors:
    def test_identical_reconstruction(self) -> None:
        reconstruction = create_test_reconstruction()

        dts, dRs = compute_abs_errors(
            sparse_gt=reconstruction, sparse=reconstruction
        )

        assert len(dts) == reconstruction.num_images()
        assert len(dRs) == reconstruction.num_images()
        np.testing.assert_allclose(dts, 0.0, atol=1e-10)
        np.testing.assert_allclose(dRs, 0.0, atol=1e-10)

    def test_transformed_reconstruction(self) -> None:
        gt_reconstruction = create_test_reconstruction()
        reconstruction = create_test_reconstruction()
        translation = np.array([1, 2, 3])
        for frame in reconstruction.frames.values():
            world_from_rig = frame.rig_from_world.inverse()
            world_from_rig.rotation = (
                world_from_rig.rotation * pycolmap.Rotation3d([0, 1, 0, 0])
            )
            world_from_rig.translation += translation
            frame.rig_from_world = world_from_rig.inverse()

        dts, dRs = compute_abs_errors(
            sparse_gt=gt_reconstruction, sparse=reconstruction
        )

        assert len(dts) == reconstruction.num_images()
        assert len(dRs) == reconstruction.num_images()
        np.testing.assert_allclose(dts, np.linalg.norm(translation), atol=1e-10)
        np.testing.assert_allclose(dRs, 180.0, atol=1e-10)


def _single_gt_cluster(
    reconstruction: pycolmap.Reconstruction,
) -> dict[str, int]:
    """Map every image of a reconstruction to a single GT cluster (id 0)."""
    return {image.name: 0 for image in reconstruction.images.values()}


class TestComputeGroupedRelErrors:
    def test_identical_reconstruction(self) -> None:
        reconstruction = create_test_reconstruction()

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=_single_gt_cluster(reconstruction),
            min_proj_center_dist=0.01,
        )

        num_images = reconstruction.num_images()
        # A n B covers every ordered pair; A - B and B - A are empty.
        assert len(errors) == num_images * (num_images - 1)
        np.testing.assert_allclose(errors, 0.0, atol=1e-5)

    @pytest.mark.parametrize("scale", [1e-200, 1e-12, 1.0, 1e200])
    def test_transformed_reconstruction(self, scale: float) -> None:
        gt_reconstruction = create_test_reconstruction()
        reconstruction = create_test_reconstruction()
        # A global similarity transform leaves relative poses unchanged.
        reconstruction.transform(
            pycolmap.Sim3d(
                scale,
                pycolmap.Rotation3d(np.array([0, 1, 0, 0])),
                scale * np.array([1.0, 2.0, 3.0]),
            )
        )

        errors = compute_grouped_rel_errors(
            sparse_gt=gt_reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=_single_gt_cluster(gt_reconstruction),
            min_proj_center_dist=0.01,
        )

        num_images = reconstruction.num_images()
        assert len(errors) == num_images * (num_images - 1)
        np.testing.assert_allclose(errors, 0.0, atol=1e-5)

    def test_different_reconstructions(self) -> None:
        gt_reconstruction = create_test_reconstruction()
        reconstruction = create_test_reconstruction()
        for image in reconstruction.images.values():
            image.frame.rig_from_world.rotation = (
                pycolmap.Rotation3d(np.array([0, 1, 0, 0]))
                * image.frame.rig_from_world.rotation
            )
            image.frame.rig_from_world.translation += np.array([1, 2, 3])

        errors = compute_grouped_rel_errors(
            sparse_gt=gt_reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=_single_gt_cluster(gt_reconstruction),
            min_proj_center_dist=0.01,
        )

        num_images = reconstruction.num_images()
        assert len(errors) == num_images * (num_images - 1)
        assert np.all(errors > 0.1)

    def test_nothing_registered_maxes_all_gt_edges(self) -> None:
        # No estimated sub-models: set A is empty, so every GT edge is in
        # B - A and must be scored as the maximum (180 degrees).
        reconstruction = create_test_reconstruction()

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[],
            image_name_to_component=_single_gt_cluster(reconstruction),
            min_proj_center_dist=0.01,
        )

        num_images = reconstruction.num_images()
        assert len(errors) == num_images * (num_images - 1)
        np.testing.assert_allclose(errors, 180.0)

    def test_merged_estimate_of_separate_gt_clusters_maxes_cross_edges(
        self,
    ) -> None:
        # Two GT clusters, each perfectly reconstructed in its own sub-model.
        # There are no cross-cluster edges in B, and the within-cluster edges
        # are all in A n B with ~0 error.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        half = len(names) // 2
        image_name_to_component = {
            name: (0 if i < half else 1) for i, name in enumerate(names)
        }

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        # Edges within a cluster: A n B (scored). Cross-cluster edges are in
        # A - B (the single sub-model connects everything) and set to 180.
        n0 = half
        n1 = len(names) - half
        num_within = n0 * (n0 - 1) + n1 * (n1 - 1)
        num_cross = len(names) * (len(names) - 1) - num_within
        assert len(errors) == len(names) * (len(names) - 1)
        np.testing.assert_allclose(np.sort(errors)[:num_within], 0.0, atol=1e-5)
        assert int(np.sum(np.isclose(errors, 180.0))) == num_cross

    def test_fragmented_estimate_of_merged_gt_maxes_cross_edges(self) -> None:
        # One GT cluster (merged reconstruction) that the estimate splits into
        # two disjoint sub-models (fragmented estimation). Within-fragment edges
        # are in A n B (scored ~0); the GT edges bridging the two fragments are
        # in B - A and set to 180.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        half = len(names) // 2
        sub_model_0 = extract_sub_reconstruction(reconstruction, names[:half])
        sub_model_1 = extract_sub_reconstruction(reconstruction, names[half:])
        image_name_to_component = {name: 0 for name in names}

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[sub_model_0, sub_model_1],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        n0 = half
        n1 = len(names) - half
        num_within = n0 * (n0 - 1) + n1 * (n1 - 1)
        num_cross = len(names) * (len(names) - 1) - num_within
        assert len(errors) == len(names) * (len(names) - 1)
        np.testing.assert_allclose(np.sort(errors)[:num_within], 0.0, atol=1e-5)
        assert int(np.sum(np.isclose(errors, 180.0))) == num_cross

    def test_mismatched_gt_and_estimate_cluster_boundaries(self) -> None:
        # GT splits the images 1/3 vs 2/3, but the estimate splits them 2/3 vs
        # 1/3, so the two cluster boundaries disagree. Ordered pairs that share
        # both an estimated sub-model and a GT cluster are scored (~0 for a
        # perfect estimate); pairs grouped by only one of the two are maxed.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        n = len(names)
        third = n // 3
        two_thirds = 2 * n // 3
        # GT: first third -> cluster 0, remaining two thirds -> cluster 1.
        image_name_to_component = {
            name: (0 if i < third else 1) for i, name in enumerate(names)
        }
        # Estimate: first two thirds and remaining third form two sub-models.
        sub_model_0 = extract_sub_reconstruction(
            reconstruction, names[:two_thirds]
        )
        sub_model_1 = extract_sub_reconstruction(
            reconstruction, names[two_thirds:]
        )

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[sub_model_0, sub_model_1],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        # Three groups by (sub-model, GT cluster): P = names[:third] (sub 0,
        # cluster 0), Q = names[third:two_thirds] (sub 0, cluster 1), R =
        # names[two_thirds:] (sub 1, cluster 1). Only intra-group edges share
        # both a sub-model and a cluster (A n B, ~0). P-Q share a sub-model but
        # not a cluster (A - B), and Q-R share a cluster but not a sub-model
        # (B - A); both are maxed to 180.
        n_p = third
        n_q = two_thirds - third
        n_r = n - two_thirds
        num_scored = n_p * (n_p - 1) + n_q * (n_q - 1) + n_r * (n_r - 1)
        num_maxed = 2 * (n_p * n_q) + 2 * (n_q * n_r)
        assert len(errors) == num_scored + num_maxed
        np.testing.assert_allclose(np.sort(errors)[:num_scored], 0.0, atol=1e-5)
        assert int(np.sum(np.isclose(errors, 180.0))) == num_maxed

    def test_registered_outlier_edges_are_maxed(self) -> None:
        # A single sub-model connects an outlier to every real image. The
        # outlier is never in a GT reconstruction, so all edges touching it are
        # in A - B and set to 180; the remaining real edges are A n B (~0).
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        outlier = names[0]
        image_name_to_component = {
            name: (OUTLIER_COMPONENT_ID if name == outlier else 0)
            for name in names
        }

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        num_images = reconstruction.num_images()
        assert len(errors) == num_images * (num_images - 1)
        # The 2 * (num_images - 1) ordered edges touching the outlier are maxed.
        num_maxed = int(np.sum(np.isclose(errors, 180.0)))
        assert num_maxed == 2 * (num_images - 1)

    def test_outlier_present_in_gt_maxes_its_edges(self) -> None:
        # An image that exists in the GT reconstruction and is perfectly
        # registered, but is flagged as an outlier, must still have large
        # edges: every edge touching it is in A - B and set to 180, while the
        # edges among the real images stay in A n B (~0).
        reconstruction = create_test_reconstruction()
        gt_names = [image.name for image in reconstruction.images.values()]
        outlier = sorted(gt_names)[0]
        assert outlier in gt_names  # The outlier is present in the GT.
        image_name_to_component = {
            name: (OUTLIER_COMPONENT_ID if name == outlier else 0)
            for name in gt_names
        }

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        n = reconstruction.num_images()
        assert len(errors) == n * (n - 1)
        # All 2 * (n - 1) ordered edges touching the outlier are maxed; the
        # (n - 1) * (n - 2) edges among the real images are ~0.
        assert int(np.sum(np.isclose(errors, 180.0))) == 2 * (n - 1)
        np.testing.assert_allclose(
            np.sort(errors)[: (n - 1) * (n - 2)], 0.0, atol=1e-5
        )

    def test_outliers_excluded_from_gt_edges(self) -> None:
        # Nothing is registered, so every scored pair comes from B - A. The
        # outlier forms no GT edges, so it contributes none of them.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        outlier = names[0]
        image_name_to_component = {
            name: (OUTLIER_COMPONENT_ID if name == outlier else 0)
            for name in names
        }

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        num_real = len(names) - 1
        assert len(errors) == num_real * (num_real - 1)
        np.testing.assert_allclose(errors, 180.0)

    def test_gt_names_absent_from_sparse_gt_form_no_edges(self) -> None:
        # A name in image_name_to_component that does not exist in sparse_gt
        # cannot form a measurable GT edge and must not add spurious B - A
        # edges. Nothing is registered, so every scored pair comes from B - A.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        phantom = "phantom_not_in_sparse_gt"
        assert phantom not in names
        image_name_to_component = {name: 0 for name in names}
        image_name_to_component[phantom] = 0

        errors = compute_grouped_rel_errors(
            sparse_gt=reconstruction,
            sub_models=[],
            image_name_to_component=image_name_to_component,
            min_proj_center_dist=0.01,
        )

        # Only edges among the real images count; the phantom adds none.
        num_real = len(names)
        assert len(errors) == num_real * (num_real - 1)
        np.testing.assert_allclose(errors, 180.0)


class TestComputeGroupedAbsErrors:
    def test_identical_single_cluster(self) -> None:
        reconstruction = create_test_reconstruction()

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=_single_gt_cluster(reconstruction),
        )

        assert len(errors) == reconstruction.num_images()
        np.testing.assert_allclose(errors, 0.0, atol=1e-10)

    def test_keeps_one_error_per_reconstruction(self) -> None:
        # An image registered in n sub-models contributes n errors (not just
        # the smallest). Here every image appears in both sub-models.
        reconstruction = create_test_reconstruction()

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction, reconstruction],
            image_name_to_component=_single_gt_cluster(reconstruction),
        )

        assert len(errors) == 2 * reconstruction.num_images()
        np.testing.assert_allclose(errors, 0.0, atol=1e-10)

    def test_keeps_only_best_cluster(self) -> None:
        # Cluster 0 is reconstructed perfectly; cluster 1 is offset. The
        # best-mean cluster (0) is kept intact and cluster 1 is maxed out.
        gt_reconstruction = create_test_reconstruction()
        reconstruction = create_test_reconstruction()

        names = sorted(
            image.name for image in gt_reconstruction.images.values()
        )
        half = len(names) // 2
        image_name_to_component = {
            name: (0 if i < half else 1) for i, name in enumerate(names)
        }
        cluster1_names = {name for name in names[half:]}
        for image in reconstruction.images.values():
            if image.name in cluster1_names:
                image.frame.rig_from_world.translation += np.array([5, 5, 5])

        errors = compute_grouped_abs_errors(
            sparse_gt=gt_reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
        )

        assert len(errors) == gt_reconstruction.num_images()
        finite = errors[np.isfinite(errors)]
        # Only the (perfect) best cluster remains finite.
        assert len(finite) == half
        np.testing.assert_allclose(finite, 0.0, atol=1e-10)
        assert int(np.sum(~np.isfinite(errors))) == len(names) - half

    def test_images_without_cluster_id_are_maxed(self) -> None:
        # GT images missing from the mapping (cluster id None) are always maxed
        # out, even when perfectly registered.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        half = len(names) // 2
        # Only the second half is mapped (all to cluster 1); the first half is
        # left unmapped (None).
        image_name_to_component = {name: 1 for name in names[half:]}

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
        )

        assert len(errors) == reconstruction.num_images()
        finite = errors[np.isfinite(errors)]
        # The mapped (best) cluster stays finite; unmapped images are maxed.
        assert len(finite) == len(names) - half
        np.testing.assert_allclose(finite, 0.0, atol=1e-10)

    def test_outlier_cluster_is_maxed(self) -> None:
        # An outlier is never a selectable cluster, so it is maxed out even
        # though it is perfectly aligned; the real cluster is kept intact.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        outlier = names[0]
        image_name_to_component = {
            name: (OUTLIER_COMPONENT_ID if name == outlier else 0)
            for name in names
        }

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
        )

        assert len(errors) == reconstruction.num_images()
        finite = errors[np.isfinite(errors)]
        assert len(finite) == len(names) - 1
        np.testing.assert_allclose(finite, 0.0, atol=1e-10)

    def test_outlier_present_in_gt_gets_large_error(self) -> None:
        # An image that exists in the GT reconstruction and is perfectly
        # registered, but is flagged as an outlier, must still receive a large
        # error: being present and well-aligned does not rescue an outlier.
        reconstruction = create_test_reconstruction()
        gt_names = [image.name for image in reconstruction.images.values()]
        outlier = sorted(gt_names)[0]
        assert outlier in gt_names  # The outlier is present in the GT.
        image_name_to_component = {
            name: (OUTLIER_COMPONENT_ID if name == outlier else 0)
            for name in gt_names
        }

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[reconstruction],
            image_name_to_component=image_name_to_component,
        )

        # Every GT image is registered exactly once, so errors map 1:1 to
        # gt_names in order.
        assert len(errors) == reconstruction.num_images()
        error_by_name = dict(zip(gt_names, errors, strict=True))
        assert not np.isfinite(error_by_name[outlier])
        others = [v for n, v in error_by_name.items() if n != outlier]
        np.testing.assert_allclose(others, 0.0, atol=1e-10)

    def test_credits_multiple_clusters_across_sub_models(self) -> None:
        # Two sub-models each perfectly reconstruct a different GT cluster and
        # offset the other. Per-sub-model selection credits both clusters,
        # which a single global choice could not do.
        gt_reconstruction = create_test_reconstruction()
        sub_model_0 = create_test_reconstruction()
        sub_model_1 = create_test_reconstruction()

        names = sorted(
            image.name for image in gt_reconstruction.images.values()
        )
        half = len(names) // 2
        image_name_to_component = {
            name: (0 if i < half else 1) for i, name in enumerate(names)
        }
        cluster0_names = set(names[:half])
        cluster1_names = set(names[half:])
        # sub_model_0 offsets cluster 1 -> its best cluster is 0.
        for image in sub_model_0.images.values():
            if image.name in cluster1_names:
                image.frame.rig_from_world.translation += np.array([5, 5, 5])
        # sub_model_1 offsets cluster 0 -> its best cluster is 1.
        for image in sub_model_1.images.values():
            if image.name in cluster0_names:
                image.frame.rig_from_world.translation += np.array([5, 5, 5])

        errors = compute_grouped_abs_errors(
            sparse_gt=gt_reconstruction,
            sub_models=[sub_model_0, sub_model_1],
            image_name_to_component=image_name_to_component,
        )

        # Each GT image is registered in both sub-models -> two errors each.
        assert len(errors) == 2 * gt_reconstruction.num_images()
        finite = errors[np.isfinite(errors)]
        # Exactly one finite error per GT image: cluster 0 via sub_model_0 and
        # cluster 1 via sub_model_1, so both clusters are credited.
        assert len(finite) == gt_reconstruction.num_images()
        np.testing.assert_allclose(finite, 0.0, atol=1e-10)

        # The errors must map back to the right image and sub-model: they are
        # emitted in sparse_gt image order, each image contributing its two
        # errors in sub_model order [sub_model_0, sub_model_1]. A cluster-0
        # image is credited only by sub_model_0 (finite, sub_model_1 maxed) and
        # a cluster-1 image only by sub_model_1 (sub_model_0 maxed, finite).
        gt_names = [image.name for image in gt_reconstruction.images.values()]
        for i, name in enumerate(gt_names):
            err_sub0, err_sub1 = errors[2 * i], errors[2 * i + 1]
            if name in cluster0_names:
                np.testing.assert_allclose(err_sub0, 0.0, atol=1e-10)
                assert not np.isfinite(err_sub1)
            else:
                assert not np.isfinite(err_sub0)
                np.testing.assert_allclose(err_sub1, 0.0, atol=1e-10)

    def test_mismatched_gt_and_estimate_cluster_boundaries(self) -> None:
        # GT splits the images 1/3 vs 2/3 while the estimate splits them 2/3 vs
        # 1/3. sub_model_0 spans all of GT cluster 0 plus the cluster-1 images
        # that leaked in; it can credit only one GT cluster, so the leaked
        # cluster-1 images are maxed. sub_model_1 holds the rest of cluster 1
        # and credits them.
        reconstruction = create_test_reconstruction()
        names = sorted(image.name for image in reconstruction.images.values())
        n = len(names)
        third = n // 3
        two_thirds = 2 * n // 3
        image_name_to_component = {
            name: (0 if i < third else 1) for i, name in enumerate(names)
        }
        sub_model_0 = extract_sub_reconstruction(
            reconstruction, names[:two_thirds]
        )
        sub_model_1 = extract_sub_reconstruction(
            reconstruction, names[two_thirds:]
        )
        # Offset the cluster-1 images that leaked into sub_model_0 so its best
        # cluster is unambiguously cluster 0.
        leaked_cluster1 = set(names[third:two_thirds])
        for image in sub_model_0.images.values():
            if image.name in leaked_cluster1:
                image.frame.rig_from_world.translation += np.array([5, 5, 5])

        errors = compute_grouped_abs_errors(
            sparse_gt=reconstruction,
            sub_models=[sub_model_0, sub_model_1],
            image_name_to_component=image_name_to_component,
        )

        # Sub-models are disjoint, so each GT image contributes exactly one
        # error, emitted in sparse_gt image order.
        assert len(errors) == reconstruction.num_images()
        gt_names = [image.name for image in reconstruction.images.values()]
        error_by_name = dict(zip(gt_names, errors, strict=True))
        # Cluster 0 (first third) credited by sub_model_0.
        for name in names[:third]:
            np.testing.assert_allclose(error_by_name[name], 0.0, atol=1e-10)
        # Cluster-1 images that leaked into sub_model_0 are maxed.
        for name in names[third:two_thirds]:
            assert not np.isfinite(error_by_name[name])
        # Remaining cluster 1 credited by sub_model_1.
        for name in names[two_thirds:]:
            np.testing.assert_allclose(error_by_name[name], 0.0, atol=1e-10)


class TestParallaxGuard:
    def test_compute_image_depths_is_scale_equivariant(self) -> None:
        options = pycolmap.SyntheticDatasetOptions()
        options.num_rigs = 1
        options.num_cameras_per_rig = 1
        options.num_frames_per_rig = 5
        options.num_points3D = 50
        gt = pycolmap.synthesize_dataset(options)
        depths_1 = compute_image_depths(gt)
        assert len(depths_1) == 5
        assert all(d > 0.0 for d in depths_1.values())

        scaled = copy.deepcopy(gt)
        scale = 3.5
        scaled.transform(
            pycolmap.Sim3d(
                scale,
                pycolmap.Rotation3d(np.array([0, 0, 0, 1])),
                np.array([0.0, 0.0, 0.0]),
            )
        )
        depths_s = compute_image_depths(scaled)
        assert set(depths_s.keys()) == set(depths_1.keys())
        for name, d1 in depths_1.items():
            np.testing.assert_allclose(depths_s[name], d1 * scale, rtol=1e-6)

        # Pose-only reconstruction (no 3D points) returns empty dict.
        assert compute_image_depths(create_test_reconstruction()) == {}

    def test_pair_min_baseline_combines_accuracy_and_parallax(self) -> None:
        tan_05 = float(np.tan(np.deg2rad(0.5)))
        depths = {"a": 10.0, "b": 20.0}
        # Parallax guard using min(d_a, d_b)=10.0 exceeds position_accuracy_gt:
        np.testing.assert_allclose(
            _pair_min_baseline("a", "b", 0.005, depths, tan_05), 10.0 * tan_05
        )
        # Position accuracy larger than parallax guard:
        assert _pair_min_baseline("a", "b", 0.5, depths, tan_05) == 0.5
        # Disabled parallax guard (tan=0) or missing depth:
        assert _pair_min_baseline("a", "b", 0.02, depths, 0.0) == 0.02
        assert _pair_min_baseline("a", "missing", 0.02, depths, tan_05) == 0.02
        assert _pair_min_baseline("a", "b", 0.02, None, tan_05) == 0.02

    def test_compute_rel_pose_error_finiteness_guard(self) -> None:
        gt = pycolmap.Rigid3d(
            pycolmap.Rotation3d(), np.array([0.001, 0.0, 0.0])
        )
        est_ok = pycolmap.Rigid3d(
            pycolmap.Rotation3d(), np.array([-0.001, 0.0, 0.0])
        )
        dt_ok, dR_ok = compute_rel_pose_error(est_ok, gt, 0.01)
        assert dt_ok == 0.0
        assert dR_ok == 0.0

        est_nan = pycolmap.Rigid3d(
            pycolmap.Rotation3d(), np.array([np.nan, 0.0, 0.0])
        )
        dt_nan, _ = compute_rel_pose_error(est_nan, gt, 0.01)
        assert dt_nan == 180.0

    def test_per_image_depth_guard_respects_local_parallax(
        self, tmp_path: Path
    ) -> None:
        cam = pycolmap.Camera(
            camera_id=1,
            model="PINHOLE",
            width=640,
            height=480,
            params=[500.0, 500.0, 320.0, 240.0],
        )
        # Component 0: close-up pair (depth 1m, baseline 0.15m -> 8.5 deg).
        # Component 1: far pair (depth 20m, baseline 0.15m -> 0.43 deg).
        gt = pycolmap.Reconstruction()
        gt.add_camera_with_trivial_rig(cam)
        for img_id, (name, tx) in enumerate(
            [
                ("near_a.png", 0.0),
                ("near_b.png", -0.15),
                ("far_a.png", 0.0),
                ("far_b.png", -0.15),
            ],
            start=1,
        ):
            gt.add_image_with_trivial_frame(
                pycolmap.Image(name=name, camera_id=1, image_id=img_id),
                pycolmap.Rigid3d(
                    pycolmap.Rotation3d(), np.array([tx, 0.0, 0.0])
                ),
            )

        # Estimate has exact rotation but reversed translations (180 deg dt).
        est_near = pycolmap.Reconstruction()
        est_near.add_camera_with_trivial_rig(cam)
        est_near.add_image_with_trivial_frame(
            pycolmap.Image(name="near_a.png", camera_id=1, image_id=1),
            pycolmap.Rigid3d(),
        )
        est_near.add_image_with_trivial_frame(
            pycolmap.Image(name="near_b.png", camera_id=1, image_id=2),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.15, 0.0, 0.0])),
        )
        est_far = pycolmap.Reconstruction()
        est_far.add_camera_with_trivial_rig(cam)
        est_far.add_image_with_trivial_frame(
            pycolmap.Image(name="far_a.png", camera_id=1, image_id=3),
            pycolmap.Rigid3d(),
        )
        est_far.add_image_with_trivial_frame(
            pycolmap.Image(name="far_b.png", camera_id=1, image_id=4),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.15, 0.0, 0.0])),
        )

        comp_map = {
            "near_a.png": 0,
            "near_b.png": 0,
            "far_a.png": 1,
            "far_b.png": 1,
        }
        info = SceneInfo(
            dataset="d",
            category="c",
            scene="s",
            num_images=4,
            workspace_path=tmp_path,
            image_path=tmp_path,
            sparse_gt_path=tmp_path,
            has_camera_priors=False,
            colmap_extra_args=[],
            image_name_to_component=comp_map,
            # Omit near_b / far_b to verify per-component median fallback.
            image_depths={"near_a.png": 1.0, "far_a.png": 20.0},
        )
        args_guarded = argparse.Namespace(
            error_type="relative_auc", min_parallax_deg=0.5
        )
        errs = compute_scene_errors(
            args_guarded,
            info,
            [est_near, est_far],
            gt,
            position_accuracy_gt=0.0,
        )
        # Near pair (8.5 deg > 0.5 deg) scores 180; far pair (0.43 deg) -> 0.
        np.testing.assert_allclose(sorted(errs), [0.0, 0.0, 180.0, 180.0])

        # With min_parallax_deg=0, all 4 ordered pairs score 180 deg.
        args_raw = argparse.Namespace(
            error_type="relative_auc", min_parallax_deg=0.0
        )
        errs_raw = compute_scene_errors(
            args_raw, info, [est_near, est_far], gt, position_accuracy_gt=0.0
        )
        np.testing.assert_allclose(errs_raw, [180.0, 180.0, 180.0, 180.0])

        # direction_scored reports 2/4 = 0.5 (only the near pair is scored).
        ratio, n_pairs = compute_direction_scored_ratio(
            gt,
            comp_map,
            0.0,
            image_depths={
                "near_a.png": 1.0,
                "near_b.png": 1.0,
                "far_a.png": 20.0,
                "far_b.png": 20.0,
            },
            min_parallax_deg=0.5,
        )
        assert n_pairs == 4
        assert ratio == 0.5

    def test_aggregate_and_table_include_direction_scored(self) -> None:
        thresholds = np.array([1.0, 5.0])
        m1 = Metrics(
            aucs=np.array([50.0, 80.0]),
            recalls=np.array([50.0, 80.0]),
            error_thresholds=thresholds,
            error_type="relative_auc",
            num_images=4,
            num_reg_images=4,
            num_components=1,
            largest_component=4,
            errors=np.array([0.5, 2.0]),
            position_accuracy_gt=0.02,
            direction_scored=0.5,
            num_gt_pairs=10,
        )
        m2 = Metrics(
            aucs=np.array([90.0, 100.0]),
            recalls=np.array([90.0, 100.0]),
            error_thresholds=thresholds,
            error_type="relative_auc",
            num_images=6,
            num_reg_images=6,
            num_components=1,
            largest_component=6,
            errors=np.array([0.2, 0.4]),
            position_accuracy_gt=0.02,
            direction_scored=1.0,
            num_gt_pairs=30,
        )
        agg = aggregate_scene_metrics(
            [("s1", m1), ("s2", m2)],
            error_thresholds=thresholds,
            error_type="relative_auc",
        )
        np.testing.assert_allclose(agg["__avg__"].direction_scored, 0.75)
        # Pair-weighted: (0.5*10 + 1.0*30) / 40 = 0.875
        np.testing.assert_allclose(agg["__all__"].direction_scored, 0.875)
        # Relative AUC uses min_error=0.0 (not meter-valued 0.02).
        expected_auc = compute_auc(
            np.array([0.5, 2.0, 0.2, 0.4]), thresholds, min_error=0.0
        )
        np.testing.assert_allclose(agg["__all__"].aucs, expected_auc)

        table = create_result_table(
            {"ds": {"cat": {"s1": m1, "s2": m2, **agg}}}
        )
        assert "dir%" in table
        assert "87.5" in table
        assert "*" not in table

    def test_rotation_and_position_noise_floor_flagging(self) -> None:
        rel_thresholds = np.array([0.5, 1.0, 5.0, 10.0])
        m_clean = Metrics(
            aucs=np.array([50.0, 70.0, 90.0, 95.0]),
            recalls=np.array([50.0, 70.0, 90.0, 95.0]),
            error_thresholds=rel_thresholds,
            error_type="relative_auc",
            num_images=10,
            num_reg_images=10,
            num_components=1,
            largest_component=10,
            errors=np.array([0.2, 0.4]),
            rotation_accuracy_gt=0.1,
        )
        m_noisy = Metrics(
            aucs=np.array([5.0, 12.0, 45.0, 60.0]),
            recalls=np.array([5.0, 12.0, 45.0, 60.0]),
            error_thresholds=rel_thresholds,
            error_type="relative_auc",
            num_images=10,
            num_reg_images=10,
            num_components=1,
            largest_component=10,
            errors=np.array([0.8, 2.0]),
            rotation_accuracy_gt=0.5,
        )
        assert not is_threshold_noise_limited(0.5, m_clean)
        assert is_threshold_noise_limited(0.5, m_noisy)
        assert is_threshold_noise_limited(1.0, m_noisy)
        assert not is_threshold_noise_limited(5.0, m_noisy)

        agg = aggregate_scene_metrics(
            [("clean", m_clean), ("noisy", m_noisy)],
            error_thresholds=rel_thresholds,
            error_type="relative_auc",
        )
        # Mixed summary conservatively takes max rotation accuracy.
        assert agg["__avg__"].rotation_accuracy_gt == 0.5
        assert agg["__all__"].rotation_accuracy_gt == 0.5

        table = create_result_table(
            {"ds": {"cat": {"clean": m_clean, "noisy": m_noisy, **agg}}}
        )
        assert "5.00*" in table
        assert "12.00*" in table
        assert "45.00 " in table
        assert "50.00 " in table
        assert "noise-floor-limited" in table

        # Absolute metrics flag thresholds <= 2x position_accuracy_gt.
        abs_thresholds = np.array([0.02, 0.05, 0.2, 0.5])
        m_abs = Metrics(
            aucs=np.array([10.0, 40.0, 80.0, 90.0]),
            recalls=np.array([10.0, 40.0, 80.0, 90.0]),
            error_thresholds=abs_thresholds,
            error_type="absolute_auc",
            num_images=10,
            num_reg_images=10,
            num_components=1,
            largest_component=10,
            errors=np.array([0.01, 0.04]),
            position_accuracy_gt=0.02,
        )
        assert is_threshold_noise_limited(0.02, m_abs)
        assert not is_threshold_noise_limited(0.05, m_abs)
        abs_table = create_result_table({"ds": {"cat": {"s": m_abs}}})
        assert "10.00*" in abs_table
        assert "40.00 " in abs_table
        assert "noise-floor-limited" in abs_table

        # Threshold strictly below min_error returns NaN and renders as "n/a".
        aucs = compute_auc(
            np.array([0.4, 0.8, 2.0]),
            np.array([0.5, 1.0, 5.0]),
            min_error=1.0,
        )
        assert np.isnan(aucs[0])
        np.testing.assert_allclose(aucs[1], 100.0 * 2.0 / 3.0)
        m_sub = Metrics(
            aucs=aucs,
            recalls=np.array([33.3, 66.7, 100.0]),
            error_thresholds=np.array([0.5, 1.0, 5.0]),
            error_type="relative_auc",
            num_images=3,
            num_reg_images=3,
            num_components=1,
            largest_component=3,
            errors=np.array([0.4, 0.8, 2.0]),
            rotation_accuracy_gt=1.0,
        )
        sub_table = create_result_table({"ds": {"cat": {"bonn": m_sub}}})
        assert "n/a" in sub_table
        assert "66.67*" in sub_table

        # Mixed-dataset absolute summary aggregates position_accuracy_gt via
        # max (preserving noise-floor flagging) and clamps per-scene errors.
        m_abs_tight = Metrics(
            aucs=np.array([100.0, 100.0, 100.0, 100.0]),
            recalls=np.array([100.0, 100.0, 100.0, 100.0]),
            error_thresholds=abs_thresholds,
            error_type="absolute_auc",
            num_images=10,
            num_reg_images=10,
            num_components=1,
            largest_component=10,
            errors=np.array([0.005, 0.005]),
            position_accuracy_gt=0.001,
        )
        agg_abs = aggregate_scene_metrics(
            [("tight", m_abs_tight), ("loose", m_abs)],
            error_thresholds=abs_thresholds,
            error_type="absolute_auc",
        )
        assert agg_abs["__avg__"].position_accuracy_gt == 0.02
        assert agg_abs["__all__"].position_accuracy_gt == 0.02
        assert is_threshold_noise_limited(0.02, agg_abs["__all__"])
