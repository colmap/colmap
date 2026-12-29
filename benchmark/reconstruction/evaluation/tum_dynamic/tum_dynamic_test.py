# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the TUM Dynamic benchmark dataset."""

import json
from pathlib import Path

import numpy as np

import pycolmap

from ..tum_format import build_gt_reconstruction
from . import DatasetTUMDynamic, load_manifest


def _write_fake_scene(
    dataset_root: Path,
    category: str = "walking",
    scene: str = "freiburg3_walking_xyz",
) -> Path:
    scene_path = dataset_root / category / scene
    (scene_path / "images").mkdir(parents=True)
    for name in ("1341846313.654184.png", "1341846313.820000.png"):
        (scene_path / "images" / name).write_bytes(b"png")

    (scene_path / "poses.txt").write_text(
        "# image_name timestamp tx ty tz qx qy qz qw (world_from_cam)\n"
        "1341846313.654184.png 1341846313.654184 "
        "1.0 2.0 3.0 0.0 0.0 0.0 1.0\n"
        "1341846313.820000.png 1341846313.820000 "
        "1.5 2.0 3.0 0.0 0.0 0.70710678 0.70710678\n",
        encoding="ascii",
    )
    (scene_path / "scene.json").write_text(
        json.dumps(
            {
                "dataset": "tum-dynamic",
                "category": category,
                "scene": scene,
                "num_images": 2,
                "camera": {
                    "model": "PINHOLE",
                    "width": 640,
                    "height": 480,
                    "params": [535.4, 539.2, 320.1, 247.6],
                },
            }
        ),
        encoding="utf-8",
    )
    return scene_path


def test_manifest_lists_eight_f3_dynamic_scenes() -> None:
    manifest = load_manifest()
    assert manifest["version"] == 1
    assert len(manifest["scenes"]) == 8
    categories = {entry["category"] for entry in manifest["scenes"]}
    assert categories == {"sitting", "walking"}


def test_build_gt_reconstruction_inverts_world_from_camera(
    tmp_path: Path,
) -> None:
    scene_path = _write_fake_scene(tmp_path / "tum-dynamic")
    rec = build_gt_reconstruction(scene_path)
    assert rec.num_cameras() == 1
    assert rec.num_images() == 2

    cam = next(iter(rec.cameras.values()))
    assert cam.model == pycolmap.CameraModelId.PINHOLE
    assert (cam.width, cam.height) == (640, 480)
    np.testing.assert_allclose(cam.params, [535.4, 539.2, 320.1, 247.6])

    by_name = {im.name: im for im in rec.images.values()}
    np.testing.assert_allclose(
        by_name["1341846313.654184.png"].projection_center(),
        [1.0, 2.0, 3.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        by_name["1341846313.820000.png"].projection_center(),
        [1.5, 2.0, 3.0],
        atol=1e-6,
    )


def test_dataset_list_and_prepare_scene(tmp_path: Path) -> None:
    data_path = tmp_path / "data"
    _write_fake_scene(data_path / "tum-dynamic")

    dataset = DatasetTUMDynamic(
        data_path=data_path,
        categories=["walking"],
        scenes=["freiburg3_walking_xyz"],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    assert dataset.position_accuracy_gt == 0.01
    assert dataset.rotation_accuracy_gt == 0.5
    assert not dataset.supports_covisibility_filtering

    infos = dataset.list_scenes()
    assert len(infos) == 1
    info = infos[0]
    assert info.category == "walking"
    assert info.scene == "freiburg3_walking_xyz"
    assert info.num_images == 2
    assert info.has_camera_priors
    assert info.fix_camera_priors
    assert info.colmap_extra_args == [
        "--data_type",
        "video",
        "--camera_mode",
        "single",
    ]
    assert info.scene_depth == 2.701

    dataset.prepare_scene(info)
    reloaded = pycolmap.Reconstruction(str(info.sparse_gt_path))
    assert reloaded.num_images() == 2
    # Idempotent second call.
    dataset.prepare_scene(info)
