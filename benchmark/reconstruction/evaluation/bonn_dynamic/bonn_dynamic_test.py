# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the Bonn Dynamic benchmark dataset."""

import json
from pathlib import Path

import numpy as np

import pycolmap

from . import DatasetBonnDynamic, build_gt_reconstruction, load_manifest


def _write_fake_scene(
    dataset_root: Path,
    category: str = "balloon",
    scene: str = "balloon",
) -> Path:
    scene_path = dataset_root / category / scene
    (scene_path / "images").mkdir(parents=True)
    for name in ("1548266469.91959.png", "1548266470.08600.png"):
        (scene_path / "images" / name).write_bytes(b"png")

    (scene_path / "poses.txt").write_text(
        "# image_name timestamp tx ty tz qx qy qz qw (world_from_cam)\n"
        "1548266469.91959.png 1548266469.919590 "
        "0.5 -1.0 2.0 0.0 0.0 0.0 1.0\n"
        "1548266470.08600.png 1548266470.086000 "
        "1.0 -1.0 2.0 0.0 0.0 0.70710678 0.70710678\n",
        encoding="ascii",
    )
    (scene_path / "scene.json").write_text(
        json.dumps(
            {
                "dataset": "bonn-dynamic",
                "category": category,
                "scene": scene,
                "num_images": 2,
                "camera": {
                    "model": "OPENCV",
                    "width": 640,
                    "height": 480,
                    "params": [
                        542.822841,
                        542.57687,
                        315.59352,
                        237.756098,
                        0.039903,
                        -0.099343,
                        -0.00073,
                        -0.000144,
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return scene_path


def test_manifest_lists_eight_bonn_dynamic_scenes() -> None:
    manifest = load_manifest()
    assert manifest["version"] == 1
    assert len(manifest["scenes"]) == 8
    categories = {entry["category"] for entry in manifest["scenes"]}
    assert categories == {
        "balloon",
        "crowd",
        "moving_nonobstructing_box",
        "person_tracking",
    }


def test_build_gt_reconstruction_uses_opencv_camera(tmp_path: Path) -> None:
    scene_path = _write_fake_scene(tmp_path / "bonn-dynamic")
    rec = build_gt_reconstruction(scene_path)
    assert rec.num_cameras() == 1
    assert rec.num_images() == 2

    cam = next(iter(rec.cameras.values()))
    assert cam.model == pycolmap.CameraModelId.OPENCV
    assert (cam.width, cam.height) == (640, 480)
    np.testing.assert_allclose(
        cam.params,
        [
            542.822841,
            542.57687,
            315.59352,
            237.756098,
            0.039903,
            -0.099343,
            -0.00073,
            -0.000144,
        ],
    )

    by_name = {im.name: im for im in rec.images.values()}
    np.testing.assert_allclose(
        by_name["1548266469.91959.png"].projection_center(),
        [0.5, -1.0, 2.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        by_name["1548266470.08600.png"].projection_center(),
        [1.0, -1.0, 2.0],
        atol=1e-6,
    )


def test_dataset_list_and_prepare_scene(tmp_path: Path) -> None:
    data_path = tmp_path / "data"
    _write_fake_scene(data_path / "bonn-dynamic")

    dataset = DatasetBonnDynamic(
        data_path=data_path,
        categories=["balloon"],
        scenes=["balloon"],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    assert dataset.position_accuracy_gt == 0.005
    assert dataset.rotation_accuracy_gt == 1.0
    assert not dataset.supports_covisibility_filtering

    infos = dataset.list_scenes()
    assert len(infos) == 1
    info = infos[0]
    assert info.category == "balloon"
    assert info.scene == "balloon"
    assert info.num_images == 2
    assert info.has_camera_priors
    assert info.fix_camera_priors
    assert info.colmap_extra_args == [
        "--data_type",
        "video",
        "--camera_mode",
        "single",
    ]

    dataset.prepare_scene(info)
    reloaded = pycolmap.Reconstruction(str(info.sparse_gt_path))
    assert reloaded.num_images() == 2
    # Idempotent second call.
    dataset.prepare_scene(info)
