# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared TUM RGB-D format helpers and dataset base class."""

import json
import math
from pathlib import Path

import numpy as np

import pycolmap

from .tum_format import (
    _DatasetTUMFormat,
    build_gt_reconstruction,
    interpolate_pose,
    parse_groundtruth_poses,
    parse_rgb_list,
)


def test_parse_rgb_and_groundtruth_lists() -> None:
    rgb = parse_rgb_list("# comment\n10.2 rgb/10.2.png\n10.1 rgb/10.1.png\n")
    assert rgb == [(10.1, "rgb/10.1.png"), (10.2, "rgb/10.2.png")]

    gt = parse_groundtruth_poses(
        "# comment\n"
        "2.0 1.0 2.0 3.0 0.0 0.0 0.0 2.0\n"
        "1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
    )
    assert [item[0] for item in gt] == [1.0, 2.0]
    np.testing.assert_allclose(gt[1][2], [0.0, 0.0, 0.0, 1.0])


def test_interpolate_pose() -> None:
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # 90 deg around Z, stored with negated sign to test shortest-arc SLERP.
    q1 = -np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    expected = np.array(
        [0.0, 0.0, math.sin(math.pi / 8), math.cos(math.pi / 8)]
    )

    gt = [
        (1.0, np.array([0.0, 0.0, 0.0]), q0),
        (1.04, np.array([0.4, 0.0, 0.0]), q1),
        (1.50, np.array([5.0, 0.0, 0.0]), q0),
    ]
    ts = [item[0] for item in gt]
    assert interpolate_pose(0.99, ts, gt, 0.1) is None
    assert interpolate_pose(1.51, ts, gt, 0.1) is None
    # Gap between 1.04 and 1.50 exceeds max_gap_s=0.1.
    assert interpolate_pose(1.20, ts, gt, 0.1) is None

    res = interpolate_pose(1.02, ts, gt, 0.1)
    assert res is not None
    trans, quat = res
    np.testing.assert_allclose(trans, [0.2, 0.0, 0.0], atol=1e-7)
    # Quaternions q and -q represent the same SO(3) rotation.
    if float(np.dot(quat, expected)) < 0.0:
        quat = -quat
    np.testing.assert_allclose(quat, expected, atol=1e-7)


def test_dataset_tum_format_list_and_prepare_scene(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "scenes": [
                    {
                        "category": "cat",
                        "scene": "seq",
                        "scene_depth": 2.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _DummyTUMDataset(_DatasetTUMFormat):
        dataset_name = "dummy-tum"
        manifest_path = tmp_path / "manifest.json"

        @property
        def position_accuracy_gt(self) -> float:
            return 0.01

        @property
        def rotation_accuracy_gt(self) -> float:
            return 0.5

    scene_dir = tmp_path / "data" / "dummy-tum" / "cat" / "seq"
    (scene_dir / "images").mkdir(parents=True)
    for name in ("001.png", "002.png"):
        (scene_dir / "images" / name).write_bytes(b"png")
    (scene_dir / "scene.json").write_text(
        json.dumps(
            {
                "num_images": 2,
                "camera": {
                    "model": "PINHOLE",
                    "width": 640,
                    "height": 480,
                    "params": [500.0, 500.0, 320.0, 240.0],
                },
            }
        ),
        encoding="utf-8",
    )
    (scene_dir / "poses.txt").write_text(
        "# image_name timestamp tx ty tz qx qy qz qw\n"
        "001.png 1.0 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n"
        "002.png 1.2 1.5 2.0 3.0 0.0 0.0 0.0 1.0\n",
        encoding="ascii",
    )

    rec = build_gt_reconstruction(scene_dir)
    assert rec.num_images() == 2
    by_name = {im.name: im for im in rec.images.values()}
    np.testing.assert_allclose(
        by_name["001.png"].projection_center(), [1.0, 2.0, 3.0], atol=1e-6
    )

    dataset = _DummyTUMDataset(
        data_path=tmp_path / "data",
        categories=["cat"],
        scenes=["seq"],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    infos = dataset.list_scenes()
    assert len(infos) == 1
    info = infos[0]
    assert info.scene_depth == 2.5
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
