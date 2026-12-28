# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the Bonn RGB-D Dynamic benchmark dataset."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import pycolmap

from ..tum_format import build_gt_reconstruction
from . import (
    _HAND_EYE_TRANSFORM,
    _T_ROS,
    DatasetBonnDynamic,
    download_scene,
    load_manifest,
    marker_to_camera_pose,
)


def _se3(trans: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = pycolmap.Rotation3d(quat_xyzw).matrix()
    mat[:3, 3] = trans
    return mat


def test_marker_to_camera_pose_exact_se3_and_relative_invariance() -> None:
    # Since _T_ROS @ _T_ROS == I, an identity marker pose must map to
    # _T_ROS @ I @ _T_ROS @ Polar(T_m) == Polar(T_m).
    polar_tm = _T_ROS @ _HAND_EYE_TRANSFORM
    cam_t0, cam_q0 = marker_to_camera_pose(
        np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    )
    t_cam0 = _se3(cam_t0, cam_q0)
    np.testing.assert_allclose(t_cam0, polar_tm, atol=1e-12)

    # For two arbitrary marker poses T1, T2, the relative camera pose must
    # satisfy T_cam1^{-1} T_cam2 == H^{-1} (T1^{-1} T2) H (H = hand-eye).
    t1 = np.array([0.5, -1.2, 0.8])
    q1 = np.array([0.1, -0.2, 0.3, 0.9])
    q1 /= np.linalg.norm(q1)
    t2 = np.array([-0.3, 0.7, 1.4])
    q2 = np.array([0.0, 0.0, math.sin(math.pi / 6), math.cos(math.pi / 6)])

    cam1_t, cam1_q = marker_to_camera_pose(t1, q1)
    cam2_t, cam2_q = marker_to_camera_pose(t2, q2)
    rel_cam = np.linalg.inv(_se3(cam1_t, cam1_q)) @ _se3(cam2_t, cam2_q)
    rel_marker = np.linalg.inv(_se3(t1, q1)) @ _se3(t2, q2)
    expected_rel = (
        np.linalg.inv(_HAND_EYE_TRANSFORM) @ rel_marker @ _HAND_EYE_TRANSFORM
    )
    np.testing.assert_allclose(rel_cam, expected_rel, atol=1e-12)


def test_bonn_dynamic_manifest_and_download_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = load_manifest()
    assert len(manifest["scenes"]) == 8
    entry = manifest["scenes"][0]
    assert entry["scene"] == "balloon"
    assert entry["scene_depth"] == 2.701

    root = entry["archive"].removesuffix(".zip")
    rgb_lines = ["# color images", "# timestamp filename"]
    gt_lines = ["# ground truth trajectory", "# timestamp tx ty tz qx qy qz qw"]
    members: dict[str, bytes] = {}
    for idx in range(12):
        ts = 10.0 + idx * 0.03
        rel = f"rgb/{ts:.5f}.png"
        rgb_lines.append(f"{ts:.5f} {rel}")
        members[f"{root}/{rel}"] = f"png-{idx}".encode("ascii")
    members[f"{root}/depth/10.03000.png"] = b"depth"
    for idx in range(40):
        ts = 10.02 + idx * 0.01
        gt_lines.append(f"{ts:.5f} {ts - 10.0:.6f} 0.0 0.0 0.0 0.0 0.0 1.0")
    members[f"{root}/rgb.txt"] = ("\n".join(rgb_lines) + "\n").encode("ascii")
    members[f"{root}/groundtruth.txt"] = ("\n".join(gt_lines) + "\n").encode(
        "ascii"
    )

    class _FakeRemoteZip:
        def __init__(self, url: str) -> None:
            self.url = url
            self.members = {k: None for k in members}

        def read(self, name: str) -> tuple[bytes, None]:
            return members[name], None

    monkeypatch.setattr(
        "evaluation.bonn_dynamic.RemoteZip",
        _FakeRemoteZip,
    )

    scene_dir = tmp_path / "data" / "bonn-dynamic" / "balloon" / "balloon"
    download_scene(manifest, entry, scene_dir)

    meta = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    # Frame 0 (t=10.00) precedes GT start (t=10.02), leaving 11 frames
    # -> stride 5 selects 3 frames.
    assert meta["num_associated_frames"] == 11
    assert meta["num_images"] == 3
    assert meta["scene_depth"] == 2.701
    assert not (scene_dir / "depth").exists()

    rec = build_gt_reconstruction(scene_dir)
    assert rec.num_images() == 3
    cam = next(iter(rec.cameras.values()))
    assert cam.model == pycolmap.CameraModelId.OPENCV

    dataset = DatasetBonnDynamic(
        data_path=tmp_path / "data",
        categories=["balloon"],
        scenes=["balloon"],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    assert dataset.position_accuracy_gt == 0.005
    assert dataset.rotation_accuracy_gt == 1.0
    infos = dataset.list_scenes()
    assert len(infos) == 1
    assert infos[0].scene_depth == 2.701
