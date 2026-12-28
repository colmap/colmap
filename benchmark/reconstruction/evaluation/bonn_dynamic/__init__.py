# SPDX-License-Identifier: BSD-3-Clause

"""Bonn RGB-D Dynamic dataset for COLMAP reconstruction benchmarking."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import pycolmap

from ..packaging import RemoteZip
from ..tum_format import (
    _DatasetTUMFormat,
    interpolate_pose,
    parse_groundtruth_poses,
    parse_rgb_list,
)
from ..tum_format import load_manifest as _load_manifest

MANIFEST_PATH = Path(__file__).with_name("bonn_dynamic_manifest.json")

# Official Bonn RGB-D Dynamic marker-to-optical-camera calibration from
# https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/compute_global_transformation.py:
#   T_world_from_camera = T_ros @ T_groundtruth @ T_ros @ T_m
# T_m's published 3x3 block carries a uniform ~1.0593 scale factor, so we take
# its nearest SO(3) polar factor to obtain a proper SE(3) rigid transform.
_T_ROS = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_T_M_RAW = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _official_hand_eye_transform() -> np.ndarray:
    """Return the rigid T_ros @ Polar(T_m) transform (4x4 SE(3))."""
    u, _, vt = np.linalg.svd(_T_M_RAW[:3, :3])
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, 2] *= -1.0
        rot = u @ vt
    t_m = np.eye(4, dtype=np.float64)
    t_m[:3, :3] = rot
    t_m[:3, 3] = _T_M_RAW[:3, 3]
    return _T_ROS @ t_m


_HAND_EYE_TRANSFORM = _official_hand_eye_transform()


def marker_to_camera_pose(
    trans: np.ndarray, quat_xyzw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a Bonn groundtruth.txt marker pose to optical camera pose."""
    t_gt = np.eye(4, dtype=np.float64)
    t_gt[:3, :3] = pycolmap.Rotation3d(quat_xyzw).matrix()
    t_gt[:3, 3] = trans
    t_cam = _T_ROS @ t_gt @ _HAND_EYE_TRANSFORM
    rot_cam = pycolmap.Rotation3d(t_cam[:3, :3])
    return t_cam[:3, 3].copy(), np.asarray(rot_cam.quat, dtype=np.float64)


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return _load_manifest(path)


def download_scene(
    manifest: dict[str, Any],
    scene_entry: dict[str, Any],
    scene_dir: Path,
) -> None:
    """Download one Bonn Dynamic scene directly from ipb.uni-bonn.de.

    Streams only rgb.txt, groundtruth.txt, and stride-sampled RGB PNG frames
    via HTTP range requests (RemoteZip), converts marker poses to optical
    camera poses, and atomically populates ``scene_dir``.
    """
    category = scene_entry["category"]
    scene = scene_entry["scene"]
    source_url = f"{manifest['source']['url']}/{scene_entry['archive']}"
    stride = int(manifest["sampling"]["frame_stride"])
    max_gap_s = float(manifest["sampling"]["max_pose_gap_s"])

    remote_zip = RemoteZip(source_url)
    rgb_members = [m for m in remote_zip.members if m.endswith("/rgb.txt")]
    gt_members = [
        m for m in remote_zip.members if m.endswith("/groundtruth.txt")
    ]
    if len(rgb_members) != 1 or len(gt_members) != 1:
        raise RuntimeError(
            f"Unexpected archive layout in {source_url}: "
            f"rgb.txt={rgb_members}, groundtruth.txt={gt_members}"
        )
    root_prefix = rgb_members[0][: -len("/rgb.txt")]
    rgb_bytes, _ = remote_zip.read(rgb_members[0])
    gt_bytes, _ = remote_zip.read(gt_members[0])

    rgb_entries = parse_rgb_list(rgb_bytes.decode("utf-8"))
    gt_poses = parse_groundtruth_poses(gt_bytes.decode("utf-8"))
    gt_timestamps = [item[0] for item in gt_poses]

    associated: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    for ts, rel_path in rgb_entries:
        if f"{root_prefix}/{rel_path}" not in remote_zip.members:
            continue
        interp = interpolate_pose(ts, gt_timestamps, gt_poses, max_gap_s)
        if interp is None:
            continue
        cam_trans, cam_quat = marker_to_camera_pose(interp[0], interp[1])
        associated.append((ts, rel_path, cam_trans, cam_quat))

    selected = associated[::stride]
    if not selected:
        raise RuntimeError(f"No associated RGB frames selected for {scene}")

    raw_images: dict[str, bytes] = {}
    for _, rel_path, _, _ in selected:
        member_key = f"{root_prefix}/{rel_path}"
        data, _ = remote_zip.read(member_key)
        raw_images[member_key] = data

    poses_lines = [
        "# image_name timestamp tx ty tz qx qy qz qw (world_from_cam)"
    ]
    for ts, rel_path, trans, quat in selected:
        image_name = Path(rel_path).name
        poses_lines.append(
            f"{image_name} {ts:.6f} "
            f"{trans[0]:.9f} {trans[1]:.9f} {trans[2]:.9f} "
            f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}"
        )

    scene_metadata: dict[str, Any] = {
        "dataset": "bonn-dynamic",
        "category": category,
        "scene": scene,
        "source_url": source_url,
        "frame_stride": stride,
        "max_pose_gap_s": max_gap_s,
        "num_source_rgb_frames": len(rgb_entries),
        "num_associated_frames": len(associated),
        "num_images": len(selected),
        "camera": manifest["camera"],
    }
    if "scene_depth" in scene_entry:
        scene_metadata["scene_depth"] = scene_entry["scene_depth"]

    scene_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=scene_dir.parent, prefix=f".{scene}_"))
    try:
        images_dir = tmp_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for _, rel_path, _, _ in selected:
            image_name = Path(rel_path).name
            (images_dir / image_name).write_bytes(
                raw_images[f"{root_prefix}/{rel_path}"]
            )
        (tmp_dir / "poses.txt").write_text(
            "\n".join(poses_lines) + "\n", encoding="ascii"
        )
        (tmp_dir / "scene.json").write_text(
            json.dumps(scene_metadata, indent=2) + "\n", encoding="utf-8"
        )
        if scene_dir.exists():
            shutil.rmtree(scene_dir)
        tmp_dir.replace(scene_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


class DatasetBonnDynamic(_DatasetTUMFormat):
    """Bonn RGB-D Dynamic benchmark sequences (Palazzolo et al., IROS 2019)."""

    dataset_name = "bonn-dynamic"
    manifest_path = MANIFEST_PATH

    @property
    def position_accuracy_gt(self) -> float:
        # OptiTrack Prime 13 optical MoCap achieves sub-cm (~5 mm) position
        # accuracy across the capture room (Palazzolo et al., IROS 2019).
        return 0.005

    @property
    def rotation_accuracy_gt(self) -> float:
        # Empirically calibrated from clean-scene pure-SO(3) residuals against
        # COLMAP (~0.6-0.8 deg pairwise median dR including ~0.9 deg residual
        # hand-eye offset in published T_m).
        return 1.0
