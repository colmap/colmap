# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for TUM RGB-D format datasets (TUM Dynamic, Bonn Dynamic)."""

import bisect
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import pycolmap

from .utils import Dataset, SceneInfo


def load_manifest(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def parse_rgb_list(text: str) -> list[tuple[float, str]]:
    """Parse TUM-format rgb.txt into sorted (timestamp, relative_path) pairs."""
    entries: list[tuple[float, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ts_str, rel_path = stripped.split(maxsplit=1)
        entries.append((float(ts_str), rel_path.strip()))
    entries.sort(key=lambda item: item[0])
    return entries


def parse_groundtruth_poses(
    text: str,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Parse TUM-format groundtruth.txt into sorted (ts, t_xyz, q_xyzw)."""
    poses: list[tuple[float, np.ndarray, np.ndarray]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        ts = float(parts[0])
        trans = np.array([float(x) for x in parts[1:4]], dtype=np.float64)
        quat = np.array([float(x) for x in parts[4:8]], dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if norm <= 0.0:
            continue
        quat /= norm
        poses.append((ts, trans, quat))
    poses.sort(key=lambda item: item[0])
    return poses


def interpolate_pose(
    timestamp: float,
    gt_timestamps: list[float],
    gt_poses: list[tuple[float, np.ndarray, np.ndarray]],
    max_gap_s: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Interpolate (t_xyz, q_xyzw) at timestamp within max_gap_s."""
    if not gt_timestamps:
        return None
    if timestamp < gt_timestamps[0] or timestamp > gt_timestamps[-1]:
        return None

    idx = bisect.bisect_left(gt_timestamps, timestamp)
    if idx < len(gt_timestamps) and gt_timestamps[idx] == timestamp:
        _, trans, quat = gt_poses[idx]
        return trans.copy(), quat.copy()

    t0, trans0, quat0 = gt_poses[idx - 1]
    t1, trans1, quat1 = gt_poses[idx]
    gap = t1 - t0
    if gap <= 0.0 or gap > max_gap_s:
        return None

    alpha = (timestamp - t0) / gap
    p0 = pycolmap.Rigid3d(pycolmap.Rotation3d(quat0), trans0)
    p1 = pycolmap.Rigid3d(pycolmap.Rotation3d(quat1), trans1)
    interp = pycolmap.Rigid3d.interpolate(p0, p1, alpha)
    return (
        np.asarray(interp.translation, dtype=np.float64).copy(),
        np.asarray(interp.rotation.quat, dtype=np.float64).copy(),
    )


def build_gt_reconstruction(
    scene_path: Path,
) -> pycolmap.Reconstruction:
    """Build a pose-only GT reconstruction from scene.json and poses.txt."""
    metadata = json.loads((scene_path / "scene.json").read_text("utf-8"))
    camera_cfg = metadata["camera"]
    camera = pycolmap.Camera(
        camera_id=1,
        model=camera_cfg["model"],
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        params=np.asarray(camera_cfg["params"], dtype=np.float64),
    )

    reconstruction = pycolmap.Reconstruction()
    reconstruction.add_camera_with_trivial_rig(camera)

    with open(scene_path / "poses.txt", encoding="ascii") as fid:
        image_id = 0
        for line in fid:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            image_name = parts[0]
            tx, ty, tz = (float(x) for x in parts[2:5])
            qx, qy, qz, qw = (float(x) for x in parts[5:9])
            quat = np.array([qx, qy, qz, qw], dtype=np.float64)
            quat /= np.linalg.norm(quat)
            world_from_camera = pycolmap.Rigid3d(
                pycolmap.Rotation3d(quat),
                np.array([tx, ty, tz], dtype=np.float64),
            )
            image_id += 1
            reconstruction.add_image_with_trivial_frame(
                pycolmap.Image(
                    name=image_name,
                    camera_id=camera.camera_id,
                    image_id=image_id,
                ),
                world_from_camera.inverse(),
            )

    return reconstruction


class _DatasetTUMFormat(Dataset):
    """Shared base class for TUM RGB-D format datasets."""

    dataset_name: str
    manifest_path: Path

    @property
    def supports_covisibility_filtering(self) -> bool:
        return False

    def list_scenes(self) -> list[SceneInfo]:
        dataset_path = self.data_path / self.dataset_name
        if not dataset_path.exists():
            return []

        manifest = load_manifest(self.manifest_path)
        scene_infos: list[SceneInfo] = []
        for entry in manifest["scenes"]:
            category = entry["category"]
            scene = entry["scene"]
            if self.categories and category not in self.categories:
                continue
            if self.scenes and scene not in self.scenes:
                continue

            scene_path = dataset_path / category / scene
            metadata_path = scene_path / "scene.json"
            if not metadata_path.exists():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            workspace_path = (
                self.run_path
                / self.run_name
                / self.dataset_name
                / category
                / scene
            )
            scene_infos.append(
                SceneInfo(
                    dataset=self.dataset_name,
                    category=category,
                    scene=scene,
                    num_images=int(metadata["num_images"]),
                    workspace_path=workspace_path,
                    image_path=scene_path / "images",
                    sparse_gt_path=scene_path / "sparse_gt",
                    has_camera_priors=True,
                    fix_camera_priors=True,
                    colmap_extra_args=[
                        "--data_type",
                        "video",
                        "--camera_mode",
                        "single",
                    ],
                    scene_depth=metadata.get(
                        "scene_depth", entry.get("scene_depth")
                    ),
                )
            )
        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        if (scene_info.sparse_gt_path / "images.bin").exists():
            return

        scene_path = scene_info.image_path.parent
        reconstruction = build_gt_reconstruction(scene_path)

        if scene_info.sparse_gt_path.exists():
            shutil.rmtree(scene_info.sparse_gt_path)
        tmp_dir = Path(tempfile.mkdtemp(dir=scene_path, prefix="sparse_gt_"))
        try:
            reconstruction.write(tmp_dir)
            tmp_dir.replace(scene_info.sparse_gt_path)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
