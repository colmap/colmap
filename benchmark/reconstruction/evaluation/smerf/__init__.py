# SPDX-License-Identifier: BSD-3-Clause

import copy
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import pycolmap

from ..utils import Dataset, SceneInfo

MANIFEST_PATH = Path(__file__).with_name("smerf_manifest.json")
CHECKSUMS_PATH = Path(__file__).with_name("smerf_checksums.json")

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text())


def archive_name(manifest: dict[str, Any], capture: str) -> str:
    prefix = manifest["release"]["archive_prefix"]
    return f"{prefix}-{capture}.tar"


def filter_reconstruction(
    reconstruction: pycolmap.Reconstruction,
    image_ids: Sequence[int] | None = None,
    min_track_length: int = 2,
) -> pycolmap.Reconstruction:
    """Return a copy of a reconstruction restricted to `image_ids`.

    Untriangulated 2D keypoints and 3D points with fewer than `min_track_length`
    surviving observations are removed, and all remaining 2D-to-3D track
    indices are compacted consistently.
    """
    if image_ids is None:
        kept_ids = sorted(reconstruction.images.keys())
    else:
        kept_ids = sorted(set(image_ids))
        missing = [
            image_id
            for image_id in kept_ids
            if image_id not in reconstruction.images
        ]
        if missing:
            raise ValueError(
                f"Image IDs missing from reconstruction: {missing}"
            )
    kept_set = set(kept_ids)

    surviving_points3D: list[
        tuple[int, pycolmap.Point3D, list[tuple[int, int]]]
    ] = []
    kept_p2d_by_image: dict[int, dict[int, int]] = {
        image_id: {} for image_id in kept_ids
    }
    for point3D_id in sorted(reconstruction.points3D.keys()):
        point3D = reconstruction.points3D[point3D_id]
        elements = [
            (el.image_id, el.point2D_idx)
            for el in point3D.track.elements
            if el.image_id in kept_set
        ]
        if len(elements) < min_track_length:
            continue
        surviving_points3D.append((point3D_id, point3D, elements))
        for image_id, old_idx in elements:
            kept_p2d_by_image[image_id][old_idx] = -1

    for image_id in kept_ids:
        for new_idx, old_idx in enumerate(sorted(kept_p2d_by_image[image_id])):
            kept_p2d_by_image[image_id][old_idx] = new_idx

    filtered = pycolmap.Reconstruction()
    added_cameras: set[int] = set()
    for image_id in kept_ids:
        image = reconstruction.images[image_id]
        if image.camera_id not in added_cameras:
            filtered.add_camera_with_trivial_rig(
                copy.copy(reconstruction.cameras[image.camera_id])
            )
            added_cameras.add(image.camera_id)

        old_indices = sorted(kept_p2d_by_image[image_id])
        if old_indices:
            keypoints = np.array(
                [image.points2D[idx].xy for idx in old_indices],
                dtype=np.float64,
            ).reshape(-1, 2)
            new_image = pycolmap.Image(
                name=image.name,
                keypoints=keypoints,
                camera_id=image.camera_id,
                image_id=image.image_id,
            )
        else:
            new_image = pycolmap.Image(
                name=image.name,
                camera_id=image.camera_id,
                image_id=image.image_id,
            )
        filtered.add_image_with_trivial_frame(new_image, image.cam_from_world())

    for point3D_id, point3D, elements in surviving_points3D:
        new_point3D = pycolmap.Point3D()
        new_point3D.xyz = np.array(point3D.xyz, dtype=np.float64, copy=True)
        new_point3D.color = np.array(point3D.color, dtype=np.uint8, copy=True)
        new_point3D.error = float(point3D.error)
        new_point3D.track = pycolmap.Track(
            [
                pycolmap.TrackElement(
                    image_id, kept_p2d_by_image[image_id][old_idx]
                )
                for image_id, old_idx in elements
            ]
        )
        filtered.add_point3D_with_id(point3D_id, new_point3D)

    return filtered


class _DatasetSMERFBase(Dataset):
    dataset_name = ""

    @property
    def position_accuracy_gt(self) -> float:
        return 0.02

    @property
    def supports_covisibility_filtering(self) -> bool:
        return True

    def _capture_ready(self, capture_path: Path) -> bool:
        return (capture_path / "images").is_dir() and (
            capture_path / "sparse" / "0"
        ).is_dir()


class DatasetSMERF(_DatasetSMERFBase):
    """Full SMERF / Zip-NeRF undistorted reconstruction benchmark (4 scenes)."""

    dataset_name = "smerf"

    def list_scenes(self) -> list[SceneInfo]:
        if self.categories and "all" not in self.categories:
            return []

        manifest = load_manifest()
        dataset_path = self.data_path / "smerf"
        captures = [
            capture
            for capture in manifest["source"]["captures"]
            if not self.scenes or capture in self.scenes
        ]

        scene_infos: list[SceneInfo] = []
        missing_captures: list[str] = []
        for capture in captures:
            capture_path = dataset_path / capture
            if not self._capture_ready(capture_path):
                missing_captures.append(capture)
                continue

            metadata_path = capture_path / "scene.json"
            if metadata_path.exists():
                num_images = int(
                    json.loads(metadata_path.read_text())["num_images"]
                )
            else:
                num_images = sum(
                    1
                    for path in (capture_path / "images").iterdir()
                    if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
                )

            scene_infos.append(
                SceneInfo(
                    dataset=self.dataset_name,
                    category="all",
                    scene=capture,
                    num_images=num_images,
                    workspace_path=(
                        self.run_path
                        / self.run_name
                        / self.dataset_name
                        / "all"
                        / capture
                    ),
                    image_path=capture_path / "images",
                    sparse_gt_path=capture_path / "sparse" / "0",
                    has_camera_priors=True,
                    fix_camera_priors=True,
                    colmap_extra_args=[
                        "--data_type",
                        "individual",
                        "--single_camera",
                        "1",
                    ],
                    covisibility_min_shared_points=1,
                )
            )

        if not scene_infos and missing_captures:
            raise RuntimeError(
                f"No {self.dataset_name} scenes found for "
                f"{', '.join(missing_captures)}. Download them with "
                "`python download.py --datasets smerf`."
            )
        for capture in missing_captures:
            pycolmap.logging.warning(
                f"Skipping {self.dataset_name} scene {capture}: "
                "missing images/ or sparse/0"
            )
        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        # Full SMERF captures ship with sparse/0 ready to use.
        pass


class _DatasetSMERFSplit(_DatasetSMERFBase):
    """MP-SfM overlap split variant of the SMERF benchmark."""

    split_tier = ""

    def list_scenes(self) -> list[SceneInfo]:
        manifest = load_manifest()
        dataset_path = self.data_path / "smerf"
        tier_splits = manifest["splits"][self.split_tier]

        scene_infos: list[SceneInfo] = []
        missing_captures: list[str] = []
        for capture in manifest["source"]["captures"]:
            if self.categories and capture not in self.categories:
                continue

            splits_for_capture = [
                (split_id, image_ids)
                for split_id, image_ids in sorted(
                    tier_splits[capture].items(), key=lambda item: int(item[0])
                )
                if not self.scenes
                or f"{capture}_{self.split_tier}_{split_id}" in self.scenes
            ]
            if not splits_for_capture:
                continue

            capture_path = dataset_path / capture
            if not self._capture_ready(capture_path):
                missing_captures.append(capture)
                continue

            for split_id, image_ids in splits_for_capture:
                scene = f"{capture}_{self.split_tier}_{split_id}"
                split_dir = capture_path / "splits" / self.split_tier / scene
                scene_infos.append(
                    SceneInfo(
                        dataset=self.dataset_name,
                        category=capture,
                        scene=scene,
                        num_images=len(image_ids),
                        workspace_path=(
                            self.run_path
                            / self.run_name
                            / self.dataset_name
                            / capture
                            / scene
                        ),
                        image_path=capture_path / "images",
                        sparse_gt_path=split_dir / "sparse_gt",
                        has_camera_priors=True,
                        fix_camera_priors=True,
                        colmap_extra_args=[
                            "--data_type",
                            "individual",
                            "--single_camera",
                            "1",
                            "--image_list_path",
                            split_dir / "images.txt",
                        ],
                        covisibility_min_shared_points=1,
                    )
                )

        if not scene_infos and missing_captures:
            raise RuntimeError(
                f"No {self.dataset_name} scenes found for "
                f"{', '.join(missing_captures)}. Download them with "
                "`python download.py --datasets smerf`."
            )
        for capture in missing_captures:
            pycolmap.logging.warning(
                f"Skipping {self.dataset_name} category {capture}: "
                "missing images/ or sparse/0"
            )
        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        split_dir = scene_info.sparse_gt_path.parent
        image_list_path = split_dir / "images.txt"
        if scene_info.sparse_gt_path.exists() and image_list_path.exists():
            return

        manifest = load_manifest()
        split_id = scene_info.scene.rsplit("_", 1)[-1]
        image_ids = manifest["splits"][self.split_tier][scene_info.category][
            split_id
        ]

        capture_path = scene_info.image_path.parent
        parent_gt = pycolmap.Reconstruction(str(capture_path / "sparse" / "0"))
        filtered_gt = filter_reconstruction(parent_gt, image_ids=image_ids)

        split_dir.mkdir(parents=True, exist_ok=True)
        image_names = sorted(
            image.name for image in filtered_gt.images.values()
        )
        with tempfile.NamedTemporaryFile(
            "w", dir=split_dir, delete=False, encoding="utf-8"
        ) as tmp_file:
            tmp_file.write("\n".join(image_names) + "\n")
            tmp_list_path = Path(tmp_file.name)
        os.replace(tmp_list_path, image_list_path)

        if scene_info.sparse_gt_path.exists():
            shutil.rmtree(scene_info.sparse_gt_path)
        tmp_gt_dir = Path(tempfile.mkdtemp(dir=split_dir, prefix="sparse_gt_"))
        try:
            filtered_gt.write(tmp_gt_dir)
            tmp_gt_dir.replace(scene_info.sparse_gt_path)
        except BaseException:
            shutil.rmtree(tmp_gt_dir, ignore_errors=True)
            raise


class DatasetSMERFHigh(_DatasetSMERFSplit):
    dataset_name = "smerf-high"
    split_tier = "high"


class DatasetSMERFMedium(_DatasetSMERFSplit):
    dataset_name = "smerf-medium"
    split_tier = "medium"


class DatasetSMERFLow(_DatasetSMERFSplit):
    dataset_name = "smerf-low"
    split_tier = "low"


class DatasetSMERFMinimal(_DatasetSMERFSplit):
    dataset_name = "smerf-minimal"
    split_tier = "minimal"
