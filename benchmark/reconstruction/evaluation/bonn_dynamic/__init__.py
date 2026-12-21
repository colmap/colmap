# SPDX-License-Identifier: BSD-3-Clause

"""Bonn RGB-D Dynamic dataset for COLMAP reconstruction benchmarking."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import pycolmap

from ..utils import Dataset, SceneInfo

MANIFEST_PATH = Path(__file__).with_name("bonn_dynamic_manifest.json")
CHECKSUMS_PATH = Path(__file__).with_name("bonn_dynamic_checksums.json")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def archive_name(manifest: dict[str, Any], scene: str) -> str:
    prefix = manifest["release"]["archive_prefix"]
    return f"{prefix}-{scene}.tar"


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


class DatasetBonnDynamic(Dataset):
    """Bonn RGB-D Dynamic benchmark sequences (Palazzolo et al., IROS 2019)."""

    dataset_name = "bonn-dynamic"

    @property
    def position_accuracy_gt(self) -> float:
        return 0.005

    @property
    def supports_covisibility_filtering(self) -> bool:
        return False

    def list_scenes(self) -> list[SceneInfo]:
        dataset_path = self.data_path / self.dataset_name
        if not dataset_path.exists():
            return []

        manifest = load_manifest()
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
                        "--single_camera",
                        "1",
                    ],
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
