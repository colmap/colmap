# SPDX-License-Identifier: BSD-3-Clause

"""TUM RGB-D Dynamic Objects dataset for COLMAP reconstruction benchmarking."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..tum_format import build_gt_reconstruction
from ..utils import Dataset, SceneInfo

MANIFEST_PATH = Path(__file__).with_name("tum_dynamic_manifest.json")
CHECKSUMS_PATH = Path(__file__).with_name("tum_dynamic_checksums.json")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def archive_name(manifest: dict[str, Any], scene: str) -> str:
    prefix = manifest["release"]["archive_prefix"]
    return f"{prefix}-{scene}.tar"


class DatasetTUMDynamic(Dataset):
    """TUM RGB-D Freiburg 3 Dynamic Objects sequences (CC BY 4.0)."""

    dataset_name = "tum-dynamic"

    @property
    def position_accuracy_gt(self) -> float:
        # Sturm et al. (IROS 2012, Sec. VI-C) reports <10 mm absolute MoCap
        # accuracy across the capture volume (measured on fr1/fr2, indicative
        # for fr3).
        return 0.01

    @property
    def rotation_accuracy_gt(self) -> float:
        # Sturm et al. (IROS 2012, Sec. VI-C) reports <0.5 deg MoCap
        # orientation error (0.34-0.49 deg on fr1/fr2; empirically 0.24-0.69
        # deg pairwise median dR against COLMAP on clean fr3 scenes).
        return 0.5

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
