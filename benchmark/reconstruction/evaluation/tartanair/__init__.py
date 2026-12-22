# SPDX-License-Identifier: BSD-3-Clause

import json

import numpy as np

import pycolmap

from ..utils import Dataset, SceneInfo
from .depth_covisibility import (
    compute_depth_scene_depth,
    covisibility_is_current,
    write_covisibility,
)

# Precomputed TartanAir panoramas have a -90 degree longitude shift: panorama
# +X is NED forward, +Y is down, and +Z is left.
NED_FROM_COLMAP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def tartanair_world_from_camera(
    translation: np.ndarray, quaternion_xyzw: np.ndarray
) -> pycolmap.Rigid3d:
    """Convert a TartanAir NED camera pose to COLMAP camera coordinates."""
    world_from_ned = pycolmap.Rigid3d(
        pycolmap.Rotation3d(quaternion_xyzw), translation[:, np.newaxis]
    )
    # The translation defaults to zero. Passing np.zeros((3, 1)) explicitly
    # fails mypy with numpy 2.4, the latest version available on Python 3.11.
    ned_from_colmap = pycolmap.Rigid3d(
        rotation=pycolmap.Rotation3d(NED_FROM_COLMAP)
    )
    return world_from_ned * ned_from_colmap


class DatasetTartanAir(Dataset):
    dataset_name = ""
    render_type = ""

    @property
    def position_accuracy_gt(self) -> float:
        return 0.001

    @property
    def rotation_accuracy_gt(self) -> float:
        return 0.0

    @property
    def supports_covisibility_filtering(self) -> bool:
        return False

    def list_scenes(self) -> list[SceneInfo]:
        scene_infos: list[SceneInfo] = []
        dataset_path = self.data_path / "tartanair-v2"
        if not dataset_path.exists():
            return scene_infos

        for category_path in sorted(dataset_path.iterdir()):
            if not category_path.is_dir() or (
                self.categories and category_path.name not in self.categories
            ):
                continue
            category = category_path.name
            for scene_path in sorted(category_path.iterdir()):
                if not scene_path.is_dir():
                    continue
                scene = scene_path.name
                if self.scenes and scene not in self.scenes:
                    continue

                metadata_path = scene_path / "scene.json"
                if not metadata_path.exists():
                    continue
                metadata = json.loads(metadata_path.read_text())
                workspace_path = (
                    self.run_path
                    / self.run_name
                    / self.dataset_name
                    / category
                    / scene
                )
                reconstruction_subdir = (
                    "sparse_equirectangular"
                    if self.render_type == "perspective_overlapping"
                    else "sparse"
                )
                scene_depth = metadata.get("scene_depth")
                if scene_depth is None:
                    depth_dir = scene_path / "depth"
                    depth_scale = float(
                        metadata.get("depth_processing", {}).get("scale", 8.0)
                    )
                    depth_paths = [
                        depth_dir / frame["depth_name"]
                        for frame in metadata["frames"]
                        if "depth_name" in frame
                        and (depth_dir / frame["depth_name"]).is_file()
                    ]
                    scene_depth = compute_depth_scene_depth(
                        depth_paths, depth_scale
                    )
                scene_infos.append(
                    SceneInfo(
                        dataset=self.dataset_name,
                        category=category,
                        scene=scene,
                        num_images=len(metadata["frames"]),
                        workspace_path=workspace_path,
                        image_path=scene_path / "images",
                        sparse_gt_path=scene_path / "sparse_gt",
                        has_camera_priors=False,
                        colmap_extra_args=[],
                        reconstruction_backend=f"panorama-{self.render_type}",
                        reconstruction_subdir=reconstruction_subdir,
                        covisibility_path=scene_path / "covisibility.npz",
                        covisibility_min_shared_points=1,
                        scene_depth=scene_depth,
                    )
                )
        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        scene_path = scene_info.image_path.parent
        metadata = json.loads((scene_path / "scene.json").read_text())
        image_names = [frame["image_name"] for frame in metadata["frames"]]
        depth_path = scene_path / "depth"
        covisibility_path = scene_info.covisibility_path
        if covisibility_path is None or not depth_path.exists():
            needs_covisibility = False
            covisibility_current = True
        else:
            needs_covisibility = True
            covisibility_current = covisibility_is_current(
                covisibility_path, image_names
            )
        if scene_info.sparse_gt_path.exists() and covisibility_current:
            return

        pose_by_frame = {}
        with open(scene_path / "poses.txt", encoding="ascii") as fid:
            for line in fid:
                values = line.split()
                if not values:
                    continue
                frame_id = int(values[0])
                pose_by_frame[frame_id] = np.array(values[1:8], dtype=float)

        world_from_cameras = []
        for frame_info in metadata["frames"]:
            pose = pose_by_frame[frame_info["source_frame"]]
            world_from_camera_pose = tartanair_world_from_camera(
                pose[:3], pose[3:]
            )
            matrix = np.eye(4)
            matrix[:3, :3] = world_from_camera_pose.rotation.matrix()
            matrix[:3, 3] = world_from_camera_pose.translation
            world_from_cameras.append(matrix)

        if scene_info.sparse_gt_path.exists():
            reconstruction = None
        else:
            width, height = metadata["image_size"]
            reconstruction = pycolmap.Reconstruction()
            camera = pycolmap.Camera(
                camera_id=1,
                model=pycolmap.CameraModelId.EQUIRECTANGULAR,
                width=width,
                height=height,
                params=[width, height],
            )
            reconstruction.add_camera_with_trivial_rig(camera)

        if reconstruction is not None:
            for image_id, (frame_info, world_from_camera_matrix) in enumerate(
                zip(metadata["frames"], world_from_cameras, strict=True),
                start=1,
            ):
                image = pycolmap.Image(
                    image_id=image_id,
                    camera_id=camera.camera_id,
                    name=frame_info["image_name"],
                )
                cam_from_world = pycolmap.Rigid3d(
                    pycolmap.Rotation3d(world_from_camera_matrix[:3, :3]),
                    world_from_camera_matrix[:3, 3],
                ).inverse()
                reconstruction.add_image_with_trivial_frame(
                    image, cam_from_world
                )

            scene_info.sparse_gt_path.mkdir(parents=True)
            reconstruction.write(scene_info.sparse_gt_path)

        if (
            covisibility_path is not None
            and needs_covisibility
            and not covisibility_current
        ):
            write_covisibility(
                covisibility_path,
                [
                    depth_path / frame["depth_name"]
                    for frame in metadata["frames"]
                ],
                image_names,
                np.stack(world_from_cameras),
                metadata["depth_scale"],
            )


class DatasetTartanAirPerspective(DatasetTartanAir):
    dataset_name = "tartanair-v2-perspective"
    render_type = "perspective_overlapping"


class DatasetTartanAirSpherical(DatasetTartanAir):
    dataset_name = "tartanair-v2-spherical"
    render_type = "spherical"
