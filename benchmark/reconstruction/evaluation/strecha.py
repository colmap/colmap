# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import numpy as np

import pycolmap

from .utils import Dataset, SceneInfo


def read_camera_file(path: Path) -> tuple[pycolmap.Camera, pycolmap.Rigid3d]:
    """Reads the camera and the cam_from_world pose of a .camera file.

    The file lists K, three zeros, the world_from_cam rotation, the projection
    center in the world, and the image width and height.
    """
    values = np.array(path.read_text(encoding="ascii").split(), dtype=float)
    K, _, world_from_cam_rotation, proj_center, size = np.split(
        values, [9, 12, 21, 24]
    )
    width, height = size.astype(int)
    camera = pycolmap.Camera(
        model=pycolmap.CameraModelId.PINHOLE,
        width=width,
        height=height,
        params=K[[0, 4, 2, 5]],
    )
    world_from_cam = pycolmap.Rigid3d(
        pycolmap.Rotation3d(world_from_cam_rotation.reshape(3, 3)), proj_center
    )
    return camera, world_from_cam.inverse()


class DatasetStrecha(Dataset):
    """Outdoor scenes of Strecha et al., "On Benchmarking Camera Calibration and
    Multi-View Stereo for High Resolution Imagery", CVPR 2008.

    All images were taken by the same calibrated camera and are undistorted. The
    ground-truth poses were registered to laser scans.
    """

    @property
    def position_accuracy_gt(self) -> float:
        # Not published in numbers. Empirically calibrated from the median
        # camera position difference to COLMAP per scene: 2-7 mm, but 23-42 mm
        # in the larger castle-P19 and castle-P30.
        return 0.005

    @property
    def rotation_accuracy_gt(self) -> float:
        # Empirically calibrated as well (~0.03-0.09 deg pairwise median dR
        # against COLMAP).
        return 0.05

    @property
    def supports_covisibility_filtering(self) -> bool:
        return True

    def list_scenes(self) -> list[SceneInfo]:
        category = "all"
        if self.categories and category not in self.categories:
            return []

        dataset_path = self.data_path / "strecha"
        if not dataset_path.is_dir():
            raise RuntimeError(
                "No strecha scenes found. Download them with "
                "`python download.py --datasets strecha`."
            )

        scene_infos = []
        for scene_path in sorted(dataset_path.iterdir()):
            scene = scene_path.name
            if not scene_path.is_dir() or (
                self.scenes and scene not in self.scenes
            ):
                continue

            image_path = scene_path / "images"
            scene_infos.append(
                SceneInfo(
                    dataset="strecha",
                    category=category,
                    scene=scene,
                    num_images=len(list(image_path.glob("*.jpg"))),
                    workspace_path=self.run_path
                    / self.run_name
                    / "strecha"
                    / category
                    / scene,
                    image_path=image_path,
                    sparse_gt_path=scene_path / "sparse_gt",
                    has_camera_priors=True,
                    fix_camera_priors=True,
                    colmap_extra_args=[
                        "--data_type",
                        "individual",
                        "--camera_mode",
                        "single",
                    ],
                )
            )

        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        sparse_gt = pycolmap.Reconstruction()
        camera_paths = sorted(
            (scene_info.image_path.parent / "gt_dense_cameras").iterdir()
        )
        for image_id, camera_path in enumerate(camera_paths, start=1):
            camera, cam_from_world = read_camera_file(camera_path)
            # The images of all scenes share the same camera.
            if image_id == 1:
                camera.camera_id = 1
                sparse_gt.add_camera_with_trivial_rig(camera)
            image = pycolmap.Image(
                image_id=image_id,
                camera_id=1,
                name=camera_path.name.removesuffix(".camera"),
            )
            sparse_gt.add_image_with_trivial_frame(image, cam_from_world)

        scene_info.sparse_gt_path.mkdir(exist_ok=True)
        sparse_gt.write(scene_info.sparse_gt_path)
