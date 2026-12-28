# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import pycolmap

from .utils import Dataset, SceneInfo

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def check_no_old_eth3d_folder(data_path: Path) -> None:
    """Rejects data from before eth3d was split into eth3d-undistorted-legacy
    (dslr) and eth3d-undistorted (rig), whose rig scenes would be ignored."""
    old_path = data_path / "eth3d"
    if old_path.is_dir():
        raise RuntimeError(
            f"{old_path} is no longer used. Migrate it with:\n"
            f"  cd {data_path}\n"
            "  mkdir -p eth3d-undistorted-legacy eth3d-undistorted\n"
            "  mv eth3d/dslr eth3d-undistorted-legacy/\n"
            "  mv eth3d/rig eth3d-undistorted/\n"
            "  rmdir eth3d\n"
            "and download the DSLR images of eth3d-undistorted with "
            "`python download.py --datasets eth3d-undistorted`."
        )


class _DatasetETH3D(Dataset):
    """Shared ETH3D scene discovery.

    Subclasses supply `dataset_name`, `calibration_glob`, and
    `published_categories` to select one of the published ETH3D variants. The
    image folders under images/ are named per capture device and variant
    (e.g., dslr_images or dslr_images_undistorted for the DSLR, one
    images_rig_cam<i>_undistorted per camera for the rig), so they are not
    matched by name.
    """

    dataset_name = ""
    calibration_glob = ""
    published_categories: tuple[str, ...] = ()

    @property
    def position_accuracy_gt(self) -> float:
        return 0.001

    @property
    def rotation_accuracy_gt(self) -> float:
        # Empirically calibrated from laser-registered DSLR GT (~0.12-0.16 deg
        # pairwise median dR against COLMAP).
        return 0.1

    @property
    def supports_covisibility_filtering(self) -> bool:
        return True

    def list_scenes(self) -> list[SceneInfo]:
        check_no_old_eth3d_folder(self.data_path)
        dataset_path = self.data_path / self.dataset_name
        # A partial download would otherwise silently skip whole categories.
        missing_categories = [
            category
            for category in self.published_categories
            if (not self.categories or category in self.categories)
            and not (dataset_path / category).is_dir()
        ]
        if missing_categories:
            raise RuntimeError(
                f"No {self.dataset_name} {'/'.join(missing_categories)} scenes "
                "found. Download them with "
                f"`python download.py --datasets {self.dataset_name}`."
            )
        scene_infos = []
        category_paths = dataset_path.iterdir() if dataset_path.is_dir() else []
        for category_path in category_paths:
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

                image_path = scene_path / "images"
                sparse_gt_paths = sorted(scene_path.glob(self.calibration_glob))
                if not image_path.is_dir() or not sparse_gt_paths:
                    pycolmap.logging.warning(
                        f"Skipping {self.dataset_name} scene "
                        f"{category}/{scene}: requires "
                        f"images/ and {self.calibration_glob}"
                    )
                    continue

                workspace_path = (
                    self.run_path
                    / self.run_name
                    / self.dataset_name
                    / category
                    / scene
                )
                # Keep the shared images root: ETH3D GT image names include the
                # image subdirectory prefix, such as dslr_images/DSC_0286.JPG.
                sparse_gt_path = sparse_gt_paths[0]

                colmap_extra_args: list[str | Path] = []
                rig_image_prefixes: list[str] = []
                if category == "dslr":
                    colmap_extra_args.extend(["--data_type", "individual"])
                elif category == "rig":
                    colmap_extra_args.extend(["--data_type", "video"])
                    # One image folder per synchronized rig camera.
                    rig_image_prefixes = sorted(
                        f"{path.name}/"
                        for path in image_path.iterdir()
                        if path.is_dir()
                    )

                num_images = sum(
                    1
                    for path in image_path.rglob("*")
                    if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
                )

                scene_info = SceneInfo(
                    dataset=self.dataset_name,
                    category=category,
                    scene=scene,
                    num_images=num_images,
                    workspace_path=workspace_path,
                    image_path=image_path,
                    sparse_gt_path=sparse_gt_path,
                    has_camera_priors=True,
                    rig_image_prefixes=rig_image_prefixes,
                    fix_camera_priors=True,
                    colmap_extra_args=colmap_extra_args,
                )

                scene_infos.append(scene_info)

        return scene_infos

    def prepare_scene(self, scene_info: SceneInfo) -> None:
        # Nothing to prepare for ETH3D.
        pass


class DatasetETH3DUndistortedLegacy(_DatasetETH3D):
    """ETH3D DSLR reconstruction benchmark on the official undistorted images.

    Built from the `*_dslr_undistorted.7z` downloads, and superseded by
    `eth3d-undistorted`. The images are already undistorted and the ground
    truth uses PINHOLE cameras. Each GT camera keeps the principal point of
    its distorted camera, so the image size differs between GT cameras. The
    JPEGs have no EXIF, so `--uncalibrated` starts from a focal-length guess
    of 1.2 * max(width, height).
    """

    dataset_name = "eth3d-undistorted-legacy"
    calibration_glob = "*_calibration_undistorted"
    published_categories = ("dslr",)


class DatasetETH3DDistorted(_DatasetETH3D):
    """ETH3D distorted DSLR JPEG reconstruction benchmark.

    The ground truth uses THIN_PRISM_FISHEYE cameras, and rig data is not
    published for this set. ETH3D's separate `_raw.7z` downloads contain
    undeveloped camera RAW files and are not this dataset. The JPEGs keep
    their EXIF, so `--uncalibrated` starts from the EXIF focal length.
    """

    dataset_name = "eth3d-distorted"
    calibration_glob = "*_calibration_jpg"
    published_categories = ("dslr",)


class DatasetETH3DUndistorted(_DatasetETH3D):
    """ETH3D undistorted reconstruction benchmark.

    The `dslr` category is built by `package_eth3d_undistorted.py` from the
    distorted DSLR JPEGs. All DSLR images of all scenes share the same
    PINHOLE camera, with the principal point at the image center. The JPEGs
    keep the EXIF of the distorted images, so `--uncalibrated` starts from the
    EXIF focal length.

    The `rig` category is the official `*_rig_undistorted.7z` downloads. Each
    GT camera keeps the principal point of its distorted camera, so the image
    size differs between the cameras of a rig. The PNGs have no EXIF, so
    `--uncalibrated` starts from a focal-length guess of
    1.2 * max(width, height).
    """

    dataset_name = "eth3d-undistorted"
    calibration_glob = "*_calibration_undistorted"
    published_categories = ("dslr", "rig")
