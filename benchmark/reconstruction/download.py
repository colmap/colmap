# SPDX-License-Identifier: BSD-3-Clause

import argparse
import inspect
import json
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import py7zr
import requests
from evaluation import bonn_dynamic as bonn_dynamic_dataset
from evaluation import package_eth3d_undistorted
from evaluation import smerf as smerf_dataset
from evaluation import tum_dynamic as tum_dynamic_dataset
from evaluation.eth3d import check_no_old_eth3d_folder
from evaluation.tartanair.tartanair_v2 import (
    MANIFEST_PATH,
    load_manifest,
    scene_shards,
    shard_name,
)
from evaluation.utils import sha256

import pycolmap


def download_file(
    url: str, target_folder: Path, filename: str | None = None
) -> str:
    filename = filename or url.split("/")[-1]
    with requests.get(url, stream=True) as req:
        req.raise_for_status()
        with open(target_folder / filename, "wb") as f:
            for chunk in req.iter_content(chunk_size=8192):
                f.write(chunk)
    return filename


ETH3D_UNDISTORTED_DSLR_ARCHIVES = [
    ("multi_view_training_dslr_undistorted.7z", "dslr"),
    ("multi_view_test_dslr_undistorted.7z", "dslr"),
]
ETH3D_UNDISTORTED_RIG_ARCHIVES = [
    ("multi_view_training_rig_undistorted.7z", "rig"),
    ("multi_view_test_rig_undistorted.7z", "rig"),
]
ETH3D_DISTORTED_ARCHIVES = [
    ("multi_view_training_dslr_jpg.7z", "dslr"),
    ("multi_view_test_dslr_jpg.7z", "dslr"),
]


def _download_eth3d_archives(
    data_path: Path, archives: list[tuple[str, str]]
) -> None:
    for filename, category in archives:
        target_folder = data_path / category
        target_folder.mkdir(parents=True, exist_ok=True)

        pycolmap.logging.info(
            f"Downloading ETH3D category={category}, filename={filename}"
        )
        download_file("https://www.eth3d.net/data/" + filename, target_folder)

        pycolmap.logging.info(
            f"Extracting ETH3D category={category}, filename={filename}"
        )
        archive_path = target_folder / filename
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            archive.extractall(path=target_folder)
        archive_path.unlink()


def download_eth3d_undistorted_legacy(data_path: Path) -> None:
    _download_eth3d_archives(data_path, ETH3D_UNDISTORTED_DSLR_ARCHIVES)


def download_eth3d_distorted(data_path: Path) -> None:
    _download_eth3d_archives(data_path, ETH3D_DISTORTED_ARCHIVES)


def download_eth3d_undistorted(data_path: Path) -> None:
    """Downloads the eth3d-undistorted DSLR archives and the rig images."""
    target_folder = data_path / "dslr"
    target_folder.mkdir(parents=True, exist_ok=True)
    base_url = (
        "https://github.com/"
        f"{package_eth3d_undistorted.RELEASE_REPOSITORY}/releases/download/"
        f"{package_eth3d_undistorted.RELEASE_TAG}"
    )
    checksums = json.loads(package_eth3d_undistorted.CHECKSUMS_PATH.read_text())
    for filename, expected in checksums.items():
        # Archives are deleted after a successful extraction to save disk
        # space, so a scene without its archive is complete and skipped when
        # resuming. Archives of an interrupted run are reused if valid.
        archive_path = target_folder / filename
        scene = filename.removeprefix(
            f"{package_eth3d_undistorted.ARCHIVE_PREFIX}-"
        ).removesuffix(".7z")
        if (target_folder / scene).is_dir() and not archive_path.exists():
            pycolmap.logging.info(
                f"Skipping extracted ETH3D undistorted {scene}"
            )
            continue
        _download_verified_file(
            f"{base_url}/{filename}", archive_path, expected
        )
        pycolmap.logging.info(f"Extracting ETH3D undistorted {filename}")
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            archive.extractall(path=target_folder)
        archive_path.unlink()
    _download_eth3d_archives(data_path, ETH3D_UNDISTORTED_RIG_ARCHIVES)


def _group_imc_scenes(data_path: Path) -> None:
    """Move scenes into the all category, merging a previous extraction."""
    category_path = data_path / "train/all"
    category_path.mkdir(parents=True, exist_ok=True)
    for scene in (data_path / "train").iterdir():
        if scene.name == "all":
            continue
        target = category_path / scene.name
        if scene.is_dir() and target.is_dir():
            shutil.copytree(
                scene, target, copy_function=shutil.move, dirs_exist_ok=True
            )
            shutil.rmtree(scene)
        else:
            shutil.move(scene, target)


def _download_imc(data_path: Path, year: int, move_scenes_to_all: bool) -> None:
    data_path.mkdir(parents=True, exist_ok=True)

    competition = f"image-matching-challenge-{year}"
    pycolmap.logging.info(f"Downloading IMC{year}")
    subprocess.check_call(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            competition,
            "-p",
            str(data_path),
        ],
    )

    pycolmap.logging.info(f"Extracting IMC{year}")
    archive_path = data_path / f"{competition}.zip"
    with zipfile.ZipFile(archive_path, mode="r") as archive:
        archive.extractall(path=data_path)

    if move_scenes_to_all:
        _group_imc_scenes(data_path)
    archive_path.unlink()


def download_imc2023(data_path: Path) -> None:
    _download_imc(data_path, 2023, move_scenes_to_all=False)


def download_imc2024(data_path: Path) -> None:
    _download_imc(data_path, 2024, move_scenes_to_all=True)


def download_imc2025(data_path: Path) -> None:
    _download_imc(data_path, 2025, move_scenes_to_all=True)


# TODO: BlendedMVS+ and BlendedMVS++.
def download_blended_mvs(data_path: Path) -> None:
    target_folder = data_path / "BlendedMVS"
    target_folder.mkdir(parents=True, exist_ok=True)

    pycolmap.logging.info("Downloading BlendedMVS")
    split_filenames = [
        "BlendedMVS.zip",
    ] + [f"BlendedMVS.z{i:02d}" for i in range(1, 16)]
    for filename in split_filenames:
        download_file(
            "https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0/"
            + filename,
            target_folder,
        )

    pycolmap.logging.info("Merging BlendedMVS split archive")
    combined_zip = target_folder / "BlendedMVS_combined.zip"
    subprocess.check_call(
        [
            "zip",
            "-q",
            "-s",
            "0",
            str(target_folder / "BlendedMVS.zip"),
            "--out",
            str(combined_zip),
        ]
    )

    pycolmap.logging.info("Extracting BlendedMVS")
    try:
        with zipfile.ZipFile(combined_zip, mode="r") as archive:
            archive.extractall(path=data_path)
    finally:
        if combined_zip.exists():
            combined_zip.unlink()
    for filename in split_filenames:
        (target_folder / filename).unlink(missing_ok=True)


STRECHA_COMMIT = "348a981ef51112e9848acfb20004f4ed6fbc6ce3"


def download_strecha(data_path: Path) -> None:
    data_path.mkdir(parents=True, exist_ok=True)

    pycolmap.logging.info("Downloading Strecha")
    filename = download_file(
        "https://github.com/openMVG/SfM_quality_evaluation/archive/"
        f"{STRECHA_COMMIT}.zip",
        data_path,
    )

    pycolmap.logging.info("Extracting Strecha")
    archive_path = data_path / filename
    with zipfile.ZipFile(archive_path, mode="r") as archive:
        for member in archive.infolist():
            if not member.filename.endswith((".jpg", ".jpg.camera")):
                continue
            # Strip the two folders above <scene>/<images|gt_dense_cameras>/.
            member.filename = member.filename.split("/", maxsplit=2)[-1]
            archive.extract(member, data_path)
    archive_path.unlink()


def _download_verified_file(url: str, target: Path, expected: str) -> None:
    """Downloads url to target, unless target exists with the expected SHA256.

    The download goes through a .part file, so that an interrupted download
    never leaves a truncated target.
    """
    if target.exists() and sha256(target) == expected:
        return
    temporary = target.with_suffix(target.suffix + ".part")
    pycolmap.logging.info(f"Downloading {url}")
    download_file(url, target.parent, temporary.name)
    if sha256(temporary) != expected:
        temporary.unlink()
        raise RuntimeError(f"Checksum mismatch for {target.name}")
    temporary.replace(target)


def _extract_tar_safely(archive_path: Path, output_path: Path) -> None:
    output_root = output_path.resolve()
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(
                    f"Refusing link in release archive: {member.name}"
                )
            target = (output_path / member.name).resolve()
            if not target.is_relative_to(output_root):
                raise RuntimeError(
                    f"Refusing unsafe release archive path: {member.name}"
                )
        if "filter" in inspect.signature(archive.extractall).parameters:
            archive.extractall(output_path, filter="fully_trusted")
        else:
            archive.extractall(output_path)


def download_tartanair_v2(
    data_path: Path,
    categories: list[str] | None = None,
    scenes: list[str] | None = None,
) -> None:
    manifest = load_manifest()
    categories = categories or []
    scenes = scenes or []
    shards = scene_shards(manifest)
    selected_shards = []
    for index, shard_scenes in enumerate(shards):
        if any(
            (not categories or scene.category in categories)
            and (not scenes or scene.name in scenes)
            for scene in shard_scenes
        ):
            selected_shards.append(index)

    if not selected_shards:
        pycolmap.logging.warning("No TartanAir V2 scenes matched the filters")
        return

    data_path.mkdir(parents=True, exist_ok=True)
    archive_path = data_path / ".archives"
    archive_path.mkdir(exist_ok=True)
    release = manifest["release"]
    base_url = (
        f"https://github.com/{release['repository']}/releases/download/"
        f"{release['tag']}"
    )
    checksum_path = MANIFEST_PATH.with_name("tartanair_v2_checksums.json")
    checksums = json.loads(checksum_path.read_text())
    for index in selected_shards:
        filename = shard_name(manifest, index)
        target = archive_path / filename
        expected = checksums.get(filename)
        if expected is None:
            raise RuntimeError(f"Missing release checksum for {filename}")
        _download_verified_file(f"{base_url}/{filename}", target, expected)
        pycolmap.logging.info(f"Extracting TartanAir V2 {filename}")
        _extract_tar_safely(target, data_path)


def download_smerf(data_path: Path, scenes: list[str] | None = None) -> None:
    """Downloads the SMERF captures shared by the smerf-* variants."""
    manifest = smerf_dataset.load_manifest()
    all_captures = manifest["source"]["captures"]
    selected_captures = (
        [capture for capture in all_captures if capture in scenes]
        if scenes
        else list(all_captures)
    )
    if not selected_captures:
        pycolmap.logging.warning("No SMERF scenes matched the filters")
        return

    data_path.mkdir(parents=True, exist_ok=True)
    release = manifest["release"]
    base_url = (
        f"https://github.com/{release['repository']}/releases/download/"
        f"{release['tag']}"
    )
    checksums = json.loads(smerf_dataset.CHECKSUMS_PATH.read_text())
    for capture in selected_captures:
        filename = smerf_dataset.archive_name(manifest, capture)
        archive_path = data_path / filename
        if (
            (data_path / capture / "images").is_dir()
            and (data_path / capture / "sparse" / "0").is_dir()
            and not archive_path.exists()
        ):
            pycolmap.logging.info(f"Skipping extracted SMERF {capture}")
            continue
        expected = checksums.get(filename)
        if expected is None:
            raise RuntimeError(f"Missing release checksum for {filename}")
        _download_verified_file(
            f"{base_url}/{filename}", archive_path, expected
        )
        pycolmap.logging.info(f"Extracting SMERF {filename}")
        _extract_tar_safely(archive_path, data_path)
        archive_path.unlink()


def download_bonn_dynamic(
    data_path: Path,
    categories: list[str] | None = None,
    scenes: list[str] | None = None,
) -> None:
    """Downloads Bonn Dynamic scenes directly from ipb.uni-bonn.de."""
    manifest = bonn_dynamic_dataset.load_manifest()
    selected = [
        entry
        for entry in manifest["scenes"]
        if (not categories or entry["category"] in categories)
        and (not scenes or entry["scene"] in scenes)
    ]
    if not selected:
        pycolmap.logging.warning("No Bonn Dynamic scenes matched the filters")
        return

    data_path.mkdir(parents=True, exist_ok=True)
    for entry in selected:
        category = entry["category"]
        scene = entry["scene"]
        scene_dir = data_path / category / scene
        if (
            (scene_dir / "images").is_dir()
            and (scene_dir / "poses.txt").is_file()
            and (scene_dir / "scene.json").is_file()
        ):
            pycolmap.logging.info(f"Skipping extracted Bonn Dynamic {scene}")
            continue
        pycolmap.logging.info(f"Downloading Bonn Dynamic {scene}")
        bonn_dynamic_dataset.download_scene(manifest, entry, scene_dir)


def download_tum_dynamic(
    data_path: Path,
    categories: list[str] | None = None,
    scenes: list[str] | None = None,
) -> None:
    """Downloads the TUM Dynamic benchmark scenes."""
    manifest = tum_dynamic_dataset.load_manifest()
    selected = [
        entry
        for entry in manifest["scenes"]
        if (not categories or entry["category"] in categories)
        and (not scenes or entry["scene"] in scenes)
    ]
    if not selected:
        pycolmap.logging.warning("No TUM Dynamic scenes matched the filters")
        return

    data_path.mkdir(parents=True, exist_ok=True)
    release = manifest["release"]
    base_url = (
        f"https://github.com/{release['repository']}/releases/download/"
        f"{release['tag']}"
    )
    checksums = json.loads(tum_dynamic_dataset.CHECKSUMS_PATH.read_text())
    for entry in selected:
        category = entry["category"]
        scene = entry["scene"]
        filename = tum_dynamic_dataset.archive_name(manifest, scene)
        archive_path = data_path / filename
        scene_dir = data_path / category / scene
        if (
            (scene_dir / "images").is_dir()
            and (scene_dir / "poses.txt").is_file()
            and (scene_dir / "scene.json").is_file()
            and not archive_path.exists()
        ):
            pycolmap.logging.info(f"Skipping extracted TUM Dynamic {scene}")
            continue
        expected = checksums.get(filename)
        if expected is None:
            raise RuntimeError(f"Missing release checksum for {filename}")
        _download_verified_file(
            f"{base_url}/{filename}", archive_path, expected
        )
        pycolmap.logging.info(f"Extracting TUM Dynamic {filename}")
        _extract_tar_safely(archive_path, data_path)
        archive_path.unlink()


DOWNLOADERS = {
    "eth3d-undistorted": download_eth3d_undistorted,
    "eth3d-undistorted-legacy": download_eth3d_undistorted_legacy,
    "eth3d-distorted": download_eth3d_distorted,
    "imc2023": download_imc2023,
    "imc2024": download_imc2024,
    "imc2025": download_imc2025,
    "blended-mvs": download_blended_mvs,
    "bonn-dynamic": download_bonn_dynamic,
    "smerf": download_smerf,
    "strecha": download_strecha,
    "tartanair-v2": download_tartanair_v2,
    "tum-dynamic": download_tum_dynamic,
}
DEFAULT_DATASETS = [
    name
    for name in DOWNLOADERS
    if name not in ("eth3d-undistorted-legacy", "eth3d-distorted")
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path", type=Path, default=Path(__file__).parent / "data"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        choices=DOWNLOADERS.keys(),
        help="Datasets to download by name. eth3d-undistorted downloads the "
        "DSLR images undistorted to a single centered pinhole camera and the "
        "official undistorted rig images into data/eth3d-undistorted, "
        "eth3d-undistorted-legacy the official undistorted DSLR images into "
        "data/eth3d-undistorted-legacy, and eth3d-distorted the large "
        "DSLR-only _jpg.7z archives into data/eth3d-distorted.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=[],
        help=(
            "Categories to download (TartanAir, TUM/Bonn Dynamic); "
            "empty downloads all."
        ),
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[],
        help=(
            "Scenes to download (TartanAir, SMERF, TUM/Bonn Dynamic); "
            "empty downloads all."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if any(dataset.startswith("eth3d") for dataset in args.datasets):
        check_no_old_eth3d_folder(args.data_path)
    for dataset in args.datasets:
        if dataset == "tartanair-v2":
            download_tartanair_v2(
                args.data_path / dataset, args.categories, args.scenes
            )
        elif dataset == "smerf":
            download_smerf(args.data_path / dataset, args.scenes)
        elif dataset == "bonn-dynamic":
            download_bonn_dynamic(
                args.data_path / dataset, args.categories, args.scenes
            )
        elif dataset == "tum-dynamic":
            download_tum_dynamic(
                args.data_path / dataset, args.categories, args.scenes
            )
        else:
            DOWNLOADERS[dataset](args.data_path / dataset)


if __name__ == "__main__":
    main()
