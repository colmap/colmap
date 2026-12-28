# SPDX-License-Identifier: BSD-3-Clause

import inspect
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

import pycolmap

from .package_smerf import build_capture_archive


def _make_source_zip(zip_path: Path, capture: str) -> pycolmap.Reconstruction:
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 5
    options.num_points3D = 25
    rec = pycolmap.synthesize_dataset(options)

    # Make a 2D observation untriangulated to confirm it gets stripped,
    # picking a track of length >= 3 so the 3D point itself survives.
    image_id, triangulated_idx = next(
        (image_id, idx)
        for image_id, image in sorted(rec.images.items())
        for idx, p in enumerate(image.points2D)
        if p.has_point3D() and rec.points3D[p.point3D_id].track.length() >= 3
    )
    rec.delete_observation(image_id, triangulated_idx)

    sparse_dir = zip_path.parent / f"{capture}_sparse"
    sparse_dir.mkdir()
    rec.write(sparse_dir)

    with zipfile.ZipFile(zip_path, mode="w") as zf:
        for image in rec.images.values():
            zf.writestr(f"{capture}/images/{image.name}", b"jpeg-bytes")
            # Redundant downsampled pyramid must be ignored.
            zf.writestr(f"{capture}/images_2/{image.name}", b"png-bytes")
        for path in sorted(sparse_dir.iterdir()):
            zf.write(path, arcname=f"{capture}/sparse/0/{path.name}")
    return rec


def test_build_capture_archive_from_local_zip(tmp_path: Path) -> None:
    zip_dir = tmp_path / "zips"
    zip_dir.mkdir()
    rec = _make_source_zip(zip_dir / "nyc.zip", "nyc")
    image_ids = sorted(rec.images.keys())

    manifest = {
        "version": 1,
        "release": {
            "repository": "colmap/colmap",
            "tag": "datasets-smerf-v1",
            "archive_prefix": "smerf-v1",
        },
        "source": {
            "base_url": "https://example.invalid/zipnerf-undistorted",
            "captures": ["nyc"],
        },
        "splits": {"minimal": {"nyc": {"0": image_ids[:3]}}},
    }

    out_dir = tmp_path / "release"
    out_dir.mkdir()
    filename, digest = build_capture_archive(
        output_path=out_dir,
        manifest=manifest,
        capture="nyc",
        license_data=b"CC-BY-4.0",
        local_zip_dir=zip_dir,
        overwrite=True,
    )
    assert filename == "smerf-v1-nyc.tar"
    assert len(digest) == 64

    extract_dir = tmp_path / "extracted"
    with tarfile.open(out_dir / filename) as tar:
        names = tar.getnames()
        assert "SMERF_LICENSE" in names
        assert "SMERF_README.md" in names
        assert "smerf_manifest.json" in names
        assert not any("images_2" in name for name in names)
        if "filter" in inspect.signature(tar.extractall).parameters:
            tar.extractall(extract_dir, filter="data")
        else:
            tar.extractall(extract_dir)

    scene_meta = json.loads((extract_dir / "nyc" / "scene.json").read_text())
    assert scene_meta["num_images"] == len(image_ids)
    assert scene_meta["kept_num_points2D"] < scene_meta["orig_num_points2D"]

    reloaded = pycolmap.Reconstruction(
        str(extract_dir / "nyc" / "sparse" / "0")
    )
    assert reloaded.num_images() == len(image_ids)
    assert reloaded.num_points3D() == rec.num_points3D()
    for image in reloaded.images.values():
        assert all(p.has_point3D() for p in image.points2D)


def test_build_capture_archive_rejects_missing_split_id(tmp_path: Path) -> None:
    zip_dir = tmp_path / "zips"
    zip_dir.mkdir()
    _make_source_zip(zip_dir / "nyc.zip", "nyc")

    manifest = {
        "version": 1,
        "release": {
            "repository": "colmap/colmap",
            "tag": "datasets-smerf-v1",
            "archive_prefix": "smerf-v1",
        },
        "source": {
            "base_url": "https://example.invalid/zipnerf-undistorted",
            "captures": ["nyc"],
        },
        "splits": {"minimal": {"nyc": {"0": [999999]}}},
    }

    out_dir = tmp_path / "release"
    out_dir.mkdir()
    with pytest.raises(RuntimeError, match="missing image IDs"):
        build_capture_archive(
            output_path=out_dir,
            manifest=manifest,
            capture="nyc",
            license_data=b"CC-BY-4.0",
            local_zip_dir=zip_dir,
            overwrite=True,
        )
