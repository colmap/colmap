# SPDX-License-Identifier: BSD-3-Clause

import json
from pathlib import Path

import numpy as np
import pytest

import pycolmap

from .. import smerf as smerf_module
from . import (
    DatasetSMERF,
    DatasetSMERFHigh,
    DatasetSMERFLow,
    DatasetSMERFMedium,
    DatasetSMERFMinimal,
    filter_reconstruction,
    load_manifest,
)


def _create_synthetic_capture(
    data_path: Path, capture: str, num_frames: int = 8
) -> pycolmap.Reconstruction:
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = num_frames
    options.num_points3D = 40
    reconstruction = pycolmap.synthesize_dataset(options)

    capture_path = data_path / "smerf" / capture
    (capture_path / "images").mkdir(parents=True)
    for image in reconstruction.images.values():
        (capture_path / "images" / image.name).write_bytes(b"img")
    sparse_path = capture_path / "sparse" / "0"
    sparse_path.mkdir(parents=True)
    reconstruction.write(sparse_path)
    (capture_path / "scene.json").write_text(
        json.dumps({"num_images": reconstruction.num_images()})
    )
    return reconstruction


def test_manifest_structure() -> None:
    manifest = load_manifest()
    assert manifest["version"] == 1
    captures = manifest["source"]["captures"]
    assert captures == ["alameda", "berlin", "london", "nyc"]
    expected_counts = {"high": 5, "medium": 5, "low": 5, "minimal": 10}
    for tier, count in expected_counts.items():
        for capture in captures:
            splits = manifest["splits"][tier][capture]
            assert len(splits) == count
            for split_id in range(count):
                ids = splits[str(split_id)]
                assert len(ids) > 0
                assert len(ids) == len(set(ids))


def test_filter_reconstruction_compacts_tracks_and_strips_untriangulated() -> (
    None
):
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 6
    options.num_points3D = 30
    source = pycolmap.synthesize_dataset(options)

    # Make a 2D observation untriangulated so we verify it gets stripped.
    first_id = min(source.images.keys())
    source.delete_observation(first_id, 0)
    assert any(not p.has_point3D() for p in source.images[first_id].points2D)

    keep_ids = sorted(source.images.keys())[:3]
    filtered = filter_reconstruction(source, image_ids=keep_ids)

    assert sorted(filtered.images.keys()) == keep_ids
    assert filtered.num_cameras() == 1
    for image_id, image in filtered.images.items():
        assert all(p.has_point3D() for p in image.points2D)
        np.testing.assert_allclose(
            image.cam_from_world().matrix(),
            source.images[image_id].cam_from_world().matrix(),
        )
    for point3D_id, point3D in filtered.points3D.items():
        assert point3D.track.length() >= 2
        np.testing.assert_allclose(point3D.xyz, source.points3D[point3D_id].xyz)
        for el in point3D.track.elements:
            assert (
                filtered.images[el.image_id]
                .points2D[el.point2D_idx]
                .point3D_id
                == point3D_id
            )
    filtered.update_point_3d_errors()
    for point3D in filtered.points3D.values():
        assert 0.0 <= point3D.error < 1e-6


def test_filter_reconstruction_missing_image_id_raises() -> None:
    options = pycolmap.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 3
    options.num_points3D = 10
    source = pycolmap.synthesize_dataset(options)
    with pytest.raises(ValueError, match="missing"):
        filter_reconstruction(source, image_ids=[99999])


def test_dataset_smerf_full_list_scenes(tmp_path: Path) -> None:
    data_path = tmp_path / "data"
    _create_synthetic_capture(data_path, "nyc", num_frames=5)
    dataset = DatasetSMERF(
        data_path=data_path,
        categories=[],
        scenes=[],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    scenes = dataset.list_scenes()
    assert len(scenes) == 1
    info = scenes[0]
    assert info.dataset == "smerf"
    assert info.category == "all"
    assert info.scene == "nyc"
    assert info.num_images == 5
    assert info.has_camera_priors is True
    assert info.fix_camera_priors is True
    assert info.covisibility_min_shared_points == 1
    assert info.colmap_extra_args == [
        "--data_type",
        "individual",
        "--single_camera",
        "1",
    ]


def test_dataset_smerf_missing_raises(tmp_path: Path) -> None:
    for cls in (
        DatasetSMERF,
        DatasetSMERFHigh,
        DatasetSMERFMedium,
        DatasetSMERFLow,
        DatasetSMERFMinimal,
    ):
        dataset = cls(
            data_path=tmp_path / "data",
            categories=[],
            scenes=[],
            run_path=tmp_path / "runs",
            run_name="test",
        )
        with pytest.raises(RuntimeError, match="--datasets smerf"):
            dataset.list_scenes()


def test_dataset_smerf_split_prepare_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "data"
    rec = _create_synthetic_capture(data_path, "nyc", num_frames=6)
    all_ids = sorted(rec.images.keys())
    subset_ids = all_ids[:3]

    fake_manifest = {
        "version": 1,
        "release": {
            "repository": "colmap/colmap",
            "tag": "datasets-smerf-v1",
            "archive_prefix": "smerf-v1",
        },
        "source": {"captures": ["nyc"]},
        "splits": {"minimal": {"nyc": {"0": subset_ids}}},
    }
    monkeypatch.setattr(smerf_module, "load_manifest", lambda: fake_manifest)
    dataset = DatasetSMERFMinimal(
        data_path=data_path,
        categories=["nyc"],
        scenes=["nyc_minimal_0"],
        run_path=tmp_path / "runs",
        run_name="test",
    )
    (scene_info,) = dataset.list_scenes()
    assert scene_info.dataset == "smerf-minimal"
    assert scene_info.category == "nyc"
    assert scene_info.scene == "nyc_minimal_0"
    assert scene_info.num_images == 3
    assert scene_info.covisibility_min_shared_points == 1

    dataset.prepare_scene(scene_info)
    # Re-running prepare_scene is idempotent.
    dataset.prepare_scene(scene_info)

    gt = pycolmap.Reconstruction(str(scene_info.sparse_gt_path))
    assert sorted(gt.images.keys()) == subset_ids
    image_list_path = scene_info.sparse_gt_path.parent / "images.txt"
    expected_names = sorted(rec.images[iid].name for iid in subset_ids)
    assert image_list_path.read_text().splitlines() == expected_names
