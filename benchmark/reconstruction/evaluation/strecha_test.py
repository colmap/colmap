# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import numpy as np
import pytest

import pycolmap

from .strecha import DatasetStrecha


def create_dataset(
    data_path: Path, categories: list[str], scenes: list[str]
) -> DatasetStrecha:
    return DatasetStrecha(
        data_path=data_path,
        categories=categories,
        scenes=scenes,
        run_path=data_path.parent / "runs",
        run_name="run",
    )


def write_scene(
    scene_path: Path, cams_from_world: dict[str, pycolmap.Rigid3d]
) -> None:
    (scene_path / "images").mkdir(parents=True)
    (scene_path / "gt_dense_cameras").mkdir()
    for name, cam_from_world in cams_from_world.items():
        (scene_path / "images" / name).touch()
        world_from_cam = cam_from_world.inverse()
        values = np.concatenate(
            [
                [2759.48, 0, 1520.69, 0, 2764.16, 1006.81, 0, 0, 1],
                [0, 0, 0],
                world_from_cam.rotation.matrix().ravel(),
                world_from_cam.translation,
            ]
        )
        (scene_path / "gt_dense_cameras" / f"{name}.camera").write_text(
            " ".join(map(repr, values.tolist())) + " 3072 2048\n"
        )


def test_prepare_scene(tmp_path: Path) -> None:
    cams_from_world = {
        "0000.jpg": pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.array([0.1, -0.7, 0.2])), [1, 2, 3]
        ),
        "0001.jpg": pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.array([-1.5, 0.3, 0.4])), [-4, 5, 0.5]
        ),
    }
    write_scene(tmp_path / "data/strecha/fountain-P11", cams_from_world)
    dataset = create_dataset(tmp_path / "data", [], [])

    (scene_info,) = dataset.list_scenes()
    assert scene_info.scene == "fountain-P11"
    assert scene_info.num_images == 2

    dataset.prepare_scene(scene_info)
    sparse_gt = pycolmap.Reconstruction(scene_info.sparse_gt_path)
    (camera,) = sparse_gt.cameras.values()
    assert camera.model == pycolmap.CameraModelId.PINHOLE
    assert (camera.width, camera.height) == (3072, 2048)
    np.testing.assert_array_equal(
        camera.params, [2759.48, 2764.16, 1520.69, 1006.81]
    )
    assert sparse_gt.num_images() == 2
    for image in sparse_gt.images.values():
        np.testing.assert_allclose(
            image.cam_from_world().matrix(),
            cams_from_world[image.name].matrix(),
            atol=1e-9,
        )


def test_list_scenes_filters(tmp_path: Path) -> None:
    data_path = tmp_path / "data"
    for scene in ["castle-P30", "entry-P10"]:
        write_scene(data_path / "strecha" / scene, {})

    def scenes(categories: list[str], scenes: list[str]) -> list[str]:
        dataset = create_dataset(data_path, categories, scenes)
        return [scene_info.scene for scene_info in dataset.list_scenes()]

    assert scenes([], []) == ["castle-P30", "entry-P10"]
    assert scenes(["all"], ["entry-P10"]) == ["entry-P10"]
    assert scenes(["dslr"], []) == []


def test_list_scenes_rejects_missing_download(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="--datasets strecha"):
        create_dataset(tmp_path / "data", [], []).list_scenes()
