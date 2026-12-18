# SPDX-License-Identifier: BSD-3-Clause

import weakref

import numpy as np
import pytest

import pycolmap


def test_database_cache_options_default_init() -> None:
    options = pycolmap.DatabaseCacheOptions()
    assert options is not None


def test_database_cache_options_min_num_matches_readwrite() -> None:
    options = pycolmap.DatabaseCacheOptions()
    options.min_num_matches = 20
    assert options.min_num_matches == 20


def test_database_cache_options_ignore_watermarks_readwrite() -> None:
    options = pycolmap.DatabaseCacheOptions()
    options.ignore_watermarks = True
    assert options.ignore_watermarks is True


def test_database_cache_options_load_all_images_readwrite() -> None:
    options = pycolmap.DatabaseCacheOptions()
    options.load_all_images = True
    assert options.load_all_images is True


def test_database_cache_create(
    populated_database: tuple[pycolmap.Database, int, int],
) -> None:
    database, _, _ = populated_database
    options = pycolmap.DatabaseCacheOptions()
    options.load_all_images = True
    cache = pycolmap.DatabaseCache.create(database, options)
    assert cache.num_cameras() > 0
    assert cache.num_images() > 0


def test_database_cache_cameras_property(
    populated_database: tuple[pycolmap.Database, int, int],
) -> None:
    database, _, _ = populated_database
    options = pycolmap.DatabaseCacheOptions()
    options.load_all_images = True
    cache = pycolmap.DatabaseCache.create(database, options)
    assert cache.cameras is not None


def test_database_cache_images_property(
    populated_database: tuple[pycolmap.Database, int, int],
) -> None:
    database, _, _ = populated_database
    options = pycolmap.DatabaseCacheOptions()
    options.load_all_images = True
    cache = pycolmap.DatabaseCache.create(database, options)
    assert cache.images is not None


def test_find_image_with_name_keeps_cache_alive() -> None:
    cache = pycolmap.DatabaseCache()
    cache.add_image(pycolmap.Image(name="a.jpg", image_id=1))
    assert cache.find_image_with_name("missing.jpg") is None
    image = cache.find_image_with_name("a.jpg")
    assert image is not None
    cache_ref = weakref.ref(cache)
    del cache
    assert cache_ref() is not None
    assert image.name == "a.jpg"


def test_database_cache_image_keypoint_scales() -> None:
    database = pycolmap.Database.open(":memory:")
    camera_id = database.write_camera(
        pycolmap.Camera(
            model=pycolmap.CameraModelId.SIMPLE_PINHOLE,
            width=100,
            height=100,
            params=[100.0, 50.0, 50.0],
        )
    )
    image_id = database.write_image(
        pycolmap.Image(name="a.jpg", camera_id=camera_id)
    )
    # 6-column affine keypoints: (x, y, a11, a12, a21, a22) -> scale = 3.0.
    keypoints = np.array(
        [[10.0, 20.0, 3.0, 0.0, 0.0, 3.0], [30.0, 40.0, 3.0, 0.0, 0.0, 3.0]],
        dtype=np.float32,
    )
    database.write_keypoints(image_id, keypoints)

    options = pycolmap.DatabaseCacheOptions()
    options.load_all_images = True
    cache = pycolmap.DatabaseCache.create(database, options)
    scales = cache.image_keypoint_scales
    assert isinstance(scales, dict)
    assert scales[image_id] == pytest.approx(3.0)
