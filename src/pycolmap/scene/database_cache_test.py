# SPDX-License-Identifier: BSD-3-Clause

import weakref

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


def test_database_cache_imu_data() -> None:
    cache = pycolmap.DatabaseCache()
    assert cache.num_imu_data() == 0
    imu_data = pycolmap.ImuData()
    imu_data.rig_id = 1
    imu_data.time_offset = 0.0125
    imu_data.frame_timestamps = {1: 0, 2: 33333333}
    imu_data.measurements.insert(
        [
            pycolmap.ImuMeasurement(0, [0.0, 0.0, 0.1], [0.0, 0.0, 9.81]),
            pycolmap.ImuMeasurement(1000000, [0.0, 0.0, 0.1], [0.0, 0.0, 9.81]),
        ]
    )
    cache.add_imu_data(imu_data)
    assert cache.num_imu_data() == 1
    cached = cache.imu_data[0]
    assert cached.rig_id == 1
    assert cached.time_offset == 0.0125
    assert cached.frame_timestamps == {1: 0, 2: 33333333}
    assert len(cached.measurements) == 2
    # One IMU per rig.
    with pytest.raises(ValueError):
        cache.add_imu_data(imu_data)
