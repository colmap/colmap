# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import numpy as np
from PIL import Image

from .depth_covisibility import (
    compute_covisibility_counts,
    compute_depth_image_depths,
)


def test_compute_covisibility_counts_identical_views() -> None:
    depths = np.full((2, 4, 8), 80, dtype=np.uint16)
    world_from_cameras = np.repeat(np.eye(4)[np.newaxis], 2, axis=0)
    counts = compute_covisibility_counts(
        depths, world_from_cameras, depth_scale=8.0, stride=1
    )
    np.testing.assert_array_equal(counts, np.full((2, 2), 32))


def test_compute_covisibility_counts_rejects_disjoint_views() -> None:
    depths = np.full((2, 4, 8), 80, dtype=np.uint16)
    world_from_cameras = np.repeat(np.eye(4)[np.newaxis], 2, axis=0)
    world_from_cameras[1, 0, 3] = 100.0
    counts = compute_covisibility_counts(
        depths, world_from_cameras, depth_scale=8.0, stride=1
    )
    assert counts[0, 1] == 0
    assert counts[1, 0] == 0


def test_compute_depth_image_depths(tmp_path: Path) -> None:
    # Frame 0: mix of invalid 0, valid depths (2m, 4m, 6m), and > MAX_DEPTH.
    arr0 = np.array([[0, 16, 32], [48, 4000, 0]], dtype=np.uint16)
    # Frame 1: all zeros (invalid) -> omitted from result.
    arr1 = np.zeros((2, 3), dtype=np.uint16)
    p0 = tmp_path / "d0.png"
    p1 = tmp_path / "d1.png"
    Image.fromarray(arr0).save(p0)
    Image.fromarray(arr1).save(p1)

    depths = compute_depth_image_depths(
        [p0, p1], ["img0.jpg", "img1.jpg"], depth_scale=8.0
    )
    assert list(depths.keys()) == ["img0.jpg"]
    np.testing.assert_allclose(depths["img0.jpg"], 4.0)
