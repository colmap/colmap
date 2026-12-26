# SPDX-License-Identifier: BSD-3-Clause

import math

import pycolmap


def test_triangulation_residual_type_enum() -> None:
    assert {
        k: int(v)
        for k, v in pycolmap.TriangulationResidualType.__members__.items()
    } == {
        "ANGULAR_ERROR": 0,
        "REPROJECTION_ERROR": 1,
    }


def test_estimate_triangulation_options_default_init() -> None:
    options = pycolmap.EstimateTriangulationOptions()
    assert options is not None


def test_estimate_triangulation_options_min_tri_angle_readwrite() -> None:
    options = pycolmap.EstimateTriangulationOptions()
    assert isinstance(options.min_tri_angle, float)
    options.min_tri_angle = 0.1
    assert options.min_tri_angle == 0.1


def test_estimate_triangulation_options_residual_type_readwrite() -> None:
    options = pycolmap.EstimateTriangulationOptions()
    options.residual_type = (
        pycolmap.TriangulationResidualType.REPROJECTION_ERROR
    )
    assert (
        options.residual_type
        == pycolmap.TriangulationResidualType.REPROJECTION_ERROR
    )


def test_estimate_triangulation_options_ransac_property() -> None:
    options = pycolmap.EstimateTriangulationOptions()
    ransac = options.ransac
    assert isinstance(ransac, pycolmap.RANSACOptions)


def test_estimate_triangulation_excludes_failed_unprojection() -> None:
    pinhole = pycolmap.Camera(
        model="SIMPLE_PINHOLE",
        width=400,
        height=400,
        params=[100.0, 200.0, 200.0],
    )
    fisheye = pycolmap.Camera(
        model="SIMPLE_FISHEYE",
        width=400,
        height=400,
        params=[100.0, 200.0, 200.0],
    )
    invalid_pixel = [200.0 + 100.0 * math.radians(95.0), 200.0]
    assert fisheye.cam_ray_from_img(invalid_pixel) is None
    points = [[215.0, 200.0], invalid_pixel, [187.5, 200.0]]
    poses = [
        pycolmap.Rigid3d(pycolmap.Rotation3d(), [x, 0.0, 0.0])
        for x in (0.6, 0.0, -0.5)
    ]
    cameras = [pinhole, fisheye, pinhole]

    result = pycolmap.estimate_triangulation(points, poses, cameras)
    assert result is not None
    assert list(result["inliers"]) == [True, False, True]
    assert (
        pycolmap.estimate_triangulation(points[:2], poses[:2], cameras[:2])
        is None
    )
