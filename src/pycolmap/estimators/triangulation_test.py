# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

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


def test_estimate_triangulation_is_callable() -> None:
    assert callable(pycolmap.estimate_triangulation)


def test_estimate_triangulation_scales() -> None:
    camera = pycolmap.Camera(
        model=pycolmap.CameraModelId.PINHOLE,
        width=200,
        height=200,
        params=[100.0, 100.0, 100.0, 100.0],
    )
    cams_from_world = [
        pycolmap.Rigid3d(
            pycolmap.Rotation3d(), np.array([tx, 0.0, 0.0], dtype=np.float64)
        )
        for tx in (-0.6, -0.2, 0.2, 0.6)
    ]
    point3D = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    points: list[np.ndarray] = []
    for cam_from_world in cams_from_world:
        projected = camera.img_from_cam(cam_from_world * point3D)
        assert projected is not None
        points.append(projected)
    points[1] = points[1] + np.array([3.0, 0.0], dtype=np.float64)
    cameras = [camera] * len(cams_from_world)

    options = pycolmap.EstimateTriangulationOptions()
    options.residual_type = (
        pycolmap.TriangulationResidualType.REPROJECTION_ERROR
    )
    options.ransac.max_error = 2.0
    options.ransac.random_seed = 0

    res_none = pycolmap.estimate_triangulation(
        points, cams_from_world, cameras, options=options, scales=None
    )
    assert res_none is not None
    assert res_none["inliers"].tolist() == [True, False, True, True]
    assert np.allclose(res_none["xyz"], point3D, atol=1e-6)

    res_scaled = pycolmap.estimate_triangulation(
        points,
        cams_from_world,
        cameras,
        options=options,
        scales=[1.0, 2.0, 1.0, 1.0],
    )
    assert res_scaled is not None
    assert res_scaled["inliers"].tolist() == [True, True, True, True]

    with pytest.raises(ValueError):
        pycolmap.estimate_triangulation(
            points,
            cams_from_world,
            cameras,
            options=options,
            scales=[1.0, 0.0, 1.0, 1.0],
        )

    angular_options = pycolmap.EstimateTriangulationOptions()
    angular_options.residual_type = (
        pycolmap.TriangulationResidualType.ANGULAR_ERROR
    )
    with pytest.raises(ValueError):
        pycolmap.estimate_triangulation(
            points,
            cams_from_world,
            cameras,
            options=angular_options,
            scales=[1.0, 1.0, 1.0, 1.0],
        )
