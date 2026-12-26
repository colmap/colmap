# SPDX-License-Identifier: BSD-3-Clause

import pycolmap


def test_image_pair_stat_init() -> None:
    stat = pycolmap.ImagePairStat()
    assert stat is not None


def test_image_pair_stat_num_tri_corrs() -> None:
    stat = pycolmap.ImagePairStat()
    stat.num_tri_corrs = 10
    assert stat.num_tri_corrs == 10


def test_image_pair_stat_num_total_corrs() -> None:
    stat = pycolmap.ImagePairStat()
    stat.num_total_corrs = 20
    assert stat.num_total_corrs == 20


def test_reprojection_error_type_pixel() -> None:
    assert pycolmap.ReprojectionErrorType.PIXEL is not None


def test_reprojection_error_type_normalized() -> None:
    assert pycolmap.ReprojectionErrorType.NORMALIZED is not None


def test_reprojection_error_type_angular() -> None:
    assert pycolmap.ReprojectionErrorType.ANGULAR is not None


def _make_observation_manager(
    reconstruction: pycolmap.Reconstruction,
) -> pycolmap.ObservationManager:
    correspondence_graph = pycolmap.CorrespondenceGraph()
    for image_id in reconstruction.images:
        image = reconstruction.image(image_id)
        correspondence_graph.add_image(image_id, image.num_points2D())
    correspondence_graph.finalize()
    return pycolmap.ObservationManager(reconstruction, correspondence_graph)


def test_observation_manager_init(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    manager = _make_observation_manager(synthetic_reconstruction)
    assert manager is not None


def test_observation_manager_image_pairs(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    manager = _make_observation_manager(synthetic_reconstruction)
    pairs = manager.image_pairs
    assert hasattr(pairs, "__len__")


def test_observation_manager_num_observations(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    manager = _make_observation_manager(synthetic_reconstruction)
    image_ids = list(synthetic_reconstruction.images.keys())
    count = manager.num_observations(image_ids[0])
    assert isinstance(count, int)


def test_observation_manager_num_correspondences(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    manager = _make_observation_manager(synthetic_reconstruction)
    image_ids = list(synthetic_reconstruction.images.keys())
    count = manager.num_correspondences(image_ids[0])
    assert isinstance(count, int)


def test_observation_manager_keypoint_scales(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    image_id = next(iter(synthetic_reconstruction.images))
    unscaled = pycolmap.ObservationManager(
        synthetic_reconstruction, keypoint_scales=None
    )
    assert unscaled.keypoint_scales == {}
    assert unscaled.keypoint_scale(image_id) == 1.0

    scaled = pycolmap.ObservationManager(
        synthetic_reconstruction, keypoint_scales={image_id: 2.0}
    )
    assert scaled.keypoint_scales == {image_id: 2.0}
    assert scaled.keypoint_scale(image_id) == 2.0
    assert scaled.keypoint_scale(image_id + 1000) == 1.0
