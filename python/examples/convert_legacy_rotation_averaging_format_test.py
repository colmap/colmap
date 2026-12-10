# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import convert_legacy_rotation_averaging_format as converter
import numpy as np
import pytest

import pycolmap


@pytest.mark.parametrize("with_gravity", [False, True])
def test_database_round_trip(tmp_path: Path, with_gravity: bool) -> None:
    relative_poses = [
        converter.RelativePose(
            name1,
            name2,
            pycolmap.Rigid3d(
                pycolmap.Rotation3d(np.array([0.1, 0.2, 0.3])),
                np.array([1.0, 2.0, 3.0]),
            ),
        )
        for name1, name2 in [("b.jpg", "a.jpg"), ("c.jpg", "b.jpg")]
    ]
    gravity = np.array([0.0, 1.0, 0.0])
    priors = (
        [converter.GravityPrior("a.jpg", gravity)] if with_gravity else None
    )
    database_path = tmp_path / "database.db"
    image_ids = converter.create_database_from_relative_poses(
        database_path, relative_poses, priors
    )

    with pycolmap.Database.open(database_path) as database:
        assert database.num_cameras() == 3
        assert database.num_rigs() == 3
        assert database.num_frames() == 3
        assert database.num_images() == 3
        assert database.num_verified_image_pairs() == len(relative_poses)
        for name, image_id in image_ids.items():
            image = database.read_image(image_id)
            assert image.name == name
            frame = database.read_frame(image.frame_id)
            assert image.data_id in frame.data_ids
            rig = database.read_rig(frame.rig_id)
            assert rig.ref_sensor_id == image.data_id.sensor_id
            assert database.read_camera(image.camera_id).params.tolist() == [
                1.0,
                0.5,
                0.5,
            ]
        for pose in relative_poses:
            geometry = database.read_two_view_geometry(
                image_ids[pose.image_name1], image_ids[pose.image_name2]
            )
            assert (
                geometry.config
                == pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            )
            assert geometry.cam2_from_cam1 is not None
            np.testing.assert_allclose(
                geometry.cam2_from_cam1.matrix(), pose.cam2_from_cam1.matrix()
            )
        assert database.num_pose_priors() == int(with_gravity)
        if with_gravity:
            prior = database.read_all_pose_priors()[0]
            assert prior.corr_data_id.id == image_ids["a.jpg"]
            np.testing.assert_array_equal(prior.gravity, gravity)
