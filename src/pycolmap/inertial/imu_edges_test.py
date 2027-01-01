# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

import pycolmap
import pycolmap.inertial


def _make_imu_data(gyro: np.ndarray, time_offset: float) -> pycolmap.ImuData:
    imu_data = pycolmap.ImuData()
    imu_data.rig_id = 1
    imu_data.time_offset = time_offset
    imu_data.measurements.insert(
        [
            pycolmap.ImuMeasurement(
                pycolmap.timestamp_from_seconds(i / 200.0),
                gyro,
                np.zeros(3),
            )
            for i in range(401)
        ]
    )
    # 30 Hz frames from 0.1 s on the camera clock.
    imu_data.frame_timestamps = {
        frame_id: pycolmap.timestamp_from_seconds(0.1)
        + (frame_id - 1) * 33333333
        for frame_id in range(1, 31)
    }
    return imu_data


def test_select_imu_state_frames() -> None:
    imu_data = _make_imu_data(np.zeros(3), time_offset=0.0)
    frame_ids = list(imu_data.frame_timestamps.keys())
    every_frame = pycolmap.inertial.select_imu_state_frames(
        imu_data, frame_ids, state_time_step=0.0
    )
    assert every_frame == list(range(1, 31))
    every_sixth = pycolmap.inertial.select_imu_state_frames(
        imu_data, frame_ids, state_time_step=0.2
    )
    assert every_sixth == [1, 7, 13, 19, 25]


def test_preintegrate_imu_edges() -> None:
    gyro = np.array([0.3, -0.2, 0.5])
    imu_data = _make_imu_data(gyro, time_offset=0.05)
    state_frame_ids = pycolmap.inertial.select_imu_state_frames(
        imu_data, list(imu_data.frame_timestamps.keys()), state_time_step=0.2
    )
    edges = pycolmap.inertial.preintegrate_imu_edges(imu_data, state_frame_ids)
    assert len(edges) == len(state_frame_ids) - 1
    pairs = zip(state_frame_ids[:-1], state_frame_ids[1:], strict=True)
    for edge, (frame_id1, frame_id2) in zip(edges, pairs, strict=True):
        assert (edge.frame_id1, edge.frame_id2) == (frame_id1, frame_id2)
        dt = pycolmap.timestamp_diff_seconds(
            imu_data.frame_timestamps[frame_id2],
            imu_data.frame_timestamps[frame_id1],
        )
        assert abs(edge.data.delta_t - dt) < 1e-9
        # delta_R = body_from_world_j * world_from_body_i = Exp(-gyro * dt).
        expected = pycolmap.Rotation3d(-gyro * dt)
        assert edge.data.delta_R.angle_to(expected) < 1e-9
        assert edge.integrator is not None


def test_rig_imu_edges() -> None:
    imu_data = _make_imu_data(np.zeros(3), time_offset=0.0)
    rig_edges = pycolmap.inertial.RigImuEdges()
    rig_edges.rig_id = imu_data.rig_id
    rig_edges.imu_from_rig = pycolmap.Rigid3d(
        pycolmap.Rotation3d(), np.array([0.1, 0.0, 0.0])
    )
    rig_edges.edges = pycolmap.inertial.preintegrate_imu_edges(
        imu_data, list(range(1, 31))
    )
    assert rig_edges.rig_id == 1
    assert len(rig_edges.edges) == 29
    np.testing.assert_allclose(
        rig_edges.imu_from_rig.translation, [0.1, 0.0, 0.0]
    )
    assert "num_edges=29" in repr(rig_edges)
