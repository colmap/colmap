# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared TUM RGB-D format helpers."""

import math

import numpy as np

from .tum_format import (
    interpolate_pose,
    parse_groundtruth_poses,
    parse_rgb_list,
    slerp_xyzw,
)


def test_parse_rgb_and_groundtruth_lists() -> None:
    rgb = parse_rgb_list(
        "# comment\n10.2 rgb/10.2.png\n10.1 rgb/10.1.png\n"
    )
    assert rgb == [(10.1, "rgb/10.1.png"), (10.2, "rgb/10.2.png")]

    gt = parse_groundtruth_poses(
        "# comment\n"
        "2.0 1.0 2.0 3.0 0.0 0.0 0.0 2.0\n"
        "1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
    )
    assert [item[0] for item in gt] == [1.0, 2.0]
    np.testing.assert_allclose(gt[1][2], [0.0, 0.0, 0.0, 1.0])


def test_slerp_and_interpolate_pose() -> None:
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    # 90 deg around Z, stored with negated sign to test shortest-arc SLERP.
    q1 = -np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    q_mid = slerp_xyzw(q0, q1, 0.5)
    expected = np.array(
        [0.0, 0.0, math.sin(math.pi / 8), math.cos(math.pi / 8)]
    )
    np.testing.assert_allclose(q_mid, expected, atol=1e-7)

    gt = [
        (1.0, np.array([0.0, 0.0, 0.0]), q0),
        (1.04, np.array([0.4, 0.0, 0.0]), q1),
        (1.50, np.array([5.0, 0.0, 0.0]), q0),
    ]
    ts = [item[0] for item in gt]
    assert interpolate_pose(0.99, ts, gt, 0.1) is None
    assert interpolate_pose(1.51, ts, gt, 0.1) is None
    # Gap between 1.04 and 1.50 exceeds max_gap_s=0.1.
    assert interpolate_pose(1.20, ts, gt, 0.1) is None

    res = interpolate_pose(1.02, ts, gt, 0.1)
    assert res is not None
    trans, quat = res
    np.testing.assert_allclose(trans, [0.2, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(quat, expected, atol=1e-7)
