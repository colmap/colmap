# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for Bonn Dynamic release archive packaging."""

import inspect
import json
import math
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from . import build_gt_reconstruction, load_manifest
from .package_bonn_dynamic import (
    build_scene_archive,
    interpolate_pose,
    marker_to_camera_pose,
    slerp_xyzw,
)


def _make_source_zip(archive_path: Path, seq_name: str) -> None:
    root = seq_name
    rgb_lines = ["# color images", "# timestamp filename"]
    gt_lines = ["# ground truth trajectory", "# timestamp tx ty tz qx qy qz qw"]
    with zipfile.ZipFile(archive_path, mode="w") as zf:
        for idx in range(12):
            ts = 10.0 + idx * 0.03
            rel = f"rgb/{ts:.5f}.png"
            rgb_lines.append(f"{ts:.5f} {rel}")
            zf.writestr(f"{root}/{rel}", f"png-{idx}".encode("ascii"))
        zf.writestr(f"{root}/depth/10.03000.png", b"depth")
        for idx in range(40):
            ts = 10.02 + idx * 0.01
            gt_lines.append(
                f"{ts:.5f} {ts - 10.0:.6f} 0.0 0.0 0.0 0.0 0.0 1.0"
            )
        zf.writestr(f"{root}/rgb.txt", "\n".join(rgb_lines) + "\n")
        zf.writestr(f"{root}/groundtruth.txt", "\n".join(gt_lines) + "\n")


def test_slerp_and_interpolate_pose() -> None:
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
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
    assert interpolate_pose(1.20, ts, gt, 0.1) is None

    res = interpolate_pose(1.02, ts, gt, 0.1)
    assert res is not None
    trans, quat = res
    np.testing.assert_allclose(trans, [0.2, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(quat, expected, atol=1e-7)

    cam_t, cam_q = marker_to_camera_pose(trans, quat)
    assert np.isclose(np.linalg.norm(cam_q), 1.0, atol=1e-7)
    assert cam_t.shape == (3,)


def test_build_scene_archive_from_local_zip(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    manifest = load_manifest()
    entry = manifest["scenes"][0]
    seq_name = entry["archive"].removesuffix(".zip")
    _make_source_zip(src_dir / entry["archive"], seq_name)

    out_dir = tmp_path / "out"
    archive_path, digest = build_scene_archive(
        manifest=manifest,
        scene_entry=entry,
        output_path=out_dir,
        local_archive_dir=src_dir,
    )
    assert archive_path.is_file()
    assert len(digest) == 64

    extract_dir = tmp_path / "extract"
    with tarfile.open(archive_path, mode="r") as tar:
        names = tar.getnames()
        assert "BONN_DYNAMIC_README.md" in names
        assert "bonn_dynamic_manifest.json" in names
        assert not any("depth" in name for name in names)
        if "filter" in inspect.signature(tar.extractall).parameters:
            tar.extractall(extract_dir, filter="data")
        else:
            tar.extractall(extract_dir)

    scene_dir = extract_dir / entry["category"] / entry["scene"]
    meta = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    assert meta["num_associated_frames"] == 11
    assert meta["num_images"] == 3
    rec = build_gt_reconstruction(scene_dir)
    assert rec.num_images() == 3
