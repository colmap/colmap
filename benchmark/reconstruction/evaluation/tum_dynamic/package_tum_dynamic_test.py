# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for TUM Dynamic release archive packaging."""

import inspect
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np

from . import build_gt_reconstruction, load_manifest
from .package_tum_dynamic import (
    build_scene_archive,
    interpolate_pose,
    slerp_xyzw,
)


def _add_tar_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _make_source_tgz(archive_path: Path, seq_name: str) -> None:
    root = seq_name
    rgb_lines = ["# color images", "# timestamp filename"]
    gt_lines = ["# ground truth trajectory", "# timestamp tx ty tz qx qy qz qw"]
    with tarfile.open(archive_path, mode="w:gz") as tar:
        # 12 RGB frames from t=10.00 to t=10.33 (stride 5 selects idx 0, 5, 10
        # after dropping frame 0 which precedes GT start at t=10.02).
        for idx in range(12):
            ts = 10.0 + idx * 0.03
            rel = f"rgb/{ts:.6f}.png"
            rgb_lines.append(f"{ts:.6f} {rel}")
            _add_tar_bytes(tar, f"{root}/{rel}", f"png-{idx}".encode("ascii"))
        # Add an unrelated depth file to verify depth is excluded.
        _add_tar_bytes(tar, f"{root}/depth/10.030000.png", b"depth")
        for idx in range(40):
            ts = 10.02 + idx * 0.01
            gt_lines.append(
                f"{ts:.6f} {ts - 10.0:.6f} 0.0 0.0 0.0 0.0 0.0 1.0"
            )
        _add_tar_bytes(
            tar,
            f"{root}/rgb.txt",
            ("\n".join(rgb_lines) + "\n").encode("ascii"),
        )
        _add_tar_bytes(
            tar,
            f"{root}/groundtruth.txt",
            ("\n".join(gt_lines) + "\n").encode("ascii"),
        )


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


def test_build_scene_archive_from_local_tgz(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    manifest = load_manifest()
    entry = manifest["scenes"][0]
    seq_name = entry["archive"].removesuffix(".tgz")
    _make_source_tgz(src_dir / entry["archive"], seq_name)

    out_dir = tmp_path / "out"
    archive_path, digest = build_scene_archive(
        manifest=manifest,
        scene_entry=entry,
        output_path=out_dir,
        license_data=b"CC BY 4.0",
        local_archive_dir=src_dir,
    )
    assert archive_path.is_file()
    assert len(digest) == 64

    extract_dir = tmp_path / "extract"
    with tarfile.open(archive_path, mode="r") as tar:
        names = tar.getnames()
        assert "TUM_DYNAMIC_LICENSE" in names
        assert "TUM_DYNAMIC_README.md" in names
        assert "tum_dynamic_manifest.json" in names
        assert not any("depth" in name for name in names)
        if "filter" in inspect.signature(tar.extractall).parameters:
            tar.extractall(extract_dir, filter="data")
        else:
            tar.extractall(extract_dir)

    scene_dir = extract_dir / entry["category"] / entry["scene"]
    meta = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    # Frame 0 (t=10.00) precedes GT start (t=10.02), leaving 11 frames
    # -> stride 5 selects 3 frames.
    assert meta["num_associated_frames"] == 11
    assert meta["num_images"] == 3
    rec = build_gt_reconstruction(scene_dir)
    assert rec.num_images() == 3
