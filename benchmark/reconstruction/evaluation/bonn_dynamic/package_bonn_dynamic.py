# SPDX-License-Identifier: BSD-3-Clause

"""Build deterministic COLMAP benchmark release archives for Bonn Dynamic.

Reads the 8 standard Bonn RGB-D Dynamic evaluation `.zip` archives (either from
a local directory or directly from ipb.uni-bonn.de), interpolates ground-truth
OptiTrack MoCap poses to the RGB frame timestamps via linear + SLERP
interpolation, subsamples at the manifest stride, preserves original unmodified
RGB PNG bytes, and writes one deterministic PAX tar archive per scene plus
`bonn_dynamic_checksums.json`.

Example (from benchmark/reconstruction):
  python -m evaluation.bonn_dynamic.package_bonn_dynamic \
      --output_path /tmp/bonn-dynamic-release \
      --local_archive_dir /tmp/dynamic-sources/bonn
"""

import argparse
import bisect
import json
import math
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests

from ..tartanair.package_tartanair_v2 import add_bytes
from ..utils import sha256
from . import CHECKSUMS_PATH, MANIFEST_PATH, archive_name, load_manifest

MAX_ASSET_BYTES = 2 * 1024**3

# Official Bonn RGB-D Dynamic marker-to-optical-camera calibration from
# https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/compute_global_transformation.py:
#   T_world_from_camera = T_ros @ T_groundtruth @ T_ros @ T_m
# T_m's published 3x3 block carries a uniform ~1.0593 scale factor, so we take
# its nearest SO(3) polar factor to obtain a proper SE(3) rigid transform.
_T_ROS = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_T_M_RAW = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _official_hand_eye_transform() -> np.ndarray:
    """Return the rigid T_ros @ Polar(T_m) transform (4x4 SE(3))."""
    u, _, vt = np.linalg.svd(_T_M_RAW[:3, :3])
    rot = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, 2] *= -1.0
        rot = u @ vt
    t_m = np.eye(4, dtype=np.float64)
    t_m[:3, :3] = rot
    t_m[:3, 3] = _T_M_RAW[:3, 3]
    return _T_ROS @ t_m


def marker_to_camera_pose(
    trans: np.ndarray, quat_xyzw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a Bonn groundtruth.txt marker pose to optical camera pose."""
    import pycolmap

    t_gt = np.eye(4, dtype=np.float64)
    t_gt[:3, :3] = pycolmap.Rotation3d(quat_xyzw).matrix()
    t_gt[:3, 3] = trans
    t_cam = _T_ROS @ t_gt @ _official_hand_eye_transform()
    rot_cam = pycolmap.Rotation3d(t_cam[:3, :3])
    return t_cam[:3, 3].copy(), np.asarray(rot_cam.quat, dtype=np.float64)


def parse_rgb_list(text: str) -> list[tuple[float, str]]:
    """Parse TUM-format rgb.txt into sorted (timestamp, relative_path) pairs."""
    entries: list[tuple[float, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ts_str, rel_path = stripped.split(maxsplit=1)
        entries.append((float(ts_str), rel_path.strip()))
    entries.sort(key=lambda item: item[0])
    return entries


def parse_groundtruth_poses(
    text: str,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Parse TUM-format groundtruth.txt into sorted (ts, t_xyz, q_xyzw)."""
    poses: list[tuple[float, np.ndarray, np.ndarray]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        ts = float(parts[0])
        trans = np.array([float(x) for x in parts[1:4]], dtype=np.float64)
        quat = np.array([float(x) for x in parts[4:8]], dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if norm <= 0.0:
            continue
        quat /= norm
        poses.append((ts, trans, quat))
    poses.sort(key=lambda item: item[0])
    return poses


def slerp_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation for xyzw unit quaternions."""
    dot = float(np.dot(q0, q1))
    q1_adj = -q1 if dot < 0.0 else q1
    dot = abs(dot)
    if dot >= 0.999999:
        out = (1.0 - alpha) * q0 + alpha * q1_adj
    else:
        theta = math.acos(min(dot, 1.0))
        sin_theta = math.sin(theta)
        w0 = math.sin((1.0 - alpha) * theta) / sin_theta
        w1 = math.sin(alpha * theta) / sin_theta
        out = w0 * q0 + w1 * q1_adj
    out /= float(np.linalg.norm(out))
    return out


def interpolate_pose(
    timestamp: float,
    gt_timestamps: list[float],
    gt_poses: list[tuple[float, np.ndarray, np.ndarray]],
    max_gap_s: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Interpolate (t_xyz, q_xyzw) at timestamp within max_gap_s."""
    if not gt_timestamps:
        return None
    if timestamp < gt_timestamps[0] or timestamp > gt_timestamps[-1]:
        return None

    idx = bisect.bisect_left(gt_timestamps, timestamp)
    if idx < len(gt_timestamps) and gt_timestamps[idx] == timestamp:
        _, trans, quat = gt_poses[idx]
        return trans.copy(), quat.copy()

    t0, trans0, quat0 = gt_poses[idx - 1]
    t1, trans1, quat1 = gt_poses[idx]
    gap = t1 - t0
    if gap <= 0.0 or gap > max_gap_s:
        return None

    alpha = (timestamp - t0) / gap
    trans = (1.0 - alpha) * trans0 + alpha * trans1
    quat = slerp_xyzw(quat0, quat1, alpha)
    return trans, quat


def _download_archive(url: str, target: Path) -> None:
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with open(target, "wb") as fid:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fid.write(chunk)


def build_scene_archive(
    manifest: dict[str, Any],
    scene_entry: dict[str, Any],
    output_path: Path,
    local_archive_dir: Path | None = None,
) -> tuple[Path, str]:
    """Package one Bonn Dynamic scene into a deterministic PAX tar archive."""
    category = scene_entry["category"]
    scene = scene_entry["scene"]
    upstream_filename = scene_entry["archive"]
    source_url = f"{manifest['source']['url']}/{upstream_filename}"
    stride = int(manifest["sampling"]["frame_stride"])
    max_gap_s = float(manifest["sampling"]["max_pose_gap_s"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        if local_archive_dir is not None:
            source_path = local_archive_dir / upstream_filename
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Missing local Bonn archive: {source_path}"
                )
        else:
            source_path = Path(tmp_dir) / upstream_filename
            _download_archive(source_url, source_path)

        source_sha256 = sha256(source_path)

        with zipfile.ZipFile(source_path, mode="r") as src_zip:
            names = {n.lstrip("./"): n for n in src_zip.namelist()}
            rgb_txt_name = next(
                (
                    name
                    for name in names
                    if name.endswith("/rgb.txt")
                    and not name.startswith("__MACOSX/")
                ),
                None,
            )
            gt_txt_name = next(
                (
                    name
                    for name in names
                    if name.endswith("/groundtruth.txt")
                    and not name.startswith("__MACOSX/")
                ),
                None,
            )
            if rgb_txt_name is None or gt_txt_name is None:
                raise RuntimeError(
                    f"Archive {upstream_filename} missing "
                    "rgb.txt or groundtruth.txt"
                )
            root_prefix = rgb_txt_name.rsplit("/rgb.txt", maxsplit=1)[0]

            rgb_entries = parse_rgb_list(
                src_zip.read(names[rgb_txt_name]).decode("utf-8")
            )
            gt_poses = parse_groundtruth_poses(
                src_zip.read(names[gt_txt_name]).decode("utf-8")
            )
            gt_timestamps = [item[0] for item in gt_poses]

            associated: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            for ts, rel_path in rgb_entries:
                pose = interpolate_pose(ts, gt_timestamps, gt_poses, max_gap_s)
                if pose is None:
                    continue
                member_key = f"{root_prefix}/{rel_path}"
                if member_key not in names:
                    raise RuntimeError(
                        f"Missing RGB image {member_key} in {upstream_filename}"
                    )
                associated.append((ts, rel_path, pose[0], pose[1]))

            selected = associated[::stride]
            if not selected:
                raise RuntimeError(
                    f"No associated RGB frames selected for {scene}"
                )

            readme_data = MANIFEST_PATH.with_name("README.md").read_bytes()
            manifest_bytes = MANIFEST_PATH.read_bytes()

            poses_lines = [
                "# image_name timestamp tx ty tz qx qy qz qw (world_from_cam)"
            ]
            image_payloads: list[tuple[str, bytes]] = []
            for ts, rel_path, trans, quat in selected:
                cam_trans, cam_quat = marker_to_camera_pose(trans, quat)
                image_name = Path(rel_path).name
                member_key = f"{root_prefix}/{rel_path}"
                image_payloads.append(
                    (image_name, src_zip.read(names[member_key]))
                )
                poses_lines.append(
                    f"{image_name} {ts:.6f} "
                    f"{cam_trans[0]:.9f} {cam_trans[1]:.9f} "
                    f"{cam_trans[2]:.9f} "
                    f"{cam_quat[0]:.9f} {cam_quat[1]:.9f} "
                    f"{cam_quat[2]:.9f} {cam_quat[3]:.9f}"
                )
            poses_bytes = ("\n".join(poses_lines) + "\n").encode("ascii")

            scene_metadata = {
                "dataset": "bonn-dynamic",
                "category": category,
                "scene": scene,
                "source_url": source_url,
                "source_sha256": source_sha256,
                "frame_stride": stride,
                "max_pose_gap_s": max_gap_s,
                "num_source_rgb_frames": len(rgb_entries),
                "num_associated_frames": len(associated),
                "num_images": len(selected),
                "camera": manifest["camera"],
            }

            output_path.mkdir(parents=True, exist_ok=True)
            filename = archive_name(manifest, scene)
            target = output_path / filename
            temporary = target.with_suffix(target.suffix + ".tmp")
            scene_prefix = f"{category}/{scene}"
            with tarfile.open(
                temporary, mode="w", format=tarfile.PAX_FORMAT
            ) as out_tar:
                add_bytes(out_tar, "BONN_DYNAMIC_README.md", readme_data)
                add_bytes(out_tar, "bonn_dynamic_manifest.json", manifest_bytes)
                add_bytes(
                    out_tar,
                    f"{scene_prefix}/scene.json",
                    (json.dumps(scene_metadata, indent=2) + "\n").encode(
                        "utf-8"
                    ),
                )
                add_bytes(out_tar, f"{scene_prefix}/poses.txt", poses_bytes)
                for image_name, img_bytes in image_payloads:
                    add_bytes(
                        out_tar,
                        f"{scene_prefix}/images/{image_name}",
                        img_bytes,
                    )

            size = temporary.stat().st_size
            if size >= MAX_ASSET_BYTES:
                temporary.unlink()
                raise RuntimeError(
                    f"{filename} is {size} bytes, exceeding the 2 GiB "
                    "GitHub release asset limit"
                )
            temporary.replace(target)
            return target, sha256(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build COLMAP Bonn Dynamic benchmark release archives."
    )
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--local_archive_dir",
        type=Path,
        default=None,
        help="Optional directory with upstream rgbd_bonn_*.zip files.",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=[],
        help="Optional subset of scenes to package.",
    )
    parser.add_argument(
        "--write_checksums",
        type=Path,
        default=None,
        help="Optional path to write bonn_dynamic_checksums.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest()
    all_entries = manifest["scenes"]
    entries = (
        [e for e in all_entries if e["scene"] in args.scenes]
        if args.scenes
        else list(all_entries)
    )
    if not entries:
        raise ValueError("No Bonn Dynamic scenes matched --scenes")

    checksums: dict[str, str] = {}
    if args.write_checksums and args.write_checksums.exists():
        checksums = json.loads(args.write_checksums.read_text(encoding="utf-8"))

    for entry in entries:
        archive_path, digest = build_scene_archive(
            manifest=manifest,
            scene_entry=entry,
            output_path=args.output_path,
            local_archive_dir=args.local_archive_dir,
        )
        checksums[archive_path.name] = digest
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        print(f"{archive_path.name}: {size_mb:.1f} MiB sha256={digest}")

    checksum_target = args.write_checksums or (
        args.output_path / CHECKSUMS_PATH.name
    )
    checksum_target.write_text(
        json.dumps(dict(sorted(checksums.items())), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
