# SPDX-License-Identifier: BSD-3-Clause

"""Build deterministic COLMAP benchmark release archives for TUM Dynamic.

Reads the 8 TUM RGB-D Freiburg 3 Dynamic Objects `.tgz` archives (either from a
local directory or directly from cvg.cit.tum.de), interpolates ground-truth
MoCap poses to the RGB frame timestamps via linear + SLERP interpolation,
subsamples at the manifest stride, preserves original unmodified RGB PNG bytes,
and writes one deterministic PAX tar archive per scene plus
`tum_dynamic_checksums.json`.

Example (from benchmark/reconstruction):
  python -m evaluation.tum_dynamic.package_tum_dynamic \
      --output_path /tmp/tum-dynamic-release \
      --local_archive_dir /tmp/dynamic-sources/tum
"""

import argparse
import bisect
import hashlib
import json
import math
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import requests

from ..tartanair.package_tartanair_v2 import add_bytes
from ..utils import sha256
from . import CHECKSUMS_PATH, MANIFEST_PATH, archive_name, load_manifest

CC_BY_4_0_LICENSE_URL = (
    "https://creativecommons.org/licenses/by/4.0/legalcode.txt"
)
CC_BY_4_0_LICENSE_SHA256 = (
    "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
)
MAX_ASSET_BYTES = 2 * 1024**3


def download_cc_by_4_license() -> bytes:
    response = requests.get(CC_BY_4_0_LICENSE_URL, timeout=60)
    response.raise_for_status()
    license_data = response.content
    digest = hashlib.sha256(license_data).hexdigest()
    if digest != CC_BY_4_0_LICENSE_SHA256:
        raise RuntimeError(f"Unexpected CC BY 4.0 license SHA-256: {digest}")
    return license_data


def parse_rgb_list(text: str) -> list[tuple[float, str]]:
    """Parse TUM rgb.txt into sorted (timestamp, relative_path) pairs."""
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
    """Parse TUM groundtruth.txt into sorted (timestamp, t_xyz, q_xyzw)."""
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
    license_data: bytes,
    local_archive_dir: Path | None = None,
) -> tuple[Path, str]:
    """Package one TUM Dynamic scene into a deterministic PAX tar archive."""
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
                    f"Missing local TUM archive: {source_path}"
                )
        else:
            source_path = Path(tmp_dir) / upstream_filename
            _download_archive(source_url, source_path)

        source_sha256 = sha256(source_path)

        with tarfile.open(source_path, mode="r:*") as src_tar:
            # Single streaming pass avoids O(N^2) re-decompression on .tgz.
            rgb_text: str | None = None
            gt_text: str | None = None
            root_prefix: str | None = None
            raw_images: dict[str, bytes] = {}
            for member in src_tar:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                if name.endswith("/rgb.txt"):
                    f = src_tar.extractfile(member)
                    assert f is not None
                    rgb_text = f.read().decode("utf-8")
                    root_prefix = name.rsplit("/rgb.txt", maxsplit=1)[0]
                elif name.endswith("/groundtruth.txt"):
                    f = src_tar.extractfile(member)
                    assert f is not None
                    gt_text = f.read().decode("utf-8")
                elif "/rgb/" in name and name.endswith(".png"):
                    f = src_tar.extractfile(member)
                    assert f is not None
                    raw_images[name] = f.read()

            if rgb_text is None or gt_text is None or root_prefix is None:
                raise RuntimeError(
                    f"Archive {upstream_filename} missing "
                    "rgb.txt or groundtruth.txt"
                )

            rgb_entries = parse_rgb_list(rgb_text)
            gt_poses = parse_groundtruth_poses(gt_text)
            gt_timestamps = [item[0] for item in gt_poses]

            associated: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            for ts, rel_path in rgb_entries:
                pose = interpolate_pose(ts, gt_timestamps, gt_poses, max_gap_s)
                if pose is None:
                    continue
                member_key = f"{root_prefix}/{rel_path}"
                if member_key not in raw_images:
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
                image_name = Path(rel_path).name
                member_key = f"{root_prefix}/{rel_path}"
                image_payloads.append((image_name, raw_images[member_key]))
                poses_lines.append(
                    f"{image_name} {ts:.6f} "
                    f"{trans[0]:.9f} {trans[1]:.9f} {trans[2]:.9f} "
                    f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}"
                )
            poses_bytes = ("\n".join(poses_lines) + "\n").encode("ascii")

            scene_metadata = {
                "dataset": "tum-dynamic",
                "category": category,
                "scene": scene,
                "source_url": source_url,
                "source_sha256": source_sha256,
                "license": manifest["source"]["license"],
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
                add_bytes(out_tar, "TUM_DYNAMIC_LICENSE", license_data)
                add_bytes(out_tar, "TUM_DYNAMIC_README.md", readme_data)
                add_bytes(out_tar, "tum_dynamic_manifest.json", manifest_bytes)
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
        description="Build COLMAP TUM Dynamic benchmark release archives."
    )
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--local_archive_dir",
        type=Path,
        default=None,
        help="Optional directory with upstream freiburg3 .tgz archives.",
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
        help="Optional path to write tum_dynamic_checksums.json.",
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
        raise ValueError("No TUM Dynamic scenes matched --scenes")

    license_data = download_cc_by_4_license()
    checksums: dict[str, str] = {}
    if args.write_checksums and args.write_checksums.exists():
        checksums = json.loads(args.write_checksums.read_text(encoding="utf-8"))

    for entry in entries:
        archive_path, digest = build_scene_archive(
            manifest=manifest,
            scene_entry=entry,
            output_path=args.output_path,
            license_data=license_data,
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
