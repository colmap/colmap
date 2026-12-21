# SPDX-License-Identifier: BSD-3-Clause

"""Build deterministic COLMAP benchmark release archives for SMERF.

Reads only the full-resolution undistorted JPEGs (`<capture>/images/*`) and
COLMAP reconstruction (`<capture>/sparse/0/*`) from the upstream Google Research
Zip-NeRF archives (`zipnerf-undistorted/{alameda,berlin,london,nyc}.zip`) via
HTTP range requests (or local ZIP files), strips untriangulated 2D keypoints
from `sparse/0`, verifies all MP-SfM split image IDs in `smerf_manifest.json`,
and writes one deterministic PAX tar archive per capture plus
`smerf_checksums.json`.

Example (from benchmark/reconstruction):
  python -m evaluation.smerf.package_smerf --output_path /tmp/smerf-release
"""

import argparse
import concurrent.futures
import hashlib
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import requests

import pycolmap

from ..tartanair.package_tartanair_v2 import RemoteZip, add_bytes
from ..utils import sha256
from . import (
    CHECKSUMS_PATH,
    MANIFEST_PATH,
    archive_name,
    filter_reconstruction,
    load_manifest,
)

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


def _read_members_from_local_zip(
    zip_path: Path, names: list[str]
) -> dict[str, tuple[bytes, int]]:
    out: dict[str, tuple[bytes, int]] = {}
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for name in names:
            info = zf.getinfo(name)
            out[name] = (zf.read(name), info.CRC)
    return out


def _read_members_from_remote_zip(
    remote_zip: RemoteZip, names: list[str], num_workers: int
) -> dict[str, tuple[bytes, int]]:
    def fetch(name: str) -> tuple[str, bytes, int]:
        data, member = remote_zip.read(name)
        return name, data, member.crc32

    out: dict[str, tuple[bytes, int]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=num_workers
    ) as executor:
        for name, data, crc32 in executor.map(fetch, names):
            out[name] = (data, crc32)
    return out


def _validate_manifest_ids(
    manifest: dict[str, Any],
    capture: str,
    reconstruction: pycolmap.Reconstruction,
) -> None:
    valid_ids = set(reconstruction.images.keys())
    for tier, captures in manifest["splits"].items():
        for split_id, image_ids in captures[capture].items():
            missing = [
                image_id for image_id in image_ids if image_id not in valid_ids
            ]
            if missing:
                raise RuntimeError(
                    f"Manifest split {tier}/{capture}/{split_id} references "
                    f"missing image IDs: {missing}"
                )


def _strip_sparse_model(
    sparse_files: dict[str, bytes],
    manifest: dict[str, Any],
    capture: str,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        for filename, data in sparse_files.items():
            (in_dir / filename).write_bytes(data)

        reconstruction = pycolmap.Reconstruction(str(in_dir))
        _validate_manifest_ids(manifest, capture, reconstruction)

        orig_points2D = sum(
            len(image.points2D) for image in reconstruction.images.values()
        )
        orig_points3D = reconstruction.num_points3D()
        filtered = filter_reconstruction(
            reconstruction, image_ids=None, min_track_length=2
        )
        filtered.write(out_dir)

        kept_points2D = sum(
            len(image.points2D) for image in filtered.images.values()
        )
        stripped_files = {
            path.name: path.read_bytes()
            for path in sorted(out_dir.iterdir())
            if path.is_file()
        }
        image_names = sorted(image.name for image in filtered.images.values())
        camera = next(iter(filtered.cameras.values()))
        stats = {
            "num_images": filtered.num_images(),
            "num_cameras": filtered.num_cameras(),
            "camera_model": camera.model.name,
            "image_size": [int(camera.width), int(camera.height)],
            "orig_num_points2D": orig_points2D,
            "kept_num_points2D": kept_points2D,
            "orig_num_points3D": orig_points3D,
            "kept_num_points3D": filtered.num_points3D(),
            "image_names": image_names,
        }
        return stripped_files, stats


def build_capture_archive(
    output_path: Path,
    manifest: dict[str, Any],
    capture: str,
    license_data: bytes,
    local_zip_dir: Path | None = None,
    overwrite: bool = False,
    num_workers: int = 8,
) -> tuple[str, str]:
    filename = archive_name(manifest, capture)
    target = output_path / filename
    if target.exists() and not overwrite:
        return filename, sha256(target)

    url = f"{manifest['source']['base_url']}/{capture}.zip"
    image_prefix = f"{capture}/images/"
    sparse_prefix = f"{capture}/sparse/0/"

    if local_zip_dir is not None:
        zip_path = local_zip_dir / f"{capture}.zip"
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            all_members = zf.namelist()
        image_members = sorted(
            name
            for name in all_members
            if name.startswith(image_prefix) and not name.endswith("/")
        )
        sparse_members = sorted(
            name
            for name in all_members
            if name.startswith(sparse_prefix) and not name.endswith("/")
        )
        sparse_raw = _read_members_from_local_zip(zip_path, sparse_members)
        images_raw = _read_members_from_local_zip(zip_path, image_members)
    else:
        remote_zip = RemoteZip(url)
        all_members = list(remote_zip.members.keys())
        image_members = sorted(
            name
            for name in all_members
            if name.startswith(image_prefix) and not name.endswith("/")
        )
        sparse_members = sorted(
            name
            for name in all_members
            if name.startswith(sparse_prefix) and not name.endswith("/")
        )
        sparse_raw = _read_members_from_remote_zip(
            remote_zip, sparse_members, num_workers
        )
        images_raw = _read_members_from_remote_zip(
            remote_zip, image_members, num_workers
        )

    sparse_files = {
        name.removeprefix(sparse_prefix): data
        for name, (data, _) in sparse_raw.items()
    }
    stripped_sparse, stats = _strip_sparse_model(
        sparse_files, manifest, capture
    )

    image_names_on_disk = {
        name.removeprefix(image_prefix) for name in image_members
    }
    expected_image_names = set(stats.pop("image_names"))
    missing_images = sorted(expected_image_names - image_names_on_disk)
    if missing_images:
        raise RuntimeError(
            f"Capture {capture} missing images referenced in sparse/0: "
            f"{missing_images[:10]}"
        )
    extra_images = sorted(image_names_on_disk - expected_image_names)
    if extra_images:
        pycolmap.logging.warning(
            f"Capture {capture}: skipping {len(extra_images)} image(s) not in "
            "sparse/0"
        )

    kept_image_members = [
        f"{image_prefix}{name}" for name in sorted(expected_image_names)
    ]
    metadata = {
        "manifest_version": manifest["version"],
        "capture": capture,
        "source_url": url,
        "source_sparse_crc32": {
            name.removeprefix(sparse_prefix): f"{crc32:08x}"
            for name, (_, crc32) in sorted(sparse_raw.items())
        },
        **stats,
    }

    temporary = target.with_suffix(target.suffix + ".part")
    root = Path(__file__).parent
    with tarfile.open(temporary, "w", format=tarfile.PAX_FORMAT) as archive:
        add_bytes(archive, "SMERF_LICENSE", license_data)
        add_bytes(archive, "SMERF_README.md", (root / "README.md").read_bytes())
        add_bytes(archive, MANIFEST_PATH.name, MANIFEST_PATH.read_bytes())
        for member_name in kept_image_members:
            data, _ = images_raw[member_name]
            add_bytes(archive, member_name, data)
        for sparse_name, data in sorted(stripped_sparse.items()):
            add_bytes(archive, f"{sparse_prefix}{sparse_name}", data)
        add_bytes(
            archive,
            f"{capture}/scene.json",
            (json.dumps(metadata, indent=2) + "\n").encode(),
        )

    if temporary.stat().st_size >= MAX_ASSET_BYTES:
        temporary.unlink()
        raise RuntimeError(f"Release asset exceeds 2 GiB: {target}")
    temporary.replace(target)
    return filename, sha256(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--captures",
        nargs="+",
        default=[],
        help="Subset of captures to package; empty packages all.",
    )
    parser.add_argument(
        "--local_zip_dir",
        type=Path,
        default=None,
        help=(
            "Optional directory containing pre-downloaded <capture>.zip files."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--update_repo_checksums",
        action="store_true",
        help="Also write checksums to smerf_checksums.json in the repository.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest()
    all_captures = manifest["source"]["captures"]
    captures = args.captures or all_captures
    unknown = [c for c in captures if c not in all_captures]
    if unknown:
        raise ValueError(
            f"Unknown capture(s): {unknown}. Valid captures: {all_captures}"
        )

    args.output_path.mkdir(parents=True, exist_ok=True)
    license_data = download_cc_by_4_license()

    checksum_path = args.output_path / CHECKSUMS_PATH.name
    checksums: dict[str, str] = (
        json.loads(checksum_path.read_text()) if checksum_path.exists() else {}
    )
    for capture in captures:
        print(f"Packaging SMERF capture: {capture}")
        filename, digest = build_capture_archive(
            output_path=args.output_path,
            manifest=manifest,
            capture=capture,
            license_data=license_data,
            local_zip_dir=args.local_zip_dir,
            overwrite=args.overwrite,
            num_workers=args.num_workers,
        )
        checksums[filename] = digest
        size_mb = (args.output_path / filename).stat().st_size / 1e6
        print(f"  {filename}: {size_mb:.1f} MB, sha256={digest}")

    ordered_text = json.dumps(dict(sorted(checksums.items())), indent=2) + "\n"
    checksum_path.write_text(ordered_text)
    print(f"Wrote {checksum_path}")
    if args.update_repo_checksums:
        CHECKSUMS_PATH.write_text(ordered_text)
        print(f"Updated {CHECKSUMS_PATH}")


if __name__ == "__main__":
    main()
