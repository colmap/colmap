# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for building deterministic benchmark release archives."""

import hashlib
import io
import tarfile

import requests

MAX_ASSET_BYTES = 2 * 1024**3

CC_BY_4_0_LICENSE_URL = (
    "https://creativecommons.org/licenses/by/4.0/legalcode.txt"
)
CC_BY_4_0_LICENSE_SHA256 = (
    "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
)


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    """Add deterministic regular-file bytes to a PAX/USTAR tar archive."""
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    archive.addfile(info, io.BytesIO(data))


def download_cc_by_4_license() -> bytes:
    """Download the CC BY 4.0 legalcode text and verify its pinned SHA-256."""
    response = requests.get(CC_BY_4_0_LICENSE_URL, timeout=60)
    response.raise_for_status()
    license_data = response.content
    digest = hashlib.sha256(license_data).hexdigest()
    if digest != CC_BY_4_0_LICENSE_SHA256:
        raise RuntimeError(f"Unexpected CC BY 4.0 license SHA-256: {digest}")
    return license_data
