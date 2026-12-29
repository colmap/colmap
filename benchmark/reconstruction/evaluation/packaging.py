# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for building deterministic benchmark release archives."""

import dataclasses
import hashlib
import io
import struct
import tarfile
import time
import zlib

import requests

MAX_ASSET_BYTES = 2 * 1024**3

CC_BY_4_0_LICENSE_URL = (
    "https://creativecommons.org/licenses/by/4.0/legalcode.txt"
)
CC_BY_4_0_LICENSE_SHA256 = (
    "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
)


@dataclasses.dataclass(frozen=True)
class ZipMember:
    name: str
    method: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_offset: int


class RemoteZip:
    """Read selected members of a remote ZIP using HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.session = requests.Session()
        self.members = self._read_central_directory()

    def _range(self, byte_range: str) -> tuple[bytes, requests.Response]:
        for attempt in range(5):
            try:
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={byte_range}"},
                    timeout=180,
                )
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(
                        f"Server ignored byte range for {self.url}"
                    )
                return response.content, response
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _zip64_values(
        extra: bytes, uncompressed: int, compressed: int, offset: int
    ) -> tuple[int, int, int]:
        position = 0
        while position + 4 <= len(extra):
            tag, size = struct.unpack_from("<HH", extra, position)
            value = extra[position + 4 : position + 4 + size]
            position += 4 + size
            if tag != 1:
                continue
            value_position = 0
            values = []
            for old_value in (uncompressed, compressed, offset):
                if old_value == 0xFFFFFFFF:
                    values.append(
                        struct.unpack_from("<Q", value, value_position)[0]
                    )
                    value_position += 8
                else:
                    values.append(old_value)
            return tuple(values)
        return uncompressed, compressed, offset

    def _read_central_directory(self) -> dict[str, ZipMember]:
        tail, response = self._range("-262144")
        total_size = int(response.headers["Content-Range"].split("/")[-1])
        eocd_offset = tail.rfind(b"PK\x05\x06")
        if eocd_offset < 0 or eocd_offset + 22 > len(tail):
            raise RuntimeError(f"Cannot locate ZIP directory for {self.url}")
        eocd = struct.unpack_from("<4s4H2LH", tail, eocd_offset)
        num_entries, directory_size, directory_offset = eocd[4:7]
        if (
            num_entries == 0xFFFF
            or directory_size == 0xFFFFFFFF
            or directory_offset == 0xFFFFFFFF
        ):
            locator_offset = tail.rfind(
                b"PK\x06\x07", max(0, eocd_offset - 64), eocd_offset
            )
            if locator_offset < 0:
                raise RuntimeError(f"Cannot locate ZIP64 directory: {self.url}")
            zip64_offset = struct.unpack_from("<4sLQL", tail, locator_offset)[2]
            zip64, _ = self._range(f"{zip64_offset}-{zip64_offset + 55}")
            values = struct.unpack_from("<4sQ2H2L4Q", zip64)
            num_entries, directory_size, directory_offset = values[7:10]
        if directory_offset + directory_size > total_size:
            raise RuntimeError(f"Invalid ZIP directory bounds: {self.url}")

        directory, _ = self._range(
            f"{directory_offset}-{directory_offset + directory_size - 1}"
        )
        members = {}
        position = 0
        while (
            position + 46 <= len(directory)
            and directory[position : position + 4] == b"PK\x01\x02"
        ):
            values = struct.unpack_from("<4s6H3L5H2L", directory, position)
            method = values[4]
            crc32 = values[7]
            compressed = values[8]
            uncompressed = values[9]
            name_size, extra_size, comment_size = values[10:13]
            local_offset = values[16]
            name_start = position + 46
            name = directory[name_start : name_start + name_size].decode()
            extra = directory[
                name_start + name_size : name_start + name_size + extra_size
            ]
            uncompressed, compressed, local_offset = self._zip64_values(
                extra, uncompressed, compressed, local_offset
            )
            members[name] = ZipMember(
                name=name,
                method=method,
                crc32=crc32,
                compressed_size=compressed,
                uncompressed_size=uncompressed,
                local_offset=local_offset,
            )
            position += 46 + name_size + extra_size + comment_size
        if len(members) != num_entries:
            raise RuntimeError(
                f"Expected {num_entries} ZIP members, parsed {len(members)}"
            )
        return members

    def read(self, name: str) -> tuple[bytes, ZipMember]:
        member = self.members[name]
        header, _ = self._range(
            f"{member.local_offset}-{member.local_offset + 29}"
        )
        values = struct.unpack_from("<4s5H3L2H", header)
        name_size, extra_size = values[9:11]
        data_offset = member.local_offset + 30 + name_size + extra_size
        compressed, _ = self._range(
            f"{data_offset}-{data_offset + member.compressed_size - 1}"
        )
        if member.method == 0:
            data = compressed
        elif member.method == 8:
            data = zlib.decompress(compressed, -15)
        else:
            raise RuntimeError(f"Unsupported ZIP method {member.method}")
        if len(data) != member.uncompressed_size:
            raise RuntimeError(f"Invalid size for ZIP member {name}")
        if zlib.crc32(data) != member.crc32:
            raise RuntimeError(f"Invalid CRC for ZIP member {name}")
        return data, member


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
