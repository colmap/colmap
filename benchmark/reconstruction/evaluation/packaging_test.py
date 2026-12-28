# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared benchmark release packaging helpers."""

import hashlib
import io
import tarfile

import pytest

from . import packaging


class _FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        pass


def test_download_cc_by_4_license(monkeypatch: pytest.MonkeyPatch) -> None:
    license_data = b"license text"
    monkeypatch.setattr(
        packaging,
        "CC_BY_4_0_LICENSE_SHA256",
        hashlib.sha256(license_data).hexdigest(),
    )
    monkeypatch.setattr(
        packaging.requests,
        "get",
        lambda *args, **kwargs: _FakeResponse(license_data),
    )
    assert packaging.download_cc_by_4_license() == license_data


def test_download_cc_by_4_license_rejects_unexpected_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        packaging.requests,
        "get",
        lambda *args, **kwargs: _FakeResponse(b"unexpected"),
    )
    with pytest.raises(RuntimeError, match="Unexpected CC BY 4.0 license"):
        packaging.download_cc_by_4_license()


def test_add_bytes_writes_deterministic_metadata() -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        packaging.add_bytes(tar, "dir/file.txt", b"hello")
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r") as tar:
        member = tar.getmember("dir/file.txt")
        assert member.mode == 0o644
        assert member.mtime == 0
        assert member.uid == 0
        assert member.gid == 0
        extracted = tar.extractfile(member)
        assert extracted is not None
        assert extracted.read() == b"hello"
