# SPDX-License-Identifier: BSD-3-Clause

import importlib.machinery
import importlib.metadata
from pathlib import Path
from typing import Any

import pytest

import pycolmap


def test_version_is_str() -> None:
    assert isinstance(pycolmap.__version__, str)
    assert len(pycolmap.__version__) > 0


def test_ceres_version_is_str() -> None:
    assert isinstance(pycolmap.__ceres_version__, str)
    assert len(pycolmap.__ceres_version__) > 0


def test_has_cuda_is_bool() -> None:
    assert isinstance(pycolmap.has_cuda, bool)


def test_colmap_version_is_str() -> None:
    assert isinstance(pycolmap.COLMAP_version, str)
    assert len(pycolmap.COLMAP_version) > 0


def test_colmap_build_is_str() -> None:
    assert isinstance(pycolmap.COLMAP_build, str)
    assert len(pycolmap.COLMAP_build) > 0


def test_device_enum() -> None:
    assert pycolmap.Device.auto is not None
    assert pycolmap.Device.cpu is not None
    assert pycolmap.Device.cuda is not None


def test_device_enum_str_and_repr() -> None:
    assert str(pycolmap.Device.auto) == "auto"
    assert repr(pycolmap.Device.auto) == "Device.auto"
    # str() round-trips through the string constructor.
    assert pycolmap.Device(str(pycolmap.Device.cuda)) == pycolmap.Device.cuda


def test_set_random_seed() -> None:
    pycolmap.set_random_seed(42)


@pytest.mark.parametrize(
    ("installed_dist", "expected_libs"),
    [
        (
            "pycolmap-cuda13",
            [
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libnvrtc.so.13",
                "libcurand.so.10",
                "libcufft.so.12",
                "libcudart.so.13",
                "libcudnn.so.9",
                "libonnxruntime.so.1.32.0",
            ],
        ),
        (
            "pycolmap-cuda12",
            [
                "libcudart.so.12",
                "libcurand.so.10",
            ],
        ),
        (None, []),
    ],
)
def test_preload_runtime_deps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    installed_dist: str | None,
    expected_libs: list[str],
) -> None:
    layout = {
        "nvidia.cu13": (
            "lib",
            [
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libnvrtc.so.13",
                "libcurand.so.10",
                "libcufft.so.12",
                "libcudart.so.13",
            ],
        ),
        "nvidia.cudnn": ("lib", ["libcudnn.so.9"]),
        "nvidia.cuda_runtime": ("lib", ["libcudart.so.12"]),
        "nvidia.curand": ("lib", ["libcurand.so.10"]),
        "onnxruntime": ("capi", ["libonnxruntime.so.1.32.0"]),
    }
    pkg_dirs: dict[str, Path] = {}
    for mod, (subdir, filenames) in layout.items():
        pkg_dir = tmp_path / mod.replace(".", "/")
        (pkg_dir / subdir).mkdir(parents=True)
        for name in filenames:
            (pkg_dir / subdir / name).write_bytes(b"")
        pkg_dirs[mod] = pkg_dir

    def fake_find_spec(name: str) -> importlib.machinery.ModuleSpec | None:
        if name not in pkg_dirs:
            return None
        spec = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        spec.submodule_search_locations = [str(pkg_dirs[name])]
        return spec

    def fake_distribution(name: str) -> Any:
        if name == installed_dist:
            return object()
        raise importlib.metadata.PackageNotFoundError(name)

    loaded: list[str] = []
    monkeypatch.setattr(pycolmap.platform, "system", lambda: "Linux")
    monkeypatch.setattr(pycolmap.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(
        pycolmap.importlib.metadata, "distribution", fake_distribution
    )
    monkeypatch.setattr(
        pycolmap.ctypes, "CDLL", lambda path: loaded.append(Path(path).name)
    )

    pycolmap._preload_runtime_deps()
    assert loaded == expected_libs


def test_preload_runtime_deps_noop_non_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_cdll(path: str) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(pycolmap.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(pycolmap.ctypes, "CDLL", fail_cdll)
    pycolmap._preload_runtime_deps()
    assert not called
