# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import ctypes
import importlib.metadata
import importlib.util
import platform
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

from .utils import import_module_symbols


def _find_package_dirs(module_name: str) -> list[Path]:
    """Resolve package directories without importing the module."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return []
    if spec is None or not spec.submodule_search_locations:
        return []
    return [Path(p) for p in spec.submodule_search_locations]


def _preload_lib(module_name: str, subdir: str, lib_glob: str) -> None:
    """Preload the first library matching lib_glob under module/subdir."""
    for pkg_dir in _find_package_dirs(module_name):
        if lib_path := next((pkg_dir / subdir).glob(lib_glob), None):
            with contextlib.suppress(OSError):
                ctypes.CDLL(str(lib_path))
            return


def _is_distribution_installed(name: str) -> bool:
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _preload_cuda12_deps() -> None:
    for module_name, lib_glob in (
        ("nvidia.cuda_runtime", "libcudart.so.*[0-9]"),
        ("nvidia.curand", "libcurand.so.*[0-9]"),
    ):
        _preload_lib(module_name, "lib", lib_glob)


def _preload_cuda13_deps() -> None:
    # cublas depends on cublasLt, so cublasLt must be loaded first.
    for module_name, lib_glob in (
        ("nvidia.cu13", "libcublasLt.so.13"),
        ("nvidia.cu13", "libcublas.so.13"),
        ("nvidia.cu13", "libnvrtc.so.13"),
        ("nvidia.cu13", "libcurand.so.10"),
        ("nvidia.cu13", "libcufft.so.12"),
        ("nvidia.cu13", "libcudart.so.13"),
        ("nvidia.cudnn", "libcudnn.so.9"),
    ):
        _preload_lib(module_name, "lib", lib_glob)


def _preload_onnx_deps() -> None:
    _preload_lib("onnxruntime", "capi", "libonnxruntime.so.*[0-9]")


def _preload_runtime_deps() -> None:
    """Preload CUDA and ONNX Runtime deps from pip packages on Linux."""
    if platform.system() != "Linux":
        return
    if _is_distribution_installed("pycolmap-cuda13"):
        _preload_cuda13_deps()
        _preload_onnx_deps()
    elif _is_distribution_installed("pycolmap-cuda12"):
        _preload_cuda12_deps()


_preload_runtime_deps()

try:
    from . import _core
except ImportError as e:
    raise RuntimeError(
        textwrap.dedent("""
        Cannot import the C++ backend pycolmap._core.
        Make sure that you successfully install the package with
          $ python -m pip install pycolmap/
        """)
    ) from e

# Type checkers cannot deal with dynamic manipulation of globals.
# Instead, we use the same workaround as PyTorch.
if TYPE_CHECKING:
    from ._core import *  # noqa F403

__all__ = import_module_symbols(
    globals(), _core, exclude={"cost_functions", "inertial", "pyceres"}
)
__all__.extend(["__version__", "__ceres_version__"])

__version__ = _core.__version__
__ceres_version__ = _core.__ceres_version__
