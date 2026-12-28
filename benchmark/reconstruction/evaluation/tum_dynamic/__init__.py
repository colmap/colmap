# SPDX-License-Identifier: BSD-3-Clause

"""TUM RGB-D Dynamic Objects dataset for COLMAP reconstruction benchmarking."""

from pathlib import Path
from typing import Any

from ..tum_format import _DatasetTUMFormat
from ..tum_format import load_manifest as _load_manifest

MANIFEST_PATH = Path(__file__).with_name("tum_dynamic_manifest.json")
CHECKSUMS_PATH = Path(__file__).with_name("tum_dynamic_checksums.json")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return _load_manifest(path)


def archive_name(manifest: dict[str, Any], scene: str) -> str:
    prefix = manifest["release"]["archive_prefix"]
    return f"{prefix}-{scene}.tar"


class DatasetTUMDynamic(_DatasetTUMFormat):
    """TUM RGB-D Freiburg 3 Dynamic Objects sequences (CC BY 4.0)."""

    dataset_name = "tum-dynamic"
    manifest_path = MANIFEST_PATH

    @property
    def position_accuracy_gt(self) -> float:
        # Sturm et al. (IROS 2012, Sec. VI-C) reports <10 mm absolute MoCap
        # accuracy across the capture volume (measured on fr1/fr2, indicative
        # for fr3).
        return 0.01

    @property
    def rotation_accuracy_gt(self) -> float:
        # Sturm et al. (IROS 2012, Sec. VI-C) reports <0.5 deg MoCap
        # orientation error (0.34-0.49 deg on fr1/fr2; empirically 0.24-0.69
        # deg pairwise median dR against COLMAP on clean fr3 scenes).
        return 0.5
