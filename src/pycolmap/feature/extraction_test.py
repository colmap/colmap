# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import pytest

import pycolmap


def test_normalization_enum() -> None:
    assert pycolmap.Normalization.L1_ROOT is not None
    assert pycolmap.Normalization.L2 is not None


def test_sift_extraction_options_default_init() -> None:
    options = pycolmap.SiftExtractionOptions()
    assert options is not None


def test_sift_extraction_options_num_octaves_readwrite() -> None:
    options = pycolmap.SiftExtractionOptions()
    original = options.num_octaves
    assert isinstance(original, int)
    options.num_octaves = 5
    assert options.num_octaves == 5


def test_sift_extraction_options_max_num_features_readwrite() -> None:
    options = pycolmap.SiftExtractionOptions()
    assert isinstance(options.max_num_features, int)
    options.max_num_features = 4096
    assert options.max_num_features == 4096


def test_sift_extraction_options_peak_threshold_readwrite() -> None:
    options = pycolmap.SiftExtractionOptions()
    assert isinstance(options.peak_threshold, float)
    options.peak_threshold = 0.01
    assert abs(options.peak_threshold - 0.01) < 1e-6


def test_sift_extraction_options_check() -> None:
    options = pycolmap.SiftExtractionOptions()
    result = options.check()
    assert isinstance(result, bool)
    assert result is True


def test_feature_extraction_options_default_init() -> None:
    options = pycolmap.FeatureExtractionOptions()
    assert options is not None


def test_feature_extraction_options_type_readwrite() -> None:
    options = pycolmap.FeatureExtractionOptions()
    options.type = pycolmap.FeatureExtractorType.SIFT
    assert options.type == pycolmap.FeatureExtractorType.SIFT


def test_feature_extraction_options_max_image_size_readwrite() -> None:
    options = pycolmap.FeatureExtractionOptions()
    options.max_image_size = 2048
    assert options.max_image_size == 2048


def test_feature_extraction_options_num_threads_readwrite() -> None:
    options = pycolmap.FeatureExtractionOptions()
    options.num_threads = 4
    assert options.num_threads == 4


def test_feature_extraction_options_use_gpu_readwrite() -> None:
    options = pycolmap.FeatureExtractionOptions()
    options.use_gpu = False
    assert options.use_gpu is False


def test_feature_extraction_options_sift_property() -> None:
    options = pycolmap.FeatureExtractionOptions()
    sift = options.sift
    assert isinstance(sift, pycolmap.SiftExtractionOptions)


def test_feature_extraction_options_requires_rgb() -> None:
    options = pycolmap.FeatureExtractionOptions()
    result = options.requires_rgb()
    assert isinstance(result, bool)


def test_feature_extraction_options_requires_opengl() -> None:
    options = pycolmap.FeatureExtractionOptions()
    result = options.requires_opengl()
    assert isinstance(result, bool)


def test_feature_extraction_options_eff_max_image_size() -> None:
    options = pycolmap.FeatureExtractionOptions()
    result = options.eff_max_image_size()
    assert isinstance(result, int)
    assert result > 0


def test_feature_extraction_options_check() -> None:
    options = pycolmap.FeatureExtractionOptions()
    result = options.check()
    assert isinstance(result, bool)
    assert result is True


def test_feature_extractor_create() -> None:
    extractor = pycolmap.FeatureExtractor.create(device=pycolmap.Device.cpu)
    assert extractor is not None


def test_feature_extractor_is_supported_and_options(tmp_path: Path) -> None:
    assert not pycolmap.FeatureExtractor.is_supported(
        pycolmap.FeatureExtractorType.UNDEFINED
    )
    assert pycolmap.FeatureExtractor.is_supported(
        pycolmap.FeatureExtractorType.SIFT
    )
    options = pycolmap.FeatureExtractionOptions()
    options.use_gpu = False
    assert isinstance(options.aliked, pycolmap.AlikedExtractionOptions)
    assert isinstance(options.loma, pycolmap.LomaExtractionOptions)
    for extractor_type in (
        pycolmap.FeatureExtractorType.SIFT,
        pycolmap.FeatureExtractorType.ALIKED_N16ROT,
        pycolmap.FeatureExtractorType.ALIKED_N32,
        pycolmap.FeatureExtractorType.LOMA_B,
        pycolmap.FeatureExtractorType.LOMA_B128,
    ):
        options.type = extractor_type
        supported = pycolmap.FeatureExtractor.is_supported(extractor_type)
        assert isinstance(supported, bool)
        assert options.check() is supported
        if not supported:
            with pytest.raises(RuntimeError):
                pycolmap.FeatureExtractor.create(options, pycolmap.Device.cpu)
            with pytest.raises(ValueError):
                pycolmap.extract_features(
                    tmp_path / "database.db",
                    tmp_path,
                    extraction_options=options,
                    device=pycolmap.Device.cpu,
                )
