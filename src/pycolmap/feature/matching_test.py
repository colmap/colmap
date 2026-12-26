# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import pytest

import pycolmap


def test_feature_matcher_type_enum() -> None:
    assert pycolmap.FeatureMatcherType.UNDEFINED is not None
    assert pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE is not None


def test_sift_matching_options_default_init() -> None:
    options = pycolmap.SiftMatchingOptions()
    assert options is not None


def test_sift_matching_options_check() -> None:
    options = pycolmap.SiftMatchingOptions()
    result = options.check()
    assert isinstance(result, bool)
    assert result is True


def test_feature_matching_options_default_init() -> None:
    options = pycolmap.FeatureMatchingOptions()
    assert options is not None


def test_feature_matching_options_type_readwrite() -> None:
    options = pycolmap.FeatureMatchingOptions()
    options.type = pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE
    assert options.type == pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE


def test_feature_matching_options_num_threads_readwrite() -> None:
    options = pycolmap.FeatureMatchingOptions()
    options.num_threads = 4
    assert options.num_threads == 4


def test_feature_matching_options_use_gpu_readwrite() -> None:
    options = pycolmap.FeatureMatchingOptions()
    options.use_gpu = False
    assert options.use_gpu is False


def test_feature_matching_options_max_num_matches_readwrite() -> None:
    options = pycolmap.FeatureMatchingOptions()
    options.max_num_matches = 16384
    assert options.max_num_matches == 16384


def test_feature_matching_options_guided_matching_readwrite() -> None:
    options = pycolmap.FeatureMatchingOptions()
    options.guided_matching = True
    assert options.guided_matching is True
    options.guided_matching = False
    assert options.guided_matching is False


def test_feature_matching_options_skip_geometric_verification_readwrite() -> (
    None
):
    options = pycolmap.FeatureMatchingOptions()
    options.skip_geometric_verification = True
    assert options.skip_geometric_verification is True
    options.skip_geometric_verification = False
    assert options.skip_geometric_verification is False


def test_feature_matching_options_check() -> None:
    options = pycolmap.FeatureMatchingOptions()
    result = options.check()
    assert isinstance(result, bool)
    assert result is True


def test_feature_matcher_create() -> None:
    matcher = pycolmap.FeatureMatcher.create(device=pycolmap.Device.cpu)
    assert matcher is not None


def test_feature_matcher_is_supported_and_options(tmp_path: Path) -> None:
    assert not pycolmap.FeatureMatcher.is_supported(
        pycolmap.FeatureMatcherType.UNDEFINED
    )
    assert pycolmap.FeatureMatcher.is_supported(
        pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE
    )
    options = pycolmap.FeatureMatchingOptions()
    options.use_gpu = False
    assert isinstance(
        options.sift.lightglue, pycolmap.LightGlueONNXMatchingOptions
    )
    assert isinstance(options.aliked, pycolmap.AlikedMatchingOptions)
    assert isinstance(options.loma, pycolmap.LomaMatchingOptions)
    assert isinstance(options.flexglue, pycolmap.FlexGlueMatchingOptions)
    for matcher_type in (
        pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE,
        pycolmap.FeatureMatcherType.SIFT_LIGHTGLUE,
        pycolmap.FeatureMatcherType.ALIKED_BRUTEFORCE,
        pycolmap.FeatureMatcherType.ALIKED_LIGHTGLUE,
        pycolmap.FeatureMatcherType.LOMA_BRUTEFORCE,
        pycolmap.FeatureMatcherType.LOMA_B,
        pycolmap.FeatureMatcherType.LOMA_B128,
        pycolmap.FeatureMatcherType.LOMA_R,
        pycolmap.FeatureMatcherType.LOMA_L,
        pycolmap.FeatureMatcherType.LOMA_G,
    ):
        options.type = matcher_type
        supported = pycolmap.FeatureMatcher.is_supported(matcher_type)
        assert isinstance(supported, bool)
        assert options.check() is supported
        if not supported:
            with pytest.raises(RuntimeError):
                pycolmap.FeatureMatcher.create(options, pycolmap.Device.cpu)
    options.type = pycolmap.FeatureMatcherType.FLEXGLUE
    options.flexglue.image_path = str(tmp_path)
    flexglue_supported = pycolmap.FeatureMatcher.is_supported(
        pycolmap.FeatureMatcherType.FLEXGLUE
    )
    assert options.check() is flexglue_supported
    if not flexglue_supported:
        with pytest.raises(RuntimeError):
            pycolmap.FeatureMatcher.create(options, pycolmap.Device.cpu)
