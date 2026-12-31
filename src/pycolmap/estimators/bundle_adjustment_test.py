# SPDX-License-Identifier: BSD-3-Clause

import gc
import weakref

import numpy as np
import pytest

import pycolmap


def test_bundle_adjustment_termination_type_enum() -> None:
    assert {
        k: int(v)
        for k, v in pycolmap.BundleAdjustmentTerminationType.__members__.items()
    } == {
        "CONVERGENCE": 0,
        "NO_CONVERGENCE": 1,
        "FAILURE": 2,
        "USER_SUCCESS": 3,
        "USER_FAILURE": 4,
    }


def test_bundle_adjustment_backend_enum() -> None:
    assert {
        k: int(v)
        for k, v in pycolmap.BundleAdjustmentBackend.__members__.items()
    } == {
        "CERES": 0,
        "CASPAR": 1,
        "ARAEL": 2,
    }
    assert (
        pycolmap.BundleAdjustmentBackend("CASPAR")
        == pycolmap.BundleAdjustmentBackend.CASPAR
    )


def test_loss_function_type_enum() -> None:
    assert {
        k: int(v) for k, v in pycolmap.LossFunctionType.__members__.items()
    } == {
        "TRIVIAL": 0,
        "SOFT_L1": 1,
        "CAUCHY": 2,
        "HUBER": 3,
        "GEMAN_MCCLURE": 4,
    }


def test_bundle_adjustment_summary_default_init() -> None:
    summary = pycolmap.BundleAdjustmentSummary()
    assert summary is not None


def test_bundle_adjustment_summary_num_residuals_readwrite() -> None:
    summary = pycolmap.BundleAdjustmentSummary()
    summary.num_residuals = 100
    assert summary.num_residuals == 100


def test_bundle_adjustment_summary_termination_type_readwrite() -> None:
    summary = pycolmap.BundleAdjustmentSummary()
    summary.termination_type = (
        pycolmap.BundleAdjustmentTerminationType.CONVERGENCE
    )
    assert (
        summary.termination_type
        == pycolmap.BundleAdjustmentTerminationType.CONVERGENCE
    )


def test_bundle_adjustment_summary_is_solution_usable() -> None:
    summary = pycolmap.BundleAdjustmentSummary()
    result = summary.is_solution_usable()
    assert isinstance(result, bool)


def test_bundle_adjustment_summary_brief_report() -> None:
    summary = pycolmap.BundleAdjustmentSummary()
    report = summary.brief_report()
    assert isinstance(report, str)


def test_ceres_bundle_adjustment_summary_default_init() -> None:
    summary = pycolmap.CeresBundleAdjustmentSummary()
    assert summary is not None


def test_ceres_bundle_adjustment_summary_inherits() -> None:
    summary = pycolmap.CeresBundleAdjustmentSummary()
    assert isinstance(summary, pycolmap.BundleAdjustmentSummary)


def test_bundle_adjustment_config_default_init() -> None:
    config = pycolmap.BundleAdjustmentConfig()
    assert config is not None


def test_bundle_adjustment_config_images_property() -> None:
    config = pycolmap.BundleAdjustmentConfig()
    images = config.images
    assert len(images) == 0


def test_ceres_ba_options_default_init() -> None:
    options = pycolmap.CeresBundleAdjustmentOptions()
    assert options is not None


def test_ceres_ba_options_check() -> None:
    options = pycolmap.CeresBundleAdjustmentOptions()
    result = options.check()
    assert isinstance(result, bool)


def test_caspar_ba_options_default_init() -> None:
    options = pycolmap.CasparBundleAdjustmentOptions()
    assert options is not None


def test_caspar_ba_options_readwrite() -> None:
    options = pycolmap.CasparBundleAdjustmentOptions()
    options.solver_iter_max = 17
    options.pcg_iter_max = 11
    options.diag_init = 2.0
    options.gpu_index = "0"
    assert options.solver_iter_max == 17
    assert options.pcg_iter_max == 11
    assert options.diag_init == 2.0
    assert options.gpu_index == "0"


def test_ba_options_default_init() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    assert options is not None


def test_ba_options_refine_focal_length_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    original = options.refine_focal_length
    assert isinstance(original, bool)
    options.refine_focal_length = not original
    assert options.refine_focal_length == (not original)


def test_ba_options_refine_principal_point_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    original = options.refine_principal_point
    assert isinstance(original, bool)
    options.refine_principal_point = not original
    assert options.refine_principal_point == (not original)


def test_ba_options_refine_extra_params_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    original = options.refine_extra_params
    assert isinstance(original, bool)
    options.refine_extra_params = not original
    assert options.refine_extra_params == (not original)


def test_ba_options_refine_points3d_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    original = options.refine_points3D
    assert isinstance(original, bool)
    options.refine_points3D = not original
    assert options.refine_points3D == (not original)


def test_ba_options_min_track_length_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    assert isinstance(options.min_track_length, int)
    options.min_track_length = 5
    assert options.min_track_length == 5


def test_ba_options_print_summary_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    original = options.print_summary
    assert isinstance(original, bool)
    options.print_summary = not original
    assert options.print_summary == (not original)


def test_ba_options_backend_readwrite() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    options.backend = pycolmap.BundleAdjustmentBackend.CERES
    assert options.backend == pycolmap.BundleAdjustmentBackend.CERES
    options.backend = pycolmap.BundleAdjustmentBackend.CASPAR
    assert options.backend == pycolmap.BundleAdjustmentBackend.CASPAR
    options.backend = pycolmap.BundleAdjustmentBackend.ARAEL
    assert options.backend == pycolmap.BundleAdjustmentBackend.ARAEL


def test_ba_options_ceres_property() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    ceres = options.ceres
    assert isinstance(ceres, pycolmap.CeresBundleAdjustmentOptions)


def test_ba_options_caspar_property() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    caspar = options.caspar
    assert isinstance(caspar, pycolmap.CasparBundleAdjustmentOptions)


def test_ba_options_arael_property() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    assert isinstance(options.arael, pycolmap.AraelBundleAdjustmentOptions)


def test_arael_ba_options_readwrite() -> None:
    options = pycolmap.AraelBundleAdjustmentOptions()
    assert options.check()
    options.max_num_iterations = 25
    assert options.max_num_iterations == 25
    options.gpu = pycolmap.AraelGpu("AUTO")
    assert options.gpu == pycolmap.AraelGpu.AUTO
    options.precision = pycolmap.AraelPrecision("F64")
    assert options.precision == pycolmap.AraelPrecision.F64
    for name, value in {
        "preset": pycolmap.AraelBundleAdjustmentPreset("CONSERVATIVE"),
        "driver": pycolmap.AraelDriver("PRESET"),
        "initial_lambda": 1e-3,
        "lambda_floor": 1e-7,
        "min_diagonal": 1e-5,
        "rel_precision": 1e-4,
        "patience": 2,
        "schur_policy": pycolmap.AraelSchurPolicy("AUTO"),
        "schur_grouping": pycolmap.AraelSchurGrouping("OFF"),
        "schur_solve": pycolmap.AraelSchurSolve("ITERATIVE_IMPLICIT"),
        "min_num_images_iterative_cpu": 10,
        "min_num_images_iterative_gpu": 20,
        "cg_tol": 1e-2,
        "max_cg_iterations": 30,
        "ordering": pycolmap.AraelOrdering("NESTED_DISSECTION"),
        "mixed_precision": True,
    }.items():
        assert getattr(options, name) != value
        setattr(options, name, value)
        assert getattr(options, name) == value
    assert options.check()
    assert options.gpu_index == -1
    options.gpu_index = -2
    assert not options.check()


def test_is_arael_available() -> None:
    assert isinstance(pycolmap.is_arael_available(), bool)
    assert isinstance(pycolmap.is_arael_f32_available(), bool)


def test_arael_bundle_adjuster(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    options = pycolmap.BundleAdjustmentOptions()
    options.backend = pycolmap.BundleAdjustmentBackend.ARAEL
    options.print_summary = False
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in synthetic_reconstruction.reg_image_ids():
        config.add_image(image_id)
    if not pycolmap.is_arael_available():
        with pytest.raises(ValueError, match="ARAEL_ENABLED"):
            pycolmap.create_default_bundle_adjuster(
                options, config, synthetic_reconstruction
            )
        return
    summary = pycolmap.create_default_bundle_adjuster(
        options, config, synthetic_reconstruction
    ).solve()
    assert isinstance(summary, pycolmap.AraelBundleAdjustmentSummary)
    assert summary.is_solution_usable()
    assert summary.num_residuals > 0


def test_ba_options_check() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    result = options.check()
    assert isinstance(result, bool)


def test_ba_options_prior_fields() -> None:
    options = pycolmap.BundleAdjustmentOptions()
    assert isinstance(
        options.pose_prior, pycolmap.BundleAdjustmentPosePriorOptions
    )
    assert not options.pose_prior.use_position
    assert not options.pose_prior.overwrite_position_covariance
    np.testing.assert_allclose(
        options.pose_prior.position_stddev, [1.0, 1.0, 1.0]
    )

    options.pose_prior.use_position = True
    options.pose_prior.overwrite_position_covariance = True
    options.pose_prior.position_stddev = np.array([2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        options.pose_prior.position_stddev, [2.0, 3.0, 4.0]
    )
    assert options.pose_prior.check()
    assert options.check()

    assert (
        options.ceres.prior_position_loss_function_type
        == pycolmap.LossFunctionType.TRIVIAL
    )
    options.ceres.prior_position_loss_function_type = (
        pycolmap.LossFunctionType.CAUCHY
    )
    options.ceres.prior_position_loss_scale = 3.5
    assert (
        options.ceres.prior_position_loss_function_type
        == pycolmap.LossFunctionType.CAUCHY
    )
    assert options.ceres.prior_position_loss_scale == 3.5
    assert options.ceres.check()


def test_create_default_bundle_adjuster(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    options = pycolmap.BundleAdjustmentOptions()
    config = pycolmap.BundleAdjustmentConfig()
    adjuster = pycolmap.create_default_bundle_adjuster(
        options, config, synthetic_reconstruction
    )
    assert adjuster is not None


def test_create_default_ceres_bundle_adjuster(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    options = pycolmap.BundleAdjustmentOptions()
    config = pycolmap.BundleAdjustmentConfig()
    adjuster = pycolmap.create_default_ceres_bundle_adjuster(
        options, config, synthetic_reconstruction
    )
    assert adjuster is not None
    assert adjuster.normalized_from_metric is None


def test_bundle_adjusters_keep_reconstruction_alive(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    options = pycolmap.BundleAdjustmentOptions()
    config = pycolmap.BundleAdjustmentConfig()
    for create_adjuster in (
        lambda rec: pycolmap.create_default_bundle_adjuster(
            options, config, rec
        ),
        lambda rec: pycolmap.create_default_ceres_bundle_adjuster(
            options, config, rec
        ),
    ):
        reconstruction = pycolmap.Reconstruction(synthetic_reconstruction)
        reconstruction_ref = weakref.ref(reconstruction)
        adjuster = create_adjuster(reconstruction)
        del reconstruction
        gc.collect()
        assert reconstruction_ref() is not None
        del adjuster
        gc.collect()
        assert reconstruction_ref() is None


def test_create_default_ceres_bundle_adjuster_with_pose_priors() -> None:
    pycolmap.set_random_seed(0)
    with pycolmap.Database.open(":memory:") as database:
        synth_options = pycolmap.SyntheticDatasetOptions()
        synth_options.num_rigs = 1
        synth_options.num_cameras_per_rig = 1
        synth_options.num_frames_per_rig = 5
        synth_options.num_points3D = 50
        synth_options.prior_position = True
        reconstruction = pycolmap.synthesize_dataset(synth_options, database)
        pose_priors = database.read_all_pose_priors()

    config = pycolmap.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)

    assert pycolmap.BundleAdjustmentPriors().pose_priors == []
    priors = pycolmap.BundleAdjustmentPriors(pose_priors=pose_priors)
    # The getter returns a copy, so the priors cannot be mutated in place.
    priors.pose_priors[0].position = [123.0, 456.0, 789.0]
    assert (priors.pose_priors[0].position == pose_priors[0].position).all()

    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    options.pose_prior.use_position = True
    options.pose_prior.position_alignment_ransac.random_seed = 0
    ceres_adjuster = pycolmap.create_default_ceres_bundle_adjuster(
        options, config, reconstruction, priors
    )
    assert isinstance(ceres_adjuster.normalized_from_metric, pycolmap.Sim3d)
    with pytest.raises(ValueError, match="metric-scale priors"):
        pycolmap.estimate_ba_covariance(
            pycolmap.BACovarianceOptions(), reconstruction, ceres_adjuster
        )


def test_bundle_adjustment_pipeline(
    synthetic_reconstruction: pycolmap.Reconstruction,
) -> None:
    reconstruction = pycolmap.Reconstruction(synthetic_reconstruction)
    options = pycolmap.BundleAdjustmentOptions()
    options.print_summary = False
    pycolmap.bundle_adjustment(reconstruction, options)
