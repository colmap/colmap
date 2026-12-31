// SPDX-License-Identifier: BSD-3-Clause

//! The model has a device form: with a GPU, the GPU assembles the
//! gradient, the Hessian and the costs, and runs the LM loop.

use arael::simple_lm::LmProblemInternals;
use colmap_arael::BaProblem;

#[test]
fn the_model_has_a_device_form() {
    let problem = BaProblem::default();
    assert_eq!(
        LmProblemInternals::<f64>::device_unsupported(&problem),
        None
    );
}

#[cfg(feature = "f32")]
#[test]
fn the_f32_model_has_a_device_form() {
    let problem = colmap_arael::BaProblemF32::default();
    assert_eq!(
        LmProblemInternals::<f32>::device_unsupported(&problem),
        None
    );
}
