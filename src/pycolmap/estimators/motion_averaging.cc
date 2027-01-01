// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/global_positioning.h"
#include "colmap/estimators/global_positioning_imu.h"
#include "colmap/estimators/gravity_refinement.h"
#include "colmap/estimators/rotation_averaging.h"
#include "colmap/estimators/rotation_averaging_ceres.h"
#include "colmap/estimators/rotation_averaging_l1_irls.h"
#include "colmap/scene/database_cache.h"

#include "pycolmap/helpers.h"

#include <sstream>

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

using namespace colmap;
using namespace pybind11::literals;
namespace py = pybind11;

void BindGlobalPositioner(py::module& m) {
  auto PyGlobalPositionerOptions =
      py::classh<GlobalPositionerOptions>(m, "GlobalPositionerOptions")
          .def(py::init<>())
          .def_readwrite("generate_random_positions",
                         &GlobalPositionerOptions::generate_random_positions,
                         "Whether to initialize camera positions randomly.")
          .def_readwrite("generate_random_points",
                         &GlobalPositionerOptions::generate_random_points,
                         "Whether to initialize 3D point positions randomly.")
          .def_readwrite(
              "initialize_scales_from_geometry",
              &GlobalPositionerOptions::initialize_scales_from_geometry,
              "Derive scales from initialized camera and point positions; "
              "otherwise use 1.")
          .def_readwrite("fix_first_scale",
                         &GlobalPositionerOptions::fix_first_scale,
                         "Whether to fix the first active observation scale.")
          .def_readwrite(
              "uncalibrated_observation_weight",
              &GlobalPositionerOptions::uncalibrated_observation_weight,
              "Positive loss multiplier for observations without "
              "a focal-length prior.")
          .def_readwrite("optimize_positions",
                         &GlobalPositionerOptions::optimize_positions,
                         "Whether to optimize camera positions.")
          .def_readwrite("optimize_points",
                         &GlobalPositionerOptions::optimize_points,
                         "Whether to optimize 3D point positions.")
          .def_readwrite("optimize_scales",
                         &GlobalPositionerOptions::optimize_scales,
                         "Whether to optimize scales.")
          .def_readwrite(
              "refine_sensor_from_rig",
              &GlobalPositionerOptions::refine_sensor_from_rig,
              "When False, treat sensor_from_rig as a fixed pre-calibrated "
              "parameter.")
          .def_readwrite("use_gpu",
                         &GlobalPositionerOptions::use_gpu,
                         "Whether to use GPU for optimization.")
          .def_readwrite("gpu_index",
                         &GlobalPositionerOptions::gpu_index,
                         "GPU device index (-1 for auto).")
          .def_readwrite("min_num_images_gpu_solver",
                         &GlobalPositionerOptions::min_num_images_gpu_solver,
                         "Minimum number of images to use GPU solver.")
          .def_readwrite("min_num_view_per_track",
                         &GlobalPositionerOptions::min_num_view_per_track,
                         "Minimum number of views per track.")
          .def_readwrite("random_seed",
                         &GlobalPositionerOptions::random_seed,
                         "PRNG seed for random initialization. -1 for "
                         "non-deterministic.")
          .def_readwrite("loss_function_scale",
                         &GlobalPositionerOptions::loss_function_scale,
                         "Scaling factor for the loss function. "
                         "Negative values (default -1) use 1.0 (stddev units) "
                         "when experimental_observation_stddev is set, "
                         "otherwise 0.1 (radians).")
          .def_readwrite(
              "experimental_observation_stddev",
              &GlobalPositionerOptions::experimental_observation_stddev,
              "Isotropic observation uncertainty in pixels. None disables "
              "weighting. When enabled, loss_function_scale applies to "
              "whitened residuals.")
          .def_readwrite("use_parameter_block_ordering",
                         &GlobalPositionerOptions::use_parameter_block_ordering,
                         "Whether to use custom parameter block ordering.");
  MakeDataclass(PyGlobalPositionerOptions);

  py::classh<GlobalPositioner>(m, "GlobalPositioner")
      .def("solve", &GlobalPositioner::Solve)
      .def_property_readonly("problem",
                             &GlobalPositioner::Problem,
                             py::return_value_policy::reference_internal)
      .def_property_readonly("solver_options",
                             &GlobalPositioner::SolverOptions,
                             py::return_value_policy::copy)
      .def(
          "extend_parameter_block_ordering",
          [](GlobalPositioner& self,
             std::vector<std::pair<py::array_t<double, py::array::c_style>,
                                   int>> parameter_groups) {
            std::vector<std::pair<double*, int>> groups;
            groups.reserve(parameter_groups.size());
            for (auto& [parameter, group] : parameter_groups) {
              groups.emplace_back(parameter.mutable_data(), group);
            }
            self.ExtendParameterBlockOrdering(groups);
          },
          "parameter_groups"_a = py::list(),
          "Extend an existing ordering after adding parameter blocks. "
          "Optional (registered parameter array, group) pairs override groups.")
      .def(
          "frame_center_parameter_block",
          [](py::object self, frame_t frame_id) -> py::object {
            double* center =
                self.cast<GlobalPositioner&>().FrameCenterParameterBlock(
                    frame_id);
            if (center == nullptr) {
              return py::none();
            }
            return py::array_t<double>({3}, {sizeof(double)}, center, self);
          },
          "frame_id"_a,
          "Return a writable NumPy array sharing the frame-center parameter "
          "block in world coordinates, or None if inactive. The array keeps "
          "the positioner alive.")
      .def("finalize", &GlobalPositioner::Finalize, "summary"_a);

  m.def(
      "create_default_global_positioner",
      [](const GlobalPositionerOptions& options,
         const PoseGraph& pose_graph,
         Reconstruction& reconstruction,
         const py::object& loss_function) {
        return GlobalPositioner::CreateDefault(
            options,
            pose_graph,
            reconstruction,
            loss_function.is_none()
                ? nullptr
                : loss_function.cast<std::shared_ptr<ceres::LossFunction>>());
      },
      "options"_a,
      "pose_graph"_a,
      "reconstruction"_a,
      "loss_function"_a = py::none(),
      py::keep_alive<0, 3>(),
      "Prepare global positioning without solving.");

  m.def(
      "run_global_positioning",
      [](const GlobalPositionerOptions& options,
         const PoseGraph& pose_graph,
         Reconstruction& reconstruction) {
        py::gil_scoped_release release;
        bool success =
            RunGlobalPositioning(options, pose_graph, reconstruction);
        return success;
      },
      "options"_a,
      "pose_graph"_a,
      "reconstruction"_a,
      "Solve global positioning using point-to-camera constraints. Returns "
      "True if optimization succeeded.");
}

void BindGlobalPositioningImu(py::module& m) {
  using Opts = GlobalPositioningImuOptions;
  auto PyOpts =
      py::classh<Opts>(m, "GlobalPositioningImuOptions")
          .def(py::init<>())
          .def_readwrite("imu_weight",
                         &Opts::imu_weight,
                         "Multiplies the squared, whitened IMU residuals.")
          .def_readwrite(
              "direction_stddev",
              &Opts::direction_stddev,
              "Assumed standard deviation [rad] of the unwhitened "
              "point-to-camera residuals. Ignored with whitened observations.")
          .def_readwrite("loss_scale",
                         &Opts::loss_scale,
                         "Cauchy loss scale on the whitened IMU residuals. "
                         "Disabled if <= 0.")
          .def_readwrite("estimate_accel_bias", &Opts::estimate_accel_bias)
          .def_readwrite("accel_bias_prior_stddev",
                         &Opts::accel_bias_prior_stddev,
                         "Standard deviation [m/s^2] of a zero-mean prior on "
                         "each accelerometer bias. Disabled if <= 0.")
          .def_readwrite("max_condition_number", &Opts::max_condition_number)
          .def_readwrite("min_num_edges",
                         &Opts::min_num_edges,
                         "Minimum number of IMU edges between positioned "
                         "frames.")
          .def_readwrite("init_window_duration",
                         &Opts::init_window_duration,
                         "The inertial initialization fits the scale and "
                         "gravity over windows of consecutive edges of at "
                         "least this duration [s]. Disabled if <= 0.")
          .def_readwrite("inertial_only_refinement",
                         &Opts::inertial_only_refinement)
          .def_readwrite("joint_function_tolerance",
                         &Opts::joint_function_tolerance)
          .def_readwrite("max_num_iterations",
                         &Opts::max_num_iterations,
                         "Maximum number of iterations of the vision-only and "
                         "the joint solve. If > 0, it replaces the iteration "
                         "limit of the global positioner options.")
          .def_readwrite("apply_metric_scale",
                         &Opts::apply_metric_scale,
                         "Rescale the reconstruction to metric units and mark "
                         "it as metric.");
  MakeDataclass(PyOpts);

  using Summary = GlobalPositioningImuSummary;
  py::classh<Summary>(m, "GlobalPositioningImuSummary")
      .def(py::init<>())
      .def_readonly("num_edges", &Summary::num_edges)
      .def_readonly("num_used_edges", &Summary::num_used_edges)
      .def_readonly("num_imu_frames", &Summary::num_imu_frames)
      .def_readonly("num_propagated_frames", &Summary::num_propagated_frames)
      .def_readonly("init_scale", &Summary::init_scale)
      .def_readonly("scale", &Summary::scale)
      .def_readonly("gravity_direction", &Summary::gravity_direction)
      .def_readonly("position_rmse_init", &Summary::position_rmse_init)
      .def_readonly("position_rmse_final", &Summary::position_rmse_final)
      .def_readonly("num_vision_only_iterations",
                    &Summary::num_vision_only_iterations)
      .def_readonly("num_joint_iterations", &Summary::num_joint_iterations)
      .def_readonly("joint_converged", &Summary::joint_converged)
      .def("__repr__", [](const Summary& summary) {
        std::ostringstream stream;
        stream << summary;
        return stream.str();
      });

  m.def(
      "run_global_positioning_with_imu",
      [](const GlobalPositionerOptions& options,
         const GlobalPositioningImuOptions& imu_options,
         const PoseGraph& pose_graph,
         const std::vector<RigImuEdges>& rig_imu_edges,
         Reconstruction& reconstruction) {
        std::unordered_map<frame_t, ImuState> imu_states;
        GlobalPositioningImuSummary summary;
        bool success;
        {
          py::gil_scoped_release release;
          success = RunGlobalPositioningWithImu(options,
                                                imu_options,
                                                pose_graph,
                                                rig_imu_edges,
                                                reconstruction,
                                                &imu_states,
                                                &summary);
        }
        return py::make_tuple(success, imu_states, summary);
      },
      "options"_a,
      "imu_options"_a,
      "pose_graph"_a,
      "rig_imu_edges"_a,
      "reconstruction"_a,
      "Global positioning with the preintegrated IMU edges of rigs with an "
      "IMU. Returns (success, imu_states, summary): the IMU states map frame "
      "ids to velocities (in the units of the output reconstruction) and "
      "biases.");
}

void BindGravityRefiner(py::module& m) {
  auto PyGravityRefinerOptions =
      py::classh<GravityRefinerOptions>(m, "GravityRefinerOptions")
          .def(py::init<>())
          .def_readwrite(
              "max_outlier_ratio",
              &GravityRefinerOptions::max_outlier_ratio,
              "Maximum ratio that gravity should be consistent with.")
          .def_readwrite("max_gravity_error",
                         &GravityRefinerOptions::max_gravity_error,
                         "Maximum allowed angle error in degrees.")
          .def_readwrite("min_num_neighbors",
                         &GravityRefinerOptions::min_num_neighbors,
                         "Minimum neighbors required for refinement.");
  MakeDataclass(PyGravityRefinerOptions);

  m.def(
      "run_gravity_refinement",
      [](const GravityRefinerOptions& options,
         const PoseGraph& pose_graph,
         const Reconstruction& reconstruction,
         const std::vector<std::shared_ptr<PosePrior>>& pose_priors) {
        // Keep the Python-owned priors alive while the solver runs, then
        // update the original objects instead of discarding the STL copies.
        std::vector<PosePrior> refined_priors;
        refined_priors.reserve(pose_priors.size());
        for (const auto& prior : pose_priors) {
          refined_priors.push_back(*THROW_CHECK_NOTNULL(prior.get()));
        }
        {
          py::gil_scoped_release release;
          RunGravityRefinement(
              options, pose_graph, reconstruction, refined_priors);
        }
        for (size_t i = 0; i < pose_priors.size(); ++i) {
          pose_priors[i]->gravity = refined_priors[i].gravity;
        }
      },
      "options"_a,
      "pose_graph"_a,
      "reconstruction"_a,
      "pose_priors"_a,
      "Refine gravity stored in pose priors using relative rotations from the "
      "pose graph. Modifies pose_priors in-place.");
}

void BindRotationEstimator(py::module& m) {
  using WeightType = L1IrlsRotationAveragerOptions::WeightType;
  auto PyWeightType = py::enum_<WeightType>(m, "RotationWeightType")
                          .value("GEMAN_MCCLURE", WeightType::GEMAN_MCCLURE)
                          .value("HALF_NORM", WeightType::HALF_NORM);
  AddStringToEnumConstructor(PyWeightType);

  auto PyRotationAveragingReweighting =
      py::enum_<RotationAveragingReweighting>(m, "RotationAveragingReweighting")
          .value("UNIFORM", RotationAveragingReweighting::UNIFORM)
          .value("INLIER_MATCH_COUNT",
                 RotationAveragingReweighting::INLIER_MATCH_COUNT)
          .value("COVARIANCE", RotationAveragingReweighting::COVARIANCE);
  AddStringToEnumConstructor(PyRotationAveragingReweighting);

  auto PyRotationAveragingBackend =
      py::enum_<RotationAveragingBackend>(m, "RotationAveragingBackend")
          .value("L1_IRLS", RotationAveragingBackend::L1_IRLS)
          .value("CERES", RotationAveragingBackend::CERES);
  AddStringToEnumConstructor(PyRotationAveragingBackend);

  auto PyL1IrlsRotationAveragerOptions =
      py::classh<L1IrlsRotationAveragerOptions>(m,
                                                "L1IrlsRotationAveragerOptions")
          .def(py::init<>())
          .def_readwrite("max_num_l1_iterations",
                         &L1IrlsRotationAveragerOptions::max_num_l1_iterations,
                         "Maximum number of L1 minimization iterations.")
          .def_readwrite(
              "l1_step_convergence_threshold",
              &L1IrlsRotationAveragerOptions::l1_step_convergence_threshold,
              "Average step size threshold to terminate L1 minimization.")
          .def_readwrite(
              "max_num_irls_iterations",
              &L1IrlsRotationAveragerOptions::max_num_irls_iterations,
              "Number of IRLS iterations to perform.")
          .def_readwrite(
              "irls_step_convergence_threshold",
              &L1IrlsRotationAveragerOptions::irls_step_convergence_threshold,
              "Average step size threshold to terminate IRLS.")
          .def_readwrite(
              "irls_loss_parameter_sigma",
              &L1IrlsRotationAveragerOptions::irls_loss_parameter_sigma,
              "Scale of the Geman-McClure IRLS weight (degrees). Unused by "
              "HALF_NORM.")
          .def_readwrite(
              "ridge_regularization",
              &L1IrlsRotationAveragerOptions::ridge_regularization,
              "Tikhonov ridge added to the diagonal of the normal equations "
              "before each Cholesky factorization in the L1 and IRLS phases. "
              "Set to a small positive value (e.g., 1e-9) to stabilize poorly "
              "conditioned systems. Zero disables regularization.")
          .def_readwrite("weight_type",
                         &L1IrlsRotationAveragerOptions::weight_type,
                         "Weight type for IRLS: GEMAN_MCCLURE or HALF_NORM.");
  MakeDataclass(PyL1IrlsRotationAveragerOptions);

  auto PyRotationEstimatorOptions =
      py::classh<RotationEstimatorOptions>(m, "RotationEstimatorOptions")
          .def(py::init<>())
          .def_readwrite("random_seed",
                         &RotationEstimatorOptions::random_seed,
                         "PRNG seed. -1 for non-deterministic, >=0 for "
                         "deterministic.")
          .def_readwrite("backend",
                         &RotationEstimatorOptions::backend,
                         "Solver backend for rotation averaging: L1_IRLS or "
                         "CERES. CERES falls back to L1_IRLS when use_gravity "
                         "is set and gravity priors are given.")
          .def_readwrite("l1_irls",
                         &RotationEstimatorOptions::l1_irls,
                         "L1-IRLS-specific rotation averaging options (used "
                         "when backend == L1_IRLS and when CERES falls back "
                         "to L1_IRLS for gravity priors).")
          .def_readwrite("ceres",
                         &RotationEstimatorOptions::ceres,
                         "Ceres-specific rotation averaging options (only "
                         "used when backend == CERES).")
          .def_readwrite("gravity_dir",
                         &RotationEstimatorOptions::gravity_dir,
                         "Gravity direction vector.")
          .def_readwrite("skip_initialization",
                         &RotationEstimatorOptions::skip_initialization,
                         "Skip maximum spanning tree initialization.")
          .def_readwrite("use_gravity",
                         &RotationEstimatorOptions::use_gravity,
                         "Use gravity priors for rotation averaging.")
          .def_readwrite("use_stratified",
                         &RotationEstimatorOptions::use_stratified,
                         "Use stratified solving for mixed gravity systems.")
          .def_readwrite(
              "filter_unregistered",
              &RotationEstimatorOptions::filter_unregistered,
              "Only consider frames with existing poses for connected "
              "components.")
          .def_readwrite(
              "max_rotation_error_deg",
              &RotationEstimatorOptions::max_rotation_error_deg,
              "Filter pairs with rotation error exceeding this threshold "
              "(degrees).")
          .def_readwrite(
              "refine_sensor_from_rig",
              &RotationEstimatorOptions::refine_sensor_from_rig,
              "When False, treat each non-ref sensor's cam_from_rig as a "
              "pre-calibrated constant.")
          .def_readwrite("reweighting",
                         &RotationEstimatorOptions::reweighting,
                         "Reweighting scheme for relative-rotation "
                         "constraints: UNIFORM, INLIER_MATCH_COUNT, or "
                         "COVARIANCE.");
  MakeDataclass(PyRotationEstimatorOptions);

  m.def("maybe_estimate_pose_graph_rotation_covariances",
        &MaybeEstimatePoseGraphRotationCovariances,
        "options"_a,
        "database_cache"_a,
        "pose_graph"_a,
        "With COVARIANCE reweighting, estimate the rotation covariances of "
        "valid pose graph edges that do not have one yet from their two-view "
        "correspondences, and invalidate edges whose covariance cannot be "
        "estimated.",
        py::call_guard<py::gil_scoped_release>());

  m.def(
      "run_rotation_averaging",
      [](const RotationEstimatorOptions& options,
         PoseGraph& pose_graph,
         Reconstruction& reconstruction,
         const std::vector<PosePrior>& pose_priors) {
        py::gil_scoped_release release;
        bool success = RunRotationAveraging(
            options, pose_graph, reconstruction, pose_priors);
        return success;
      },
      "options"_a,
      "pose_graph"_a,
      "reconstruction"_a,
      "pose_priors"_a,
      "High-level rotation averaging solver that handles rig expansion. "
      "With COVARIANCE reweighting, call "
      "maybe_estimate_pose_graph_rotation_covariances first. "
      "Returns True if rotation averaging succeeded.");
}

void BindMotionAveraging(py::module& m) {
  BindGravityRefiner(m);
  BindRotationEstimator(m);
  BindGlobalPositioner(m);
  BindGlobalPositioningImu(m);
}
