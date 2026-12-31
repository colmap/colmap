// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/util/enum_utils.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace colmap {

// arael's presets of damping and stopping defaults for its Levenberg-Marquardt
// (LM) solver. DEFAULTS is CONSERVATIVE.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelBundleAdjustmentPreset,
                                0,
                                DEFAULTS,
                                CONSERVATIVE,
                                WELL_CONDITIONED,
                                ILL_CONDITIONED);

// How the damping changes from step to step: as the preset has it, or by
// Nielsen's rule, from the ratio of the actual to the predicted cost reduction.
// Nielsen's is also the rule of ILL_CONDITIONED, which else is CONSERVATIVE.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelDriver, 0, PRESET, NIELSEN);

// Whether each LM step eliminates the points first (a Schur complement). AUTO
// lets arael decide.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelSchurPolicy, 0, AUTO, FORCE, NEVER);

// Whether arael may combine a pose and its private camera parameters in one
// block of the reduced system.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelSchurGrouping, 0, OFF, AUTO);

// How the reduced camera system is solved: by a factorization, or iteratively
// by conjugate gradients (CG) on the assembled or the implicit system. AUTO
// takes ITERATIVE from an image count on. The iterative values need the
// reduction, so AraelSchurPolicy::NEVER with them is an error.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    AraelSchurSolve, 0, FACTORIZE, ITERATIVE, ITERATIVE_IMPLICIT, AUTO);

// The elimination order of the factorized system.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(
    AraelOrdering, 0, AUTO, AMD, MARGINALIZE_FIRST, NATURAL, NESTED_DISSECTION);

// The GPU a solve runs on: none (the host), the preferred one of the machine,
// or one of a runtime by name. CPU runs the GPU kernels on the host, for the
// tests.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelGpu, 0, NONE, AUTO, CUDA, HIP, METAL, CPU);

// The precision of a solve. F32 computes with poses and points in f64, and
// stores and solves the normal equations in f32.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(AraelPrecision, 0, AUTO, F64, F32);

// arael-specific bundle adjustment options. They tune the solver; the options
// and the config of the bundle adjustment define the problem.
struct AraelBundleAdjustmentOptions {
  // The damping and stopping defaults, and the damping schedule on top of them.
  AraelBundleAdjustmentPreset preset =
      AraelBundleAdjustmentPreset::WELL_CONDITIONED;
  AraelDriver driver = AraelDriver::NIELSEN;

  // Initial damping. A non-positive value selects the default, which depends on
  // the preset and the precision.
  double initial_lambda = -1.0;

  // Minimum damping. A non-positive value selects the default, which depends on
  // the precision and schur_solve.
  double lambda_floor = -1.0;

  // Minimum damping scale of a parameter, like min_lm_diagonal of Ceres: a
  // point without a valid observation stays in place. A non-positive value
  // disables it.
  double min_diagonal = 1e-6;

  // Maximum number of LM iterations. 0 only evaluates the cost.
  int max_num_iterations = 100;

  // An accepted step that improves the cost by less than this fraction is
  // small, like function_tolerance of Ceres.
  double rel_precision = 1e-6;

  // Number of consecutive small steps that end the solve. A non-positive value
  // keeps the preset's, 1 for WELL_CONDITIONED.
  int patience = -1;

  // Number of threads. -1 and 0 use every core.
  int num_threads = -1;

  // The linear solver. With every point constant there is no reduced system,
  // and the solve factorizes.
  AraelSchurPolicy schur_policy = AraelSchurPolicy::FORCE;
  AraelSchurGrouping schur_grouping = AraelSchurGrouping::AUTO;
  AraelSchurSolve schur_solve = AraelSchurSolve::FACTORIZE;
  // Number of images in the config from which schur_solve AUTO uses CG, on the
  // host and on a GPU.
  int min_num_images_iterative_cpu = 1000;
  int min_num_images_iterative_gpu = 1000;
  // CG stops when the preconditioned squared residual falls to this fraction of
  // its initial value.
  double cg_tol = 1e-1;
  int max_cg_iterations = 200;
  AraelOrdering ordering = AraelOrdering::AUTO;

  // F32 throws in a build without ARAEL_F32 (IsAraelF32Available). AUTO is F32
  // on a GPU and F64 on the host. On a GPU it is F64 as well without ARAEL_F32,
  // with mixed_precision, and with schur_solve ITERATIVE_IMPLICIT.
  AraelPrecision precision = AraelPrecision::AUTO;

  // Factorize the reduced system in f32 and refine each step against it in the
  // precision of the solve. An f64 solve on a GPU without f64 always does.
  bool mixed_precision = false;

  // A GPU by name throws if the build lacks its runtime (ARAEL_GPU) or the
  // device fails. schur_solve ITERATIVE_IMPLICIT runs on the host even with a
  // GPU, with a warning.
  AraelGpu gpu = AraelGpu::NONE;
  // The index of the GPU in its runtime; with AUTO, the runtime of the
  // preferred GPU. -1 is the preferred GPU with AUTO and GPU 0 with a runtime
  // by name.
  int gpu_index = -1;
  // Whether the GPU also assembles the normal equations. Without, it takes less
  // GPU memory.
  bool gpu_assembly = true;

  bool Check() const {
    CHECK_OPTION(std::isfinite(initial_lambda));
    CHECK_OPTION(std::isfinite(lambda_floor));
    CHECK_OPTION(std::isfinite(min_diagonal));
    CHECK_OPTION_GE(max_num_iterations, 0);
    CHECK_OPTION(std::isfinite(rel_precision));
    CHECK_OPTION_GE(rel_precision, 0);
    CHECK_OPTION_GE(num_threads, -1);
    CHECK_OPTION(schur_policy != AraelSchurPolicy::NEVER ||
                 schur_solve == AraelSchurSolve::FACTORIZE ||
                 schur_solve == AraelSchurSolve::AUTO);
    CHECK_OPTION_GE(min_num_images_iterative_cpu, 0);
    CHECK_OPTION_GE(min_num_images_iterative_gpu, 0);
    CHECK_OPTION(std::isfinite(cg_tol));
    CHECK_OPTION_GT(cg_tol, 0);
    CHECK_OPTION_GT(max_cg_iterations, 0);
    CHECK_OPTION_GE(gpu_index, -1);
    return true;
  }
};

// Whether COLMAP is built with the arael backend (ARAEL_ENABLED).
bool IsAraelAvailable();

// Whether COLMAP is built with the f32 model of the arael backend (ARAEL_F32).
bool IsAraelF32Available();

// The GPU runtimes of the build (ARAEL_GPU) that find a GPU on this machine,
// the one of the preferred GPU first. AraelGpu::CPU is not among them.
const std::vector<AraelGpu>& AraelAvailableGpus();

// Whether the selected GPU can assemble the normal equations in the precision a
// solve with these options takes: false without a GPU, and in f64 on Metal.
// Ignores gpu_assembly.
bool AraelGpuCanAssemble(const AraelBundleAdjustmentOptions& options);

struct AraelBundleAdjustmentSummary : public BundleAdjustmentSummary {
  // F64 or F32.
  AraelPrecision precision = AraelPrecision::F64;
  // Number of optimized scalar parameters, rotations counted as three.
  int num_effective_parameters = 0;
  int num_iterations = 0;
  int num_accepted_iterations = 0;
  // Iterations whose damped system did not factorize, and whose step raised the
  // cost.
  int num_factorization_failures = 0;
  int num_rejected_steps = 0;
  // Costs in the Ceres convention, 1/2 sum rho(|r|^2).
  double initial_cost = 0.0;
  double final_cost = 0.0;
  // arael's own termination status, e.g. "converged", "hit max_iters".
  std::string termination_reason;
  // The linear solver used, in words.
  std::string linear_solver;
  // What ran on the GPU; empty for a solve without a GPU.
  std::string gpu;
  // Wall time of arael's solve in seconds, without building the model and
  // writing the result back.
  double time = 0.0;

  std::string BriefReport() const override;
};

// Creates an arael bundle adjuster. Position priors work as described at
// CreateDefaultBundleAdjuster. Throws if COLMAP is built without the arael
// backend.
std::unique_ptr<BundleAdjuster> CreateDefaultAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors = {});

}  // namespace colmap
