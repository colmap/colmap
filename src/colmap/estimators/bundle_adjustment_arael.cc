// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_arael.h"

#include "colmap/util/logging.h"

#include <cmath>
#include <sstream>

#ifdef ARAEL_ENABLED
#include "colmap/estimators/alignment.h"
#include "colmap/estimators/bundle_adjustment_arael_internal.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/estimators/cost_functions/camera_prior.h"
#include "colmap/estimators/cost_functions/utils.h"
#include "colmap/sensor/models.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/threading.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <arael/eigen.hpp>
#include <ba_problem.hpp>
#ifdef ARAEL_F32_ENABLED
#include <ba_problem_f32.hpp>
#endif
#endif  // ARAEL_ENABLED

namespace colmap {

std::string AraelBundleAdjustmentSummary::BriefReport() const {
  // Costs as the Ceres report prints them: the root mean square
  // residual in pixels.
  const auto px = [this](const double cost) {
    return num_residuals > 0 ? std::sqrt(cost / num_residuals) : 0.0;
  };
  std::ostringstream report;
  report << "Bundle adjustment report (arael)\n"
         << "    Residuals : " << num_residuals << "\n"
         << "   Parameters : " << num_effective_parameters << "\n"
         << "   Iterations : " << num_iterations << " ("
         << num_accepted_iterations << " accepted, "
         << num_factorization_failures << " not factorized, "
         << num_rejected_steps << " rejected)\n"
         << "         Time : " << time << " [s]\n"
         << " Initial cost : " << px(initial_cost) << " [px]\n"
         << "   Final cost : " << px(final_cost) << " [px]\n"
         << "    Precision : " << precision << "\n";
  if (!linear_solver.empty()) {
    report << "       Solver : " << linear_solver << "\n";
  }
  if (!gpu.empty()) {
    report << "          GPU : " << gpu << "\n";
  }
  report << "  Termination : " << termination_type;
  if (!termination_reason.empty()) {
    report << " (" << termination_reason << ")";
  }
  report << "\n";
  return report.str();
}

#ifdef ARAEL_ENABLED
namespace {

// The generated interface of one of the model's roots: the problem in f64
// (BaProblem) or in f32 (BaProblemF32, AraelPrecision::F32; in a build
// with ARAEL_F32). The two have the same classes. The poses and the
// points are in f64 in both.
#define COLMAP_ARAEL_MODEL(NAME, NS, SCALAR, PROBLEM)            \
  struct NAME {                                                  \
    using Scalar = SCALAR;                                       \
    using Problem = colmap_arael::NS::PROBLEM;                   \
    using Pose = colmap_arael::NS::Pose;                         \
    using Point = colmap_arael::NS::Point;                       \
    using PointRef = colmap_arael::NS::PointRef;                 \
    using PositionPrior = colmap_arael::NS::PositionPrior;       \
    using RigPositionPrior = colmap_arael::NS::RigPositionPrior; \
    using LmConfig = colmap_arael::NS::LmConfig;                 \
    using LmIter = colmap_arael::NS::LmIter;                     \
    using SparseOptions = colmap_arael::NS::SparseOptions;       \
    using SolveResult = colmap_arael::NS::SolveResult;           \
    using SolveError = colmap_arael::NS::SolveError;             \
    using LmResult = colmap_arael::NS::LmResult;                 \
  };
COLMAP_ARAEL_MODEL(ModelF64, ba_problem, double, BaProblem)
#ifdef ARAEL_F32_ENABLED
COLMAP_ARAEL_MODEL(ModelF32, ba_problem_f32, float, BaProblemF32)
#endif
#undef COLMAP_ARAEL_MODEL

template <typename M>
constexpr bool kIsF64 = std::is_same_v<typename M::Scalar, double>;

// A rotation counts as its three tangent parameters.
constexpr int kRotationDof = 3;

// The supported COLMAP camera models, in the order of the model
// crate's projection: a camera entity's `model` is the index here.
const std::vector<CameraModelId>& SupportedModels() {
  static const std::vector<CameraModelId> models = {
      PinholeCameraModel::model_id,
      SimplePinholeCameraModel::model_id,
      SimpleRadialCameraModel::model_id,
      RadialCameraModel::model_id,
      OpenCVCameraModel::model_id,
      FullOpenCVCameraModel::model_id,
      OpenCVFisheyeCameraModel::model_id,
      ThinPrismFisheyeCameraModel::model_id,
      RadTanThinPrismFisheyeModel::model_id,
      SimpleRadialFisheyeCameraModel::model_id,
      RadialFisheyeCameraModel::model_id,
      FOVCameraModel::model_id,
      SimpleFisheyeCameraModel::model_id,
      FisheyeCameraModel::model_id,
      SkewedPinholeCameraModel::model_id,
      SimpleDivisionCameraModel::model_id,
      DivisionCameraModel::model_id,
      EUCMCameraModel::model_id,
      EquirectangularCameraModel::model_id,
  };
  return models;
}

std::string SupportedCameraModels() {
  std::string names;
  for (const CameraModelId model_id : SupportedModels()) {
    names += (names.empty() ? "" : ", ") + CameraModelIdToName(model_id);
  }
  return names;
}

}  // namespace

namespace internal {

uint32_t AraelProjectionCheck(const uint32_t model) {
  switch (SupportedModels()[model]) {
    case SimpleDivisionCameraModel::model_id:
    case DivisionCameraModel::model_id:
      return 1;
    case EUCMCameraModel::model_id:
      return 2;
    case EquirectangularCameraModel::model_id:
      return 3;
    default:
      return 0;
  }
}

uint32_t CheckSupportedCameraModel(const Camera& camera) {
  const std::vector<CameraModelId>& models = SupportedModels();
  const auto it = std::find(models.begin(), models.end(), camera.model_id);
  if (it == models.end()) {
    LOG(FATAL_THROW) << "arael backend supports the camera models "
                     << SupportedCameraModels() << "; camera "
                     << camera.camera_id << " is " << camera.ModelName();
  }
  return static_cast<uint32_t>(it - models.begin());
}

}  // namespace internal

namespace {

template <typename Cam>
using Extras = internal::AraelExtras<Cam>;

using internal::CheckSupportedCameraModel;
using internal::GetIntrinsics;
using internal::SetIntrinsics;
using internal::SetIntrinsicsOptimize;

// Optimized intrinsics of a camera handle.
template <typename Cam>
int NumIntrinsicParams(Cam cam) {
  int num = cam.fx_optimize() + cam.fy_optimize() + 2 * cam.pp_optimize();
  for (const auto optimize : Extras<Cam>::kOptimize) {
    num += (cam.*optimize)();
  }
  return num;
}

// Sets a pose of the model, `world_from_rig` of a frame or `rig_from_cam`
// of a rig camera, from COLMAP's pose, which is its inverse.
template <typename Transform>
void SetFromInverse(const Transform a_from_b, const Rigid3d& b_from_a) {
  const Eigen::Quaterniond rotation =
      Eigen::Quaterniond(b_from_a.rotation()).normalized().conjugate();
  a_from_b.set_rotation(arael::quaternd::from_eigen(rotation));
  a_from_b.set_translation(arael::vect3d::from_eigen(
      Eigen::Vector3d(rotation * -b_from_a.translation())));
}

// Writes a pose of the model back to COLMAP's, its inverse. What the solve
// held keeps its value: the rotation alone, or the whole pose.
template <typename Transform>
void GetInverse(const Transform a_from_b, Rigid3d& b_from_a) {
  if (a_from_b.optimize_rotation()) {
    b_from_a.rotation() =
        a_from_b.rotation().to_eigen().normalized().conjugate();
  }
  if (a_from_b.optimize_rotation() || a_from_b.optimize_translation()) {
    b_from_a.translation() =
        b_from_a.rotation() * -a_from_b.translation().to_eigen();
  }
}

template <typename Transform>
void SetOptimize(const Transform transform,
                 const bool rotation,
                 const bool translation) {
  transform.set_optimize_rotation(rotation);
  transform.set_optimize_translation(translation);
}

// Optimized parameters of a pose, the rotation as three.
template <typename Transform>
int NumPoseParams(const Transform transform) {
  return kRotationDof * transform.optimize_rotation() +
         3 * transform.optimize_translation();
}

// Optimized parameters of a rig camera handle: its intrinsics and its
// rig pose.
template <typename Cam>
int NumRigCamParams(Cam cam) {
  return NumIntrinsicParams(cam) + NumPoseParams(cam.rig_from_cam());
}

// What the solver's observer counts of a solve's damped attempts, and
// BundleAdjustmentOptions::check_if_stopped, which it asks after each.
struct AttemptObserver {
  const std::function<bool()>* check_if_stopped = nullptr;
  // Attempts whose damped system did not factorize, and attempts whose
  // step raised the cost; the rest were accepted.
  int factorization_failures = 0;
  int rejected_steps = 0;
  // What check_if_stopped threw. An exception cannot pass through the solver,
  // so it stops the solve and is thrown again afterwards.
  std::exception_ptr exception;
};

// The solver's observer, `user` an AttemptObserver: false stops the solve.
template <typename LmIter>
bool ObserveAttempt(void* user, const LmIter* iter) noexcept {
  AttemptObserver& observer = *static_cast<AttemptObserver*>(user);
  if (iter->factorization_failed) {
    ++observer.factorization_failures;
  } else if (!iter->accepted) {
    ++observer.rejected_steps;
  }
  try {
    return !(observer.check_if_stopped != nullptr &&
             *observer.check_if_stopped && (*observer.check_if_stopped)());
  } catch (...) {
    observer.exception = std::current_exception();
    return false;
  }
}

// An option in the precision of the model. A value that f32 cannot hold is an
// error, not an infinity or a zero.
template <typename Scalar>
Scalar OptionToScalar(const double value, const char* name) {
  THROW_CHECK(value == 0 ||
              (std::abs(value) >= std::numeric_limits<Scalar>::min() &&
               std::abs(value) <= std::numeric_limits<Scalar>::max()))
      << "BundleAdjustmentArael." << name << " " << value
      << " is out of the range of the solve's precision";
  return static_cast<Scalar>(value);
}

// `factorized`: the reduced system is factorized, not solved by conjugate
// gradients.
template <typename M>
typename M::LmConfig CreateLmConfig(const AraelBundleAdjustmentOptions& options,
                                    const bool factorized) {
  using Scalar = typename M::Scalar;
  using LmConfig = typename M::LmConfig;
  LmConfig config;
  switch (options.preset) {
    case AraelBundleAdjustmentPreset::DEFAULTS:
      config = LmConfig::defaults();
      break;
    case AraelBundleAdjustmentPreset::CONSERVATIVE:
      config = LmConfig::conservative();
      break;
    case AraelBundleAdjustmentPreset::WELL_CONDITIONED:
      config = LmConfig::well_conditioned();
      break;
    case AraelBundleAdjustmentPreset::ILL_CONDITIONED:
      config = LmConfig::ill_conditioned();
      break;
  }
  if (options.driver == AraelDriver::NIELSEN) {
    // This field picks the damping schedule only. The other fields keep the
    // values of the chosen preset.
    config.preset = arael::LmPreset::IllConditioned;
  }
  config.max_iters = options.max_num_iterations;
  config.rel_precision =
      OptionToScalar<Scalar>(options.rel_precision, "rel_precision");
  if (options.patience > 0) {
    config.patience = static_cast<uint32_t>(options.patience);
  }
  // arael's 0 is every core.
  config.num_threads = std::max(options.num_threads, 0);
  if (options.min_diagonal > 0) {
    config.min_diagonal =
        OptionToScalar<Scalar>(options.min_diagonal, "min_diagonal");
  }
  if (options.initial_lambda > 0) {
    config.initial_lambda =
        OptionToScalar<Scalar>(options.initial_lambda, "initial_lambda");
  } else if (!kIsF64<M>) {
    // An f32 factorization can fail at the damping of WELL_CONDITIONED.
    config.initial_lambda =
        std::max(config.initial_lambda, static_cast<Scalar>(1e-5));
  }
  // A similarity of the scene that nothing constrains leaves the system
  // singular without damping.
  if (options.lambda_floor > 0) {
    config.lambda_floor =
        OptionToScalar<Scalar>(options.lambda_floor, "lambda_floor");
  } else if (kIsF64<M>) {
    // The Ceres backend's.
    config.lambda_floor = static_cast<Scalar>(1e-8);
  } else {
    // Factorized, 1.2e-7, the lowest damping arael uses in f32. Conjugate
    // gradients can take many more iterations below 1e-5.
    config.lambda_floor = factorized ? std::numeric_limits<Scalar>::epsilon()
                                     : static_cast<Scalar>(1e-5);
  }
  // arael's per-iteration trace (cost, damping, accepted) in the log.
  config.verbose = VLOG_IS_ON(3);
  return config;
}

// arael's log messages go to COLMAP's log: its errors and warnings as such,
// the rest as information (the GPU detected and, at log level 3, the
// per-attempt trace).
void SendAraelLogToColmap() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto sink = [](const arael::LogLevel level, const char* message) {
      switch (level) {
        case arael::LogLevel::Error:
          LOG(ERROR) << "arael: " << message;
          break;
        case arael::LogLevel::Warn:
          LOG(WARNING) << "arael: " << message;
          break;
        default:
          LOG(INFO) << "arael: " << message;
          break;
      }
    };
    // Each root's interface has the setter.
    colmap_arael::ba_problem::set_log_sink(sink);
#ifdef ARAEL_F32_ENABLED
    colmap_arael::ba_problem_f32::set_log_sink(sink);
#endif
  });
}

// The runtime and the index of the GPU the options select. The solver reports
// a GPU that does not exist.
std::pair<arael::GpuBackend, uint32_t> ResolveGpu(
    const AraelBundleAdjustmentOptions& options) {
  using Backend = arael::GpuBackend;
  const auto index = static_cast<uint32_t>(std::max(options.gpu_index, 0));
  switch (options.gpu) {
    case AraelGpu::NONE:
      return {Backend::None, 0};
    case AraelGpu::AUTO: {
      static const auto detected = [] {
        SendAraelLogToColmap();
        return colmap_arael::ba_problem::detect_gpu();
      }();
      if (detected) {
        return {detected->backend,
                options.gpu_index < 0 ? detected->index : index};
      }
      return {Backend::None, 0};
    }
    case AraelGpu::CUDA:
      return {Backend::Cuda, index};
    case AraelGpu::HIP:
      return {Backend::Hip, index};
    case AraelGpu::METAL:
      return {Backend::Metal, index};
    case AraelGpu::CPU:
      return {Backend::Cpu, index};
  }
  throw std::invalid_argument("Invalid arael GPU selection");
}

// The sparse backend's options for a solve of `num_images` images, those in
// its config, by which schur_solve AUTO picks. `has_variable_point`: there is
// a point to eliminate.
template <typename M>
typename M::SparseOptions CreateSparseOptions(
    const AraelBundleAdjustmentOptions& options,
    const size_t num_images,
    const bool has_variable_point) {
  typename M::SparseOptions sparse;
  switch (options.schur_policy) {
    case AraelSchurPolicy::AUTO:
      sparse.schur = arael::SchurPolicy::Auto;
      break;
    case AraelSchurPolicy::FORCE:
      sparse.schur = arael::SchurPolicy::Force;
      break;
    case AraelSchurPolicy::NEVER:
      sparse.schur = arael::SchurPolicy::Never;
      break;
  }
  switch (options.schur_grouping) {
    case AraelSchurGrouping::OFF:
      sparse.schur_grouping = arael::SchurGrouping::Off;
      break;
    case AraelSchurGrouping::AUTO:
      sparse.schur_grouping = arael::SchurGrouping::Auto;
      break;
  }
  switch (options.ordering) {
    case AraelOrdering::AUTO:
      sparse.ordering = arael::SolveOrdering::Auto;
      break;
    case AraelOrdering::AMD:
      sparse.ordering = arael::SolveOrdering::Amd;
      break;
    case AraelOrdering::MARGINALIZE_FIRST:
      sparse.ordering = arael::SolveOrdering::MarginalizeFirst;
      break;
    case AraelOrdering::NATURAL:
      sparse.ordering = arael::SolveOrdering::Natural;
      break;
    case AraelOrdering::NESTED_DISSECTION:
      sparse.ordering = arael::SolveOrdering::NestedDissection;
      break;
  }
  sparse.cg_tol = options.cg_tol;
  sparse.cg_max_iters = options.max_cg_iterations;
  sparse.mixed_precision = options.mixed_precision;
  std::tie(sparse.gpu, sparse.gpu_index) = ResolveGpu(options);
  sparse.gpu_assembly = options.gpu_assembly;
  if (sparse.gpu != arael::GpuBackend::None) {
    // The envelope (banded) factorization runs on the host, and arael weighs it
    // against the host's factorization, not the GPU's.
    sparse.envelope = arael::EnvelopeMode::Never;
    // A GPU without f64 (Metal) factorizes an f64 solve in f32 and refines its
    // steps against the system. The f32 model runs there as it is.
    if (kIsF64<M> && !arael::has_f64(sparse.gpu) && !sparse.mixed_precision) {
      sparse.mixed_precision = true;
      LOG_FIRST_N(INFO, 1)
          << "arael bundle adjustment: the GPU has no f64, so its f64 solves "
             "factorize in f32 and refine their steps "
             "(BundleAdjustmentArael.mixed_precision is on)";
    }
  }

  // How the reduced system is solved, if there is one.
  AraelSchurSolve schur_solve = options.schur_solve;
  if (!has_variable_point) {
    // arael rejects a forced reduction with nothing to eliminate.
    sparse.schur = arael::SchurPolicy::Never;
    if (schur_solve == AraelSchurSolve::ITERATIVE ||
        schur_solve == AraelSchurSolve::ITERATIVE_IMPLICIT) {
      LOG_FIRST_N(WARNING, 1)
          << "arael bundle adjustment: every point is constant, so there is no "
             "reduced system for BundleAdjustmentArael.schur_solve "
          << schur_solve << " and the solve factorizes";
    }
    schur_solve = AraelSchurSolve::FACTORIZE;
  } else if (schur_solve == AraelSchurSolve::AUTO) {
    const bool on_gpu = sparse.gpu != arael::GpuBackend::None;
    const int min_num_images = on_gpu ? options.min_num_images_iterative_gpu
                                      : options.min_num_images_iterative_cpu;
    schur_solve = AraelSchurSolve::FACTORIZE;
    if (sparse.schur != arael::SchurPolicy::Never &&
        num_images >= static_cast<size_t>(min_num_images)) {
      schur_solve = AraelSchurSolve::ITERATIVE;
      LOG_FIRST_N(INFO, 1)
          << "arael bundle adjustment: " << num_images
          << " images, the reduced system solved by conjugate gradients "
             "(BundleAdjustmentArael.schur_solve AUTO, from "
          << min_num_images << " images "
          << (on_gpu ? "on a GPU" : "on the host") << ")";
    }
  }
  switch (schur_solve) {
    case AraelSchurSolve::AUTO:  // Settled above.
    case AraelSchurSolve::FACTORIZE:
      sparse.schur_solve = arael::SchurMethod::Factorize;
      break;
    case AraelSchurSolve::ITERATIVE:
      sparse.schur = arael::SchurPolicy::Force;
      sparse.schur_solve = arael::SchurMethod::Iterative;
      break;
    case AraelSchurSolve::ITERATIVE_IMPLICIT:
      sparse.schur = arael::SchurPolicy::Force;
      sparse.schur_solve = arael::SchurMethod::IterativeImplicit;
      break;
  }
  return sparse;
}

// What a solve did on its GPU, in one line: the device, how much of the
// solve ran there and how it solved.
std::string DescribeGpu(const arael::GpuReport& gpu) {
  std::ostringstream text;
  switch (gpu.backend) {
    case arael::GpuBackend::Cuda:
      text << "cuda";
      break;
    case arael::GpuBackend::Hip:
      text << "hip";
      break;
    case arael::GpuBackend::Metal:
      text << "metal";
      break;
    case arael::GpuBackend::Cpu:
      text << "cpu";
      break;
    default:
      text << "none";
      break;
  }
  text << ":" << gpu.index;
  if (gpu.work == arael::GpuWork::Unused) {
    text << " not used: the solve took a route that runs on the host";
    return text.str();
  }
  text << " " << (gpu.name == nullptr ? "" : gpu.name) << " ("
       << (gpu.target == nullptr ? "" : gpu.target) << "), wide "
       << (gpu.wide == arael::GpuWide::Df32 ? "df32" : "f64") << ", "
       << (gpu.work == arael::GpuWork::Loop ? "assembly, solves and loop"
                                            : "solves");
  switch (gpu.solve) {
    case arael::GpuSolve::Factor:
      text << ", f64 factor";
      break;
    case arael::GpuSolve::FactorF32:
      text << ", f32 factor";
      break;
    case arael::GpuSolve::ConjugateGradients:
      text << ", conjugate gradients";
      break;
    default:
      break;
  }
  if (gpu.f32_system) {
    text << ", f32 system";
  }
  if (gpu.work == arael::GpuWork::Solves && gpu.no_device_form != nullptr &&
      gpu.no_device_form[0] != '\0') {
    text << ", host assembly: " << gpu.no_device_form;
  }
  return text.str();
}

// The route in one line: the reduction taken and how the reduced
// system was solved.
std::string DescribePlan(const arael::SchurPlan& plan,
                         const AraelBundleAdjustmentOptions& options) {
  std::ostringstream text;
  if (!plan.reduced) {
    text << "no reduction, sparse Cholesky of " << plan.kept_params
         << " parameters";
    return text.str();
  }
  text << "Schur: " << plan.eliminated_blocks << " points ("
       << plan.eliminated_params << " parameters) eliminated, "
       << plan.kept_params << " kept";
  if (plan.cg_iterations) {
    text << ", "
         << (options.schur_solve == AraelSchurSolve::ITERATIVE_IMPLICIT
                 ? "implicit "
                 : "")
         << "conjugate gradients, " << *plan.cg_iterations << " iterations";
  } else if (plan.envelope) {
    text << ", envelope Cholesky, half-bandwidth " << plan.kept_bandwidth;
  } else if (plan.block_supernodal) {
    text << ", block supernodal Cholesky";
  } else {
    text << ", supernodal Cholesky";
  }
  if (plan.fill_ratio) {
    text << ", fill " << *plan.fill_ratio;
  }
  return text.str();
}

// The helpers of the Ceres backend's position priors
// (bundle_adjustment_ceres.cc), which keeps them to itself.

// The priors with a position, on a camera's image that is in the config.
std::vector<PosePrior> FilterPosePriorsInConfig(
    std::vector<PosePrior> pose_priors, const BundleAdjustmentConfig& config) {
  pose_priors.erase(
      std::remove_if(pose_priors.begin(),
                     pose_priors.end(),
                     [&](const PosePrior& pose_prior) {
                       return !pose_prior.HasPosition() ||
                              pose_prior.corr_data_id.sensor_id.type !=
                                  SensorType::CAMERA ||
                              !config.HasImage(pose_prior.corr_data_id.id);
                     }),
      pose_priors.end());
  return pose_priors;
}

// Whether any frame's rig_from_world pose, rotation included, is variable.
bool HasVariableRigFromWorldPose(const BundleAdjustmentOptions& options,
                                 const BundleAdjustmentConfig& config,
                                 const Reconstruction& reconstruction) {
  return options.refine_rig_from_world &&
         !options.constant_rig_from_world_rotation &&
         std::any_of(config.Images().begin(),
                     config.Images().end(),
                     [&](const image_t image_id) {
                       return !config.HasConstantRigFromWorldPose(
                           reconstruction.Image(image_id).FrameId());
                     });
}

// Returns a normalized reconstruction to metric coordinates.
struct RestoreMetricGuard {
  Reconstruction& reconstruction;
  const std::optional<Sim3d>& normalized_from_metric;
  ~RestoreMetricGuard() {
    if (normalized_from_metric.has_value()) {
      reconstruction.Transform(Inverse(*normalized_from_metric));
    }
  }
};

// Converts the Ceres backend's problem to the arael model of
// arael/src/lib.rs, which describes the entities, solves it and writes the
// result back.
template <typename M>
class AraelBundleAdjuster : public BundleAdjuster {
 public:
  using Scalar = typename M::Scalar;

  AraelBundleAdjuster(const BundleAdjustmentOptions& options,
                      const BundleAdjustmentConfig& config,
                      Reconstruction& reconstruction,
                      const BundleAdjustmentPriors& priors)
      : BundleAdjuster(options, config), reconstruction_(reconstruction) {
    VLOG(2) << "Creating arael bundle adjuster";
    SendAraelLogToColmap();

    // Before the alignment to the position priors, so that an exception leaves
    // the reconstruction as it is.
    size_t num_observations = 0;
    for (const image_t image_id : config_.Images()) {
      const Image& image = reconstruction_.Image(image_id);
      CheckImageConsistency(image);
      CheckSupportedCameraModel(*image.CameraPtr());
      // An image without either does not enter the problem.
      const bool has_observation = HasSelectedObservation(image);
      THROW_CHECK(!has_observation || !HasActiveBounds(*image.CameraPtr()))
          << "arael does not support camera parameter bounds, and "
             "bound_camera_params "
          << options_.camera_bounds.mode << " bounds camera "
          << image.CameraId() << " (" << image.CameraPtr()->ModelName()
          << "). Set bound_camera_params to OFF, keep the camera's intrinsics "
             "constant, or select another bundle adjustment backend.";
      if (has_observation || options_.pose_prior.use_position) {
        CheckImagePose(image);
      }
      num_observations += image.NumPoints3D();
    }
    if (options_.min_track_length <= 0) {
      obs_point_.reserve(num_observations);
      obs_px_.reserve(num_observations);
      if (config_.NumImages() == reconstruction_.NumRegImages()) {
        const auto n =
            std::min(num_observations, reconstruction_.NumPoints3D());
        points_.reserve(n);
        point_ids_.reserve(n);
        point_pos_.reserve(n);
      }
    }

    // As in the Ceres backend: with position priors in use the
    // reconstruction is aligned to them, and centered while the model is
    // built. The model keeps its own copy of the values, in that
    // normalized frame; the reconstruction returns to metric coordinates.
    const std::vector<PosePrior> active_pose_priors =
        AlignToPosePositionPriors(priors.pose_priors);
    if (!active_pose_priors.empty()) {
      normalized_from_metric_ = reconstruction_.Normalize(/*fixed_scale=*/true);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    // The loss as the Ceres backend takes it: the kinds are numbered
    // alike, the weight multiplies the loss.
    const CeresBundleAdjustmentOptions& loss =
        *THROW_CHECK_NOTNULL(options_.ceres);
    THROW_CHECK(IsValidCeresLossFunction(loss.loss_function_type,
                                         loss.loss_function_scale,
                                         loss.loss_function_weight));
    problem_.set_loss(static_cast<uint32_t>(loss.loss_function_type));
    problem_.set_k2(loss.loss_function_scale * loss.loss_function_scale);
    problem_.set_w(loss.loss_function_weight);

    // Warning: AddPointObservationsOutsideConfig assumes that AddImage was
    // called for every image in the config. Do not change the order!
    for (const image_t image_id : config_.Images()) {
      AddImage(image_id);
    }
    for (const point3D_t point3D_id : config_.VariablePoints()) {
      AddPointObservationsOutsideConfig(point3D_id);
    }
    for (const point3D_t point3D_id : config_.ConstantPoints()) {
      AddPointObservationsOutsideConfig(point3D_id);
    }
    CheckTracksAndAddPointsAndObservations();

    AddPosePositionPriors(active_pose_priors);

    ParameterizeCameras();
    ParameterizeRigsAndFrames();
    ParameterizePoints();
  }

  // Aligns the reconstruction to the position priors and returns the
  // priors that take part, or none when the priors are off or cannot be
  // used. As the Ceres backend's.
  std::vector<PosePrior> AlignToPosePositionPriors(
      std::vector<PosePrior> pose_priors) {
    if (!options_.pose_prior.use_position) {
      return {};
    }

    // WGS84 priors to ENU before filtering, so that the ENU origin does
    // not depend on which images are optimized.
    ConvertPosePriorsToENU(pose_priors);
    pose_priors = FilterPosePriorsInConfig(std::move(pose_priors), config_);
    SetPosePriorPositionCovariances(
        options_.pose_prior.position_stddev,
        options_.pose_prior.overwrite_position_covariance,
        pose_priors);
    if (pose_priors.size() < 3) {
      LOG(WARNING) << "Fewer than three usable position priors; ignoring "
                      "position priors.";
      return {};
    }

    if (!HasVariableRigFromWorldPose(options_, config_, reconstruction_)) {
      LOG_IF(WARNING,
             options_.refine_rig_from_world &&
                 options_.constant_rig_from_world_rotation)
          << "Position priors require variable rig_from_world rotations; "
             "ignoring position priors.";
      return {};
    }

    // Before the alignment, so that invalid priors leave the reconstruction as
    // it is.
    for (const PosePrior& pose_prior : pose_priors) {
      THROW_CHECK(internal::TryComputeLeftSqrtInformation<3>(
                      pose_prior.position_covariance)
                      .has_value())
          << "Position prior covariance of image " << pose_prior.corr_data_id.id
          << " is not symmetric positive definite";
    }

    Sim3d metric_from_orig;
    if (!AlignReconstructionToPosePriors(
            reconstruction_,
            pose_priors,
            options_.pose_prior.position_alignment_ransac,
            &metric_from_orig)) {
      LOG(WARNING) << "Alignment w.r.t. prior positions failed";
      return {};
    }
    reconstruction_.Transform(metric_from_orig);
    reconstruction_.SetHasMetricScale(true);
    return pose_priors;
  }

  // The priors on the camera centers, in the normalized frame, under the
  // position priors' loss, which is numbered and scaled as the
  // observations'.
  void AddPosePositionPriors(const std::vector<PosePrior>& active_pose_priors) {
    if (active_pose_priors.empty()) {
      return;
    }
    const CeresBundleAdjustmentOptions& loss =
        *THROW_CHECK_NOTNULL(options_.ceres);
    THROW_CHECK(IsValidCeresLossFunction(loss.prior_position_loss_function_type,
                                         loss.prior_position_loss_scale,
                                         /*weight=*/1.0));
    problem_.set_prior_loss(
        static_cast<uint32_t>(loss.prior_position_loss_function_type));
    problem_.set_prior_k2(loss.prior_position_loss_scale *
                          loss.prior_position_loss_scale);

    const Eigen::Matrix3d scaled_rotation =
        normalized_from_metric_->scale() *
        normalized_from_metric_->rotation().toRotationMatrix();
    for (const PosePrior& pose_prior : active_pose_priors) {
      const Eigen::Matrix3d covariance = scaled_rotation *
                                         pose_prior.position_covariance *
                                         scaled_rotation.transpose();
      AddPositionPrior(pose_prior.corr_data_id.id,
                       *normalized_from_metric_ * pose_prior.position,
                       internal::ComputeLeftSqrtInformation<3>(covariance));
    }
  }

  // A prior on the camera center of an image: the residual is
  // `sqrt_info * (position - center)`. As in the Ceres backend, an image
  // whose frame pose and camera-to-rig pose are both constant gets none,
  // and an image without observations is in the problem through its
  // prior alone.
  void AddPositionPrior(const image_t image_id,
                        const Eigen::Vector3d& position,
                        const Eigen::Matrix3d& sqrt_info) {
    const Image& image = reconstruction_.Image(image_id);
    const bool constant_sensor_from_rig =
        image.IsRefInFrame() || !options_.refine_sensor_from_rig ||
        config_.HasConstantSensorFromRigPose(image.CameraPtr()->SensorId());
    const bool constant_rig_from_world =
        !options_.refine_rig_from_world ||
        config_.HasConstantRigFromWorldPose(image.FrameId());
    if (constant_sensor_from_rig && constant_rig_from_world) {
      return;
    }
    // An image without observations has no pose and camera entity yet. Its
    // camera's intrinsics stay constant: no residual reads them.
    CheckSupportedCameraModel(*image.CameraPtr());
    NormalizeRotations(image);
    const CameraSlot& camera = AddCamera(image);
    auto pose_it = frame_poses_.find(image.FrameId());
    if (pose_it == frame_poses_.end()) {
      pose_it = frame_poses_
                    .emplace(image.FrameId(),
                             AddPose(image.FramePtr()->RigFromWorld()))
                    .first;
    }
    const uint32_t pose_index = pose_it->second;
    parameterized_image_ids_.insert(image_id);
    if (camera.rig) {
      typename M::RigPositionPrior prior = problem_.rig_priors().push();
      prior.set_pose(problem_.poses().ref_at(pose_index));
      prior.set_cam(problem_.rig_cams().ref_at(camera.index));
      prior.set_prior(arael::vect3<Scalar>::from_eigen(position));
      prior.set_sqrt_info(arael::matrix3<Scalar>::from_eigen(sqrt_info));
    } else {
      typename M::Pose pose = problem_.poses()[pose_index];
      THROW_CHECK(!pose.has_prior())
          << "Duplicate position prior for image " << image_id;
      typename M::PositionPrior prior = pose.make_prior();
      prior.set_prior(arael::vect3<Scalar>::from_eigen(position));
      prior.set_sqrt_info(arael::matrix3<Scalar>::from_eigen(sqrt_info));
    }
    num_position_priors_ += 1;
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    if (num_observations_ == 0 && num_position_priors_ == 0) {
      return std::make_shared<BundleAdjustmentSummary>();
    }
    THROW_CHECK(!has_discarded_steps_) << "The last solve failed. Create a new "
                                          "bundle adjuster to solve again.";

    // The model is in the normalized frame: the reconstruction joins it for
    // the solve's results and returns to metric coordinates on every exit.
    if (normalized_from_metric_.has_value()) {
      reconstruction_.Transform(*normalized_from_metric_);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    auto summary = std::make_shared<AraelBundleAdjustmentSummary>();
    summary->precision = kIsF64<M> ? AraelPrecision::F64 : AraelPrecision::F32;
    CountResidualsAndParameters(summary.get());

    const AraelBundleAdjustmentOptions& arael_options = *options_.arael;
    typename M::SparseOptions sparse_options = CreateSparseOptions<M>(
        arael_options, config_.NumImages(), has_variable_point_);
    typename M::LmConfig lm_config =
        CreateLmConfig<M>(arael_options,
                          /*factorized=*/sparse_options.schur_solve ==
                              arael::SchurMethod::Factorize);
    // Asked after every damped attempt, as Ceres asks after every
    // iteration: it counts the attempts that were not accepted, and asks
    // check_if_stopped. On a GPU it reads nothing back.
    AttemptObserver attempts;
    if (options_.check_if_stopped) {
      attempts.check_if_stopped = &options_.check_if_stopped;
    }
    lm_config.observer = &ObserveAttempt<typename M::LmIter>;
    lm_config.observer_user = &attempts;

    const auto finish = [&]() {
      summary->num_factorization_failures = attempts.factorization_failures;
      summary->num_rejected_steps = attempts.rejected_steps;
      if (options_.print_summary || VLOG_IS_ON(1)) {
        LOG(INFO) << summary->BriefReport();
      }
      return summary;
    };

    if (arael_options.max_num_iterations == 0) {
      // arael evaluates the cost only for an iteration.
      const double cost = 0.5 * problem_.cost();
      summary->initial_cost = cost;
      summary->final_cost = cost;
      summary->termination_type =
          std::isfinite(cost) ? BundleAdjustmentTerminationType::NO_CONVERGENCE
                              : BundleAdjustmentTerminationType::FAILURE;
      summary->termination_reason = std::isfinite(cost)
                                        ? "no iterations"
                                        : "failed: the cost is not finite";
      return finish();
    }

    typename M::SolveResult result = M::SolveResult::err({});
    // Until WriteBack().
    has_discarded_steps_ = true;
    try {
      const auto solve_start = std::chrono::steady_clock::now();
      result = problem_.solve_sparse(lm_config, sparse_options);
      summary->time = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - solve_start)
                          .count();
    } catch (const arael::PanicError& error) {
      LOG(ERROR) << "arael bundle adjustment panicked: " << error.what();
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      summary->termination_reason = "failed: panic";
      return finish();
    }
    if (attempts.exception) {
      std::rethrow_exception(attempts.exception);
    }

    if (result.is_err()) {
      const typename M::SolveError& error = result.error();
      if (error.failure.kind == arael::SolveFailureKind::SolverUnavailable) {
        // The options ask for what this build or this GPU cannot do: an
        // error of the configuration, as a backend that is not compiled in.
        LOG(FATAL_THROW) << "arael bundle adjustment: "
                         << (error.message == nullptr ? "" : error.message)
                         << " (BundleAdjustmentArael.gpu " << arael_options.gpu
                         << "; the build's GPU runtimes are set with "
                            "-DARAEL_GPU)";
      }
      if (error.failure.kind == arael::SolveFailureKind::Device &&
          !error.partial) {
        LOG(FATAL_THROW) << "arael bundle adjustment: the GPU failed: "
                         << (error.message == nullptr ? "" : error.message);
      }
      if (error.partial) {
        FillSummary(*error.partial, summary.get());
      }
      internal::HandleAraelSolveFailure(
          error, *summary, [this]() { return WriteBack(); });
      LOG(ERROR) << "arael bundle adjustment " << summary->termination_reason;
      return finish();
    }

    const typename M::LmResult& lm_result = result.value();
    FillSummary(lm_result, summary.get());
    // A solve stopped through check_if_stopped ends as a Ceres one does.
    if (lm_result.status == arael::LmStatus::ObserverTerminated) {
      summary->termination_type = BundleAdjustmentTerminationType::USER_SUCCESS;
    } else {
      summary->termination_type =
          arael::is_success(lm_result.status)
              ? BundleAdjustmentTerminationType::CONVERGENCE
              : BundleAdjustmentTerminationType::NO_CONVERGENCE;
    }
    summary->termination_reason = arael::as_str(lm_result.status);

    if (!std::isfinite(lm_result.end_cost) || !WriteBack()) {
      summary->termination_type = BundleAdjustmentTerminationType::FAILURE;
      summary->termination_reason = "failed: the result is not finite";
      LOG(ERROR) << "arael bundle adjustment " << summary->termination_reason;
    }
    return finish();
  }

 private:
  // Per point met: its index among the problem's points (kNone until it
  // has one), its observations in the problem, and once it has an index
  // its track's length.
  struct PointSlot {
    static constexpr uint32_t kNone = UINT32_MAX;
    uint32_t index = kNone;
    uint32_t num_observations = 0;
    uint32_t track_length = 0;
  };

  struct CameraSlot {
    // A camera with a pose within its rig, held in `rig_cams`; else the
    // rig's reference camera, held in `cams`.
    bool rig = false;
    // Index in its collection.
    uint32_t index = 0;
    // A rig camera: the entity's rig pose is the sensor_from_rig of
    // that rig, written back after the solve.
    rig_t rig_id = kInvalidRigId;
    sensor_t sensor_id;

    bool IsRig() const { return rig; }
  };

  struct FixedImage {
    bool rig = false;
    uint32_t index = 0;
  };

  const CameraSlot& AddCamera(const Image& image) {
    const Camera& camera = *image.CameraPtr();
    const auto it = cameras_.find(camera.camera_id);
    if (it != cameras_.end()) {
      return it->second;
    }
    THROW_CHECK(camera.VerifyParams());

    CameraSlot slot;
    slot.rig = !image.IsRefInFrame();
    slot.rig_id = image.FramePtr()->RigId();
    slot.sensor_id = camera.SensorId();

    if (slot.rig) {
      slot.index = problem_.rig_cams().size();
      auto cam = problem_.rig_cams().push();
      SetIntrinsics(cam, camera);
      SetFromInverse(cam.rig_from_cam(),
                     image.FramePtr()->RigPtr()->SensorFromRig(slot.sensor_id));
      SetOptimize(cam.rig_from_cam(), false, false);
    } else {
      slot.index = problem_.cams().size();
      SetIntrinsics(problem_.cams().push(), camera);
    }
    return cameras_.emplace(camera.camera_id, slot).first->second;
  }

  // The point's index among the problem's points, given its slot. Asked for
  // every observation, so what a point needs once is in AddPoint().
  uint32_t PointIndex(const point3D_t point3D_id, PointSlot& slot) {
    if (slot.index == PointSlot::kNone) {
      AddPoint(point3D_id, slot);
    }
    return slot.index;
  }

  // A point met for the first time gets the next index, and its position waits
  // in point_pos_ for AddPointsAndObservations.
  void AddPoint(const point3D_t point3D_id, PointSlot& slot) {
    const Point3D& point3D = reconstruction_.Point3D(point3D_id);
    THROW_CHECK_GT(point3D.track.Length(), 1)
        << "Point " << point3D_id << " has fewer than two observations";
    THROW_CHECK(point3D.xyz.allFinite())
        << "The position of point " << point3D_id << " is not finite";
    slot.index = static_cast<uint32_t>(point_ids_.size());
    slot.track_length = static_cast<uint32_t>(point3D.track.Length());
    point_ids_.push_back(point3D_id);
    point_pos_.push_back(arael::vect3d::from_eigen(point3D.xyz));
  }

  // Appends a pose holding the frame's rig_from_world, all parameters
  // variable until parameterized.
  uint32_t AddPose(const Rigid3d& rig_from_world) {
    const uint32_t index = problem_.poses().size();
    typename M::Pose pose = problem_.poses().push();
    SetFromInverse(pose.world_from_rig(), rig_from_world);
    SetOptimize(pose.world_from_rig(), true, true);
    return index;
  }

  // The observations of the image `slot` of the pose `pose` (an image of
  // a rig camera when `rig`), for AddPointsAndObservations to add.
  void AddPendingImage(const bool rig,
                       const uint32_t pose,
                       const uint32_t slot,
                       const std::vector<const Point2D*>& observations) {
    PendingImage pending{rig, pose, slot, obs_point_.size(), 0};
    for (const Point2D* point2D : observations) {
      PointSlot& point = points_[point2D->point3D_id];
      point.num_observations += 1;
      obs_point_.push_back(PointIndex(point2D->point3D_id, point));
      obs_px_.push_back(arael::vect2<Scalar>::from_eigen(point2D->xy));
    }
    pending.end = obs_point_.size();
    pending_images_.push_back(pending);
  }

  // The points and the observations collected so far, each collection
  // filled in a few calls: the points with their positions, then per
  // image (and per fixed image) its observations' points and pixels.
  void AddPointsAndObservations() {
    using PointRef = typename M::PointRef;
    auto points = problem_.points();
    const auto np = static_cast<uint32_t>(point_pos_.size());
    const uint32_t first = points.push_many(np);
    THROW_CHECK(points.set_pos(first, point_pos_.data(), np));
    std::vector<PointRef> point_refs(np);
    THROW_CHECK(points.get_refs(first, point_refs.data(), np));
    std::vector<PointRef> refs;
    const auto fill = [&](auto obs, const size_t begin, const size_t end) {
      const auto n = static_cast<uint32_t>(end - begin);
      refs.resize(n);
      for (uint32_t k = 0; k < n; ++k) {
        refs[k] = point_refs[obs_point_[begin + k]];
      }
      const uint32_t at = obs.push_many(n);
      THROW_CHECK(obs.set_point(at, refs.data(), n));
      THROW_CHECK(obs.set_px(at, obs_px_.data() + begin, n));
    };
    for (const PendingImage& p : pending_images_) {
      typename M::Pose pose = problem_.poses()[p.pose];
      if (p.rig) {
        fill(pose.rig_images()[p.slot].obs(), p.begin, p.end);
      } else {
        fill(pose.images()[p.slot].obs(), p.begin, p.end);
      }
    }
    // The observations through fixed images arrive point by point:
    // grouped by their image, in the order they arrived.
    const size_t base = obs_point_.size();
    const auto nf = problem_.fixed_images().size();
    const auto nrf = problem_.rig_fixed_images().size();
    std::vector<size_t> start(nf + nrf + 1, 0);
    for (const PendingFixed& o : pending_fixed_) {
      start[(o.rig ? nf : 0) + o.index + 1] += 1;
    }
    for (size_t k = 0; k < nf + nrf; ++k) {
      start[k + 1] += start[k];
    }
    obs_point_.resize(base + pending_fixed_.size());
    obs_px_.resize(base + pending_fixed_.size());
    std::vector<size_t> at(start.begin(), start.end() - 1);
    for (const PendingFixed& o : pending_fixed_) {
      const size_t k = base + at[(o.rig ? nf : 0) + o.index]++;
      obs_point_[k] = o.point;
      obs_px_[k] = o.px;
    }
    for (uint32_t i = 0; i < nf + nrf; ++i) {
      if (start[i + 1] == start[i]) {
        continue;
      }
      if (i < nf) {
        fill(problem_.fixed_images()[i].obs(),
             base + start[i],
             base + start[i + 1]);
      } else {
        fill(problem_.rig_fixed_images()[i - nf].obs(),
             base + start[i],
             base + start[i + 1]);
      }
    }
    std::vector<PendingImage>().swap(pending_images_);
    std::vector<PendingFixed>().swap(pending_fixed_);
    std::vector<uint32_t>().swap(obs_point_);
    std::vector<arael::vect2<Scalar>>().swap(obs_px_);
    std::vector<arael::vect3d>().swap(point_pos_);
  }

  // Whether the options bound a variable parameter of the camera.
  bool HasActiveBounds(const Camera& camera) const {
    return ShouldBoundCameraParams(options_.camera_bounds.mode,
                                   camera.model_id) &&
           (options_.refine_focal_length || options_.refine_principal_point ||
            options_.refine_extra_params) &&
           !config_.HasConstantCamIntrinsics(camera.camera_id);
  }

  // The model is built through the image's pointers and written back by id.
  void CheckImageConsistency(const Image& image) const {
    THROW_CHECK_EQ(image.CameraPtr(),
                   &reconstruction_.Camera(image.CameraId()));
    THROW_CHECK(image.CameraPtr()->VerifyParams());
    THROW_CHECK_EQ(image.FramePtr(), &reconstruction_.Frame(image.FrameId()));
    THROW_CHECK_EQ(image.FramePtr()->RigPtr(),
                   &reconstruction_.Rig(image.FramePtr()->RigId()));
    THROW_CHECK(image.FramePtr()->HasDataId(image.DataId()));
    THROW_CHECK(
        image.FramePtr()->RigPtr()->HasSensor(image.CameraPtr()->SensorId()));
    THROW_CHECK(image.FramePtr()->HasPose());
  }

  // With a pose that is not finite, the image's observations would count as not
  // visible, and the solve would succeed without them.
  void CheckImagePose(const Image& image) const {
    const auto check = [&image](const Rigid3d& pose) {
      THROW_CHECK(internal::IsUsablePose(pose.rotation(), pose.translation()))
          << "The pose of image " << image.ImageId()
          << " is not finite or has a zero quaternion";
    };
    check(image.FramePtr()->RigFromWorld());
    if (!image.IsRefInFrame()) {
      check(image.FramePtr()->RigPtr()->SensorFromRig(
          image.CameraPtr()->SensorId()));
    }
  }

  // The model has unit quaternions. The poses of an image that enters the
  // problem get them in the reconstruction as well, also constant ones, as in
  // the Ceres backend: its projections are then those of the model.
  void NormalizeRotations(const Image& image) {
    const auto normalize = [](Rigid3d& pose) {
      // Not for the rounding alone: a constant pose keeps its value.
      if (std::abs(pose.rotation().squaredNorm() - 1) > 1e-12) {
        pose.rotation().normalize();
      }
    };
    normalize(reconstruction_.Frame(image.FrameId()).RigFromWorld());
    if (!image.IsRefInFrame()) {
      normalize(reconstruction_.Rig(image.FramePtr()->RigId())
                    .SensorFromRig(image.CameraPtr()->SensorId()));
    }
  }

  // Whether the config and the options select the observation of an image in
  // the config.
  bool IsSelected(const Point2D& point2D) const {
    if (!point2D.HasPoint3D() || config_.IsIgnoredPoint(point2D.point3D_id)) {
      return false;
    }
    // Without this lookup AddPoint() checks the track's length, once per
    // point.
    if (options_.min_track_length <= 0) {
      return true;
    }
    const size_t track_length =
        reconstruction_.Point3D(point2D.point3D_id).track.Length();
    THROW_CHECK_GT(track_length, 1)
        << "Point " << point2D.point3D_id << " has fewer than two observations";
    return static_cast<int>(track_length) >= options_.min_track_length;
  }

  bool HasSelectedObservation(const Image& image) const {
    return image.NumPoints3D() > 0 &&
           std::any_of(
               image.Points2D().begin(),
               image.Points2D().end(),
               [this](const Point2D& point2D) { return IsSelected(point2D); });
  }

  void AddImage(const image_t image_id) {
    const Image& image = reconstruction_.Image(image_id);

    // The pose and image entities exist only for images with observations.
    std::vector<const Point2D*> observations;
    observations.reserve(image.NumPoints3D());
    for (const Point2D& point2D : image.Points2D()) {
      if (IsSelected(point2D)) {
        observations.push_back(&point2D);
      }
    }
    if (observations.empty()) {
      return;
    }

    NormalizeRotations(image);
    const CameraSlot& camera = AddCamera(image);

    auto pose_it = frame_poses_.find(image.FrameId());
    if (pose_it == frame_poses_.end()) {
      pose_it = frame_poses_
                    .emplace(image.FrameId(),
                             AddPose(image.FramePtr()->RigFromWorld()))
                    .first;
    }
    typename M::Pose pose = problem_.poses()[pose_it->second];

    num_observations_ += observations.size();
    parameterized_camera_ids_.insert(image.CameraId());
    parameterized_image_ids_.insert(image_id);

    if (camera.rig) {
      const uint32_t slot = pose.rig_images().size();
      pose.rig_images().push().set_cam(
          problem_.rig_cams().ref_at(camera.index));
      AddPendingImage(true, pose_it->second, slot, observations);
    } else {
      const uint32_t slot = pose.images().size();
      pose.images().push().set_cam(problem_.cams().ref_at(camera.index));
      AddPendingImage(false, pose_it->second, slot, observations);
    }
  }

  // The observations of a point in images outside the config, through a
  // fixed image holding that image's cam_from_world as data (the Ceres
  // backend's constant-pose residuals). Its camera's intrinsics stay
  // variable if a config image made them so; a camera seen only here is
  // constant.
  void AddPointObservationsOutsideConfig(const point3D_t point3D_id) {
    THROW_CHECK(!config_.IsIgnoredPoint(point3D_id));
    const Point3D& point3D = reconstruction_.Point3D(point3D_id);

    if (options_.min_track_length > 0 &&
        static_cast<int>(point3D.track.Length()) < options_.min_track_length) {
      return;
    }

    PointSlot& point = points_[point3D_id];
    const uint32_t num_config_observations = point.num_observations;
    uint32_t num_config_track_elements = 0;
    for (const TrackElement& track_el : point3D.track.Elements()) {
      const Image& image = reconstruction_.Image(track_el.image_id);
      const Point2D& point2D = image.Point2D(track_el.point2D_idx);
      THROW_CHECK_EQ(point2D.point3D_id, point3D_id);
      if (config_.HasImage(track_el.image_id)) {
        num_config_track_elements += 1;
        continue;
      }

      point.num_observations += 1;
      num_observations_ += 1;

      const FixedImage& fixed = AddFixedImage(image);
      pending_fixed_.push_back(
          PendingFixed{fixed.rig,
                       fixed.index,
                       PointIndex(point3D_id, point),
                       arael::vect2<Scalar>::from_eigen(point2D.xy)});

      if (parameterized_camera_ids_.insert(image.CameraId()).second) {
        config_.SetConstantCamIntrinsics(image.CameraId());
      }
    }
    THROW_CHECK_EQ(num_config_observations, num_config_track_elements)
        << "The images and the track of point " << point3D_id
        << " name different observations";
  }

  template <typename Image, typename CamRef>
  void FillFixedImage(Image img,
                      const CamRef cam_ref,
                      const arael::matrix3d& r,
                      const arael::vect3d& t) {
    img.set_cam(cam_ref);
    img.set_r(r);
    img.set_t(t);
  }

  const FixedImage& AddFixedImage(const Image& image) {
    const auto it = fixed_images_.find(image.ImageId());
    if (it != fixed_images_.end()) {
      return it->second;
    }
    CheckImageConsistency(image);
    CheckImagePose(image);
    const CameraSlot& camera = AddCamera(image);
    // The pose as it is, and not normalized: the reconstruction keeps it.
    const Rigid3d cam_from_world = image.CamFromWorld();
    const arael::matrix3d r = arael::matrix3d::from_eigen(
        cam_from_world.rotation().toRotationMatrix());
    const arael::vect3d t = arael::vect3d::from_eigen(
        Eigen::Vector3d(cam_from_world.translation()));
    FixedImage fixed;
    fixed.rig = camera.rig;
    if (camera.rig) {
      fixed.index = problem_.rig_fixed_images().size();
      FillFixedImage(problem_.rig_fixed_images().push(),
                     problem_.rig_cams().ref_at(camera.index),
                     r,
                     t);
    } else {
      fixed.index = problem_.fixed_images().size();
      FillFixedImage(problem_.fixed_images().push(),
                     problem_.cams().ref_at(camera.index),
                     r,
                     t);
    }
    return fixed_images_.emplace(image.ImageId(), fixed).first->second;
  }

  void ParameterizeCameras() {
    const bool constant_camera = !options_.refine_focal_length &&
                                 !options_.refine_principal_point &&
                                 !options_.refine_extra_params;
    for (const camera_t camera_id : parameterized_camera_ids_) {
      const bool constant =
          constant_camera || config_.HasConstantCamIntrinsics(camera_id);
      const bool focal = !constant && options_.refine_focal_length;
      const bool pp = !constant && options_.refine_principal_point;
      const bool extra = !constant && options_.refine_extra_params;
      const CameraSlot& slot = cameras_.at(camera_id);
      const Camera& camera = reconstruction_.Camera(camera_id);
      const auto parameterize = [&](auto cam) {
        SetIntrinsicsOptimize(cam, camera, focal, pp, extra);
        if (extra) {
          AddExtraParamsPrior(cam, camera);
        }
      };
      if (slot.rig) {
        parameterize(problem_.rig_cams()[slot.index]);
      } else {
        parameterize(problem_.cams()[slot.index]);
      }
    }
  }

  // Adds the Ceres backend's prior on the variable extra parameters of a
  // camera. It is linear, weight * (parameter - target) per row: evaluated at
  // zero, its Jacobian has the weights and its residuals the targets.
  template <typename Cam>
  void AddExtraParamsPrior(Cam cam, const Camera& camera) {
    const size_t num_params = camera.params.size();
    const span<const size_t> extra_idxs = camera.ExtraParamsIdxs();
    std::vector<bool> is_const(num_params, true);
    for (const size_t idx : extra_idxs) {
      is_const[idx] = false;
    }
    const std::unique_ptr<ceres::CostFunction> prior(
        CreateCameraExtraParamsPriorCostFunction(
            camera.model_id,
            camera.width,
            camera.height,
            camera.MeanFocalLength(),
            options_.camera_prior.extra_params_weight,
            is_const,
            /*bounds=*/nullptr));
    if (prior == nullptr) {
      return;
    }
    const std::vector<double> zero(num_params, 0.0);
    const double* parameters = zero.data();
    Eigen::VectorXd residuals(prior->num_residuals());
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        jacobian(prior->num_residuals(), num_params);
    double* jacobian_data = jacobian.data();
    THROW_CHECK(prior->Evaluate(&parameters, residuals.data(), &jacobian_data));
    for (Eigen::Index row = 0; row < residuals.size(); ++row) {
      for (size_t i = 0; i < extra_idxs.size(); ++i) {
        const double weight = jacobian(row, extra_idxs[i]);
        if (weight == 0.0) {
          continue;
        }
        auto extra_prior = cam.extra_priors().push();
        extra_prior.set_index(static_cast<uint32_t>(i));
        extra_prior.set_weight(static_cast<Scalar>(weight));
        extra_prior.set_target(static_cast<Scalar>(-residuals(row) / weight));
        num_extra_params_priors_ += 1;
      }
    }
  }

  void SetRigPoseVariable(const CameraSlot& slot, const bool variable) {
    THROW_CHECK(slot.IsRig());
    SetOptimize(
        problem_.rig_cams()[slot.index].rig_from_cam(), variable, variable);
  }

  void ParameterizeRigsAndFrames() {
    FlatHashSet<rig_t> parameterized_rig_ids;
    FlatHashSet<sensor_t> parameterized_sensor_ids;
    FlatHashSet<frame_t> parameterized_frame_ids;
    for (const image_t image_id : parameterized_image_ids_) {
      const Image& image = reconstruction_.Image(image_id);
      parameterized_rig_ids.insert(image.FramePtr()->RigId());

      const sensor_t sensor_id = image.CameraPtr()->SensorId();
      if (parameterized_sensor_ids.insert(sensor_id).second &&
          !image.IsRefInFrame()) {
        SetRigPoseVariable(
            cameras_.at(image.CameraId()),
            options_.refine_sensor_from_rig &&
                !config_.HasConstantSensorFromRigPose(sensor_id));
      }

      if (parameterized_frame_ids.insert(image.FrameId()).second) {
        const bool variable =
            options_.refine_rig_from_world &&
            !config_.HasConstantRigFromWorldPose(image.FrameId());
        typename M::Pose pose =
            problem_.poses()[frame_poses_.at(image.FrameId())];
        SetOptimize(pose.world_from_rig(),
                    variable && !options_.constant_rig_from_world_rotation,
                    variable);
      }
    }

    // Without the reference sensor in the problem, the other sensors'
    // poses within the rig are not constrained; keep them constant.
    for (const rig_t rig_id : parameterized_rig_ids) {
      const Rig& rig = reconstruction_.Rig(rig_id);
      if (parameterized_sensor_ids.count(rig.RefSensorId()) != 0) {
        continue;
      }
      for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
        if (sensor_id.type != SensorType::CAMERA) {
          continue;
        }
        const auto it = cameras_.find(sensor_id.id);
        if (it != cameras_.end()) {
          SetRigPoseVariable(it->second, false);
        }
      }
    }
  }

  // Whether the observations of the point in the problem are of its track. With
  // observations of another point the numbers can match as well. The tracks of
  // the points in the config are checked already.
  bool HasConsistentTrack(const point3D_t point3D_id) const {
    if (config_.HasVariablePoint(point3D_id) ||
        config_.HasConstantPoint(point3D_id)) {
      return true;
    }
    const PointSlot& point = points_.at(point3D_id);
    if (point.num_observations != point.track_length) {
      return point.num_observations < point.track_length;
    }
    const auto& track_els =
        reconstruction_.Point3D(point3D_id).track.Elements();
    return std::all_of(
        track_els.begin(), track_els.end(), [&](const TrackElement& track_el) {
          if (!config_.HasImage(track_el.image_id)) {
            return false;
          }
          const Image& image = reconstruction_.Image(track_el.image_id);
          return track_el.point2D_idx < image.NumPoints2D() &&
                 image.Point2D(track_el.point2D_idx).point3D_id == point3D_id;
        });
  }

  void CheckTracksAndAddPointsAndObservations() {
    // The first inconsistent point of a range. The tasks return it instead of
    // throwing, as the thread pool ends the program on an exception that is
    // left in it.
    const auto find_inconsistent = [this](const size_t begin,
                                          const size_t end) {
      for (size_t i = begin; i < end; ++i) {
        if (!HasConsistentTrack(point_ids_[i])) {
          return point_ids_[i];
        }
      }
      return kInvalidPoint3DId;
    };
    const auto check = [](const point3D_t inconsistent_point3D_id) {
      THROW_CHECK_EQ(inconsistent_point3D_id, kInvalidPoint3DId)
          << "The images and the track of a point name different observations";
    };

    // On threads, as it mostly waits for the memory of a large reconstruction.
    constexpr size_t kNumPointsPerTask = 10000;
    const size_t num_points = point_ids_.size();
    if (num_points <= kNumPointsPerTask ||
        GetEffectiveNumThreads(options_.arael->num_threads) == 1) {
      check(find_inconsistent(0, num_points));
      AddPointsAndObservations();
      return;
    }
    const int num_tasks = 1 + (num_points - 1) / kNumPointsPerTask;
    const int threads = GetEffectiveNumThreads(options_.arael->num_threads);
    ThreadPool thread_pool(std::min(num_tasks, threads - 1));
    std::vector<std::shared_future<point3D_t>> tasks;
    for (size_t begin = 0; begin < num_points; begin += kNumPointsPerTask) {
      tasks.push_back(
          thread_pool.AddTask(find_inconsistent,
                              begin,
                              std::min(begin + kNumPointsPerTask, num_points)));
    }
    // The workers read the reconstruction, config, point IDs and slots.
    // Only the calling thread touches the model and staging buffers.
    AddPointsAndObservations();
    for (const std::shared_future<point3D_t>& task : tasks) {
      check(task.get());
    }
  }

  void ParameterizePoints() {
    // Per point, whether its position is a parameter, set in one call.
    const auto np = static_cast<uint32_t>(point_ids_.size());
    std::unique_ptr<bool[]> variable(new bool[np]());
    for (uint32_t i = 0; i < np; ++i) {
      const PointSlot& point = points_.at(point_ids_[i]);
      variable[i] = options_.refine_points3D &&
                    point.track_length == point.num_observations;
    }
    for (const point3D_t point3D_id : config_.ConstantPoints()) {
      const auto it = points_.find(point3D_id);
      if (it != points_.end() && it->second.index != PointSlot::kNone) {
        variable[it->second.index] = false;
      }
    }
    THROW_CHECK(problem_.points().set_pos_optimize(0, variable.get(), np));
    has_variable_point_ =
        std::find(variable.get(), variable.get() + np, true) !=
        variable.get() + np;
  }

  // Residuals of the images with at least one variable parameter.
  template <typename ImagesVec, typename CamsVec, typename NumParams>
  void CountImageResiduals(ImagesVec images,
                           CamsVec cams,
                           NumParams num_params,
                           const bool pose_variable,
                           int* num_residuals) {
    for (auto img : images) {
      if (pose_variable || num_params(cams.get(img.cam())) > 0) {
        *num_residuals += 2 * static_cast<int>(img.obs().size());
        continue;
      }
      for (auto obs : img.obs()) {
        if (problem_.points().get(obs.point()).pos_optimize()) {
          *num_residuals += 2;
        }
      }
    }
  }

  // Residuals with at least one variable parameter, and the variable
  // parameters, in the counting of the Ceres backend's reduced problem.
  void CountResidualsAndParameters(AraelBundleAdjustmentSummary* summary) {
    int* num_residuals = &summary->num_residuals;
    int* num_parameters = &summary->num_effective_parameters;

    const auto num_cam_params = [](auto cam) {
      return NumIntrinsicParams(cam);
    };
    const auto num_rig_cam_params = [](auto cam) {
      return NumRigCamParams(cam);
    };
    for (auto cam : problem_.cams()) {
      *num_parameters += num_cam_params(cam);
    }
    for (auto cam : problem_.rig_cams()) {
      *num_parameters += num_rig_cam_params(cam);
    }
    for (auto point : problem_.points()) {
      *num_parameters += 3 * point.pos_optimize();
    }

    for (auto pose : problem_.poses()) {
      const int num = NumPoseParams(pose.world_from_rig());
      *num_parameters += num;
      const bool pose_variable = num > 0;
      CountImageResiduals(pose.images(),
                          problem_.cams(),
                          num_cam_params,
                          pose_variable,
                          num_residuals);
      CountImageResiduals(pose.rig_images(),
                          problem_.rig_cams(),
                          num_rig_cam_params,
                          pose_variable,
                          num_residuals);
    }

    CountImageResiduals(problem_.fixed_images(),
                        problem_.cams(),
                        num_cam_params,
                        /*pose_variable=*/false,
                        num_residuals);
    // The pose of a fixed image holds its camera's pose within the rig.
    CountImageResiduals(problem_.rig_fixed_images(),
                        problem_.rig_cams(),
                        num_cam_params,
                        /*pose_variable=*/false,
                        num_residuals);
    summary->num_reprojection_observations = *num_residuals / 2;
    *num_residuals +=
        static_cast<int>(3 * num_position_priors_ + num_extra_params_priors_);
    // Without its rig's reference camera, a camera's pose within the rig became
    // constant after its priors were added.
    for (auto prior : problem_.rig_priors()) {
      if (NumPoseParams(problem_.poses().get(prior.pose()).world_from_rig()) ==
              0 &&
          NumPoseParams(problem_.rig_cams().get(prior.cam()).rig_from_cam()) ==
              0) {
        *num_residuals -= 3;
      }
    }
  }

  void FillSummary(const typename M::LmResult& result,
                   AraelBundleAdjustmentSummary* summary) const {
    if (const auto plan = result.plan()) {
      summary->linear_solver = DescribePlan(*plan, *options_.arael);
    }
    if (const auto gpu = result.gpu()) {
      summary->gpu = DescribeGpu(*gpu);
    }
    summary->num_iterations = static_cast<int>(result.iterations);
    summary->num_accepted_iterations =
        static_cast<int>(result.accepted_iterations);
    // arael sums rho(|r|^2) without Ceres' 1/2.
    summary->initial_cost = 0.5 * result.start_cost;
    summary->final_cost = 0.5 * result.end_cost;
  }

  // Writes the solve's result to the reconstruction, or returns false and
  // writes nothing if it is not finite. Only what the solve could have moved is
  // written: a constant parameter keeps the reconstruction's value.
  bool WriteBack() {
    // The points' positions and flags, read in one call each.
    const auto np = static_cast<uint32_t>(point_ids_.size());
    std::vector<arael::vect3d> pos(np);
    std::unique_ptr<bool[]> variable(new bool[np]());
    THROW_CHECK(problem_.points().get_pos(0, pos.data(), np));
    THROW_CHECK(problem_.points().get_pos_optimize(0, variable.get(), np));
    if (!internal::HasFiniteAraelParameters(problem_, pos)) {
      return false;
    }

    has_discarded_steps_ = false;
    for (const auto& [frame_id, index] : frame_poses_) {
      GetInverse(problem_.poses()[index].world_from_rig(),
                 reconstruction_.Frame(frame_id).RigFromWorld());
    }

    for (const auto& [camera_id, slot] : cameras_) {
      Camera& camera = reconstruction_.Camera(camera_id);
      if (slot.rig) {
        auto cam = problem_.rig_cams()[slot.index];
        GetIntrinsics(cam, camera);
        GetInverse(
            cam.rig_from_cam(),
            reconstruction_.Rig(slot.rig_id).SensorFromRig(slot.sensor_id));
      } else {
        GetIntrinsics(problem_.cams()[slot.index], camera);
      }
    }

    for (uint32_t i = 0; i < np; ++i) {
      if (variable[i]) {
        reconstruction_.Point3D(point_ids_[i]).xyz = pos[i].to_eigen();
      }
    }
    return true;
  }

  Reconstruction& reconstruction_;
  // The frame the model is in, with position priors in use; empty
  // otherwise, when it is the reconstruction's own.
  std::optional<Sim3d> normalized_from_metric_;
  typename M::Problem problem_;

  // References to the slots are held while others are added.
  NodeHashMap<camera_t, CameraSlot> cameras_;
  FlatHashMap<frame_t, uint32_t> frame_poses_;
  NodeHashMap<image_t, FixedImage> fixed_images_;
  std::vector<point3D_t> point_ids_;
  FlatHashMap<point3D_t, PointSlot> points_;

  std::set<camera_t> parameterized_camera_ids_;
  std::set<image_t> parameterized_image_ids_;
  size_t num_observations_ = 0;
  size_t num_position_priors_ = 0;
  size_t num_extra_params_priors_ = 0;
  // Whether the model holds steps of a failed solve that the reconstruction
  // does not have.
  bool has_discarded_steps_ = false;
  bool has_variable_point_ = false;

  // What the construction collects before AddPointsAndObservations adds
  // it: per image, where it is and its run of obs_point_ / obs_px_; the
  // observations through fixed images; per point index, its position.
  struct PendingImage {
    bool rig = false;
    uint32_t pose = 0;
    uint32_t slot = 0;
    size_t begin = 0;
    size_t end = 0;
  };
  struct PendingFixed {
    bool rig = false;
    uint32_t index = 0;
    uint32_t point = 0;
    arael::vect2<Scalar> px;
  };
  std::vector<PendingImage> pending_images_;
  std::vector<PendingFixed> pending_fixed_;
  std::vector<uint32_t> obs_point_;
  std::vector<arael::vect2<Scalar>> obs_px_;
  std::vector<arael::vect3d> point_pos_;
};

}  // namespace

const std::vector<AraelGpu>& AraelAvailableGpus() {
  static const std::vector<AraelGpu> gpus = [] {
    SendAraelLogToColmap();
    std::vector<AraelGpu> gpus;
    for (const arael::GpuInfo& device :
         colmap_arael::ba_problem::available_gpus()) {
      AraelGpu gpu;
      switch (device.backend) {
        case arael::GpuBackend::Cuda:
          gpu = AraelGpu::CUDA;
          break;
        case arael::GpuBackend::Hip:
          gpu = AraelGpu::HIP;
          break;
        case arael::GpuBackend::Metal:
          gpu = AraelGpu::METAL;
          break;
        default:
          continue;
      }
      if (std::find(gpus.begin(), gpus.end(), gpu) == gpus.end()) {
        gpus.push_back(gpu);
      }
    }
    return gpus;
  }();
  return gpus;
}

bool IsAraelAvailable() { return true; }

bool IsAraelF32Available() {
#ifdef ARAEL_F32_ENABLED
  return true;
#else
  return false;
#endif
}

namespace {

// The scalar a solve with these options computes in, F64 or F32
// (AraelBundleAdjustmentOptions::precision).
AraelPrecision ResolveAraelPrecision(
    const AraelBundleAdjustmentOptions& options) {
  if (options.precision != AraelPrecision::AUTO) {
    return options.precision;
  }
  if (!IsAraelF32Available() || options.mixed_precision ||
      options.schur_solve == AraelSchurSolve::ITERATIVE_IMPLICIT ||
      ResolveGpu(options).first == arael::GpuBackend::None) {
    return AraelPrecision::F64;
  }
  return AraelPrecision::F32;
}

}  // namespace

bool AraelGpuCanAssemble(const AraelBundleAdjustmentOptions& options) {
  const arael::GpuBackend backend = ResolveGpu(options).first;
  return backend != arael::GpuBackend::None &&
         (ResolveAraelPrecision(options) == AraelPrecision::F32 ||
          arael::has_f64(backend));
}

std::unique_ptr<BundleAdjuster> CreateDefaultAraelBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  THROW_CHECK(THROW_CHECK_NOTNULL(options.arael)->Check());
  THROW_CHECK(options.camera_bounds.mode != CameraParamBoundsMode::ON)
      << "arael does not support camera parameter bounds";
  if (ResolveAraelPrecision(*options.arael) == AraelPrecision::F32) {
#ifdef ARAEL_F32_ENABLED
    if (options.arael->precision == AraelPrecision::AUTO) {
      LOG_FIRST_N(INFO, 1) << "arael bundle adjustment: solves on the GPU run "
                              "in f32 (BundleAdjustmentArael.precision AUTO)";
    }
    return std::make_unique<AraelBundleAdjuster<ModelF32>>(
        options, config, reconstruction, priors);
#else
    // The options ask for what this build does not have: an error of the
    // configuration, as a GPU runtime that is not compiled in.
    LOG(FATAL_THROW) << "arael bundle adjustment: the single-precision model "
                        "(BundleAdjustmentArael.precision F32) is not "
                        "available: the build includes it with -DARAEL_F32=ON";
#endif
  }
  return std::make_unique<AraelBundleAdjuster<ModelF64>>(
      options, config, reconstruction, priors);
}

#else  // ARAEL_ENABLED

bool IsAraelAvailable() { return false; }

bool IsAraelF32Available() { return false; }

const std::vector<AraelGpu>& AraelAvailableGpus() {
  static const std::vector<AraelGpu> gpus;
  return gpus;
}

bool AraelGpuCanAssemble(const AraelBundleAdjustmentOptions&) { return false; }

std::unique_ptr<BundleAdjuster> CreateDefaultAraelBundleAdjuster(
    const BundleAdjustmentOptions&,
    const BundleAdjustmentConfig&,
    Reconstruction&,
    const BundleAdjustmentPriors&) {
  LOG(FATAL_THROW)
      << "arael BA backend selected but COLMAP was built without "
         "ARAEL_ENABLED; rebuild with -DARAEL_ENABLED=ON to use it";
  return nullptr;
}

#endif  // ARAEL_ENABLED

}  // namespace colmap
