// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls_solver.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cunls/common/cuda_stream.h>
#include <cunls/common/device_vector.h>
#include <cunls/factor/sized_factor_batch.h>
#include <cunls/minimizer/problem/problem.h>
#include <cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h>
#include <cunls/state/sized_state_batch.h>
#include <cunls/state/vector_state_batch.h>

namespace colmap::cunls_solver {
namespace {

// cuNLS Schur requires the same tangent size for every retained block
// connected to a point. Pad the four intrinsics to six Jacobian columns.
// The last *ambient* entry of each block holds its active-parameter mask.
constexpr int kPoseSize = 13;
constexpr int kCameraSize = 5;
constexpr int kTangentSize = 6;
constexpr int kJacobianCols = 2 * kTangentSize + 3;
constexpr int kThreads = 128;

int NumBlocks(const size_t size) {
  return static_cast<int>((size + kThreads - 1) / kThreads);
}

void CheckCuda(const cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(const int device) {
    CheckCuda(cudaGetDevice(&previous_));
    if (device != previous_) {
      const cudaError_t status = cudaSetDevice(device);
      if (status != cudaSuccess) {
        // Clear the thread's sticky CUDA error so callers that catch the
        // exception do not observe a stale invalid-device error later.
        cudaGetLastError();
        CheckCuda(status);
      }
    }
  }
  ~DeviceGuard() { cudaSetDevice(previous_); }

 private:
  int previous_;
};

// Product manifold: R' = exp(omega) R, t' = t + dt.
// Pose mask bits: bit 0 = refine rotation, bit 1 = refine translation.
__device__ void PosePlus(const float* pose, const float* delta, float* out) {
  const int mask = static_cast<int>(pose[12]);
  if (mask & 1) {
    const float x = delta[0], y = delta[1], z = delta[2];
    const float sq = x * x + y * y + z * z;
    const float theta = sqrtf(sq);
    const float a = sq < 1e-4f ? 1 - sq / 6 : sinf(theta) / theta;
    const float b = sq < 1e-4f ? 0.5f - sq / 24 : (1 - cosf(theta)) / sq;
    for (int i = 0; i < 3; ++i) {
      const float u = pose[i], v = pose[i + 4], w = pose[i + 8];
      const float dx = y * w - z * v;
      const float dy = z * u - x * w;
      const float dz = x * v - y * u;
      out[i] = u + a * dx + b * (y * dz - z * dy);
      out[i + 4] = v + a * dy + b * (z * dx - x * dz);
      out[i + 8] = w + a * dz + b * (x * dy - y * dx);
    }
  } else {
    for (int i = 0; i < 12; ++i) {
      out[i] = pose[i];
    }
  }
  const bool refine_translation = (mask & 2) != 0;
  for (int i = 0; i < 3; ++i) {
    out[4 * i + 3] = pose[4 * i + 3] + (refine_translation ? delta[3 + i] : 0);
  }
  out[12] = pose[12];
}

template <int Size>
__global__ void PlusKernel(const float* states,
                           const float* deltas,
                           float* output,
                           const size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float* state = states + i * Size;
  const float* delta = deltas + i * kTangentSize;
  float* out = output + i * Size;
  if constexpr (Size == kPoseSize) {
    PosePlus(state, delta, out);
  } else {
    const int mask = static_cast<int>(state[4]);
    for (int j = 0; j < 4; ++j) {
      out[j] = state[j] + ((mask & (1 << j)) ? delta[j] : 0);
    }
    out[4] = state[4];
  }
}

template <int Size>
class MaskedStates final : public cunls::SizedStateBatch<Size, kTangentSize> {
 public:
  using cunls::SizedStateBatch<Size, kTangentSize>::SizedStateBatch;

  void Plus(const float* states,
            const float* deltas,
            float* output,
            cudaStream_t stream,
            const size_t replicas) override {
    const size_t count = this->NumActiveStates() * replicas;
    if (count > 0) {
      PlusKernel<Size><<<NumBlocks(count), kThreads, 0, stream>>>(
          states, deltas, output, count);
      CheckCuda(cudaGetLastError());
    }
  }
};

__global__ void ReprojectionKernel(const float* xy,
                                   const size_t num_observations,
                                   const int* ids,
                                   const size_t count,
                                   const float* const* states,
                                   float* residuals,
                                   float* jacobians) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const size_t obs = ids ? ids[i] : i % num_observations;
  const float* pose = states[3 * i];
  const float* camera = states[3 * i + 1];
  const float* point = states[3 * i + 2];

  float rotated[3];
  for (int d = 0; d < 3; ++d) {
    const float* row = pose + 4 * d;
    rotated[d] = row[0] * point[0] + row[1] * point[1] + row[2] * point[2];
  }
  auto zero_outputs = [&]() {
    if (residuals) {
      residuals[2 * i] = residuals[2 * i + 1] = 0;
    }
    if (jacobians) {
      for (int j = 0; j < 2 * kJacobianCols; ++j) {
        jacobians[2 * i * kJacobianCols + j] = 0;
      }
    }
  };

  // Use an FP32-safe depth floor in normalized scene coordinates and cap
  // Jacobian magnitude below sqrt(FLT_MAX) so J^T J cannot overflow to Inf.
  constexpr float kMinDepth = 1e-6f;
  constexpr float kMaxGrad = 1e15f;
  const float depth = rotated[2] + pose[11];
  if (!(depth >= kMinDepth)) {
    zero_outputs();
    return;
  }

  const float u = (rotated[0] + pose[3]) / depth;
  const float v = (rotated[1] + pose[7]) / depth;
  const float f = camera[0], k = camera[3];
  const float r2 = u * u + v * v;
  const float radial = 1 + k * r2;
  const float rx = f * (u * radial) + (camera[1] - xy[2 * obs]);
  const float ry = f * (v * radial) + (camera[2] - xy[2 * obs + 1]);
  if (!isfinite(rx) || !isfinite(ry)) {
    zero_outputs();
    return;
  }
  if (residuals) {
    residuals[2 * i] = rx;
    residuals[2 * i + 1] = ry;
  }
  if (!jacobians) {
    return;
  }

  const int pose_mask = static_cast<int>(pose[12]);
  const int camera_mask = static_cast<int>(camera[4]);
  const bool refine_rot = (pose_mask & 1) != 0;
  const bool refine_trans = (pose_mask & 2) != 0;
  for (int row = 0; row < 2; ++row) {
    float* jac = jacobians + (2 * i + row) * kJacobianCols;
    // For g = d(pixel)/d(camera point), the three geometric blocks are
    // (R * point) x g, g and R^T * g, respectively.
    const float coord = row == 0 ? u : v;
    const float du = f * ((row == 0 ? radial : 0) + 2 * k * coord * u) / depth;
    const float dv = f * ((row == 1 ? radial : 0) + 2 * k * coord * v) / depth;
    const float g[3] = {du, dv, -(du * u + dv * v)};
    const float max_g = fmaxf(fabsf(g[0]), fmaxf(fabsf(g[1]), fabsf(g[2])));
    if (!isfinite(max_g) || max_g > kMaxGrad) {
      for (int j = 0; j < kJacobianCols; ++j) {
        jac[j] = 0;
      }
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      const int a = (d + 1) % 3, b = (d + 2) % 3;
      jac[d] = refine_rot ? rotated[a] * g[b] - rotated[b] * g[a] : 0;
      jac[d + 3] = refine_trans ? g[d] : 0;
      jac[2 * kTangentSize + d] =
          g[0] * pose[d] + g[1] * pose[d + 4] + g[2] * pose[d + 8];
    }
    float* intrinsics = jac + kTangentSize;
    intrinsics[0] = (camera_mask & 1) ? coord * radial : 0;
    intrinsics[1] = (camera_mask & 2) && row == 0 ? 1 : 0;
    intrinsics[2] = (camera_mask & 4) && row == 1 ? 1 : 0;
    intrinsics[3] = (camera_mask & 8) ? f * coord * r2 : 0;
    intrinsics[4] = intrinsics[5] = 0;
  }
}

class Reprojections final
    : public cunls::SizedFactorBatch<2, kTangentSize, kTangentSize, 3> {
 public:
  Reprojections(const float* xy, const size_t count)
      : SizedFactorBatch(count), xy_(xy) {
    SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = NumActiveFactors();
    }
    ReprojectionKernel<<<NumBlocks(count), kThreads, 0, stream>>>(
        xy_, NumActiveFactors(), ids, count, states, residuals, jacobians);
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const float* xy_;
};

// One Gaussian prior per *shared*, variable distortion coefficient.
__global__ void PriorKernel(const float weight,
                            const size_t count,
                            const float* const* states,
                            float* residuals,
                            float* jacobians) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  if (residuals) {
    residuals[i] = weight * states[i][3];
  }
  if (jacobians) {
    for (int j = 0; j < kTangentSize; ++j) {
      jacobians[i * kTangentSize + j] = j == 3 ? weight : 0;
    }
  }
}

class DistortionPriors final : public cunls::SizedFactorBatch<1, kTangentSize> {
 public:
  DistortionPriors(const float weight, const size_t count)
      : SizedFactorBatch(count), weight_(weight) {
    SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int*,
                size_t count) const override {
    if (!count) {
      count = NumActiveFactors();
    }
    PriorKernel<<<NumBlocks(count), kThreads, 0, stream>>>(
        weight_, count, states, residuals, jacobians);
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const float weight_;
};

float ToFloat(const double value) {
  if (!std::isfinite(value) || std::abs(value) > FLT_MAX) {
    throw std::invalid_argument("Parameter outside cuNLS FP32 range");
  }
  return static_cast<float>(value);
}

template <size_t N>
void Append(const std::array<double, N>& input, std::vector<float>& output) {
  for (const double value : input) {
    output.push_back(ToFloat(value));
  }
}

// cuNLS does not own the device states or constant indices.
template <typename Batch>
struct StateStorage {
  StateStorage(const std::vector<float>& values,
               const std::vector<int>& fixed,
               const size_t count)
      : device_values(values),
        device_fixed(fixed),
        batch(device_values.data(), count, device_fixed.data(), fixed.size()) {
    batch.SetNumActiveStates(count, fixed.size());
  }

  void Download(std::vector<float>& values) const {
    device_values.CopyToHost(values.data(), values.size());
    for (const float value : values) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("Non-finite optimized cuNLS state");
      }
    }
  }

  cunls::DeviceVector<float> device_values;
  cunls::DeviceVector<int> device_fixed;
  Batch batch;
};

// Preserve the original doubles for unchanged values. A rotation must be
// either replaced or retained in full, not rounded entry by entry.
void Unpack(const std::vector<float>& poses,
            const std::vector<float>& cameras,
            const std::vector<float>& points,
            Scene& scene) {
  auto update = [](double& value, const float result) {
    if (static_cast<float>(value) != result) {
      value = result;
    }
  };
  for (size_t i = 0; i < scene.poses.size(); ++i) {
    Pose& pose = scene.poses[i];
    const float* out = poses.data() + kPoseSize * i;
    bool changed = false;
    for (int j = 0; j < 12; ++j) {
      if (j % 4 != 3 && static_cast<float>(pose.matrix[j]) != out[j]) {
        changed = true;
      }
    }
    for (int j = 0; j < 3; ++j) {
      if (pose.refine_rotation && changed) {
        std::copy_n(out + 4 * j, 3, pose.matrix.data() + 4 * j);
      }
      if (pose.refine_translation) {
        update(pose.matrix[4 * j + 3], out[4 * j + 3]);
      }
    }
  }
  for (size_t i = 0; i < scene.cameras.size(); ++i) {
    Camera& camera = scene.cameras[i];
    for (int j = 0; j < 4; ++j) {
      if (camera.refine[j]) {
        update(camera.params[j], cameras[kCameraSize * i + j]);
      }
    }
  }
  for (size_t i = 0; i < scene.points.size(); ++i) {
    if (!scene.points[i].fixed) {
      for (int j = 0; j < 3; ++j) {
        update(scene.points[i].xyz[j], points[3 * i + j]);
      }
    }
  }
}

void SolveImpl(const SolveOptions& options, Scene& scene, SolveResult& result) {
  const size_t np = scene.poses.size();
  const size_t nc = scene.cameras.size();
  const size_t nx = scene.points.size();
  const size_t no = scene.observations.size();
  if (!np || !nc || !nx || !no || options.max_iterations <= 0 ||
      !std::isfinite(options.extra_params_weight) ||
      options.extra_params_weight < 0) {
    throw std::invalid_argument("Invalid cuNLS graph or solver options");
  }
  if (np > INT_MAX / kPoseSize || nc > INT_MAX / kTangentSize ||
      nx > INT_MAX / 3 || no > INT_MAX / (2 * kJacobianCols)) {
    throw std::invalid_argument("Graph exceeds cuNLS 32-bit indexing");
  }

  std::vector<float> poses, cameras, points, xy;
  std::vector<int> fixed_poses, fixed_cameras, fixed_points, indices, priors;
  poses.reserve(np * kPoseSize);
  cameras.reserve(nc * kCameraSize);
  points.reserve(nx * 3);
  xy.reserve(no * 2);
  indices.reserve(no * 3);

  for (int i = 0; i < static_cast<int>(np); ++i) {
    const Pose& pose = scene.poses[i];
    const int mask =
        (pose.refine_rotation ? 1 : 0) | (pose.refine_translation ? 2 : 0);
    if (!mask) {
      fixed_poses.push_back(i);
    }
    Append(pose.matrix, poses);
    poses.push_back(static_cast<float>(mask));
  }
  const float weight = ToFloat(options.extra_params_weight);
  for (int i = 0; i < static_cast<int>(nc); ++i) {
    const Camera& camera = scene.cameras[i];
    int mask = 0;
    for (int j = 0; j < 4; ++j) {
      if (camera.refine[j]) {
        mask |= 1 << j;
      }
    }
    if (!mask) {
      fixed_cameras.push_back(i);
    }
    if (camera.refine[3] && weight > 0) {
      priors.push_back(i);
    }
    Append(camera.params, cameras);
    cameras.push_back(static_cast<float>(mask));
  }
  for (int i = 0; i < static_cast<int>(nx); ++i) {
    const Point& point = scene.points[i];
    if (point.fixed) {
      fixed_points.push_back(i);
    }
    Append(point.xyz, points);
  }
  for (const auto& obs : scene.observations) {
    if (static_cast<size_t>(obs.pose) >= np ||
        static_cast<size_t>(obs.camera) >= nc ||
        static_cast<size_t>(obs.point) >= nx) {
      throw std::invalid_argument("Observation index outside cuNLS graph");
    }
    indices.insert(indices.end(), {obs.pose, obs.camera, obs.point});
    xy.push_back(ToFloat(obs.x));
    xy.push_back(ToFloat(obs.y));
  }

  DeviceGuard guard(options.device);
  cunls::CudaStream stream(true);
  StateStorage<MaskedStates<kPoseSize>> pose_states(poses, fixed_poses, np);
  StateStorage<MaskedStates<kCameraSize>> camera_states(
      cameras, fixed_cameras, nc);
  StateStorage<cunls::VectorStateBatch<3>> point_states(
      points, fixed_points, nx);
  cunls::DeviceVector<int> device_indices(indices), device_priors(priors);
  cunls::DeviceVector<float> device_xy(xy);
  Reprojections reprojections(device_xy.data(), no);
  DistortionPriors distortion_priors(weight, priors.size());
  cunls::Problem problem;
  problem.AddStateBatch(&pose_states.batch);
  problem.AddStateBatch(&camera_states.batch);
  problem.AddStateBatch(&point_states.batch);
  problem.AddFactorBatch(
      &reprojections,
      {&pose_states.batch, &camera_states.batch, &point_states.batch},
      device_indices.data());
  if (!priors.empty()) {
    problem.AddFactorBatch(
        &distortion_priors,
        std::vector<cunls::StateBatch*>{&camera_states.batch},
        device_priors.data());
  }
  problem.CheckSizes();

  cunls::LevenbergMarquardtMinimizerOptions lm_options;
  auto& base = lm_options.base_options;
  base.max_num_iterations = options.max_iterations;
  base.state_tolerance = 1e-12f;
  base.cost_tolerance = 1e-10f;
  base.column_scaling = cunls::ColumnScaling::HessianDiagonal;
  base.disable_safety_checks = false;
  lm_options.relative_reduction_tolerance = 1e-7f;
  // When either side is entirely fixed there is no Schur partition.
  if (fixed_points.size() < nx &&
      (fixed_poses.size() < np || fixed_cameras.size() < nc)) {
    problem.SetEliminatedStateBatches({&point_states.batch});
    base.linear_system = cunls::LinearSystemType::SchurComplement;
  }

  cunls::LevenbergMarquardtMinimizer lm(lm_options);
  const auto summary = lm.Minimize(stream.GetStream(), problem);
  CheckCuda(cudaStreamSynchronize(stream.GetStream()));
  result.iterations = static_cast<int>(summary.num_iterations);
  result.initial_cost = summary.initial_cost;
  result.final_cost = summary.final_cost;
  result.converged = summary.Converged();
  result.message = std::string(cunls::ToString(summary.termination_reason)) +
                   ": " + summary.message;
  if (!result.converged &&
      summary.termination_reason != cunls::TerminationReason::MaxIterations) {
    return;
  }
  if (!std::isfinite(result.initial_cost) ||
      !std::isfinite(result.final_cost) || result.final_cost < 0 ||
      result.final_cost > result.initial_cost) {
    throw std::runtime_error("Non-finite or increased cuNLS objective");
  }
  pose_states.Download(poses);
  camera_states.Download(cameras);
  point_states.Download(points);
  Unpack(poses, cameras, points, scene);
  result.success = true;
}

}  // namespace

SolveResult Solve(const SolveOptions& options, Scene& scene) {
  SolveResult result;
  try {
    SolveImpl(options, scene, result);
  } catch (const std::exception& e) {
    result.message = e.what();
  }
  return result;
}

}  // namespace colmap::cunls_solver
