// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls_solver.h"
#include "colmap/estimators/loss_function_kernels.h"
#include "colmap/sensor/models/projection_kernels.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cunls/common/cuda_stream.h>
#include <cunls/common/device_vector.h>
#include <cunls/factor/sized_factor_batch.h>
#include <cunls/minimizer/constrained/augmented_lagrangian_minimizer.h>
#include <cunls/minimizer/problem/problem.h>
#include <cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h>
#include <cunls/robustifier/cauchy_loss_function_batch.h>
#include <cunls/robustifier/huber_loss_function_batch.h>
#include <cunls/robustifier/loss_function_batch.h>
#include <cunls/robustifier/scaled_loss_function_batch.h>
#include <cunls/robustifier/soft_lone_loss_function_batch.h>
#include <cunls/robustifier/trivial_loss_function_batch.h>
#include <cunls/state/sized_state_batch.h>
#include <cunls/state/vector_state_batch.h>

namespace colmap::cunls_solver {
namespace {

// cuNLS Schur requires the same tangent size for every retained block
// connected to a point. Select 6-DOF blocks whenever all cameras have <=6
// parameters (zero pose padding), and 9-DOF blocks when any camera has >6
// parameters (12- and 16-parameter models split across two 9-DOF blocks of
// 8 active parameter slots each).
constexpr int kPoseSize = 13;
constexpr int kBlockParams = 8;
constexpr int kThreads = 128;

// FP32-safe depth floor in normalized scene coordinates and gradient magnitude
// cap below sqrt(FLT_MAX) so J^T J cannot overflow to Inf.
constexpr float kMinDepth = 1e-6f;
constexpr float kMaxGrad = 1e15f;

constexpr bool IsExtendedModel(const CameraModel model) {
  return model == CameraModel::kFullOpenCV ||
         model == CameraModel::kThinPrismFisheye ||
         model == CameraModel::kRadTanThinPrismFisheye;
}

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
    const float a = sq < 1e-4f ? 1.0f - sq / 6.0f : sinf(theta) / theta;
    const float b = sq < 1e-4f ? 0.5f - sq / 24.0f : (1.0f - cosf(theta)) / sq;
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

template <int Tangent>
__global__ void PosePlusKernel(const float* states,
                               const float* deltas,
                               float* output,
                               const size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  PosePlus(
      states + i * kPoseSize, deltas + i * Tangent, output + i * kPoseSize);
}

template <int Tangent>
class MaskedPoseStates final
    : public cunls::SizedStateBatch<kPoseSize, Tangent> {
 public:
  using cunls::SizedStateBatch<kPoseSize, Tangent>::SizedStateBatch;

  void Plus(const float* states,
            const float* deltas,
            float* output,
            cudaStream_t stream,
            const size_t replicas) override {
    const size_t count = this->NumActiveStates() * replicas;
    if (count > 0) {
      PosePlusKernel<Tangent><<<NumBlocks(count), kThreads, 0, stream>>>(
          states, deltas, output, count);
      CheckCuda(cudaGetLastError());
    }
  }
};

template <int Tangent>
__global__ void CameraPlusKernel(const float* states,
                                 const float* deltas,
                                 float* output,
                                 const int* masks,
                                 const float* lower,
                                 const float* upper,
                                 const size_t num_states,
                                 const size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const size_t s = i % num_states;
  const int mask = masks[s];
  const float* state = states + i * Tangent;
  const float* delta = deltas + i * Tangent;
  float* out = output + i * Tangent;
  for (int j = 0; j < Tangent; ++j) {
    if (mask & (1 << j)) {
      float val = state[j] + delta[j];
      if (lower != nullptr) {
        const size_t b = s * Tangent + j;
        val = fminf(fmaxf(val, lower[b]), upper[b]);
      }
      out[j] = val;
    } else {
      out[j] = state[j];
    }
  }
}

template <int Tangent>
class MaskedCameraStates final
    : public cunls::SizedStateBatch<Tangent, Tangent>,
      public cunls::BoxBoundedStates {
 public:
  MaskedCameraStates(const float* device_ptr,
                     const size_t capacity,
                     const int* const_ids,
                     const size_t const_capacity,
                     const int* masks,
                     const float* lower,
                     const float* upper)
      : cunls::SizedStateBatch<Tangent, Tangent>(
            device_ptr, capacity, const_ids, const_capacity),
        masks_(masks),
        lower_(lower),
        upper_(upper) {}

  void Plus(const float* states,
            const float* deltas,
            float* output,
            cudaStream_t stream,
            const size_t replicas) override {
    const size_t n = this->NumActiveStates();
    const size_t count = n * replicas;
    if (count > 0) {
      CameraPlusKernel<Tangent><<<NumBlocks(count), kThreads, 0, stream>>>(
          states, deltas, output, masks_, lower_, upper_, n, count);
      CheckCuda(cudaGetLastError());
    }
  }

  void PlusIgnoringBounds(const float* states,
                          const float* deltas,
                          float* output,
                          cudaStream_t stream) override {
    const size_t n = this->NumActiveStates();
    if (n > 0) {
      CameraPlusKernel<Tangent><<<NumBlocks(n), kThreads, 0, stream>>>(
          states, deltas, output, masks_, nullptr, nullptr, n, n);
      CheckCuda(cudaGetLastError());
    }
  }

  const float* LowerBounds() const override { return lower_; }
  const float* UpperBounds() const override { return upper_; }

 private:
  const int* masks_;
  const float* lower_;
  const float* upper_;
};

template <CameraModel M>
__device__ __forceinline__ constexpr int CameraModelNumParams() {
  if constexpr (M == CameraModel::kEquirectangular) {
    return 2;
  } else if constexpr (M == CameraModel::kSimplePinhole ||
                       M == CameraModel::kSimpleFisheye) {
    return 3;
  } else if constexpr (M == CameraModel::kPinhole ||
                       M == CameraModel::kSimpleRadial ||
                       M == CameraModel::kSimpleRadialFisheye ||
                       M == CameraModel::kSimpleDivision ||
                       M == CameraModel::kFisheye) {
    return 4;
  } else if constexpr (M == CameraModel::kRadial ||
                       M == CameraModel::kRadialFisheye ||
                       M == CameraModel::kDivision || M == CameraModel::kFOV ||
                       M == CameraModel::kSkewedPinhole) {
    return 5;
  } else if constexpr (M == CameraModel::kEUCM) {
    return 6;
  } else if constexpr (M == CameraModel::kOpenCV ||
                       M == CameraModel::kOpenCVFisheye) {
    return 8;
  } else if constexpr (M == CameraModel::kFullOpenCV ||
                       M == CameraModel::kThinPrismFisheye) {
    return 12;
  } else if constexpr (M == CameraModel::kRadTanThinPrismFisheye) {
    return 16;
  }
  return 0;
}

// Projects camera-frame point `cam` using the shared host/device scalar kernels
// in colmap/sensor/models/projection_kernels.h and computes pixel residual +
// analytic Jacobians w.r.t. camera point (`g_cam[2][3]`) and camera parameters
// (`j_cam[2][kMaxCameraParams]`).
template <CameraModel M>
__device__ __forceinline__ bool ProjectWithJac(const float* p,
                                               const float cam[3],
                                               const float ox,
                                               const float oy,
                                               float* rx,
                                               float* ry,
                                               float g_cam[2][3],
                                               float j_cam[2][kMaxCameraParams],
                                               const bool need_jac) {
  constexpr int kNumParams = CameraModelNumParams<M>();
  float j_params_flat[2 * kNumParams];
  float j_uvw_flat[6];
  float* j_params_ptr = need_jac ? j_params_flat : nullptr;
  float* j_uvw_ptr = need_jac ? j_uvw_flat : nullptr;
  float px = 0.0f;
  float py = 0.0f;
  bool ok = false;

  if constexpr (M == CameraModel::kSimplePinhole) {
    ok = camera_kernels::SimplePinholeImgFromCamWithJac<float>(p,
                                                               cam[0],
                                                               cam[1],
                                                               cam[2],
                                                               &px,
                                                               &py,
                                                               j_params_ptr,
                                                               j_uvw_ptr,
                                                               true,
                                                               kMinDepth);
  } else if constexpr (M == CameraModel::kPinhole) {
    ok = camera_kernels::PinholeImgFromCamWithJac<float>(p,
                                                         cam[0],
                                                         cam[1],
                                                         cam[2],
                                                         &px,
                                                         &py,
                                                         j_params_ptr,
                                                         j_uvw_ptr,
                                                         true,
                                                         kMinDepth);
  } else if constexpr (M == CameraModel::kSimpleRadial) {
    ok = camera_kernels::SimpleRadialImgFromCamWithJac<float>(p,
                                                              cam[0],
                                                              cam[1],
                                                              cam[2],
                                                              &px,
                                                              &py,
                                                              j_params_ptr,
                                                              j_uvw_ptr,
                                                              true,
                                                              kMinDepth);
  } else if constexpr (M == CameraModel::kRadial) {
    ok = camera_kernels::RadialImgFromCamWithJac<float>(p,
                                                        cam[0],
                                                        cam[1],
                                                        cam[2],
                                                        &px,
                                                        &py,
                                                        j_params_ptr,
                                                        j_uvw_ptr,
                                                        true,
                                                        kMinDepth);
  } else if constexpr (M == CameraModel::kOpenCV) {
    ok = camera_kernels::OpenCVImgFromCamWithJac<float>(p,
                                                        cam[0],
                                                        cam[1],
                                                        cam[2],
                                                        &px,
                                                        &py,
                                                        j_params_ptr,
                                                        j_uvw_ptr,
                                                        true,
                                                        kMinDepth);
  } else if constexpr (M == CameraModel::kFullOpenCV) {
    ok = camera_kernels::FullOpenCVImgFromCamWithJac<float>(p,
                                                            cam[0],
                                                            cam[1],
                                                            cam[2],
                                                            &px,
                                                            &py,
                                                            j_params_ptr,
                                                            j_uvw_ptr,
                                                            true,
                                                            kMinDepth);
  } else if constexpr (M == CameraModel::kFOV) {
    ok = camera_kernels::FOVImgFromCamWithJac<float>(p,
                                                     cam[0],
                                                     cam[1],
                                                     cam[2],
                                                     &px,
                                                     &py,
                                                     j_params_ptr,
                                                     j_uvw_ptr,
                                                     true,
                                                     kMinDepth);
  } else if constexpr (M == CameraModel::kSimpleRadialFisheye) {
    ok = camera_kernels::SimpleRadialFisheyeImgFromCamWithJac<float>(
        p,
        cam[0],
        cam[1],
        cam[2],
        &px,
        &py,
        j_params_ptr,
        j_uvw_ptr,
        true,
        kMinDepth);
  } else if constexpr (M == CameraModel::kRadialFisheye) {
    ok = camera_kernels::RadialFisheyeImgFromCamWithJac<float>(p,
                                                               cam[0],
                                                               cam[1],
                                                               cam[2],
                                                               &px,
                                                               &py,
                                                               j_params_ptr,
                                                               j_uvw_ptr,
                                                               true,
                                                               kMinDepth);
  } else if constexpr (M == CameraModel::kOpenCVFisheye) {
    ok = camera_kernels::OpenCVFisheyeImgFromCamWithJac<float>(p,
                                                               cam[0],
                                                               cam[1],
                                                               cam[2],
                                                               &px,
                                                               &py,
                                                               j_params_ptr,
                                                               j_uvw_ptr,
                                                               true,
                                                               kMinDepth);
  } else if constexpr (M == CameraModel::kThinPrismFisheye) {
    ok = camera_kernels::ThinPrismFisheyeImgFromCamWithJac<float>(p,
                                                                  cam[0],
                                                                  cam[1],
                                                                  cam[2],
                                                                  &px,
                                                                  &py,
                                                                  j_params_ptr,
                                                                  j_uvw_ptr,
                                                                  true,
                                                                  kMinDepth);
  } else if constexpr (M == CameraModel::kRadTanThinPrismFisheye) {
    ok = camera_kernels::RadTanThinPrismFisheyeImgFromCamWithJac<float>(
        p,
        cam[0],
        cam[1],
        cam[2],
        &px,
        &py,
        j_params_ptr,
        j_uvw_ptr,
        true,
        kMinDepth);
  } else if constexpr (M == CameraModel::kSimpleFisheye) {
    ok = camera_kernels::SimpleFisheyeImgFromCamWithJac<float>(p,
                                                               cam[0],
                                                               cam[1],
                                                               cam[2],
                                                               &px,
                                                               &py,
                                                               j_params_ptr,
                                                               j_uvw_ptr,
                                                               true,
                                                               kMinDepth);
  } else if constexpr (M == CameraModel::kFisheye) {
    ok = camera_kernels::FisheyeImgFromCamWithJac<float>(p,
                                                         cam[0],
                                                         cam[1],
                                                         cam[2],
                                                         &px,
                                                         &py,
                                                         j_params_ptr,
                                                         j_uvw_ptr,
                                                         true,
                                                         kMinDepth);
  } else if constexpr (M == CameraModel::kSimpleDivision) {
    ok = camera_kernels::SimpleDivisionImgFromCamWithJac<float>(p,
                                                                cam[0],
                                                                cam[1],
                                                                cam[2],
                                                                &px,
                                                                &py,
                                                                j_params_ptr,
                                                                j_uvw_ptr,
                                                                true,
                                                                kMinDepth);
  } else if constexpr (M == CameraModel::kDivision) {
    ok = camera_kernels::DivisionImgFromCamWithJac<float>(p,
                                                          cam[0],
                                                          cam[1],
                                                          cam[2],
                                                          &px,
                                                          &py,
                                                          j_params_ptr,
                                                          j_uvw_ptr,
                                                          true,
                                                          kMinDepth);
  } else if constexpr (M == CameraModel::kEUCM) {
    ok = camera_kernels::EUCMImgFromCamWithJac<float>(p,
                                                      cam[0],
                                                      cam[1],
                                                      cam[2],
                                                      &px,
                                                      &py,
                                                      j_params_ptr,
                                                      j_uvw_ptr,
                                                      true,
                                                      kMinDepth);
  } else if constexpr (M == CameraModel::kEquirectangular) {
    ok = camera_kernels::EquirectangularImgFromCamWithJac<float>(p,
                                                                 cam[0],
                                                                 cam[1],
                                                                 cam[2],
                                                                 &px,
                                                                 &py,
                                                                 j_params_ptr,
                                                                 j_uvw_ptr,
                                                                 true,
                                                                 kMinDepth);
  } else if constexpr (M == CameraModel::kSkewedPinhole) {
    ok = camera_kernels::SkewedPinholeImgFromCamWithJac<float>(p,
                                                               cam[0],
                                                               cam[1],
                                                               cam[2],
                                                               &px,
                                                               &py,
                                                               j_params_ptr,
                                                               j_uvw_ptr,
                                                               true,
                                                               kMinDepth);
  }

  if (!ok) {
    return false;
  }

  float dx = px - ox;
  if constexpr (M == CameraModel::kEquirectangular) {
    dx = camera_kernels::WrapEquirectangularHorizontalSeam(p[0], dx);
  }
  *rx = dx;
  *ry = py - oy;

  if (need_jac) {
    for (int row = 0; row < 2; ++row) {
      for (int d = 0; d < 3; ++d) {
        g_cam[row][d] = j_uvw_flat[row * 3 + d];
      }
      for (int c = 0; c < kNumParams; ++c) {
        j_cam[row][c] = j_params_flat[row * kNumParams + c];
      }
      for (int c = kNumParams; c < kMaxCameraParams; ++c) {
        j_cam[row][c] = 0.0f;
      }
    }
  }
  return true;
}

template <CameraModel M, int Tangent, bool Extended, bool VariableSfr>
__global__ void ReprojectionKernel(const float* xy,
                                   const int* sfr_indices,
                                   const float* sensor_from_rig,
                                   const int* factor_indices,
                                   const int* camera_masks,
                                   const size_t num_observations,
                                   const int* ids,
                                   const size_t count,
                                   const float* const* states,
                                   float* residuals,
                                   float* jacobians) {
  constexpr int kSfrSlot = Extended ? 4 : 3;
  constexpr int kSlots = (Extended ? 4 : 3) + (VariableSfr ? 1 : 0);
  constexpr int kJacCols =
      ((Extended ? 3 : 2) + (VariableSfr ? 1 : 0)) * Tangent + 3;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  auto zero_outputs = [&]() {
    if (residuals) {
      residuals[2 * i] = residuals[2 * i + 1] = 0.0f;
    }
    if (jacobians) {
      for (int j = 0; j < 2 * kJacCols; ++j) {
        jacobians[2 * i * kJacCols + j] = 0.0f;
      }
    }
  };

  const size_t obs = ids ? ids[i] : i % num_observations;
  const float* pose = states[kSlots * i];
  const float* cam0 = states[kSlots * i + 1];
  const float* point = states[kSlots * i + 2];

  float rotated[3];
  float rig[3];
  for (int d = 0; d < 3; ++d) {
    const float* row = pose + 4 * d;
    rotated[d] = row[0] * point[0] + row[1] * point[1] + row[2] * point[2];
    rig[d] = rotated[d] + row[3];
  }

  const float* sfr = nullptr;
  if constexpr (VariableSfr) {
    sfr = states[kSlots * i + kSfrSlot];
  } else {
    const int sfr_idx = sfr_indices[obs];
    sfr = sfr_idx > 0 ? (sensor_from_rig + 12 * sfr_idx) : nullptr;
  }
  float rotated_sfr[3];
  float cam[3];
  if (sfr) {
    for (int d = 0; d < 3; ++d) {
      const float* row = sfr + 4 * d;
      rotated_sfr[d] = row[0] * rig[0] + row[1] * rig[1] + row[2] * rig[2];
      cam[d] = rotated_sfr[d] + row[3];
    }
  } else {
    cam[0] = rig[0];
    cam[1] = rig[1];
    cam[2] = rig[2];
  }

  float params[kMaxCameraParams];
  constexpr int kFirstCols = Tangent < kBlockParams ? Tangent : kBlockParams;
  for (int c = 0; c < kFirstCols; ++c) {
    params[c] = cam0[c];
  }
  if constexpr (Extended) {
    const float* cam1 = states[kSlots * i + 3];
    for (int c = 0; c < kBlockParams; ++c) {
      params[kBlockParams + c] = cam1[c];
    }
  }

  float rx = 0.0f, ry = 0.0f;
  float g_cam[2][3];
  float j_cam[2][kMaxCameraParams];
  const bool need_jac = jacobians != nullptr;
  if (!ProjectWithJac<M>(params,
                         cam,
                         xy[2 * obs],
                         xy[2 * obs + 1],
                         &rx,
                         &ry,
                         g_cam,
                         j_cam,
                         need_jac) ||
      !isfinite(rx) || !isfinite(ry)) {
    zero_outputs();
    return;
  }
  if (residuals) {
    residuals[2 * i] = rx;
    residuals[2 * i + 1] = ry;
  }
  if (!need_jac) {
    return;
  }

  const int pose_mask = static_cast<int>(pose[12]);
  const int cam_block0 = factor_indices[kSlots * obs + 1];
  const int mask0 = camera_masks[cam_block0];
  const int mask1 =
      Extended ? camera_masks[factor_indices[kSlots * obs + 3]] : 0;
  const bool refine_rot = (pose_mask & 1) != 0;
  const bool refine_trans = (pose_mask & 2) != 0;
  for (int row = 0; row < 2; ++row) {
    float* jac = jacobians + (2 * i + row) * kJacCols;
    float g[3];
    if (sfr) {
      for (int d = 0; d < 3; ++d) {
        g[d] = g_cam[row][0] * sfr[d] + g_cam[row][1] * sfr[d + 4] +
               g_cam[row][2] * sfr[d + 8];
      }
    } else {
      g[0] = g_cam[row][0];
      g[1] = g_cam[row][1];
      g[2] = g_cam[row][2];
    }
    const float max_g = fmaxf(fabsf(g[0]), fmaxf(fabsf(g[1]), fabsf(g[2])));
    if (!isfinite(max_g) || max_g > kMaxGrad) {
      for (int j = 0; j < kJacCols; ++j) {
        jac[j] = 0.0f;
      }
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      const int a = (d + 1) % 3, b = (d + 2) % 3;
      jac[d] = refine_rot ? rotated[a] * g[b] - rotated[b] * g[a] : 0.0f;
      jac[d + 3] = refine_trans ? g[d] : 0.0f;
      jac[2 * Tangent + d] =
          g[0] * pose[d] + g[1] * pose[d + 4] + g[2] * pose[d + 8];
    }
    for (int c = 6; c < Tangent; ++c) {
      jac[c] = 0.0f;
    }
    float* intr0 = jac + Tangent;
    for (int c = 0; c < kFirstCols; ++c) {
      const float val = j_cam[row][c];
      intr0[c] = ((mask0 & (1 << c)) && isfinite(val) && fabsf(val) <= kMaxGrad)
                     ? val
                     : 0.0f;
    }
    for (int c = kFirstCols; c < Tangent; ++c) {
      intr0[c] = 0.0f;
    }
    if constexpr (Extended) {
      float* intr1 = jac + 2 * Tangent + 3;
      for (int c = 0; c < kBlockParams; ++c) {
        const float val = j_cam[row][kBlockParams + c];
        intr1[c] =
            ((mask1 & (1 << c)) && isfinite(val) && fabsf(val) <= kMaxGrad)
                ? val
                : 0.0f;
      }
      for (int c = kBlockParams; c < Tangent; ++c) {
        intr1[c] = 0.0f;
      }
    }
    if constexpr (VariableSfr) {
      const int sfr_mask = static_cast<int>(sfr[12]);
      const bool sfr_rot = (sfr_mask & 1) != 0;
      const bool sfr_trans = (sfr_mask & 2) != 0;
      float* jsfr = jac + (Extended ? 3 * Tangent + 3 : 2 * Tangent + 3);
      const float max_g_cam =
          fmaxf(fabsf(g_cam[row][0]),
                fmaxf(fabsf(g_cam[row][1]), fabsf(g_cam[row][2])));
      if (!isfinite(max_g_cam) || max_g_cam > kMaxGrad) {
        for (int c = 0; c < Tangent; ++c) {
          jsfr[c] = 0.0f;
        }
      } else {
        for (int d = 0; d < 3; ++d) {
          const int a = (d + 1) % 3, b = (d + 2) % 3;
          jsfr[d] = sfr_rot ? (rotated_sfr[a] * g_cam[row][b] -
                               rotated_sfr[b] * g_cam[row][a])
                            : 0.0f;
          jsfr[d + 3] = sfr_trans ? g_cam[row][d] : 0.0f;
        }
        for (int c = 6; c < Tangent; ++c) {
          jsfr[c] = 0.0f;
        }
      }
    }
  }
}

template <int Tangent, bool Extended, bool VariableSfr>
bool LaunchReprojectionKernel(const CameraModel model,
                              const float* xy,
                              const int* sfr_indices,
                              const float* sensor_from_rig,
                              const int* factor_indices,
                              const int* camera_masks,
                              const size_t num_obs,
                              const int* ids,
                              const size_t count,
                              const float* const* states,
                              float* residuals,
                              float* jacobians,
                              cudaStream_t stream) {
#define COLMAP_CUNLS_LAUNCH(MODEL)                                         \
  case CameraModel::MODEL:                                                 \
    ReprojectionKernel<CameraModel::MODEL, Tangent, Extended, VariableSfr> \
        <<<NumBlocks(count), kThreads, 0, stream>>>(xy,                    \
                                                    sfr_indices,           \
                                                    sensor_from_rig,       \
                                                    factor_indices,        \
                                                    camera_masks,          \
                                                    num_obs,               \
                                                    ids,                   \
                                                    count,                 \
                                                    states,                \
                                                    residuals,             \
                                                    jacobians);            \
    break
  if constexpr (Extended) {
    switch (model) {
      COLMAP_CUNLS_LAUNCH(kFullOpenCV);
      COLMAP_CUNLS_LAUNCH(kThinPrismFisheye);
      COLMAP_CUNLS_LAUNCH(kRadTanThinPrismFisheye);
      default:
        return false;
    }
  } else {
    switch (model) {
      COLMAP_CUNLS_LAUNCH(kSimplePinhole);
      COLMAP_CUNLS_LAUNCH(kPinhole);
      COLMAP_CUNLS_LAUNCH(kSimpleRadial);
      COLMAP_CUNLS_LAUNCH(kRadial);
      COLMAP_CUNLS_LAUNCH(kOpenCV);
      COLMAP_CUNLS_LAUNCH(kOpenCVFisheye);
      COLMAP_CUNLS_LAUNCH(kSimpleRadialFisheye);
      COLMAP_CUNLS_LAUNCH(kRadialFisheye);
      COLMAP_CUNLS_LAUNCH(kSimpleDivision);
      COLMAP_CUNLS_LAUNCH(kDivision);
      COLMAP_CUNLS_LAUNCH(kSimpleFisheye);
      COLMAP_CUNLS_LAUNCH(kFisheye);
      COLMAP_CUNLS_LAUNCH(kFOV);
      COLMAP_CUNLS_LAUNCH(kEUCM);
      COLMAP_CUNLS_LAUNCH(kEquirectangular);
      COLMAP_CUNLS_LAUNCH(kSkewedPinhole);
      default:
        return false;
    }
  }
#undef COLMAP_CUNLS_LAUNCH
  CheckCuda(cudaGetLastError());
  return true;
}

template <int Tangent>
class Reprojections final
    : public cunls::SizedFactorBatch<2, Tangent, Tangent, 3> {
 public:
  Reprojections(const CameraModel model,
                const float* xy,
                const int* sfr_indices,
                const float* sensor_from_rig,
                const int* factor_indices,
                const int* camera_masks,
                const size_t count)
      : cunls::SizedFactorBatch<2, Tangent, Tangent, 3>(count),
        model_(model),
        xy_(xy),
        sfr_indices_(sfr_indices),
        sensor_from_rig_(sensor_from_rig),
        factor_indices_(factor_indices),
        camera_masks_(camera_masks) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    return LaunchReprojectionKernel<Tangent, false, false>(
        model_,
        xy_,
        sfr_indices_,
        sensor_from_rig_,
        factor_indices_,
        camera_masks_,
        this->NumActiveFactors(),
        ids,
        count,
        states,
        residuals,
        jacobians,
        stream);
  }

 private:
  const CameraModel model_;
  const float* xy_;
  const int* sfr_indices_;
  const float* sensor_from_rig_;
  const int* factor_indices_;
  const int* camera_masks_;
};

template <int Tangent>
class ExtendedReprojections final
    : public cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent> {
 public:
  ExtendedReprojections(const CameraModel model,
                        const float* xy,
                        const int* sfr_indices,
                        const float* sensor_from_rig,
                        const int* factor_indices,
                        const int* camera_masks,
                        const size_t count)
      : cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent>(count),
        model_(model),
        xy_(xy),
        sfr_indices_(sfr_indices),
        sensor_from_rig_(sensor_from_rig),
        factor_indices_(factor_indices),
        camera_masks_(camera_masks) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    return LaunchReprojectionKernel<Tangent, true, false>(
        model_,
        xy_,
        sfr_indices_,
        sensor_from_rig_,
        factor_indices_,
        camera_masks_,
        this->NumActiveFactors(),
        ids,
        count,
        states,
        residuals,
        jacobians,
        stream);
  }

 private:
  const CameraModel model_;
  const float* xy_;
  const int* sfr_indices_;
  const float* sensor_from_rig_;
  const int* factor_indices_;
  const int* camera_masks_;
};

template <int Tangent>
class RigReprojections final
    : public cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent> {
 public:
  RigReprojections(const CameraModel model,
                   const float* xy,
                   const int* factor_indices,
                   const int* camera_masks,
                   const size_t count)
      : cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent>(count),
        model_(model),
        xy_(xy),
        factor_indices_(factor_indices),
        camera_masks_(camera_masks) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    return LaunchReprojectionKernel<Tangent, false, true>(
        model_,
        xy_,
        nullptr,
        nullptr,
        factor_indices_,
        camera_masks_,
        this->NumActiveFactors(),
        ids,
        count,
        states,
        residuals,
        jacobians,
        stream);
  }

 private:
  const CameraModel model_;
  const float* xy_;
  const int* factor_indices_;
  const int* camera_masks_;
};

template <int Tangent>
class ExtendedRigReprojections final
    : public cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent, Tangent> {
 public:
  ExtendedRigReprojections(const CameraModel model,
                           const float* xy,
                           const int* factor_indices,
                           const int* camera_masks,
                           const size_t count)
      : cunls::SizedFactorBatch<2, Tangent, Tangent, 3, Tangent, Tangent>(
            count),
        model_(model),
        xy_(xy),
        factor_indices_(factor_indices),
        camera_masks_(camera_masks) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    return LaunchReprojectionKernel<Tangent, true, true>(
        model_,
        xy_,
        nullptr,
        nullptr,
        factor_indices_,
        camera_masks_,
        this->NumActiveFactors(),
        ids,
        count,
        states,
        residuals,
        jacobians,
        stream);
  }

 private:
  const CameraModel model_;
  const float* xy_;
  const int* factor_indices_;
  const int* camera_masks_;
};

// Covariance-weighted 3-DOF camera position prior:
//   r = sqrt_info * (prior_pos - pos_cam)
//     = sqrt_info * (prior_pos + R_rig^T * (t_rig + R_sfr^T * t_sfr)).
template <int Tangent, bool VariableSfr>
__global__ void PositionPriorKernel(const float* prior_pos,
                                    const float* sqrt_info,
                                    const int* sfr_indices,
                                    const float* sensor_from_rig,
                                    const size_t num_priors,
                                    const int* ids,
                                    const size_t count,
                                    const float* const* states,
                                    float* residuals,
                                    float* jacobians) {
  constexpr int kSlots = VariableSfr ? 2 : 1;
  constexpr int kJacCols = kSlots * Tangent;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const size_t p = ids ? ids[i] : i % num_priors;
  const float* pose = states[kSlots * i];
  const float* sfr = nullptr;
  if constexpr (VariableSfr) {
    sfr = states[kSlots * i + 1];
  } else {
    const int sfr_idx = sfr_indices[p];
    sfr = sfr_idx > 0 ? (sensor_from_rig + 12 * sfr_idx) : nullptr;
  }

  float v_rig[3] = {pose[3], pose[7], pose[11]};
  float t_sfr[3] = {0.0f, 0.0f, 0.0f};
  if (sfr) {
    t_sfr[0] = sfr[3];
    t_sfr[1] = sfr[7];
    t_sfr[2] = sfr[11];
    for (int d = 0; d < 3; ++d) {
      v_rig[d] +=
          sfr[d] * t_sfr[0] + sfr[4 + d] * t_sfr[1] + sfr[8 + d] * t_sfr[2];
    }
  }

  float err[3];
  for (int d = 0; d < 3; ++d) {
    err[d] = prior_pos[3 * p + d] + pose[d] * v_rig[0] +
             pose[4 + d] * v_rig[1] + pose[8 + d] * v_rig[2];
  }

  const float* A = sqrt_info + 9 * p;
  if (residuals) {
    for (int k = 0; k < 3; ++k) {
      const float rk =
          A[3 * k] * err[0] + A[3 * k + 1] * err[1] + A[3 * k + 2] * err[2];
      residuals[3 * i + k] = isfinite(rk) ? rk : 0.0f;
    }
  }
  if (!jacobians) {
    return;
  }

  const int pose_mask = static_cast<int>(pose[12]);
  const bool refine_rot = (pose_mask & 1) != 0;
  const bool refine_trans = (pose_mask & 2) != 0;
  const int sfr_mask = VariableSfr ? static_cast<int>(sfr[12]) : 0;
  const bool sfr_rot = (sfr_mask & 1) != 0;
  const bool sfr_trans = (sfr_mask & 2) != 0;

  for (int k = 0; k < 3; ++k) {
    float* jac = jacobians + (3 * i + k) * kJacCols;
    float m[3];
    for (int d = 0; d < 3; ++d) {
      m[d] = A[3 * k] * pose[4 * d] + A[3 * k + 1] * pose[4 * d + 1] +
             A[3 * k + 2] * pose[4 * d + 2];
    }
    const float max_m = fmaxf(fabsf(m[0]), fmaxf(fabsf(m[1]), fabsf(m[2])));
    if (!isfinite(max_m) || max_m > kMaxGrad) {
      for (int c = 0; c < kJacCols; ++c) {
        jac[c] = 0.0f;
      }
      continue;
    }
    for (int d = 0; d < 3; ++d) {
      const int a = (d + 1) % 3, b = (d + 2) % 3;
      const float jr = refine_rot ? (m[a] * v_rig[b] - m[b] * v_rig[a]) : 0.0f;
      jac[d] = (isfinite(jr) && fabsf(jr) <= kMaxGrad) ? jr : 0.0f;
      jac[d + 3] = refine_trans ? m[d] : 0.0f;
    }
    for (int c = 6; c < Tangent; ++c) {
      jac[c] = 0.0f;
    }
    if constexpr (VariableSfr) {
      float* jsfr = jac + Tangent;
      float n[3];
      for (int d = 0; d < 3; ++d) {
        n[d] =
            m[0] * sfr[4 * d] + m[1] * sfr[4 * d + 1] + m[2] * sfr[4 * d + 2];
      }
      const float max_n = fmaxf(fabsf(n[0]), fmaxf(fabsf(n[1]), fabsf(n[2])));
      if (!isfinite(max_n) || max_n > kMaxGrad) {
        for (int c = 0; c < Tangent; ++c) {
          jsfr[c] = 0.0f;
        }
      } else {
        for (int d = 0; d < 3; ++d) {
          const int a = (d + 1) % 3, b = (d + 2) % 3;
          const float jr = sfr_rot ? (n[a] * t_sfr[b] - n[b] * t_sfr[a]) : 0.0f;
          jsfr[d] = (isfinite(jr) && fabsf(jr) <= kMaxGrad) ? jr : 0.0f;
          jsfr[d + 3] = sfr_trans ? n[d] : 0.0f;
        }
        for (int c = 6; c < Tangent; ++c) {
          jsfr[c] = 0.0f;
        }
      }
    }
  }
}

template <int Tangent>
class PositionPriors final : public cunls::SizedFactorBatch<3, Tangent> {
 public:
  PositionPriors(const float* prior_pos,
                 const float* sqrt_info,
                 const int* sfr_indices,
                 const float* sensor_from_rig,
                 const size_t count)
      : cunls::SizedFactorBatch<3, Tangent>(count),
        prior_pos_(prior_pos),
        sqrt_info_(sqrt_info),
        sfr_indices_(sfr_indices),
        sensor_from_rig_(sensor_from_rig) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    PositionPriorKernel<Tangent, false>
        <<<NumBlocks(count), kThreads, 0, stream>>>(prior_pos_,
                                                    sqrt_info_,
                                                    sfr_indices_,
                                                    sensor_from_rig_,
                                                    this->NumActiveFactors(),
                                                    ids,
                                                    count,
                                                    states,
                                                    residuals,
                                                    jacobians);
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const float* prior_pos_;
  const float* sqrt_info_;
  const int* sfr_indices_;
  const float* sensor_from_rig_;
};

template <int Tangent>
class RigPositionPriors final
    : public cunls::SizedFactorBatch<3, Tangent, Tangent> {
 public:
  RigPositionPriors(const float* prior_pos,
                    const float* sqrt_info,
                    const size_t count)
      : cunls::SizedFactorBatch<3, Tangent, Tangent>(count),
        prior_pos_(prior_pos),
        sqrt_info_(sqrt_info) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    PositionPriorKernel<Tangent, true>
        <<<NumBlocks(count), kThreads, 0, stream>>>(prior_pos_,
                                                    sqrt_info_,
                                                    nullptr,
                                                    nullptr,
                                                    this->NumActiveFactors(),
                                                    ids,
                                                    count,
                                                    states,
                                                    residuals,
                                                    jacobians);
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const float* prior_pos_;
  const float* sqrt_info_;
};

// One Gaussian prior residual per variable camera extra parameter:
// r_i = weight_i * (param[param_idx_i] - target_i).
template <int Tangent>
__global__ void PriorKernel(const int* param_idxs,
                            const float* weights,
                            const float* targets,
                            const size_t num_priors,
                            const int* ids,
                            const size_t count,
                            const float* const* states,
                            float* residuals,
                            float* jacobians) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const size_t p = ids ? ids[i] : i % num_priors;
  const int param_idx = param_idxs[p];
  const float weight = weights[p];
  if (residuals) {
    residuals[i] = weight * (states[i][param_idx] - targets[p]);
  }
  if (jacobians) {
    for (int j = 0; j < Tangent; ++j) {
      jacobians[i * Tangent + j] = (j == param_idx) ? weight : 0.0f;
    }
  }
}

template <int Tangent>
class ExtraParamPriors final : public cunls::SizedFactorBatch<1, Tangent> {
 public:
  ExtraParamPriors(const int* param_idxs,
                   const float* weights,
                   const float* targets,
                   const size_t count)
      : cunls::SizedFactorBatch<1, Tangent>(count),
        param_idxs_(param_idxs),
        weights_(weights),
        targets_(targets) {
    this->SetNumActiveFactors(count);
  }

  bool Evaluate(float* residuals,
                float* jacobians,
                const float* const* states,
                cudaStream_t stream,
                const int* ids,
                size_t count) const override {
    if (!count) {
      count = this->NumActiveFactors();
    }
    if (!count) {
      return true;
    }
    PriorKernel<Tangent>
        <<<NumBlocks(count), kThreads, 0, stream>>>(param_idxs_,
                                                    weights_,
                                                    targets_,
                                                    this->NumActiveFactors(),
                                                    ids,
                                                    count,
                                                    states,
                                                    residuals,
                                                    jacobians);
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const int* param_idxs_;
  const float* weights_;
  const float* targets_;
};

float ToFloat(const double value) {
  if (!std::isfinite(value) || std::abs(value) > FLT_MAX) {
    throw std::invalid_argument("Parameter outside cuNLS FP32 range");
  }
  return static_cast<float>(value);
}

float ToBoundFloat(const double value, const bool is_lower) {
  if (std::isnan(value)) {
    throw std::invalid_argument("NaN camera parameter bound");
  }
  if (!std::isfinite(value)) {
    return is_lower ? -FLT_MAX : FLT_MAX;
  }
  return static_cast<float>(std::clamp(
      value, -static_cast<double>(FLT_MAX), static_cast<double>(FLT_MAX)));
}

template <size_t N>
void Append(const std::array<double, N>& input, std::vector<float>& output) {
  for (const double value : input) {
    output.push_back(ToFloat(value));
  }
}

// Redescending Geman-McClure loss matching COLMAP's GemanMcClureLoss:
//   rho(s) = (c * s) / (c + s), with c = a^2 and rho'(0) = 1.
__global__ void GemanMcClureLossKernel(const float* s_in,
                                       float3* out,
                                       const int num_losses,
                                       const float c,
                                       const float inv_c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_losses) {
    return;
  }
  float rho[3];
  loss_kernels::EvaluateGemanMcClureLoss(s_in[i], c, inv_c, rho);
  out[i] = make_float3(rho[0], rho[1], rho[2]);
}

class GemanMcClureLossFunctionBatch final : public cunls::LossFunctionBatch {
 public:
  explicit GemanMcClureLossFunctionBatch(const float scale)
      : c_(scale * scale), inv_c_(1.0f / c_) {}

  void Evaluate(float* s,
                float3* out,
                const int num_losses,
                cudaStream_t stream) const override {
    if (num_losses <= 0) {
      return;
    }
    GemanMcClureLossKernel<<<NumBlocks(num_losses), kThreads, 0, stream>>>(
        s, out, num_losses, c_, inv_c_);
    CheckCuda(cudaGetLastError());
  }

 private:
  const float c_;
  const float inv_c_;
};

struct LossStorage {
  LossStorage(const LossFunctionType type,
              const double loss_scale,
              const double loss_weight) {
    const float weight = ToFloat(loss_weight);
    if (weight <= 0.0f) {
      throw std::invalid_argument("cuNLS loss weight must be positive");
    }
    if (type == LossFunctionType::kTrivial) {
      if (weight != 1.0f) {
        base = std::make_unique<cunls::TrivialLossFunctionBatch>();
        scaled =
            std::make_unique<cunls::ScaledLossFunctionBatch>(*base, weight);
      }
      return;
    }
    const float scale = ToFloat(loss_scale);
    if (!(scale > 0.0f)) {
      throw std::invalid_argument("cuNLS robust loss scale must be positive");
    }
    const float c = scale * scale;
    if (!(c > 0.0f) || !std::isfinite(c) || !std::isfinite(1.0f / c)) {
      throw std::invalid_argument("cuNLS robust loss scale outside FP32 range");
    }
    switch (type) {
      case LossFunctionType::kSoftL1:
        base = std::make_unique<cunls::SoftLOneLossFunctionBatch>(c, 1.0f / c);
        break;
      case LossFunctionType::kCauchy:
        base = std::make_unique<cunls::CauchyLossFunctionBatch>(c, 1.0f / c);
        break;
      case LossFunctionType::kHuber:
        base = std::make_unique<cunls::HuberLossFunctionBatch>(scale);
        break;
      case LossFunctionType::kGemanMcClure:
        base = std::make_unique<GemanMcClureLossFunctionBatch>(scale);
        break;
      default:
        throw std::invalid_argument("Unsupported cuNLS loss function type");
    }
    if (weight != 1.0f) {
      scaled = std::make_unique<cunls::ScaledLossFunctionBatch>(*base, weight);
    }
  }

  cunls::LossFunctionBatch* Get() const {
    return scaled ? static_cast<cunls::LossFunctionBatch*>(scaled.get())
                  : base.get();
  }

  std::unique_ptr<cunls::LossFunctionBatch> base;
  std::unique_ptr<cunls::ScaledLossFunctionBatch> scaled;
};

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

template <int Tangent>
struct CameraStateStorage {
  CameraStateStorage(const std::vector<float>& values,
                     const std::vector<int>& fixed,
                     const std::vector<int>& masks,
                     const std::vector<float>& lower,
                     const std::vector<float>& upper,
                     const bool has_bounds,
                     const size_t count)
      : device_values(values),
        device_fixed(fixed),
        device_masks(masks),
        device_lower(has_bounds ? lower : std::vector<float>{}),
        device_upper(has_bounds ? upper : std::vector<float>{}),
        batch(device_values.data(),
              count,
              device_fixed.data(),
              fixed.size(),
              device_masks.data(),
              has_bounds ? device_lower.data() : nullptr,
              has_bounds ? device_upper.data() : nullptr) {
    batch.SetNumActiveStates(count, fixed.size());
  }

  void Download(std::vector<float>& values) const {
    device_values.CopyToHost(values.data(), values.size());
    for (const float value : values) {
      if (!std::isfinite(value)) {
        throw std::runtime_error("Non-finite optimized cuNLS camera state");
      }
    }
  }

  cunls::DeviceVector<float> device_values;
  cunls::DeviceVector<int> device_fixed;
  cunls::DeviceVector<int> device_masks;
  cunls::DeviceVector<float> device_lower;
  cunls::DeviceVector<float> device_upper;
  MaskedCameraStates<Tangent> batch;
};

struct ModelBucket {
  CameraModel model;
  bool extended = false;
  bool variable_sfr = false;
  std::vector<int> indices;
  std::vector<float> xy;
  std::vector<int> sfr_indices;
};

template <int Tangent>
struct DeviceModelBucket {
  DeviceModelBucket(const ModelBucket& host,
                    const float* sensor_from_rig,
                    const int* camera_masks)
      : extended(host.extended),
        variable_sfr(host.variable_sfr),
        indices(host.indices),
        xy(host.xy),
        sfr_indices(host.sfr_indices) {
    const size_t count = host.xy.size() / 2;
    if (variable_sfr) {
      if (extended) {
        ext_rig_batch = std::make_unique<ExtendedRigReprojections<Tangent>>(
            host.model, xy.data(), indices.data(), camera_masks, count);
      } else {
        rig_batch = std::make_unique<RigReprojections<Tangent>>(
            host.model, xy.data(), indices.data(), camera_masks, count);
      }
    } else if (extended) {
      ext_batch =
          std::make_unique<ExtendedReprojections<Tangent>>(host.model,
                                                           xy.data(),
                                                           sfr_indices.data(),
                                                           sensor_from_rig,
                                                           indices.data(),
                                                           camera_masks,
                                                           count);
    } else {
      batch = std::make_unique<Reprojections<Tangent>>(host.model,
                                                       xy.data(),
                                                       sfr_indices.data(),
                                                       sensor_from_rig,
                                                       indices.data(),
                                                       camera_masks,
                                                       count);
    }
  }

  bool extended;
  bool variable_sfr;
  cunls::DeviceVector<int> indices;
  cunls::DeviceVector<float> xy;
  cunls::DeviceVector<int> sfr_indices;
  std::unique_ptr<Reprojections<Tangent>> batch;
  std::unique_ptr<ExtendedReprojections<Tangent>> ext_batch;
  std::unique_ptr<RigReprojections<Tangent>> rig_batch;
  std::unique_ptr<ExtendedRigReprojections<Tangent>> ext_rig_batch;
};

void UnpackPoses(const std::vector<float>& values, std::vector<Pose>& dst) {
  auto update = [](double& value, const float result) {
    if (static_cast<float>(value) != result) {
      value = result;
    }
  };
  for (size_t i = 0; i < dst.size(); ++i) {
    Pose& pose = dst[i];
    const float* out = values.data() + kPoseSize * i;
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
}

// Preserve the original doubles for unchanged values. A rotation must be
// either replaced or retained in full, not rounded entry by entry.
template <int Tangent>
void Unpack(const std::vector<float>& poses,
            const std::vector<float>* sfr_poses,
            const std::vector<float>& camera_blocks,
            const std::vector<int>& camera_block_offsets,
            const std::vector<float>& points,
            Scene& scene) {
  auto update = [](double& value, const float result) {
    if (static_cast<float>(value) != result) {
      value = result;
    }
  };
  UnpackPoses(poses, scene.poses);
  if (sfr_poses != nullptr) {
    UnpackPoses(*sfr_poses, scene.sensor_from_rig);
  }
  for (size_t i = 0; i < scene.cameras.size(); ++i) {
    Camera& camera = scene.cameras[i];
    const int b0 = camera_block_offsets[i];
    for (int j = 0; j < camera.num_params; ++j) {
      if (camera.refine[j]) {
        const int block = b0 + (j / kBlockParams);
        const int slot = j % kBlockParams;
        update(camera.params[j], camera_blocks[block * Tangent + slot]);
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

template <int Tangent>
void SolveWithTangent(const SolveOptions& options,
                      Scene& scene,
                      SolveResult& result) {
  constexpr int kMaxJacCols = 4 * Tangent + 3;
  const size_t np = scene.poses.size();
  const size_t nc = scene.cameras.size();
  const size_t nx = scene.points.size();
  const size_t no = scene.observations.size();
  const size_t nsfr = scene.sensor_from_rig.size();
  if (np > INT_MAX / kPoseSize || nsfr > INT_MAX / kPoseSize ||
      nx > INT_MAX / 3 || no > INT_MAX / (2 * kMaxJacCols)) {
    throw std::invalid_argument("Graph exceeds cuNLS 32-bit indexing");
  }

  bool has_variable_sfr = false;
  for (const Pose& sfr : scene.sensor_from_rig) {
    if (sfr.refine_rotation || sfr.refine_translation) {
      has_variable_sfr = true;
      break;
    }
  }

  std::vector<float> poses, sfr_states_data, sfr_const_data, camera_blocks,
      lower_bounds, upper_bounds, points;
  std::vector<int> fixed_poses, fixed_sfr, fixed_cam_blocks, camera_masks,
      camera_block_offsets, fixed_points;
  poses.reserve(np * kPoseSize);
  camera_block_offsets.reserve(nc);
  points.reserve(nx * 3);

  if (has_variable_sfr) {
    sfr_states_data.reserve(nsfr * kPoseSize);
    for (int i = 0; i < static_cast<int>(nsfr); ++i) {
      const Pose& sfr = scene.sensor_from_rig[i];
      const int mask =
          (sfr.refine_rotation ? 1 : 0) | (sfr.refine_translation ? 2 : 0);
      if (!mask) {
        fixed_sfr.push_back(i);
      }
      Append(sfr.matrix, sfr_states_data);
      sfr_states_data.push_back(static_cast<float>(mask));
    }
  } else {
    sfr_const_data.reserve(nsfr * 12);
    for (const Pose& sfr : scene.sensor_from_rig) {
      Append(sfr.matrix, sfr_const_data);
    }
  }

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

  bool any_bounds = false;
  for (size_t i = 0; i < nc; ++i) {
    const Camera& camera = scene.cameras[i];
    if (camera.num_params <= 0 || camera.num_params > kMaxCameraParams) {
      throw std::invalid_argument("Invalid cuNLS camera parameter count");
    }
    const bool extended = IsExtendedModel(camera.model);
    if (extended && Tangent < 9) {
      throw std::invalid_argument("Extended camera models require Tangent=9");
    }
    const int num_blocks = extended ? 2 : 1;
    camera_block_offsets.push_back(static_cast<int>(camera_masks.size()));
    for (int b = 0; b < num_blocks; ++b) {
      const int block_idx = static_cast<int>(camera_masks.size());
      const int start = b * kBlockParams;
      const int end = std::min(start + kBlockParams, camera.num_params);
      int mask = 0;
      for (int s = 0; s < Tangent; ++s) {
        const int p_idx = start + s;
        if (p_idx < end) {
          camera_blocks.push_back(ToFloat(camera.params[p_idx]));
          if (camera.refine[p_idx]) {
            mask |= 1 << s;
          }
          if (camera.has_bounds && camera.refine[p_idx] &&
              (std::isfinite(camera.lower_bounds[p_idx]) ||
               std::isfinite(camera.upper_bounds[p_idx]))) {
            any_bounds = true;
            lower_bounds.push_back(
                ToBoundFloat(camera.lower_bounds[p_idx], /*is_lower=*/true));
            upper_bounds.push_back(
                ToBoundFloat(camera.upper_bounds[p_idx], /*is_lower=*/false));
          } else {
            lower_bounds.push_back(-FLT_MAX);
            upper_bounds.push_back(FLT_MAX);
          }
        } else {
          camera_blocks.push_back(0.0f);
          lower_bounds.push_back(-FLT_MAX);
          upper_bounds.push_back(FLT_MAX);
        }
      }
      camera_masks.push_back(mask);
      if (!mask) {
        fixed_cam_blocks.push_back(block_idx);
      }
    }
  }
  const size_t ncb = camera_masks.size();
  if (ncb > INT_MAX / Tangent) {
    throw std::invalid_argument("Camera blocks exceed cuNLS 32-bit indexing");
  }

  for (int i = 0; i < static_cast<int>(nx); ++i) {
    const Point& point = scene.points[i];
    if (point.fixed) {
      fixed_points.push_back(i);
    }
    Append(point.xyz, points);
  }

  // Bucket observations by camera model so each batch runs one model kernel.
  std::vector<ModelBucket> host_buckets;
  for (const auto& obs : scene.observations) {
    if (static_cast<size_t>(obs.pose) >= np ||
        static_cast<size_t>(obs.camera) >= nc ||
        static_cast<size_t>(obs.point) >= nx ||
        static_cast<size_t>(obs.sensor_from_rig) >= nsfr) {
      throw std::invalid_argument("Observation index outside cuNLS graph");
    }
    const CameraModel model = scene.cameras[obs.camera].model;
    const bool extended = IsExtendedModel(model);
    auto it = std::find_if(
        host_buckets.begin(),
        host_buckets.end(),
        [model](const ModelBucket& b) { return b.model == model; });
    if (it == host_buckets.end()) {
      host_buckets.push_back({model, extended, has_variable_sfr, {}, {}, {}});
      it = std::prev(host_buckets.end());
    }
    const int b0 = camera_block_offsets[obs.camera];
    if (has_variable_sfr) {
      if (extended) {
        it->indices.insert(
            it->indices.end(),
            {obs.pose, b0, obs.point, b0 + 1, obs.sensor_from_rig});
      } else {
        it->indices.insert(it->indices.end(),
                           {obs.pose, b0, obs.point, obs.sensor_from_rig});
      }
    } else {
      if (extended) {
        it->indices.insert(it->indices.end(),
                           {obs.pose, b0, obs.point, b0 + 1});
      } else {
        it->indices.insert(it->indices.end(), {obs.pose, b0, obs.point});
      }
      it->sfr_indices.push_back(obs.sensor_from_rig);
    }
    it->xy.push_back(ToFloat(obs.x));
    it->xy.push_back(ToFloat(obs.y));
  }

  std::vector<int> prior_cam_blocks, prior_param_idxs;
  std::vector<float> prior_weights, prior_targets;
  prior_cam_blocks.reserve(scene.priors.size());
  prior_param_idxs.reserve(scene.priors.size());
  prior_weights.reserve(scene.priors.size());
  prior_targets.reserve(scene.priors.size());
  for (const auto& prior : scene.priors) {
    if (static_cast<size_t>(prior.camera) >= nc || prior.param_idx < 0 ||
        prior.param_idx >= scene.cameras[prior.camera].num_params ||
        !std::isfinite(prior.weight) || prior.weight <= 0 ||
        !std::isfinite(prior.target)) {
      throw std::invalid_argument("Invalid cuNLS camera extra-param prior");
    }
    const int block =
        camera_block_offsets[prior.camera] + (prior.param_idx / kBlockParams);
    const int slot = prior.param_idx % kBlockParams;
    prior_cam_blocks.push_back(block);
    prior_param_idxs.push_back(slot);
    prior_weights.push_back(ToFloat(prior.weight));
    prior_targets.push_back(ToFloat(prior.target));
  }

  std::vector<int> pos_prior_indices, pos_prior_sfr_indices;
  std::vector<float> pos_prior_positions, pos_prior_sqrt_info;
  pos_prior_indices.reserve(scene.position_priors.size() *
                            (has_variable_sfr ? 2 : 1));
  pos_prior_positions.reserve(scene.position_priors.size() * 3);
  pos_prior_sqrt_info.reserve(scene.position_priors.size() * 9);
  for (const auto& prior : scene.position_priors) {
    if (static_cast<size_t>(prior.pose) >= np ||
        static_cast<size_t>(prior.sensor_from_rig) >= nsfr) {
      throw std::invalid_argument("Position prior index outside cuNLS graph");
    }
    pos_prior_indices.push_back(prior.pose);
    if (has_variable_sfr) {
      pos_prior_indices.push_back(prior.sensor_from_rig);
    } else {
      pos_prior_sfr_indices.push_back(prior.sensor_from_rig);
    }
    Append(prior.position, pos_prior_positions);
    Append(prior.sqrt_info, pos_prior_sqrt_info);
  }

  DeviceGuard guard(options.device);
  cunls::CudaStream stream(true);
  StateStorage<MaskedPoseStates<Tangent>> pose_states(poses, fixed_poses, np);
  std::unique_ptr<StateStorage<MaskedPoseStates<Tangent>>> sfr_states;
  cunls::DeviceVector<float> device_sfr_const;
  if (has_variable_sfr) {
    sfr_states = std::make_unique<StateStorage<MaskedPoseStates<Tangent>>>(
        sfr_states_data, fixed_sfr, nsfr);
  } else {
    device_sfr_const = cunls::DeviceVector<float>(sfr_const_data);
  }
  std::unique_ptr<CameraStateStorage<Tangent>> camera_states;
  if (ncb > 0) {
    camera_states =
        std::make_unique<CameraStateStorage<Tangent>>(camera_blocks,
                                                      fixed_cam_blocks,
                                                      camera_masks,
                                                      lower_bounds,
                                                      upper_bounds,
                                                      any_bounds,
                                                      ncb);
  }
  std::unique_ptr<StateStorage<cunls::VectorStateBatch<3>>> point_states;
  if (nx > 0) {
    point_states = std::make_unique<StateStorage<cunls::VectorStateBatch<3>>>(
        points, fixed_points, nx);
  }

  cunls::Problem problem;
  problem.AddStateBatch(&pose_states.batch);
  if (sfr_states) {
    problem.AddStateBatch(&sfr_states->batch);
  }
  if (camera_states) {
    problem.AddStateBatch(&camera_states->batch);
  }
  if (point_states) {
    problem.AddStateBatch(&point_states->batch);
  }

  LossStorage reprojection_loss(
      options.loss_type, options.loss_scale, options.loss_weight);
  std::vector<std::unique_ptr<DeviceModelBucket<Tangent>>> device_buckets;
  device_buckets.reserve(host_buckets.size());
  for (const auto& bucket : host_buckets) {
    device_buckets.push_back(std::make_unique<DeviceModelBucket<Tangent>>(
        bucket,
        has_variable_sfr ? nullptr : device_sfr_const.data(),
        camera_states->device_masks.data()));
    auto& dev = *device_buckets.back();
    if (dev.variable_sfr) {
      if (dev.extended) {
        problem.AddFactorBatch(&*dev.ext_rig_batch,
                               reprojection_loss.Get(),
                               {&pose_states.batch,
                                &camera_states->batch,
                                &point_states->batch,
                                &camera_states->batch,
                                &sfr_states->batch},
                               dev.indices.data());
      } else {
        problem.AddFactorBatch(&*dev.rig_batch,
                               reprojection_loss.Get(),
                               {&pose_states.batch,
                                &camera_states->batch,
                                &point_states->batch,
                                &sfr_states->batch},
                               dev.indices.data());
      }
    } else if (dev.extended) {
      problem.AddFactorBatch(&*dev.ext_batch,
                             reprojection_loss.Get(),
                             {&pose_states.batch,
                              &camera_states->batch,
                              &point_states->batch,
                              &camera_states->batch},
                             dev.indices.data());
    } else {
      problem.AddFactorBatch(
          &*dev.batch,
          reprojection_loss.Get(),
          {&pose_states.batch, &camera_states->batch, &point_states->batch},
          dev.indices.data());
    }
  }

  cunls::DeviceVector<int> dev_prior_blocks(prior_cam_blocks);
  cunls::DeviceVector<int> dev_prior_param_idxs(prior_param_idxs);
  cunls::DeviceVector<float> dev_prior_weights(prior_weights);
  cunls::DeviceVector<float> dev_prior_targets(prior_targets);
  ExtraParamPriors<Tangent> extra_param_priors(dev_prior_param_idxs.data(),
                                               dev_prior_weights.data(),
                                               dev_prior_targets.data(),
                                               prior_cam_blocks.size());
  if (!prior_cam_blocks.empty()) {
    problem.AddFactorBatch(
        &extra_param_priors,
        std::vector<cunls::StateBatch*>{&camera_states->batch},
        dev_prior_blocks.data());
  }

  LossStorage pos_prior_loss(
      options.prior_position_loss_type, options.prior_position_loss_scale, 1.0);
  cunls::DeviceVector<int> dev_pos_prior_indices(pos_prior_indices);
  cunls::DeviceVector<int> dev_pos_prior_sfr_indices(pos_prior_sfr_indices);
  cunls::DeviceVector<float> dev_pos_prior_positions(pos_prior_positions);
  cunls::DeviceVector<float> dev_pos_prior_sqrt_info(pos_prior_sqrt_info);
  std::unique_ptr<PositionPriors<Tangent>> pos_priors_batch;
  std::unique_ptr<RigPositionPriors<Tangent>> rig_pos_priors_batch;
  if (!scene.position_priors.empty()) {
    if (has_variable_sfr) {
      rig_pos_priors_batch = std::make_unique<RigPositionPriors<Tangent>>(
          dev_pos_prior_positions.data(),
          dev_pos_prior_sqrt_info.data(),
          scene.position_priors.size());
      problem.AddFactorBatch(&*rig_pos_priors_batch,
                             pos_prior_loss.Get(),
                             {&pose_states.batch, &sfr_states->batch},
                             dev_pos_prior_indices.data());
    } else {
      pos_priors_batch = std::make_unique<PositionPriors<Tangent>>(
          dev_pos_prior_positions.data(),
          dev_pos_prior_sqrt_info.data(),
          dev_pos_prior_sfr_indices.data(),
          device_sfr_const.data(),
          scene.position_priors.size());
      problem.AddFactorBatch(&*pos_priors_batch,
                             pos_prior_loss.Get(),
                             {&pose_states.batch},
                             dev_pos_prior_indices.data());
    }
  }
  problem.CheckSizes();

  const bool any_free_retained = fixed_poses.size() < np ||
                                 fixed_cam_blocks.size() < ncb ||
                                 (has_variable_sfr && fixed_sfr.size() < nsfr);
  const bool use_schur =
      point_states != nullptr && fixed_points.size() < nx && any_free_retained;
  if (use_schur) {
    problem.SetEliminatedStateBatches({&point_states->batch});
  }

  cunls::MinimizerSummary summary;
  if (any_bounds) {
    cunls::AugmentedLagrangianMinimizerOptions al_options;
    auto& base = al_options.base_options;
    base.max_num_iterations = options.max_iterations;
    base.state_tolerance = 1e-12f;
    base.cost_tolerance = 1e-10f;
    base.column_scaling = cunls::ColumnScaling::HessianDiagonal;
    base.disable_safety_checks = false;
    if (use_schur) {
      base.linear_system = cunls::LinearSystemType::SchurComplement;
    }
    al_options.relative_reduction_tolerance = 1e-7f;
    cunls::AugmentedLagrangianMinimizer al(al_options);
    summary = al.Minimize(stream.GetStream(), problem);
  } else {
    cunls::LevenbergMarquardtMinimizerOptions lm_options;
    auto& base = lm_options.base_options;
    base.max_num_iterations = options.max_iterations;
    base.state_tolerance = 1e-12f;
    base.cost_tolerance = 1e-10f;
    base.column_scaling = cunls::ColumnScaling::HessianDiagonal;
    base.disable_safety_checks = false;
    if (use_schur) {
      base.linear_system = cunls::LinearSystemType::SchurComplement;
    }
    lm_options.relative_reduction_tolerance = 1e-7f;
    cunls::LevenbergMarquardtMinimizer lm(lm_options);
    summary = lm.Minimize(stream.GetStream(), problem);
  }

  CheckCuda(cudaStreamSynchronize(stream.GetStream()));
  result.iterations = static_cast<int>(any_bounds ? summary.num_inner_iterations
                                                  : summary.num_iterations);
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
  if (sfr_states) {
    sfr_states->Download(sfr_states_data);
  }
  if (camera_states) {
    camera_states->Download(camera_blocks);
  }
  if (point_states) {
    point_states->Download(points);
  }
  Unpack<Tangent>(poses,
                  sfr_states ? &sfr_states_data : nullptr,
                  camera_blocks,
                  camera_block_offsets,
                  points,
                  scene);
  result.success = true;
}

void SolveImpl(const SolveOptions& options, Scene& scene, SolveResult& result) {
  if (scene.poses.empty() || scene.sensor_from_rig.empty() ||
      (scene.observations.empty() && scene.position_priors.empty()) ||
      (!scene.observations.empty() &&
       (scene.cameras.empty() || scene.points.empty())) ||
      options.max_iterations <= 0) {
    throw std::invalid_argument("Invalid cuNLS graph or solver options");
  }
  bool need_tangent9 = false;
  for (const Camera& camera : scene.cameras) {
    if (camera.num_params > 6) {
      need_tangent9 = true;
      break;
    }
  }
  if (need_tangent9) {
    SolveWithTangent<9>(options, scene, result);
  } else {
    SolveWithTangent<6>(options, scene, result);
  }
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
