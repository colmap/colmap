// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls_solver.h"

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
#include <cunls/minimizer/problem/problem.h>
#include <cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h>
#include <cunls/state/sized_state_batch.h>
#include <cunls/state/vector_state_batch.h>

namespace colmap::cunls_solver {
namespace {

// cuNLS Schur requires the same tangent size for every retained block
// connected to a point. Select 6-DOF blocks whenever all variable camera
// parameters fit in 6 columns, and 9-DOF blocks only when a variable camera
// needs 7-8 columns (OPENCV / OPENCV_FISHEYE).
constexpr int kPoseSize = 13;
constexpr int kCameraSize = kMaxCameraParams + 1;
constexpr int kThreads = 128;

// FP32-safe depth floor in normalized scene coordinates and gradient magnitude
// cap below sqrt(FLT_MAX) so J^T J cannot overflow to Inf.
constexpr float kMinDepth = 1e-6f;
constexpr float kMaxGrad = 1e15f;

constexpr float kInvPi = 0.31830988618379067154f;
constexpr float kInvTwoPi = 0.15915494309189533577f;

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

template <int Size, int Tangent>
__global__ void PlusKernel(const float* states,
                           const float* deltas,
                           float* output,
                           const size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float* state = states + i * Size;
  const float* delta = deltas + i * Tangent;
  float* out = output + i * Size;
  if constexpr (Size == kPoseSize) {
    PosePlus(state, delta, out);
  } else {
    const int mask = static_cast<int>(state[kMaxCameraParams]);
    constexpr int kActiveCols =
        Tangent < kMaxCameraParams ? Tangent : kMaxCameraParams;
    for (int j = 0; j < kMaxCameraParams; ++j) {
      out[j] =
          state[j] + ((j < kActiveCols && (mask & (1 << j))) ? delta[j] : 0.0f);
    }
    out[kMaxCameraParams] = state[kMaxCameraParams];
  }
}

template <int Size, int Tangent>
class MaskedStates final : public cunls::SizedStateBatch<Size, Tangent> {
 public:
  using cunls::SizedStateBatch<Size, Tangent>::SizedStateBatch;

  void Plus(const float* states,
            const float* deltas,
            float* output,
            cudaStream_t stream,
            const size_t replicas) override {
    const size_t count = this->NumActiveStates() * replicas;
    if (count > 0) {
      PlusKernel<Size, Tangent><<<NumBlocks(count), kThreads, 0, stream>>>(
          states, deltas, output, count);
      CheckCuda(cudaGetLastError());
    }
  }
};

// Perspective chain rule from (u, v) = (x / z, y / z) to camera-frame point.
__device__ __forceinline__ void PerspectiveGrad(const float u,
                                                const float v,
                                                const float inv_z,
                                                const float dpx_du,
                                                const float dpx_dv,
                                                const float dpy_du,
                                                const float dpy_dv,
                                                float g[2][3]) {
  g[0][0] = dpx_du * inv_z;
  g[0][1] = dpx_dv * inv_z;
  g[0][2] = -(dpx_du * u + dpx_dv * v) * inv_z;
  g[1][0] = dpy_du * inv_z;
  g[1][1] = dpy_dv * inv_z;
  g[1][2] = -(dpy_du * u + dpy_dv * v) * inv_z;
}

// Equidistant fisheye mapping (a, b) = (x/z, y/z) -> (uu, vv) = atan(r)/r*(a,b)
// with 2x2 row-major Jacobian J_fish = d(uu, vv) / d(a, b).
__device__ __forceinline__ void FisheyeFromNormalWithJac(const float a,
                                                         const float b,
                                                         float* uu,
                                                         float* vv,
                                                         float j_fish[4],
                                                         const bool need_jac) {
  const float r2 = a * a + b * b;
  float s, g;
  if (r2 < 1e-3f) {
    // Taylor expansion avoids catastrophic cancellation in
    // (r/(1+r^2)-atan(r))/r^3.
    const float r4 = r2 * r2;
    s = 1.0f - r2 / 3.0f + r4 / 5.0f;
    g = -2.0f / 3.0f + (4.0f / 5.0f) * r2 - (6.0f / 7.0f) * r4;
  } else {
    const float r = sqrtf(r2);
    const float theta = atanf(r);
    s = theta / r;
    g = (r / (1.0f + r2) - theta) / (r2 * r);
  }
  *uu = s * a;
  *vv = s * b;
  if (need_jac) {
    j_fish[0] = s + a * a * g;
    j_fish[1] = a * b * g;
    j_fish[2] = j_fish[1];
    j_fish[3] = s + b * b * g;
  }
}

// Projects camera-frame point `cam` and evaluates pixel residual + analytic
// Jacobians w.r.t. camera point (`g_cam[2][3]`) and camera params
// (`j_cam[2][kMaxCameraParams]`). Returns false if the projection is invalid.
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
  if (need_jac) {
    for (int row = 0; row < 2; ++row) {
      for (int c = 0; c < kMaxCameraParams; ++c) {
        j_cam[row][c] = 0.0f;
      }
    }
  }

  if constexpr (M == CameraModel::kEquirectangular) {
    const float cx = cam[0], cy = cam[1], cz = cam[2];
    const float h2 = cx * cx + cz * cz;
    const float r2 = h2 + cy * cy;
    const float h = sqrtf(h2);
    if (!(h >= kMinDepth) || !(r2 >= kMinDepth * kMinDepth)) {
      return false;
    }
    const float w = p[0], height = p[1];
    const float theta = atan2f(cx, cz);
    const float phi = atan2f(-cy, h);
    const float px = (theta * kInvTwoPi + 0.5f) * w;
    const float py = (0.5f - phi * kInvPi) * height;
    float dx = px - ox;
    dx -= w * floorf(dx / w + 0.5f);
    *rx = dx;
    *ry = py - oy;
    if (need_jac) {
      const float sx = w * kInvTwoPi;
      const float sy = height * kInvPi;
      const float inv_h2 = 1.0f / h2;
      const float inv_r2 = 1.0f / r2;
      const float inv_hr2 = inv_r2 / h;
      g_cam[0][0] = sx * cz * inv_h2;
      g_cam[0][1] = 0.0f;
      g_cam[0][2] = -sx * cx * inv_h2;
      g_cam[1][0] = -sy * cx * cy * inv_hr2;
      g_cam[1][1] = sy * h * inv_r2;
      g_cam[1][2] = -sy * cz * cy * inv_hr2;
    }
    return true;
  } else if constexpr (M == CameraModel::kSimpleDivision ||
                       M == CameraModel::kDivision) {
    constexpr bool kTwoF = (M == CameraModel::kDivision);
    const float fx = p[0];
    const float fy = kTwoF ? p[1] : p[0];
    const float cx_p = kTwoF ? p[2] : p[1];
    const float cy_p = kTwoF ? p[3] : p[2];
    const float k = kTwoF ? p[4] : p[3];
    const float u = cam[0], v = cam[1], w = cam[2];
    const float rho2 = u * u + v * v;
    const float disc_sq = w * w - 4.0f * rho2 * k;
    if (!(disc_sq >= 0.0f)) {
      return false;
    }
    const float disc = sqrtf(disc_sq);
    const float denom = w + disc;
    if (!(denom >= kMinDepth) || !(disc >= kMinDepth)) {
      return false;
    }
    const float r = 2.0f / denom;
    const float ru = r * u;
    const float rv = r * v;
    *rx = fx * ru + (cx_p - ox);
    *ry = fy * rv + (cy_p - oy);
    if (need_jac) {
      const float inv_disc = 1.0f / disc;
      const float r2 = r * r;
      const float dr_du = 2.0f * r2 * k * u * inv_disc;
      const float dr_dv = 2.0f * r2 * k * v * inv_disc;
      const float dr_dw = -0.5f * r2 * (1.0f + w * inv_disc);
      const float dr_dk = r2 * rho2 * inv_disc;
      g_cam[0][0] = fx * (r + u * dr_du);
      g_cam[0][1] = fx * u * dr_dv;
      g_cam[0][2] = fx * u * dr_dw;
      g_cam[1][0] = fy * v * dr_du;
      g_cam[1][1] = fy * (r + v * dr_dv);
      g_cam[1][2] = fy * v * dr_dw;
      if constexpr (kTwoF) {
        j_cam[0][0] = ru;
        j_cam[1][1] = rv;
        j_cam[0][2] = 1.0f;
        j_cam[1][3] = 1.0f;
        j_cam[0][4] = fx * u * dr_dk;
        j_cam[1][4] = fy * v * dr_dk;
      } else {
        j_cam[0][0] = ru;
        j_cam[1][0] = rv;
        j_cam[0][1] = 1.0f;
        j_cam[1][2] = 1.0f;
        j_cam[0][3] = fx * u * dr_dk;
        j_cam[1][3] = fy * v * dr_dk;
      }
    }
    return true;
  } else {
    // All remaining models share positive-depth perspective normalization.
    const float depth = cam[2];
    if (!(depth >= kMinDepth)) {
      return false;
    }
    const float inv_z = 1.0f / depth;
    const float u = cam[0] * inv_z;
    const float v = cam[1] * inv_z;

    if constexpr (M == CameraModel::kSimplePinhole) {
      const float f = p[0];
      *rx = f * u + (p[1] - ox);
      *ry = f * v + (p[2] - oy);
      if (need_jac) {
        PerspectiveGrad(u, v, inv_z, f, 0.0f, 0.0f, f, g_cam);
        j_cam[0][0] = u;
        j_cam[1][0] = v;
        j_cam[0][1] = 1.0f;
        j_cam[1][2] = 1.0f;
      }
    } else if constexpr (M == CameraModel::kPinhole ||
                         M == CameraModel::kSkewedPinhole) {
      constexpr bool kSkew = (M == CameraModel::kSkewedPinhole);
      const float fx = p[0], fy = p[1];
      const float s = kSkew ? p[4] : 0.0f;
      *rx = fx * u + s * v + (p[2] - ox);
      *ry = fy * v + (p[3] - oy);
      if (need_jac) {
        PerspectiveGrad(u, v, inv_z, fx, s, 0.0f, fy, g_cam);
        j_cam[0][0] = u;
        j_cam[1][1] = v;
        j_cam[0][2] = 1.0f;
        j_cam[1][3] = 1.0f;
        if constexpr (kSkew) {
          j_cam[0][4] = v;
        }
      }
    } else if constexpr (M == CameraModel::kSimpleRadial ||
                         M == CameraModel::kRadial) {
      constexpr bool kHasK2 = (M == CameraModel::kRadial);
      const float f = p[0], k1 = p[3], k2 = kHasK2 ? p[4] : 0.0f;
      const float r2 = u * u + v * v;
      const float r4 = r2 * r2;
      const float radial = 1.0f + k1 * r2 + (kHasK2 ? k2 * r4 : 0.0f);
      const float xd = u * radial;
      const float yd = v * radial;
      *rx = f * xd + (p[1] - ox);
      *ry = f * yd + (p[2] - oy);
      if (need_jac) {
        const float dr = 2.0f * (k1 + (kHasK2 ? 2.0f * k2 * r2 : 0.0f));
        const float dpx_du = f * (radial + u * u * dr);
        const float dpx_dv = f * (u * v * dr);
        const float dpy_du = dpx_dv;
        const float dpy_dv = f * (radial + v * v * dr);
        PerspectiveGrad(u, v, inv_z, dpx_du, dpx_dv, dpy_du, dpy_dv, g_cam);
        j_cam[0][0] = xd;
        j_cam[1][0] = yd;
        j_cam[0][1] = 1.0f;
        j_cam[1][2] = 1.0f;
        j_cam[0][3] = f * u * r2;
        j_cam[1][3] = f * v * r2;
        if constexpr (kHasK2) {
          j_cam[0][4] = f * u * r4;
          j_cam[1][4] = f * v * r4;
        }
      }
    } else if constexpr (M == CameraModel::kOpenCV) {
      const float fx = p[0], fy = p[1], cx_p = p[2], cy_p = p[3];
      const float k1 = p[4], k2 = p[5], p1 = p[6], p2 = p[7];
      const float u2 = u * u, v2 = v * v, uv = u * v;
      const float r2 = u2 + v2;
      const float r4 = r2 * r2;
      const float radial = 1.0f + k1 * r2 + k2 * r4;
      const float xd = u * radial + 2.0f * p1 * uv + p2 * (r2 + 2.0f * u2);
      const float yd = v * radial + 2.0f * p2 * uv + p1 * (r2 + 2.0f * v2);
      *rx = fx * xd + (cx_p - ox);
      *ry = fy * yd + (cy_p - oy);
      if (need_jac) {
        const float dr = 2.0f * (k1 + 2.0f * k2 * r2);
        const float dxd_du = radial + u2 * dr + 2.0f * p1 * v + 6.0f * p2 * u;
        const float dxd_dv = uv * dr + 2.0f * p1 * u + 2.0f * p2 * v;
        const float dyd_dv = radial + v2 * dr + 6.0f * p1 * v + 2.0f * p2 * u;
        PerspectiveGrad(u,
                        v,
                        inv_z,
                        fx * dxd_du,
                        fx * dxd_dv,
                        fy * dxd_dv,
                        fy * dyd_dv,
                        g_cam);
        j_cam[0][0] = xd;
        j_cam[1][1] = yd;
        j_cam[0][2] = 1.0f;
        j_cam[1][3] = 1.0f;
        j_cam[0][4] = fx * u * r2;
        j_cam[1][4] = fy * v * r2;
        j_cam[0][5] = fx * u * r4;
        j_cam[1][5] = fy * v * r4;
        j_cam[0][6] = fx * 2.0f * uv;
        j_cam[1][6] = fy * (r2 + 2.0f * v2);
        j_cam[0][7] = fx * (r2 + 2.0f * u2);
        j_cam[1][7] = fy * 2.0f * uv;
      }
    } else if constexpr (M == CameraModel::kOpenCVFisheye) {
      float uu, vv, j_fish[4];
      FisheyeFromNormalWithJac(u, v, &uu, &vv, j_fish, need_jac);
      const float fx = p[0], fy = p[1], cx_p = p[2], cy_p = p[3];
      const float k1 = p[4], k2 = p[5], k3 = p[6], k4 = p[7];
      const float th2 = uu * uu + vv * vv;
      const float th4 = th2 * th2;
      const float th6 = th4 * th2;
      const float th8 = th4 * th4;
      const float radial = 1.0f + k1 * th2 + k2 * th4 + k3 * th6 + k4 * th8;
      const float xd = uu * radial;
      const float yd = vv * radial;
      *rx = fx * xd + (cx_p - ox);
      *ry = fy * yd + (cy_p - oy);
      if (need_jac) {
        const float dr =
            2.0f * (k1 + 2.0f * k2 * th2 + 3.0f * k3 * th4 + 4.0f * k4 * th6);
        const float dpx_duu = fx * (radial + uu * uu * dr);
        const float dpx_dvv = fx * (uu * vv * dr);
        const float dpy_duu = fy * (uu * vv * dr);
        const float dpy_dvv = fy * (radial + vv * vv * dr);
        const float dpx_du = dpx_duu * j_fish[0] + dpx_dvv * j_fish[2];
        const float dpx_dv = dpx_duu * j_fish[1] + dpx_dvv * j_fish[3];
        const float dpy_du = dpy_duu * j_fish[0] + dpy_dvv * j_fish[2];
        const float dpy_dv = dpy_duu * j_fish[1] + dpy_dvv * j_fish[3];
        PerspectiveGrad(u, v, inv_z, dpx_du, dpx_dv, dpy_du, dpy_dv, g_cam);
        j_cam[0][0] = xd;
        j_cam[1][1] = yd;
        j_cam[0][2] = 1.0f;
        j_cam[1][3] = 1.0f;
        j_cam[0][4] = fx * uu * th2;
        j_cam[1][4] = fy * vv * th2;
        j_cam[0][5] = fx * uu * th4;
        j_cam[1][5] = fy * vv * th4;
        j_cam[0][6] = fx * uu * th6;
        j_cam[1][6] = fy * vv * th6;
        j_cam[0][7] = fx * uu * th8;
        j_cam[1][7] = fy * vv * th8;
      }
    } else if constexpr (M == CameraModel::kSimpleFisheye ||
                         M == CameraModel::kFisheye ||
                         M == CameraModel::kSimpleRadialFisheye ||
                         M == CameraModel::kRadialFisheye) {
      constexpr bool kTwoF = (M == CameraModel::kFisheye);
      constexpr bool kHasK1 = (M == CameraModel::kSimpleRadialFisheye ||
                               M == CameraModel::kRadialFisheye);
      constexpr bool kHasK2 = (M == CameraModel::kRadialFisheye);
      float uu, vv, j_fish[4];
      FisheyeFromNormalWithJac(u, v, &uu, &vv, j_fish, need_jac);
      const float fx = p[0];
      const float fy = kTwoF ? p[1] : p[0];
      const float cx_p = kTwoF ? p[2] : p[1];
      const float cy_p = kTwoF ? p[3] : p[2];
      const float k1 = kHasK1 ? p[3] : 0.0f;
      const float k2 = kHasK2 ? p[4] : 0.0f;
      const float th2 = uu * uu + vv * vv;
      const float th4 = th2 * th2;
      const float radial =
          1.0f + (kHasK1 ? k1 * th2 : 0.0f) + (kHasK2 ? k2 * th4 : 0.0f);
      const float xd = uu * radial;
      const float yd = vv * radial;
      *rx = fx * xd + (cx_p - ox);
      *ry = fy * yd + (cy_p - oy);
      if (need_jac) {
        const float dr =
            kHasK1 ? 2.0f * (k1 + (kHasK2 ? 2.0f * k2 * th2 : 0.0f)) : 0.0f;
        const float dpx_duu = fx * (radial + uu * uu * dr);
        const float dpx_dvv = fx * (uu * vv * dr);
        const float dpy_duu = fy * (uu * vv * dr);
        const float dpy_dvv = fy * (radial + vv * vv * dr);
        const float dpx_du = dpx_duu * j_fish[0] + dpx_dvv * j_fish[2];
        const float dpx_dv = dpx_duu * j_fish[1] + dpx_dvv * j_fish[3];
        const float dpy_du = dpy_duu * j_fish[0] + dpy_dvv * j_fish[2];
        const float dpy_dv = dpy_duu * j_fish[1] + dpy_dvv * j_fish[3];
        PerspectiveGrad(u, v, inv_z, dpx_du, dpx_dv, dpy_du, dpy_dv, g_cam);
        if constexpr (kTwoF) {
          j_cam[0][0] = xd;
          j_cam[1][1] = yd;
          j_cam[0][2] = 1.0f;
          j_cam[1][3] = 1.0f;
        } else {
          j_cam[0][0] = xd;
          j_cam[1][0] = yd;
          j_cam[0][1] = 1.0f;
          j_cam[1][2] = 1.0f;
          if constexpr (kHasK1) {
            j_cam[0][3] = fx * uu * th2;
            j_cam[1][3] = fy * vv * th2;
          }
          if constexpr (kHasK2) {
            j_cam[0][4] = fx * uu * th4;
            j_cam[1][4] = fy * vv * th4;
          }
        }
      }
    } else if constexpr (M == CameraModel::kFOV) {
      const float fx = p[0], fy = p[1], cx_p = p[2], cy_p = p[3], omega = p[4];
      constexpr float kEps = 1e-4f;
      const float r2 = u * u + v * v;
      const float w2 = omega * omega;
      float factor = 1.0f;
      float dfactor_dr2 = 0.0f;
      float dfactor_dw = 0.0f;
      if (w2 < kEps) {
        factor = w2 / 12.0f - (w2 * r2) / 3.0f + 1.0f;
        dfactor_dr2 = -w2 / 3.0f;
        dfactor_dw = omega / 6.0f - (2.0f / 3.0f) * omega * r2;
      } else if (r2 < kEps) {
        const float t = tanf(0.5f * omega);
        const float t2 = t * t;
        const float t3 = t2 * t;
        const float num = 2.0f * t - (8.0f / 3.0f) * r2 * t3;
        factor = num / omega;
        dfactor_dr2 = -(8.0f / 3.0f) * t3 / omega;
        const float dt_dw = 0.5f * (1.0f + t2);
        const float dnum_dt = 2.0f - 8.0f * r2 * t2;
        dfactor_dw = (dnum_dt * dt_dw * omega - num) / w2;
      } else {
        const float r = sqrtf(r2);
        const float t = tanf(0.5f * omega);
        const float arg = 2.0f * r * t;
        const float num = atanf(arg);
        const float dnum_darg = 1.0f / (1.0f + arg * arg);
        factor = num / (r * omega);
        const float dfactor_dr =
            (dnum_darg * 2.0f * t * r - num) / (r2 * omega);
        dfactor_dr2 = dfactor_dr / (2.0f * r);
        const float dt_dw = 0.5f * (1.0f + t * t);
        dfactor_dw = (dnum_darg * 2.0f * r * dt_dw * omega - num) / (r * w2);
      }
      const float xd = u * factor;
      const float yd = v * factor;
      *rx = fx * xd + (cx_p - ox);
      *ry = fy * yd + (cy_p - oy);
      if (need_jac) {
        const float dpx_du = fx * (factor + 2.0f * u * u * dfactor_dr2);
        const float dpx_dv = fx * (2.0f * u * v * dfactor_dr2);
        const float dpy_du = fy * (2.0f * u * v * dfactor_dr2);
        const float dpy_dv = fy * (factor + 2.0f * v * v * dfactor_dr2);
        PerspectiveGrad(u, v, inv_z, dpx_du, dpx_dv, dpy_du, dpy_dv, g_cam);
        j_cam[0][0] = xd;
        j_cam[1][1] = yd;
        j_cam[0][2] = 1.0f;
        j_cam[1][3] = 1.0f;
        j_cam[0][4] = fx * u * dfactor_dw;
        j_cam[1][4] = fy * v * dfactor_dw;
      }
    }
    return true;
  }
}

template <CameraModel M, int Tangent>
__global__ void ReprojectionKernel(const float* xy,
                                   const int* sfr_indices,
                                   const float* sensor_from_rig,
                                   const size_t num_observations,
                                   const int* ids,
                                   const size_t count,
                                   const float* const* states,
                                   float* residuals,
                                   float* jacobians) {
  constexpr int kJacCols = 2 * Tangent + 3;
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
  const float* pose = states[3 * i];
  const float* camera = states[3 * i + 1];
  const float* point = states[3 * i + 2];

  float rotated[3];
  float rig[3];
  for (int d = 0; d < 3; ++d) {
    const float* row = pose + 4 * d;
    rotated[d] = row[0] * point[0] + row[1] * point[1] + row[2] * point[2];
    rig[d] = rotated[d] + row[3];
  }

  const int sfr_idx = sfr_indices[obs];
  const float* sfr = sfr_idx > 0 ? (sensor_from_rig + 12 * sfr_idx) : nullptr;
  float cam[3];
  if (sfr) {
    for (int d = 0; d < 3; ++d) {
      const float* row = sfr + 4 * d;
      cam[d] = row[0] * rig[0] + row[1] * rig[1] + row[2] * rig[2] + row[3];
    }
  } else {
    cam[0] = rig[0];
    cam[1] = rig[1];
    cam[2] = rig[2];
  }

  float rx = 0.0f, ry = 0.0f;
  float g_cam[2][3];
  float j_cam[2][kMaxCameraParams];
  const bool need_jac = jacobians != nullptr;
  if (!ProjectWithJac<M>(camera,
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
  const int camera_mask = static_cast<int>(camera[kMaxCameraParams]);
  const bool refine_rot = (pose_mask & 1) != 0;
  const bool refine_trans = (pose_mask & 2) != 0;
  constexpr int kCamCols =
      Tangent < kMaxCameraParams ? Tangent : kMaxCameraParams;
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
    float* intrinsics = jac + Tangent;
    for (int c = 0; c < kCamCols; ++c) {
      const float val = j_cam[row][c];
      intrinsics[c] =
          ((camera_mask & (1 << c)) && isfinite(val) && fabsf(val) <= kMaxGrad)
              ? val
              : 0.0f;
    }
    for (int c = kCamCols; c < Tangent; ++c) {
      intrinsics[c] = 0.0f;
    }
  }
}

template <int Tangent>
class Reprojections final
    : public cunls::SizedFactorBatch<2, Tangent, Tangent, 3> {
 public:
  Reprojections(const CameraModel model,
                const float* xy,
                const int* sfr_indices,
                const float* sensor_from_rig,
                const size_t count)
      : cunls::SizedFactorBatch<2, Tangent, Tangent, 3>(count),
        model_(model),
        xy_(xy),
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
    const size_t num_obs = this->NumActiveFactors();
#define COLMAP_CUNLS_LAUNCH(MODEL)                                    \
  case CameraModel::MODEL:                                            \
    ReprojectionKernel<CameraModel::MODEL, Tangent>                   \
        <<<NumBlocks(count), kThreads, 0, stream>>>(xy_,              \
                                                    sfr_indices_,     \
                                                    sensor_from_rig_, \
                                                    num_obs,          \
                                                    ids,              \
                                                    count,            \
                                                    states,           \
                                                    residuals,        \
                                                    jacobians);       \
    break
    switch (model_) {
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
      COLMAP_CUNLS_LAUNCH(kEquirectangular);
      COLMAP_CUNLS_LAUNCH(kSkewedPinhole);
      default:
        return false;
    }
#undef COLMAP_CUNLS_LAUNCH
    CheckCuda(cudaGetLastError());
    return true;
  }

 private:
  const CameraModel model_;
  const float* xy_;
  const int* sfr_indices_;
  const float* sensor_from_rig_;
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

struct ModelBucket {
  CameraModel model;
  std::vector<int> indices;
  std::vector<float> xy;
  std::vector<int> sfr_indices;
};

template <int Tangent>
struct DeviceModelBucket {
  DeviceModelBucket(const ModelBucket& host, const float* sensor_from_rig)
      : indices(host.indices),
        xy(host.xy),
        sfr_indices(host.sfr_indices),
        batch(host.model,
              xy.data(),
              sfr_indices.data(),
              sensor_from_rig,
              host.sfr_indices.size()) {}

  cunls::DeviceVector<int> indices;
  cunls::DeviceVector<float> xy;
  cunls::DeviceVector<int> sfr_indices;
  Reprojections<Tangent> batch;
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
    for (int j = 0; j < camera.num_params; ++j) {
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

template <int Tangent>
void SolveWithTangent(const SolveOptions& options,
                      Scene& scene,
                      SolveResult& result) {
  constexpr int kJacCols = 2 * Tangent + 3;
  const size_t np = scene.poses.size();
  const size_t nc = scene.cameras.size();
  const size_t nx = scene.points.size();
  const size_t no = scene.observations.size();
  const size_t nsfr = scene.sensor_from_rig.size();
  if (np > INT_MAX / kPoseSize || nc > INT_MAX / Tangent || nx > INT_MAX / 3 ||
      no > INT_MAX / (2 * kJacCols)) {
    throw std::invalid_argument("Graph exceeds cuNLS 32-bit indexing");
  }

  std::vector<float> poses, cameras, points, sfr_data;
  std::vector<int> fixed_poses, fixed_cameras, fixed_points;
  poses.reserve(np * kPoseSize);
  cameras.reserve(nc * kCameraSize);
  points.reserve(nx * 3);
  sfr_data.reserve(nsfr * 12);

  for (const auto& sfr : scene.sensor_from_rig) {
    Append(sfr, sfr_data);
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
  for (int i = 0; i < static_cast<int>(nc); ++i) {
    const Camera& camera = scene.cameras[i];
    if (camera.num_params <= 0 || camera.num_params > kMaxCameraParams) {
      throw std::invalid_argument("Invalid cuNLS camera parameter count");
    }
    int mask = 0;
    for (int j = 0; j < camera.num_params; ++j) {
      if (camera.refine[j]) {
        mask |= 1 << j;
      }
    }
    if (!mask) {
      fixed_cameras.push_back(i);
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
    auto it = std::find_if(
        host_buckets.begin(),
        host_buckets.end(),
        [model](const ModelBucket& b) { return b.model == model; });
    if (it == host_buckets.end()) {
      host_buckets.push_back({model, {}, {}, {}});
      it = std::prev(host_buckets.end());
    }
    it->indices.insert(it->indices.end(), {obs.pose, obs.camera, obs.point});
    it->xy.push_back(ToFloat(obs.x));
    it->xy.push_back(ToFloat(obs.y));
    it->sfr_indices.push_back(obs.sensor_from_rig);
  }

  std::vector<int> prior_cameras, prior_param_idxs;
  std::vector<float> prior_weights, prior_targets;
  prior_cameras.reserve(scene.priors.size());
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
    prior_cameras.push_back(prior.camera);
    prior_param_idxs.push_back(prior.param_idx);
    prior_weights.push_back(ToFloat(prior.weight));
    prior_targets.push_back(ToFloat(prior.target));
  }

  DeviceGuard guard(options.device);
  cunls::CudaStream stream(true);
  StateStorage<MaskedStates<kPoseSize, Tangent>> pose_states(
      poses, fixed_poses, np);
  StateStorage<MaskedStates<kCameraSize, Tangent>> camera_states(
      cameras, fixed_cameras, nc);
  StateStorage<cunls::VectorStateBatch<3>> point_states(
      points, fixed_points, nx);
  cunls::DeviceVector<float> device_sfr(sfr_data);

  cunls::Problem problem;
  problem.AddStateBatch(&pose_states.batch);
  problem.AddStateBatch(&camera_states.batch);
  problem.AddStateBatch(&point_states.batch);

  std::vector<std::unique_ptr<DeviceModelBucket<Tangent>>> device_buckets;
  device_buckets.reserve(host_buckets.size());
  for (const auto& bucket : host_buckets) {
    device_buckets.push_back(std::make_unique<DeviceModelBucket<Tangent>>(
        bucket, device_sfr.data()));
    auto& dev = *device_buckets.back();
    problem.AddFactorBatch(
        &dev.batch,
        {&pose_states.batch, &camera_states.batch, &point_states.batch},
        dev.indices.data());
  }

  cunls::DeviceVector<int> dev_prior_cameras(prior_cameras);
  cunls::DeviceVector<int> dev_prior_param_idxs(prior_param_idxs);
  cunls::DeviceVector<float> dev_prior_weights(prior_weights);
  cunls::DeviceVector<float> dev_prior_targets(prior_targets);
  ExtraParamPriors<Tangent> extra_param_priors(dev_prior_param_idxs.data(),
                                               dev_prior_weights.data(),
                                               dev_prior_targets.data(),
                                               prior_cameras.size());
  if (!prior_cameras.empty()) {
    problem.AddFactorBatch(
        &extra_param_priors,
        std::vector<cunls::StateBatch*>{&camera_states.batch},
        dev_prior_cameras.data());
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

void SolveImpl(const SolveOptions& options, Scene& scene, SolveResult& result) {
  if (scene.poses.empty() || scene.cameras.empty() || scene.points.empty() ||
      scene.observations.empty() || scene.sensor_from_rig.empty() ||
      options.max_iterations <= 0) {
    throw std::invalid_argument("Invalid cuNLS graph or solver options");
  }
  bool need_tangent9 = false;
  for (const Camera& camera : scene.cameras) {
    for (int j = 6; j < camera.num_params && j < kMaxCameraParams; ++j) {
      if (camera.refine[j]) {
        need_tangent9 = true;
        break;
      }
    }
    if (need_tangent9) {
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
