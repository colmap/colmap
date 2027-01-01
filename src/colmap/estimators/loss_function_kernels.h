// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Dependency-free scalar robust loss evaluation kernels shared between host
// C++ (Ceres) and CUDA/HIP (cuNLS) code.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define COLMAP_LOSS_KERNEL_HD __host__ __device__
#else
#define COLMAP_LOSS_KERNEL_HD
#endif

namespace colmap {
namespace loss_kernels {

// Redescending Geman-McClure loss:
//   rho(s) = (c * s) / (c + s), where c = a^2, inv_c = 1 / c, s = ||r||^2.
// Scaled so rho'(0) = 1, matching Ceres's CauchyLoss convention.
template <typename T>
COLMAP_LOSS_KERNEL_HD inline void EvaluateGemanMcClureLoss(const T s,
                                                           const T c,
                                                           const T inv_c,
                                                           T rho[3]) {
  if (s > c) {
    const T t = c / s;
    const T inv = T(1) / (T(1) + t);
    const T u = t * inv;
    rho[0] = c * inv;
    rho[1] = u * u;
    rho[2] = -T(2) * rho[1] * (inv / s);
  } else {
    const T inv = T(1) / (T(1) + s * inv_c);
    rho[0] = s * inv;
    rho[1] = inv * inv;
    rho[2] = -T(2) * rho[1] * inv * inv_c;
  }
}

}  // namespace loss_kernels
}  // namespace colmap

#undef COLMAP_LOSS_KERNEL_HD
