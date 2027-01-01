// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Dependency-free scalar projection and analytic Jacobian kernels for all
// COLMAP camera models. This header intentionally avoids Eigen, Ceres, Boost,
// and STL containers so it can be compiled identically by both host C++ and
// CUDA/HIP device compilers (e.g. double on CPU, float on GPU).

#include <cmath>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define COLMAP_PROJECTION_KERNEL_HD __host__ __device__
#else
#define COLMAP_PROJECTION_KERNEL_HD
#endif

namespace colmap {
namespace camera_kernels {

namespace internal {

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool HasProjectableDepth(
    const T w, const bool check_cheirality, const T min_depth) {
  return check_cheirality ? (w >= min_depth) : (std::abs(w) >= min_depth);
}

// Fisheye (equidistant) projection: maps normalized coordinates
// (a, b) = (u/w, v/w) to projected fisheye coordinates (uu, vv). When
// J_fisheye is non-null it receives the 2x2 Jacobian d(uu, vv) / d(a, b)
// in row-major order. Uses a 3-term Taylor expansion near r = 0 so both float
// and double avoid catastrophic cancellation in (r/(1+r^2) - atan(r)) / r^3.
template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline void FisheyeProjectionWithJac(
    const T a, const T b, T* uu, T* vv, T* J_fisheye) {
  const T r2 = a * a + b * b;
  constexpr T kTaylorThresh = std::is_same_v<T, float> ? T(1e-3) : T(1e-6);
  T s;
  T g = T(0);
  if (r2 < kTaylorThresh) {
    const T r4 = r2 * r2;
    s = T(1) - r2 / T(3) + r4 / T(5);
    if (J_fisheye) {
      g = -T(2) / T(3) + (T(4) / T(5)) * r2 - (T(6) / T(7)) * r4;
    }
  } else {
    const T r = std::sqrt(r2);
    const T theta = std::atan(r);
    s = theta / r;
    if (J_fisheye) {
      g = (r / (T(1) + r2) - theta) / (r2 * r);
    }
  }
  *uu = s * a;
  *vv = s * b;
  if (J_fisheye) {
    J_fisheye[0] = s + a * a * g;
    J_fisheye[1] = a * b * g;
    J_fisheye[2] = a * b * g;
    J_fisheye[3] = s + b * b * g;
  }
}

// Solves the one-parameter division model's projection scale
// r = 2 / (w + sqrt(w^2 - 4*k*rho2)) with rho2 = u^2 + v^2.
template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool DivisionScaleWithJac(const T u,
                                                             const T v,
                                                             const T w,
                                                             const T k,
                                                             const T min_depth,
                                                             T* r,
                                                             T* dr_du,
                                                             T* dr_dv,
                                                             T* dr_dw,
                                                             T* dr_dk) {
  const T rho2 = u * u + v * v;
  const T disc_sq = w * w - T(4) * rho2 * k;
  if (!(disc_sq >= T(0))) {
    return false;
  }
  const T disc = std::sqrt(disc_sq);
  const T denom = w + disc;
  if (!(denom >= min_depth)) {
    return false;
  }
  *r = T(2) / denom;
  if (dr_du) {
    if (!(disc >= min_depth)) {
      return false;
    }
    const T inv_disc = T(1) / disc;
    const T r_sq = *r * *r;
    *dr_du = T(2) * r_sq * k * u * inv_disc;
    *dr_dv = T(2) * r_sq * k * v * inv_disc;
    *dr_dw = -T(0.5) * r_sq * (T(1) + w * inv_disc);
    *dr_dk = r_sq * rho2 * inv_disc;
  }
  return true;
}

// Multiplies two row-major 2x2 matrices: out = lhs * rhs.
template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline void MatMul2x2(const T* lhs,
                                                  const T* rhs,
                                                  T* out) {
  out[0] = lhs[0] * rhs[0] + lhs[1] * rhs[2];
  out[1] = lhs[0] * rhs[1] + lhs[1] * rhs[3];
  out[2] = lhs[2] * rhs[0] + lhs[3] * rhs[2];
  out[3] = lhs[2] * rhs[1] + lhs[3] * rhs[3];
}

// Given J_ab (row-major 2x2) = d(x, y) / d(a, b) with a = u/w and b = v/w,
// computes the 2x3 Jacobian J_uvw = d(x, y) / d(u, v, w).
template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline void UvwJacFromAbJac(
    const T* J_ab, const T a, const T b, const T inv_w, T* J_uvw) {
  J_uvw[0] = J_ab[0] * inv_w;
  J_uvw[1] = J_ab[1] * inv_w;
  J_uvw[2] = -(J_ab[0] * a + J_ab[1] * b) * inv_w;
  J_uvw[3] = J_ab[2] * inv_w;
  J_uvw[4] = J_ab[3] * inv_w;
  J_uvw[5] = -(J_ab[2] * a + J_ab[3] * b) * inv_w;
}

}  // namespace internal

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SimplePinholeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  *x = f * uu + c1;
  *y = f * vv + c2;

  if (J_uvw) {
    const T f_inv_w = f * inv_w;
    J_uvw[0] = f_inv_w;
    J_uvw[1] = T(0);
    J_uvw[2] = -f_inv_w * uu;
    J_uvw[3] = T(0);
    J_uvw[4] = f_inv_w;
    J_uvw[5] = -f_inv_w * vv;
  }

  if (J_params) {
    J_params[0] = uu;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = vv;
    J_params[4] = T(0);
    J_params[5] = T(1);
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool PinholeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  *x = f1 * uu + c1;
  *y = f2 * vv + c2;

  if (J_uvw) {
    J_uvw[0] = f1 * inv_w;
    J_uvw[1] = T(0);
    J_uvw[2] = -f1 * inv_w * uu;
    J_uvw[3] = T(0);
    J_uvw[4] = f2 * inv_w;
    J_uvw[5] = -f2 * inv_w * vv;
  }

  if (J_params) {
    J_params[0] = uu;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = T(0);
    J_params[5] = vv;
    J_params[6] = T(0);
    J_params[7] = T(1);
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SimpleRadialImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];
  const T k = params[3];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T r2 = uu2 + vv2;
  const T k_r2 = k * r2;
  const T alpha = T(1) + k_r2;
  const T xd = alpha * uu;
  const T yd = alpha * vv;

  *x = f * xd + c1;
  *y = f * yd + c2;

  if (J_uvw) {
    const T two_k = T(2) * k;
    const T f_inv_w = f * inv_w;
    const T beta = T(1) + T(3) * k_r2;
    const T two_k_uu_vv = two_k * uu * vv;

    J_uvw[0] = f_inv_w * (alpha + two_k * uu2);
    J_uvw[1] = f_inv_w * two_k_uu_vv;
    J_uvw[2] = -f_inv_w * uu * beta;
    J_uvw[3] = f_inv_w * two_k_uu_vv;
    J_uvw[4] = f_inv_w * (alpha + two_k * vv2);
    J_uvw[5] = -f_inv_w * vv * beta;
  }

  if (J_params) {
    J_params[0] = xd;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = f * uu * r2;
    J_params[4] = yd;
    J_params[5] = T(0);
    J_params[6] = T(1);
    J_params[7] = f * vv * r2;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool RadialImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];
  const T k1 = params[3];
  const T k2 = params[4];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T r2 = uu2 + vv2;
  const T r4 = r2 * r2;
  const T radial = k1 * r2 + k2 * r4;
  const T xd = uu * (T(1) + radial);
  const T yd = vv * (T(1) + radial);

  *x = f * xd + c1;
  *y = f * yd + c2;

  if (J_uvw) {
    const T d_radial_d_r2 = k1 + T(2) * k2 * r2;
    const T cross = T(2) * uu * vv * d_radial_d_r2;
    const T a00 = f * (T(1) + radial + T(2) * uu2 * d_radial_d_r2);
    const T a01 = f * cross;
    const T a10 = f * cross;
    const T a11 = f * (T(1) + radial + T(2) * vv2 * d_radial_d_r2);

    J_uvw[0] = a00 * inv_w;
    J_uvw[1] = a01 * inv_w;
    J_uvw[2] = -(a00 * uu + a01 * vv) * inv_w;
    J_uvw[3] = a10 * inv_w;
    J_uvw[4] = a11 * inv_w;
    J_uvw[5] = -(a10 * uu + a11 * vv) * inv_w;
  }

  if (J_params) {
    J_params[0] = xd;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = f * uu * r2;
    J_params[4] = f * uu * r4;
    J_params[5] = yd;
    J_params[6] = T(0);
    J_params[7] = T(1);
    J_params[8] = f * vv * r2;
    J_params[9] = f * vv * r4;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool OpenCVImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T k1 = params[4];
  const T k2 = params[5];
  const T p1 = params[6];
  const T p2 = params[7];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T uv = uu * vv;
  const T r2 = uu2 + vv2;
  const T r4 = r2 * r2;
  const T radial = k1 * r2 + k2 * r4;

  const T du = uu * radial + T(2) * p1 * uv + p2 * (r2 + T(2) * uu2);
  const T dv = vv * radial + T(2) * p2 * uv + p1 * (r2 + T(2) * vv2);
  const T xd = uu + du;
  const T yd = vv + dv;

  *x = f1 * xd + c1;
  *y = f2 * yd + c2;

  if (J_uvw) {
    const T d_radial_d_r2 = k1 + T(2) * k2 * r2;
    const T cross = T(2) * uv * d_radial_d_r2;
    const T du_duu =
        radial + T(2) * uu2 * d_radial_d_r2 + T(2) * p1 * vv + T(6) * p2 * uu;
    const T du_dvv = cross + T(2) * p1 * uu + T(2) * p2 * vv;
    const T dv_duu = cross + T(2) * p2 * vv + T(2) * p1 * uu;
    const T dv_dvv =
        radial + T(2) * vv2 * d_radial_d_r2 + T(2) * p2 * uu + T(6) * p1 * vv;

    const T a00 = f1 * (T(1) + du_duu);
    const T a01 = f1 * du_dvv;
    const T a10 = f2 * dv_duu;
    const T a11 = f2 * (T(1) + dv_dvv);

    J_uvw[0] = a00 * inv_w;
    J_uvw[1] = a01 * inv_w;
    J_uvw[2] = -(a00 * uu + a01 * vv) * inv_w;
    J_uvw[3] = a10 * inv_w;
    J_uvw[4] = a11 * inv_w;
    J_uvw[5] = -(a10 * uu + a11 * vv) * inv_w;
  }

  if (J_params) {
    J_params[0] = xd;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * uu * r2;
    J_params[5] = f1 * uu * r4;
    J_params[6] = f1 * T(2) * uv;
    J_params[7] = f1 * (r2 + T(2) * uu2);
    J_params[8] = T(0);
    J_params[9] = yd;
    J_params[10] = T(0);
    J_params[11] = T(1);
    J_params[12] = f2 * vv * r2;
    J_params[13] = f2 * vv * r4;
    J_params[14] = f2 * (r2 + T(2) * vv2);
    J_params[15] = f2 * T(2) * uv;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool FullOpenCVImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T k1 = params[4];
  const T k2 = params[5];
  const T p1 = params[6];
  const T p2 = params[7];
  const T k3 = params[8];
  const T k4 = params[9];
  const T k5 = params[10];
  const T k6 = params[11];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T uv = uu * vv;
  const T r2 = uu2 + vv2;
  const T r4 = r2 * r2;
  const T r6 = r4 * r2;

  const T num = T(1) + k1 * r2 + k2 * r4 + k3 * r6;
  const T den = T(1) + k4 * r2 + k5 * r4 + k6 * r6;
  if (!(std::abs(den) >= min_depth)) {
    return false;
  }
  const T inv_den = T(1) / den;
  const T radial = num * inv_den;

  const T xd = uu * radial + T(2) * p1 * uv + p2 * (r2 + T(2) * uu2);
  const T yd = vv * radial + T(2) * p2 * uv + p1 * (r2 + T(2) * vv2);

  *x = f1 * xd + c1;
  *y = f2 * yd + c2;

  if (J_uvw) {
    const T num_prime = k1 + T(2) * k2 * r2 + T(3) * k3 * r4;
    const T den_prime = k4 + T(2) * k5 * r2 + T(3) * k6 * r4;
    const T d_radial_d_r2 = (num_prime - radial * den_prime) * inv_den;
    const T cross = T(2) * uv * d_radial_d_r2;
    const T xd_duu =
        radial + T(2) * uu2 * d_radial_d_r2 + T(2) * p1 * vv + T(6) * p2 * uu;
    const T xd_dvv = cross + T(2) * p1 * uu + T(2) * p2 * vv;
    const T yd_duu = cross + T(2) * p2 * vv + T(2) * p1 * uu;
    const T yd_dvv =
        radial + T(2) * vv2 * d_radial_d_r2 + T(2) * p2 * uu + T(6) * p1 * vv;

    const T a00 = f1 * xd_duu;
    const T a01 = f1 * xd_dvv;
    const T a10 = f2 * yd_duu;
    const T a11 = f2 * yd_dvv;

    J_uvw[0] = a00 * inv_w;
    J_uvw[1] = a01 * inv_w;
    J_uvw[2] = -(a00 * uu + a01 * vv) * inv_w;
    J_uvw[3] = a10 * inv_w;
    J_uvw[4] = a11 * inv_w;
    J_uvw[5] = -(a10 * uu + a11 * vv) * inv_w;
  }

  if (J_params) {
    const T num_k1 = r2 * inv_den;
    const T num_k2 = r4 * inv_den;
    const T num_k3 = r6 * inv_den;
    const T neg_radial_inv_den = -radial * inv_den;
    const T den_k4 = neg_radial_inv_den * r2;
    const T den_k5 = neg_radial_inv_den * r4;
    const T den_k6 = neg_radial_inv_den * r6;

    J_params[0] = xd;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * uu * num_k1;
    J_params[5] = f1 * uu * num_k2;
    J_params[6] = f1 * T(2) * uv;
    J_params[7] = f1 * (r2 + T(2) * uu2);
    J_params[8] = f1 * uu * num_k3;
    J_params[9] = f1 * uu * den_k4;
    J_params[10] = f1 * uu * den_k5;
    J_params[11] = f1 * uu * den_k6;
    J_params[12] = T(0);
    J_params[13] = yd;
    J_params[14] = T(0);
    J_params[15] = T(1);
    J_params[16] = f2 * vv * num_k1;
    J_params[17] = f2 * vv * num_k2;
    J_params[18] = f2 * (r2 + T(2) * vv2);
    J_params[19] = f2 * T(2) * uv;
    J_params[20] = f2 * vv * num_k3;
    J_params[21] = f2 * vv * den_k4;
    J_params[22] = f2 * vv * den_k5;
    J_params[23] = f2 * vv * den_k6;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool FOVImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T omega = params[4];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  const T radius2 = a * a + b * b;
  const T omega2 = omega * omega;

  constexpr T kEpsilon = T(1e-4);

  T factor = T(0);
  T factor_r = T(0);
  T factor_omega = T(0);
  if (omega2 < kEpsilon) {
    factor = omega2 / T(12) - (omega2 * radius2) / T(3) + T(1);
    factor_r = -omega2 / T(3);
    factor_omega = omega / T(6) - T(2) * omega * radius2 / T(3);
  } else if (std::is_same_v<T, float> && omega2 < T(1e-3)) {
    // Bridge small-omega FP32 cancellation in the atan branch with the next
    // exact Taylor term O(omega^4).
    const T omega4 = omega2 * omega2;
    const T c4 = T(1) / T(120) - radius2 / T(12) + (radius2 * radius2) / T(5);
    factor = T(1) + omega2 * (T(1) / T(12) - radius2 / T(3)) + omega4 * c4;
    factor_r =
        -omega2 / T(3) + omega4 * (-T(1) / T(12) + T(2) * radius2 / T(5));
    factor_omega = omega * (T(1) / T(6) - T(2) * radius2 / T(3)) +
                   T(4) * omega2 * omega * c4;
  } else if (radius2 < kEpsilon) {
    const T t = std::tan(omega / T(2));
    const T t2 = t * t;
    const T Q = t * (T(4) * t2 * radius2 - T(3));
    factor = -T(2) * Q / (T(3) * omega);
    factor_r = -T(8) * t * t2 / (T(3) * omega);
    const T dt_domega = T(0.5) * (T(1) + t2);
    const T Q_omega = dt_domega * (T(12) * t2 * radius2 - T(3));
    factor_omega = -T(2) / (T(3) * omega2) * (Q_omega * omega - Q);
  } else {
    const T radius = std::sqrt(radius2);
    const T t = std::tan(omega / T(2));
    const T arg = T(2) * radius * t;
    const T atan_arg = std::atan(arg);
    const T inv_denom_arg = T(1) / (T(1) + arg * arg);
    factor = atan_arg / (radius * omega);
    factor_r = (T(2) * t * radius * inv_denom_arg - atan_arg) /
               (T(2) * radius2 * radius * omega);
    factor_omega =
        (radius * omega * (T(1) + t * t) * inv_denom_arg - atan_arg) /
        (radius * omega2);
  }

  const T du = a * factor;
  const T dv = b * factor;

  *x = f1 * du + c1;
  *y = f2 * dv + c2;

  if (J_uvw) {
    const T cross = T(2) * a * b * factor_r;
    const T da00 = factor + T(2) * a * a * factor_r;
    const T da11 = factor + T(2) * b * b * factor_r;
    const T J_ab[4] = {f1 * da00, f1 * cross, f2 * cross, f2 * da11};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = du;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * a * factor_omega;
    J_params[5] = T(0);
    J_params[6] = dv;
    J_params[7] = T(0);
    J_params[8] = T(1);
    J_params[9] = f2 * b * factor_omega;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SimpleRadialFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];
  const T k = params[3];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T t2 = uu2 + vv2;
  const T radial = k * t2;
  const T uu_d = uu + uu * radial;
  const T vv_d = vv + vv * radial;

  *x = f * uu_d + c1;
  *y = f * vv_d + c2;

  if (J_uvw) {
    const T two_k = T(2) * k;
    const T ipjd[4] = {T(1) + radial + two_k * uu2,
                       two_k * uu * vv,
                       two_k * uu * vv,
                       T(1) + radial + two_k * vv2};
    T m[4];
    internal::MatMul2x2(ipjd, J_fisheye, m);
    const T J_ab[4] = {f * m[0], f * m[1], f * m[2], f * m[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu_d;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = f * uu * t2;
    J_params[4] = vv_d;
    J_params[5] = T(0);
    J_params[6] = T(1);
    J_params[7] = f * vv * t2;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool RadialFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];
  const T k1 = params[3];
  const T k2 = params[4];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T t2 = uu2 + vv2;
  const T t4 = t2 * t2;
  const T radial = k1 * t2 + k2 * t4;
  const T uu_d = uu + uu * radial;
  const T vv_d = vv + vv * radial;

  *x = f * uu_d + c1;
  *y = f * vv_d + c2;

  if (J_uvw) {
    const T d_radial = k1 + T(2) * k2 * t2;
    const T cross = T(2) * uu * vv * d_radial;
    const T ipjd[4] = {T(1) + radial + T(2) * uu2 * d_radial,
                       cross,
                       cross,
                       T(1) + radial + T(2) * vv2 * d_radial};
    T m[4];
    internal::MatMul2x2(ipjd, J_fisheye, m);
    const T J_ab[4] = {f * m[0], f * m[1], f * m[2], f * m[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu_d;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = f * uu * t2;
    J_params[4] = f * uu * t4;
    J_params[5] = vv_d;
    J_params[6] = T(0);
    J_params[7] = T(1);
    J_params[8] = f * vv * t2;
    J_params[9] = f * vv * t4;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool OpenCVFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T k1 = params[4];
  const T k2 = params[5];
  const T k3 = params[6];
  const T k4 = params[7];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T t2 = uu2 + vv2;
  const T t4 = t2 * t2;
  const T t6 = t4 * t2;
  const T t8 = t4 * t4;
  const T radial = k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8;
  const T uu_d = uu + uu * radial;
  const T vv_d = vv + vv * radial;

  *x = f1 * uu_d + c1;
  *y = f2 * vv_d + c2;

  if (J_uvw) {
    const T d_radial = k1 + T(2) * k2 * t2 + T(3) * k3 * t4 + T(4) * k4 * t6;
    const T cross = T(2) * uu * vv * d_radial;
    const T ipjd[4] = {T(1) + radial + T(2) * uu2 * d_radial,
                       cross,
                       cross,
                       T(1) + radial + T(2) * vv2 * d_radial};
    T m[4];
    internal::MatMul2x2(ipjd, J_fisheye, m);
    const T J_ab[4] = {f1 * m[0], f1 * m[1], f2 * m[2], f2 * m[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu_d;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * uu * t2;
    J_params[5] = f1 * uu * t4;
    J_params[6] = f1 * uu * t6;
    J_params[7] = f1 * uu * t8;
    J_params[8] = T(0);
    J_params[9] = vv_d;
    J_params[10] = T(0);
    J_params[11] = T(1);
    J_params[12] = f2 * vv * t2;
    J_params[13] = f2 * vv * t4;
    J_params[14] = f2 * vv * t6;
    J_params[15] = f2 * vv * t8;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool ThinPrismFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T k1 = params[4];
  const T k2 = params[5];
  const T p1 = params[6];
  const T p2 = params[7];
  const T k3 = params[8];
  const T k4 = params[9];
  const T sx1 = params[10];
  const T sy1 = params[11];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  const T uu2 = uu * uu;
  const T vv2 = vv * vv;
  const T uv = uu * vv;
  const T r2 = uu2 + vv2;
  const T r4 = r2 * r2;
  const T r6 = r4 * r2;
  const T r8 = r4 * r4;
  const T radial = k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8;
  const T du = uu * radial + T(2) * p1 * uv + p2 * (r2 + T(2) * uu2) + sx1 * r2;
  const T dv = vv * radial + T(2) * p2 * uv + p1 * (r2 + T(2) * vv2) + sy1 * r2;
  const T uu_d = uu + du;
  const T vv_d = vv + dv;

  *x = f1 * uu_d + c1;
  *y = f2 * vv_d + c2;

  if (J_uvw) {
    const T d_radial = k1 + T(2) * k2 * r2 + T(3) * k3 * r4 + T(4) * k4 * r6;
    const T cross = T(2) * uv * d_radial;
    const T du_duu = radial + T(2) * uu2 * d_radial + T(2) * p1 * vv +
                     T(6) * p2 * uu + T(2) * sx1 * uu;
    const T du_dvv = cross + T(2) * p1 * uu + T(2) * p2 * vv + T(2) * sx1 * vv;
    const T dv_duu = cross + T(2) * p2 * vv + T(2) * p1 * uu + T(2) * sy1 * uu;
    const T dv_dvv = radial + T(2) * vv2 * d_radial + T(2) * p2 * uu +
                     T(6) * p1 * vv + T(2) * sy1 * vv;
    const T ipjd[4] = {T(1) + du_duu, du_dvv, dv_duu, T(1) + dv_dvv};
    T m[4];
    internal::MatMul2x2(ipjd, J_fisheye, m);
    const T J_ab[4] = {f1 * m[0], f1 * m[1], f2 * m[2], f2 * m[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu_d;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * uu * r2;
    J_params[5] = f1 * uu * r4;
    J_params[6] = f1 * T(2) * uv;
    J_params[7] = f1 * (r2 + T(2) * uu2);
    J_params[8] = f1 * uu * r6;
    J_params[9] = f1 * uu * r8;
    J_params[10] = f1 * r2;
    J_params[11] = T(0);
    J_params[12] = T(0);
    J_params[13] = vv_d;
    J_params[14] = T(0);
    J_params[15] = T(1);
    J_params[16] = f2 * vv * r2;
    J_params[17] = f2 * vv * r4;
    J_params[18] = f2 * (r2 + T(2) * vv2);
    J_params[19] = f2 * T(2) * uv;
    J_params[20] = f2 * vv * r6;
    J_params[21] = f2 * vv * r8;
    J_params[22] = T(0);
    J_params[23] = f2 * r2;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool RadTanThinPrismFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T* k = &params[4];  // k0..k5
  const T p0 = params[10];
  const T p1 = params[11];
  const T s0 = params[12];
  const T s1 = params[13];
  const T s2 = params[14];
  const T s3 = params[15];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  const T theta2 = uu * uu + vv * vv;
  T th_radial = T(1);
  T d_th_radial = T(0);
  T theta_pow[6];
  T power = T(1);
  for (int i = 0; i < 6; ++i) {
    const T prev_power = power;
    power *= theta2;
    theta_pow[i] = power;
    th_radial += k[i] * power;
    d_th_radial += static_cast<T>(i + 1) * k[i] * prev_power;
  }

  const T xr = th_radial * uu;
  const T yr = th_radial * vv;

  const T xr2 = xr * xr;
  const T yr2 = yr * yr;
  const T xyr = xr * yr;
  const T r2 = xr2 + yr2;
  const T r4 = r2 * r2;

  const T dx_tang = T(2) * p1 * xyr + p0 * (r2 + T(2) * xr2);
  const T dy_tang = T(2) * p0 * xyr + p1 * (r2 + T(2) * yr2);
  const T dx_tp = s0 * r2 + s1 * r4;
  const T dy_tp = s2 * r2 + s3 * r4;

  const T X = xr + dx_tang + dx_tp;
  const T Y = yr + dy_tang + dy_tp;

  *x = f1 * X + c1;
  *y = f2 * Y + c2;

  if (J_uvw || J_params) {
    const T B00 = T(1) + T(2) * p1 * yr + T(6) * p0 * xr + T(2) * s0 * xr +
                  T(4) * s1 * xr * r2;
    const T B01 =
        T(2) * p1 * xr + T(2) * p0 * yr + T(2) * s0 * yr + T(4) * s1 * yr * r2;
    const T B10 =
        T(2) * p0 * yr + T(2) * p1 * xr + T(2) * s2 * xr + T(4) * s3 * xr * r2;
    const T B11 = T(1) + T(2) * p0 * xr + T(6) * p1 * yr + T(2) * s2 * yr +
                  T(4) * s3 * yr * r2;

    if (J_uvw) {
      const T cross = T(2) * uu * vv * d_th_radial;
      const T A[4] = {th_radial + T(2) * uu * uu * d_th_radial,
                      cross,
                      cross,
                      th_radial + T(2) * vv * vv * d_th_radial};
      const T B[4] = {B00, B01, B10, B11};
      T m2[4];
      internal::MatMul2x2(B, A, m2);
      T m[4];
      internal::MatMul2x2(m2, J_fisheye, m);
      const T J_ab[4] = {f1 * m[0], f1 * m[1], f2 * m[2], f2 * m[3]};
      internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
    }

    if (J_params) {
      for (int j = 0; j < 32; ++j) {
        J_params[j] = T(0);
      }
      J_params[0] = X;
      J_params[2] = T(1);
      J_params[16 + 1] = Y;
      J_params[16 + 3] = T(1);

      for (int i = 0; i < 6; ++i) {
        const T dxr = uu * theta_pow[i];
        const T dyr = vv * theta_pow[i];
        J_params[4 + i] = f1 * (B00 * dxr + B01 * dyr);
        J_params[16 + 4 + i] = f2 * (B10 * dxr + B11 * dyr);
      }

      J_params[10] = f1 * (r2 + T(2) * xr2);
      J_params[11] = f1 * T(2) * xyr;
      J_params[16 + 10] = f2 * T(2) * xyr;
      J_params[16 + 11] = f2 * (r2 + T(2) * yr2);

      J_params[12] = f1 * r2;
      J_params[13] = f1 * r4;
      J_params[16 + 14] = f2 * r2;
      J_params[16 + 15] = f2 * r4;
    }
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SimpleFisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  *x = f * uu + c1;
  *y = f * vv + c2;

  if (J_uvw) {
    const T J_ab[4] = {
        f * J_fisheye[0], f * J_fisheye[1], f * J_fisheye[2], f * J_fisheye[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = vv;
    J_params[4] = T(0);
    J_params[5] = T(1);
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool FisheyeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];

  const T inv_w = T(1) / w;
  const T a = u * inv_w;
  const T b = v * inv_w;

  T uu, vv, J_fisheye[4] = {};
  internal::FisheyeProjectionWithJac(
      a, b, &uu, &vv, J_uvw ? J_fisheye : nullptr);

  *x = f1 * uu + c1;
  *y = f2 * vv + c2;

  if (J_uvw) {
    const T J_ab[4] = {f1 * J_fisheye[0],
                       f1 * J_fisheye[1],
                       f2 * J_fisheye[2],
                       f2 * J_fisheye[3]};
    internal::UvwJacFromAbJac(J_ab, a, b, inv_w, J_uvw);
  }

  if (J_params) {
    J_params[0] = uu;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = T(0);
    J_params[5] = vv;
    J_params[6] = T(0);
    J_params[7] = T(1);
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SimpleDivisionImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool /*check_cheirality*/ = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  const T f = params[0];
  const T c1 = params[1];
  const T c2 = params[2];
  const T k = params[3];

  T r;
  T dr_du = T(0), dr_dv = T(0), dr_dw = T(0), dr_dk = T(0);
  const bool with_jac = J_uvw || J_params;
  if (!internal::DivisionScaleWithJac(u,
                                      v,
                                      w,
                                      k,
                                      min_depth,
                                      &r,
                                      with_jac ? &dr_du : nullptr,
                                      &dr_dv,
                                      &dr_dw,
                                      &dr_dk)) {
    return false;
  }

  *x = f * r * u + c1;
  *y = f * r * v + c2;

  if (J_uvw) {
    J_uvw[0] = f * (r + u * dr_du);
    J_uvw[1] = f * u * dr_dv;
    J_uvw[2] = f * u * dr_dw;
    J_uvw[3] = f * v * dr_du;
    J_uvw[4] = f * (r + v * dr_dv);
    J_uvw[5] = f * v * dr_dw;
  }

  if (J_params) {
    J_params[0] = r * u;
    J_params[1] = T(1);
    J_params[2] = T(0);
    J_params[3] = f * u * dr_dk;
    J_params[4] = r * v;
    J_params[5] = T(0);
    J_params[6] = T(1);
    J_params[7] = f * v * dr_dk;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool DivisionImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool /*check_cheirality*/ = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T k = params[4];

  T r;
  T dr_du = T(0), dr_dv = T(0), dr_dw = T(0), dr_dk = T(0);
  const bool with_jac = J_uvw || J_params;
  if (!internal::DivisionScaleWithJac(u,
                                      v,
                                      w,
                                      k,
                                      min_depth,
                                      &r,
                                      with_jac ? &dr_du : nullptr,
                                      &dr_dv,
                                      &dr_dw,
                                      &dr_dk)) {
    return false;
  }

  *x = f1 * r * u + c1;
  *y = f2 * r * v + c2;

  if (J_uvw) {
    J_uvw[0] = f1 * (r + u * dr_du);
    J_uvw[1] = f1 * u * dr_dv;
    J_uvw[2] = f1 * u * dr_dw;
    J_uvw[3] = f2 * v * dr_du;
    J_uvw[4] = f2 * (r + v * dr_dv);
    J_uvw[5] = f2 * v * dr_dw;
  }

  if (J_params) {
    J_params[0] = r * u;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = f1 * u * dr_dk;
    J_params[5] = T(0);
    J_params[6] = r * v;
    J_params[7] = T(0);
    J_params[8] = T(1);
    J_params[9] = f2 * v * dr_dk;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool EUCMImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T alpha = params[4];
  const T beta = params[5];

  const T q = u * u + v * v;
  const T rho2 = beta * q + w * w;
  if (!(rho2 >= min_depth * min_depth)) {
    return false;
  }
  const T rho = std::sqrt(rho2);
  const T den = alpha * rho + (T(1) - alpha) * w;
  if (!internal::HasProjectableDepth(den, check_cheirality, min_depth)) {
    return false;
  }

  const T inv_den = T(1) / den;
  const T xn = u * inv_den;
  const T yn = v * inv_den;

  *x = f1 * xn + c1;
  *y = f2 * yn + c2;

  if (J_uvw || J_params) {
    const T inv_rho = T(1) / rho;
    const T inv_den2 = inv_den * inv_den;
    const T dden_du = alpha * beta * u * inv_rho;
    const T dden_dv = alpha * beta * v * inv_rho;
    const T dden_dw = alpha * w * inv_rho + (T(1) - alpha);
    const T dden_dalpha = rho - w;
    const T dden_dbeta = alpha * q * T(0.5) * inv_rho;

    if (J_uvw) {
      J_uvw[0] = f1 * (inv_den - u * dden_du * inv_den2);
      J_uvw[1] = f1 * (-u * dden_dv * inv_den2);
      J_uvw[2] = f1 * (-u * dden_dw * inv_den2);
      J_uvw[3] = f2 * (-v * dden_du * inv_den2);
      J_uvw[4] = f2 * (inv_den - v * dden_dv * inv_den2);
      J_uvw[5] = f2 * (-v * dden_dw * inv_den2);
    }

    if (J_params) {
      J_params[0] = xn;
      J_params[1] = T(0);
      J_params[2] = T(1);
      J_params[3] = T(0);
      J_params[4] = f1 * (-u * dden_dalpha * inv_den2);
      J_params[5] = f1 * (-u * dden_dbeta * inv_den2);
      J_params[6] = T(0);
      J_params[7] = yn;
      J_params[8] = T(0);
      J_params[9] = T(1);
      J_params[10] = f2 * (-v * dden_dalpha * inv_den2);
      J_params[11] = f2 * (-v * dden_dbeta * inv_den2);
    }
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline T WrapEquirectangularHorizontalSeam(
    const T width, const T dx) {
  return dx - width * std::floor(dx / width + T(0.5));
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool EquirectangularImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool /*check_cheirality*/ = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  const T width = params[0];
  const T height = params[1];

  const T R2 = u * u + w * w;
  const T horizontal = std::sqrt(R2);
  if (!(horizontal + std::abs(v) >= min_depth)) {
    return false;
  }
  if (J_uvw && !(horizontal >= min_depth)) {
    return false;
  }

  const T theta = std::atan2(u, w);
  const T phi = std::atan2(-v, horizontal);

  constexpr T kPi = T(3.14159265358979323846);
  constexpr T kInv2Pi = T(1) / (T(2) * kPi);
  constexpr T kInvPi = T(1) / kPi;

  *x = (theta * kInv2Pi + T(0.5)) * width;
  *y = (T(0.5) - phi * kInvPi) * height;

  if (J_uvw) {
    const T N2 = R2 + v * v;
    const T inv_R2 = T(1) / R2;
    const T inv_N2 = T(1) / N2;
    const T inv_N2_horizontal = inv_N2 / horizontal;
    const T dtheta_du = w * inv_R2;
    const T dtheta_dw = -u * inv_R2;
    const T dphi_du = u * v * inv_N2_horizontal;
    const T dphi_dv = -horizontal * inv_N2;
    const T dphi_dw = v * w * inv_N2_horizontal;

    J_uvw[0] = width * kInv2Pi * dtheta_du;
    J_uvw[1] = T(0);
    J_uvw[2] = width * kInv2Pi * dtheta_dw;
    J_uvw[3] = -height * kInvPi * dphi_du;
    J_uvw[4] = -height * kInvPi * dphi_dv;
    J_uvw[5] = -height * kInvPi * dphi_dw;
  }

  if (J_params) {
    J_params[0] = theta * kInv2Pi + T(0.5);
    J_params[1] = T(0);
    J_params[2] = T(0);
    J_params[3] = T(0.5) - phi * kInvPi;
  }

  return true;
}

template <typename T>
COLMAP_PROJECTION_KERNEL_HD inline bool SkewedPinholeImgFromCamWithJac(
    const T* params,
    const T u,
    const T v,
    const T w,
    T* x,
    T* y,
    T* J_params,
    T* J_uvw,
    const bool check_cheirality = true,
    const T min_depth = std::numeric_limits<T>::epsilon()) {
  if (!internal::HasProjectableDepth(w, check_cheirality, min_depth)) {
    return false;
  }

  const T f1 = params[0];
  const T f2 = params[1];
  const T c1 = params[2];
  const T c2 = params[3];
  const T s = params[4];

  const T inv_w = T(1) / w;
  const T uu = u * inv_w;
  const T vv = v * inv_w;

  *x = f1 * uu + s * vv + c1;
  *y = f2 * vv + c2;

  if (J_uvw) {
    J_uvw[0] = f1 * inv_w;
    J_uvw[1] = s * inv_w;
    J_uvw[2] = -inv_w * (f1 * uu + s * vv);
    J_uvw[3] = T(0);
    J_uvw[4] = f2 * inv_w;
    J_uvw[5] = -f2 * inv_w * vv;
  }

  if (J_params) {
    J_params[0] = uu;
    J_params[1] = T(0);
    J_params[2] = T(1);
    J_params[3] = T(0);
    J_params[4] = vv;
    J_params[5] = T(0);
    J_params[6] = vv;
    J_params[7] = T(0);
    J_params[8] = T(1);
    J_params[9] = T(0);
  }

  return true;
}

}  // namespace camera_kernels
}  // namespace colmap

#undef COLMAP_PROJECTION_KERNEL_HD
