// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <ceres/ceres.h>

namespace colmap {

// Cost functor for estimating the focal lengths of two pinhole cameras with
// known principal points from their fundamental matrix. The 2-dimensional
// residual has the squared norm
//
//    dist^2(A, E) / ||A||_F^2 = (s1 - s2)^2 / (2 (s1^2 + s2^2)),
//
// i.e., the normalized squared Frobenius distance of the calibrated fundamental
// matrix A = K2^T F K1 with singular values s1 >= s2 to the essential manifold
// E. Instead of an SVD, the residual is evaluated via an isometric reduction of
// A onto the orthogonal complements of its left and right null spaces, where
// the essential constraint becomes membership in the scaled 2x2 orthogonal
// matrices. In contrast to the equivalent scalar residual sqrt(dist^2/||A||^2),
// both components are smooth in the focal lengths and give a full-rank
// Gauss-Newton approximation at the solution.
//
// The parameters are log focal lengths, which enforces positivity.
//
// See: "Smooth Essential-Manifold Residuals for View-Graph Calibration".
class EssentialManifoldFocalLengthCostFunctor {
 public:
  // The fundamental matrix must be finite and non-zero.
  EssentialManifoldFocalLengthCostFunctor(
      const Eigen::Matrix3d& cam2_F_cam1,
      const Eigen::Vector2d& principal_point1,
      const Eigen::Vector2d& principal_point2) {
    // 1. Project to the closest rank-2 matrix so the null vectors are exact
    // and the 2x2 reduction below is an isometry. Normalize the largest
    // singular value to 1 since the residual is scale-invariant, avoiding
    // under- or overflow.
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        cam2_F_cam1, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Vector3d singular_values = svd.singularValues();
    if (singular_values(0) > 0) {
      singular_values /= singular_values(0);
    }
    singular_values(2) = 0;
    const Eigen::Matrix3d F = svd.matrixU() * singular_values.asDiagonal() *
                              svd.matrixV().transpose();

    // 2. Factor the principal points out of K = T * diag(f, f, 1), where
    // T = PrincipalPointOffsetMatrix(pp). Then
    //   A = K2^T * F * K1 = diag(f2, f2, 1) * G * diag(f1, f1, 1)
    // with G = T2^T * F * T1, and the left/right null vectors of G are
    // T2^-1 * u2 and T1^-1 * v2 (note T(pp)^-1 = T(-pp)).
    G_ = PrincipalPointOffsetMatrix(principal_point2).transpose() * F *
         PrincipalPointOffsetMatrix(principal_point1);
    left_null_ =
        PrincipalPointOffsetMatrix(-principal_point2) * svd.matrixU().col(2);
    right_null_ =
        PrincipalPointOffsetMatrix(-principal_point1) * svd.matrixV().col(2);

    // 3. Pick one fixed unit basis vector in the xy-plane for each null-space
    // complement (orthogonal to diag(f, f, 1)^-1 * null for all f > 0), and
    // precompute the products with G that do not depend on the focal lengths.
    left_axis_ = CompletionAxis(left_null_);
    right_axis_ = CompletionAxis(right_null_);
    G_right_axis_ = G_ * right_axis_;
    Gt_left_axis_ = G_.transpose() * left_axis_;
    left_axis_G_right_axis_ = left_axis_.dot(G_right_axis_);

    // 4. Determine which connected component of the 2x2 scaled orthogonal
    // matrices (det >= 0 rotations vs. det < 0 reflections) the reduced matrix
    // lies on. Since det(C) cannot vanish for positive focal lengths, the sign
    // is invariant for all f1, f2 > 0, and we evaluate it at well-conditioned
    // focal lengths on the order of the image size.
    const Eigen::Matrix2d C =
        ReducedCalibratedFundamental(std::max(principal_point1.norm(), 1.0),
                                     std::max(principal_point2.norm(), 1.0));
    sign_ = C.determinant() >= 0 ? 1 : -1;
  }

  static ceres::CostFunction* Create(const Eigen::Matrix3d& cam2_F_cam1,
                                     const Eigen::Vector2d& principal_point1,
                                     const Eigen::Vector2d& principal_point2) {
    return new ceres::
        AutoDiffCostFunction<EssentialManifoldFocalLengthCostFunctor, 2, 1, 1>(
            new EssentialManifoldFocalLengthCostFunctor(
                cam2_F_cam1, principal_point1, principal_point2));
  }

  template <typename T>
  bool operator()(const T* const log_focal_length1,
                  const T* const log_focal_length2,
                  T* residuals) const {
    const Eigen::Matrix<T, 2, 2> C = ReducedCalibratedFundamental(
        ceres::exp(log_focal_length1[0]), ceres::exp(log_focal_length2[0]));
    // A 2x2 matrix C is a scaled orthogonal matrix iff:
    //   sign_ = +1 (rotation):   C(0,0) ==  C(1,1) and C(0,1) == -C(1,0)
    //   sign_ = -1 (reflection): C(0,0) == -C(1,1) and C(0,1) ==  C(1,0)
    // Projecting C onto the orthogonal complement of this 2D subspace gives
    // a 2-vector with squared norm dist^2(C, E_2) = ((c00 - s*c11)^2 +
    // (c01 + s*c10)^2) / 2. For rank-2 A, ||C||_F = ||A||_F.
    const T denom = T(std::sqrt(2.0)) * C.norm();
    residuals[0] = (C(0, 0) - T(sign_) * C(1, 1)) / denom;
    residuals[1] = (C(0, 1) + T(sign_) * C(1, 0)) / denom;
    return true;
  }

  // Evaluates the residuals at the given (not log) focal lengths.
  Eigen::Vector2d Evaluate(double focal_length1, double focal_length2) const {
    const double log_focal_length1 = std::log(focal_length1);
    const double log_focal_length2 = std::log(focal_length2);
    Eigen::Vector2d residuals;
    (*this)(&log_focal_length1, &log_focal_length2, residuals.data());
    return residuals;
  }

 private:
  // Returns the 3x3 principal-point offset matrix T such that
  // K = PrincipalPointOffsetMatrix(pp) * diag(f, f, 1).
  static Eigen::Matrix3d PrincipalPointOffsetMatrix(
      const Eigen::Vector2d& principal_point) {
    Eigen::Matrix3d T = Eigen::Matrix3d::Identity();
    T.topRightCorner<2, 1>() = principal_point;
    return T;
  }

  // Unit vector orthogonal to diag(f, f, 1)^-1 * n ~ (n0, n1, f * n2) for any
  // focal length f > 0. It always lies in span(w, e3) with w = (n0, n1, 0), so
  // w x e3 is orthogonal to it. If w = 0, it is ~e3 and any unit vector in the
  // xy-plane is orthogonal to it.
  static Eigen::Vector3d CompletionAxis(const Eigen::Vector3d& n) {
    const Eigen::Vector3d axis(n(1), -n(0), 0);
    const double norm = axis.norm();
    return norm > 1e-12 ? Eigen::Vector3d(axis / norm)
                        : Eigen::Vector3d::UnitX();
  }

  // Computes C = Pa * A * Pb^T, where the rows of Pa and Pb are orthonormal
  // bases of the complements of the left and right null spaces of
  // A = D2 * G * D1 with D_i = diag(f_i, f_i, 1).
  template <typename T>
  Eigen::Matrix<T, 2, 2> ReducedCalibratedFundamental(
      const T& focal_length1, const T& focal_length2) const {
    using Vector3T = Eigen::Matrix<T, 3, 1>;

    // Computes diag(f, f, 1) * x.
    const auto calibrate = [](const Vector3T& x, const T& focal_length) {
      return Vector3T(focal_length * x(0), focal_length * x(1), x(2));
    };
    // Computes the unit direction of diag(f, f, 1)^-1 * x for f > 0.
    const auto normalized_uncalibrate = [](const Eigen::Vector3d& x,
                                           const T& focal_length) {
      return Vector3T(T(x(0)), T(x(1)), focal_length * T(x(2))).normalized();
    };

    // 1. Complete each orthonormal basis of the null-space complement:
    // the unit null vector of A is n_hat = normalized(D^-1 * null), and the
    // fixed unit axis_ is already orthogonal to n_hat, so axis2 = n_hat x axis
    // is unit length and orthogonal to both without Gram-Schmidt.
    const Vector3T left_axis2 =
        normalized_uncalibrate(left_null_, focal_length2)
            .cross(left_axis_.cast<T>());
    const Vector3T right_axis2 =
        normalized_uncalibrate(right_null_, focal_length1)
            .cross(right_axis_.cast<T>());
    const Vector3T D2_left_axis2 = calibrate(left_axis2, focal_length2);
    const Vector3T D1_right_axis2 = calibrate(right_axis2, focal_length1);

    // 2. Evaluate C_ij = (D2 * left_axis_i)^T * G * (D1 * right_axis_j) with
    // left_axis_0 = left_axis_, left_axis_1 = left_axis2 (and analogously on
    // the right). Since axis_(2) == 0, D * axis_ = f * axis_.
    Eigen::Matrix<T, 2, 2> C;
    C(0, 0) = focal_length1 * focal_length2 * T(left_axis_G_right_axis_);
    C(0, 1) = focal_length2 * Gt_left_axis_.cast<T>().dot(D1_right_axis2);
    C(1, 0) = focal_length1 * D2_left_axis2.dot(G_right_axis_.cast<T>());
    C(1, 1) = D2_left_axis2.dot(G_.cast<T>() * D1_right_axis2);
    return C;
  }

  Eigen::Matrix3d G_;
  Eigen::Vector3d left_null_;
  Eigen::Vector3d right_null_;
  Eigen::Vector3d left_axis_;
  Eigen::Vector3d right_axis_;
  // Precomputed terms of C that only depend on the completion axes.
  Eigen::Vector3d G_right_axis_;
  Eigen::Vector3d Gt_left_axis_;
  double left_axis_G_right_axis_ = 0;
  double sign_ = 1;
};

// Same as EssentialManifoldFocalLengthCostFunctor for two images that share
// the same camera and thus the same focal length.
class EssentialManifoldFocalLengthSameCameraCostFunctor {
 public:
  EssentialManifoldFocalLengthSameCameraCostFunctor(
      const Eigen::Matrix3d& cam2_F_cam1,
      const Eigen::Vector2d& principal_point)
      : functor_(cam2_F_cam1, principal_point, principal_point) {}

  static ceres::CostFunction* Create(const Eigen::Matrix3d& cam2_F_cam1,
                                     const Eigen::Vector2d& principal_point) {
    return new ceres::AutoDiffCostFunction<
        EssentialManifoldFocalLengthSameCameraCostFunctor,
        2,
        1>(new EssentialManifoldFocalLengthSameCameraCostFunctor(
        cam2_F_cam1, principal_point));
  }

  template <typename T>
  bool operator()(const T* const log_focal_length, T* residuals) const {
    return functor_(log_focal_length, log_focal_length, residuals);
  }

 private:
  const EssentialManifoldFocalLengthCostFunctor functor_;
};

// Analytic isotropic Gaussian prior on a camera's principal point (cx, cy):
//
//   r = [(cx - prior_cx) / stddev, (cy - prior_cy) / stddev]^T
//
// Works with any camera parameter vector layout given the indices of cx and cy.
class PrincipalPointPriorCostFunction : public ceres::CostFunction {
 public:
  PrincipalPointPriorCostFunction(size_t num_params,
                                  size_t cx_idx,
                                  size_t cy_idx,
                                  double prior_cx,
                                  double prior_cy,
                                  double stddev)
      : num_params_(num_params),
        cx_idx_(cx_idx),
        cy_idx_(cy_idx),
        prior_cx_(prior_cx),
        prior_cy_(prior_cy),
        inv_stddev_(1.0 / stddev) {
    THROW_CHECK_GT(stddev, 0.0);
    THROW_CHECK_LT(cx_idx, num_params);
    THROW_CHECK_LT(cy_idx, num_params);
    set_num_residuals(2);
    mutable_parameter_block_sizes()->push_back(static_cast<int>(num_params));
  }

  static ceres::CostFunction* Create(size_t num_params,
                                     size_t cx_idx,
                                     size_t cy_idx,
                                     double prior_cx,
                                     double prior_cy,
                                     double stddev) {
    return new PrincipalPointPriorCostFunction(
        num_params, cx_idx, cy_idx, prior_cx, prior_cy, stddev);
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    residuals[0] = (parameters[0][cx_idx_] - prior_cx_) * inv_stddev_;
    residuals[1] = (parameters[0][cy_idx_] - prior_cy_) * inv_stddev_;
    if (jacobians != nullptr && jacobians[0] != nullptr) {
      Eigen::Map<Eigen::Matrix<double, 2, Eigen::Dynamic, Eigen::RowMajor>>
          jacobian(jacobians[0], 2, static_cast<Eigen::Index>(num_params_));
      jacobian.setZero();
      jacobian(0, static_cast<Eigen::Index>(cx_idx_)) = inv_stddev_;
      jacobian(1, static_cast<Eigen::Index>(cy_idx_)) = inv_stddev_;
    }
    return true;
  }

 private:
  const size_t num_params_;
  const size_t cx_idx_;
  const size_t cy_idx_;
  const double prior_cx_;
  const double prior_cy_;
  const double inv_stddev_;
};

}  // namespace colmap
