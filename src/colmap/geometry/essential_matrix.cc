// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/geometry/essential_matrix.h"

#include "colmap/geometry/pose.h"
#include "colmap/util/logging.h"

#include <array>
#include <cstdint>
#include <limits>

namespace colmap {

void DecomposeEssentialMatrix(const Eigen::Matrix3d& E,
                              Eigen::Matrix3d* R1,
                              Eigen::Matrix3d* R2,
                              Eigen::Vector3d* t) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      E, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  Eigen::Matrix3d V = svd.matrixV().transpose();

  if (U.determinant() < 0) {
    U *= -1;
  }
  if (V.determinant() < 0) {
    V *= -1;
  }

  Eigen::Matrix3d W;
  W << 0, 1, 0, -1, 0, 0, 0, 0, 1;

  *R1 = U * W * V;
  *R2 = U * W.transpose() * V;
  *t = U.col(2).normalized();
}

void PoseFromEssentialMatrix(const Eigen::Matrix3d& E,
                             const std::vector<Eigen::Vector3d>& cam_rays1,
                             const std::vector<Eigen::Vector3d>& cam_rays2,
                             Rigid3d* cam2_from_cam1,
                             std::vector<int>* valid_indices) {
  THROW_CHECK_EQ(cam_rays1.size(), cam_rays2.size());

  Eigen::Matrix3d R1;
  Eigen::Matrix3d R2;
  Eigen::Vector3d t;
  DecomposeEssentialMatrix(E, &R1, &R2, &t);

  const Eigen::Quaterniond quat1(R1);
  const Eigen::Quaterniond quat2(R2);

  // Generate all possible pose combinations.
  const std::array<Rigid3d, 4> cams2_from_cams1{{Rigid3d(quat1, t),
                                                 Rigid3d(quat2, t),
                                                 Rigid3d(quat1, -t),
                                                 Rigid3d(quat2, -t)}};

  const std::array<Eigen::Matrix3d, 2> rotations{
      cams2_from_cams1[0].rotation().toRotationMatrix(),
      cams2_from_cams1[1].rotation().toRotationMatrix()};
  std::array<size_t, 4> num_valid{};
  std::vector<uint8_t> cheirality_masks(cam_rays1.size());
  for (size_t i = 0; i < cam_rays1.size(); ++i) {
    const double b2 = cam_rays2[i].dot(t);
    uint8_t mask = 0;
    for (size_t rotation_idx = 0; rotation_idx < rotations.size();
         ++rotation_idx) {
      // Use the same unscaled depths as CheckCheirality. Negating translation
      // negates both depths, so each rotated ray serves both translation signs.
      const Eigen::Vector3d ray1_in_cam2 =
          rotations[rotation_idx] * cam_rays1[i];
      const double a = -ray1_in_cam2.dot(cam_rays2[i]);
      const double b1 = -ray1_in_cam2.dot(t);
      const double depth1 = b1 - a * b2;
      const double depth2 = b2 - a * b1;
      if (depth1 > 0.0 && depth2 > 0.0) {
        mask |= 1 << rotation_idx;
        ++num_valid[rotation_idx];
      } else if (depth1 < 0.0 && depth2 < 0.0) {
        mask |= 1 << (rotation_idx + 2);
        ++num_valid[rotation_idx + 2];
      }
    }
    cheirality_masks[i] = mask;
  }

  // Preserve the last-candidate tie rule, including for empty input.
  size_t best_idx = 0;
  for (size_t i = 1; i < num_valid.size(); ++i) {
    if (num_valid[i] >= num_valid[best_idx]) {
      best_idx = i;
    }
  }
  *cam2_from_cam1 = cams2_from_cams1[best_idx];
  valid_indices->clear();
  valid_indices->reserve(num_valid[best_idx]);
  for (size_t i = 0; i < cheirality_masks.size(); ++i) {
    if (cheirality_masks[i] & (1 << best_idx)) {
      valid_indices->push_back(static_cast<int>(i));
    }
  }
}

Eigen::Matrix3d EssentialMatrixFromPose(const Rigid3d& cam2_from_cam1) {
  return CrossProductMatrix(cam2_from_cam1.translation().normalized()) *
         cam2_from_cam1.rotation().toRotationMatrix();
}

void FindOptimalImageObservations(const Eigen::Matrix3d& E,
                                  const Eigen::Vector2d& point1,
                                  const Eigen::Vector2d& point2,
                                  Eigen::Vector2d* optimal_point1,
                                  Eigen::Vector2d* optimal_point2) {
  const Eigen::Vector3d& point1_homogeneous = point1.homogeneous();
  const Eigen::Vector3d& point2_homogeneous = point2.homogeneous();

  Eigen::Matrix2x3d S;
  S << 1, 0, 0, 0, 1, 0;

  // Epipolar lines.
  Eigen::Vector2d n1 = S * E * point2_homogeneous;
  Eigen::Vector2d n2 = S * E.transpose() * point1_homogeneous;

  const Eigen::Matrix2d E_tilde = E.block<2, 2>(0, 0);

  const double a = n1.transpose() * E_tilde * n2;
  const double b = (n1.squaredNorm() + n2.squaredNorm()) / 2.0;
  const double c = point1_homogeneous.transpose() * E * point2_homogeneous;
  const double d = std::sqrt(b * b - a * c);
  double lambda = c / (b + d);

  const Eigen::Vector2d delta1 = lambda * n1;
  const Eigen::Vector2d delta2 = lambda * n2;

  n1 -= E_tilde * delta2;
  n2 -= E_tilde.transpose() * delta1;

  lambda *= (2.0 * d) / (n1.squaredNorm() + n2.squaredNorm());

  *optimal_point1 =
      (point1_homogeneous - S.transpose() * lambda * n1).hnormalized();
  *optimal_point2 =
      (point2_homogeneous - S.transpose() * lambda * n2).hnormalized();
}

Eigen::Vector3d EpipoleFromEssentialMatrix(const Eigen::Matrix3d& E,
                                           const bool left_image) {
  Eigen::Vector3d e;
  if (left_image) {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(E, Eigen::ComputeFullV);
    e = svd.matrixV().block<3, 1>(0, 2);
  } else {
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(E.transpose(), Eigen::ComputeFullV);
    e = svd.matrixV().block<3, 1>(0, 2);
  }
  return e;
}

Eigen::Matrix3d InvertEssentialMatrix(const Eigen::Matrix3d& E) {
  return E.transpose();
}

Eigen::Matrix3d FundamentalFromEssentialMatrix(const Eigen::Matrix3d& K2,
                                               const Eigen::Matrix3d& E,
                                               const Eigen::Matrix3d& K1) {
  return K2.transpose().inverse() * E * K1.inverse();
}

Eigen::Matrix3d EssentialFromFundamentalMatrix(const Eigen::Matrix3d& K2,
                                               const Eigen::Matrix3d& F,
                                               const Eigen::Matrix3d& K1) {
  return K2.transpose() * F * K1;
}

namespace {

inline double SquaredSampsonError(const Eigen::Vector3d& point1,
                                  const Eigen::Vector3d& point2,
                                  const Eigen::Matrix3d& E) {
  const Eigen::Vector3d epipolar_line1 = E * point1;
  const double num = point2.dot(epipolar_line1);
  const Eigen::Vector4d denom(point2.dot(E.col(0)),
                              point2.dot(E.col(1)),
                              epipolar_line1.x(),
                              epipolar_line1.y());
  const double denom_sq_norm = denom.squaredNorm();
  if (denom_sq_norm == 0) {
    return std::numeric_limits<double>::max();
  }
  return num * num / denom_sq_norm;
}

inline double SquaredTangentSampsonError(const Eigen::Vector3d& cam_ray1,
                                         const Eigen::Matrix3x2d& J1,
                                         const Eigen::Vector3d& cam_ray2,
                                         const Eigen::Matrix3x2d& J2,
                                         const Eigen::Matrix3d& E) {
  const Eigen::Vector3d Eray1 = E * cam_ray1;
  const Eigen::Vector3d Etray2 = E.transpose() * cam_ray2;
  const double num = cam_ray2.dot(Eray1);
  // Chain the constraint gradients from ray space into pixel space. The
  // gradient w.r.t. ray1 is E^T ray2 and w.r.t. ray2 is E ray1.
  const double denom_sq_norm = SquaredPixelGradientNorm(J1, Etray2) +
                               SquaredPixelGradientNorm(J2, Eray1);
  if (denom_sq_norm == 0) {
    return std::numeric_limits<double>::max();
  }
  return num * num / denom_sq_norm;
}

inline double SquaredTangentSampsonError(const CamRayWithJac& cam_ray1_with_jac,
                                         const CamRayWithJac& cam_ray2_with_jac,
                                         const Eigen::Matrix3d& E) {
  return SquaredTangentSampsonError(cam_ray1_with_jac.ray,
                                    cam_ray1_with_jac.jacobian,
                                    cam_ray2_with_jac.ray,
                                    cam_ray2_with_jac.jacobian,
                                    E);
}

}  // namespace

double ComputeSquaredSampsonError(const Eigen::Vector3d& point1,
                                  const Eigen::Vector3d& point2,
                                  const Eigen::Matrix3d& E) {
  return SquaredSampsonError(point1, point2, E);
}

void ComputeSquaredSampsonError(const std::vector<Eigen::Vector2d>& points1,
                                const std::vector<Eigen::Vector2d>& points2,
                                const Eigen::Matrix3d& E,
                                std::vector<double>* residuals) {
  const size_t num_points1 = points1.size();
  THROW_CHECK_EQ(num_points1, points2.size());
  residuals->resize(num_points1);
  for (size_t i = 0; i < num_points1; ++i) {
    (*residuals)[i] = SquaredSampsonError(
        points1[i].homogeneous(), points2[i].homogeneous(), E);
  }
}

void ComputeSquaredSampsonError(const std::vector<Eigen::Vector3d>& points1,
                                const std::vector<Eigen::Vector3d>& points2,
                                const Eigen::Matrix3d& E,
                                std::vector<double>* residuals) {
  const size_t num_points1 = points1.size();
  THROW_CHECK_EQ(num_points1, points2.size());
  residuals->resize(num_points1);
  for (size_t i = 0; i < num_points1; ++i) {
    (*residuals)[i] = SquaredSampsonError(points1[i], points2[i], E);
  }
}

double ComputeSquaredTangentSampsonError(const Eigen::Vector3d& cam_ray1,
                                         const Eigen::Matrix3x2d& J1,
                                         const Eigen::Vector3d& cam_ray2,
                                         const Eigen::Matrix3x2d& J2,
                                         const Eigen::Matrix3d& E) {
  return SquaredTangentSampsonError(cam_ray1, J1, cam_ray2, J2, E);
}

double ComputeSquaredTangentSampsonError(const CamRayWithJac& cam_ray1_with_jac,
                                         const CamRayWithJac& cam_ray2_with_jac,
                                         const Eigen::Matrix3d& E) {
  return SquaredTangentSampsonError(cam_ray1_with_jac, cam_ray2_with_jac, E);
}

void ComputeSquaredTangentSampsonError(
    const std::vector<CamRayWithJac>& cam_rays1_with_jac,
    const std::vector<CamRayWithJac>& cam_rays2_with_jac,
    const Eigen::Matrix3d& E,
    std::vector<double>* residuals) {
  const size_t num_rays = cam_rays1_with_jac.size();
  THROW_CHECK_EQ(num_rays, cam_rays2_with_jac.size());
  residuals->resize(num_rays);
  for (size_t i = 0; i < num_rays; ++i) {
    (*residuals)[i] = SquaredTangentSampsonError(
        cam_rays1_with_jac[i], cam_rays2_with_jac[i], E);
  }
}

void ComputeSquaredTangentSampsonErrorWithCheirality(
    const std::vector<CamRayWithJac>& cam_rays1_with_jac,
    const std::vector<CamRayWithJac>& cam_rays2_with_jac,
    const Eigen::Matrix3d& E,
    std::vector<double>* residuals) {
  const size_t num_rays = cam_rays1_with_jac.size();
  THROW_CHECK_EQ(num_rays, cam_rays2_with_jac.size());
  residuals->resize(num_rays);

  // Recover the relative pose from E (resolving the four-fold decomposition
  // ambiguity by cheirality voting) and flag which correspondences triangulate
  // in front of both cameras. Only the bearings are materialized, since that is
  // all PoseFromEssentialMatrix needs; the Jacobians are read in place below.
  std::vector<Eigen::Vector3d> rays1(num_rays);
  std::vector<Eigen::Vector3d> rays2(num_rays);
  for (size_t i = 0; i < num_rays; ++i) {
    rays1[i] = cam_rays1_with_jac[i].ray;
    rays2[i] = cam_rays2_with_jac[i].ray;
  }

  Rigid3d cam2_from_cam1;
  std::vector<int> valid_indices;
  PoseFromEssentialMatrix(E, rays1, rays2, &cam2_from_cam1, &valid_indices);
  std::vector<bool> is_cheiral(num_rays, false);
  for (const int idx : valid_indices) {
    is_cheiral[idx] = true;
  }

  // Correspondences behind either camera are not valid inliers for the relative
  // pose regardless of their residual, so they get an infinite residual.
  for (size_t i = 0; i < num_rays; ++i) {
    (*residuals)[i] = is_cheiral[i]
                          ? SquaredTangentSampsonError(
                                cam_rays1_with_jac[i], cam_rays2_with_jac[i], E)
                          : std::numeric_limits<double>::max();
  }
}

}  // namespace colmap
