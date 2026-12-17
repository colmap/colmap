// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/solvers/relpose_one_sided_focal.h"

#include "colmap/estimators/cost_functions/tiny_manifold.h"
#include "colmap/estimators/cost_functions/tiny_sampson_error.h"
#include "colmap/estimators/solvers/poselib_utils.h"
#include "colmap/estimators/solvers/utils.h"
#include "colmap/geometry/essential_matrix.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/optim/tiny_solver.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/logging.h"

#include <cmath>
#include <limits>

#include <Eigen/Geometry>
#include <PoseLib/solvers/relpose_6pt_onesided_focal.h>

namespace colmap {
namespace {

// The 6-DoF manifold of a relative pose plus one unknown focal length:
// rotation on SO(3), translation on the unit sphere, and the log-focal as a 1-D
// Euclidean parameter. The ambient parameter layout matches
// TinyOneSidedFocalEpipolarErrorCostFunctor:
// [qx, qy, qz, qw, tx, ty, tz, log_f1].
using RelativePoseOneSidedFocalManifold =
    ProductManifold<EigenQuaternionManifold,
                    SphereManifold<3>,
                    EuclideanManifold<1>>;

// Mixed epipolar matrix M = E * K1inv with K1inv = diag(1/f1, 1/f1, 1), which
// relates image points of the uncalibrated view to bearing rays of the
// calibrated one: ray2^T M point1 = 0. When focal1 < 1, scales homogeneously by
// focal1 so the diagonal entries stay in (0, 1] and cannot overflow.
Eigen::Matrix3d MixedEpipolarMatrix(const Eigen::Matrix3d& E,
                                    const double focal1) {
  const Eigen::DiagonalMatrix<double, 3> D1 =
      focal1 < 1.0
          ? Eigen::DiagonalMatrix<double, 3>(1.0, 1.0, focal1)
          : Eigen::DiagonalMatrix<double, 3>(1.0 / focal1, 1.0 / focal1, 1.0);
  return E * D1;
}

}  // namespace

void RelativePoseOneSidedFocalEstimator::Estimate(
    const std::vector<X_t>& img_points1,
    const std::vector<Y_t>& cam_rays2_with_jac,
    std::vector<M_t>* models) {
  THROW_CHECK_EQ(img_points1.size(), cam_rays2_with_jac.size());
  THROW_CHECK_GE(img_points1.size(), kMinNumSamples);
  THROW_CHECK_NOTNULL(models)->clear();

  // Unlike poselib::relpose_6pt_shared_focal, this solver conditions its own
  // input: it isotropically rescales the uncalibrated points internally and
  // undoes that scaling on the recovered focal, which therefore comes back in
  // the pixel units of `img_points1`. So pass the centered points through as
  // plain homogeneous coordinates and do not pre-normalize them here.
  std::vector<Eigen::Vector3d> img_points1_homogeneous(img_points1.size());
  std::vector<Eigen::Vector3d> cam_rays2(cam_rays2_with_jac.size());
  for (size_t i = 0; i < img_points1.size(); ++i) {
    img_points1_homogeneous[i] = img_points1[i].homogeneous();
    // Already unit bearings, which keeps the nullspace computation well
    // conditioned. Renormalizing here would turn a zeroed entry, left behind by
    // a failed unprojection, into NaN and poison the whole sample.
    cam_rays2[i] = cam_rays2_with_jac[i].ray;
  }

  // Use the full elimination template (use_elim = false), which solves for the
  // focal directly as an unknown. The default compact template instead recovers
  // it from the fundamental matrix via a semi-calibrated Kruppa step, which is
  // numerically fragile and loses accuracy even on exact points, propagating
  // into E. The larger template costs only marginally more runtime, as both
  // variants end in the same eigendecomposition, which dominates.
  poselib::ImagePairVector image_pairs;
  poselib::relpose_6pt_onesided_focal(img_points1_homogeneous,
                                      cam_rays2,
                                      &image_pairs,
                                      /*use_elim=*/false);

  models->reserve(image_pairs.size());
  for (const poselib::ImagePair& image_pair : image_pairs) {
    // The solver may return degenerate solutions, so guard the focal
    // defensively.
    const double focal = image_pair.camera1.focal();
    if (!(focal > 0.0)) {
      continue;
    }
    const Rigid3d cam2_from_cam1 = ConvertPoseLibPoseToRigid3d(image_pair.pose);
    M_t model;
    model.E = EssentialMatrixFromPose(cam2_from_cam1);
    model.focal = focal;
    models->push_back(model);
  }
}

bool RelativePoseOneSidedFocalEstimator::Refine(
    const std::vector<X_t>& img_points1,
    const std::vector<Y_t>& cam_rays2_with_jac,
    M_t* model) {
  THROW_CHECK_EQ(img_points1.size(), cam_rays2_with_jac.size());
  THROW_CHECK_GE(img_points1.size(), kMinNumSamples);
  THROW_CHECK_NOTNULL(model);

  if (model->focal <= 0.0 || !std::isfinite(model->focal)) {
    return false;
  }

  // Decompose the current essential matrix into a relative pose, resolving the
  // four-fold ambiguity by cheirality. The first view's rays follow from the
  // current focal estimate; the second view's are already calibrated.
  Rigid3d cam2_from_cam1;
  std::vector<int> valid_indices;
  PoseFromEssentialMatrix(model->E,
                          CalibratedRays(img_points1, model->focal),
                          RaysFromCamRaysWithJac(cam_rays2_with_jac),
                          &cam2_from_cam1,
                          &valid_indices);
  if (valid_indices.empty()) {
    // Degenerate configuration: leave the initial model unchanged.
    return false;
  }

  // Nonlinear refinement of the joint 6-DoF (5-DoF pose plus the unknown focal)
  // via colmap::TinySolver (fixed-size, allocation-free, analytic Jacobians),
  // applying the one-sided focal relative pose manifold. The functor minimizes
  // the same tangent Sampson error that Residuals() scores, so local
  // optimization improves exactly the quantity LO-RANSAC measures. Plain least
  // squares: the points are assumed to be the inlier set, so robustness comes
  // from the RANSAC inlier selection.
  TinyOneSidedFocalTangentSampsonErrorCostFunctor f(img_points1,
                                                    cam_rays2_with_jac);
  using Solver = TinySolver<decltype(f), RelativePoseOneSidedFocalManifold>;
  Solver solver;
  Solver::Options options;
  options.max_num_iterations = 25;

  Eigen::Matrix<double, 8, 1> x;
  x.head<7>() = RelPoseParamsFromRigid3d(cam2_from_cam1);
  x[7] = std::log(model->focal);
  if (solver.Solve(f, &x, options).status == Solver::NUMERICAL_FAILURE) {
    return false;
  }

  const double refined_focal = std::exp(x[7]);
  if (!x.allFinite() || !std::isfinite(refined_focal) ||
      !(refined_focal > 0.0)) {
    return false;
  }

  cam2_from_cam1 = Rigid3dFromRelPoseParams(x.data());
  model->E = EssentialMatrixFromPose(cam2_from_cam1);
  model->focal = refined_focal;
  return true;
}

void RelativePoseOneSidedFocalEstimator::Residuals(
    const std::vector<X_t>& img_points1,
    const std::vector<Y_t>& cam_rays2_with_jac,
    const M_t& model,
    std::vector<double>* residuals) {
  THROW_CHECK_EQ(img_points1.size(), cam_rays2_with_jac.size());
  THROW_CHECK_NOTNULL(residuals);
  if (!(model.focal > 0.0)) {
    residuals->assign(img_points1.size(), std::numeric_limits<double>::max());
    return;
  }
  const Eigen::Matrix3d M = MixedEpipolarMatrix(model.E, model.focal);
  const Eigen::Matrix3d M_transpose = M.transpose();
  residuals->resize(img_points1.size());
  for (size_t i = 0; i < img_points1.size(); ++i) {
    const Eigen::Vector3d& cam_ray2 = cam_rays2_with_jac[i].ray;
    const Eigen::Vector3d Mpoint1 = M * img_points1[i].homogeneous();
    const double num = cam_ray2.dot(Mpoint1);
    // Constraint gradients in each view's own pixels. The first view needs no
    // Jacobian, as its d(x, y, 1)/d(x, y) merely selects the first two rows.
    // This is ComputeSquaredTangentSampsonError specialized to that structure,
    // which is worth inlining here because RANSAC evaluates it per hypothesis
    // per correspondence.
    const double denom =
        (M_transpose * cam_ray2).head<2>().squaredNorm() +
        SquaredPixelGradientNorm(cam_rays2_with_jac[i].jacobian, Mpoint1);
    if (!(denom > 0)) {
      // Degenerate, e.g. a zeroed entry left by a failed unprojection.
      (*residuals)[i] = std::numeric_limits<double>::max();
      continue;
    }
    (*residuals)[i] = num * num / denom;
  }
}

}  // namespace colmap
