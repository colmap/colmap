// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/view_graph_calibration.h"

#include "colmap/estimators/cost_functions/calibration.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/geometry/essential_matrix.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/math/math.h"
#include "colmap/scene/two_view_geometry.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/threading.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <tuple>

namespace colmap {
namespace {

// Bounds for focal length optimization to prevent numerical issues.
constexpr double kMinFocalLength = 1e-3;
constexpr double kMaxFocalLength = 1e8;

// Input for focal length calibration: an image pair with its F matrix.
struct FocalLengthCalibInput {
  image_pair_t pair_id = kInvalidImagePairId;
  camera_t camera_id1 = kInvalidCameraId;
  camera_t camera_id2 = kInvalidCameraId;
  Eigen::Matrix3d F = Eigen::Matrix3d::Zero();
  size_t num_inliers = 0;
};

// Result of focal length calibration.
struct FocalLengthCalibResult {
  // Optimized focal lengths per camera.
  FlatHashMap<camera_t, double> focal_lengths;
  // Calibration error per image pair, i.e., the normalized distance of the
  // calibrated fundamental matrix to the essential manifold.
  FlatHashMap<image_pair_t, double> calibration_errors;
};

// Whether the fundamental matrix is finite and non-zero. The calibration error
// of other fundamental matrices is undefined.
bool IsValidFundamentalMatrix(const Eigen::Matrix3d& F) {
  return F.allFinite() && F.cwiseAbs().maxCoeff() > 0;
}

// Cross-validate prior focal lengths by checking the ratio of calibrated vs
// uncalibrated pairs per camera. UNCALIBRATED pairs are converted to
// CALIBRATED if both cameras have reliable priors.
void CrossValidatePriorFocalLengths(
    double min_calibrated_pair_ratio,
    const NodeHashMap<image_t, const Camera*>& image_id_to_camera,
    std::vector<std::pair<image_pair_t, TwoViewGeometry>>& pairs) {
  // For each camera, count the number of calibrated vs uncalibrated pairs.
  // first: total count, second: calibrated count.
  NodeHashMap<camera_t, std::pair<int, int>> camera_counter;
  for (const auto& [pair_id, tvg] : pairs) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Camera& camera1 = *image_id_to_camera.at(image_id1);
    const Camera& camera2 = *image_id_to_camera.at(image_id2);
    if (!camera1.HasPriorFocalLength() || !camera2.HasPriorFocalLength()) {
      continue;
    }

    auto& [total1, calibrated1] = camera_counter[camera1.camera_id];
    auto& [total2, calibrated2] = camera_counter[camera2.camera_id];
    ++total1;
    ++total2;
    if (tvg.config == TwoViewGeometry::CALIBRATED) {
      ++calibrated1;
      ++calibrated2;
    }
  }

  // Camera is valid if the ratio of calibrated pairs exceeds threshold.
  NodeHashMap<camera_t, bool> camera_validity;
  camera_validity.reserve(camera_counter.size());
  for (const auto& [camera_id, counter] : camera_counter) {
    const auto [total, calibrated] = counter;
    const double ratio = static_cast<double>(calibrated) / total;
    camera_validity[camera_id] = ratio > min_calibrated_pair_ratio;
  }

  // Convert UNCALIBRATED pairs to CALIBRATED if both cameras are valid.
  // Compute E from F using the prior camera calibrations.
  size_t num_upgraded_pairs = 0;
  for (auto& [pair_id, tvg] : pairs) {
    if (tvg.config != TwoViewGeometry::UNCALIBRATED) {
      continue;
    }

    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Camera& camera1 = *image_id_to_camera.at(image_id1);
    const Camera& camera2 = *image_id_to_camera.at(image_id2);

    // Computing E from F assumes a pinhole projection for both cameras. See
    // CalibrateFocalLengths for why fisheye models are excluded.
    if (camera1.IsPerspectivePinhole() && camera2.IsPerspectivePinhole() &&
        camera_validity[camera1.camera_id] &&
        camera_validity[camera2.camera_id]) {
      THROW_CHECK(tvg.F.has_value())
          << "UNCALIBRATED two-view geometry must have F matrix";
      tvg.E = EssentialFromFundamentalMatrix(camera2.CalibrationMatrix(),
                                             tvg.F.value(),
                                             camera1.CalibrationMatrix());
      tvg.config = TwoViewGeometry::CALIBRATED;
      // E is now built from the K of the cross-validated focal priors, and
      // consumers calibrate the rays with camera1/camera2 whenever set. Clear
      // them so the rays use the same K as E, not the solver's own focal.
      tvg.camera1.reset();
      tvg.camera2.reset();
      ++num_upgraded_pairs;
    }
  }

  LOG(INFO) << "Upgraded " << num_upgraded_pairs << " / " << pairs.size()
            << " pairs to calibrated through cross-validation";
}

// Re-estimate relative poses for all pairs using calibrated cameras.
void ReestimateRelativePoses(
    const ViewGraphCalibrationOptions& options,
    std::vector<std::pair<image_pair_t, TwoViewGeometry>>& pairs,
    const NodeHashMap<image_t, const Camera*>& image_id_to_camera,
    Database* database) {
  LOG(INFO) << "Re-estimating relative poses for " << pairs.size() << " pairs";

  TwoViewGeometryOptions two_view_options;
  two_view_options.compute_relative_pose = true;
  two_view_options.ransac_options.max_error = options.relpose_max_error;
  two_view_options.min_num_inliers = options.relpose_min_num_inliers;
  two_view_options.min_inlier_ratio = options.relpose_min_inlier_ratio;
  two_view_options.ransac_options.random_seed = options.random_seed;

  // Pre-read all keypoints from database.
  FlatHashSet<image_t> image_ids;
  image_ids.reserve(2 * pairs.size());
  for (const auto& [pair_id, tvg] : pairs) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    image_ids.insert(image_id1);
    image_ids.insert(image_id2);
  }

  NodeHashMap<image_t, std::vector<Eigen::Vector2d>> image_points;
  image_points.reserve(image_ids.size());
  for (const image_t image_id : image_ids) {
    const FeatureKeypoints keypoints = database->ReadKeypoints(image_id);
    std::vector<Eigen::Vector2d> points(keypoints.size());
    for (size_t j = 0; j < keypoints.size(); ++j) {
      points[j] = Eigen::Vector2d(keypoints[j].x, keypoints[j].y);
    }
    image_points[image_id] = std::move(points);
  }

  // Parallel estimation with mutex-protected database access for matches.
  std::mutex database_mutex;
  ThreadPool thread_pool(options.solver_options.num_threads);

  for (size_t i = 0; i < pairs.size(); ++i) {
    thread_pool.AddTask([&, i]() {
      auto& [pair_id, tvg] = pairs[i];
      const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);

      FeatureMatches matches;
      {
        std::lock_guard<std::mutex> lock(database_mutex);
        matches = database->ReadMatches(image_id1, image_id2);
      }

      const Camera& camera1 = *image_id_to_camera.at(image_id1);
      const Camera& camera2 = *image_id_to_camera.at(image_id2);

      const std::vector<Eigen::Vector2d>& points1 = image_points.at(image_id1);
      const std::vector<Eigen::Vector2d>& points2 = image_points.at(image_id2);

      std::optional<Eigen::Matrix3d> orig_F = std::move(tvg.F);
      tvg = EstimateCalibratedTwoViewGeometry(
          camera1, points1, camera2, points2, matches, two_view_options);
      tvg.F = std::move(orig_F);
    });
  }
  thread_pool.Wait();
}

// Computes the closed-form focal length estimates of an image pair from its
// fundamental matrix (Bougnoux), assuming principal points at the origin.
// Returns the squared focal lengths if both are positive. With
// omega_i = diag(f_i^2, f_i^2, 1) and e the epipole in the second image, the
// Kruppa equations F * omega_1 * F^T ~ [e]_x * omega_2 * [e]_x^T are
// restricted to the complement of e, where both sides are symmetric 2x2
// matrices, i.e., 3-vectors that are linear in f_1^2 and f_2^2, respectively.
std::optional<std::pair<double, double>> SquaredFocalLengthsFromFundamental(
    const Eigen::Matrix3d& F) {
  // 1. Project F to rank 2 via SVD. The left null vector u2 is the epipole e
  // in the second image, and (u0, u1) span its orthogonal complement e^perp.
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      F, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Vector3d singular_values = svd.singularValues();
  singular_values(2) = 0;
  const Eigen::Matrix3d rank2_F =
      svd.matrixU() * singular_values.asDiagonal() * svd.matrixV().transpose();
  const Eigen::Vector3d epipole = svd.matrixU().col(2);
  const Eigen::Vector3d basis1 = svd.matrixU().col(0);
  const Eigen::Vector3d basis2 = svd.matrixU().col(1);

  // 2. Restrict both sides of F * omega_1 * F^T ~ [e]_x * omega_2 * [e]_x^T
  // to e^perp. Representing a symmetric 2x2 matrix [a, c; c, b] as the
  // 3-vector (a, b, sqrt(2)*c) turns omega_i = x_i * D1 + D0 (with x_i = f_i^2)
  // into two affine 3-vectors: x1 * A1 + A0 ~ x2 * B1 + B0.
  const auto restrict = [&](const Eigen::Matrix3d& M) {
    return Eigen::Vector3d(basis1.dot(M * basis1),
                           basis2.dot(M * basis2),
                           std::sqrt(2.0) * basis1.dot(M * basis2));
  };
  const Eigen::Matrix3d D1 = Eigen::Vector3d(1, 1, 0).asDiagonal();
  const Eigen::Matrix3d D0 = Eigen::Vector3d(0, 0, 1).asDiagonal();
  const Eigen::Matrix3d epipole_cross = CrossProductMatrix(epipole);
  const Eigen::Vector3d A1 = restrict(rank2_F * D1 * rank2_F.transpose());
  const Eigen::Vector3d A0 = restrict(rank2_F * D0 * rank2_F.transpose());
  const Eigen::Vector3d B1 =
      restrict(epipole_cross * D1 * epipole_cross.transpose());
  const Eigen::Vector3d B0 =
      restrict(epipole_cross * D0 * epipole_cross.transpose());

  // 3. Solve linearly for x1 and x2. For x1 * A1 + A0 and x2 * B1 + B0 to be
  // parallel, x1 * A1 + A0 must lie in span(B1, B0), so it must be orthogonal
  // to normal_B = B1 x B0: (x1 * A1 + A0) . normal_B = 0, and symmetrically
  // (x2 * B1 + B0) . normal_A = 0 for normal_A = A1 x A0.
  const Eigen::Vector3d normal_A = A1.cross(A0);
  const Eigen::Vector3d normal_B = B1.cross(B0);
  const double denom1 = normal_B.dot(A1);
  const double denom2 = normal_A.dot(B1);
  if (denom1 == 0 || denom2 == 0) {
    return std::nullopt;
  }
  const double x1 = -normal_B.dot(A0) / denom1;
  const double x2 = -normal_A.dot(B0) / denom2;
  if (!(x1 > 0) || !(x2 > 0)) {
    return std::nullopt;
  }
  return std::make_pair(x1, x2);
}

// Precomputed polynomial invariants of A = K_prior^T * F * K_prior (normalized
// to unit Frobenius norm) for evaluating 1 - sigma_2(E(r)) / sigma_1(E(r))
// across candidate focal ratios r = f / f_prior without calling SVD.
// For E(r) = D * A * D with D = diag(r, r, 1) and x = r^2:
//   ||E||_F^2      = a * x^2 + b * x + c
//   ||cof(E)||_F^2 = x^2 * (ca + cb * x + cc * x^2)
//   det(E)         = x^2 * det(A)
// For rank-2 E, ||E||_F^2 = s1^2 + s2^2 and ||cof(E)||_F^2 = (s1 * s2)^2,
// yielding s2 / s1 = 2 * sqrt(q) / (1 + sqrt(1 - 4 * q)) where
// q = ||cof(E)||_F^2 / ||E||_F^4.
struct SameCameraFundamentalInvariants {
  Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
  double a = 0;
  double b = 0;
  double c = 0;
  double ca = 0;
  double cb = 0;
  double cc = 0;
  double det = 0;
  size_t num_inliers = 0;
  image_pair_t pair_id = kInvalidImagePairId;
};

// Builds an isotropic calibration matrix matching the scalar focal-length
// parameterization used by Ceres in CalibrateFocalLengths.
Eigen::Matrix3d IsotropicCalibrationMatrix(const Camera& camera) {
  const double focal = camera.MeanFocalLength();
  const Eigen::Vector2d pp = camera.PrincipalPoint();
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
  K(0, 0) = focal;
  K(1, 1) = focal;
  K(0, 2) = pp(0);
  K(1, 2) = pp(1);
  return K;
}

std::optional<SameCameraFundamentalInvariants>
ComputeSameCameraFundamentalInvariants(const Eigen::Matrix3d& F,
                                       const Eigen::Matrix3d& K_prior,
                                       size_t num_inliers,
                                       image_pair_t pair_id) {
  Eigen::Matrix3d A = K_prior.transpose() * F * K_prior;
  const double norm = A.norm();
  if (!std::isfinite(norm) || norm < 1e-30) {
    return std::nullopt;
  }
  A /= norm;

  const auto block_sums = [](const Eigen::Matrix3d& M) {
    const double top_left = M.topLeftCorner<2, 2>().squaredNorm();
    const double border = M.topRightCorner<2, 1>().squaredNorm() +
                          M.bottomLeftCorner<1, 2>().squaredNorm();
    const double corner = M(2, 2) * M(2, 2);
    return std::tuple<double, double, double>(top_left, border, corner);
  };

  Eigen::Matrix3d cof;
  cof.row(0) = A.row(1).cross(A.row(2));
  cof.row(1) = A.row(2).cross(A.row(0));
  cof.row(2) = A.row(0).cross(A.row(1));

  const double det = A.row(0).dot(cof.row(0));
  const double cof_sq_norm = cof.squaredNorm();
  // Reject significantly full-rank (corrupted) matrices in O(1) before the
  // sweep: 3 * det(A)^2 / ||cof(A)||_F^2 upper-bounds s3^2 when ||A||_F = 1.
  if (!std::isfinite(det) || !std::isfinite(cof_sq_norm) ||
      cof_sq_norm <= 1e-30 || 3.0 * det * det > 1e-12 * cof_sq_norm) {
    return std::nullopt;
  }

  SameCameraFundamentalInvariants inv;
  inv.A = A;
  std::tie(inv.a, inv.b, inv.c) = block_sums(A);
  std::tie(inv.ca, inv.cb, inv.cc) = block_sums(cof);
  inv.det = det;
  inv.num_inliers = num_inliers;
  inv.pair_id = pair_id;
  return inv;
}

double EvaluateEssentialManifoldRatioResidual(
    const SameCameraFundamentalInvariants& inv, double ratio_sq) {
  const double x = ratio_sq;
  const double norm2 = (inv.a * x + inv.b) * x + inv.c;
  const double cof2 = ((inv.cc * x + inv.cb) * x + inv.ca) * x * x;
  const double q = (norm2 > 0.0) ? (cof2 / (norm2 * norm2)) : -1.0;
  const double gap = 1.0 - 4.0 * q;
  const double det_e = inv.det * x * x;
  const bool degenerate = !std::isfinite(q) || norm2 <= 0.0 || q < 1e-14 ||
                          gap < -1e-10 ||
                          3.0 * det_e * det_e > 1e-18 * norm2 * cof2;
  double sv_ratio = 0.0;
  if (!degenerate) {
    sv_ratio = 2.0 * std::sqrt(q) / (1.0 + std::sqrt(std::max(0.0, gap)));
  } else {
    const double r = std::sqrt(x);
    const Eigen::Vector3d d(r, r, 1.0);
    const Eigen::Matrix3d E = d.asDiagonal() * inv.A * d.asDiagonal();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(E);
    const Eigen::Vector3d sv = svd.singularValues();
    sv_ratio = (sv(0) > 0.0 && std::isfinite(sv(0)) && std::isfinite(sv(1)))
                   ? sv(1) / sv(0)
                   : 0.0;
  }
  return 1.0 - (std::isfinite(sv_ratio) ? std::clamp(sv_ratio, 0.0, 1.0) : 0.0);
}

double CurveRiseAtIndex(const std::vector<double>& curve, int index, int step) {
  const int n = static_cast<int>(curve.size());
  return std::min(curve[std::max(0, index - step)],
                  curve[std::min(n - 1, index + step)]) -
         curve[index];
}

// Conditioned-pair histogram fallback used when the top-inlier median curve is
// flat or poorly conditioned (e.g., dominated by near-parallel views). Votes
// only with pairs exhibiting a sharp interior minimum, and requires both
// sufficient weighted cluster mass and unweighted pair support around the mode.
std::optional<double> EstimateConditionedFocalRatioFromHistogram(
    const std::vector<SameCameraFundamentalInvariants>& pairs,
    const std::vector<double>& ratios,
    const std::vector<double>& ratios_sq,
    int step) {
  constexpr double kMaxPairError = 0.04;
  constexpr double kMinPairRise = 0.015;
  constexpr int kMinInformativePairs = 5;
  constexpr int kMinClusterSupport = 3;
  constexpr double kMinClusterFraction = 0.25;

  const int num_grid = static_cast<int>(ratios.size());
  std::vector<double> votes(num_grid, 0.0);
  std::vector<int> vote_counts(num_grid, 0);
  std::vector<double> pair_residuals(num_grid);
  int num_informative = 0;

  for (const auto& inv : pairs) {
    int pair_best_k = 0;
    double pair_best_err = std::numeric_limits<double>::infinity();
    for (int k = 0; k < num_grid; ++k) {
      const double err =
          EvaluateEssentialManifoldRatioResidual(inv, ratios_sq[k]);
      pair_residuals[k] = err;
      if (err < pair_best_err) {
        pair_best_err = err;
        pair_best_k = k;
      }
    }
    if (pair_best_k == 0 || pair_best_k == num_grid - 1) {
      continue;
    }
    const double pair_rise =
        CurveRiseAtIndex(pair_residuals, pair_best_k, step);
    if (pair_best_err < kMaxPairError && pair_rise > kMinPairRise) {
      const double weight =
          (std::min(pair_rise, 0.1) / (kMinPairRise + pair_best_err)) *
          std::sqrt(std::min<double>(inv.num_inliers, 300.0) / 300.0);
      votes[pair_best_k] += weight;
      ++vote_counts[pair_best_k];
      ++num_informative;
    }
  }

  if (num_informative < kMinInformativePairs) {
    return std::nullopt;
  }

  const double total_vote_weight =
      std::accumulate(votes.begin(), votes.end(), 0.0);
  if (!(total_vote_weight > 0.0)) {
    return std::nullopt;
  }

  constexpr double kKernel[5] = {1.0, 2.0, 3.0, 2.0, 1.0};
  int mode = 0;
  double best_mass = -1.0;
  for (int k = 0; k < num_grid; ++k) {
    double mass = 0.0;
    for (int d = -2; d <= 2; ++d) {
      const int idx = k + d;
      if (idx >= 0 && idx < num_grid) {
        mass += kKernel[d + 2] * votes[idx];
      }
    }
    if (mass > best_mass) {
      best_mass = mass;
      mode = k;
    }
  }

  double cluster_weight = 0.0;
  int cluster_support = 0;
  for (int k = std::max(0, mode - 3); k <= std::min(num_grid - 1, mode + 3);
       ++k) {
    cluster_weight += votes[k];
    cluster_support += vote_counts[k];
  }
  if (cluster_support >= kMinClusterSupport &&
      cluster_weight / total_vote_weight >= kMinClusterFraction) {
    return ratios[mode];
  }
  return std::nullopt;
}

// Estimates the focal length ratio (f_est / f_prior) for a single uncalibrated
// camera from its same-camera fundamental matrices using a closed-form
// log-spaced sweep of 1 - sigma_2(E) / sigma_1(E). Selects only the top-inlier
// pairs before computing invariants to bound memory and runtime.
std::optional<double> EstimateSameCameraFocalRatioSweep(
    const ViewGraphCalibrationOptions& options,
    const Camera& camera,
    const std::vector<FocalLengthCalibInput>& all_inputs,
    std::vector<size_t>& pair_indices) {
  constexpr size_t kMinSweepPairs = 3;
  constexpr size_t kMaxMedianPairs = 500;
  constexpr size_t kMaxConditionedPairs = 4096;
  constexpr double kMinMedianRise = 0.002;
  constexpr double kMaxMedianError = 0.15;

  const double prior_focal = camera.MeanFocalLength();
  if (pair_indices.size() < kMinSweepPairs || !(prior_focal > 0.0) ||
      !std::isfinite(prior_focal) ||
      !std::isfinite(options.min_focal_length_ratio) ||
      !std::isfinite(options.max_focal_length_ratio)) {
    return std::nullopt;
  }

  // Clamp ratio bounds to numerically representable positive focal lengths.
  const double min_ratio =
      std::max(options.min_focal_length_ratio, kMinFocalLength / prior_focal);
  const double max_ratio =
      std::min(options.max_focal_length_ratio, kMaxFocalLength / prior_focal);
  if (!(min_ratio > 0.0) || !(max_ratio > min_ratio)) {
    return std::nullopt;
  }

  const double log_min = std::log(min_ratio);
  const double log_max = std::log(max_ratio);
  const double log_span = log_max - log_min;
  if (!std::isfinite(log_span) || log_span <= 1e-9) {
    return std::nullopt;
  }

  // Build a log-spaced grid with ~2.5% spacing, clamped in floating point
  // before casting to int to avoid overflow on extreme ratio bounds.
  const double raw_grid = std::round(log_span / std::log(1.025)) + 1.0;
  const int num_grid = static_cast<int>(std::clamp(raw_grid, 31.0, 193.0));
  const double delta_log = log_span / (num_grid - 1);
  // Window of ~22% focal change for curvature/conditioning checks.
  const double raw_step = std::round(std::log(1.22) / delta_log);
  const int step = static_cast<int>(std::clamp(
      raw_step, 1.0, static_cast<double>(std::max(1, num_grid / 4))));

  std::vector<double> ratios(num_grid);
  std::vector<double> ratios_sq(num_grid);
  for (int k = 0; k < num_grid; ++k) {
    ratios[k] = std::exp(log_min + k * delta_log);
    ratios_sq[k] = ratios[k] * ratios[k];
  }

  const auto by_inliers_desc = [&](size_t lhs, size_t rhs) {
    const auto& a = all_inputs[lhs];
    const auto& b = all_inputs[rhs];
    if (a.num_inliers != b.num_inliers) {
      return a.num_inliers > b.num_inliers;
    }
    return a.pair_id < b.pair_id;
  };

  const Eigen::Matrix3d K_prior = IsotropicCalibrationMatrix(camera);
  const size_t num_median_candidates =
      std::min(pair_indices.size(), kMaxMedianPairs);
  if (num_median_candidates < pair_indices.size()) {
    std::nth_element(pair_indices.begin(),
                     pair_indices.begin() + num_median_candidates,
                     pair_indices.end(),
                     by_inliers_desc);
  }

  std::vector<SameCameraFundamentalInvariants> selected_pairs;
  selected_pairs.reserve(num_median_candidates);
  for (size_t i = 0; i < num_median_candidates; ++i) {
    const auto& input = all_inputs[pair_indices[i]];
    auto inv = ComputeSameCameraFundamentalInvariants(
        input.F, K_prior, input.num_inliers, input.pair_id);
    if (inv.has_value()) {
      selected_pairs.push_back(std::move(*inv));
    }
  }

  // 1. Evaluate median residual across the highest-inlier rank-2 pairs.
  if (selected_pairs.size() >= kMinSweepPairs) {
    std::vector<double> median_costs(num_grid);
    std::vector<double> scratch(selected_pairs.size());
    for (int k = 0; k < num_grid; ++k) {
      const double x = ratios_sq[k];
      for (size_t i = 0; i < selected_pairs.size(); ++i) {
        scratch[i] =
            EvaluateEssentialManifoldRatioResidual(selected_pairs[i], x);
      }
      median_costs[k] = Median(scratch);
    }

    const int best_k = static_cast<int>(
        std::min_element(median_costs.begin(), median_costs.end()) -
        median_costs.begin());
    const double median_rise = CurveRiseAtIndex(median_costs, best_k, step);
    if (best_k > 0 && best_k < num_grid - 1 &&
        median_costs[best_k] < kMaxMedianError &&
        median_rise >= kMinMedianRise) {
      return ratios[best_k];
    }
  }

  // 2. Median curve was weak, noisy, or pinned at the grid boundary. Expand
  // up to kMaxConditionedPairs highest-inlier pairs and run conditioned voting.
  const size_t num_cond_candidates =
      std::min(pair_indices.size(), kMaxConditionedPairs);
  if (num_cond_candidates > num_median_candidates) {
    if (num_cond_candidates < pair_indices.size()) {
      std::nth_element(pair_indices.begin() + num_median_candidates,
                       pair_indices.begin() + num_cond_candidates,
                       pair_indices.end(),
                       by_inliers_desc);
    }
    selected_pairs.reserve(num_cond_candidates);
    for (size_t i = num_median_candidates; i < num_cond_candidates; ++i) {
      const auto& input = all_inputs[pair_indices[i]];
      auto inv = ComputeSameCameraFundamentalInvariants(
          input.F, K_prior, input.num_inliers, input.pair_id);
      if (inv.has_value()) {
        selected_pairs.push_back(std::move(*inv));
      }
    }
  }

  // Sort deterministically by pair_id so floating-point vote accumulation does
  // not depend on nth_element partitioning or input permutation.
  std::sort(selected_pairs.begin(),
            selected_pairs.end(),
            [](const SameCameraFundamentalInvariants& a,
               const SameCameraFundamentalInvariants& b) {
              return a.pair_id < b.pair_id;
            });

  return EstimateConditionedFocalRatioFromHistogram(
      selected_pairs, ratios, ratios_sq, step);
}

// Initializes the focal lengths of the cameras in the given image pairs.
// Uncalibrated cameras with enough same-camera pairs are first seeded via a
// closed-form essential-manifold focal sweep; remaining cameras fall back to
// Bougnoux two-view consensus and a per-camera scene fallback ratio. Cameras
// with prior focal length keep it.
FlatHashMap<camera_t, double> InitializeFocalLengths(
    const ViewGraphCalibrationOptions& options,
    const std::vector<FocalLengthCalibInput>& inputs,
    const NodeHashMap<camera_t, Camera>& cameras) {
  constexpr size_t kMinNumVotes = 3;
  constexpr double kMaxVoteSpread = 1.2;

  // 1. Index same-camera pairs per uncalibrated camera without copying F
  // matrices, then seed each camera via the closed-form focal sweep.
  FlatHashMap<camera_t, std::vector<size_t>> same_camera_indices;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    if (input.camera_id1 == input.camera_id2 &&
        !cameras.at(input.camera_id1).HasPriorFocalLength()) {
      same_camera_indices[input.camera_id1].push_back(i);
    }
  }

  FlatHashMap<camera_t, double> camera_ratios;
  size_t num_sweep_cameras = 0;
  for (auto& [camera_id, pair_indices] : same_camera_indices) {
    const std::optional<double> ratio = EstimateSameCameraFocalRatioSweep(
        options, cameras.at(camera_id), inputs, pair_indices);
    if (ratio.has_value()) {
      camera_ratios[camera_id] = *ratio;
      ++num_sweep_cameras;
    }
  }

  // 2. Collect per-camera Bougnoux votes only for pairs with at least one
  // remaining uninitialized camera.
  FlatHashMap<camera_t, std::vector<double>> votes;
  for (const auto& input : inputs) {
    const Camera& camera1 = cameras.at(input.camera_id1);
    const Camera& camera2 = cameras.at(input.camera_id2);
    const bool need1 = !camera1.HasPriorFocalLength() &&
                       !camera_ratios.count(input.camera_id1);
    const bool need2 = !camera2.HasPriorFocalLength() &&
                       !camera_ratios.count(input.camera_id2);
    if (!need1 && !need2) {
      continue;
    }

    // Pre-calibrating F with isotropic prior K1, K2 shifts both principal
    // points to the origin and scales coordinates by MeanFocalLength(), so
    // Bougnoux's closed-form solver directly returns (f_est / f_prior)^2.
    const Eigen::Matrix3d K1 = IsotropicCalibrationMatrix(camera1);
    const Eigen::Matrix3d K2 = IsotropicCalibrationMatrix(camera2);
    Eigen::Matrix3d normalized_F = K2.transpose() * input.F * K1;
    const double norm = normalized_F.norm();
    if (!std::isfinite(norm) || norm < 1e-30) {
      continue;
    }
    normalized_F /= norm;

    const std::optional<std::pair<double, double>> squared_ratios =
        SquaredFocalLengthsFromFundamental(normalized_F);
    if (!squared_ratios) {
      continue;
    }
    const double ratio1 = std::sqrt(squared_ratios->first);
    const double ratio2 = std::sqrt(squared_ratios->second);
    // Discard the pair if either camera's ratio is implausible, since the two
    // estimates are coupled.
    if (ratio1 < options.min_focal_length_ratio ||
        ratio1 > options.max_focal_length_ratio ||
        ratio2 < options.min_focal_length_ratio ||
        ratio2 > options.max_focal_length_ratio) {
      continue;
    }
    if (need1) {
      votes[input.camera_id1].push_back(ratio1);
    }
    if (need2) {
      votes[input.camera_id2].push_back(ratio2);
    }
  }

  // 3. Resolve per-camera Bougnoux consensus for cameras not seeded by the
  // sweep, and compute a scene-wide fallback ratio with one vote per reliably
  // estimated camera (falling back to raw votes only if no camera reached
  // consensus).
  size_t num_consensus_cameras = 0;
  for (auto& [camera_id, camera_votes] : votes) {
    if (camera_votes.size() < kMinNumVotes) {
      continue;
    }
    const double p25 = Percentile(camera_votes, 25);
    const double p75 = Percentile(camera_votes, 75);
    if (p75 < kMaxVoteSpread * std::max(p25, 1e-12)) {
      camera_ratios[camera_id] = Median(camera_votes);
      ++num_consensus_cameras;
    }
  }

  std::vector<double> scene_ratios;
  scene_ratios.reserve(camera_ratios.size());
  for (const auto& [camera_id, ratio] : camera_ratios) {
    scene_ratios.push_back(ratio);
  }
  if (scene_ratios.empty()) {
    for (const auto& [camera_id, camera_votes] : votes) {
      scene_ratios.insert(
          scene_ratios.end(), camera_votes.begin(), camera_votes.end());
    }
  }
  const double scene_ratio =
      scene_ratios.empty() ? 1.0 : Median(std::move(scene_ratios));

  // 4. Finalize initial focal lengths for every camera appearing in inputs.
  FlatHashMap<camera_t, double> focal_lengths;
  size_t num_fallback_cameras = 0;
  for (const auto& input : inputs) {
    for (const camera_t camera_id : {input.camera_id1, input.camera_id2}) {
      if (focal_lengths.count(camera_id)) {
        continue;
      }
      const Camera& camera = cameras.at(camera_id);
      if (camera.HasPriorFocalLength()) {
        focal_lengths[camera_id] = camera.MeanFocalLength();
        continue;
      }
      const auto it = camera_ratios.find(camera_id);
      const double ratio =
          (it != camera_ratios.end()) ? it->second : scene_ratio;
      if (it == camera_ratios.end()) {
        ++num_fallback_cameras;
      }
      focal_lengths[camera_id] = ratio * camera.MeanFocalLength();
    }
  }

  LOG(INFO) << "Initialized focal lengths of " << num_sweep_cameras
            << " cameras from focal sweep, " << num_consensus_cameras
            << " cameras from Bougnoux consensus, and " << num_fallback_cameras
            << " cameras from scaled priors (scene ratio: " << scene_ratio
            << ")";

  return focal_lengths;
}

// Calibrates the focal lengths of all cameras without prior focal length. The
// focal lengths are first initialized from a consensus of closed-form two-view
// estimates and then jointly refined by minimizing the robustified distances
// of the calibrated fundamental matrices to the essential manifold, first with
// a Cauchy loss and then with a redescending Tukey loss.
// See: "Smooth Essential-Manifold Residuals for View-Graph Calibration".
//
// All input pairs are expected to belong to perspective pinhole cameras:
// recovering focal lengths from F via A = K2^T F K1 requires the calibration
// to act projectively on the rays. This holds for pinhole models (whose
// distortion is zero-initialized at this stage and mild distortion is absorbed
// by the epipolar fit), but not for fisheye models (whose angular projection
// is part of the model itself, so they would need a different formulation and
// are skipped by the caller).
//
// Returns std::nullopt if the optimization failed.
std::optional<FocalLengthCalibResult> CalibrateFocalLengths(
    const ViewGraphCalibrationOptions& options,
    const std::vector<FocalLengthCalibInput>& inputs,
    const NodeHashMap<camera_t, Camera>& cameras) {
  FocalLengthCalibResult result;

  if (inputs.empty()) {
    return result;
  }

  // 1. Filter to pairs with enough inliers and a valid fundamental matrix for
  // focal length estimation.
  std::vector<FocalLengthCalibInput> optimized_inputs;
  optimized_inputs.reserve(inputs.size());
  std::copy_if(inputs.begin(),
               inputs.end(),
               std::back_inserter(optimized_inputs),
               [&](const FocalLengthCalibInput& input) {
                 return input.num_inliers >=
                            static_cast<size_t>(options.min_num_inliers) &&
                        IsValidFundamentalMatrix(input.F);
               });

  // 2. Initialize focal lengths from a consensus of closed-form two-view
  // estimates, and parameterize by log(f) to enforce positivity. Ceres holds
  // pointers to the values, so the container must be reference-stable.
  const FlatHashMap<camera_t, double> initial_focal_lengths =
      InitializeFocalLengths(options, optimized_inputs, cameras);

  NodeHashMap<camera_t, double> log_focal_lengths;
  log_focal_lengths.reserve(initial_focal_lengths.size());
  for (const auto& [camera_id, focal_length] : initial_focal_lengths) {
    log_focal_lengths[camera_id] = std::log(focal_length);
  }

  // 3. Build the Ceres problem. The loss function is swapped between the two
  // optimization stages, so it must outlive and not be owned by the problem.
  ceres::LossFunctionWrapper loss_function(
      new ceres::CauchyLoss(options.warmup_loss_function_scale),
      ceres::TAKE_OWNERSHIP);
  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problem_options);

  for (const auto& input : optimized_inputs) {
    if (input.camera_id1 == input.camera_id2) {
      problem.AddResidualBlock(
          EssentialManifoldFocalLengthSameCameraCostFunctor::Create(
              input.F, cameras.at(input.camera_id1).PrincipalPoint()),
          &loss_function,
          &log_focal_lengths.at(input.camera_id1));
    } else {
      problem.AddResidualBlock(
          EssentialManifoldFocalLengthCostFunctor::Create(
              input.F,
              cameras.at(input.camera_id1).PrincipalPoint(),
              cameras.at(input.camera_id2).PrincipalPoint()),
          &loss_function,
          &log_focal_lengths.at(input.camera_id1),
          &log_focal_lengths.at(input.camera_id2));
    }
  }

  // Fix cameras with prior focal length and bound the others.
  std::vector<camera_t> optimized_camera_ids;
  for (auto& [camera_id, log_focal_length] : log_focal_lengths) {
    if (cameras.at(camera_id).HasPriorFocalLength()) {
      problem.SetParameterBlockConstant(&log_focal_length);
    } else {
      problem.SetParameterLowerBound(
          &log_focal_length, 0, std::log(kMinFocalLength));
      problem.SetParameterUpperBound(
          &log_focal_length, 0, std::log(kMaxFocalLength));
      optimized_camera_ids.push_back(camera_id);
    }
  }

  // 4. Optimize in two stages (Cauchy warm-up followed by Tukey loss) and
  // reject degenerate focal lengths outside the plausible prior ratio range.
  if (optimized_camera_ids.empty()) {
    LOG(INFO) << "No cameras to optimize";
  } else {
    ceres::Solver::Options solver_options = options.solver_options;
    if (cameras.size() < 50) {
      solver_options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
    } else {
      solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    }
    solver_options.num_threads =
        GetEffectiveNumThreads(solver_options.num_threads);
    solver_options.minimizer_progress_to_stdout = VLOG_IS_ON(2);

    // The Cauchy warm-up converges to the right basin from inaccurate
    // initializations, while the subsequent Tukey loss gives zero weight to
    // outlier pairs.
    for (const bool warmup : {true, false}) {
      if (!warmup) {
        loss_function.Reset(new ceres::TukeyLoss(options.loss_function_scale),
                            ceres::TAKE_OWNERSHIP);
      }
      ceres::Solver::Summary summary;
      ceres::Solve(solver_options, &problem, &summary);
      VLOG(2) << summary.FullReport();
      if (!summary.IsSolutionUsable()) {
        LOG(ERROR) << "Ceres solver failed";
        return std::nullopt;
      }
    }

    // Reject degenerate focal lengths.
    size_t num_rejected_cameras = 0;
    for (const camera_t camera_id : optimized_camera_ids) {
      const double focal_length = std::exp(log_focal_lengths.at(camera_id));
      const double prior_focal_length = cameras.at(camera_id).MeanFocalLength();
      const double focal_length_ratio = focal_length / prior_focal_length;
      if (focal_length_ratio > options.max_focal_length_ratio ||
          focal_length_ratio < options.min_focal_length_ratio) {
        VLOG(2) << "Ignoring degenerate camera " << camera_id
                << " focal: " << focal_length
                << " original focal: " << prior_focal_length;
        ++num_rejected_cameras;
        continue;
      }
      result.focal_lengths[camera_id] = focal_length;
    }
    LOG(INFO) << num_rejected_cameras
              << " cameras rejected in view graph calibration";
  }

  // 5. Evaluate the calibration errors of all pairs with the final focal
  // lengths. Pairs with invalid fundamental matrix get infinite error.
  const auto final_focal_length = [&](camera_t camera_id) {
    const auto it = result.focal_lengths.find(camera_id);
    return it != result.focal_lengths.end()
               ? it->second
               : cameras.at(camera_id).MeanFocalLength();
  };
  result.calibration_errors.reserve(inputs.size());
  for (const auto& input : inputs) {
    if (!IsValidFundamentalMatrix(input.F)) {
      result.calibration_errors[input.pair_id] =
          std::numeric_limits<double>::infinity();
      continue;
    }
    const EssentialManifoldFocalLengthCostFunctor cost_functor(
        input.F,
        cameras.at(input.camera_id1).PrincipalPoint(),
        cameras.at(input.camera_id2).PrincipalPoint());
    result.calibration_errors[input.pair_id] =
        cost_functor
            .Evaluate(final_focal_length(input.camera_id1),
                      final_focal_length(input.camera_id2))
            .norm();
  }

  return result;
}

}  // namespace

bool CalibrateViewGraph(const ViewGraphCalibrationOptions& options,
                        Database* database) {
  THROW_CHECK_NOTNULL(database);
  THROW_CHECK_GE(options.min_num_inliers, 0);
  THROW_CHECK_GT(options.warmup_loss_function_scale, 0.0);
  THROW_CHECK_GT(options.loss_function_scale, 0.0);

  // Read cameras, preferring the best calibration that is NOT VIEW_GRAPH,
  // so that re-running view graph calibration does not rely on its own previous
  // output.
  NodeHashMap<camera_t, Camera> cameras =
      database->ReadAllCamerasExcludingSources({CameraSource::VIEW_GRAPH});
  NodeHashMap<image_t, const Camera*> image_id_to_camera;
  for (const Image& image : database->ReadAllImages()) {
    image_id_to_camera[image.ImageId()] = &cameras.at(image.CameraId());
  }

  // Read UNCALIBRATED and CALIBRATED two-view geometries. A pair whose
  // intrinsics a two-view solver estimated is UNCALIBRATED too: its focal is
  // re-estimated from F rather than trusted, so any estimated intrinsics in
  // camera1/camera2 are ignored here and cleared on upgrade to CALIBRATED.
  // TODO: study whether seeding from the estimated camera1/camera2 intrinsics,
  // instead of ignoring them, improves the calibration initialization.
  std::vector<std::pair<image_pair_t, TwoViewGeometry>> pairs;
  for (auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (tvg.config != TwoViewGeometry::UNCALIBRATED &&
        tvg.config != TwoViewGeometry::CALIBRATED) {
      continue;
    }
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Camera& camera1 = *image_id_to_camera.at(image_id1);
    const Camera& camera2 = *image_id_to_camera.at(image_id2);
    // A previous run of view graph calibration upgrades UNCALIBRATED pairs to
    // CALIBRATED and re-estimates cam2_from_cam1 with the VIEW_GRAPH cameras.
    // Since VIEW_GRAPH cameras are excluded above, downgrade any pair whose
    // cameras do not both have a non-VIEW_GRAPH prior back to UNCALIBRATED so
    // its pixel-space F is not overwritten using GUESS intrinsics below.
    if (tvg.config == TwoViewGeometry::CALIBRATED && !camera1.IsSpherical() &&
        !camera2.IsSpherical() &&
        (!camera1.HasPriorFocalLength() || !camera2.HasPriorFocalLength())) {
      tvg.config = TwoViewGeometry::UNCALIBRATED;
    }
    pairs.emplace_back(pair_id, std::move(tvg));
  }

  if (pairs.empty()) {
    LOG(WARNING) << "No image pairs to calibrate";
    return true;
  }

  LOG(INFO) << "Calibrating view graph with " << pairs.size() << " pairs";

  if (options.cross_validate_prior_focal_lengths) {
    CrossValidatePriorFocalLengths(
        options.min_calibrated_pair_ratio, image_id_to_camera, pairs);
  }

  // Recompute F from E for CALIBRATED pairs using current calibration. This
  // goes through the calibration matrices, so it is restricted to pinhole
  // models for the same reason as CalibrateFocalLengths.
  for (auto& [pair_id, tvg] : pairs) {
    if (tvg.config != TwoViewGeometry::CALIBRATED ||
        !tvg.cam2_from_cam1.has_value()) {
      continue;
    }
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Camera& camera1 = *image_id_to_camera.at(image_id1);
    const Camera& camera2 = *image_id_to_camera.at(image_id2);
    if (!camera1.IsPerspectivePinhole() || !camera2.IsPerspectivePinhole()) {
      continue;
    }
    tvg.F = FundamentalFromEssentialMatrix(
        camera2.CalibrationMatrix(),
        EssentialMatrixFromPose(*tvg.cam2_from_cam1),
        camera1.CalibrationMatrix());
  }

  // Prepare inputs and run Ceres optimization.
  std::vector<FocalLengthCalibInput> inputs;
  inputs.reserve(pairs.size());
  for (const auto& [pair_id, tvg] : pairs) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Camera& camera1 = *image_id_to_camera.at(image_id1);
    const Camera& camera2 = *image_id_to_camera.at(image_id2);
    if (!camera1.IsPerspectivePinhole() || !camera2.IsPerspectivePinhole()) {
      continue;
    }
    THROW_CHECK(tvg.F.has_value())
        << "Two-view geometry must have F matrix for focal length calibration";
    inputs.push_back({pair_id,
                      camera1.camera_id,
                      camera2.camera_id,
                      tvg.F.value(),
                      tvg.inlier_matches.size()});
  }

  const std::optional<FocalLengthCalibResult> calib_result =
      CalibrateFocalLengths(options, inputs, cameras);
  if (!calib_result) {
    return false;
  }

  // Update cameras with estimated focal lengths.
  for (const auto& [camera_id, focal_length] : calib_result->focal_lengths) {
    Camera& camera = cameras.at(camera_id);
    camera.SetFocalLength(focal_length);
    camera.source = CameraSource::VIEW_GRAPH;
    database->UpdateCamera(camera);
  }

  // Process pairs: tag degenerate or compute E matrix.
  size_t invalid_counter = 0;
  std::vector<size_t> valid_pair_indices;

  for (size_t i = 0; i < pairs.size(); ++i) {
    auto& [pair_id, tvg] = pairs[i];
    if (tvg.config != TwoViewGeometry::CALIBRATED &&
        tvg.config != TwoViewGeometry::UNCALIBRATED)
      continue;

    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const auto error_it = calib_result->calibration_errors.find(pair_id);
    if (error_it == calib_result->calibration_errors.end()) {
      continue;
    }

    // Negated comparison, so that a NaN error is also tagged as DEGENERATE.
    if (!(error_it->second <= options.max_calibration_error)) {
      invalid_counter++;
      tvg.config = TwoViewGeometry::DEGENERATE;
      database->UpdateTwoViewGeometry(image_id1, image_id2, tvg);
    } else {
      THROW_CHECK(tvg.F.has_value())
          << "Two-view geometry must have F matrix for E computation";
      const Camera& camera1 = *image_id_to_camera.at(image_id1);
      const Camera& camera2 = *image_id_to_camera.at(image_id2);
      tvg.E = EssentialFromFundamentalMatrix(camera2.CalibrationMatrix(),
                                             tvg.F.value(),
                                             camera1.CalibrationMatrix());
      tvg.config = TwoViewGeometry::CALIBRATED;
      // E is now built from the K of the calibrated focals, and consumers
      // calibrate the rays with camera1/camera2 whenever set. Clear them so
      // the rays use the same K as E, not the solver's own focal.
      tvg.camera1.reset();
      tvg.camera2.reset();
      valid_pair_indices.push_back(i);
    }
  }
  LOG(INFO) << "Invalid / total number of two-view geometry: "
            << invalid_counter << " / " << pairs.size();

  // Re-estimate relative poses for valid pairs.
  if (options.reestimate_relative_pose && !valid_pair_indices.empty()) {
    std::vector<std::pair<image_pair_t, TwoViewGeometry>> valid_pairs;
    valid_pairs.reserve(valid_pair_indices.size());
    for (size_t idx : valid_pair_indices) {
      valid_pairs.push_back(std::move(pairs[idx]));
    }
    ReestimateRelativePoses(options, valid_pairs, image_id_to_camera, database);
    for (const auto& [pair_id, tvg] : valid_pairs) {
      const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
      database->UpdateTwoViewGeometry(image_id1, image_id2, tvg);
    }
  } else {
    for (const size_t idx : valid_pair_indices) {
      const auto& [pair_id, tvg] = pairs[idx];
      const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
      database->UpdateTwoViewGeometry(image_id1, image_id2, tvg);
    }
  }

  return true;
}

}  // namespace colmap
