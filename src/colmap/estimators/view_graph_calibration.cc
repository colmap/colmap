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
#include <optional>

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

// Initializes the focal lengths of the cameras in the given image pairs.
// Cameras without prior focal length are initialized from a consensus of the
// closed-form two-view estimates of their image pairs. Each pair votes with its
// estimate if it is within the plausible range relative to the prior. A camera
// with at least three votes of small spread is initialized to their median.
// Otherwise, it falls back to its prior focal length scaled by the median ratio
// of estimated to prior focal lengths over all votes. Cameras with prior focal
// length keep it.
FlatHashMap<camera_t, double> InitializeFocalLengths(
    const ViewGraphCalibrationOptions& options,
    const std::vector<FocalLengthCalibInput>& inputs,
    const NodeHashMap<camera_t, Camera>& cameras) {
  constexpr size_t kMinNumVotes = 3;
  constexpr double kMaxVoteSpread = 1.2;

  // 1. Collect per-camera votes as ratios (f_est / f_prior) from each pair.
  FlatHashMap<camera_t, std::vector<double>> votes;
  for (const auto& input : inputs) {
    const Camera& camera1 = cameras.at(input.camera_id1);
    const Camera& camera2 = cameras.at(input.camera_id2);
    // Pre-calibrating F with the prior K1, K2 shifts both principal points to
    // the origin and scales coordinates by the prior focal lengths, so
    // Bougnoux's closed-form solver directly returns (f_est / f_prior)^2.
    const Eigen::Matrix3d K1 = camera1.CalibrationMatrix();
    const Eigen::Matrix3d K2 = camera2.CalibrationMatrix();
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
    votes[input.camera_id1].push_back(ratio1);
    votes[input.camera_id2].push_back(ratio2);
  }

  // 2. Compute a scene-wide fallback ratio from all uncalibrated cameras'
  // votes (excluding cameras with known priors, whose ratios are ~1).
  std::vector<double> scene_ratios;
  for (const auto& [camera_id, camera_votes] : votes) {
    if (!cameras.at(camera_id).HasPriorFocalLength()) {
      scene_ratios.insert(
          scene_ratios.end(), camera_votes.begin(), camera_votes.end());
    }
  }
  const double scene_ratio =
      scene_ratios.empty() ? 1.0 : Median(std::move(scene_ratios));

  // 3. Initialize each camera appearing in inputs: keep known priors, use the
  // per-camera median when enough votes agree within kMaxVoteSpread, and fall
  // back to the prior scaled by scene_ratio otherwise.
  FlatHashMap<camera_t, double> focal_lengths;
  size_t num_consensus_cameras = 0;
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
      double ratio = scene_ratio;
      bool has_consensus = false;
      const auto votes_it = votes.find(camera_id);
      if (votes_it != votes.end() && votes_it->second.size() >= kMinNumVotes) {
        std::vector<double>& camera_votes = votes_it->second;
        const double p25 = Percentile(camera_votes, 25);
        const double p75 = Percentile(camera_votes, 75);
        if (p75 < kMaxVoteSpread * std::max(p25, 1e-12)) {
          ratio = Median(camera_votes);
          has_consensus = true;
        }
      }
      if (has_consensus) {
        ++num_consensus_cameras;
      } else {
        ++num_fallback_cameras;
      }
      focal_lengths[camera_id] = ratio * camera.MeanFocalLength();
    }
  }

  LOG(INFO) << "Initialized focal lengths of " << num_consensus_cameras
            << " cameras from consensus and " << num_fallback_cameras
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
