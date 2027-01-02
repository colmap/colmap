// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/scene/camera.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <arael/eigen.hpp>
#include <arael/solver.hpp>

namespace colmap::internal {

// The extra parameters of a camera handle (`Cam` or `RigCam`), by
// index in COLMAP's order.
template <typename Cam>
struct AraelExtras {
  // The model's scalar, double or float.
  using Scalar = std::decay_t<decltype(std::declval<Cam>().fx())>;
  static constexpr size_t kNum = 12;
#define COLMAP_ARAEL_EXTRAS(M) \
  M(e0) M(e1) M(e2) M(e3) M(e4) M(e5) M(e6) M(e7) M(e8) M(e9) M(e10) M(e11)
#define COLMAP_ARAEL_SET(e) &Cam::set_##e,
#define COLMAP_ARAEL_GET(e) &Cam::e,
#define COLMAP_ARAEL_SET_OPTIMIZE(e) &Cam::set_##e##_optimize,
#define COLMAP_ARAEL_OPTIMIZE(e) &Cam::e##_optimize,
  static constexpr void (Cam::* kSet[kNum])(Scalar) = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_SET)};
  static constexpr Scalar (Cam::* kGet[kNum])() const = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_GET)};
  static constexpr void (Cam::* kSetOptimize[kNum])(bool) = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_SET_OPTIMIZE)};
  static constexpr bool (Cam::* kOptimize[kNum])() const = {
      COLMAP_ARAEL_EXTRAS(COLMAP_ARAEL_OPTIMIZE)};
#undef COLMAP_ARAEL_EXTRAS
#undef COLMAP_ARAEL_SET
#undef COLMAP_ARAEL_GET
#undef COLMAP_ARAEL_SET_OPTIMIZE
#undef COLMAP_ARAEL_OPTIMIZE
};

// The camera's `model` index in the model crate; throws for a model the
// backend lacks.
uint32_t CheckSupportedCameraModel(const Camera& camera);

// The camera entity's `check`, the test of whether its model projects a
// point, by the `model` index.
uint32_t AraelProjectionCheck(uint32_t model);

// Which intrinsics of a camera handle are optimized, by COLMAP's
// refinement groups (focal length, principal point, extra parameters).
// `fy` of a model with one focal length, the extra parameters past the
// model's own and the metadata parameters stay constant, as do the
// focal lengths and principal point of a model without them.
template <typename Cam>
void SetIntrinsicsOptimize(Cam cam,
                           const Camera& camera,
                           const bool focal,
                           const bool pp,
                           const bool extra) {
  const size_t num_focal = camera.FocalLengthIdxs().size();
  cam.set_fx_optimize(focal && num_focal > 0);
  cam.set_fy_optimize(focal && num_focal == 2);
  cam.set_pp_optimize(pp && !camera.PrincipalPointIdxs().empty());
  const size_t num_extra = camera.ExtraParamsIdxs().size();
  for (size_t i = 0; i < AraelExtras<Cam>::kNum; ++i) {
    (cam.*AraelExtras<Cam>::kSetOptimize[i])(extra && i < num_extra);
  }
}

// A COLMAP camera's model and intrinsics into a camera handle, every
// intrinsic constant. A model with one focal length has it in `fx`
// and, unused, in `fy`. The extra parameters, then the metadata
// parameters (EQUIRECTANGULAR's image width and height), fill `e0`
// onwards. A model without a focal length or principal point leaves
// them at 1 and 0, unused.
template <typename Cam>
void SetIntrinsics(Cam cam, const Camera& camera) {
  using Scalar = typename AraelExtras<Cam>::Scalar;
  const std::vector<double>& p = camera.params;
  const span<const size_t> focal = camera.FocalLengthIdxs();
  const span<const size_t> pp = camera.PrincipalPointIdxs();
  const span<const size_t> extra = camera.ExtraParamsIdxs();
  const span<const size_t> metadata = camera.MetaDataParamsIdxs();
  THROW_CHECK_LE(extra.size() + metadata.size(), AraelExtras<Cam>::kNum);
  const uint32_t model = CheckSupportedCameraModel(camera);
  cam.set_model(model);
  cam.set_check(AraelProjectionCheck(model));
  cam.set_fx(static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[0]]));
  cam.set_fy(
      static_cast<Scalar>(focal.empty() ? 1.0 : p[focal[focal.size() - 1]]));
  if (pp.empty()) {
    cam.set_pp({Scalar(0), Scalar(0)});
  } else {
    cam.set_pp({static_cast<Scalar>(p[pp[0]]), static_cast<Scalar>(p[pp[1]])});
  }
  for (size_t i = 0; i < extra.size(); ++i) {
    (cam.*AraelExtras<Cam>::kSet[i])(static_cast<Scalar>(p[extra[i]]));
  }
  for (size_t i = 0; i < metadata.size(); ++i) {
    (cam.*AraelExtras<Cam>::kSet[extra.size() + i])(
        static_cast<Scalar>(p[metadata[i]]));
  }
  SetIntrinsicsOptimize(cam, camera, false, false, false);
}

// The camera handle's optimized intrinsics into the COLMAP camera's
// parameters; the constant ones keep their values.
template <typename Cam>
void GetIntrinsics(Cam cam, Camera& camera) {
  std::vector<double>& p = camera.params;
  const span<const size_t> focal = camera.FocalLengthIdxs();
  const span<const size_t> pp = camera.PrincipalPointIdxs();
  const span<const size_t> extra = camera.ExtraParamsIdxs();
  if (cam.fx_optimize()) {
    p[focal[0]] = cam.fx();
  }
  if (cam.fy_optimize()) {
    p[focal[1]] = cam.fy();
  }
  if (cam.pp_optimize()) {
    p[pp[0]] = cam.pp().x;
    p[pp[1]] = cam.pp().y;
  }
  for (size_t i = 0; i < extra.size(); ++i) {
    if ((cam.*AraelExtras<Cam>::kOptimize[i])()) {
      p[extra[i]] = (cam.*AraelExtras<Cam>::kGet[i])();
    }
  }
}

// Whether a pose is finite and its quaternion has a direction.
inline bool IsUsablePose(const Eigen::Quaterniond& rotation,
                         const Eigen::Vector3d& translation) {
  const double norm = rotation.squaredNorm();
  return std::isfinite(norm) && norm > 0 && translation.allFinite();
}

// Whether every value of the model is finite, `points` being the positions of
// its points. The solver keeps the rotations' increments at zero between steps,
// so the quaternions are what to check.
template <typename Problem>
bool HasFiniteAraelParameters(Problem& problem,
                              const std::vector<arael::vect3d>& points) {
  const auto valid_transform = [](const auto& transform) {
    return IsUsablePose(transform.rotation().to_eigen(),
                        transform.translation().to_eigen());
  };
  const auto finite_intrinsics = [](const auto& cam) {
    if (!std::isfinite(cam.fx()) || !std::isfinite(cam.fy()) ||
        !cam.pp().to_eigen().allFinite()) {
      return false;
    }
    for (const auto get : AraelExtras<std::decay_t<decltype(cam)>>::kGet) {
      if (!std::isfinite((cam.*get)())) {
        return false;
      }
    }
    return true;
  };

  auto poses = problem.poses();
  for (uint32_t i = 0, n = poses.size(); i < n; ++i) {
    if (!valid_transform(poses[i].world_from_rig())) {
      return false;
    }
  }
  auto cams = problem.cams();
  for (uint32_t i = 0, n = cams.size(); i < n; ++i) {
    if (!finite_intrinsics(cams[i])) {
      return false;
    }
  }
  auto rig_cams = problem.rig_cams();
  for (uint32_t i = 0, n = rig_cams.size(); i < n; ++i) {
    const auto cam = rig_cams[i];
    if (!finite_intrinsics(cam) || !valid_transform(cam.rig_from_cam())) {
      return false;
    }
  }
  return std::all_of(
      points.begin(), points.end(), [](const arael::vect3d& point) {
        return point.to_eigen().allFinite();
      });
}

// The outcome of a solve that ended in an error. A CostJump, a cost that rose
// after an accepted step, keeps that step if the cost is finite. `write_back`
// writes the step to the reconstruction, or returns false and writes nothing if
// it is not finite.
template <typename SolveError, typename WriteBack>
void HandleAraelSolveFailure(const SolveError& error,
                             AraelBundleAdjustmentSummary& summary,
                             WriteBack write_back) {
  // The next call on the model can invalidate the error text.
  const std::string detail =
      error.message == nullptr ? "" : std::string(": ") + error.message;
  if (error.partial &&
      error.failure.kind == arael::SolveFailureKind::CostJump &&
      std::isfinite(error.partial->end_cost) && write_back()) {
    summary.termination_type = BundleAdjustmentTerminationType::NO_CONVERGENCE;
    summary.termination_reason =
        "CostJump (kept the last accepted step)" + detail;
  } else {
    summary.termination_type = BundleAdjustmentTerminationType::FAILURE;
    summary.termination_reason =
        std::string("failed: ") + arael::as_str(error.status) + detail;
  }
}

}  // namespace colmap::internal
