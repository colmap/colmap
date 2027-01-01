// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/math/math.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

namespace colmap {
namespace {

static constexpr int kNumImageTilesPerDim = 8;
static constexpr int kNumImageTiles =
    kNumImageTilesPerDim * kNumImageTilesPerDim;
static constexpr size_t kGainLutSize = 1024;

const std::array<double, kGainLutSize>& GetCoverageGainLut() {
  static const std::array<double, kGainLutSize> kLut = []() {
    std::array<double, kGainLutSize> lut;
    for (size_t count = 0; count < kGainLutSize; ++count) {
      const double n = static_cast<double>(1 + count);
      lut[count] = 1.0 / std::sqrt(n) - 1.0 / std::sqrt(1.0 + n);
    }
    return lut;
  }();
  return kLut;
}

inline double CoverageGainForCount(
    const int count, const std::array<double, kGainLutSize>& lut) {
  if (static_cast<size_t>(count) < kGainLutSize) {
    return lut[static_cast<size_t>(count)];
  }
  const double n = static_cast<double>(1 + count);
  return 1.0 / std::sqrt(n) - 1.0 / std::sqrt(1.0 + n);
}

inline double ComputeCoverageGain(const size_t slot_begin,
                                  const size_t slot_end,
                                  const std::vector<uint32_t>& point_tile_slots,
                                  const std::vector<int>& tile_counts,
                                  const std::array<double, kGainLutSize>& lut) {
  double gain = 0.0;
  for (size_t s = slot_begin; s < slot_end; ++s) {
    gain += CoverageGainForCount(tile_counts[point_tile_slots[s]], lut);
  }
  return gain;
}

}  // namespace

std::vector<point3D_t> FindRedundantPoints3D(
    double min_coverage_gain, const Reconstruction& reconstruction) {
  const size_t num_init_points3D = reconstruction.NumPoints3D();
  const size_t num_images = reconstruction.NumImages();
  if (num_init_points3D == 0 || num_images == 0) {
    return {};
  }

  // Assign each image a dense index and precompute per-2D-point tile indices.
  FlatHashMap<image_t, size_t> image_to_dense;
  image_to_dense.reserve(num_images);
  std::vector<std::vector<uint8_t>> image_tile_idxs(num_images);
  size_t dense_idx = 0;
  for (const auto& [image_id, image] : reconstruction.Images()) {
    image_to_dense.emplace(image_id, dense_idx);
    const Camera& camera = reconstruction.Camera(image.CameraId());
    const point2D_t num_points2D = image.NumPoints2D();
    auto& tile_idxs = image_tile_idxs[dense_idx];
    tile_idxs.resize(num_points2D);
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      const Point2D& point2D = image.Point2D(point2D_idx);
      const int tile_idx_x =
          std::clamp<int>(kNumImageTilesPerDim * point2D.xy(0) / camera.width,
                          0,
                          kNumImageTilesPerDim - 1);
      const int tile_idx_y =
          std::clamp<int>(kNumImageTilesPerDim * point2D.xy(1) / camera.height,
                          0,
                          kNumImageTilesPerDim - 1);
      tile_idxs[point2D_idx] =
          static_cast<uint8_t>(tile_idx_x * kNumImageTilesPerDim + tile_idx_y);
    }
    ++dense_idx;
  }

  std::vector<int> tile_counts(num_images * kNumImageTiles, 0);
  const auto& gain_lut = GetCoverageGainLut();
  const double initial_elem_gain = gain_lut[0];

  struct Point3DInfo {
    point3D_t point3D_id;
    size_t slot_begin;
    size_t slot_end;
    double gain;
  };

  size_t total_track_elements = 0;
  for (const auto& [_, point3D] : reconstruction.Points3D()) {
    total_track_elements += point3D.track.Length();
  }

  std::vector<uint32_t> point_tile_slots;
  point_tile_slots.reserve(total_track_elements);
  std::vector<Point3DInfo> initial_infos;
  initial_infos.reserve(num_init_points3D);

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    const size_t slot_begin = point_tile_slots.size();
    for (const auto& track_el : point3D.track.Elements()) {
      const size_t img_idx = image_to_dense.at(track_el.image_id);
      const uint8_t tile_idx =
          image_tile_idxs[img_idx].at(track_el.point2D_idx);
      point_tile_slots.push_back(
          static_cast<uint32_t>(img_idx * kNumImageTiles + tile_idx));
    }
    const size_t slot_end = point_tile_slots.size();
    const double initial_gain =
        static_cast<double>(slot_end - slot_begin) * initial_elem_gain;
    if (initial_gain > min_coverage_gain) {
      initial_infos.push_back({point3D_id, slot_begin, slot_end, initial_gain});
    }
  }

  const auto has_left_smaller_gain = [](const Point3DInfo& left,
                                        const Point3DInfo& right) {
    return std::tie(left.gain, left.point3D_id) <
           std::tie(right.gain, right.point3D_id);
  };

  std::priority_queue<Point3DInfo,
                      std::vector<Point3DInfo>,
                      decltype(has_left_smaller_gain)>
      priority_queue(has_left_smaller_gain, std::move(initial_infos));

  FlatHashSet<point3D_t> selected_point3D_ids;
  selected_point3D_ids.reserve(num_init_points3D);
  while (!priority_queue.empty()) {
    auto point3D_info = priority_queue.top();
    priority_queue.pop();

    if (point3D_info.gain <= min_coverage_gain) {
      break;
    }

    // If another point has been selected that shares an image with the current
    // point, then the gain of the current point might have changed.
    const double updated_gain = ComputeCoverageGain(point3D_info.slot_begin,
                                                    point3D_info.slot_end,
                                                    point_tile_slots,
                                                    tile_counts,
                                                    gain_lut);
    if (updated_gain < point3D_info.gain) {
      if (updated_gain > min_coverage_gain) {
        point3D_info.gain = updated_gain;
        priority_queue.push(point3D_info);
      }
      continue;
    }

    for (size_t s = point3D_info.slot_begin; s < point3D_info.slot_end; ++s) {
      ++tile_counts[point_tile_slots[s]];
    }

    selected_point3D_ids.insert(point3D_info.point3D_id);
  }

  std::vector<point3D_t> redundant_point3D_ids;
  redundant_point3D_ids.reserve(num_init_points3D -
                                selected_point3D_ids.size());
  for (const auto& point3D : reconstruction.Points3D()) {
    if (selected_point3D_ids.count(point3D.first) == 0) {
      redundant_point3D_ids.push_back(point3D.first);
    }
  }

  return redundant_point3D_ids;
}

}  // namespace colmap
