// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/math/math.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <queue>
#include <vector>

namespace colmap {
namespace {

static constexpr int kNumImageTilesPerDim = 8;
static constexpr int kNumImageTiles =
    kNumImageTilesPerDim * kNumImageTilesPerDim;

struct ImageTiles {
  std::vector<int> point2D_tile_idxs;
  std::array<int, kNumImageTiles> num_selected_points3D = {};
};

NodeHashMap<image_t, ImageTiles> ComputeImageTiles(
    int num_tiles_per_dim, const Reconstruction& reconstruction) {
  NodeHashMap<image_t, ImageTiles> image_tiles;
  image_tiles.reserve(reconstruction.NumImages());
  for (const auto& [image_id, image] : reconstruction.Images()) {
    const Camera& camera = reconstruction.Camera(image.CameraId());
    const point2D_t num_points2D = image.NumPoints2D();
    std::vector<int> tile_idxs(num_points2D);
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      const Point2D& point2D = image.Point2D(point2D_idx);
      const int tile_idx_x =
          std::clamp<int>(num_tiles_per_dim * point2D.xy(0) / camera.width,
                          0,
                          num_tiles_per_dim - 1);
      const int tile_idx_y =
          std::clamp<int>(num_tiles_per_dim * point2D.xy(1) / camera.height,
                          0,
                          num_tiles_per_dim - 1);
      tile_idxs[point2D_idx] = tile_idx_x * num_tiles_per_dim + tile_idx_y;
    }
    image_tiles[image_id].point2D_tile_idxs = std::move(tile_idxs);
  }
  return image_tiles;
}

double ComputeCoverageGain(const Point3D& point3D,
                           const NodeHashMap<image_t, ImageTiles>& image_tiles,
                           const std::vector<double>& coverage_gains) {
  double gain = 0;
  for (const auto& track_el : point3D.track.Elements()) {
    const auto& tiles = image_tiles.at(track_el.image_id);
    const int tile_idx = tiles.point2D_tile_idxs.at(track_el.point2D_idx);
    const int n = tiles.num_selected_points3D[tile_idx];
    gain += coverage_gains[n];
  }
  return gain;
}

}  // namespace

std::vector<point3D_t> FindRedundantPoints3D(
    double min_coverage_gain, const Reconstruction& reconstruction) {
  const size_t num_init_points3D = reconstruction.NumPoints3D();
  NodeHashMap<image_t, ImageTiles> image_tiles =
      ComputeImageTiles(kNumImageTilesPerDim, reconstruction);
  // All tiles with the same number of selected points have the same gain.
  // Extend this table only when a tile reaches a new count.
  std::vector<double> coverage_gains = {1. - 1. / std::sqrt(2.)};

  struct Point3DInfo {
    point3D_t point3D_id;
    const Point3D* point3D;
    double gain;
  };

  const auto has_left_smaller_gain = [](const Point3DInfo& left,
                                        const Point3DInfo& right) {
    return std::tie(left.gain, left.point3D_id) <
           std::tie(right.gain, right.point3D_id);
  };

  std::priority_queue<Point3DInfo,
                      std::vector<Point3DInfo>,
                      decltype(has_left_smaller_gain)>
      priority_queue(has_left_smaller_gain);
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    priority_queue.push(
        {point3D_id,
         &point3D,
         ComputeCoverageGain(point3D, image_tiles, coverage_gains)});
  }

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
    const double updated_gain =
        ComputeCoverageGain(*point3D_info.point3D, image_tiles, coverage_gains);
    if (updated_gain < point3D_info.gain) {
      point3D_info.gain = updated_gain;
      priority_queue.push(point3D_info);
      continue;
    }

    for (const auto& track_el : point3D_info.point3D->track.Elements()) {
      auto& tiles = image_tiles.at(track_el.image_id);
      const int tile_idx = tiles.point2D_tile_idxs.at(track_el.point2D_idx);
      const int n = ++tiles.num_selected_points3D.at(tile_idx);
      if (static_cast<size_t>(n) == coverage_gains.size()) {
        coverage_gains.push_back(1. / std::sqrt(static_cast<double>(1 + n)) -
                                 1. / std::sqrt(static_cast<double>(2 + n)));
      }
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
