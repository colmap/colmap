// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/model.h"

#include "colmap/geometry/pose.h"
#include "colmap/geometry/triangulation.h"
#include "colmap/math/math.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/string.h"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace colmap {
namespace mvs {

void Model::Read(const std::filesystem::path& path, const std::string& format) {
  auto format_lower_case = format;
  StringToLower(&format_lower_case);
  if (format_lower_case == "colmap") {
    ReadFromCOLMAP(path);
  } else if (format_lower_case == "pmvs") {
    ReadFromPMVS(path);
  } else {
    LOG(FATAL_THROW) << "Invalid input format";
  }
}

void Model::ReadFromCOLMAP(const std::filesystem::path& path,
                           const std::filesystem::path& sparse_path,
                           const std::filesystem::path& images_path) {
  Reconstruction reconstruction;
  reconstruction.Read(path / sparse_path);

  Clear();
  images.reserve(reconstruction.NumRegImages());
  NodeHashMap<image_t, size_t> image_id_to_idx;
  size_t image_idx = 0;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    const auto& camera = *image.CameraPtr();

    const auto image_path = path / images_path / image.Name();
    const Eigen::Matrix<float, 3, 3, Eigen::RowMajor> K =

        camera.CalibrationMatrix().cast<float>();
    const Eigen::Matrix<float, 3, 3, Eigen::RowMajor> R =
        image.CamFromWorld().rotation().toRotationMatrix().cast<float>();
    const Eigen::Vector3f T = image.CamFromWorld().translation().cast<float>();

    images.emplace_back(
        image_path, camera.width, camera.height, K.data(), R.data(), T.data());
    image_id_to_idx.emplace(image_id, image_idx);
    image_names_.push_back(image.Name());
    image_name_to_idx_.emplace(image.Name(), image_idx);
    ++image_idx;
  }

  points.reserve(reconstruction.NumPoints3D());
  for (const auto& [_, point3D] : reconstruction.Points3D()) {
    Point point;
    point.x = point3D.xyz(0);
    point.y = point3D.xyz(1);
    point.z = point3D.xyz(2);
    point.track.reserve(point3D.track.Length());
    for (const auto& track_el : point3D.track.Elements()) {
      point.track.push_back(image_id_to_idx.at(track_el.image_id));
    }
    points.push_back(point);
  }
}

void Model::ReadFromPMVS(const std::filesystem::path& path) {
  if (ReadFromBundlerPMVS(path) || ReadFromRawPMVS(path)) {
    return;
  } else {
    LOG(FATAL_THROW) << "Invalid PMVS format";
  }
}

int Model::GetImageIdx(const std::string& name) const {
  THROW_CHECK_GT(image_name_to_idx_.count(name), 0)
      << "Image with name `" << name << "` does not exist";
  return image_name_to_idx_.at(name);
}

const std::string& Model::GetImageName(const int image_idx) const {
  THROW_CHECK_GE(image_idx, 0);
  THROW_CHECK_LT(image_idx, image_names_.size());
  return image_names_.at(image_idx);
}

std::vector<std::vector<int>> Model::GetMaxOverlappingImages(
    const size_t num_images, const double min_triangulation_angle) const {
  std::vector<std::vector<int>> overlapping_images(images.size());

  const float min_triangulation_angle_rad = DegToRad(min_triangulation_angle);

  const auto shared_num_points = ComputeSharedPoints();

  // Finite float coordinates and computed centers produce finite,
  // nonnegative double-precision angles, so zero cannot reject any pair.
  const bool skip_triangulation_angles =
      min_triangulation_angle_rad == 0.0f &&
      std::all_of(points.begin(),
                  points.end(),
                  [](const Point& point) {
                    return std::isfinite(point.x) && std::isfinite(point.y) &&
                           std::isfinite(point.z);
                  }) &&
      std::all_of(images.begin(), images.end(), [](const Image& image) {
        Eigen::Vector3f center;
        ComputeProjectionCenter(image.GetR(), image.GetT(), center.data());
        return center.allFinite();
      });

  const float kTriangulationAnglePercentile = 75;
  const auto triangulation_angles =
      skip_triangulation_angles
          ? std::vector<std::map<int, float>>()
          : ComputeTriangulationAngles(kTriangulationAnglePercentile);

  for (size_t image_idx = 0; image_idx < images.size(); ++image_idx) {
    const auto& shared_images = shared_num_points.at(image_idx);

    std::vector<std::pair<int, int>> ordered_images;
    ordered_images.reserve(shared_images.size());
    for (const auto& [other_image_idx, count] : shared_images) {
      if (skip_triangulation_angles ||
          triangulation_angles.at(image_idx).at(other_image_idx) >=
              min_triangulation_angle_rad) {
        ordered_images.emplace_back(other_image_idx, count);
      }
    }

    const size_t eff_num_images = std::min(ordered_images.size(), num_images);
    if (eff_num_images < shared_images.size()) {
      std::partial_sort(ordered_images.begin(),
                        ordered_images.begin() + eff_num_images,
                        ordered_images.end(),
                        [](const std::pair<int, int> image1,
                           const std::pair<int, int> image2) {
                          return image1.second > image2.second;
                        });
    } else {
      std::sort(ordered_images.begin(),
                ordered_images.end(),
                [](const std::pair<int, int> image1,
                   const std::pair<int, int> image2) {
                  return image1.second > image2.second;
                });
    }

    overlapping_images[image_idx].reserve(eff_num_images);
    for (size_t i = 0; i < eff_num_images; ++i) {
      overlapping_images[image_idx].push_back(ordered_images[i].first);
    }
  }

  return overlapping_images;
}

const std::vector<std::vector<int>>& Model::GetMaxOverlappingImagesFromPMVS()
    const {
  return pmvs_vis_dat_;
}

std::vector<std::pair<float, float>> Model::ComputeDepthRanges() const {
  std::vector<std::vector<float>> depths(images.size());
  for (const auto& point : points) {
    const Eigen::Vector3f X(point.x, point.y, point.z);
    for (const auto& image_idx : point.track) {
      const auto& image = images.at(image_idx);
      const float depth =
          Eigen::Map<const Eigen::Vector3f>(&image.GetR()[6]).dot(X) +
          image.GetT()[2];
      if (depth > 0) {
        depths[image_idx].push_back(depth);
      }
    }
  }

  std::vector<std::pair<float, float>> depth_ranges(depths.size());
  for (size_t image_idx = 0; image_idx < depth_ranges.size(); ++image_idx) {
    auto& depth_range = depth_ranges[image_idx];

    auto& image_depths = depths[image_idx];

    if (image_depths.empty()) {
      depth_range.first = -1.0f;
      depth_range.second = -1.0f;
      continue;
    }

    std::sort(image_depths.begin(), image_depths.end());

    constexpr float kMinPercentile = 0.01f;
    constexpr float kMaxPercentile = 0.99f;
    depth_range.first = image_depths[image_depths.size() * kMinPercentile];
    depth_range.second = image_depths[image_depths.size() * kMaxPercentile];

    constexpr float kStretchRatio = 0.25f;
    depth_range.first *= (1.0f - kStretchRatio);
    depth_range.second *= (1.0f + kStretchRatio);
  }

  return depth_ranges;
}

std::vector<std::map<int, int>> Model::ComputeSharedPoints() const {
  std::vector<FlatHashMap<int, int>> shared_point_counts(images.size());
  for (const auto& point : points) {
    for (size_t i = 0; i < point.track.size(); ++i) {
      const int image_idx1 = point.track[i];
      for (size_t j = 0; j < i; ++j) {
        const int image_idx2 = point.track[j];
        if (image_idx1 != image_idx2) {
          auto& counts1 = shared_point_counts.at(image_idx1);
          auto& counts2 = shared_point_counts.at(image_idx2);
          if (image_idx1 < image_idx2) {
            counts1[image_idx2] += 1;
          } else {
            counts2[image_idx1] += 1;
          }
        }
      }
    }
  }

  std::vector<std::map<int, int>> shared_points(images.size());
  for (size_t image_idx = 0; image_idx < shared_point_counts.size();
       ++image_idx) {
    for (const auto& [other_image_idx, count] :
         shared_point_counts[image_idx]) {
      shared_points[image_idx].emplace(other_image_idx, count);
      shared_points.at(other_image_idx)
          .emplace(static_cast<int>(image_idx), count);
    }
  }
  return shared_points;
}

std::vector<std::map<int, float>> Model::ComputeTriangulationAngles(
    const float percentile) const {
  std::vector<Eigen::Vector3d> proj_centers(images.size());
  for (size_t image_idx = 0; image_idx < images.size(); ++image_idx) {
    const auto& image = images[image_idx];
    Eigen::Vector3f C;
    ComputeProjectionCenter(image.GetR(), image.GetT(), C.data());
    proj_centers[image_idx] = C.cast<double>();
  }

  std::vector<FlatHashMap<int, std::vector<float>>> all_triangulation_angles(
      images.size());
  for (const auto& point : points) {
    for (size_t i = 0; i < point.track.size(); ++i) {
      const int image_idx1 = point.track[i];
      for (size_t j = 0; j < i; ++j) {
        const int image_idx2 = point.track[j];
        if (image_idx1 != image_idx2) {
          const float angle = CalculateTriangulationAngle(
              proj_centers.at(image_idx1),
              proj_centers.at(image_idx2),
              Eigen::Vector3d(point.x, point.y, point.z));
          // Both directed lists receive exactly this same sample. Retain one
          // ordered list per unordered pair without changing the calculation.
          const int first = std::min(image_idx1, image_idx2);
          const int second = std::max(image_idx1, image_idx2);
          all_triangulation_angles.at(first)[second].push_back(angle);
        }
      }
    }
  }

  std::vector<std::map<int, float>> triangulation_angles(images.size());
  for (size_t image_idx = 0; image_idx < all_triangulation_angles.size();
       ++image_idx) {
    auto& overlapping_images = all_triangulation_angles[image_idx];
    for (auto& [other_image_idx, angles] : overlapping_images) {
      const float angle = Percentile(angles, percentile);
      triangulation_angles[image_idx].emplace(other_image_idx, angle);
      triangulation_angles[other_image_idx].emplace(image_idx, angle);
    }
  }

  return triangulation_angles;
}

void Model::Clear() {
  images.clear();
  points.clear();
  image_names_.clear();
  image_name_to_idx_.clear();
  pmvs_vis_dat_.clear();
}

bool Model::ReadFromBundlerPMVS(const std::filesystem::path& path) {
  const auto bundle_file_path = path / "bundle.rd.out";

  if (!ExistsFile(bundle_file_path)) {
    return false;
  }

  std::ifstream file(bundle_file_path);
  THROW_CHECK_FILE_OPEN(file, bundle_file_path);
  SetFullPrecTextStream(file);

  // Header line.
  std::string header;
  std::getline(file, header);

  int num_images, num_points;
  THROW_CHECK(file >> num_images >> num_points);

  Clear();
  images.reserve(num_images);
  for (int image_idx = 0; image_idx < num_images; ++image_idx) {
    const std::string image_name = StringPrintf("%08d.jpg", image_idx);
    const auto image_path = path / "visualize" / image_name;

    float K[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};

    THROW_CHECK(file >> K[0]);
    K[4] = K[0];

    Bitmap bitmap;
    THROW_CHECK(bitmap.Read(image_path));
    K[2] = bitmap.Width() / 2.0f;
    K[5] = bitmap.Height() / 2.0f;

    float k1, k2;
    THROW_CHECK(file >> k1 >> k2);
    THROW_CHECK_EQ(k1, 0.0f);
    THROW_CHECK_EQ(k2, 0.0f);

    float R[9];
    for (size_t i = 0; i < 9; ++i) {
      THROW_CHECK(file >> R[i]);
    }
    for (size_t i = 3; i < 9; ++i) {
      R[i] = -R[i];
    }

    float T[3];
    THROW_CHECK(file >> T[0] >> T[1] >> T[2]);
    T[1] = -T[1];
    T[2] = -T[2];

    images.emplace_back(image_path, bitmap.Width(), bitmap.Height(), K, R, T);
    image_names_.push_back(image_name);
    image_name_to_idx_.emplace(image_name, image_idx);
  }

  points.resize(num_points);
  for (int point_id = 0; point_id < num_points; ++point_id) {
    auto& point = points[point_id];

    THROW_CHECK(file >> point.x >> point.y >> point.z);

    int color[3];
    THROW_CHECK(file >> color[0] >> color[1] >> color[2]);

    int track_len;
    THROW_CHECK(file >> track_len);
    point.track.resize(track_len);

    for (int i = 0; i < track_len; ++i) {
      int feature_idx;
      float imx, imy;
      THROW_CHECK(file >> point.track[i] >> feature_idx >> imx >> imy);
      THROW_CHECK_LT(point.track[i], images.size());
    }
  }

  return true;
}

bool Model::ReadFromRawPMVS(const std::filesystem::path& path) {
  const auto vis_dat_path = path / "vis.dat";
  if (!ExistsFile(vis_dat_path)) {
    return false;
  }

  Clear();
  for (int image_idx = 0;; ++image_idx) {
    const std::string image_name = StringPrintf("%08d.jpg", image_idx);
    const auto image_path = path / "visualize" / image_name;

    if (!ExistsFile(image_path)) {
      break;
    }

    Bitmap bitmap;
    THROW_CHECK(bitmap.Read(image_path));

    const auto proj_matrix_path =
        path / "txt" / StringPrintf("%08d.txt", image_idx);

    std::ifstream proj_matrix_file(proj_matrix_path);
    THROW_CHECK_FILE_OPEN(proj_matrix_file, proj_matrix_path);
    SetFullPrecTextStream(proj_matrix_file);

    std::string contour;
    THROW_CHECK(proj_matrix_file >> contour);
    THROW_CHECK_EQ(contour, "CONTOUR");

    Eigen::Matrix3x4d P;
    for (int i = 0; i < 3; ++i) {
      THROW_CHECK(proj_matrix_file >> P(i, 0) >> P(i, 1) >> P(i, 2) >> P(i, 3));
    }

    Eigen::Matrix3d K;
    Eigen::Matrix3d R;
    Eigen::Vector3d T;
    DecomposeProjectionMatrix(P, &K, &R, &T);

    // The COLMAP patch match algorithm requires that there is no skew.
    K(0, 1) = 0.0f;
    K(1, 0) = 0.0f;
    K(2, 0) = 0.0f;
    K(2, 1) = 0.0f;
    K(2, 2) = 1.0f;

    const Eigen::Matrix<float, 3, 3, Eigen::RowMajor> K_float = K.cast<float>();
    const Eigen::Matrix<float, 3, 3, Eigen::RowMajor> R_float = R.cast<float>();
    const Eigen::Vector3f T_float = T.cast<float>();

    images.emplace_back(image_path,
                        bitmap.Width(),
                        bitmap.Height(),
                        K_float.data(),
                        R_float.data(),
                        T_float.data());
    image_names_.push_back(image_name);
    image_name_to_idx_.emplace(image_name, image_idx);
  }

  std::ifstream vis_dat_file(vis_dat_path);
  THROW_CHECK_FILE_OPEN(vis_dat_file, vis_dat_path);
  SetFullPrecTextStream(vis_dat_file);

  std::string visdata;
  THROW_CHECK(vis_dat_file >> visdata);
  THROW_CHECK_EQ(visdata, "VISDATA");

  int num_images;
  THROW_CHECK(vis_dat_file >> num_images);
  THROW_CHECK_GE(num_images, 0);
  THROW_CHECK_EQ(num_images, images.size());

  pmvs_vis_dat_.resize(num_images);
  for (int i = 0; i < num_images; ++i) {
    int image_idx;
    THROW_CHECK(vis_dat_file >> image_idx);
    THROW_CHECK_GE(image_idx, 0);
    THROW_CHECK_LT(image_idx, num_images);

    int num_visible_images;
    THROW_CHECK(vis_dat_file >> num_visible_images);
    THROW_CHECK_GE(num_visible_images, 0);

    auto& visible_image_idxs = pmvs_vis_dat_[image_idx];
    visible_image_idxs.reserve(num_visible_images);

    for (int j = 0; j < num_visible_images; ++j) {
      int visible_image_idx;
      THROW_CHECK(vis_dat_file >> visible_image_idx);
      THROW_CHECK_GE(visible_image_idx, 0);
      THROW_CHECK_LT(visible_image_idx, num_images);
      if (visible_image_idx != image_idx) {
        visible_image_idxs.push_back(visible_image_idx);
      }
    }
  }

  return true;
}

}  // namespace mvs
}  // namespace colmap
