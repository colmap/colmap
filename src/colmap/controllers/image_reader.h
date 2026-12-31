// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/scene/database.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/enum_utils.h"
#include "colmap/util/hash_containers.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace colmap {
namespace internal {

struct CameraGroupKey {
  std::string folder;
  size_t width = 0;
  size_t height = 0;
  Bitmap::ExifCameraInfo exif;

  bool operator==(const CameraGroupKey& other) const;
};

struct CameraGroupKeyHash {
  size_t operator()(const CameraGroupKey& key) const;
};

}  // namespace internal

// Defines how cameras are shared across images during reading:
// - AUTO: Share cameras only when images have full EXIF metadata (Make, Model,
//   FocalLength) and identical dimensions; otherwise create a camera per image.
// - SINGLE: Use one camera for all images (requires identical dimensions).
// - PER_FOLDER: Use one camera per sub-folder (requires identical dimensions
//   within each sub-folder).
// - PER_IMAGE: Create a separate camera for each image.
// - PER_RESOLUTION: Share cameras for images with identical dimensions and
//   matching EXIF camera tags (Make, Model, FocalLength); EXIF-less images are
//   grouped by resolution and never merged with EXIF-tagged images.
// - PER_FOLDER_AND_RESOLUTION: Same as PER_RESOLUTION, additionally splitting
//   cameras per sub-folder.
MAKE_ENUM_CLASS_OVERLOAD_STREAM(CameraMode,
                                0,
                                AUTO,
                                SINGLE,
                                PER_FOLDER,
                                PER_IMAGE,
                                PER_RESOLUTION,
                                PER_FOLDER_AND_RESOLUTION);

struct ImageReaderOptions {
  // Root path to folder which contains the images.
  std::filesystem::path image_path;

  // Optional root path to folder which contains image masks. For a given image,
  // the corresponding mask must have the same sub-path below this root as the
  // image has below image_path. The filename must be equal, aside from the
  // added extension .png. For example, for an image image_path/abc/012.jpg, the
  // mask would be mask_path/abc/012.jpg.png. No features will be extracted in
  // regions where the mask image is black (pixel intensity value 0 in
  // grayscale).
  std::filesystem::path mask_path;

  // Optional path to an image file specifying a mask for all images. No
  // features will be extracted in regions where the mask is black (pixel
  // intensity value 0 in grayscale).
  std::filesystem::path camera_mask_path;

  // Optional list of images to read. The list must contain the relative path
  // of the images with respect to the image_path.
  std::vector<std::string> image_names;
  // Name of the camera model.
  std::string camera_model = "SIMPLE_RADIAL";

  // Manual specification of camera parameters. If empty, camera parameters
  // will be extracted from EXIF, i.e. principal point and focal length.
  std::string camera_params;

  // How cameras are shared across images.
  CameraMode camera_mode = CameraMode::AUTO;

  // Whether to explicitly use an existing camera for all images. Note that in
  // this case the specified camera model and parameters are ignored.
  int existing_camera_id = kInvalidCameraId;

  // If camera parameters are not specified manually and the image does not
  // have focal length EXIF information, the focal length is set to the
  // value `default_focal_length_factor * max(width, height)`.
  double default_focal_length_factor = 1.2;

  // Whether to read images as grayscale or RGB.
  bool as_rgb = false;

  bool Check() const;
};

// Recursively iterate over the images in a directory. Skips an image if it
// already exists in the database. Extracts the camera intrinsics from EXIF and
// writes the camera information to the database.
class ImageReader {
 public:
  enum class Status {
    FAILURE,
    SUCCESS,
    IMAGE_EXISTS,
    BITMAP_ERROR,
    MASK_ERROR,
    CAMERA_SINGLE_DIM_ERROR,
    CAMERA_EXIST_DIM_ERROR,
    CAMERA_PARAM_ERROR
  };

  ImageReader(const ImageReaderOptions& options, Database* database);

  // If max_image_size > 0, decodes pixels using Bitmap::ReadScaled() while
  // still deriving camera dimensions, EXIF focal length, and pose priors from
  // the original full-resolution image header.
  Status Next(Rig* rig,
              Camera* camera,
              Image* image,
              PosePrior* pose_prior,
              Bitmap* bitmap,
              Bitmap* mask,
              int max_image_size = -1);
  size_t NextIndex() const;
  size_t NumImages() const;

  static std::string StatusToString(Status status);

 private:
  bool HasExistingCamera() const;
  std::optional<internal::CameraGroupKey> ComputeCameraGroupKey(
      const std::string& image_folder, const Bitmap* bitmap) const;
  Camera CreateCameraFromBitmap(const Bitmap& bitmap) const;

  // Image reader options.
  ImageReaderOptions options_;
  Database* database_;
  // Index of previously processed image.
  size_t image_index_;
  // Mapping from camera grouping key to database camera ID.
  FlatHashMap<internal::CameraGroupKey, camera_t, internal::CameraGroupKeyHash>
      camera_group_to_id_;
};

}  // namespace colmap
