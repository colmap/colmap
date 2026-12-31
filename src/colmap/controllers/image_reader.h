// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/scene/database.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/enum_utils.h"
#include "colmap/util/hash_containers.h"

#include <filesystem>
#include <memory>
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

  enum class DecodeMode {
    kSkip,
    kMetadataOnly,
    kFull,
  };

  struct DecodedImage {
    std::string image_name;
    DecodeMode mode = DecodeMode::kFull;
    int max_image_size = -1;
    bool bitmap_ok = false;
    bool mask_ok = true;
    std::string mask_error;
    int orig_width = 0;
    int orig_height = 0;
    Bitmap::ExifCameraInfo exif_camera_info;
    std::optional<double> exif_focal_length;
    std::optional<double> exif_latitude;
    std::optional<double> exif_longitude;
    std::optional<double> exif_altitude;
    std::optional<int> exif_orientation;
    std::unique_ptr<Bitmap> bitmap;
    std::unique_ptr<Bitmap> mask;
  };

  ImageReader(const ImageReaderOptions& options, Database* database);

  // Thread-safe helper that decodes an image (and optional per-image mask)
  // without touching the database. When `max_image_size > 0`, full-resolution
  // dimensions and EXIF metadata are captured before downscaling the bitmap via
  // Bitmap::Thumbnail(max_image_size).
  static DecodedImage DecodeImage(const ImageReaderOptions& options,
                                  const std::string& image_name,
                                  DecodeMode mode = DecodeMode::kFull,
                                  int max_image_size = -1,
                                  bool read_mask = true);

  // Decides what decoding work is needed for `image_name` based on current
  // database contents and camera grouping mode.
  DecodeMode PlanDecode(const std::string& image_name) const;

  Status Next(Rig* rig,
              Camera* camera,
              Image* image,
              PosePrior* pose_prior,
              Bitmap* bitmap,
              Bitmap* mask);

  // Advances the reader using a pre-decoded image produced by DecodeImage().
  // Must be called in the exact order of ImageNames(). All output pointers
  // except `mask` must be non-null; if `mask` is non-null and `mask_path` is
  // configured, `decoded` must have been produced with `read_mask = true`.
  Status NextFromDecoded(DecodedImage decoded,
                         Rig* rig,
                         Camera* camera,
                         Image* image,
                         PosePrior* pose_prior,
                         Bitmap* bitmap,
                         Bitmap* mask);

  const ImageReaderOptions& Options() const;
  const std::vector<std::string>& ImageNames() const;

  size_t NextIndex() const;
  size_t NumImages() const;

  static std::string StatusToString(Status status);

 private:
  bool HasExistingCamera() const;
  bool NeedsBitmapForGroupKey() const;
  std::optional<internal::CameraGroupKey> ComputeCameraGroupKey(
      const std::string& image_folder,
      int width,
      int height,
      const Bitmap::ExifCameraInfo* exif_camera_info) const;
  Camera CreateCameraFromMetadata(
      int width,
      int height,
      const std::optional<double>& exif_focal_length) const;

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
