// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/image_reader.h"

#include "colmap/sensor/models.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"

#include <algorithm>
#include <tuple>
#include <utility>

namespace colmap {
namespace {

Rig ReadOrCreateRigForCamera(Database* database, const Camera& camera) {
  if (std::optional<Rig> rig = database->ReadRigWithSensor(camera.SensorId());
      rig.has_value()) {
    return std::move(*rig);
  }
  // For backwards compatibility with old databases without rigs, create a
  // trivial single-sensor rig. Grouping of different cameras into the same rig
  // is expected to be done with the "rig_configurator" after feature
  // extraction.
  Rig rig;
  rig.AddRefSensor(camera.SensorId());
  rig.SetRigId(database->WriteRig(rig));
  return rig;
}

}  // namespace

bool ImageReaderOptions::Check() const {
  CHECK_OPTION_GT(default_focal_length_factor, 0.0);
  CHECK_OPTION(ExistsCameraModelWithName(camera_model));
  CHECK_OPTION(static_cast<camera_t>(existing_camera_id) == kInvalidCameraId ||
               camera_mode == CameraMode::AUTO ||
               camera_mode == CameraMode::SINGLE);
  const CameraModelId model_id = CameraModelNameToId(camera_model);
  if (!camera_params.empty()) {
    CHECK_OPTION(
        CameraModelVerifyParams(model_id, CSVToVector<double>(camera_params)));
  }
  return true;
}

ImageReader::ImageReader(const ImageReaderOptions& options, Database* database)
    : options_(options), database_(database), image_index_(0) {
  THROW_CHECK(options_.Check());

  // Get a list of all files in the image path, sorted by image name.
  if (options_.image_names.empty()) {
    auto image_paths = GetRecursiveFileList(options_.image_path);
    std::sort(image_paths.begin(), image_paths.end());
    options_.image_names.reserve(image_paths.size());
    for (const auto& image_path : image_paths) {
      options_.image_names.push_back(
          GetNormalizedRelativePath(image_path, options_.image_path));
    }
  } else {
    if (!std::is_sorted(options_.image_names.begin(),
                        options_.image_names.end())) {
      std::sort(options_.image_names.begin(), options_.image_names.end());
    }
    options_.image_names.erase(
        std::unique(options_.image_names.begin(), options_.image_names.end()),
        options_.image_names.end());
  }

  if (HasExistingCamera()) {
    THROW_CHECK(database->ExistsCamera(options_.existing_camera_id));
    const Camera existing_camera =
        database->ReadCamera(options_.existing_camera_id);
    ReadOrCreateRigForCamera(database_, existing_camera);
    camera_group_to_id_.emplace(internal::CameraGroupKey{},
                                existing_camera.camera_id);
  }
}

namespace internal {

bool CameraGroupKey::operator==(const CameraGroupKey& other) const {
  return folder == other.folder && width == other.width &&
         height == other.height && exif == other.exif;
}

size_t CameraGroupKeyHash::operator()(const CameraGroupKey& key) const {
  size_t seed = std::hash<std::string>{}(key.folder);
  seed = HashCombine(seed, std::hash<size_t>{}(key.width));
  seed = HashCombine(seed, std::hash<size_t>{}(key.height));
  seed =
      HashCombine(seed, std::hash<std::optional<std::string>>{}(key.exif.make));
  seed = HashCombine(seed,
                     std::hash<std::optional<std::string>>{}(key.exif.model));
  seed = HashCombine(
      seed, std::hash<std::optional<float>>{}(key.exif.focal_length_in_35mm));
  seed = HashCombine(seed,
                     std::hash<std::optional<float>>{}(key.exif.focal_length));
  return seed;
}

}  // namespace internal

bool ImageReader::HasExistingCamera() const {
  return static_cast<camera_t>(options_.existing_camera_id) != kInvalidCameraId;
}

std::optional<internal::CameraGroupKey> ImageReader::ComputeCameraGroupKey(
    const std::string& image_folder,
    const int width,
    const int height,
    const Bitmap::ExifCameraInfo* exif_camera_info) const {
  if (HasExistingCamera()) {
    return internal::CameraGroupKey{};
  }
  switch (options_.camera_mode) {
    case CameraMode::SINGLE:
      return internal::CameraGroupKey{};
    case CameraMode::PER_FOLDER: {
      internal::CameraGroupKey key;
      key.folder = image_folder;
      return key;
    }
    case CameraMode::PER_RESOLUTION:
    case CameraMode::PER_FOLDER_AND_RESOLUTION:
    case CameraMode::AUTO: {
      THROW_CHECK_NOTNULL(exif_camera_info);
      Bitmap::ExifCameraInfo exif = *exif_camera_info;
      if (options_.camera_mode == CameraMode::AUTO &&
          (!exif.make.has_value() || !exif.model.has_value() ||
           (!exif.focal_length_in_35mm.has_value() &&
            !exif.focal_length.has_value()))) {
        return std::nullopt;
      }
      // Match Bitmap::ExifCameraModel() / ExifFocalLength() precedence when
      // both focal tags exist.
      if (exif.focal_length_in_35mm.has_value()) {
        exif.focal_length.reset();
      }
      internal::CameraGroupKey key;
      if (options_.camera_mode == CameraMode::PER_FOLDER_AND_RESOLUTION) {
        key.folder = image_folder;
      }
      key.width = static_cast<size_t>(width);
      key.height = static_cast<size_t>(height);
      key.exif = std::move(exif);
      return key;
    }
    case CameraMode::PER_IMAGE:
      return std::nullopt;
  }
  return std::nullopt;
}

Camera ImageReader::CreateCameraFromMetadata(
    const int width,
    const int height,
    const std::optional<double>& exif_focal_length) const {
  const CameraModelId model_id = CameraModelNameToId(options_.camera_model);
  if (!options_.camera_params.empty()) {
    Camera camera;
    camera.model_id = model_id;
    camera.width = static_cast<size_t>(width);
    camera.height = static_cast<size_t>(height);
    THROW_CHECK(camera.SetParamsFromString(options_.camera_params));
    camera.source = CameraSource::USER;
    return camera;
  }

  const double focal_length = exif_focal_length.value_or(
      options_.default_focal_length_factor * std::max(width, height));
  return Camera::CreateFromModelId(
      kInvalidCameraId,
      model_id,
      focal_length,
      width,
      height,
      exif_focal_length.has_value() ? CameraSource::EXIF : CameraSource::GUESS);
}

bool ImageReader::NeedsBitmapForGroupKey() const {
  return !HasExistingCamera() &&
         (options_.camera_mode == CameraMode::AUTO ||
          options_.camera_mode == CameraMode::PER_RESOLUTION ||
          options_.camera_mode == CameraMode::PER_FOLDER_AND_RESOLUTION);
}

bool ImageReader::HasExistingFeatures(const std::string& image_name) const {
  DatabaseTransaction database_transaction(database_);
  const std::optional<Image> existing =
      database_->ReadImageWithName(image_name);
  return existing.has_value() &&
         database_->ExistsKeypoints(existing->ImageId()) &&
         database_->ExistsDescriptors(existing->ImageId());
}

ImageReader::RawImage ImageReader::ReadFullImage(const size_t image_index,
                                                 const int max_image_size,
                                                 const bool read_mask) const {
  RawImage raw;
  raw.image_index = image_index;
  raw.max_image_size = max_image_size;
  raw.skip_pixels = false;

  const std::string& image_name = options_.image_names.at(image_index);
  const std::filesystem::path image_path = options_.image_path / image_name;

  auto bitmap = std::make_unique<Bitmap>();
  if (!bitmap->Read(image_path, /*as_rgb=*/options_.as_rgb)) {
    return raw;
  }

  raw.bitmap_ok = true;
  raw.orig_width = bitmap->Width();
  raw.orig_height = bitmap->Height();
  raw.exif_camera_info = bitmap->GetExifCameraInfo();
  raw.exif_focal_length = bitmap->ExifFocalLength();
  raw.exif_latitude = bitmap->ExifLatitude();
  raw.exif_longitude = bitmap->ExifLongitude();
  raw.exif_altitude = bitmap->ExifAltitude();
  raw.exif_orientation = bitmap->ExifOrientation();

  if (max_image_size > 0) {
    bitmap->Thumbnail(max_image_size);
  }
  raw.bitmap = std::move(bitmap);

  if (read_mask && !options_.mask_path.empty()) {
    auto mask_path = options_.mask_path / (image_name + ".png");
    if (!ExistsFile(mask_path)) {
      bool exists_mask = false;
      // Try replacing extension with .png
      const size_t last_dot = image_name.find_last_of('.');
      if (last_dot != std::string::npos) {
        auto alt_mask_path =
            options_.mask_path / (image_name.substr(0, last_dot) + ".png");
        if (ExistsFile(alt_mask_path)) {
          mask_path = std::move(alt_mask_path);
          exists_mask = true;
        }
      }
      if (!exists_mask) {
        raw.mask_error = "Mask at " + mask_path.string() + " does not exist.";
        return raw;
      }
    }
    auto mask = std::make_unique<Bitmap>();
    if (!mask->Read(mask_path, /*as_rgb=*/false)) {
      raw.mask_error =
          "Failed to read invalid mask file at: " + mask_path.string();
      return raw;
    }
    raw.mask = std::move(mask);
  }

  return raw;
}

ImageReader::RawImage ImageReader::Read(const size_t image_index,
                                        const int max_image_size,
                                        const bool read_mask) const {
  THROW_CHECK_LT(image_index, options_.image_names.size());
  const std::string& image_name = options_.image_names.at(image_index);

  if (HasExistingFeatures(image_name)) {
    RawImage raw;
    raw.image_index = image_index;
    raw.max_image_size = max_image_size;
    raw.skip_pixels = true;
    if (NeedsBitmapForGroupKey()) {
      Bitmap header_bitmap;
      if (header_bitmap.ReadMetaData(options_.image_path / image_name)) {
        raw.bitmap_ok = true;
        raw.orig_width = header_bitmap.Width();
        raw.orig_height = header_bitmap.Height();
        raw.exif_camera_info = header_bitmap.GetExifCameraInfo();
      }
    }
    return raw;
  }

  return ReadFullImage(image_index, max_image_size, read_mask);
}

ImageReader::Status ImageReader::ProcessNext(RawImage raw_image,
                                             Rig* rig,
                                             Camera* camera,
                                             Image* image,
                                             PosePrior* pose_prior,
                                             Bitmap* bitmap,
                                             Bitmap* mask) {
  THROW_CHECK_NOTNULL(rig);
  THROW_CHECK_NOTNULL(camera);
  THROW_CHECK_NOTNULL(image);
  THROW_CHECK_NOTNULL(pose_prior);
  THROW_CHECK_NOTNULL(bitmap);
  THROW_CHECK_LT(image_index_, options_.image_names.size());
  THROW_CHECK_EQ(raw_image.image_index, image_index_);

  const size_t current_index = image_index_;
  const std::string& image_name = options_.image_names.at(current_index);
  image_index_ += 1;

  const std::string image_folder = GetParentDir(image_name).string();
  const bool has_existing_camera = HasExistingCamera();
  const bool needs_bitmap_for_group_key = NeedsBitmapForGroupKey();

  std::optional<DatabaseTransaction> database_transaction(std::in_place,
                                                          database_);

  //////////////////////////////////////////////////////////////////////////////
  // Set the image name.
  //////////////////////////////////////////////////////////////////////////////

  image->SetName(image_name);

  //////////////////////////////////////////////////////////////////////////////
  // Check if image already read.
  //////////////////////////////////////////////////////////////////////////////

  auto query_existing = [&]() -> std::pair<std::optional<Image>, bool> {
    std::optional<Image> existing = database_->ReadImageWithName(image->Name());
    const bool has_features = existing.has_value() &&
                              database_->ExistsKeypoints(existing->ImageId()) &&
                              database_->ExistsDescriptors(existing->ImageId());
    return {std::move(existing), has_features};
  };

  auto [existing_image, has_existing_features] = query_existing();

  // If Read() skipped pixel decoding expecting an existing DB entry whose
  // features have since been removed, fall back to a full read outside the DB
  // transaction and re-query.
  if (raw_image.skip_pixels && !has_existing_features) {
    database_transaction.reset();
    raw_image = ReadFullImage(
        current_index, raw_image.max_image_size, /*read_mask=*/mask != nullptr);
    database_transaction.emplace(database_);
    std::tie(existing_image, has_existing_features) = query_existing();
  }

  const bool exists_image = existing_image.has_value();

  if (exists_image) {
    *image = *existing_image;
    if (has_existing_features) {
      std::optional<internal::CameraGroupKey> group_key;
      if (needs_bitmap_for_group_key) {
        if (raw_image.bitmap_ok) {
          group_key = ComputeCameraGroupKey(image_folder,
                                            raw_image.orig_width,
                                            raw_image.orig_height,
                                            &raw_image.exif_camera_info);
        }
      } else {
        group_key = ComputeCameraGroupKey(
            image_folder, 0, 0, /*exif_camera_info=*/nullptr);
      }
      if (group_key.has_value()) {
        camera_group_to_id_.try_emplace(*group_key, image->CameraId());
      }
      return Status::IMAGE_EXISTS;
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Validate read image and mask.
  //////////////////////////////////////////////////////////////////////////////

  if (!raw_image.bitmap_ok || raw_image.bitmap == nullptr) {
    return Status::BITMAP_ERROR;
  }

  if (mask && !options_.mask_path.empty()) {
    if (raw_image.mask == nullptr) {
      if (!raw_image.mask_error.empty()) {
        LOG(ERROR) << raw_image.mask_error;
      }
      return Status::MASK_ERROR;
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Check for well-formed data and assign camera/rig.
  //////////////////////////////////////////////////////////////////////////////

  const size_t orig_width = static_cast<size_t>(raw_image.orig_width);
  const size_t orig_height = static_cast<size_t>(raw_image.orig_height);

  if (exists_image) {
    Camera current_camera = database_->ReadCamera(image->CameraId());

    if (orig_width != current_camera.width ||
        orig_height != current_camera.height) {
      return Status::CAMERA_EXIST_DIM_ERROR;
    }

    if (const std::optional<internal::CameraGroupKey> group_key =
            ComputeCameraGroupKey(image_folder,
                                  raw_image.orig_width,
                                  raw_image.orig_height,
                                  &raw_image.exif_camera_info);
        group_key.has_value()) {
      const auto [it, inserted] =
          camera_group_to_id_.try_emplace(*group_key, current_camera.camera_id);
      if (!inserted && it->second != current_camera.camera_id &&
          !has_existing_camera &&
          (options_.camera_mode == CameraMode::SINGLE ||
           options_.camera_mode == CameraMode::PER_FOLDER)) {
        const Camera group_camera = database_->ReadCamera(it->second);
        if (current_camera.width != group_camera.width ||
            current_camera.height != group_camera.height) {
          return Status::CAMERA_SINGLE_DIM_ERROR;
        }
      }
    }

    *bitmap = std::move(*raw_image.bitmap);
    if (mask && raw_image.mask != nullptr) {
      *mask = std::move(*raw_image.mask);
    }
    *camera = std::move(current_camera);
    *rig = ReadOrCreateRigForCamera(database_, *camera);
    return Status::SUCCESS;
  }

  Camera assigned_camera;
  Rig assigned_rig;

  const std::optional<internal::CameraGroupKey> group_key =
      ComputeCameraGroupKey(image_folder,
                            raw_image.orig_width,
                            raw_image.orig_height,
                            &raw_image.exif_camera_info);
  const auto it = group_key.has_value() ? camera_group_to_id_.find(*group_key)
                                        : camera_group_to_id_.end();
  if (it != camera_group_to_id_.end()) {
    assigned_camera = database_->ReadCamera(it->second);
    if (assigned_camera.width != orig_width ||
        assigned_camera.height != orig_height) {
      return needs_bitmap_for_group_key ? Status::CAMERA_EXIST_DIM_ERROR
                                        : Status::CAMERA_SINGLE_DIM_ERROR;
    }
    assigned_rig = ReadOrCreateRigForCamera(database_, assigned_camera);
  } else {
    assigned_camera = CreateCameraFromMetadata(raw_image.orig_width,
                                               raw_image.orig_height,
                                               raw_image.exif_focal_length);
    if (!assigned_camera.VerifyParams()) {
      return Status::CAMERA_PARAM_ERROR;
    }
    assigned_camera.camera_id = database_->WriteCamera(assigned_camera);
    assigned_rig = ReadOrCreateRigForCamera(database_, assigned_camera);
    if (group_key.has_value()) {
      camera_group_to_id_.emplace(*group_key, assigned_camera.camera_id);
    }
  }

  image->SetCameraId(assigned_camera.camera_id);

  //////////////////////////////////////////////////////////////////////////////
  // Extract GPS data.
  //////////////////////////////////////////////////////////////////////////////

  if (raw_image.exif_latitude.has_value() &&
      raw_image.exif_longitude.has_value() &&
      raw_image.exif_altitude.has_value()) {
    pose_prior->position = Eigen::Vector3d(*raw_image.exif_latitude,
                                           *raw_image.exif_longitude,
                                           *raw_image.exif_altitude);
    pose_prior->coordinate_system = PosePrior::CoordinateSystem::WGS84;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Extract Gravity from Orientation.
  //////////////////////////////////////////////////////////////////////////////

  if (raw_image.exif_orientation.has_value()) {
    const auto gravity =
        GravityFromExifOrientation(*raw_image.exif_orientation);
    if (gravity.has_value()) {
      pose_prior->gravity = gravity.value();
    }
  }

  *bitmap = std::move(*raw_image.bitmap);
  if (mask && raw_image.mask != nullptr) {
    *mask = std::move(*raw_image.mask);
  }
  *camera = std::move(assigned_camera);
  *rig = std::move(assigned_rig);

  return Status::SUCCESS;
}

size_t ImageReader::NextIndex() const { return image_index_; }

size_t ImageReader::NumImages() const { return options_.image_names.size(); }

std::string ImageReader::StatusToString(const ImageReader::Status status) {
  switch (status) {
    case ImageReader::Status::SUCCESS:
      return "SUCCESS";
    case ImageReader::Status::FAILURE:
      return "FAILURE: Failed to process the image.";
    case ImageReader::Status::IMAGE_EXISTS:
      return "IMAGE_EXISTS: Features for image were already extracted.";
    case ImageReader::Status::BITMAP_ERROR:
      return "BITMAP_ERROR: Failed to read the image file format.";
    case ImageReader::Status::MASK_ERROR:
      return "MASK_ERROR: Failed to read the mask file.";
    case ImageReader::Status::CAMERA_SINGLE_DIM_ERROR:
      return "CAMERA_SINGLE_DIM_ERROR: Single camera specified, but images "
             "have different dimensions.";
    case ImageReader::Status::CAMERA_EXIST_DIM_ERROR:
      return "CAMERA_EXIST_DIM_ERROR: Image previously processed, but current "
             "image has different dimensions.";
    case ImageReader::Status::CAMERA_PARAM_ERROR:
      return "CAMERA_PARAM_ERROR: Camera has invalid parameters.";
    default:
      return "Unknown";
  }
}

}  // namespace colmap
