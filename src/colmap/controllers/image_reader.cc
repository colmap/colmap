// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/image_reader.h"

#include "colmap/sensor/models.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"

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
  CHECK_OPTION(!(single_camera && single_camera_per_resolution));
  CHECK_OPTION(!(single_camera_per_image && single_camera_per_resolution));
  CHECK_OPTION(
      !(static_cast<camera_t>(existing_camera_id) != kInvalidCameraId &&
        single_camera_per_resolution));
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
  }

  if (static_cast<camera_t>(options_.existing_camera_id) != kInvalidCameraId) {
    THROW_CHECK(database->ExistsCamera(options_.existing_camera_id));
    existing_camera_ = database->ReadCamera(options_.existing_camera_id);
    existing_rig_ = ReadOrCreateRigForCamera(database_, *existing_camera_);
  }
}

bool ImageReader::CameraGroupKey::operator==(
    const CameraGroupKey& other) const {
  return folder == other.folder && width == other.width &&
         height == other.height && exif == other.exif;
}

size_t ImageReader::CameraGroupKey::Hash::operator()(
    const CameraGroupKey& key) const {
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

ImageReader::GroupingMode ImageReader::GetGroupingMode() const {
  if (options_.single_camera_per_image) {
    return GroupingMode::PER_IMAGE;
  }
  if (options_.single_camera_per_resolution) {
    return GroupingMode::PER_RESOLUTION;
  }
  if (options_.single_camera_per_folder) {
    return GroupingMode::PER_FOLDER;
  }
  if (static_cast<camera_t>(options_.existing_camera_id) != kInvalidCameraId) {
    return GroupingMode::EXISTING_CAMERA;
  }
  if (options_.single_camera) {
    return GroupingMode::SINGLE;
  }
  return GroupingMode::AUTO;
}

std::optional<ImageReader::CameraGroupKey> ImageReader::ComputeCameraGroupKey(
    const std::string& image_folder, const Bitmap* bitmap) const {
  switch (GetGroupingMode()) {
    case GroupingMode::SINGLE:
      return CameraGroupKey{};
    case GroupingMode::PER_FOLDER: {
      CameraGroupKey key;
      key.folder = image_folder;
      return key;
    }
    case GroupingMode::PER_RESOLUTION: {
      THROW_CHECK_NOTNULL(bitmap);
      CameraGroupKey key;
      if (options_.single_camera_per_folder) {
        key.folder = image_folder;
      }
      key.width = static_cast<size_t>(bitmap->Width());
      key.height = static_cast<size_t>(bitmap->Height());
      key.exif = bitmap->GetExifCameraInfo();
      return key;
    }
    case GroupingMode::AUTO: {
      THROW_CHECK_NOTNULL(bitmap);
      Bitmap::ExifCameraInfo exif = bitmap->GetExifCameraInfo();
      if (!exif.make.has_value() || !exif.model.has_value() ||
          (!exif.focal_length_in_35mm.has_value() &&
           !exif.focal_length.has_value())) {
        return std::nullopt;
      }
      // Match Bitmap::ExifCameraModel() precedence when both focal tags exist.
      if (exif.focal_length_in_35mm.has_value()) {
        exif.focal_length.reset();
      }
      CameraGroupKey key;
      key.width = static_cast<size_t>(bitmap->Width());
      key.height = static_cast<size_t>(bitmap->Height());
      key.exif = std::move(exif);
      return key;
    }
    case GroupingMode::PER_IMAGE:
    case GroupingMode::EXISTING_CAMERA:
      return std::nullopt;
  }
  return std::nullopt;
}

Camera ImageReader::CreateCameraFromBitmap(const Bitmap& bitmap) const {
  const CameraModelId model_id = CameraModelNameToId(options_.camera_model);
  if (!options_.camera_params.empty()) {
    Camera camera;
    camera.model_id = model_id;
    camera.width = static_cast<size_t>(bitmap.Width());
    camera.height = static_cast<size_t>(bitmap.Height());
    THROW_CHECK(camera.SetParamsFromString(options_.camera_params));
    camera.source = CameraSource::USER;
    return camera;
  }

  const std::optional<double> maybe_focal_length = bitmap.ExifFocalLength();
  const double focal_length =
      maybe_focal_length.value_or(options_.default_focal_length_factor *
                                  std::max(bitmap.Width(), bitmap.Height()));
  return Camera::CreateFromModelId(kInvalidCameraId,
                                   model_id,
                                   focal_length,
                                   bitmap.Width(),
                                   bitmap.Height(),
                                   maybe_focal_length.has_value()
                                       ? CameraSource::EXIF
                                       : CameraSource::GUESS);
}

ImageReader::Status ImageReader::Next(Rig* rig,
                                      Camera* camera,
                                      Image* image,
                                      PosePrior* pose_prior,
                                      Bitmap* bitmap,
                                      Bitmap* mask) {
  THROW_CHECK_NOTNULL(camera);
  THROW_CHECK_NOTNULL(image);
  THROW_CHECK_NOTNULL(bitmap);

  image_index_ += 1;
  THROW_CHECK_LE(image_index_, options_.image_names.size());

  const std::string image_name = options_.image_names.at(image_index_ - 1);
  const std::filesystem::path image_path = options_.image_path / image_name;

  DatabaseTransaction database_transaction(database_);

  //////////////////////////////////////////////////////////////////////////////
  // Set the image name.
  //////////////////////////////////////////////////////////////////////////////

  image->SetName(image_name);
  const std::string image_folder = GetParentDir(image->Name()).string();
  const GroupingMode mode = GetGroupingMode();

  //////////////////////////////////////////////////////////////////////////////
  // Check if image already read.
  //////////////////////////////////////////////////////////////////////////////

  const bool exists_image = database_->ExistsImageWithName(image->Name());

  if (exists_image) {
    *image = database_->ReadImageWithName(image->Name()).value();
    const bool exists_keypoints = database_->ExistsKeypoints(image->ImageId());
    const bool exists_descriptors =
        database_->ExistsDescriptors(image->ImageId());

    if (exists_keypoints && exists_descriptors) {
      std::optional<CameraGroupKey> group_key;
      if (mode == GroupingMode::AUTO || mode == GroupingMode::PER_RESOLUTION) {
        Bitmap header_bitmap;
        if (header_bitmap.ReadMetaData(image_path)) {
          group_key = ComputeCameraGroupKey(image_folder, &header_bitmap);
        }
      } else {
        group_key = ComputeCameraGroupKey(image_folder, /*bitmap=*/nullptr);
      }
      if (group_key.has_value()) {
        camera_group_to_id_.try_emplace(*group_key, image->CameraId());
      }
      return Status::IMAGE_EXISTS;
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Read image.
  //////////////////////////////////////////////////////////////////////////////

  if (!bitmap->Read(image_path, /*as_rgb=*/options_.as_rgb)) {
    return Status::BITMAP_ERROR;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Read mask.
  //////////////////////////////////////////////////////////////////////////////

  if (mask && !options_.mask_path.empty()) {
    auto mask_path = options_.mask_path / (image->Name() + ".png");
    if (!ExistsFile(mask_path)) {
      bool exists_mask = false;
      // Try replacing extension with .png
      const std::string& base_name = image->Name();
      const size_t last_dot = base_name.find_last_of('.');
      if (last_dot != std::string::npos) {
        auto alt_mask_path =
            options_.mask_path / (base_name.substr(0, last_dot) + ".png");
        if (ExistsFile(alt_mask_path)) {
          mask_path = std::move(alt_mask_path);
          exists_mask = true;
        }
      }
      if (!exists_mask) {
        LOG(ERROR) << "Mask at " << mask_path << " does not exist.";
        return Status::MASK_ERROR;
      }
    }
    if (!mask->Read(mask_path, false)) {
      LOG(ERROR) << "Failed to read invalid mask file at: " << mask_path;
      return Status::MASK_ERROR;
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Check for well-formed data and assign camera/rig.
  //////////////////////////////////////////////////////////////////////////////

  if (exists_image) {
    Camera current_camera = database_->ReadCamera(image->CameraId());

    if (static_cast<size_t>(bitmap->Width()) != current_camera.width ||
        static_cast<size_t>(bitmap->Height()) != current_camera.height) {
      return Status::CAMERA_EXIST_DIM_ERROR;
    }

    if (const std::optional<CameraGroupKey> group_key =
            ComputeCameraGroupKey(image_folder, bitmap);
        group_key.has_value()) {
      const auto [it, inserted] =
          camera_group_to_id_.try_emplace(*group_key, current_camera.camera_id);
      if (!inserted && it->second != current_camera.camera_id &&
          (mode == GroupingMode::SINGLE || mode == GroupingMode::PER_FOLDER)) {
        const Camera group_camera = database_->ReadCamera(it->second);
        if (current_camera.width != group_camera.width ||
            current_camera.height != group_camera.height) {
          return Status::CAMERA_SINGLE_DIM_ERROR;
        }
      }
    }

    *camera = std::move(current_camera);
    *rig = ReadOrCreateRigForCamera(database_, *camera);
    return Status::SUCCESS;
  }

  Camera assigned_camera;
  Rig assigned_rig;

  if (mode == GroupingMode::EXISTING_CAMERA) {
    THROW_CHECK(existing_camera_.has_value());
    THROW_CHECK(existing_rig_.has_value());
    if (existing_camera_->width != static_cast<size_t>(bitmap->Width()) ||
        existing_camera_->height != static_cast<size_t>(bitmap->Height())) {
      return Status::CAMERA_SINGLE_DIM_ERROR;
    }
    assigned_camera = *existing_camera_;
    assigned_rig = *existing_rig_;
  } else {
    const std::optional<CameraGroupKey> group_key =
        ComputeCameraGroupKey(image_folder, bitmap);
    const auto it = group_key.has_value() ? camera_group_to_id_.find(*group_key)
                                          : camera_group_to_id_.end();
    if (it != camera_group_to_id_.end()) {
      assigned_camera = database_->ReadCamera(it->second);
      if (assigned_camera.width != static_cast<size_t>(bitmap->Width()) ||
          assigned_camera.height != static_cast<size_t>(bitmap->Height())) {
        return (mode == GroupingMode::SINGLE ||
                mode == GroupingMode::PER_FOLDER)
                   ? Status::CAMERA_SINGLE_DIM_ERROR
                   : Status::CAMERA_EXIST_DIM_ERROR;
      }
      assigned_rig = ReadOrCreateRigForCamera(database_, assigned_camera);
    } else {
      assigned_camera = CreateCameraFromBitmap(*bitmap);
      if (!assigned_camera.VerifyParams()) {
        return Status::CAMERA_PARAM_ERROR;
      }
      assigned_camera.camera_id = database_->WriteCamera(assigned_camera);
      assigned_rig = ReadOrCreateRigForCamera(database_, assigned_camera);
      if (group_key.has_value()) {
        camera_group_to_id_.emplace(*group_key, assigned_camera.camera_id);
      }
    }
  }

  image->SetCameraId(assigned_camera.camera_id);

  //////////////////////////////////////////////////////////////////////////////
  // Extract GPS data.
  //////////////////////////////////////////////////////////////////////////////

  const std::optional<double> latitude = bitmap->ExifLatitude();
  const std::optional<double> longitude = bitmap->ExifLongitude();
  const std::optional<double> altitude = bitmap->ExifAltitude();
  if (latitude.has_value() && longitude.has_value() && altitude.has_value()) {
    pose_prior->position = Eigen::Vector3d(*latitude, *longitude, *altitude);
    pose_prior->coordinate_system = PosePrior::CoordinateSystem::WGS84;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Extract Gravity from Orientation.
  //////////////////////////////////////////////////////////////////////////////

  const std::optional<int> orientation = bitmap->ExifOrientation();
  if (orientation.has_value()) {
    const auto gravity = GravityFromExifOrientation(orientation.value());
    if (gravity.has_value()) {
      pose_prior->gravity = gravity.value();
    }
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
