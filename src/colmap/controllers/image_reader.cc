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

const ImageReaderOptions& ImageReader::Options() const { return options_; }

const std::vector<std::string>& ImageReader::ImageNames() const {
  return options_.image_names;
}

bool ImageReader::NeedsBitmapForGroupKey() const {
  return !HasExistingCamera() &&
         (options_.camera_mode == CameraMode::AUTO ||
          options_.camera_mode == CameraMode::PER_RESOLUTION ||
          options_.camera_mode == CameraMode::PER_FOLDER_AND_RESOLUTION);
}

ImageReader::DecodeMode ImageReader::PlanDecode(
    const std::string& image_name) const {
  DatabaseTransaction database_transaction(database_);
  const std::optional<Image> existing =
      database_->ReadImageWithName(image_name);
  if (existing.has_value() && database_->ExistsKeypoints(existing->ImageId()) &&
      database_->ExistsDescriptors(existing->ImageId())) {
    return NeedsBitmapForGroupKey() ? DecodeMode::kMetadataOnly
                                    : DecodeMode::kSkip;
  }
  return DecodeMode::kFull;
}

ImageReader::DecodedImage ImageReader::DecodeImage(
    const ImageReaderOptions& options,
    const std::string& image_name,
    const DecodeMode mode,
    const int max_image_size,
    const bool read_mask) {
  DecodedImage decoded;
  decoded.image_name = image_name;
  decoded.mode = mode;
  decoded.max_image_size = max_image_size;

  if (mode == DecodeMode::kSkip) {
    return decoded;
  }

  const std::filesystem::path image_path = options.image_path / image_name;

  if (mode == DecodeMode::kMetadataOnly) {
    Bitmap header_bitmap;
    if (header_bitmap.ReadMetaData(image_path)) {
      decoded.bitmap_ok = true;
      decoded.orig_width = header_bitmap.Width();
      decoded.orig_height = header_bitmap.Height();
      decoded.exif_camera_info = header_bitmap.GetExifCameraInfo();
    }
    return decoded;
  }

  auto bitmap = std::make_unique<Bitmap>();
  if (!bitmap->Read(image_path, /*as_rgb=*/options.as_rgb)) {
    return decoded;
  }

  decoded.bitmap_ok = true;
  decoded.orig_width = bitmap->Width();
  decoded.orig_height = bitmap->Height();
  decoded.exif_camera_info = bitmap->GetExifCameraInfo();
  decoded.exif_focal_length = bitmap->ExifFocalLength();
  decoded.exif_latitude = bitmap->ExifLatitude();
  decoded.exif_longitude = bitmap->ExifLongitude();
  decoded.exif_altitude = bitmap->ExifAltitude();
  decoded.exif_orientation = bitmap->ExifOrientation();

  if (max_image_size > 0) {
    bitmap->Thumbnail(max_image_size);
  }
  decoded.bitmap = std::move(bitmap);

  if (read_mask && !options.mask_path.empty()) {
    auto mask_path = options.mask_path / (image_name + ".png");
    if (!ExistsFile(mask_path)) {
      bool exists_mask = false;
      // Try replacing extension with .png
      const size_t last_dot = image_name.find_last_of('.');
      if (last_dot != std::string::npos) {
        auto alt_mask_path =
            options.mask_path / (image_name.substr(0, last_dot) + ".png");
        if (ExistsFile(alt_mask_path)) {
          mask_path = std::move(alt_mask_path);
          exists_mask = true;
        }
      }
      if (!exists_mask) {
        decoded.mask_ok = false;
        decoded.mask_error =
            "Mask at " + mask_path.string() + " does not exist.";
        return decoded;
      }
    }
    auto mask = std::make_unique<Bitmap>();
    if (!mask->Read(mask_path, /*as_rgb=*/false)) {
      decoded.mask_ok = false;
      decoded.mask_error =
          "Failed to read invalid mask file at: " + mask_path.string();
      return decoded;
    }
    decoded.mask = std::move(mask);
  }

  return decoded;
}

ImageReader::Status ImageReader::Next(Rig* rig,
                                      Camera* camera,
                                      Image* image,
                                      PosePrior* pose_prior,
                                      Bitmap* bitmap,
                                      Bitmap* mask) {
  THROW_CHECK_LT(image_index_, options_.image_names.size());
  const std::string& image_name = options_.image_names.at(image_index_);
  const DecodeMode mode = PlanDecode(image_name);
  DecodedImage decoded = DecodeImage(options_,
                                     image_name,
                                     mode,
                                     /*max_image_size=*/-1,
                                     /*read_mask=*/mask != nullptr);
  return NextFromDecoded(
      std::move(decoded), rig, camera, image, pose_prior, bitmap, mask);
}

ImageReader::Status ImageReader::NextFromDecoded(DecodedImage decoded,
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

  const std::string& image_name = options_.image_names.at(image_index_);
  THROW_CHECK_EQ(decoded.image_name, image_name);

  // If pre-decoding skipped pixels expecting an existing DB entry, check
  // whether a full decode is still needed before advancing image_index_ or
  // opening the assignment transaction.
  if (decoded.mode != DecodeMode::kFull &&
      PlanDecode(image_name) == DecodeMode::kFull) {
    decoded = DecodeImage(options_,
                          image_name,
                          DecodeMode::kFull,
                          decoded.max_image_size,
                          /*read_mask=*/mask != nullptr);
  }

  image_index_ += 1;

  const std::string image_folder = GetParentDir(image_name).string();
  const bool has_existing_camera = HasExistingCamera();
  const bool needs_bitmap_for_group_key = NeedsBitmapForGroupKey();

  DatabaseTransaction database_transaction(database_);

  //////////////////////////////////////////////////////////////////////////////
  // Set the image name.
  //////////////////////////////////////////////////////////////////////////////

  image->SetName(image_name);

  //////////////////////////////////////////////////////////////////////////////
  // Check if image already read.
  //////////////////////////////////////////////////////////////////////////////

  const std::optional<Image> existing_image =
      database_->ReadImageWithName(image->Name());
  const bool exists_image = existing_image.has_value();

  if (exists_image) {
    *image = *existing_image;
    const bool exists_keypoints = database_->ExistsKeypoints(image->ImageId());
    const bool exists_descriptors =
        database_->ExistsDescriptors(image->ImageId());

    if (exists_keypoints && exists_descriptors) {
      std::optional<internal::CameraGroupKey> group_key;
      if (needs_bitmap_for_group_key) {
        if (decoded.bitmap_ok) {
          group_key = ComputeCameraGroupKey(image_folder,
                                            decoded.orig_width,
                                            decoded.orig_height,
                                            &decoded.exif_camera_info);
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
  // Validate decoded image and mask.
  //////////////////////////////////////////////////////////////////////////////

  if (!decoded.bitmap_ok || decoded.bitmap == nullptr) {
    return Status::BITMAP_ERROR;
  }

  if (mask && !options_.mask_path.empty()) {
    if (!decoded.mask_ok || decoded.mask == nullptr) {
      if (!decoded.mask_error.empty()) {
        LOG(ERROR) << decoded.mask_error;
      }
      return Status::MASK_ERROR;
    }
  }

  //////////////////////////////////////////////////////////////////////////////
  // Check for well-formed data and assign camera/rig.
  //////////////////////////////////////////////////////////////////////////////

  const size_t orig_width = static_cast<size_t>(decoded.orig_width);
  const size_t orig_height = static_cast<size_t>(decoded.orig_height);

  if (exists_image) {
    Camera current_camera = database_->ReadCamera(image->CameraId());

    if (orig_width != current_camera.width ||
        orig_height != current_camera.height) {
      return Status::CAMERA_EXIST_DIM_ERROR;
    }

    if (const std::optional<internal::CameraGroupKey> group_key =
            ComputeCameraGroupKey(image_folder,
                                  decoded.orig_width,
                                  decoded.orig_height,
                                  &decoded.exif_camera_info);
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

    *bitmap = std::move(*decoded.bitmap);
    if (mask && decoded.mask != nullptr) {
      *mask = std::move(*decoded.mask);
    }
    *camera = std::move(current_camera);
    *rig = ReadOrCreateRigForCamera(database_, *camera);
    return Status::SUCCESS;
  }

  Camera assigned_camera;
  Rig assigned_rig;

  const std::optional<internal::CameraGroupKey> group_key =
      ComputeCameraGroupKey(image_folder,
                            decoded.orig_width,
                            decoded.orig_height,
                            &decoded.exif_camera_info);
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
    assigned_camera = CreateCameraFromMetadata(
        decoded.orig_width, decoded.orig_height, decoded.exif_focal_length);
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

  if (decoded.exif_latitude.has_value() && decoded.exif_longitude.has_value() &&
      decoded.exif_altitude.has_value()) {
    pose_prior->position = Eigen::Vector3d(*decoded.exif_latitude,
                                           *decoded.exif_longitude,
                                           *decoded.exif_altitude);
    pose_prior->coordinate_system = PosePrior::CoordinateSystem::WGS84;
  }

  //////////////////////////////////////////////////////////////////////////////
  // Extract Gravity from Orientation.
  //////////////////////////////////////////////////////////////////////////////

  if (decoded.exif_orientation.has_value()) {
    const auto gravity = GravityFromExifOrientation(*decoded.exif_orientation);
    if (gravity.has_value()) {
      pose_prior->gravity = gravity.value();
    }
  }

  *bitmap = std::move(*decoded.bitmap);
  if (mask && decoded.mask != nullptr) {
    *mask = std::move(*decoded.mask);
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
