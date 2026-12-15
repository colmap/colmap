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
    prev_camera_ = database->ReadCamera(options_.existing_camera_id);
    prev_rig_ = ReadOrCreateRigForCamera(database_, prev_camera_);
  } else {
    // Set the manually specified camera parameters.
    prev_camera_.camera_id = kInvalidCameraId;
    THROW_CHECK(ExistsCameraModelWithName(options_.camera_model));
    prev_camera_.model_id = CameraModelNameToId(options_.camera_model);
    prev_camera_.params.resize(CameraModelNumParams(prev_camera_.model_id), 0.);
    if (!options_.camera_params.empty()) {
      THROW_CHECK(prev_camera_.SetParamsFromString(options_.camera_params));
      prev_camera_.source = CameraSource::USER;
    }
  }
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

  //////////////////////////////////////////////////////////////////////////////
  // Check if image already read.
  //////////////////////////////////////////////////////////////////////////////

  const bool exists_image = database_->ExistsImageWithName(image->Name());
  const std::string resolution_folder =
      options_.single_camera_per_folder ? image_folder : std::string();

  if (exists_image) {
    *image = database_->ReadImageWithName(image->Name()).value();
    const bool exists_keypoints = database_->ExistsKeypoints(image->ImageId());
    const bool exists_descriptors =
        database_->ExistsDescriptors(image->ImageId());

    if (exists_keypoints && exists_descriptors) {
      if (options_.single_camera_per_resolution) {
        const Camera current_camera = database_->ReadCamera(image->CameraId());
        folder_resolution_to_camera_id_[resolution_folder].try_emplace(
            {current_camera.width, current_camera.height},
            current_camera.camera_id);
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
  // Check for well-formed data.
  //////////////////////////////////////////////////////////////////////////////

  if (exists_image) {
    Camera current_camera = database_->ReadCamera(image->CameraId());

    if (options_.single_camera && prev_camera_.camera_id != kInvalidCameraId &&
        (current_camera.width != prev_camera_.width ||
         current_camera.height != prev_camera_.height)) {
      return Status::CAMERA_SINGLE_DIM_ERROR;
    }

    if (static_cast<size_t>(bitmap->Width()) != current_camera.width ||
        static_cast<size_t>(bitmap->Height()) != current_camera.height) {
      return Status::CAMERA_EXIST_DIM_ERROR;
    }

    prev_camera_ = std::move(current_camera);
    prev_rig_ = ReadOrCreateRigForCamera(database_, prev_camera_);
    if (options_.single_camera_per_resolution) {
      folder_resolution_to_camera_id_[resolution_folder].try_emplace(
          {prev_camera_.width, prev_camera_.height}, prev_camera_.camera_id);
    }

  } else {
    //////////////////////////////////////////////////////////////////////////////
    // Check image dimensions.
    //////////////////////////////////////////////////////////////////////////////

    if (!options_.single_camera_per_resolution &&
        prev_camera_.camera_id != kInvalidCameraId &&
        ((options_.single_camera && !options_.single_camera_per_folder) ||
         (options_.single_camera_per_folder &&
          image_folder == prev_image_folder_)) &&
        (prev_camera_.width != static_cast<size_t>(bitmap->Width()) ||
         prev_camera_.height != static_cast<size_t>(bitmap->Height()))) {
      return Status::CAMERA_SINGLE_DIM_ERROR;
    }

    //////////////////////////////////////////////////////////////////////////////
    // Read camera model and check for consistency if it exists
    //////////////////////////////////////////////////////////////////////////////

    const bool use_resolution_grouping =
        options_.single_camera_per_resolution &&
        static_cast<camera_t>(options_.existing_camera_id) == kInvalidCameraId;
    const std::pair<size_t, size_t> image_resolution(
        static_cast<size_t>(bitmap->Width()),
        static_cast<size_t>(bitmap->Height()));
    bool found_resolution_camera = false;
    std::optional<std::string> camera_model;

    if (use_resolution_grouping) {
      const auto folder_it =
          folder_resolution_to_camera_id_.find(resolution_folder);
      if (folder_it != folder_resolution_to_camera_id_.end()) {
        const auto res_it = folder_it->second.find(image_resolution);
        if (res_it != folder_it->second.end()) {
          prev_camera_ = database_->ReadCamera(res_it->second);
          prev_rig_ = ReadOrCreateRigForCamera(database_, prev_camera_);
          found_resolution_camera = true;
        }
      }
    } else {
      camera_model = bitmap->ExifCameraModel();
      if (camera_model.has_value() &&
          camera_model_to_id_.count(*camera_model) > 0) {
        Camera camera =
            database_->ReadCamera(camera_model_to_id_.at(*camera_model));
        if (camera.width != static_cast<size_t>(bitmap->Width()) ||
            camera.height != static_cast<size_t>(bitmap->Height())) {
          return Status::CAMERA_EXIST_DIM_ERROR;
        }
        prev_camera_ = std::move(camera);
        prev_rig_ = ReadOrCreateRigForCamera(database_, prev_camera_);
      }
    }

    //////////////////////////////////////////////////////////////////////////////
    // Extract camera model and focal length
    //////////////////////////////////////////////////////////////////////////////

    const bool should_create_camera =
        use_resolution_grouping
            ? !found_resolution_camera
            : (prev_camera_.camera_id == kInvalidCameraId ||
               options_.single_camera_per_image ||
               (!options_.single_camera && !options_.single_camera_per_folder &&
                static_cast<camera_t>(options_.existing_camera_id) ==
                    kInvalidCameraId &&
                (!camera_model.has_value() ||
                 camera_model_to_id_.count(camera_model.value()) == 0)) ||
               (options_.single_camera_per_folder &&
                image_folders_.count(image_folder) == 0));

    if (should_create_camera) {
      if (options_.camera_params.empty()) {
        // Extract focal length.
        const std::optional<double> maybe_focal_length =
            bitmap->ExifFocalLength();
        const double focal_length = maybe_focal_length.value_or(
            options_.default_focal_length_factor *
            std::max(bitmap->Width(), bitmap->Height()));

        prev_camera_ = Camera::CreateFromModelId(prev_camera_.camera_id,
                                                 prev_camera_.model_id,
                                                 focal_length,
                                                 bitmap->Width(),
                                                 bitmap->Height(),
                                                 maybe_focal_length.has_value()
                                                     ? CameraSource::EXIF
                                                     : CameraSource::GUESS);
      }

      prev_camera_.width = static_cast<size_t>(bitmap->Width());
      prev_camera_.height = static_cast<size_t>(bitmap->Height());

      if (!prev_camera_.VerifyParams()) {
        return Status::CAMERA_PARAM_ERROR;
      }

      prev_camera_.camera_id = database_->WriteCamera(prev_camera_);

      // By default we create a separate rig per camera. Grouping of different
      // cameras into the same rig is expected to be done with the
      // "rig_configurator" after feature extraction.
      prev_rig_ = ReadOrCreateRigForCamera(database_, prev_camera_);

      if (use_resolution_grouping) {
        folder_resolution_to_camera_id_[resolution_folder][image_resolution] =
            prev_camera_.camera_id;
      } else if (camera_model.has_value()) {
        camera_model_to_id_[*camera_model] = prev_camera_.camera_id;
      }
    }

    image->SetCameraId(prev_camera_.camera_id);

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
  }

  *camera = prev_camera_;
  *rig = prev_rig_;

  image_folders_.insert(image_folder);
  prev_image_folder_ = image_folder;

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
