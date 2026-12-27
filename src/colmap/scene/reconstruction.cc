// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction.h"

#include "colmap/geometry/normalization.h"
#include "colmap/geometry/pose.h"
#include "colmap/scene/database_cache.h"
#include "colmap/scene/projection.h"
#include "colmap/scene/reconstruction_io_binary.h"
#include "colmap/scene/reconstruction_io_text.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/ply.h"
#include "colmap/util/threading.h"

#include <set>

namespace colmap {

Reconstruction::Reconstruction() : num_reg_images_(0), max_point3D_id_(0) {}

Reconstruction::Reconstruction(const Reconstruction& other)
    : rigs_(other.rigs_),
      cameras_(other.cameras_),
      frames_(other.frames_),
      images_(other.images_),
      points3D_(other.points3D_),
      reg_frame_ids_(other.reg_frame_ids_),
      num_reg_images_(other.num_reg_images_),
      max_point3D_id_(other.max_point3D_id_),
      has_metric_scale_(other.has_metric_scale_) {
  for (auto& [_, frame] : frames_) {
    frame.ResetRigPtr();
    frame.SetRigPtr(&Rig(frame.RigId()));
    frame.FinalizeDataIds();
  }
  for (auto& [_, image] : images_) {
    image.ResetCameraPtr();
    image.SetCameraPtr(&Camera(image.CameraId()));
    image.ResetFramePtr();
    image.SetFramePtr(&Frame(image.FrameId()));
  }
}

Reconstruction& Reconstruction::operator=(const Reconstruction& other) {
  if (this != &other) {
    rigs_ = other.rigs_;
    cameras_ = other.cameras_;
    frames_ = other.frames_;
    images_ = other.images_;
    points3D_ = other.points3D_;
    reg_frame_ids_ = other.reg_frame_ids_;
    num_reg_images_ = other.num_reg_images_;
    max_point3D_id_ = other.max_point3D_id_;
    has_metric_scale_ = other.has_metric_scale_;
    for (auto& [_, frame] : frames_) {
      frame.ResetRigPtr();
      frame.SetRigPtr(&Rig(frame.RigId()));
      frame.FinalizeDataIds();
    }
    for (auto& [_, image] : images_) {
      image.ResetCameraPtr();
      image.SetCameraPtr(&Camera(image.CameraId()));
      image.ResetFramePtr();
      image.SetFramePtr(&Frame(image.FrameId()));
    }
  }
  return *this;
}

std::vector<image_t> Reconstruction::RegImageIds() const {
  std::vector<image_t> reg_image_ids;
  for (const frame_t frame_id : reg_frame_ids_) {
    const auto& frame = Frame(frame_id);
    for (const data_t& data_id : frame.ImageIds()) {
      THROW_CHECK(ExistsImage(data_id.id))
          << "The reconstruction object is broken as image " << data_id.id
          << " in frame " << frame.FrameId()
          << " does not exist in the reconstruction. The most likely cause "
             "is missing AddImage(*) calls after adding frames.";
      reg_image_ids.push_back(data_id.id);
    }
  }
  return reg_image_ids;
}

FlatHashSet<point3D_t> Reconstruction::Point3DIds() const {
  FlatHashSet<point3D_t> point3D_ids;
  point3D_ids.reserve(points3D_.size());

  for (const auto& [point3D_id, _] : points3D_) {
    point3D_ids.insert(point3D_id);
  }

  return point3D_ids;
}

bool Reconstruction::IsValid() const {
  // Check object associations: rig-frame-image-camera references and pointers.
  // Check rigs.
  for (const auto& [rig_id, rig] : rigs_) {
    for (const sensor_t& sensor_id : rig.SensorIds()) {
      switch (sensor_id.type) {
        case SensorType::CAMERA:
          if (!ExistsCamera(sensor_id.id)) {
            LOG(WARNING) << "Rig " << rig_id << " has sensor (camera) "
                         << sensor_id.id << " which does not exist";
            return false;
          }
          break;
        case SensorType::IMU:
        case SensorType::INVALID:
          // Only camera sensors are currently supported.
          break;
      }
    }
  }
  // Check frames.
  for (const auto& [frame_id, frame] : frames_) {
    if (!frame.HasRigId()) {
      LOG(WARNING) << "Frame " << frame_id << " has no rig_id";
      return false;
    }
    if (!ExistsRig(frame.RigId())) {
      LOG(WARNING) << "Frame " << frame_id << " references non-existent rig "
                   << frame.RigId();
      return false;
    }
    if (!frame.HasRigPtr()) {
      LOG(WARNING) << "Frame " << frame_id << " has no rig pointer";
      return false;
    }
    if (frame.RigPtr() != &rigs_.at(frame.RigId())) {
      LOG(WARNING) << "Frame " << frame_id
                   << " rig pointer does not match rig_id";
      return false;
    }
    for (const auto& data_id : frame.DataIds()) {
      if (!frame.RigPtr()->HasSensor(data_id.sensor_id)) {
        LOG(WARNING) << "Frame " << frame_id << " has data with sensor_id "
                     << data_id.sensor_id.id << " that does not exist in rig "
                     << frame.RigId();
        return false;
      }
      switch (data_id.sensor_id.type) {
        case SensorType::CAMERA:
          if (!ExistsImage(data_id.id)) {
            LOG(WARNING) << "Frame " << frame_id << " references image "
                         << data_id.id << " which does not exist";
            return false;
          }
          break;
        case SensorType::IMU:
        case SensorType::INVALID:
          // Only camera data is currently supported.
          break;
      }
    }
  }
  // Check images.
  for (const auto& [image_id, image] : images_) {
    if (!image.HasCameraId()) {
      LOG(WARNING) << "Image " << image_id << " has no camera_id";
      return false;
    }
    if (!ExistsCamera(image.CameraId())) {
      LOG(WARNING) << "Image " << image_id << " references non-existent camera "
                   << image.CameraId();
      return false;
    }
    if (!image.HasCameraPtr()) {
      LOG(WARNING) << "Image " << image_id << " has no camera pointer";
      return false;
    }
    if (image.CameraPtr() != &cameras_.at(image.CameraId())) {
      LOG(WARNING) << "Image " << image_id
                   << " camera pointer does not match camera_id";
      return false;
    }
    if (!image.HasFrameId()) {
      LOG(WARNING) << "Image " << image_id << " has no frame_id";
      return false;
    }
    if (!ExistsFrame(image.FrameId())) {
      LOG(WARNING) << "Image " << image_id << " references non-existent frame "
                   << image.FrameId();
      return false;
    }
    if (!image.HasFramePtr()) {
      LOG(WARNING) << "Image " << image_id << " has no frame pointer";
      return false;
    }
    if (image.FramePtr() != &frames_.at(image.FrameId())) {
      LOG(WARNING) << "Image " << image_id
                   << " frame pointer does not match frame_id";
      return false;
    }
    if (!image.FramePtr()->HasDataId(image.DataId())) {
      LOG(WARNING) << "Image " << image_id << " data_id not found in frame "
                   << image.FrameId();
      return false;
    }
    // Check 2D-3D associations: point2D -> point3D direction.
    point2D_t actual_num_points3D = 0;
    for (point2D_t point2D_idx = 0; point2D_idx < image.NumPoints2D();
         ++point2D_idx) {
      const Point2D& point2D = image.Point2D(point2D_idx);
      if (point2D.HasPoint3D()) {
        ++actual_num_points3D;
        if (!ExistsPoint3D(point2D.point3D_id)) {
          LOG(WARNING) << "Image " << image_id << " point2D " << point2D_idx
                       << " references non-existent point3D "
                       << point2D.point3D_id;
          return false;
        }
      }
    }
    if (image.NumPoints3D() != actual_num_points3D) {
      LOG(WARNING) << "Image " << image_id
                   << " NumPoints3D()=" << image.NumPoints3D()
                   << " does not match actual count=" << actual_num_points3D;
      return false;
    }
  }
  // Check 2D-3D associations: point3D -> point2D direction.
  for (const auto& [point3D_id, point3D] : points3D_) {
    for (const auto& track_el : point3D.track.Elements()) {
      if (!ExistsImage(track_el.image_id)) {
        LOG(WARNING) << "Point3D " << point3D_id << " track references image "
                     << track_el.image_id << " which does not exist";
        return false;
      }
      const class Image& image = Image(track_el.image_id);
      if (track_el.point2D_idx >= image.NumPoints2D()) {
        LOG(WARNING) << "Point3D " << point3D_id << " track references point2D "
                     << track_el.point2D_idx << " in image "
                     << track_el.image_id << " which only has "
                     << image.NumPoints2D() << " points";
        return false;
      }
      const Point2D& point2D = image.Point2D(track_el.point2D_idx);
      if (!point2D.HasPoint3D()) {
        LOG(WARNING) << "Point3D " << point3D_id << " track references point2D "
                     << track_el.point2D_idx << " in image "
                     << track_el.image_id << " which has no point3D set";
        return false;
      }
      if (point2D.point3D_id != point3D_id) {
        LOG(WARNING) << "Point3D " << point3D_id << " track references point2D "
                     << track_el.point2D_idx << " in image "
                     << track_el.image_id
                     << " which points to different point3D "
                     << point2D.point3D_id;
        return false;
      }
    }
  }
  // Check registered frames exist and have poses.
  for (const frame_t frame_id : reg_frame_ids_) {
    if (!ExistsFrame(frame_id)) {
      LOG(WARNING) << "Registered frame " << frame_id << " does not exist";
      return false;
    }
    if (!Frame(frame_id).HasPose()) {
      LOG(WARNING) << "Registered frame " << frame_id << " has no pose";
      return false;
    }
  }
  return true;
}

void Reconstruction::Load(const DatabaseCache& database_cache) {
  // Add cameras.
  cameras_.reserve(database_cache.NumCameras());
  for (const auto& [camera_id, camera] : database_cache.Cameras()) {
    if (ExistsCamera(camera_id)) {
      struct Camera& existing_camera = Camera(camera_id);
      THROW_CHECK_EQ(existing_camera.model_id, camera.model_id);
      THROW_CHECK_EQ(existing_camera.width, camera.width);
      THROW_CHECK_EQ(existing_camera.height, camera.height);
    } else {
      AddCamera(camera);
    }
  }

  // Add rigs.
  rigs_.reserve(database_cache.NumRigs());
  for (const auto& [rig_id, rig] : database_cache.Rigs()) {
    if (ExistsRig(rig_id)) {
      class Rig& existing_rig = Rig(rig_id);
      THROW_CHECK(existing_rig.RefSensorId() == rig.RefSensorId());
      THROW_CHECK(existing_rig.SensorIds() == rig.SensorIds());
    } else {
      AddRig(rig);
    }
  }

  // Add frames.
  frames_.reserve(database_cache.NumFrames());
  for (const auto& [frame_id, frame] : database_cache.Frames()) {
    if (ExistsFrame(frame_id)) {
      class Frame& existing_frame = Frame(frame_id);
      THROW_CHECK(existing_frame.RigId() == frame.RigId());
      THROW_CHECK(existing_frame.DataIds() == frame.DataIds());
    } else {
      AddFrame(frame);
    }
  }

  // Add images.
  images_.reserve(database_cache.NumImages());

  for (const auto& [image_id, image] : database_cache.Images()) {
    if (ExistsImage(image_id)) {
      class Image& existing_image = Image(image_id);
      THROW_CHECK_EQ(existing_image.Name(), image.Name());
      if (existing_image.NumPoints2D() == 0) {
        existing_image.SetPoints2D(image.Points2D());
      } else {
        THROW_CHECK_EQ(image.NumPoints2D(), existing_image.NumPoints2D());
      }
    } else {
      AddImage(image);
    }
  }
}

void Reconstruction::TearDown() {
  // Remove all non-registered frames/images.
  FlatHashSet<rig_t> keep_rig_ids;
  for (auto frame_it = frames_.begin(); frame_it != frames_.end();) {
    for (const data_t& data_id : frame_it->second.ImageIds()) {
      auto image_it = images_.find(data_id.id);
      if (!frame_it->second.HasPose() && image_it != images_.end()) {
        images_.erase(image_it);
      }
    }
    if (frame_it->second.HasPose()) {
      keep_rig_ids.insert(frame_it->second.RigId());
      ++frame_it;
    } else {
      // erase(it++) rather than it = erase(it): portable across hash map
      // backends (Abseil's erase() returns void); frames_ is node-based.
      frames_.erase(frame_it++);
    }
  }

  // Remove all unused rigs and corresponding sensors.
  for (auto it = rigs_.begin(); it != rigs_.end();) {
    if (keep_rig_ids.count(it->first) == 0) {
      for (const sensor_t& sensor_id : it->second.SensorIds()) {
        switch (sensor_id.type) {
          case SensorType::CAMERA:
            cameras_.erase(sensor_id.id);
            break;
          case SensorType::IMU:
          case SensorType::INVALID:
            break;
        }
      }
      rigs_.erase(it++);
    } else {
      ++it;
    }
  }

  // Compress tracks.
  for (auto& [_, point3D] : points3D_) {
    point3D.track.Compress();
  }
}

void Reconstruction::AddRig(class Rig rig) {
  auto check_exists_sensor = [&](const auto& sensor_id) {
    switch (sensor_id.type) {
      case SensorType::CAMERA:
        THROW_CHECK(ExistsCamera(sensor_id.id))
            << "Camera " << sensor_id.id << " from rig " << rig.RigId()
            << " not found in the reconstruction. Note that AddCamera "
               "should be called before AddRig.";
        break;
      case SensorType::IMU:
      case SensorType::INVALID:
        break;
    }
  };

  check_exists_sensor(rig.RefSensorId());
  for (const auto& [sensor_id, _] : rig.NonRefSensors()) {
    check_exists_sensor(sensor_id);
  }

  const rig_t rig_id = rig.RigId();
  THROW_CHECK(rigs_.emplace(rig_id, std::move(rig)).second);
}

// Taken by value and moved into cameras_; clang-tidy does not recognize the
// move through the variadic emplace of boost::unordered.
// NOLINTNEXTLINE(performance-unnecessary-value-param)
void Reconstruction::AddCamera(struct Camera camera) {
  const camera_t camera_id = camera.camera_id;
  THROW_CHECK(camera.VerifyParams());
  THROW_CHECK(cameras_.emplace(camera_id, std::move(camera)).second);
}

void Reconstruction::AddCameraWithTrivialRig(struct Camera camera) {
  THROW_CHECK(!ExistsRig(camera.camera_id))
      << "AddCameraWithTrivialRig tried to add a rig with the same id as the "
         "camera, but failed because Rig "
      << camera.camera_id << "already exists in the reconstruction. ";
  class Rig rig;
  rig.SetRigId(camera.camera_id);
  rig.AddRefSensor(camera.SensorId());
  AddCamera(std::move(camera));
  AddRig(std::move(rig));
}

void Reconstruction::AddFrame(class Frame frame) {
  THROW_CHECK(frame.HasRigId());
  auto& rig = Rig(frame.RigId());
  for (const auto& data_id : frame.DataIds()) {
    switch (data_id.sensor_id.type) {
      case SensorType::CAMERA:
        THROW_CHECK(rig.HasSensor(data_id.sensor_id));
        break;
      case SensorType::IMU:
        // Note that we do not (yet) support IMU measurement data.
        break;
      case SensorType::INVALID:
        LOG(FATAL_THROW) << "Invalid sensor type: " << data_id.sensor_id.type;
        break;
    }
  }
  if (frame.HasRigPtr()) {
    THROW_CHECK_EQ(frame.RigPtr(), &rig);
  } else {
    frame.SetRigPtr(&rig);
  }
  const bool is_registered = frame.HasPose();
  const frame_t frame_id = frame.FrameId();
  auto [it, inserted] = frames_.emplace(frame_id, std::move(frame));
  THROW_CHECK(inserted);
  // We finalize the data ids, otherwise some internal bookkeeping
  // (e.g., counting reg_image_ids_) will be incorrect.
  it->second.FinalizeDataIds();
  if (is_registered) {
    THROW_CHECK_NE(frame_id, kInvalidFrameId);
    RegisterFrame(frame_id);
  }
}

void Reconstruction::AddImage(class Image image) {
  THROW_CHECK(image.HasCameraId());
  auto& camera = Camera(image.CameraId());
  if (image.HasCameraPtr()) {
    THROW_CHECK_EQ(image.CameraPtr(), &camera);
  } else {
    image.SetCameraPtr(&camera);
  }
  THROW_CHECK(image.HasFrameId());
  auto& frame = Frame(image.FrameId());
  THROW_CHECK(frame.HasDataId(image.DataId()));
  if (image.HasFramePtr()) {
    THROW_CHECK_EQ(image.FramePtr(), &frame);
  } else {
    image.SetFramePtr(&frame);
  }
  const image_t image_id = image.ImageId();
  THROW_CHECK(images_.emplace(image_id, std::move(image)).second);
}

void Reconstruction::AddImageWithTrivialFrame(class Image image) {
  THROW_CHECK(!ExistsFrame(image.ImageId()))
      << "AddImageWithTrivialFrame tried to add a frame with the same id as "
         "the image, but failed because Frame "
      << image.ImageId() << "already exists in the reconstruction.";
  THROW_CHECK(ExistsRig(image.CameraId()))
      << "Rig " << image.CameraId() << " that contains Camera "
      << image.CameraId() << " does not exist in the reconstruction.";
  auto& rig = Rig(image.CameraId());
  THROW_CHECK_EQ(rig.NumSensors(), 1)
      << "AddImageWithTrivialFrame requires that the camera is from a rig that "
         "contains exactly one sensor (the camera itself).";
  THROW_CHECK(rig.IsRefSensor(Camera(image.CameraId()).SensorId()));
  class Frame frame;
  frame.SetFrameId(image.ImageId());
  frame.SetRigId(image.CameraId());
  frame.AddDataId(image.DataId());
  if (image.HasFrameId()) {
    THROW_CHECK_EQ(image.FrameId(), frame.FrameId());
  } else {
    image.SetFrameId(frame.FrameId());
  }
  AddFrame(std::move(frame));
  AddImage(std::move(image));
}

void Reconstruction::AddImageWithTrivialFrame(class Image image,
                                              const Rigid3d& cam_from_world) {
  const frame_t frame_id = image.ImageId();
  AddImageWithTrivialFrame(std::move(image));
  Frame(frame_id).SetRigFromWorld(cam_from_world);
  RegisterFrame(frame_id);
}

void Reconstruction::AddPoint3D(const point3D_t point3D_id,
                                struct Point3D point3D) {
  THROW_CHECK_NE(point3D_id, kInvalidPoint3DId);
  // Validate the whole track before publishing any reverse image association.
  for (const auto& track_el : point3D.track.Elements()) {
    const Point2D& point2D =
        Image(track_el.image_id).Point2D(track_el.point2D_idx);
    if (point2D.HasPoint3D()) {
      THROW_CHECK_EQ(point2D.point3D_id, point3D_id);
    }
  }

  const auto [it, inserted] = points3D_.emplace(point3D_id, std::move(point3D));
  THROW_CHECK(inserted);
  for (const auto& track_el : it->second.track.Elements()) {
    class Image& image = Image(track_el.image_id);
    image.SetPoint3DForPoint2D(track_el.point2D_idx, point3D_id);
    THROW_CHECK_LE(image.NumPoints3D(), image.NumPoints2D());
  }
  max_point3D_id_ = std::max(max_point3D_id_, point3D_id);
}

point3D_t Reconstruction::AddPoint3D(const Eigen::Vector3d& xyz,
                                     Track track,
                                     const Eigen::Vector3ub& color) {
  const point3D_t point3D_id = max_point3D_id_ + 1;
  struct Point3D point3D;
  point3D.xyz = xyz;
  point3D.track = std::move(track);
  point3D.color = color;
  AddPoint3D(point3D_id, std::move(point3D));
  return point3D_id;
}

void Reconstruction::AddObservation(const point3D_t point3D_id,
                                    const TrackElement& track_el) {
  class Image& image = Image(track_el.image_id);
  THROW_CHECK(!image.Point2D(track_el.point2D_idx).HasPoint3D());

  struct Point3D& point3D = Point3D(point3D_id);
  point3D.track.AddElement(track_el);

  image.SetPoint3DForPoint2D(track_el.point2D_idx, point3D_id);
  THROW_CHECK_LE(image.NumPoints3D(), image.NumPoints2D());
}

point3D_t Reconstruction::MergePoints3D(const point3D_t point3D_id1,
                                        const point3D_t point3D_id2) {
  const struct Point3D& point3D1 = Point3D(point3D_id1);
  const struct Point3D& point3D2 = Point3D(point3D_id2);

  const Eigen::Vector3d merged_xyz =
      (point3D1.track.Length() * point3D1.xyz +
       point3D2.track.Length() * point3D2.xyz) /
      (point3D1.track.Length() + point3D2.track.Length());
  // Black denotes a not yet extracted color, so it is excluded from averaging.
  const Eigen::Vector3ub kBlackColor = Eigen::Vector3ub::Zero();
  Eigen::Vector3ub merged_color;
  if (point3D1.color == kBlackColor) {
    merged_color = point3D2.color;
  } else if (point3D2.color == kBlackColor) {
    merged_color = point3D1.color;
  } else {
    merged_color = ((point3D1.track.Length() * point3D1.color.cast<double>() +
                     point3D2.track.Length() * point3D2.color.cast<double>()) /
                    (point3D1.track.Length() + point3D2.track.Length()))
                       .cast<uint8_t>();
  }

  Track merged_track;
  merged_track.Reserve(point3D1.track.Length() + point3D2.track.Length());
  merged_track.AddElements(point3D1.track.Elements());
  merged_track.AddElements(point3D2.track.Elements());

  DeletePoint3D(point3D_id1);
  DeletePoint3D(point3D_id2);

  const point3D_t merged_point3D_id =
      AddPoint3D(merged_xyz, std::move(merged_track), merged_color);

  return merged_point3D_id;
}

void Reconstruction::DeletePoint3D(const point3D_t point3D_id) {
  // Note: Do not change order of these instructions.

  const class Track& track = Point3D(point3D_id).track;
  for (const auto& track_el : track.Elements()) {
    class Image& image = Image(track_el.image_id);
    image.ResetPoint3DForPoint2D(track_el.point2D_idx);
  }

  points3D_.erase(point3D_id);
}

void Reconstruction::DeleteObservation(const image_t image_id,
                                       const point2D_t point2D_idx) {
  // Note: Do not change order of these instructions.

  class Image& image = Image(image_id);
  const point3D_t point3D_id = image.Point2D(point2D_idx).point3D_id;
  struct Point3D& point3D = Point3D(point3D_id);

  if (point3D.track.Length() <= 2) {
    DeletePoint3D(point3D_id);
    return;
  }

  point3D.track.DeleteElement(image_id, point2D_idx);

  image.ResetPoint3DForPoint2D(point2D_idx);
}

void Reconstruction::DeleteAllPoints2DAndPoints3D() {
  points3D_.clear();
  for (auto& [_, image] : images_) {
    image.SetPoints2D(std::vector<Eigen::Vector2d>(0));
  }
}

void Reconstruction::SetRigsAndFrames(std::vector<class Rig> rigs,
                                      std::vector<class Frame> frames) {
  rigs_.clear();
  rigs_.reserve(rigs.size());
  for (auto& rig : rigs) {
    AddRig(std::move(rig));
  }

  frames_.clear();
  frames_.reserve(frames.size());
  reg_frame_ids_.clear();
  num_reg_images_ = 0;
  NodeHashMap<image_t, frame_t> image_to_frame_ids;
  for (auto& frame : frames) {
    for (const data_t& data_id : frame.ImageIds()) {
      THROW_CHECK(
          image_to_frame_ids.emplace(data_id.id, frame.FrameId()).second);
    }
    AddFrame(std::move(frame));
  }

  for (auto& [image_id, image] : images_) {
    image.ResetFramePtr();
    image.SetFrameId(image_to_frame_ids.at(image_id));
    image.SetFramePtr(&Frame(image.FrameId()));
  }
}

void Reconstruction::RegisterFrame(const frame_t frame_id) {
  const class Frame& frame = Frame(frame_id);
  THROW_CHECK(frame.HasPose());
  if (std::find(reg_frame_ids_.begin(), reg_frame_ids_.end(), frame_id) ==
      reg_frame_ids_.end()) {
    reg_frame_ids_.push_back(frame_id);
    num_reg_images_ +=
        std::distance(frame.ImageIds().begin(), frame.ImageIds().end());
  }
}

void Reconstruction::DeRegisterFrame(const frame_t frame_id) {
  const auto erase_begin_it =
      std::remove(reg_frame_ids_.begin(), reg_frame_ids_.end(), frame_id);
  if (erase_begin_it == reg_frame_ids_.end()) {
    LOG(WARNING) << "Ignoring de-registration of frame " << frame_id
                 << ", which is not registered.";
    return;
  }

  class Frame& frame = Frame(frame_id);
  for (const data_t& data_id : frame.ImageIds()) {
    const image_t image_id = data_id.id;
    class Image& image = Image(image_id);
    const auto num_points2D = image.NumPoints2D();
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      if (image.Point2D(point2D_idx).HasPoint3D()) {
        DeleteObservation(image_id, point2D_idx);
      }
    }
    --num_reg_images_;
  }

  frame.ResetPose();
  reg_frame_ids_.erase(erase_begin_it, reg_frame_ids_.end());
}

Sim3d Reconstruction::Normalize(const bool fixed_scale,
                                const double extent,
                                const double min_percentile,
                                const double max_percentile,
                                const bool use_images) {
  THROW_CHECK_GT(extent, 0);

  if ((use_images && NumRegFrames() < 2) ||
      (!use_images && points3D_.size() < 2)) {
    return Sim3d();
  }

  const auto [bbox, centroid] =
      ComputeBBBoxAndCentroid(min_percentile, max_percentile, use_images);

  // Calculate scale and translation, such that
  // translation is applied before scaling.
  double scale = 1.;
  if (!fixed_scale) {
    const double old_extent = bbox.diagonal().norm();
    if (old_extent >= std::numeric_limits<double>::epsilon()) {
      scale = extent / old_extent;
    }
  }

  Sim3d tform(scale, Eigen::Quaterniond::Identity(), -scale * centroid);
  Transform(tform);

  return tform;
}

Eigen::Vector3d Reconstruction::ComputeCentroid(const double min_percentile,
                                                const double max_percentile,
                                                bool use_images) const {
  return ComputeBBBoxAndCentroid(min_percentile, max_percentile, use_images)
      .second;
}

Eigen::AlignedBox3d Reconstruction::ComputeBoundingBox(
    const double min_percentile,
    const double max_percentile,
    bool use_images) const {
  return ComputeBBBoxAndCentroid(min_percentile, max_percentile, use_images)
      .first;
}

std::pair<Eigen::AlignedBox3d, Eigen::Vector3d>
Reconstruction::ComputeBBBoxAndCentroid(const double min_percentile,
                                        const double max_percentile,
                                        const bool use_images) const {
  const size_t num_elements = use_images ? NumRegFrames() : points3D_.size();
  if (num_elements == 0) {
    return std::make_pair(
        Eigen::AlignedBox3d(Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(0, 0, 0)),
        Eigen::Vector3d(0, 0, 0));
  }

  // Coordinates of image centers or point locations.
  std::vector<double> coords_x;
  std::vector<double> coords_y;
  std::vector<double> coords_z;
  coords_x.reserve(num_elements);
  coords_y.reserve(num_elements);
  coords_z.reserve(num_elements);
  if (use_images) {
    for (const frame_t frame_id : reg_frame_ids_) {
      const class Frame& frame = Frame(frame_id);
      for (const data_t& data_id : frame.ImageIds()) {
        const Eigen::Vector3d proj_center =
            Image(data_id.id).ProjectionCenter();
        coords_x.push_back(proj_center(0));
        coords_y.push_back(proj_center(1));
        coords_z.push_back(proj_center(2));
      }
    }
  } else {
    for (const auto& [_, point3D] : points3D_) {
      coords_x.push_back(point3D.xyz(0));
      coords_y.push_back(point3D.xyz(1));
      coords_z.push_back(point3D.xyz(2));
    }
  }

  return ComputeBoundingBoxAndCentroid(min_percentile,
                                       max_percentile,
                                       std::move(coords_x),
                                       std::move(coords_y),
                                       std::move(coords_z));
}

void Reconstruction::Transform(const Sim3d& new_from_old_world) {
  if (new_from_old_world.scale() != 1.0) {
    has_metric_scale_ = false;
  }
  for (auto& [_, rig] : rigs_) {
    for (auto& [_, sensor_from_rig] : rig.NonRefSensors()) {
      if (sensor_from_rig.has_value()) {
        sensor_from_rig->translation() *= new_from_old_world.scale();
      }
    }
  }
  for (auto& [_, frame] : frames_) {
    if (frame.HasPose()) {
      frame.SetRigFromWorld(
          TransformCameraWorld(new_from_old_world, frame.RigFromWorld()));
    }
  }
  for (auto& [_, point3D] : points3D_) {
    point3D.xyz = new_from_old_world * point3D.xyz;
  }
}

Reconstruction Reconstruction::Crop(const Eigen::AlignedBox3d& bbox) const {
  Reconstruction cropped_reconstruction;
  cropped_reconstruction.SetHasMetricScale(has_metric_scale_);
  for (const auto& [_, camera] : cameras_) {
    cropped_reconstruction.AddCamera(camera);
  }
  for (const auto& [_, rig] : rigs_) {
    cropped_reconstruction.AddRig(rig);
  }
  for (auto [_, frame] : frames_) {
    frame.ResetRigPtr();
    cropped_reconstruction.AddFrame(std::move(frame));
  }
  for (auto [_, image] : images_) {
    image.ResetCameraPtr();
    image.ResetFramePtr();
    const auto num_points2D = image.NumPoints2D();
    for (point2D_t point2D_idx = 0; point2D_idx < num_points2D; ++point2D_idx) {
      image.ResetPoint3DForPoint2D(point2D_idx);
    }
    cropped_reconstruction.AddImage(std::move(image));
  }
  FlatHashSet<image_t> cropped_frame_ids;
  for (const auto& [_, point3D] : points3D_) {
    if (bbox.contains(point3D.xyz)) {
      for (const auto& track_el : point3D.track.Elements()) {
        cropped_frame_ids.insert(Image(track_el.image_id).FrameId());
      }
      const point3D_t new_point3D_id = cropped_reconstruction.AddPoint3D(
          point3D.xyz, point3D.track, point3D.color);
      cropped_reconstruction.Point3D(new_point3D_id).error = point3D.error;
    }
  }
  for (const auto& [frame_id, _] : cropped_reconstruction.Frames()) {
    if (cropped_frame_ids.count(frame_id) == 0) {
      cropped_reconstruction.DeRegisterFrame(frame_id);
    }
  }
  return cropped_reconstruction;
}

const class Image* Reconstruction::FindImageWithName(
    const std::string& name) const {
  for (const auto& [_, image] : images_) {
    if (image.Name() == name) {
      return &image;
    }
  }
  return nullptr;
}

std::vector<std::pair<image_t, image_t>> Reconstruction::FindCommonRegImageIds(
    const Reconstruction& other) const {
  std::vector<std::pair<image_t, image_t>> common_reg_image_ids;
  for (const frame_t frame_id : reg_frame_ids_) {
    const auto& frame = Frame(frame_id);
    for (const data_t& data_id : frame.ImageIds()) {
      const auto& image = Image(data_id.id);
      const auto* other_image = other.FindImageWithName(image.Name());
      if (other_image != nullptr && other_image->FramePtr()->HasPose()) {
        common_reg_image_ids.emplace_back(image.ImageId(),
                                          other_image->ImageId());
      }
    }
  }
  return common_reg_image_ids;
}

void Reconstruction::TranscribeImageIdsToDatabase(const Database& database) {
  NodeHashMap<image_t, image_t> old_to_new_image_ids;
  old_to_new_image_ids.reserve(NumImages());
  NodeHashMap<frame_t, frame_t> old_to_new_frame_ids;
  old_to_new_frame_ids.reserve(NumFrames());

  NodeHashMap<image_t, class Image> new_images;
  new_images.reserve(NumImages());

  for (const auto& [old_image_id, image] : images_) {
    const std::optional<class Image> database_image =
        database.ReadImageWithName(image.Name());
    if (!database_image.has_value()) {
      LOG(FATAL_THROW) << "Image with name " << image.Name()
                       << " does not exist in database";
    }
    const image_t new_image_id = database_image->ImageId();
    // Databases from before having support for rigs/frames are loaded with one
    // frame per image, whose identifier is the image identifier.
    const frame_t new_frame_id =
        database_image->HasFrameId() ? database_image->FrameId() : new_image_id;
    old_to_new_image_ids.emplace(old_image_id, new_image_id);
    const auto frame_id_it =
        old_to_new_frame_ids.emplace(image.FrameId(), new_frame_id).first;
    THROW_CHECK_EQ(frame_id_it->second, new_frame_id)
        << "Images of frame " << image.FrameId()
        << " belong to different frames in the database";

    class Image new_image = image;
    new_image.SetImageId(new_image_id);
    new_image.ResetFramePtr();
    new_image.SetFrameId(new_frame_id);
    THROW_CHECK(new_images.emplace(new_image_id, std::move(new_image)).second);
  }

  // Transcribe frame data.
  NodeHashMap<frame_t, class Frame> new_frames;
  new_frames.reserve(NumFrames());
  for (const auto& [old_frame_id, frame] : frames_) {
    const auto [frame_id_it, is_empty_frame] =
        old_to_new_frame_ids.emplace(old_frame_id, old_frame_id);
    frame_t& new_frame_id = frame_id_it->second;
    if (is_empty_frame) {
      // Frames without images have no counterpart in the database, so make sure
      // that their identifier is not used by another frame.
      while (new_frames.count(new_frame_id) > 0 ||
             database.ExistsFrame(new_frame_id) ||
             database.ExistsImage(new_frame_id)) {
        ++new_frame_id;
      }
    }
    class Frame new_frame = frame;
    new_frame.SetFrameId(new_frame_id);
    new_frame.ClearDataIds();
    for (data_t data_id : frame.DataIds()) {
      if (data_id.sensor_id.type == SensorType::CAMERA) {
        data_id.id = old_to_new_image_ids.at(data_id.id);
      }
      new_frame.AddDataId(data_id);
    }
    // We finalize the data ids, otherwise some internal bookkeeping (e.g.,
    // counting reg_image_ids_) will be incorrect.
    new_frame.FinalizeDataIds();
    THROW_CHECK(new_frames.emplace(new_frame_id, std::move(new_frame)).second)
        << "Multiple frames belong to frame " << new_frame_id
        << " in the database";
  }

  // Reuse the existing map nodes, such that references to frames remain valid.
  NodeHashMap<frame_t, class Frame> rekeyed_frames;
  rekeyed_frames.reserve(NumFrames());
  for (const auto& [old_frame_id, new_frame_id] : old_to_new_frame_ids) {
    auto frame_node = frames_.extract(old_frame_id);
    frame_node.key() = new_frame_id;
    frame_node.mapped() = std::move(new_frames.at(new_frame_id));
    rekeyed_frames.insert(std::move(frame_node));
  }
  frames_ = std::move(rekeyed_frames);

  images_ = std::move(new_images);
  for (auto& [_, image] : images_) {
    image.SetFramePtr(&Frame(image.FrameId()));
  }
  for (frame_t& frame_id : reg_frame_ids_) {
    frame_id = old_to_new_frame_ids.at(frame_id);
  }

  // Transcribe point tracks.
  for (auto& point3D : points3D_) {
    for (auto& track_el : point3D.second.track.Elements()) {
      track_el.image_id = old_to_new_image_ids.at(track_el.image_id);
    }
  }
}

size_t Reconstruction::ComputeNumObservations() const {
  size_t num_obs = 0;
  for (const image_t image_id : RegImageIds()) {
    num_obs += Image(image_id).NumPoints3D();
  }
  return num_obs;
}

double Reconstruction::ComputeMeanTrackLength() const {
  if (points3D_.empty()) {
    return 0.0;
  } else {
    return ComputeNumObservations() / static_cast<double>(points3D_.size());
  }
}

double Reconstruction::ComputeMeanObservationsPerRegImage() const {
  if (NumRegImages() == 0) {
    return 0.0;
  } else {
    return ComputeNumObservations() / static_cast<double>(NumRegImages());
  }
}

double Reconstruction::ComputeMeanReprojectionError() const {
  double error_sum = 0.0;
  size_t num_valid_errors = 0;
  for (const auto& [_, point3D] : points3D_) {
    if (point3D.HasError()) {
      error_sum += point3D.error;
      num_valid_errors += 1;
    }
  }

  if (num_valid_errors == 0) {
    return 0.0;
  } else {
    return error_sum / num_valid_errors;
  }
}

void Reconstruction::UpdatePoint3DErrors() {
  for (auto& [_, point3D] : points3D_) {
    if (point3D.track.Length() == 0) {
      point3D.error = 0;
      continue;
    }
    point3D.error = 0;
    for (const auto& track_el : point3D.track.Elements()) {
      const auto& image = Image(track_el.image_id);
      const auto& point2D = image.Point2D(track_el.point2D_idx);
      const auto& camera = *image.CameraPtr();
      point3D.error += std::sqrt(CalculateSquaredReprojectionError(
          point2D.xy, point3D.xyz, image.CamFromWorld(), camera));
    }
    point3D.error /= point3D.track.Length();
  }
}

void Reconstruction::Read(const std::filesystem::path& path) {
  if (ExistsFile(path / "cameras.bin") && ExistsFile(path / "images.bin") &&
      ExistsFile(path / "points3D.bin")) {
    ReadBinary(path);
  } else if (ExistsFile(path / "cameras.txt") &&
             ExistsFile(path / "images.txt") &&
             ExistsFile(path / "points3D.txt")) {
    ReadText(path);
  } else {
    LOG(FATAL_THROW)
        << "rigs, cameras, frames, images, points3D files do not exist at "
        << path;
  }
}

void Reconstruction::Write(const std::filesystem::path& path) const {
  WriteBinary(path);
}

void Reconstruction::Clear() {
  cameras_.clear();
  rigs_.clear();
  frames_.clear();
  images_.clear();
  points3D_.clear();
  reg_frame_ids_.clear();
  num_reg_images_ = 0;
  max_point3D_id_ = 0;
  has_metric_scale_ = false;
}

void Reconstruction::ReadText(const std::filesystem::path& path) {
  Clear();
  ReadCamerasText(*this, path / "cameras.txt");
  const auto rigs_path = path / "rigs.txt";
  if (ExistsFile(rigs_path)) {
    ReadRigsText(*this, rigs_path);
  }
  const auto frames_path = path / "frames.txt";
  if (ExistsFile(frames_path)) {
    ReadFramesText(*this, frames_path);
  }
  ReadImagesText(*this, path / "images.txt");
  ReadPoints3DText(*this, path / "points3D.txt");
}

void Reconstruction::ReadBinary(const std::filesystem::path& path) {
  Clear();
  ReadCamerasBinary(*this, path / "cameras.bin");
  const auto rigs_path = path / "rigs.bin";
  if (ExistsFile(rigs_path)) {
    ReadRigsBinary(*this, rigs_path);
  }
  const auto frames_path = path / "frames.bin";
  if (ExistsFile(frames_path)) {
    ReadFramesBinary(*this, frames_path);
  }
  ReadImagesBinary(*this, path / "images.bin");
  ReadPoints3DBinary(*this, path / "points3D.bin");
}

void Reconstruction::WriteText(const std::filesystem::path& path) const {
  THROW_CHECK_DIR_EXISTS(path);
  WriteRigsText(*this, path / "rigs.txt");
  WriteCamerasText(*this, path / "cameras.txt");
  WriteFramesText(*this, path / "frames.txt");
  WriteImagesText(*this, path / "images.txt");
  WritePoints3DText(*this, path / "points3D.txt");
}

void Reconstruction::WriteBinary(const std::filesystem::path& path) const {
  THROW_CHECK_DIR_EXISTS(path);
  WriteRigsBinary(*this, path / "rigs.bin");
  WriteCamerasBinary(*this, path / "cameras.bin");
  WriteFramesBinary(*this, path / "frames.bin");
  WriteImagesBinary(*this, path / "images.bin");
  WritePoints3DBinary(*this, path / "points3D.bin");
}

std::vector<PlyPoint> Reconstruction::ConvertToPLY() const {
  std::vector<PlyPoint> ply_points;
  ply_points.reserve(points3D_.size());

  for (const auto& [_, point3D] : points3D_) {
    PlyPoint ply_point;
    ply_point.x = point3D.xyz(0);
    ply_point.y = point3D.xyz(1);
    ply_point.z = point3D.xyz(2);
    ply_point.r = point3D.color(0);
    ply_point.g = point3D.color(1);
    ply_point.b = point3D.color(2);
    ply_points.push_back(ply_point);
  }

  return ply_points;
}

void Reconstruction::ImportPLY(const std::filesystem::path& path) {
  ImportPLY(ReadPly(path));
}

void Reconstruction::ImportPLY(const std::vector<PlyPoint>& ply_points) {
  while (!points3D_.empty()) {
    DeletePoint3D(points3D_.begin()->first);
  }
  points3D_.reserve(ply_points.size());
  for (const auto& ply_point : ply_points) {
    AddPoint3D(Eigen::Vector3d(ply_point.x, ply_point.y, ply_point.z),
               Track(),
               Eigen::Vector3ub(ply_point.r, ply_point.g, ply_point.b));
  }
}

bool Reconstruction::ExtractColorsForImage(const image_t image_id,
                                           const std::filesystem::path& path) {
  const class Image& image = Image(image_id);

  Bitmap bitmap;
  if (!bitmap.Read(path / image.Name(),
                   /*as_rgb=*/true)) {
    return false;
  }

  const Eigen::Vector3ub kBlackColor(0, 0, 0);
  for (const Point2D& point2D : image.Points2D()) {
    if (point2D.HasPoint3D()) {
      struct Point3D& point3D = Point3D(point2D.point3D_id);
      if (point3D.color == kBlackColor) {
        // COLMAP assumes that the upper left pixel center is (0.5, 0.5).
        if (const auto color = bitmap.InterpolateBilinear(
                point2D.xy(0) - 0.5, point2D.xy(1) - 0.5)) {
          const BitmapColor<uint8_t> color_ub = color->Cast<uint8_t>();
          point3D.color = Eigen::Vector3ub(color_ub.r, color_ub.g, color_ub.b);
        }
      }
    }
  }

  return true;
}

void Reconstruction::ExtractColorsForAllImages(
    const std::filesystem::path& path, const int num_threads) {
  struct ColorData {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    int count = 0;
  };
  ThreadPool thread_pool(GetEffectiveNumThreads(num_threads));
  std::vector<FlatHashMap<point3D_t, ColorData>> thread_data(
      thread_pool.NumThreads());

  for (const auto& image_id : RegImageIds()) {
    thread_pool.AddTask([&, image_id]() {
      const class Image& image = Image(image_id);
      const auto image_path = path / image.Name();

      Bitmap bitmap;
      if (!bitmap.Read(image_path, /*as_rgb=*/true)) {
        LOG(WARNING) << "Could not read image " << image.Name() << " at path "
                     << image_path;
        return;
      }

      auto& data = thread_data[thread_pool.GetThreadIndex()];
      for (const Point2D& point2D : image.Points2D()) {
        if (point2D.HasPoint3D()) {
          // COLMAP assumes that the upper left pixel center is (0.5, 0.5).
          if (const auto color = bitmap.InterpolateBilinear(
                  point2D.xy(0) - 0.5, point2D.xy(1) - 0.5)) {
            auto& color_data = data[point2D.point3D_id];
            color_data.sum(0) += color->r;
            color_data.sum(1) += color->g;
            color_data.sum(2) += color->b;
            ++color_data.count;
          }
        }
      }
    });
  }
  thread_pool.Wait();

  // Merge per-thread results.
  FlatHashMap<point3D_t, ColorData> merged_data;
  for (const auto& data : thread_data) {
    for (const auto& [point3D_id, thread_color_data] : data) {
      auto& merged_color_data = merged_data[point3D_id];
      merged_color_data.sum += thread_color_data.sum;
      merged_color_data.count += thread_color_data.count;
    }
  }

  const Eigen::Vector3ub kBlackColor = Eigen::Vector3ub::Zero();
  for (auto& [point3D_id, point3D] : points3D_) {
    if (auto it = merged_data.find(point3D_id); it != merged_data.end()) {
      Eigen::Vector3d color = it->second.sum / it->second.count;
      for (Eigen::Index i = 0; i < color.size(); ++i) {
        color[i] = std::round(color[i]);
      }
      point3D.color = color.cast<uint8_t>();
    } else {
      point3D.color = kBlackColor;
    }
  }
}

void Reconstruction::CreateImageDirs(const std::filesystem::path& path) const {
  std::set<std::filesystem::path> image_dirs;
  for (const auto& [_, image] : images_) {
    const std::vector<std::string> name_split = StringSplit(image.Name(), "/");
    if (name_split.size() > 1) {
      std::filesystem::path dir = path;
      for (size_t i = 0; i < name_split.size() - 1; ++i) {
        dir = dir / name_split[i];
        image_dirs.insert(dir);
      }
    }
  }
  for (const auto& dir : image_dirs) {
    CreateDirIfNotExists(dir, /*recursive=*/true);
  }
}

std::ostream& operator<<(std::ostream& stream,
                         const Reconstruction& reconstruction) {
  stream << "Reconstruction(" << "num_rigs=" << reconstruction.NumRigs()
         << ", num_cameras=" << reconstruction.NumCameras()
         << ", num_frames=" << reconstruction.NumFrames()
         << ", num_reg_frames=" << reconstruction.NumRegFrames()
         << ", num_images=" << reconstruction.NumImages()
         << ", num_points3D=" << reconstruction.NumPoints3D() << ")";
  return stream;
}

}  // namespace colmap
