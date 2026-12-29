// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/scene/camera.h"
#include "colmap/scene/frame.h"
#include "colmap/scene/image.h"

namespace colmap {
namespace proto {
enum CameraSource : int;
class Camera;
class Frame;
class Image;
}  // namespace proto

proto::CameraSource ToProto(CameraSource source);
CameraSource FromProto(proto::CameraSource source);

void ToProto(const Camera& camera, proto::Camera* out);
Camera FromProto(const proto::Camera& msg);

void ToProto(const Frame& frame, proto::Frame* out);
Frame FromProto(const proto::Frame& msg);

void ToProto(const Image& image, proto::Image* out);
Image FromProto(const proto::Image& msg, bool read_point3D_ids = true);

}  // namespace colmap
