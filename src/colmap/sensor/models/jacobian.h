// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Analytical image-projection Jacobian wrappers (ImgFromCamWithJac) for the
// camera models declared in sensor/models/. The underlying scalar math lives
// in projection_kernels.h so CPU and CUDA/HIP code share a single
// implementation.

#include "colmap/sensor/models/projection_kernels.h"
#include "colmap/sensor/models/runtime.h"

namespace colmap {

#define COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(ModelClass, KernelFunc)        \
  template <typename T,                                                    \
            bool Enable,                                                   \
            typename std::enable_if<Enable && std::is_floating_point_v<T>, \
                                    int>::type>                            \
  bool ModelClass::ImgFromCamWithJac(const T* params,                      \
                                     const std::common_type_t<T>& u,       \
                                     const std::common_type_t<T>& v,       \
                                     const std::common_type_t<T>& w,       \
                                     T* x,                                 \
                                     T* y,                                 \
                                     std::common_type_t<T>* J_params,      \
                                     std::common_type_t<T>* J_uvw,         \
                                     const bool check_cheirality) {        \
    return camera_kernels::KernelFunc<T>(                                  \
        params, u, v, w, x, y, J_params, J_uvw, check_cheirality);         \
  }

COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SimplePinholeCameraModel,
                                    SimplePinholeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(PinholeCameraModel,
                                    PinholeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SimpleRadialCameraModel,
                                    SimpleRadialImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(RadialCameraModel, RadialImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(OpenCVCameraModel, OpenCVImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(FullOpenCVCameraModel,
                                    FullOpenCVImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(FOVCameraModel, FOVImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SimpleRadialFisheyeCameraModel,
                                    SimpleRadialFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(RadialFisheyeCameraModel,
                                    RadialFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(OpenCVFisheyeCameraModel,
                                    OpenCVFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(ThinPrismFisheyeCameraModel,
                                    ThinPrismFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(RadTanThinPrismFisheyeModel,
                                    RadTanThinPrismFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SimpleFisheyeCameraModel,
                                    SimpleFisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(FisheyeCameraModel,
                                    FisheyeImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SimpleDivisionCameraModel,
                                    SimpleDivisionImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(DivisionCameraModel,
                                    DivisionImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(EUCMCameraModel, EUCMImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(EquirectangularCameraModel,
                                    EquirectangularImgFromCamWithJac)
COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC(SkewedPinholeCameraModel,
                                    SkewedPinholeImgFromCamWithJac)

#undef COLMAP_DEFINE_IMG_FROM_CAM_WITH_JAC

}  // namespace colmap
