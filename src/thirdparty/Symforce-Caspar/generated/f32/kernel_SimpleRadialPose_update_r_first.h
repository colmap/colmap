#pragma once

#include <cuda_runtime.h>

namespace caspar {

void SimpleRadialPoseUpdateRFirst(float* SimpleRadialPose_r_k,
                                  unsigned int SimpleRadialPose_r_k_num_alloc,
                                  float* SimpleRadialPose_w,
                                  unsigned int SimpleRadialPose_w_num_alloc,
                                  const float* const negalpha, float* out_SimpleRadialPose_r_kp1,
                                  unsigned int out_SimpleRadialPose_r_kp1_num_alloc,
                                  float* const out_SimpleRadialPose_r_0_norm2_tot,
                                  float* const out_SimpleRadialPose_r_kp1_norm2_tot,
                                  size_t problem_size);

}  // namespace caspar
