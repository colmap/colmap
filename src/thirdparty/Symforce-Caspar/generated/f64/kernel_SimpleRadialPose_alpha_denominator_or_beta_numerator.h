#pragma once

#include <cuda_runtime.h>

namespace caspar {

void SimpleRadialPoseAlphaDenominatorOrBetaNumerator(double* SimpleRadialPose_p_kp1,
                                                     unsigned int SimpleRadialPose_p_kp1_num_alloc,
                                                     double* SimpleRadialPose_w,
                                                     unsigned int SimpleRadialPose_w_num_alloc,
                                                     double* const SimpleRadialPose_out,
                                                     size_t problem_size);

}  // namespace caspar
