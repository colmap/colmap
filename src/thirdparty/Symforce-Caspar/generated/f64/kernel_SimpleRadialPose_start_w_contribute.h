#pragma once

#include <cuda_runtime.h>

namespace caspar {

void SimpleRadialPoseStartWContribute(double* SimpleRadialPose_precond_diag,
                                      unsigned int SimpleRadialPose_precond_diag_num_alloc,
                                      const double* const diag, double* SimpleRadialPose_p,
                                      unsigned int SimpleRadialPose_p_num_alloc,
                                      double* out_SimpleRadialPose_w,
                                      unsigned int out_SimpleRadialPose_w_num_alloc,
                                      size_t problem_size);

}  // namespace caspar
