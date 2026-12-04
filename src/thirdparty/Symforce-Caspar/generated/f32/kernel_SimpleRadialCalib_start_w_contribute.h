#pragma once

#include <cuda_runtime.h>

namespace caspar {

void SimpleRadialCalibStartWContribute(float* SimpleRadialCalib_precond_diag,
                                       unsigned int SimpleRadialCalib_precond_diag_num_alloc,
                                       const float* const diag, float* SimpleRadialCalib_p,
                                       unsigned int SimpleRadialCalib_p_num_alloc,
                                       float* out_SimpleRadialCalib_w,
                                       unsigned int out_SimpleRadialCalib_w_num_alloc,
                                       size_t problem_size);

}  // namespace caspar
