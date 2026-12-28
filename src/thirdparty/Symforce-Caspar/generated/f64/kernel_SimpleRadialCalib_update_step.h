#pragma once

#include <cuda_runtime.h>

namespace caspar {

void SimpleRadialCalibUpdateStep(double* SimpleRadialCalib_step_k,
                                 unsigned int SimpleRadialCalib_step_k_num_alloc,
                                 double* SimpleRadialCalib_p_kp1,
                                 unsigned int SimpleRadialCalib_p_kp1_num_alloc,
                                 const double* const alpha, double* out_SimpleRadialCalib_step_kp1,
                                 unsigned int out_SimpleRadialCalib_step_kp1_num_alloc,
                                 size_t problem_size);

}  // namespace caspar
