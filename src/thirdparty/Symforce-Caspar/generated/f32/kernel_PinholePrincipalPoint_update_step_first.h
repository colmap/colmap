#pragma once

#include <cuda_runtime.h>

namespace caspar {

void PinholePrincipalPointUpdateStepFirst(float* PinholePrincipalPoint_p_kp1,
                                          unsigned int PinholePrincipalPoint_p_kp1_num_alloc,
                                          const float* const alpha,
                                          float* out_PinholePrincipalPoint_step_kp1,
                                          unsigned int out_PinholePrincipalPoint_step_kp1_num_alloc,
                                          size_t problem_size);

}  // namespace caspar
