#pragma once

#include <cuda_runtime.h>

namespace caspar {

void PinholePrincipalPointUpdateStepFirst(double* PinholePrincipalPoint_p_kp1,
                                          unsigned int PinholePrincipalPoint_p_kp1_num_alloc,
                                          const double* const alpha,
                                          double* out_PinholePrincipalPoint_step_kp1,
                                          unsigned int out_PinholePrincipalPoint_step_kp1_num_alloc,
                                          size_t problem_size);

}  // namespace caspar
