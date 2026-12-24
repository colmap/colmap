#pragma once

#include <cuda_runtime.h>

namespace caspar {

void PinholePrincipalPointStartW(float* PinholePrincipalPoint_precond_diag,
                                 unsigned int PinholePrincipalPoint_precond_diag_num_alloc,
                                 const float* const diag, float* PinholePrincipalPoint_p,
                                 unsigned int PinholePrincipalPoint_p_num_alloc,
                                 float* out_PinholePrincipalPoint_w,
                                 unsigned int out_PinholePrincipalPoint_w_num_alloc,
                                 size_t problem_size);

}  // namespace caspar
