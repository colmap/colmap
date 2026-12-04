#pragma once

#include <cuda_runtime.h>

namespace caspar {

void PinholePrincipalPointRetract(double* PinholePrincipalPoint,
                                  unsigned int PinholePrincipalPoint_num_alloc, double* delta,
                                  unsigned int delta_num_alloc,
                                  double* out_PinholePrincipalPoint_retracted,
                                  unsigned int out_PinholePrincipalPoint_retracted_num_alloc,
                                  size_t problem_size);

}  // namespace caspar
