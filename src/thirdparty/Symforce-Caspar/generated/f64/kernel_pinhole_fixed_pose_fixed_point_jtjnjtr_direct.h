#pragma once

#include <cuda_runtime.h>

#include "shared_indices.h"

namespace caspar {

void PinholeFixedPoseFixedPointJtjnjtrDirect(double* calib_njtr, unsigned int calib_njtr_num_alloc,
                                             SharedIndex* calib_njtr_indices, double* calib_jac,
                                             unsigned int calib_jac_num_alloc,
                                             double* const out_calib_njtr,
                                             unsigned int out_calib_njtr_num_alloc,
                                             size_t problem_size);

}  // namespace caspar
