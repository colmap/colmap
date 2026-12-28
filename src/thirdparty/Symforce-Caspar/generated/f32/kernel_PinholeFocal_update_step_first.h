#pragma once

#include <cuda_runtime.h>

namespace caspar {

void PinholeFocalUpdateStepFirst(float* PinholeFocal_p_kp1,
                                 unsigned int PinholeFocal_p_kp1_num_alloc,
                                 const float* const alpha, float* out_PinholeFocal_step_kp1,
                                 unsigned int out_PinholeFocal_step_kp1_num_alloc,
                                 size_t problem_size);

}  // namespace caspar
