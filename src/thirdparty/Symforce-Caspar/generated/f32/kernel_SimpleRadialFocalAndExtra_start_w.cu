#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialFocalAndExtra_start_w.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialFocalAndExtraStartWKernel(
    float* SimpleRadialFocalAndExtra_precond_diag,
    unsigned int SimpleRadialFocalAndExtra_precond_diag_num_alloc, const float* const diag,
    float* SimpleRadialFocalAndExtra_p, unsigned int SimpleRadialFocalAndExtra_p_num_alloc,
    float* out_SimpleRadialFocalAndExtra_w, unsigned int out_SimpleRadialFocalAndExtra_w_num_alloc,
    size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(SimpleRadialFocalAndExtra_precond_diag,
                                         0 * SimpleRadialFocalAndExtra_precond_diag_num_alloc,
                                         global_thread_idx, r0, r1);
  };
  LoadUnique<1, float, float>(diag, 0, (float*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float*)inout_shared, 0, r2);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = r0 * r2;
    ReadIdx2<1024, float, float, float2>(SimpleRadialFocalAndExtra_p,
                                         0 * SimpleRadialFocalAndExtra_p_num_alloc,
                                         global_thread_idx, r3, r4);
    r0 = r0 * r3;
    r2 = r1 * r2;
    r2 = r2 * r4;
    WriteIdx2<1024, float, float, float2>(out_SimpleRadialFocalAndExtra_w,
                                          0 * out_SimpleRadialFocalAndExtra_w_num_alloc,
                                          global_thread_idx, r0, r2);
  };
}

void SimpleRadialFocalAndExtraStartW(float* SimpleRadialFocalAndExtra_precond_diag,
                                     unsigned int SimpleRadialFocalAndExtra_precond_diag_num_alloc,
                                     const float* const diag, float* SimpleRadialFocalAndExtra_p,
                                     unsigned int SimpleRadialFocalAndExtra_p_num_alloc,
                                     float* out_SimpleRadialFocalAndExtra_w,
                                     unsigned int out_SimpleRadialFocalAndExtra_w_num_alloc,
                                     size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialFocalAndExtraStartWKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialFocalAndExtraStartWKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialFocalAndExtraStartWKernel<<<n_blocks, 1024, 4096>>>(
      SimpleRadialFocalAndExtra_precond_diag, SimpleRadialFocalAndExtra_precond_diag_num_alloc,
      diag, SimpleRadialFocalAndExtra_p, SimpleRadialFocalAndExtra_p_num_alloc,
      out_SimpleRadialFocalAndExtra_w, out_SimpleRadialFocalAndExtra_w_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialFocalAndExtraStartWKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
