#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialPrincipalPoint_update_r_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialPrincipalPointUpdateRFirstKernel(
    float* SimpleRadialPrincipalPoint_r_k, unsigned int SimpleRadialPrincipalPoint_r_k_num_alloc,
    float* SimpleRadialPrincipalPoint_w, unsigned int SimpleRadialPrincipalPoint_w_num_alloc,
    const float* const negalpha, float* out_SimpleRadialPrincipalPoint_r_kp1,
    unsigned int out_SimpleRadialPrincipalPoint_r_kp1_num_alloc,
    float* const out_SimpleRadialPrincipalPoint_r_0_norm2_tot,
    float* const out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float out_SimpleRadialPrincipalPoint_r_0_norm2_tot_local[1];

  __shared__ float out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(SimpleRadialPrincipalPoint_r_k,
                                         0 * SimpleRadialPrincipalPoint_r_k_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(SimpleRadialPrincipalPoint_w,
                                         0 * SimpleRadialPrincipalPoint_w_num_alloc,
                                         global_thread_idx, r2, r3);
  };
  LoadUnique<1, float, float>(negalpha, 0, (float*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float*)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r2 = fmaf(r2, r4, r0);
    r4 = fmaf(r3, r4, r1);
    WriteIdx2<1024, float, float, float2>(out_SimpleRadialPrincipalPoint_r_kp1,
                                          0 * out_SimpleRadialPrincipalPoint_r_kp1_num_alloc,
                                          global_thread_idx, r2, r4);
    r1 = fmaf(r1, r1, r0 * r0);
  };
  SumStore<float>(out_SimpleRadialPrincipalPoint_r_0_norm2_tot_local, (float*)inout_shared, 0,
                  global_thread_idx < problem_size, r1);
  if (global_thread_idx < problem_size) {
    r2 = fmaf(r2, r2, r4 * r4);
  };
  SumStore<float>(out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot_local, (float*)inout_shared, 0,
                  global_thread_idx < problem_size, r2);
  SumFlushFinal<float>(out_SimpleRadialPrincipalPoint_r_0_norm2_tot_local,
                       out_SimpleRadialPrincipalPoint_r_0_norm2_tot, 1);
  SumFlushFinal<float>(out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot_local,
                       out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot, 1);
}

void SimpleRadialPrincipalPointUpdateRFirst(
    float* SimpleRadialPrincipalPoint_r_k, unsigned int SimpleRadialPrincipalPoint_r_k_num_alloc,
    float* SimpleRadialPrincipalPoint_w, unsigned int SimpleRadialPrincipalPoint_w_num_alloc,
    const float* const negalpha, float* out_SimpleRadialPrincipalPoint_r_kp1,
    unsigned int out_SimpleRadialPrincipalPoint_r_kp1_num_alloc,
    float* const out_SimpleRadialPrincipalPoint_r_0_norm2_tot,
    float* const out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialPrincipalPointUpdateRFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 4096);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPrincipalPointUpdateRFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialPrincipalPointUpdateRFirstKernel<<<n_blocks, 1024, 4096>>>(
      SimpleRadialPrincipalPoint_r_k, SimpleRadialPrincipalPoint_r_k_num_alloc,
      SimpleRadialPrincipalPoint_w, SimpleRadialPrincipalPoint_w_num_alloc, negalpha,
      out_SimpleRadialPrincipalPoint_r_kp1, out_SimpleRadialPrincipalPoint_r_kp1_num_alloc,
      out_SimpleRadialPrincipalPoint_r_0_norm2_tot, out_SimpleRadialPrincipalPoint_r_kp1_norm2_tot,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialPrincipalPointUpdateRFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
