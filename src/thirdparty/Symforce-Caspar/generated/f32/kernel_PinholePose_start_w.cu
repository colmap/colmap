#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_PinholePose_start_w.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholePoseStartWKernel(float *PinholePose_precond_diag,
                            unsigned int PinholePose_precond_diag_num_alloc,
                            const float *const diag, float *PinholePose_p,
                            unsigned int PinholePose_p_num_alloc,
                            float *out_PinholePose_w,
                            unsigned int out_PinholePose_w_num_alloc,
                            size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(PinholePose_precond_diag,
                                         0 * PinholePose_precond_diag_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadUnique<1, float, float>(diag, 0, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float *)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = r0 * r4;
    ReadIdx4<1024, float, float, float4>(PinholePose_p,
                                         0 * PinholePose_p_num_alloc,
                                         global_thread_idx, r5, r6, r7, r8);
    r0 = r0 * r5;
    r1 = r1 * r4;
    r1 = r1 * r6;
    r2 = r2 * r4;
    r2 = r2 * r7;
    r3 = r3 * r4;
    r3 = r3 * r8;
    WriteIdx4<1024, float, float, float4>(out_PinholePose_w,
                                          0 * out_PinholePose_w_num_alloc,
                                          global_thread_idx, r0, r1, r2, r3);
    ReadIdx2<1024, float, float, float2>(PinholePose_precond_diag,
                                         4 * PinholePose_precond_diag_num_alloc,
                                         global_thread_idx, r3, r2);
    r3 = r3 * r4;
    ReadIdx2<1024, float, float, float2>(
        PinholePose_p, 4 * PinholePose_p_num_alloc, global_thread_idx, r1, r0);
    r3 = r3 * r1;
    r4 = r2 * r4;
    r4 = r4 * r0;
    WriteIdx2<1024, float, float, float2>(out_PinholePose_w,
                                          4 * out_PinholePose_w_num_alloc,
                                          global_thread_idx, r3, r4);
  };
}

void PinholePoseStartW(float *PinholePose_precond_diag,
                       unsigned int PinholePose_precond_diag_num_alloc,
                       const float *const diag, float *PinholePose_p,
                       unsigned int PinholePose_p_num_alloc,
                       float *out_PinholePose_w,
                       unsigned int out_PinholePose_w_num_alloc,
                       size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholePoseStartWKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 4096);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholePoseStartWKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholePoseStartWKernel<<<n_blocks, 1024, 4096>>>(
      PinholePose_precond_diag, PinholePose_precond_diag_num_alloc, diag,
      PinholePose_p, PinholePose_p_num_alloc, out_PinholePose_w,
      out_PinholePose_w_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholePoseStartWKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar