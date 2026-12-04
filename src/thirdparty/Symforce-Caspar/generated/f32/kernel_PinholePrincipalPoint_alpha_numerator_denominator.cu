#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_PinholePrincipalPoint_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholePrincipalPointAlphaNumeratorDenominatorKernel(
        float *PinholePrincipalPoint_p_kp1,
        unsigned int PinholePrincipalPoint_p_kp1_num_alloc,
        float *PinholePrincipalPoint_r_k,
        unsigned int PinholePrincipalPoint_r_k_num_alloc,
        float *PinholePrincipalPoint_w,
        unsigned int PinholePrincipalPoint_w_num_alloc,
        float *const PinholePrincipalPoint_total_ag,
        float *const PinholePrincipalPoint_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float PinholePrincipalPoint_total_ag_local[1];

  __shared__ float PinholePrincipalPoint_total_ac_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(
        PinholePrincipalPoint_p_kp1, 0 * PinholePrincipalPoint_p_kp1_num_alloc,
        global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(
        PinholePrincipalPoint_r_k, 0 * PinholePrincipalPoint_r_k_num_alloc,
        global_thread_idx, r2, r3);
    r2 = fmaf(r0, r2, r1 * r3);
  };
  SumStore<float>(PinholePrincipalPoint_total_ag_local, (float *)inout_shared,
                  0, global_thread_idx < problem_size, r2);
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(PinholePrincipalPoint_w,
                                         0 * PinholePrincipalPoint_w_num_alloc,
                                         global_thread_idx, r2, r3);
    r3 = fmaf(r1, r3, r0 * r2);
  };
  SumStore<float>(PinholePrincipalPoint_total_ac_local, (float *)inout_shared,
                  0, global_thread_idx < problem_size, r3);
  SumFlushFinal<float>(PinholePrincipalPoint_total_ag_local,
                       PinholePrincipalPoint_total_ag, 1);
  SumFlushFinal<float>(PinholePrincipalPoint_total_ac_local,
                       PinholePrincipalPoint_total_ac, 1);
}

void PinholePrincipalPointAlphaNumeratorDenominator(
    float *PinholePrincipalPoint_p_kp1,
    unsigned int PinholePrincipalPoint_p_kp1_num_alloc,
    float *PinholePrincipalPoint_r_k,
    unsigned int PinholePrincipalPoint_r_k_num_alloc,
    float *PinholePrincipalPoint_w,
    unsigned int PinholePrincipalPoint_w_num_alloc,
    float *const PinholePrincipalPoint_total_ag,
    float *const PinholePrincipalPoint_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholePrincipalPointAlphaNumeratorDenominatorKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 128);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholePrincipalPointAlphaNumeratorDenominatorKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholePrincipalPointAlphaNumeratorDenominatorKernel<<<n_blocks, 1024, 128>>>(
      PinholePrincipalPoint_p_kp1, PinholePrincipalPoint_p_kp1_num_alloc,
      PinholePrincipalPoint_r_k, PinholePrincipalPoint_r_k_num_alloc,
      PinholePrincipalPoint_w, PinholePrincipalPoint_w_num_alloc,
      PinholePrincipalPoint_total_ag, PinholePrincipalPoint_total_ac,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholePrincipalPointAlphaNumeratorDe"
                                         "nominatorKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

} // namespace caspar