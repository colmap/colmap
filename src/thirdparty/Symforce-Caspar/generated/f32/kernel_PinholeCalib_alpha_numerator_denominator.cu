#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_PinholeCalib_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeCalibAlphaNumeratorDenominatorKernel(
        float *PinholeCalib_p_kp1, unsigned int PinholeCalib_p_kp1_num_alloc,
        float *PinholeCalib_r_k, unsigned int PinholeCalib_r_k_num_alloc,
        float *PinholeCalib_w, unsigned int PinholeCalib_w_num_alloc,
        float *const PinholeCalib_total_ag, float *const PinholeCalib_total_ac,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float PinholeCalib_total_ag_local[1];

  __shared__ float PinholeCalib_total_ac_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(PinholeCalib_p_kp1,
                                         0 * PinholeCalib_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(PinholeCalib_r_k,
                                         0 * PinholeCalib_r_k_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r5 = fmaf(r1, r5, r3 * r7);
    r5 = fmaf(r2, r6, r5);
    r5 = fmaf(r0, r4, r5);
  };
  SumStore<float>(PinholeCalib_total_ag_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r5);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(PinholeCalib_w,
                                         0 * PinholeCalib_w_num_alloc,
                                         global_thread_idx, r5, r4, r6, r7);
    r4 = fmaf(r1, r4, r2 * r6);
    r4 = fmaf(r0, r5, r4);
    r4 = fmaf(r3, r7, r4);
  };
  SumStore<float>(PinholeCalib_total_ac_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r4);
  SumFlushFinal<float>(PinholeCalib_total_ag_local, PinholeCalib_total_ag, 1);
  SumFlushFinal<float>(PinholeCalib_total_ac_local, PinholeCalib_total_ac, 1);
}

void PinholeCalibAlphaNumeratorDenominator(
    float *PinholeCalib_p_kp1, unsigned int PinholeCalib_p_kp1_num_alloc,
    float *PinholeCalib_r_k, unsigned int PinholeCalib_r_k_num_alloc,
    float *PinholeCalib_w, unsigned int PinholeCalib_w_num_alloc,
    float *const PinholeCalib_total_ag, float *const PinholeCalib_total_ac,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeCalibAlphaNumeratorDenominatorKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 128);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeCalibAlphaNumeratorDenominatorKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeCalibAlphaNumeratorDenominatorKernel<<<n_blocks, 1024, 128>>>(
      PinholeCalib_p_kp1, PinholeCalib_p_kp1_num_alloc, PinholeCalib_r_k,
      PinholeCalib_r_k_num_alloc, PinholeCalib_w, PinholeCalib_w_num_alloc,
      PinholeCalib_total_ag, PinholeCalib_total_ac, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "PinholeCalibAlphaNumeratorDenominatorKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar