#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_Point_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PointAlphaNumeratorDenominatorKernel(float* Point_p_kp1, unsigned int Point_p_kp1_num_alloc,
                                         float* Point_r_k, unsigned int Point_r_k_num_alloc,
                                         float* Point_w, unsigned int Point_w_num_alloc,
                                         float* const Point_total_ag, float* const Point_total_ac,
                                         size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float Point_total_ag_local[1];

  __shared__ float Point_total_ac_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(Point_p_kp1, 0 * Point_p_kp1_num_alloc, global_thread_idx,
                                         r0, r1, r2);
    ReadIdx3<1024, float, float, float4>(Point_r_k, 0 * Point_r_k_num_alloc, global_thread_idx, r3,
                                         r4, r5);
    r4 = fmaf(r1, r4, r2 * r5);
    r4 = fmaf(r0, r3, r4);
  };
  SumStore<float>(Point_total_ag_local, (float*)inout_shared, 0, global_thread_idx < problem_size,
                  r4);
  if (global_thread_idx < problem_size) {
    ReadIdx3<1024, float, float, float4>(Point_w, 0 * Point_w_num_alloc, global_thread_idx, r4, r3,
                                         r5);
    r4 = fmaf(r0, r4, r1 * r3);
    r4 = fmaf(r2, r5, r4);
  };
  SumStore<float>(Point_total_ac_local, (float*)inout_shared, 0, global_thread_idx < problem_size,
                  r4);
  SumFlushFinal<float>(Point_total_ag_local, Point_total_ag, 1);
  SumFlushFinal<float>(Point_total_ac_local, Point_total_ac, 1);
}

void PointAlphaNumeratorDenominator(float* Point_p_kp1, unsigned int Point_p_kp1_num_alloc,
                                    float* Point_r_k, unsigned int Point_r_k_num_alloc,
                                    float* Point_w, unsigned int Point_w_num_alloc,
                                    float* const Point_total_ag, float* const Point_total_ac,
                                    size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      PointAlphaNumeratorDenominatorKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 128);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PointAlphaNumeratorDenominatorKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PointAlphaNumeratorDenominatorKernel<<<n_blocks, 1024, 128>>>(
      Point_p_kp1, Point_p_kp1_num_alloc, Point_r_k, Point_r_k_num_alloc, Point_w,
      Point_w_num_alloc, Point_total_ag, Point_total_ac, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PointAlphaNumeratorDenominatorKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
