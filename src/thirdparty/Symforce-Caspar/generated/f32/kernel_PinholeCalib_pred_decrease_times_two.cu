#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholeCalib_pred_decrease_times_two.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeCalibPredDecreaseTimesTwoKernel(
    float* PinholeCalib_step, unsigned int PinholeCalib_step_num_alloc,
    float* PinholeCalib_precond_diag, unsigned int PinholeCalib_precond_diag_num_alloc,
    const float* const diag, float* PinholeCalib_njtr, unsigned int PinholeCalib_njtr_num_alloc,
    float* const out_PinholeCalib_pred_dec, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float out_PinholeCalib_pred_dec_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
        r11 = 0, r12 = 0, r13 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(PinholeCalib_step, 0 * PinholeCalib_step_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(PinholeCalib_njtr, 0 * PinholeCalib_njtr_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    ReadIdx4<1024, float, float, float4>(PinholeCalib_precond_diag,
                                         0 * PinholeCalib_precond_diag_num_alloc, global_thread_idx,
                                         r8, r9, r10, r11);
    r12 = r3 * r11;
  };
  LoadUnique<1, float, float>(diag, 0, (float*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<float>((float*)inout_shared, 0, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = fmaf(r13, r12, r7);
    r7 = r2 * r10;
    r7 = fmaf(r13, r7, r6);
    r7 = fmaf(r2, r7, r3 * r12);
    r12 = r0 * r8;
    r12 = fmaf(r13, r12, r4);
    r4 = r1 * r9;
    r4 = fmaf(r13, r4, r5);
    r7 = fmaf(r0, r12, r7);
    r7 = fmaf(r1, r4, r7);
  };
  SumStore<float>(out_PinholeCalib_pred_dec_local, (float*)inout_shared, 0,
                  global_thread_idx < problem_size, r7);
  SumFlushFinal<float>(out_PinholeCalib_pred_dec_local, out_PinholeCalib_pred_dec, 1);
}

void PinholeCalibPredDecreaseTimesTwo(float* PinholeCalib_step,
                                      unsigned int PinholeCalib_step_num_alloc,
                                      float* PinholeCalib_precond_diag,
                                      unsigned int PinholeCalib_precond_diag_num_alloc,
                                      const float* const diag, float* PinholeCalib_njtr,
                                      unsigned int PinholeCalib_njtr_num_alloc,
                                      float* const out_PinholeCalib_pred_dec, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      PinholeCalibPredDecreaseTimesTwoKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeCalibPredDecreaseTimesTwoKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholeCalibPredDecreaseTimesTwoKernel<<<n_blocks, 1024, 4096>>>(
      PinholeCalib_step, PinholeCalib_step_num_alloc, PinholeCalib_precond_diag,
      PinholeCalib_precond_diag_num_alloc, diag, PinholeCalib_njtr, PinholeCalib_njtr_num_alloc,
      out_PinholeCalib_pred_dec, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeCalibPredDecreaseTimesTwoKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
