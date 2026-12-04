#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_SimpleRadialCalib_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialCalibAlphaDenominatorOrBetaNumeratorKernel(
        float *SimpleRadialCalib_p_kp1,
        unsigned int SimpleRadialCalib_p_kp1_num_alloc,
        float *SimpleRadialCalib_w, unsigned int SimpleRadialCalib_w_num_alloc,
        float *const SimpleRadialCalib_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ float SimpleRadialCalib_out_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(SimpleRadialCalib_p_kp1,
                                         0 * SimpleRadialCalib_p_kp1_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
    ReadIdx4<1024, float, float, float4>(SimpleRadialCalib_w,
                                         0 * SimpleRadialCalib_w_num_alloc,
                                         global_thread_idx, r4, r5, r6, r7);
    r6 = fmaf(r2, r6, r1 * r5);
    r6 = fmaf(r0, r4, r6);
    r6 = fmaf(r3, r7, r6);
  };
  SumStore<float>(SimpleRadialCalib_out_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r6);
  SumFlushFinal<float>(SimpleRadialCalib_out_local, SimpleRadialCalib_out, 1);
}

void SimpleRadialCalibAlphaDenominatorOrBetaNumerator(
    float *SimpleRadialCalib_p_kp1,
    unsigned int SimpleRadialCalib_p_kp1_num_alloc, float *SimpleRadialCalib_w,
    unsigned int SimpleRadialCalib_w_num_alloc,
    float *const SimpleRadialCalib_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialCalibAlphaDenominatorOrBetaNumeratorKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 128);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialCalibAlphaDenominatorOrBetaNumeratorKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialCalibAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks, 1024,
                                                           128>>>(
      SimpleRadialCalib_p_kp1, SimpleRadialCalib_p_kp1_num_alloc,
      SimpleRadialCalib_w, SimpleRadialCalib_w_num_alloc, SimpleRadialCalib_out,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialCalibAlphaDenominatorOrBe"
                                         "taNumeratorKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

} // namespace caspar