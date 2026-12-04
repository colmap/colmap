#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_SimpleRadialPose_alpha_numerator_denominator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialPoseAlphaNumeratorDenominatorKernel(
        double *SimpleRadialPose_p_kp1,
        unsigned int SimpleRadialPose_p_kp1_num_alloc,
        double *SimpleRadialPose_r_k,
        unsigned int SimpleRadialPose_r_k_num_alloc, double *SimpleRadialPose_w,
        unsigned int SimpleRadialPose_w_num_alloc,
        double *const SimpleRadialPose_total_ag,
        double *const SimpleRadialPose_total_ac, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ double SimpleRadialPose_total_ag_local[1];

  __shared__ double SimpleRadialPose_total_ac_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0, r10 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_p_kp1, 2 * SimpleRadialPose_p_kp1_num_alloc,
        global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            2 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r2, r3);
    r2 = fma(r0, r2, r1 * r3);
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_p_kp1, 0 * SimpleRadialPose_p_kp1_num_alloc,
        global_thread_idx, r3, r4);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            0 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r5, r6);
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_p_kp1, 4 * SimpleRadialPose_p_kp1_num_alloc,
        global_thread_idx, r7, r8);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            4 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r9, r10);
    r2 = fma(r3, r5, r2);
    r2 = fma(r7, r9, r2);
    r2 = fma(r4, r6, r2);
    r2 = fma(r8, r10, r2);
  };
  SumStore<double>(SimpleRadialPose_total_ag_local, (double *)inout_shared, 0,
                   global_thread_idx < problem_size, r2);
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w,
                                            4 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r2, r10);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w,
                                            0 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r6, r9);
    r6 = fma(r3, r6, r8 * r10);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w,
                                            2 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r3, r10);
    r6 = fma(r4, r9, r6);
    r6 = fma(r1, r10, r6);
    r6 = fma(r7, r2, r6);
    r6 = fma(r0, r3, r6);
  };
  SumStore<double>(SimpleRadialPose_total_ac_local, (double *)inout_shared, 0,
                   global_thread_idx < problem_size, r6);
  SumFlushFinal<double>(SimpleRadialPose_total_ag_local,
                        SimpleRadialPose_total_ag, 1);
  SumFlushFinal<double>(SimpleRadialPose_total_ac_local,
                        SimpleRadialPose_total_ac, 1);
}

void SimpleRadialPoseAlphaNumeratorDenominator(
    double *SimpleRadialPose_p_kp1,
    unsigned int SimpleRadialPose_p_kp1_num_alloc, double *SimpleRadialPose_r_k,
    unsigned int SimpleRadialPose_r_k_num_alloc, double *SimpleRadialPose_w,
    unsigned int SimpleRadialPose_w_num_alloc,
    double *const SimpleRadialPose_total_ag,
    double *const SimpleRadialPose_total_ac, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialPoseAlphaNumeratorDenominatorKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 256);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialPoseAlphaNumeratorDenominatorKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialPoseAlphaNumeratorDenominatorKernel<<<n_blocks, 1024, 256>>>(
      SimpleRadialPose_p_kp1, SimpleRadialPose_p_kp1_num_alloc,
      SimpleRadialPose_r_k, SimpleRadialPose_r_k_num_alloc, SimpleRadialPose_w,
      SimpleRadialPose_w_num_alloc, SimpleRadialPose_total_ag,
      SimpleRadialPose_total_ac, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialPoseAlphaNumeratorDenominatorKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar