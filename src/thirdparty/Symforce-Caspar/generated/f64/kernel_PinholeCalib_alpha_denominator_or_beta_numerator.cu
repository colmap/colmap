#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_PinholeCalib_alpha_denominator_or_beta_numerator.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeCalibAlphaDenominatorOrBetaNumeratorKernel(
        double *PinholeCalib_p_kp1, unsigned int PinholeCalib_p_kp1_num_alloc,
        double *PinholeCalib_w, unsigned int PinholeCalib_w_num_alloc,
        double *const PinholeCalib_out, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ double PinholeCalib_out_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(PinholeCalib_p_kp1,
                                            2 * PinholeCalib_p_kp1_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(PinholeCalib_w,
                                            2 * PinholeCalib_w_num_alloc,
                                            global_thread_idx, r2, r3);
    ReadIdx2<1024, double, double, double2>(PinholeCalib_p_kp1,
                                            0 * PinholeCalib_p_kp1_num_alloc,
                                            global_thread_idx, r4, r5);
    ReadIdx2<1024, double, double, double2>(PinholeCalib_w,
                                            0 * PinholeCalib_w_num_alloc,
                                            global_thread_idx, r6, r7);
    r7 = fma(r5, r7, r0 * r2);
    r7 = fma(r4, r6, r7);
    r7 = fma(r1, r3, r7);
  };
  SumStore<double>(PinholeCalib_out_local, (double *)inout_shared, 0,
                   global_thread_idx < problem_size, r7);
  SumFlushFinal<double>(PinholeCalib_out_local, PinholeCalib_out, 1);
}

void PinholeCalibAlphaDenominatorOrBetaNumerator(
    double *PinholeCalib_p_kp1, unsigned int PinholeCalib_p_kp1_num_alloc,
    double *PinholeCalib_w, unsigned int PinholeCalib_w_num_alloc,
    double *const PinholeCalib_out, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeCalibAlphaDenominatorOrBetaNumeratorKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 256);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeCalibAlphaDenominatorOrBetaNumeratorKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeCalibAlphaDenominatorOrBetaNumeratorKernel<<<n_blocks, 1024, 256>>>(
      PinholeCalib_p_kp1, PinholeCalib_p_kp1_num_alloc, PinholeCalib_w,
      PinholeCalib_w_num_alloc, PinholeCalib_out, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeCalibAlphaDenominatorOrBetaNum"
                                         "eratorKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

} // namespace caspar