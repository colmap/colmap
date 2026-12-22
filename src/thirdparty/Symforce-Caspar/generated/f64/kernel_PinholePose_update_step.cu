#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholePose_update_step.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholePoseUpdateStepKernel(double* PinholePose_step_k,
                                unsigned int PinholePose_step_k_num_alloc,
                                double* PinholePose_p_kp1, unsigned int PinholePose_p_kp1_num_alloc,
                                const double* const alpha, double* out_PinholePose_step_kp1,
                                unsigned int out_PinholePose_step_kp1_num_alloc,
                                size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(PinholePose_step_k, 0 * PinholePose_step_k_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(PinholePose_p_kp1, 0 * PinholePose_p_kp1_num_alloc,
                                            global_thread_idx, r2, r3);
  };
  LoadUnique<1, double, double>(alpha, 0, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double*)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r2 = fma(r2, r4, r0);
    r3 = fma(r3, r4, r1);
    WriteIdx2<1024, double, double, double2>(out_PinholePose_step_kp1,
                                             0 * out_PinholePose_step_kp1_num_alloc,
                                             global_thread_idx, r2, r3);
    ReadIdx2<1024, double, double, double2>(PinholePose_step_k, 2 * PinholePose_step_k_num_alloc,
                                            global_thread_idx, r3, r2);
    ReadIdx2<1024, double, double, double2>(PinholePose_p_kp1, 2 * PinholePose_p_kp1_num_alloc,
                                            global_thread_idx, r1, r0);
    r1 = fma(r1, r4, r3);
    r0 = fma(r0, r4, r2);
    WriteIdx2<1024, double, double, double2>(out_PinholePose_step_kp1,
                                             2 * out_PinholePose_step_kp1_num_alloc,
                                             global_thread_idx, r1, r0);
    ReadIdx2<1024, double, double, double2>(PinholePose_step_k, 4 * PinholePose_step_k_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(PinholePose_p_kp1, 4 * PinholePose_p_kp1_num_alloc,
                                            global_thread_idx, r2, r3);
    r2 = fma(r2, r4, r0);
    r4 = fma(r3, r4, r1);
    WriteIdx2<1024, double, double, double2>(out_PinholePose_step_kp1,
                                             4 * out_PinholePose_step_kp1_num_alloc,
                                             global_thread_idx, r2, r4);
  };
}

void PinholePoseUpdateStep(double* PinholePose_step_k, unsigned int PinholePose_step_k_num_alloc,
                           double* PinholePose_p_kp1, unsigned int PinholePose_p_kp1_num_alloc,
                           const double* const alpha, double* out_PinholePose_step_kp1,
                           unsigned int out_PinholePose_step_kp1_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      PinholePoseUpdateStepKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholePoseUpdateStepKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholePoseUpdateStepKernel<<<n_blocks, 1024, 8192>>>(
      PinholePose_step_k, PinholePose_step_k_num_alloc, PinholePose_p_kp1,
      PinholePose_p_kp1_num_alloc, alpha, out_PinholePose_step_kp1,
      out_PinholePose_step_kp1_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholePoseUpdateStepKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
