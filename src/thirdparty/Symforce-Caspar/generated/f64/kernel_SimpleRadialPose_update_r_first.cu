#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialPose_update_r_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialPoseUpdateRFirstKernel(
    double* SimpleRadialPose_r_k, unsigned int SimpleRadialPose_r_k_num_alloc,
    double* SimpleRadialPose_w, unsigned int SimpleRadialPose_w_num_alloc,
    const double* const negalpha, double* out_SimpleRadialPose_r_kp1,
    unsigned int out_SimpleRadialPose_r_kp1_num_alloc,
    double* const out_SimpleRadialPose_r_0_norm2_tot,
    double* const out_SimpleRadialPose_r_kp1_norm2_tot, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  __shared__ double out_SimpleRadialPose_r_0_norm2_tot_local[1];

  __shared__ double out_SimpleRadialPose_r_kp1_norm2_tot_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_r_k, 0 * SimpleRadialPose_r_k_num_alloc, global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w, 0 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r2, r3);
  };
  LoadUnique<1, double, double>(negalpha, 0, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double*)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r2 = fma(r2, r4, r0);
    r3 = fma(r3, r4, r1);
    WriteIdx2<1024, double, double, double2>(out_SimpleRadialPose_r_kp1,
                                             0 * out_SimpleRadialPose_r_kp1_num_alloc,
                                             global_thread_idx, r2, r3);
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_r_k, 2 * SimpleRadialPose_r_k_num_alloc, global_thread_idx, r5, r6);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w, 2 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r7, r8);
    r7 = fma(r7, r4, r5);
    r8 = fma(r8, r4, r6);
    WriteIdx2<1024, double, double, double2>(out_SimpleRadialPose_r_kp1,
                                             2 * out_SimpleRadialPose_r_kp1_num_alloc,
                                             global_thread_idx, r7, r8);
    ReadIdx2<1024, double, double, double2>(
        SimpleRadialPose_r_k, 4 * SimpleRadialPose_r_k_num_alloc, global_thread_idx, r9, r10);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_w, 4 * SimpleRadialPose_w_num_alloc,
                                            global_thread_idx, r11, r12);
    r11 = fma(r11, r4, r9);
    r4 = fma(r12, r4, r10);
    WriteIdx2<1024, double, double, double2>(out_SimpleRadialPose_r_kp1,
                                             4 * out_SimpleRadialPose_r_kp1_num_alloc,
                                             global_thread_idx, r11, r4);
    r6 = fma(r6, r6, r5 * r5);
    r6 = fma(r10, r10, r6);
    r6 = fma(r1, r1, r6);
    r6 = fma(r9, r9, r6);
    r6 = fma(r0, r0, r6);
  };
  SumStore<double>(out_SimpleRadialPose_r_0_norm2_tot_local, (double*)inout_shared, 0,
                   global_thread_idx < problem_size, r6);
  if (global_thread_idx < problem_size) {
    r11 = fma(r11, r11, r3 * r3);
    r11 = fma(r4, r4, r11);
    r11 = fma(r2, r2, r11);
    r11 = fma(r8, r8, r11);
    r11 = fma(r7, r7, r11);
  };
  SumStore<double>(out_SimpleRadialPose_r_kp1_norm2_tot_local, (double*)inout_shared, 0,
                   global_thread_idx < problem_size, r11);
  SumFlushFinal<double>(out_SimpleRadialPose_r_0_norm2_tot_local,
                        out_SimpleRadialPose_r_0_norm2_tot, 1);
  SumFlushFinal<double>(out_SimpleRadialPose_r_kp1_norm2_tot_local,
                        out_SimpleRadialPose_r_kp1_norm2_tot, 1);
}

void SimpleRadialPoseUpdateRFirst(double* SimpleRadialPose_r_k,
                                  unsigned int SimpleRadialPose_r_k_num_alloc,
                                  double* SimpleRadialPose_w,
                                  unsigned int SimpleRadialPose_w_num_alloc,
                                  const double* const negalpha, double* out_SimpleRadialPose_r_kp1,
                                  unsigned int out_SimpleRadialPose_r_kp1_num_alloc,
                                  double* const out_SimpleRadialPose_r_0_norm2_tot,
                                  double* const out_SimpleRadialPose_r_kp1_norm2_tot,
                                  size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialPoseUpdateRFirstKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPoseUpdateRFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialPoseUpdateRFirstKernel<<<n_blocks, 1024, 8192>>>(
      SimpleRadialPose_r_k, SimpleRadialPose_r_k_num_alloc, SimpleRadialPose_w,
      SimpleRadialPose_w_num_alloc, negalpha, out_SimpleRadialPose_r_kp1,
      out_SimpleRadialPose_r_kp1_num_alloc, out_SimpleRadialPose_r_0_norm2_tot,
      out_SimpleRadialPose_r_kp1_norm2_tot, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPoseUpdateRFirstKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
