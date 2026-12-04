#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_SimpleRadialPose_update_Mp.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialPoseUpdateMpKernel(
    double *SimpleRadialPose_r_k, unsigned int SimpleRadialPose_r_k_num_alloc,
    double *SimpleRadialPose_Mp, unsigned int SimpleRadialPose_Mp_num_alloc,
    const double *const beta, double *out_SimpleRadialPose_Mp_kp1,
    unsigned int out_SimpleRadialPose_Mp_kp1_num_alloc,
    double *out_SimpleRadialPose_w,
    unsigned int out_SimpleRadialPose_w_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_Mp,
                                            0 * SimpleRadialPose_Mp_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            0 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r2, r3);
  };
  LoadUnique<1, double, double>(beta, 0, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r0 = fma(r0, r4, r2);
    r1 = fma(r1, r4, r3);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_Mp_kp1, 0 * out_SimpleRadialPose_Mp_kp1_num_alloc,
        global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_Mp,
                                            2 * SimpleRadialPose_Mp_num_alloc,
                                            global_thread_idx, r3, r2);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            2 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r5, r6);
    r3 = fma(r3, r4, r5);
    r2 = fma(r2, r4, r6);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_Mp_kp1, 2 * out_SimpleRadialPose_Mp_kp1_num_alloc,
        global_thread_idx, r3, r2);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_Mp,
                                            4 * SimpleRadialPose_Mp_num_alloc,
                                            global_thread_idx, r6, r5);
    ReadIdx2<1024, double, double, double2>(SimpleRadialPose_r_k,
                                            4 * SimpleRadialPose_r_k_num_alloc,
                                            global_thread_idx, r7, r8);
    r6 = fma(r6, r4, r7);
    r4 = fma(r5, r4, r8);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_Mp_kp1, 4 * out_SimpleRadialPose_Mp_kp1_num_alloc,
        global_thread_idx, r6, r4);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_w, 0 * out_SimpleRadialPose_w_num_alloc,
        global_thread_idx, r0, r1);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_w, 2 * out_SimpleRadialPose_w_num_alloc,
        global_thread_idx, r3, r2);
    WriteIdx2<1024, double, double, double2>(
        out_SimpleRadialPose_w, 4 * out_SimpleRadialPose_w_num_alloc,
        global_thread_idx, r6, r4);
  };
}

void SimpleRadialPoseUpdateMp(
    double *SimpleRadialPose_r_k, unsigned int SimpleRadialPose_r_k_num_alloc,
    double *SimpleRadialPose_Mp, unsigned int SimpleRadialPose_Mp_num_alloc,
    const double *const beta, double *out_SimpleRadialPose_Mp_kp1,
    unsigned int out_SimpleRadialPose_Mp_kp1_num_alloc,
    double *out_SimpleRadialPose_w,
    unsigned int out_SimpleRadialPose_w_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialPoseUpdateMpKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPoseUpdateMpKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialPoseUpdateMpKernel<<<n_blocks, 1024, 8192>>>(
      SimpleRadialPose_r_k, SimpleRadialPose_r_k_num_alloc, SimpleRadialPose_Mp,
      SimpleRadialPose_Mp_num_alloc, beta, out_SimpleRadialPose_Mp_kp1,
      out_SimpleRadialPose_Mp_kp1_num_alloc, out_SimpleRadialPose_w,
      out_SimpleRadialPose_w_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialPoseUpdateMpKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar