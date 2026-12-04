#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialFixedPointJtjnjtrDirectKernel(
        double *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, double *pose_jac,
        unsigned int pose_jac_num_alloc, double *calib_njtr,
        unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
        double *calib_jac, unsigned int calib_jac_num_alloc,
        double *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        double *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int pose_njtr_indices_shared_offset = 16384;
  constexpr unsigned int calib_njtr_indices_shared_offset = 24576;

  SharedIndex *const pose_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_njtr_indices_shared_offset);
  pose_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const calib_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + calib_njtr_indices_shared_offset);
  calib_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
         r17 = 0, r18 = 0, r19 = 0, r20 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(pose_jac, 0 * pose_jac_num_alloc,
                                            global_thread_idx, r0, r1);
  };
  LoadShared<2, double, double>(calib_njtr, 2 * calib_njtr_num_alloc,
                                calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        calib_njtr_indices_loc[threadIdx.x].target, r2, r3);
  };
  __syncthreads();
  LoadShared<2, double, double>(calib_njtr, 0 * calib_njtr_num_alloc,
                                calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        calib_njtr_indices_loc[threadIdx.x].target, r4, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(calib_jac, 0 * calib_jac_num_alloc,
                                            global_thread_idx, r6, r7);
    r2 = fma(r4, r6, r2);
    ReadIdx2<1024, double, double, double2>(calib_jac, 2 * calib_jac_num_alloc,
                                            global_thread_idx, r8, r9);
    r2 = fma(r5, r8, r2);
    r4 = fma(r4, r7, r3);
    r4 = fma(r5, r9, r4);
    r5 = fma(r1, r4, r0 * r2);
    ReadIdx2<1024, double, double, double2>(pose_jac, 2 * pose_jac_num_alloc,
                                            global_thread_idx, r3, r10);
    r11 = fma(r10, r4, r3 * r2);
    WriteSum2<double, double>((double *)inout_shared, r5, r11);
  };
  FlushSumShared<2, double>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                            pose_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(pose_jac, 4 * pose_jac_num_alloc,
                                            global_thread_idx, r11, r5);
    r12 = fma(r5, r4, r11 * r2);
    ReadIdx2<1024, double, double, double2>(pose_jac, 6 * pose_jac_num_alloc,
                                            global_thread_idx, r13, r14);
    r15 = fma(r14, r4, r13 * r2);
    WriteSum2<double, double>((double *)inout_shared, r12, r15);
  };
  FlushSumShared<2, double>(out_pose_njtr, 2 * out_pose_njtr_num_alloc,
                            pose_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(pose_jac, 8 * pose_jac_num_alloc,
                                            global_thread_idx, r15, r12);
    r16 = fma(r12, r4, r15 * r2);
    ReadIdx2<1024, double, double, double2>(pose_jac, 10 * pose_jac_num_alloc,
                                            global_thread_idx, r17, r18);
    r2 = fma(r17, r2, r18 * r4);
    WriteSum2<double, double>((double *)inout_shared, r16, r2);
  };
  FlushSumShared<2, double>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                            pose_njtr_indices_loc, (double *)inout_shared);
  LoadShared<2, double, double>(pose_njtr, 4 * pose_njtr_num_alloc,
                                pose_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_njtr_indices_loc[threadIdx.x].target, r2, r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r15 = fma(r2, r15, r16 * r17);
  };
  LoadShared<2, double, double>(pose_njtr, 2 * pose_njtr_num_alloc,
                                pose_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_njtr_indices_loc[threadIdx.x].target, r17, r4);
  };
  __syncthreads();
  LoadShared<2, double, double>(pose_njtr, 0 * pose_njtr_num_alloc,
                                pose_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_njtr_indices_loc[threadIdx.x].target, r19, r20);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r15 = fma(r17, r11, r15);
    r15 = fma(r4, r13, r15);
    r15 = fma(r19, r0, r15);
    r15 = fma(r20, r3, r15);
    r14 = fma(r4, r14, r16 * r18);
    r14 = fma(r17, r5, r14);
    r14 = fma(r19, r1, r14);
    r14 = fma(r20, r10, r14);
    r14 = fma(r2, r12, r14);
    r7 = fma(r7, r14, r6 * r15);
    r9 = fma(r9, r14, r8 * r15);
    WriteSum2<double, double>((double *)inout_shared, r7, r9);
  };
  FlushSumShared<2, double>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                            calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<double, double>((double *)inout_shared, r15, r14);
  };
  FlushSumShared<2, double>(out_calib_njtr, 2 * out_calib_njtr_num_alloc,
                            calib_njtr_indices_loc, (double *)inout_shared);
}

void SimpleRadialFixedPointJtjnjtrDirect(
    double *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, double *pose_jac,
    unsigned int pose_jac_num_alloc, double *calib_njtr,
    unsigned int calib_njtr_num_alloc, SharedIndex *calib_njtr_indices,
    double *calib_jac, unsigned int calib_jac_num_alloc,
    double *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    double *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialFixedPointJtjnjtrDirectKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialFixedPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024, 32768>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, calib_njtr, calib_njtr_num_alloc, calib_njtr_indices,
      calib_jac, calib_jac_num_alloc, out_pose_njtr, out_pose_njtr_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialFixedPointJtjnjtrDirectKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar