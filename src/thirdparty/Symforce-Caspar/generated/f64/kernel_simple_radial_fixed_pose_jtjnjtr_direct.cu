#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_fixed_pose_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialFixedPoseJtjnjtrDirectKernel(
        double *calib_njtr, unsigned int calib_njtr_num_alloc,
        SharedIndex *calib_njtr_indices, double *calib_jac,
        unsigned int calib_jac_num_alloc, double *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        double *point_jac, unsigned int point_jac_num_alloc,
        double *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        double *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int calib_njtr_indices_shared_offset = 16384;
  constexpr unsigned int point_njtr_indices_shared_offset = 24576;

  SharedIndex *const calib_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + calib_njtr_indices_shared_offset);
  calib_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const point_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + point_njtr_indices_shared_offset);
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(calib_jac, 0 * calib_jac_num_alloc,
                                            global_thread_idx, r0, r1);
  };
  LoadShared<1, double, double>(point_njtr, 2 * point_njtr_num_alloc,
                                point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        point_njtr_indices_loc[threadIdx.x].target, r2);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(point_jac, 4 * point_jac_num_alloc,
                                            global_thread_idx, r3, r4);
  };
  LoadShared<2, double, double>(point_njtr, 0 * point_njtr_num_alloc,
                                point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        point_njtr_indices_loc[threadIdx.x].target, r5, r6);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(point_jac, 2 * point_jac_num_alloc,
                                            global_thread_idx, r7, r8);
    r9 = fma(r6, r8, r2 * r4);
    ReadIdx2<1024, double, double, double2>(point_jac, 0 * point_jac_num_alloc,
                                            global_thread_idx, r10, r11);
    r9 = fma(r5, r11, r9);
    r6 = fma(r6, r7, r2 * r3);
    r6 = fma(r5, r10, r6);
    r5 = fma(r0, r6, r1 * r9);
    ReadIdx2<1024, double, double, double2>(calib_jac, 2 * calib_jac_num_alloc,
                                            global_thread_idx, r2, r12);
    r13 = fma(r2, r6, r12 * r9);
    WriteSum2<double, double>((double *)inout_shared, r5, r13);
  };
  FlushSumShared<2, double>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                            calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<double, double>((double *)inout_shared, r6, r9);
  };
  FlushSumShared<2, double>(out_calib_njtr, 2 * out_calib_njtr_num_alloc,
                            calib_njtr_indices_loc, (double *)inout_shared);
  LoadShared<2, double, double>(calib_njtr, 2 * calib_njtr_num_alloc,
                                calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        calib_njtr_indices_loc[threadIdx.x].target, r9, r6);
  };
  __syncthreads();
  LoadShared<2, double, double>(calib_njtr, 0 * calib_njtr_num_alloc,
                                calib_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        calib_njtr_indices_loc[threadIdx.x].target, r13, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r1 = fma(r13, r1, r6);
    r1 = fma(r5, r12, r1);
    r0 = fma(r13, r0, r9);
    r0 = fma(r5, r2, r0);
    r10 = fma(r10, r0, r11 * r1);
    r7 = fma(r7, r0, r8 * r1);
    WriteSum2<double, double>((double *)inout_shared, r10, r7);
  };
  FlushSumShared<2, double>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                            point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = fma(r3, r0, r4 * r1);
    WriteSum1<double, double>((double *)inout_shared, r0);
  };
  FlushSumShared<1, double>(out_point_njtr, 2 * out_point_njtr_num_alloc,
                            point_njtr_indices_loc, (double *)inout_shared);
}

void SimpleRadialFixedPoseJtjnjtrDirect(
    double *calib_njtr, unsigned int calib_njtr_num_alloc,
    SharedIndex *calib_njtr_indices, double *calib_jac,
    unsigned int calib_jac_num_alloc, double *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    double *point_jac, unsigned int point_jac_num_alloc,
    double *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    double *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialFixedPoseJtjnjtrDirectKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialFixedPoseJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialFixedPoseJtjnjtrDirectKernel<<<n_blocks, 1024, 32768>>>(
      calib_njtr, calib_njtr_num_alloc, calib_njtr_indices, calib_jac,
      calib_jac_num_alloc, point_njtr, point_njtr_num_alloc, point_njtr_indices,
      point_jac, point_jac_num_alloc, out_calib_njtr, out_calib_njtr_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialFixedPoseJtjnjtrDirectKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar