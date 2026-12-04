#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_split_fixed_pose_fixed_principal_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel(
        float *focal_njtr, unsigned int focal_njtr_num_alloc,
        SharedIndex *focal_njtr_indices, float *focal_jac,
        unsigned int focal_jac_num_alloc, float *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        float *point_jac, unsigned int point_jac_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int focal_njtr_indices_shared_offset = 16384;
  constexpr unsigned int point_njtr_indices_shared_offset = 24576;

  SharedIndex *const focal_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + focal_njtr_indices_shared_offset);
  focal_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const point_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + point_njtr_indices_shared_offset);
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
        r9 = 0, r10 = 0, r11 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(focal_jac, 0 * focal_jac_num_alloc,
                                         global_thread_idx, r0, r1);
  };
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r2, r3, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r5, r6);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r7, r8, r9, r10);
    r11 = fmaf(r3, r9, r4 * r5);
    r11 = fmaf(r2, r7, r11);
    r11 = r0 * r11;
    r3 = fmaf(r3, r10, r4 * r6);
    r3 = fmaf(r2, r8, r3);
    r3 = r1 * r3;
    WriteSum2<float, float>((float *)inout_shared, r11, r3);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(focal_njtr, 0 * focal_njtr_num_alloc,
                              focal_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_njtr_indices_loc[threadIdx.x].target, r3, r11);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r1 = r11 * r1;
    r0 = r3 * r0;
    r7 = fmaf(r7, r0, r8 * r1);
    r9 = fmaf(r9, r0, r10 * r1);
    r0 = fmaf(r5, r0, r6 * r1);
    WriteSum3<float, float>((float *)inout_shared, r7, r9, r0);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirect(
    float *focal_njtr, unsigned int focal_njtr_num_alloc,
    SharedIndex *focal_njtr_indices, float *focal_jac,
    unsigned int focal_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKernel<<<n_blocks, 1024,
                                                                32768>>>(
      focal_njtr, focal_njtr_num_alloc, focal_njtr_indices, focal_jac,
      focal_jac_num_alloc, point_njtr, point_njtr_num_alloc, point_njtr_indices,
      point_jac, point_jac_num_alloc, out_focal_njtr, out_focal_njtr_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedPoseFixedPrincipalPointJtjnjtrDirectKerne"
                    "l launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar