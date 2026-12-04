#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_split_fixed_principal_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedPrincipalPointJtjnjtrDirectKernel(
        float *pose_njtr, unsigned int pose_njtr_num_alloc,
        SharedIndex *pose_njtr_indices, float *pose_jac,
        unsigned int pose_jac_num_alloc, float *focal_njtr,
        unsigned int focal_njtr_num_alloc, SharedIndex *focal_njtr_indices,
        float *focal_jac, unsigned int focal_jac_num_alloc, float *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        float *point_jac, unsigned int point_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int pose_njtr_indices_shared_offset = 16384;
  constexpr unsigned int focal_njtr_indices_shared_offset = 24576;
  constexpr unsigned int point_njtr_indices_shared_offset = 32768;

  SharedIndex *const pose_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_njtr_indices_shared_offset);
  pose_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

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
        r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
        r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0,
        r25 = 0, r26 = 0, r27 = 0, r28 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 0 * pose_jac_num_alloc,
                                         global_thread_idx, r0, r1, r2, r3);
  };
  LoadShared<2, float, float>(focal_njtr, 0 * focal_njtr_num_alloc,
                              focal_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_njtr_indices_loc[threadIdx.x].target, r4, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(focal_jac, 0 * focal_jac_num_alloc,
                                         global_thread_idx, r6, r7);
    r5 = r5 * r7;
  };
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc,
                              point_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_njtr_indices_loc[threadIdx.x].target, r8, r9, r10);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc,
                                         global_thread_idx, r11, r12);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc,
                                         global_thread_idx, r13, r14, r15, r16);
    r17 = fmaf(r9, r16, r10 * r12);
    r17 = fmaf(r8, r14, r17);
    r18 = r5 + r17;
    r4 = r4 * r6;
    r9 = fmaf(r9, r15, r10 * r11);
    r9 = fmaf(r8, r13, r9);
    r8 = r4 + r9;
    r10 = fmaf(r0, r8, r1 * r18);
    r19 = fmaf(r2, r8, r3 * r18);
    ReadIdx4<1024, float, float, float4>(pose_jac, 4 * pose_jac_num_alloc,
                                         global_thread_idx, r20, r21, r22, r23);
    r24 = fmaf(r20, r8, r21 * r18);
    r25 = fmaf(r22, r8, r23 * r18);
    WriteSum4<float, float>((float *)inout_shared, r10, r19, r24, r25);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(pose_jac, 8 * pose_jac_num_alloc,
                                         global_thread_idx, r25, r24, r19, r10);
    r26 = fmaf(r25, r8, r24 * r18);
    r8 = fmaf(r19, r8, r10 * r18);
    WriteSum2<float, float>((float *)inout_shared, r26, r8);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_njtr_indices_loc, (float *)inout_shared);
  LoadShared<2, float, float>(pose_njtr, 4 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r8, r26);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r8, r25, r26 * r19);
  };
  LoadShared<4, float, float>(pose_njtr, 0 * pose_njtr_num_alloc,
                              pose_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_njtr_indices_loc[threadIdx.x].target, r19, r18, r27,
                       r28);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r25 = fmaf(r27, r20, r25);
    r25 = fmaf(r28, r22, r25);
    r25 = fmaf(r19, r0, r25);
    r25 = fmaf(r18, r2, r25);
    r9 = r25 + r9;
    r9 = r6 * r9;
    r23 = fmaf(r28, r23, r26 * r10);
    r23 = fmaf(r27, r21, r23);
    r23 = fmaf(r19, r1, r23);
    r23 = fmaf(r18, r3, r23);
    r23 = fmaf(r8, r24, r23);
    r17 = r23 + r17;
    r17 = r7 * r17;
    WriteSum2<float, float>((float *)inout_shared, r9, r17);
  };
  FlushSumShared<2, float>(out_focal_njtr, 0 * out_focal_njtr_num_alloc,
                           focal_njtr_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r25 = r4 + r25;
    r23 = r5 + r23;
    r14 = fmaf(r14, r23, r13 * r25);
    r16 = fmaf(r16, r23, r15 * r25);
    r23 = fmaf(r12, r23, r11 * r25);
    WriteSum3<float, float>((float *)inout_shared, r14, r16, r23);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_njtr_indices_loc, (float *)inout_shared);
}

void PinholeSplitFixedPrincipalPointJtjnjtrDirect(
    float *pose_njtr, unsigned int pose_njtr_num_alloc,
    SharedIndex *pose_njtr_indices, float *pose_jac,
    unsigned int pose_jac_num_alloc, float *focal_njtr,
    unsigned int focal_njtr_num_alloc, SharedIndex *focal_njtr_indices,
    float *focal_jac, unsigned int focal_jac_num_alloc, float *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    float *point_jac, unsigned int point_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_focal_njtr, unsigned int out_focal_njtr_num_alloc,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeSplitFixedPrincipalPointJtjnjtrDirectKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedPrincipalPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedPrincipalPointJtjnjtrDirectKernel<<<n_blocks, 1024, 40960>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac,
      pose_jac_num_alloc, focal_njtr, focal_njtr_num_alloc, focal_njtr_indices,
      focal_jac, focal_jac_num_alloc, point_njtr, point_njtr_num_alloc,
      point_njtr_indices, point_jac, point_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_focal_njtr, out_focal_njtr_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeSplitFixedPrincipalPointJtjnjt"
                                         "rDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

} // namespace caspar