#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_fixed_pose_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeFixedPoseJtjnjtrDirectKernel(
    float* calib_njtr, unsigned int calib_njtr_num_alloc, SharedIndex* calib_njtr_indices,
    float* calib_jac, unsigned int calib_jac_num_alloc, float* point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex* point_njtr_indices, float* point_jac,
    unsigned int point_jac_num_alloc, float* const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float* const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int calib_njtr_indices_shared_offset = 16384;
  constexpr unsigned int point_njtr_indices_shared_offset = 24576;

  SharedIndex* const calib_njtr_indices_loc =
      reinterpret_cast<SharedIndex*>(inout_shared + calib_njtr_indices_shared_offset);
  calib_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size ? calib_njtr_indices[global_thread_idx]
                                        : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex* const point_njtr_indices_loc =
      reinterpret_cast<SharedIndex*>(inout_shared + point_njtr_indices_shared_offset);
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size ? point_njtr_indices[global_thread_idx]
                                        : SharedIndex{0xffffffff, 0xffff, 0xffff});

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
        r11 = 0, r12 = 0;
  LoadShared<3, float, float>(point_njtr, 0 * point_njtr_num_alloc, point_njtr_indices_loc,
                              (float*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float*)inout_shared, point_njtr_indices_loc[threadIdx.x].target, r0, r1,
                       r2);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(point_jac, 4 * point_jac_num_alloc, global_thread_idx, r3,
                                         r4);
    ReadIdx4<1024, float, float, float4>(point_jac, 0 * point_jac_num_alloc, global_thread_idx, r5,
                                         r6, r7, r8);
    r9 = fmaf(r1, r7, r2 * r3);
    r9 = fmaf(r0, r5, r9);
    ReadIdx2<1024, float, float, float2>(calib_jac, 0 * calib_jac_num_alloc, global_thread_idx, r10,
                                         r11);
    r12 = r10 * r9;
    r1 = fmaf(r1, r8, r2 * r4);
    r1 = fmaf(r0, r6, r1);
    r0 = r11 * r1;
    WriteSum4<float, float>((float*)inout_shared, r12, r0, r9, r1);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc, calib_njtr_indices_loc,
                           (float*)inout_shared);
  LoadShared<4, float, float>(calib_njtr, 0 * calib_njtr_num_alloc, calib_njtr_indices_loc,
                              (float*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float*)inout_shared, calib_njtr_indices_loc[threadIdx.x].target, r1, r9, r0,
                       r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r10 = fmaf(r1, r10, r0);
    r11 = fmaf(r9, r11, r12);
    r6 = fmaf(r6, r11, r5 * r10);
    r8 = fmaf(r8, r11, r7 * r10);
    r11 = fmaf(r4, r11, r3 * r10);
    WriteSum3<float, float>((float*)inout_shared, r6, r8, r11);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc, point_njtr_indices_loc,
                           (float*)inout_shared);
}

void PinholeFixedPoseJtjnjtrDirect(float* calib_njtr, unsigned int calib_njtr_num_alloc,
                                   SharedIndex* calib_njtr_indices, float* calib_jac,
                                   unsigned int calib_jac_num_alloc, float* point_njtr,
                                   unsigned int point_njtr_num_alloc,
                                   SharedIndex* point_njtr_indices, float* point_jac,
                                   unsigned int point_jac_num_alloc, float* const out_calib_njtr,
                                   unsigned int out_calib_njtr_num_alloc,
                                   float* const out_point_njtr,
                                   unsigned int out_point_njtr_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      PinholeFixedPoseJtjnjtrDirectKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeFixedPoseJtjnjtrDirectKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholeFixedPoseJtjnjtrDirectKernel<<<n_blocks, 1024, 32768>>>(
      calib_njtr, calib_njtr_num_alloc, calib_njtr_indices, calib_jac, calib_jac_num_alloc,
      point_njtr, point_njtr_num_alloc, point_njtr_indices, point_jac, point_jac_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeFixedPoseJtjnjtrDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
