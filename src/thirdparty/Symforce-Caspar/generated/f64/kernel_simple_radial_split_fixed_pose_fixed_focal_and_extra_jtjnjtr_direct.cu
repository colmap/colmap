#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_pose_fixed_focal_and_extra_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedFocalAndExtraJtjnjtrDirectKernel(
        double *principal_point_njtr,
        unsigned int principal_point_njtr_num_alloc,
        SharedIndex *principal_point_njtr_indices, double *principal_point_jac,
        unsigned int principal_point_jac_num_alloc, double *point_njtr,
        unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
        double *point_jac, unsigned int point_jac_num_alloc,
        double *const out_principal_point_njtr,
        unsigned int out_principal_point_njtr_num_alloc,
        double *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int principal_point_njtr_indices_shared_offset = 16384;
  constexpr unsigned int point_njtr_indices_shared_offset = 24576;

  SharedIndex *const principal_point_njtr_indices_loc =
      reinterpret_cast<SharedIndex *>(
          inout_shared + principal_point_njtr_indices_shared_offset);
  principal_point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? principal_point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const point_njtr_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + point_njtr_indices_shared_offset);
  point_njtr_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_njtr_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0;
  LoadShared<1, double, double>(point_njtr, 2 * point_njtr_num_alloc,
                                point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        point_njtr_indices_loc[threadIdx.x].target, r0);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(point_jac, 4 * point_jac_num_alloc,
                                            global_thread_idx, r1, r2);
  };
  LoadShared<2, double, double>(point_njtr, 0 * point_njtr_num_alloc,
                                point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        point_njtr_indices_loc[threadIdx.x].target, r3, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(point_jac, 2 * point_jac_num_alloc,
                                            global_thread_idx, r5, r6);
    r7 = fma(r4, r5, r0 * r1);
    ReadIdx2<1024, double, double, double2>(point_jac, 0 * point_jac_num_alloc,
                                            global_thread_idx, r8, r9);
    r7 = fma(r3, r8, r7);
    r4 = fma(r4, r6, r0 * r2);
    r4 = fma(r3, r9, r4);
    WriteSum2<double, double>((double *)inout_shared, r7, r4);
  };
  FlushSumShared<2, double>(
      out_principal_point_njtr, 0 * out_principal_point_njtr_num_alloc,
      principal_point_njtr_indices_loc, (double *)inout_shared);
  LoadShared<2, double, double>(
      principal_point_njtr, 0 * principal_point_njtr_num_alloc,
      principal_point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        principal_point_njtr_indices_loc[threadIdx.x].target,
                        r4, r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r8 = fma(r4, r8, r7 * r9);
    r5 = fma(r4, r5, r7 * r6);
    WriteSum2<double, double>((double *)inout_shared, r8, r5);
  };
  FlushSumShared<2, double>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                            point_njtr_indices_loc, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = fma(r4, r1, r7 * r2);
    WriteSum1<double, double>((double *)inout_shared, r1);
  };
  FlushSumShared<1, double>(out_point_njtr, 2 * out_point_njtr_num_alloc,
                            point_njtr_indices_loc, (double *)inout_shared);
}

void SimpleRadialSplitFixedPoseFixedFocalAndExtraJtjnjtrDirect(
    double *principal_point_njtr, unsigned int principal_point_njtr_num_alloc,
    SharedIndex *principal_point_njtr_indices, double *principal_point_jac,
    unsigned int principal_point_jac_num_alloc, double *point_njtr,
    unsigned int point_njtr_num_alloc, SharedIndex *point_njtr_indices,
    double *point_jac, unsigned int point_jac_num_alloc,
    double *const out_principal_point_njtr,
    unsigned int out_principal_point_njtr_num_alloc,
    double *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedFocalAndExtraJtjnjtrDirectKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedFocalA"
                                         "ndExtraJtjnjtrDirectKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedFocalAndExtraJtjnjtrDirectKernel<<<
      n_blocks, 1024, 32768>>>(
      principal_point_njtr, principal_point_njtr_num_alloc,
      principal_point_njtr_indices, principal_point_jac,
      principal_point_jac_num_alloc, point_njtr, point_njtr_num_alloc,
      point_njtr_indices, point_jac, point_jac_num_alloc,
      out_principal_point_njtr, out_principal_point_njtr_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraJtjnjtrDirectK"
                    "ernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar