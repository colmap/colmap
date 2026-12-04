#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_principal_point_score.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPrincipalPointScoreKernel(
        double *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        double *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        double *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, double *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, double *pixel,
        unsigned int pixel_num_alloc, double *principal_point,
        unsigned int principal_point_num_alloc, double *const out_rTr,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int pose_indices_shared_offset = 16384;
  constexpr unsigned int focal_and_extra_indices_shared_offset = 24576;
  constexpr unsigned int point_indices_shared_offset = 32768;

  SharedIndex *const pose_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_indices_shared_offset);
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const focal_and_extra_indices_loc =
      reinterpret_cast<SharedIndex *>(inout_shared +
                                      focal_and_extra_indices_shared_offset);
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
  SharedIndex *const point_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + point_indices_shared_offset);
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ double out_rTr_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
         r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0,
         r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0, r32 = 0,
         r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
         r41 = 0, r42 = 0, r43 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(principal_point,
                                            0 * principal_point_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(pixel, 0 * pixel_num_alloc,
                                            global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fma(r2, r4, r0);
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            4 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r0, r5);
  };
  LoadShared<2, double, double>(point, 0 * point_num_alloc, point_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        point_indices_loc[threadIdx.x].target, r6, r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r8 = -2.00000000000000000e+00;
  };
  LoadShared<2, double, double>(pose, 2 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r9, r10);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            2 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r11, r12);
  };
  LoadShared<2, double, double>(pose, 0 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r13, r14);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            0 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r15, r16);
    r17 = fma(r14, r15, r9 * r12);
    r18 = r13 * r16;
    r17 = fma(r4, r18, r17);
    r17 = fma(r10, r11, r17);
    r18 = r17 * r17;
    r18 = r8 * r18;
    r19 = 1.00000000000000000e+00;
    r20 = r9 * r15;
    r20 = fma(r4, r20, r14 * r12);
    r20 = fma(r10, r16, r20);
    r20 = fma(r13, r11, r20);
    r21 = r20 * r20;
    r21 = fma(r8, r21, r19);
    r22 = r18 + r21;
    r22 = fma(r6, r22, r0);
    r0 = 2.00000000000000000e+00;
    r23 = fma(r10, r15, r13 * r12);
    r24 = r14 * r11;
    r23 = fma(r4, r24, r23);
    r23 = fma(r9, r16, r23);
    r24 = r0 * r23;
    r25 = r20 * r24;
    r26 = fma(r14, r16, r13 * r15);
    r26 = fma(r9, r11, r26);
    r26 = fma(r4, r26, r10 * r12);
    r10 = r8 * r26;
    r27 = fma(r17, r10, r25);
  };
  LoadShared<1, double, double>(point, 2 * point_num_alloc, point_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        point_indices_loc[threadIdx.x].target, r28);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r29 = r0 * r20;
    r30 = r17 * r24;
    r29 = fma(r26, r29, r30);
  };
  LoadShared<1, double, double>(pose, 6 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r31);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r32 = r15 * r11;
    r32 = r32 * r0;
    r33 = r16 * r12;
    r34 = fma(r0, r33, r32);
  };
  LoadShared<2, double, double>(pose, 4 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r35, r36);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r37 = r11 * r12;
    r38 = r15 * r16;
    r38 = r38 * r0;
    r37 = fma(r8, r37, r38);
    r39 = r16 * r16;
    r39 = r39 * r8;
    r40 = r19 + r39;
    r41 = r11 * r11;
    r41 = r8 * r41;
    r40 = r40 + r41;
    r22 = fma(r7, r27, r22);
    r22 = fma(r28, r29, r22);
    r22 = fma(r31, r34, r22);
    r22 = fma(r36, r37, r22);
    r22 = fma(r35, r40, r22);
  };
  LoadShared<2, double, double>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                                focal_and_extra_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        focal_and_extra_indices_loc[threadIdx.x].target, r40,
                        r37);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r34 = 1.00000000000000008e-15;
    ReadIdx1<1024, double, double, double>(
        sensor_from_rig, 6 * sensor_from_rig_num_alloc, global_thread_idx, r29);
    r30 = fma(r20, r10, r30);
    r30 = fma(r6, r30, r29);
    r33 = fma(r8, r33, r32);
    r39 = r19 + r39;
    r32 = r15 * r15;
    r32 = r8 * r32;
    r39 = r39 + r32;
    r29 = r16 * r11;
    r29 = r29 * r0;
    r27 = r15 * r12;
    r27 = fma(r0, r27, r29);
    r42 = r0 * r17;
    r42 = r42 * r20;
    r24 = fma(r26, r24, r42);
    r43 = r23 * r23;
    r43 = r43 * r8;
    r21 = r43 + r21;
    r30 = fma(r35, r33, r30);
    r30 = fma(r31, r39, r30);
    r30 = fma(r36, r27, r30);
    r30 = fma(r7, r24, r30);
    r30 = fma(r28, r21, r30);
    r21 = copysign(1.0, r30);
    r21 = fma(r34, r21, r30);
    r34 = r21 * r21;
    r34 = 1.0 / r34;
    r30 = r22 * r22;
    r24 = r0 * r17;
    r24 = fma(r26, r24, r25);
    r24 = fma(r6, r24, r5);
    r6 = r11 * r12;
    r6 = fma(r0, r6, r38);
    r41 = r19 + r41;
    r41 = r41 + r32;
    r32 = r15 * r12;
    r32 = fma(r8, r32, r29);
    r10 = fma(r23, r10, r42);
    r18 = r19 + r18;
    r18 = r18 + r43;
    r24 = fma(r35, r6, r24);
    r24 = fma(r36, r41, r24);
    r24 = fma(r31, r32, r24);
    r24 = fma(r28, r10, r24);
    r24 = fma(r7, r18, r24);
    r18 = r24 * r24;
    r18 = fma(r34, r18, r34 * r30);
    r18 = fma(r37, r18, r19);
    r18 = r40 * r18;
    r21 = 1.0 / r21;
    r18 = r18 * r21;
    r2 = fma(r22, r18, r2);
    r4 = fma(r3, r4, r1);
    r4 = fma(r24, r18, r4);
    r4 = fma(r4, r4, r2 * r2);
  };
  SumStore<double>(out_rTr_local, (double *)inout_shared, 0,
                   global_thread_idx < problem_size, r4);
  SumFlushFinal<double>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedPrincipalPointScore(
    double *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    double *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    double *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, double *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, double *pixel,
    unsigned int pixel_num_alloc, double *principal_point,
    unsigned int principal_point_num_alloc, double *const out_rTr,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialSplitFixedPrincipalPointScoreKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPrincipalPointScoreKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPrincipalPointScoreKernel<<<n_blocks, 1024, 40960>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      focal_and_extra_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, principal_point, principal_point_num_alloc, out_rTr,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialSplitFixedPrincipalPointScoreKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar