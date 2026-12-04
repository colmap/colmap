#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_split_fixed_principal_point_score.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedPrincipalPointScoreKernel(
        double *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        double *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        double *focal, unsigned int focal_num_alloc, SharedIndex *focal_indices,
        double *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        double *pixel, unsigned int pixel_num_alloc, double *principal_point,
        unsigned int principal_point_num_alloc, double *const out_rTr,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int pose_indices_shared_offset = 16384;
  constexpr unsigned int focal_indices_shared_offset = 24576;
  constexpr unsigned int point_indices_shared_offset = 32768;

  SharedIndex *const pose_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_indices_shared_offset);
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const focal_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + focal_indices_shared_offset);
  focal_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_indices[global_thread_idx]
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
         r41 = 0, r42 = 0, r43 = 0, r44 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(principal_point,
                                            0 * principal_point_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(pixel, 0 * pixel_num_alloc,
                                            global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fma(r2, r4, r0);
  };
  LoadShared<2, double, double>(focal, 0 * focal_num_alloc, focal_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        focal_indices_loc[threadIdx.x].target, r0, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            4 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r6, r7);
  };
  LoadShared<2, double, double>(point, 0 * point_num_alloc, point_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        point_indices_loc[threadIdx.x].target, r8, r9);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r10 = -2.00000000000000000e+00;
  };
  LoadShared<2, double, double>(pose, 2 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r11, r12);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            2 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r13, r14);
  };
  LoadShared<2, double, double>(pose, 0 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r15, r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig,
                                            0 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r17, r18);
    r19 = fma(r16, r17, r11 * r14);
    r20 = r15 * r18;
    r19 = fma(r4, r20, r19);
    r19 = fma(r12, r13, r19);
    r20 = r19 * r19;
    r20 = r10 * r20;
    r21 = 1.00000000000000000e+00;
    r22 = r11 * r17;
    r22 = fma(r4, r22, r16 * r14);
    r22 = fma(r12, r18, r22);
    r22 = fma(r15, r13, r22);
    r23 = r22 * r22;
    r23 = fma(r10, r23, r21);
    r24 = r20 + r23;
    r24 = fma(r8, r24, r6);
    r6 = 2.00000000000000000e+00;
    r25 = fma(r12, r17, r15 * r14);
    r26 = r16 * r13;
    r25 = fma(r4, r26, r25);
    r25 = fma(r11, r18, r25);
    r26 = r6 * r25;
    r27 = r22 * r26;
    r28 = fma(r16, r18, r15 * r17);
    r28 = fma(r11, r13, r28);
    r28 = fma(r4, r28, r12 * r14);
    r12 = r10 * r28;
    r29 = fma(r19, r12, r27);
  };
  LoadShared<1, double, double>(point, 2 * point_num_alloc, point_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        point_indices_loc[threadIdx.x].target, r30);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r31 = r6 * r22;
    r32 = r19 * r26;
    r31 = fma(r28, r31, r32);
  };
  LoadShared<1, double, double>(pose, 6 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r33);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r34 = r17 * r13;
    r34 = r34 * r6;
    r35 = r18 * r14;
    r36 = fma(r6, r35, r34);
  };
  LoadShared<2, double, double>(pose, 4 * pose_num_alloc, pose_indices_loc,
                                (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double *)inout_shared,
                        pose_indices_loc[threadIdx.x].target, r37, r38);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r39 = r13 * r14;
    r40 = r17 * r18;
    r40 = r40 * r6;
    r39 = fma(r10, r39, r40);
    r41 = r18 * r18;
    r41 = r41 * r10;
    r42 = r21 + r41;
    r43 = r13 * r13;
    r43 = r10 * r43;
    r42 = r42 + r43;
    r24 = fma(r9, r29, r24);
    r24 = fma(r30, r31, r24);
    r24 = fma(r33, r36, r24);
    r24 = fma(r38, r39, r24);
    r24 = fma(r37, r42, r24);
    r42 = r0 * r24;
    r39 = 1.00000000000000008e-15;
    ReadIdx1<1024, double, double, double>(
        sensor_from_rig, 6 * sensor_from_rig_num_alloc, global_thread_idx, r36);
    r32 = fma(r22, r12, r32);
    r32 = fma(r8, r32, r36);
    r35 = fma(r10, r35, r34);
    r41 = r21 + r41;
    r34 = r17 * r17;
    r34 = r10 * r34;
    r41 = r41 + r34;
    r36 = r18 * r13;
    r36 = r36 * r6;
    r31 = r17 * r14;
    r31 = fma(r6, r31, r36);
    r29 = r6 * r19;
    r29 = r29 * r22;
    r26 = fma(r28, r26, r29);
    r44 = r25 * r25;
    r44 = r44 * r10;
    r23 = r44 + r23;
    r32 = fma(r37, r35, r32);
    r32 = fma(r33, r41, r32);
    r32 = fma(r38, r31, r32);
    r32 = fma(r9, r26, r32);
    r32 = fma(r30, r23, r32);
    r23 = copysign(1.0, r32);
    r23 = fma(r39, r23, r32);
    r23 = 1.0 / r23;
    r2 = fma(r23, r42, r2);
    r4 = fma(r3, r4, r1);
    r3 = r6 * r19;
    r3 = fma(r28, r3, r27);
    r3 = fma(r8, r3, r7);
    r8 = r13 * r14;
    r8 = fma(r6, r8, r40);
    r43 = r21 + r43;
    r43 = r43 + r34;
    r34 = r17 * r14;
    r34 = fma(r10, r34, r36);
    r12 = fma(r25, r12, r29);
    r20 = r21 + r20;
    r20 = r20 + r44;
    r3 = fma(r37, r8, r3);
    r3 = fma(r38, r43, r3);
    r3 = fma(r33, r34, r3);
    r3 = fma(r30, r12, r3);
    r3 = fma(r9, r20, r3);
    r20 = r5 * r3;
    r4 = fma(r23, r20, r4);
    r4 = fma(r4, r4, r2 * r2);
  };
  SumStore<double>(out_rTr_local, (double *)inout_shared, 0,
                   global_thread_idx < problem_size, r4);
  SumFlushFinal<double>(out_rTr_local, out_rTr, 1);
}

void PinholeSplitFixedPrincipalPointScore(
    double *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    double *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    double *focal, unsigned int focal_num_alloc, SharedIndex *focal_indices,
    double *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    double *pixel, unsigned int pixel_num_alloc, double *principal_point,
    unsigned int principal_point_num_alloc, double *const out_rTr,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeSplitFixedPrincipalPointScoreKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedPrincipalPointScoreKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedPrincipalPointScoreKernel<<<n_blocks, 1024, 40960>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, focal, focal_num_alloc, focal_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, principal_point,
      principal_point_num_alloc, out_rTr, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "PinholeSplitFixedPrincipalPointScoreKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar