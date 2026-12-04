#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
        float *pixel, unsigned int pixel_num_alloc, float *pose,
        unsigned int pose_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        float *const out_point_precond_diag,
        unsigned int out_point_precond_diag_num_alloc,
        float *const out_point_precond_tril,
        unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int point_indices_shared_offset = 16384;

  SharedIndex *const point_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + point_indices_shared_offset);
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? point_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
        r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
        r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0,
        r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0, r32 = 0,
        r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
        r41 = 0, r42 = 0, r43 = 0, r44 = 0, r45 = 0, r46 = 0, r47 = 0, r48 = 0,
        r49 = 0, r50 = 0, r51 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r5 = fmaf(r2, r4, r0);
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r6, r7, r8);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r9, r10, r11);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r12 = -2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r13, r14, r15, r16);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = fmaf(r13, r18, r16 * r19);
    r22 = r14 * r17;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r15, r20, r21);
    r22 = r21 * r21;
    r22 = r12 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r13 * r19;
    r24 = fmaf(r4, r24, r16 * r18);
    r24 = fmaf(r14, r20, r24);
    r24 = fmaf(r15, r17, r24);
    r25 = r24 * r24;
    r25 = fmaf(r12, r25, r23);
    r26 = r22 + r25;
    r26 = fmaf(r9, r26, r6);
    r27 = 2.00000000000000000e+00;
    r28 = fmaf(r13, r20, r16 * r17);
    r29 = r15 * r18;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r14, r19, r28);
    r29 = r27 * r28;
    r30 = r24 * r29;
    r31 = fmaf(r14, r18, r13 * r17);
    r31 = fmaf(r15, r19, r31);
    r31 = fmaf(r4, r31, r16 * r20);
    r32 = r12 * r31;
    r33 = fmaf(r21, r32, r30);
    r34 = r27 * r24;
    r35 = r21 * r29;
    r34 = fmaf(r31, r34, r35);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r36, r37, r38);
    r39 = r13 * r15;
    r39 = r39 * r27;
    r40 = r14 * r16;
    r41 = fmaf(r27, r40, r39);
    r42 = r15 * r16;
    r43 = r13 * r14;
    r43 = r43 * r27;
    r42 = fmaf(r12, r42, r43);
    r44 = r14 * r14;
    r44 = r44 * r12;
    r45 = r23 + r44;
    r46 = r15 * r15;
    r46 = r12 * r46;
    r45 = r45 + r46;
    r26 = fmaf(r10, r33, r26);
    r26 = fmaf(r11, r34, r26);
    r26 = fmaf(r38, r41, r26);
    r26 = fmaf(r37, r42, r26);
    r26 = fmaf(r36, r45, r26);
    ReadIdx2<1024, float, float, float2>(focal_and_extra,
                                         0 * focal_and_extra_num_alloc,
                                         global_thread_idx, r45, r42);
    r41 = 9.99999999999999955e-07;
    r35 = fmaf(r24, r32, r35);
    r35 = fmaf(r9, r35, r8);
    r40 = fmaf(r12, r40, r39);
    r44 = r23 + r44;
    r39 = r13 * r13;
    r39 = r12 * r39;
    r44 = r44 + r39;
    r34 = r14 * r15;
    r34 = r34 * r27;
    r33 = r13 * r16;
    r33 = fmaf(r27, r33, r34);
    r47 = r27 * r21;
    r47 = r47 * r24;
    r29 = fmaf(r31, r29, r47);
    r48 = r28 * r28;
    r48 = r48 * r12;
    r25 = r48 + r25;
    r35 = fmaf(r36, r40, r35);
    r35 = fmaf(r38, r44, r35);
    r35 = fmaf(r37, r33, r35);
    r35 = fmaf(r10, r29, r35);
    r35 = fmaf(r11, r25, r35);
    r25 = copysign(1.0, r35);
    r25 = fmaf(r41, r25, r35);
    r41 = r25 * r25;
    r41 = 1.0 / r41;
    r35 = r26 * r26;
    r29 = r27 * r21;
    r29 = fmaf(r31, r29, r30);
    r29 = fmaf(r9, r29, r7);
    r30 = r15 * r16;
    r30 = fmaf(r27, r30, r43);
    r46 = r23 + r46;
    r46 = r46 + r39;
    r39 = r13 * r16;
    r39 = fmaf(r12, r39, r34);
    r32 = fmaf(r28, r32, r47);
    r22 = r23 + r22;
    r22 = r22 + r48;
    r29 = fmaf(r36, r30, r29);
    r29 = fmaf(r37, r46, r29);
    r29 = fmaf(r38, r39, r29);
    r29 = fmaf(r11, r32, r29);
    r29 = fmaf(r10, r22, r29);
    r22 = r29 * r29;
    r22 = fmaf(r41, r22, r41 * r35);
    r22 = fmaf(r42, r22, r23);
    r22 = r45 * r22;
    r25 = 1.0 / r25;
    r22 = r22 * r25;
    r5 = fmaf(r26, r22, r5);
    r4 = fmaf(r3, r4, r1);
    r4 = fmaf(r29, r22, r4);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r5, r4);
    r4 = fmaf(r4, r4, r5 * r5);
  };
  SumStore<float>(out_rTr_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r4);
  if (global_thread_idx < problem_size) {
    r4 = -1.00000000000000000e+00;
    r5 = r13 * r19;
    r5 = fmaf(r4, r5, r16 * r18);
    r5 = fmaf(r14, r20, r5);
    r5 = fmaf(r15, r17, r5);
    r22 = 2.00000000000000000e+00;
    r29 = fmaf(r13, r20, r16 * r17);
    r26 = r15 * r18;
    r29 = fmaf(r4, r26, r29);
    r29 = fmaf(r14, r19, r29);
    r26 = r22 * r29;
    r25 = r5 * r26;
    r23 = fmaf(r13, r18, r16 * r19);
    r41 = r14 * r17;
    r23 = fmaf(r4, r41, r23);
    r23 = fmaf(r15, r20, r23);
    r41 = fmaf(r14, r18, r13 * r17);
    r41 = fmaf(r15, r19, r41);
    r41 = fmaf(r4, r41, r16 * r20);
    r20 = r23 * r41;
    r35 = fmaf(r22, r20, r25);
    r32 = 9.99999999999999955e-07;
    r39 = -2.00000000000000000e+00;
    r46 = r39 * r5;
    r30 = r23 * r26;
    r46 = fmaf(r41, r46, r30);
    r8 = fmaf(r9, r46, r8);
    r48 = r13 * r15;
    r48 = r48 * r22;
    r28 = r14 * r16;
    r47 = fmaf(r39, r28, r48);
    r34 = r14 * r14;
    r34 = r34 * r39;
    r12 = 1.00000000000000000e+00;
    r43 = r13 * r13;
    r43 = fmaf(r39, r43, r12);
    r31 = r34 + r43;
    r33 = r14 * r15;
    r33 = r33 * r22;
    r44 = r13 * r16;
    r44 = fmaf(r22, r44, r33);
    r40 = r22 * r23;
    r40 = r40 * r5;
    r26 = fmaf(r41, r26, r40);
    r49 = r5 * r5;
    r49 = r39 * r49;
    r50 = r12 + r49;
    r51 = r29 * r29;
    r51 = r51 * r39;
    r50 = r50 + r51;
    r8 = fmaf(r36, r47, r8);
    r8 = fmaf(r38, r31, r8);
    r8 = fmaf(r37, r44, r8);
    r8 = fmaf(r10, r26, r8);
    r8 = fmaf(r11, r50, r8);
    r44 = copysign(1.0, r8);
    r44 = fmaf(r32, r44, r8);
    r32 = 1.0 / r44;
    r49 = r12 + r49;
    r23 = r23 * r23;
    r23 = r23 * r39;
    r49 = r49 + r23;
    r6 = fmaf(r9, r49, r6);
    r20 = fmaf(r39, r20, r25);
    r25 = r22 * r5;
    r25 = fmaf(r41, r25, r30);
    r28 = fmaf(r22, r28, r48);
    r48 = r15 * r16;
    r30 = r13 * r14;
    r30 = r30 * r22;
    r48 = fmaf(r39, r48, r30);
    r34 = r12 + r34;
    r8 = r15 * r15;
    r8 = r39 * r8;
    r34 = r34 + r8;
    r6 = fmaf(r10, r20, r6);
    r6 = fmaf(r11, r25, r6);
    r6 = fmaf(r38, r28, r6);
    r6 = fmaf(r37, r48, r6);
    r6 = fmaf(r36, r34, r6);
    r34 = r44 * r44;
    r48 = 1.0 / r34;
    r28 = r6 * r48;
    r9 = fmaf(r9, r35, r7);
    r7 = r15 * r16;
    r7 = fmaf(r22, r7, r30);
    r43 = r8 + r43;
    r8 = r13 * r16;
    r8 = fmaf(r39, r8, r33);
    r33 = r29 * r39;
    r33 = fmaf(r41, r33, r40);
    r51 = r12 + r51;
    r51 = r51 + r23;
    r9 = fmaf(r36, r7, r9);
    r9 = fmaf(r37, r43, r9);
    r9 = fmaf(r38, r8, r9);
    r9 = fmaf(r11, r33, r9);
    r9 = fmaf(r10, r51, r9);
    r10 = r9 * r9;
    r11 = fmaf(r48, r10, r6 * r28);
    r11 = fmaf(r42, r11, r12);
    r11 = r45 * r11;
    r12 = r32 * r11;
    r8 = r45 * r42;
    r38 = r22 * r35;
    r38 = r38 * r9;
    r43 = r22 * r49;
    r43 = fmaf(r28, r43, r48 * r38);
    r38 = r6 * r6;
    r34 = r44 * r34;
    r34 = 1.0 / r34;
    r34 = r39 * r34;
    r38 = r38 * r34;
    r44 = r46 * r34;
    r43 = fmaf(r10, r44, r43);
    r43 = fmaf(r46, r38, r43);
    r8 = r8 * r43;
    r8 = r8 * r32;
    r43 = fmaf(r9, r8, r35 * r12);
    r44 = r4 * r46;
    r44 = r44 * r9;
    r44 = r44 * r48;
    r43 = fmaf(r11, r44, r43);
    r44 = r4 * r43;
    r3 = fmaf(r3, r4, r1);
    r3 = fmaf(r9, r12, r3);
    r2 = fmaf(r2, r4, r0);
    r2 = fmaf(r6, r12, r2);
    r0 = r4 * r2;
    r8 = fmaf(r49, r12, r6 * r8);
    r1 = r4 * r11;
    r1 = r1 * r28;
    r8 = fmaf(r46, r1, r8);
    r0 = fmaf(r8, r0, r3 * r44);
    r44 = r4 * r3;
    r37 = r4 * r26;
    r37 = r37 * r9;
    r37 = r37 * r48;
    r7 = r45 * r42;
    r36 = r26 * r34;
    r23 = r22 * r20;
    r23 = fmaf(r28, r23, r10 * r36);
    r36 = r22 * r51;
    r36 = r36 * r9;
    r23 = fmaf(r48, r36, r23);
    r23 = fmaf(r26, r38, r23);
    r7 = r7 * r9;
    r7 = r7 * r23;
    r7 = fmaf(r32, r7, r11 * r37);
    r7 = fmaf(r51, r12, r7);
    r37 = r4 * r2;
    r36 = fmaf(r26, r1, r20 * r12);
    r40 = r45 * r42;
    r40 = r40 * r6;
    r40 = r40 * r23;
    r36 = fmaf(r32, r40, r36);
    r37 = fmaf(r36, r37, r7 * r44);
    r44 = r4 * r2;
    r1 = fmaf(r25, r12, r50 * r1);
    r40 = r45 * r42;
    r23 = r22 * r33;
    r23 = r23 * r9;
    r41 = r50 * r34;
    r41 = fmaf(r10, r41, r48 * r23);
    r23 = r22 * r25;
    r41 = fmaf(r28, r23, r41);
    r41 = fmaf(r50, r38, r41);
    r40 = r40 * r6;
    r40 = r40 * r41;
    r1 = fmaf(r32, r40, r1);
    r40 = r4 * r3;
    r6 = r45 * r42;
    r6 = r6 * r9;
    r6 = r6 * r41;
    r41 = r4 * r50;
    r41 = r41 * r9;
    r41 = r41 * r48;
    r41 = fmaf(r11, r41, r32 * r6);
    r41 = fmaf(r33, r12, r41);
    r40 = fmaf(r41, r40, r1 * r44);
    WriteSum3<float, float>((float *)inout_shared, r0, r37, r40);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = fmaf(r8, r8, r43 * r43);
    r37 = fmaf(r7, r7, r36 * r36);
    r0 = fmaf(r1, r1, r41 * r41);
    WriteSum3<float, float>((float *)inout_shared, r40, r37, r0);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = fmaf(r43, r7, r8 * r36);
    r8 = fmaf(r8, r1, r43 * r41);
    r1 = fmaf(r36, r1, r7 * r41);
    WriteSum3<float, float>((float *)inout_shared, r0, r8, r1);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipal"
                    "PointResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<
      n_blocks, 1024, 24576>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, point, point_num_alloc,
      point_indices, pixel, pixel_num_alloc, pose, pose_num_alloc,
      focal_and_extra, focal_and_extra_num_alloc, principal_point,
      principal_point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipal"
                    "PointResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar