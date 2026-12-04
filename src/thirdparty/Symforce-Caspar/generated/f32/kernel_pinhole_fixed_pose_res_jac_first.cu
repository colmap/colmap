#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_fixed_pose_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeFixedPoseResJacFirstKernel(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *out_res, unsigned int out_res_num_alloc,
    float *const out_rTr, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int calib_indices_shared_offset = 16384;
  constexpr unsigned int point_indices_shared_offset = 24576;

  SharedIndex *const calib_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + calib_indices_shared_offset);
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});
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
        r49 = 0, r50 = 0, r51 = 0, r52 = 0, r53 = 0, r54 = 0, r55 = 0, r56 = 0,
        r57 = 0, r58 = 0;
  LoadShared<4, float, float>(calib, 0 * calib_num_alloc, calib_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       calib_indices_loc[threadIdx.x].target, r0, r1, r2, r3);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r4, r5);
    r6 = -1.00000000000000000e+00;
    r7 = fmaf(r4, r6, r2);
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r8, r9, r10);
  };
  LoadShared<3, float, float>(point, 0 * point_num_alloc, point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       point_indices_loc[threadIdx.x].target, r11, r12, r13);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r14 = -2.00000000000000000e+00;
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r15, r16, r17, r18);
    ReadIdx4<1024, float, float, float4>(pose, 0 * pose_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r23 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r17, r22, r23);
    r24 = r23 * r23;
    r24 = r14 * r24;
    r25 = 1.00000000000000000e+00;
    r26 = r15 * r21;
    r26 = fmaf(r6, r26, r18 * r20);
    r26 = fmaf(r16, r22, r26);
    r26 = fmaf(r17, r19, r26);
    r27 = r26 * r26;
    r27 = fmaf(r14, r27, r25);
    r28 = r24 + r27;
    r28 = fmaf(r11, r28, r8);
    r29 = 2.00000000000000000e+00;
    r30 = fmaf(r15, r22, r18 * r19);
    r31 = r17 * r20;
    r30 = fmaf(r6, r31, r30);
    r30 = fmaf(r16, r21, r30);
    r31 = r29 * r30;
    r32 = r26 * r31;
    r33 = fmaf(r16, r20, r15 * r19);
    r33 = fmaf(r17, r21, r33);
    r33 = fmaf(r6, r33, r18 * r22);
    r34 = r14 * r33;
    r35 = fmaf(r23, r34, r32);
    r36 = r29 * r26;
    r37 = r23 * r31;
    r36 = fmaf(r33, r36, r37);
    ReadIdx3<1024, float, float, float4>(pose, 4 * pose_num_alloc,
                                         global_thread_idx, r38, r39, r40);
    r41 = r15 * r17;
    r41 = r41 * r29;
    r42 = r16 * r18;
    r43 = fmaf(r29, r42, r41);
    r44 = r17 * r18;
    r45 = r15 * r16;
    r45 = r45 * r29;
    r44 = fmaf(r14, r44, r45);
    r46 = r16 * r16;
    r46 = r46 * r14;
    r47 = r25 + r46;
    r48 = r17 * r17;
    r48 = r14 * r48;
    r47 = r47 + r48;
    r28 = fmaf(r12, r35, r28);
    r28 = fmaf(r13, r36, r28);
    r28 = fmaf(r40, r43, r28);
    r28 = fmaf(r39, r44, r28);
    r28 = fmaf(r38, r47, r28);
    r47 = r0 * r28;
    r44 = 9.99999999999999955e-07;
    r37 = fmaf(r26, r34, r37);
    r37 = fmaf(r11, r37, r10);
    r42 = fmaf(r14, r42, r41);
    r46 = r25 + r46;
    r41 = r15 * r15;
    r41 = r14 * r41;
    r46 = r46 + r41;
    r43 = r16 * r17;
    r43 = r43 * r29;
    r36 = r15 * r18;
    r36 = fmaf(r29, r36, r43);
    r35 = r29 * r23;
    r35 = r35 * r26;
    r31 = fmaf(r33, r31, r35);
    r49 = r30 * r30;
    r49 = r49 * r14;
    r27 = r49 + r27;
    r37 = fmaf(r38, r42, r37);
    r37 = fmaf(r40, r46, r37);
    r37 = fmaf(r39, r36, r37);
    r37 = fmaf(r12, r31, r37);
    r37 = fmaf(r13, r27, r37);
    r27 = copysign(1.0, r37);
    r27 = fmaf(r44, r27, r37);
    r27 = 1.0 / r27;
    r7 = fmaf(r27, r47, r7);
    r6 = fmaf(r5, r6, r3);
    r47 = r29 * r23;
    r47 = fmaf(r33, r47, r32);
    r47 = fmaf(r11, r47, r9);
    r32 = r17 * r18;
    r32 = fmaf(r29, r32, r45);
    r48 = r25 + r48;
    r48 = r48 + r41;
    r41 = r15 * r18;
    r41 = fmaf(r14, r41, r43);
    r34 = fmaf(r30, r34, r35);
    r24 = r25 + r24;
    r24 = r24 + r49;
    r47 = fmaf(r38, r32, r47);
    r47 = fmaf(r39, r48, r47);
    r47 = fmaf(r40, r41, r47);
    r47 = fmaf(r13, r34, r47);
    r47 = fmaf(r12, r24, r47);
    r24 = r1 * r47;
    r6 = fmaf(r27, r24, r6);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r7, r6);
    r6 = fmaf(r6, r6, r7 * r7);
  };
  SumStore<float>(out_rTr_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r6);
  if (global_thread_idx < problem_size) {
    r6 = 9.99999999999999955e-07;
    r7 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r27 = -1.00000000000000000e+00;
    r7 = fmaf(r27, r24, r7);
    r7 = fmaf(r17, r22, r7);
    r24 = 2.00000000000000000e+00;
    r34 = fmaf(r15, r22, r18 * r19);
    r41 = r17 * r20;
    r34 = fmaf(r27, r41, r34);
    r34 = fmaf(r16, r21, r34);
    r41 = r24 * r34;
    r48 = r7 * r41;
    r32 = r15 * r21;
    r32 = fmaf(r27, r32, r18 * r20);
    r32 = fmaf(r16, r22, r32);
    r32 = fmaf(r17, r19, r32);
    r49 = -2.00000000000000000e+00;
    r25 = fmaf(r16, r20, r15 * r19);
    r25 = fmaf(r17, r21, r25);
    r25 = fmaf(r27, r25, r18 * r22);
    r30 = r49 * r25;
    r35 = fmaf(r32, r30, r48);
    r35 = fmaf(r11, r35, r10);
    r43 = r15 * r17;
    r43 = r43 * r24;
    r14 = r16 * r18;
    r45 = fmaf(r49, r14, r43);
    r33 = 1.00000000000000000e+00;
    r44 = r16 * r16;
    r44 = r44 * r49;
    r37 = r33 + r44;
    r31 = r15 * r15;
    r31 = r49 * r31;
    r37 = r37 + r31;
    r36 = r16 * r17;
    r36 = r36 * r24;
    r46 = r15 * r18;
    r46 = fmaf(r24, r46, r36);
    r42 = r24 * r7;
    r42 = r42 * r32;
    r50 = fmaf(r25, r41, r42);
    r51 = r34 * r34;
    r51 = r51 * r49;
    r52 = r32 * r32;
    r52 = fmaf(r49, r52, r33);
    r53 = r51 + r52;
    r35 = fmaf(r38, r45, r35);
    r35 = fmaf(r40, r37, r35);
    r35 = fmaf(r39, r46, r35);
    r35 = fmaf(r12, r50, r35);
    r35 = fmaf(r13, r53, r35);
    r53 = copysign(1.0, r35);
    r53 = fmaf(r6, r53, r35);
    r6 = 1.0 / r53;
    r35 = r7 * r7;
    r35 = r49 * r35;
    r52 = r35 + r52;
    r52 = fmaf(r11, r52, r8);
    r41 = r32 * r41;
    r50 = fmaf(r7, r30, r41);
    r46 = r24 * r32;
    r46 = fmaf(r25, r46, r48);
    r14 = fmaf(r24, r14, r43);
    r43 = r17 * r18;
    r48 = r15 * r16;
    r48 = r48 * r24;
    r43 = fmaf(r49, r43, r48);
    r44 = r33 + r44;
    r37 = r17 * r17;
    r37 = r49 * r37;
    r44 = r44 + r37;
    r52 = fmaf(r12, r50, r52);
    r52 = fmaf(r13, r46, r52);
    r52 = fmaf(r40, r14, r52);
    r52 = fmaf(r39, r43, r52);
    r52 = fmaf(r38, r44, r52);
    r44 = r6 * r52;
    r43 = r24 * r7;
    r43 = fmaf(r25, r43, r41);
    r43 = fmaf(r11, r43, r9);
    r41 = r17 * r18;
    r41 = fmaf(r24, r41, r48);
    r37 = r33 + r37;
    r37 = r37 + r31;
    r31 = r15 * r18;
    r31 = fmaf(r49, r31, r36);
    r30 = fmaf(r34, r30, r42);
    r35 = r33 + r35;
    r35 = r35 + r51;
    r43 = fmaf(r38, r41, r43);
    r43 = fmaf(r39, r37, r43);
    r43 = fmaf(r40, r31, r43);
    r43 = fmaf(r13, r30, r43);
    r43 = fmaf(r12, r35, r43);
    r35 = r43 * r6;
    WriteIdx2<1024, float, float, float2>(out_calib_jac,
                                          0 * out_calib_jac_num_alloc,
                                          global_thread_idx, r44, r35);
    r30 = fmaf(r4, r27, r2);
    r30 = fmaf(r0, r44, r30);
    r30 = r27 * r30;
    r31 = fmaf(r5, r27, r3);
    r37 = r1 * r43;
    r31 = fmaf(r6, r37, r31);
    r37 = r27 * r31;
    r41 = r44 * r30;
    r27 = r27 * r43;
    r27 = r27 * r31;
    r27 = r27 * r6;
    WriteSum4<float, float>((float *)inout_shared, r41, r27, r30, r37);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r52 = r52 * r52;
    r53 = r53 * r53;
    r53 = 1.0 / r53;
    r52 = r52 * r53;
    r37 = r43 * r43;
    r37 = r53 * r37;
    WriteSum4<float, float>((float *)inout_shared, r52, r37, r33, r33);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r33 = 0.00000000000000000e+00;
    WriteSum4<float, float>((float *)inout_shared, r33, r44, r33, r33);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r35, r33);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r33 = fmaf(r15, r22, r18 * r19);
    r35 = r17 * r20;
    r44 = -1.00000000000000000e+00;
    r33 = fmaf(r44, r35, r33);
    r33 = fmaf(r16, r21, r33);
    r35 = 2.00000000000000000e+00;
    r37 = fmaf(r15, r20, r18 * r21);
    r52 = r16 * r19;
    r37 = fmaf(r44, r52, r37);
    r37 = fmaf(r17, r22, r37);
    r52 = r35 * r37;
    r53 = r33 * r52;
    r30 = r15 * r21;
    r30 = fmaf(r44, r30, r18 * r20);
    r30 = fmaf(r16, r22, r30);
    r30 = fmaf(r17, r19, r30);
    r27 = -2.00000000000000000e+00;
    r41 = fmaf(r16, r20, r15 * r19);
    r41 = fmaf(r17, r21, r41);
    r41 = fmaf(r44, r41, r18 * r22);
    r22 = r27 * r41;
    r6 = fmaf(r30, r22, r53);
    r31 = 9.99999999999999955e-07;
    r10 = fmaf(r11, r6, r10);
    r51 = r15 * r17;
    r51 = r51 * r35;
    r34 = r16 * r18;
    r42 = fmaf(r27, r34, r51);
    r36 = r15 * r15;
    r36 = r27 * r36;
    r49 = 1.00000000000000000e+00;
    r48 = r16 * r16;
    r48 = fmaf(r27, r48, r49);
    r25 = r36 + r48;
    r14 = r16 * r17;
    r14 = r14 * r35;
    r46 = r15 * r18;
    r46 = fmaf(r35, r46, r14);
    r50 = r35 * r33;
    r45 = r30 * r52;
    r50 = fmaf(r41, r50, r45);
    r54 = r30 * r30;
    r54 = r27 * r54;
    r55 = r49 + r54;
    r56 = r33 * r33;
    r56 = r27 * r56;
    r55 = r55 + r56;
    r10 = fmaf(r38, r42, r10);
    r10 = fmaf(r40, r25, r10);
    r10 = fmaf(r39, r46, r10);
    r10 = fmaf(r12, r50, r10);
    r10 = fmaf(r13, r55, r10);
    r46 = copysign(1.0, r10);
    r46 = fmaf(r31, r46, r10);
    r31 = r46 * r46;
    r31 = 1.0 / r31;
    r31 = r44 * r31;
    r10 = r6 * r31;
    r54 = r49 + r54;
    r25 = r37 * r37;
    r25 = r25 * r27;
    r54 = r54 + r25;
    r8 = fmaf(r11, r54, r8);
    r42 = r35 * r33;
    r42 = r42 * r30;
    r37 = fmaf(r37, r22, r42);
    r57 = r35 * r30;
    r57 = fmaf(r41, r57, r53);
    r34 = fmaf(r35, r34, r51);
    r51 = r17 * r18;
    r53 = r15 * r16;
    r53 = r53 * r35;
    r51 = fmaf(r27, r51, r53);
    r58 = r17 * r17;
    r58 = r27 * r58;
    r48 = r58 + r48;
    r8 = fmaf(r12, r37, r8);
    r8 = fmaf(r13, r57, r8);
    r8 = fmaf(r40, r34, r8);
    r8 = fmaf(r39, r51, r8);
    r8 = fmaf(r38, r48, r8);
    r8 = r0 * r8;
    r48 = r0 * r54;
    r46 = 1.0 / r46;
    r48 = fmaf(r46, r48, r8 * r10);
    r10 = r1 * r46;
    r52 = fmaf(r41, r52, r42);
    r11 = fmaf(r11, r52, r9);
    r9 = r17 * r18;
    r9 = fmaf(r35, r9, r53);
    r58 = r49 + r58;
    r58 = r58 + r36;
    r36 = r15 * r18;
    r36 = fmaf(r27, r36, r14);
    r22 = fmaf(r33, r22, r45);
    r25 = r49 + r25;
    r25 = r25 + r56;
    r11 = fmaf(r38, r9, r11);
    r11 = fmaf(r39, r58, r11);
    r11 = fmaf(r40, r36, r11);
    r11 = fmaf(r13, r22, r11);
    r11 = fmaf(r12, r25, r11);
    r12 = r1 * r11;
    r12 = r12 * r31;
    r52 = fmaf(r6, r12, r52 * r10);
    r13 = r50 * r31;
    r36 = r0 * r37;
    r36 = fmaf(r46, r36, r8 * r13);
    r25 = fmaf(r50, r12, r25 * r10);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r48, r52,
        r36, r25);
    r13 = r0 * r57;
    r40 = r55 * r31;
    r40 = fmaf(r8, r40, r46 * r13);
    r12 = fmaf(r55, r12, r22 * r10);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r40, r12);
    r22 = r44 * r52;
    r5 = fmaf(r5, r44, r3);
    r5 = fmaf(r11, r10, r5);
    r10 = r44 * r48;
    r4 = fmaf(r4, r44, r2);
    r4 = fmaf(r46, r8, r4);
    r10 = fmaf(r4, r10, r5 * r22);
    r22 = r44 * r25;
    r8 = r44 * r36;
    r8 = fmaf(r4, r8, r5 * r22);
    r22 = r44 * r12;
    r46 = r44 * r40;
    r46 = fmaf(r4, r46, r5 * r22);
    WriteSum3<float, float>((float *)inout_shared, r10, r8, r46);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r46 = fmaf(r48, r48, r52 * r52);
    r8 = fmaf(r25, r25, r36 * r36);
    r10 = fmaf(r40, r40, r12 * r12);
    WriteSum3<float, float>((float *)inout_shared, r46, r8, r10);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r10 = fmaf(r48, r36, r52 * r25);
    r8 = fmaf(r52, r12, r48 * r40);
    r46 = fmaf(r25, r12, r36 * r40);
    WriteSum3<float, float>((float *)inout_shared, r10, r8, r46);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeFixedPoseResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *out_res, unsigned int out_res_num_alloc,
    float *const out_rTr, float *out_calib_jac,
    unsigned int out_calib_jac_num_alloc, float *const out_calib_njtr,
    unsigned int out_calib_njtr_num_alloc, float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, float *out_point_jac,
    unsigned int out_point_jac_num_alloc, float *const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, float *const out_point_precond_diag,
    unsigned int out_point_precond_diag_num_alloc,
    float *const out_point_precond_tril,
    unsigned int out_point_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeFixedPoseResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeFixedPoseResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeFixedPoseResJacFirstKernel<<<n_blocks, 1024, 32768>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, calib, calib_num_alloc,
      calib_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_calib_jac, out_calib_jac_num_alloc, out_calib_njtr,
      out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, out_point_jac, out_point_jac_num_alloc,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril,
      out_point_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeFixedPoseResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar