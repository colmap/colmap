#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_fixed_pose_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void
__launch_bounds__(1024, 1) SimpleRadialFixedPoseResJacFirstKernel(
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
        r57 = 0, r58 = 0, r59 = 0, r60 = 0, r61 = 0, r62 = 0, r63 = 0;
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
    r47 = 9.99999999999999955e-07;
    r37 = fmaf(r26, r34, r37);
    r37 = fmaf(r11, r37, r10);
    r42 = fmaf(r14, r42, r41);
    r46 = r25 + r46;
    r41 = r15 * r15;
    r41 = r14 * r41;
    r46 = r46 + r41;
    r44 = r16 * r17;
    r44 = r44 * r29;
    r43 = r15 * r18;
    r43 = fmaf(r29, r43, r44);
    r36 = r29 * r23;
    r36 = r36 * r26;
    r31 = fmaf(r33, r31, r36);
    r35 = r30 * r30;
    r35 = r35 * r14;
    r27 = r35 + r27;
    r37 = fmaf(r38, r42, r37);
    r37 = fmaf(r40, r46, r37);
    r37 = fmaf(r39, r43, r37);
    r37 = fmaf(r12, r31, r37);
    r37 = fmaf(r13, r27, r37);
    r27 = copysign(1.0, r37);
    r27 = fmaf(r47, r27, r37);
    r47 = r27 * r27;
    r47 = 1.0 / r47;
    r37 = r28 * r28;
    r31 = r29 * r23;
    r31 = fmaf(r33, r31, r32);
    r31 = fmaf(r11, r31, r9);
    r32 = r17 * r18;
    r32 = fmaf(r29, r32, r45);
    r48 = r25 + r48;
    r48 = r48 + r41;
    r41 = r15 * r18;
    r41 = fmaf(r14, r41, r44);
    r34 = fmaf(r30, r34, r36);
    r24 = r25 + r24;
    r24 = r24 + r35;
    r31 = fmaf(r38, r32, r31);
    r31 = fmaf(r39, r48, r31);
    r31 = fmaf(r40, r41, r31);
    r31 = fmaf(r13, r34, r31);
    r31 = fmaf(r12, r24, r31);
    r24 = r31 * r31;
    r24 = fmaf(r47, r24, r47 * r37);
    r24 = fmaf(r1, r24, r25);
    r24 = r0 * r24;
    r27 = 1.0 / r27;
    r24 = r24 * r27;
    r7 = fmaf(r28, r24, r7);
    r6 = fmaf(r5, r6, r3);
    r6 = fmaf(r31, r24, r6);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r7, r6);
    r6 = fmaf(r6, r6, r7 * r7);
  };
  SumStore<float>(out_rTr_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r6);
  if (global_thread_idx < problem_size) {
    r6 = -2.00000000000000000e+00;
    r7 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r31 = -1.00000000000000000e+00;
    r7 = fmaf(r31, r24, r7);
    r7 = fmaf(r17, r22, r7);
    r24 = r7 * r7;
    r24 = r6 * r24;
    r28 = 1.00000000000000000e+00;
    r27 = r15 * r21;
    r27 = fmaf(r31, r27, r18 * r20);
    r27 = fmaf(r16, r22, r27);
    r27 = fmaf(r17, r19, r27);
    r25 = r27 * r27;
    r25 = fmaf(r6, r25, r28);
    r47 = r24 + r25;
    r47 = fmaf(r11, r47, r8);
    r37 = 2.00000000000000000e+00;
    r34 = fmaf(r15, r22, r18 * r19);
    r41 = r17 * r20;
    r34 = fmaf(r31, r41, r34);
    r34 = fmaf(r16, r21, r34);
    r41 = r37 * r34;
    r48 = r27 * r41;
    r32 = fmaf(r16, r20, r15 * r19);
    r32 = fmaf(r17, r21, r32);
    r32 = fmaf(r31, r32, r18 * r22);
    r35 = r6 * r32;
    r30 = fmaf(r7, r35, r48);
    r36 = r37 * r27;
    r44 = r7 * r41;
    r36 = fmaf(r32, r36, r44);
    r14 = r15 * r17;
    r14 = r14 * r37;
    r45 = r16 * r18;
    r33 = fmaf(r37, r45, r14);
    r43 = r17 * r18;
    r46 = r15 * r16;
    r46 = r46 * r37;
    r43 = fmaf(r6, r43, r46);
    r42 = r16 * r16;
    r42 = r42 * r6;
    r49 = r28 + r42;
    r50 = r17 * r17;
    r50 = r6 * r50;
    r49 = r49 + r50;
    r47 = fmaf(r12, r30, r47);
    r47 = fmaf(r13, r36, r47);
    r47 = fmaf(r40, r33, r47);
    r47 = fmaf(r39, r43, r47);
    r47 = fmaf(r38, r49, r47);
    r49 = 9.99999999999999955e-07;
    r44 = fmaf(r27, r35, r44);
    r44 = fmaf(r11, r44, r10);
    r45 = fmaf(r6, r45, r14);
    r42 = r28 + r42;
    r14 = r15 * r15;
    r14 = r6 * r14;
    r42 = r42 + r14;
    r43 = r16 * r17;
    r43 = r43 * r37;
    r33 = r15 * r18;
    r33 = fmaf(r37, r33, r43);
    r36 = r37 * r7;
    r36 = r36 * r27;
    r41 = fmaf(r32, r41, r36);
    r30 = r34 * r34;
    r30 = r30 * r6;
    r25 = r30 + r25;
    r44 = fmaf(r38, r45, r44);
    r44 = fmaf(r40, r42, r44);
    r44 = fmaf(r39, r33, r44);
    r44 = fmaf(r12, r41, r44);
    r44 = fmaf(r13, r25, r44);
    r25 = copysign(1.0, r44);
    r25 = fmaf(r49, r25, r44);
    r49 = r25 * r25;
    r49 = 1.0 / r49;
    r44 = r47 * r47;
    r41 = r37 * r7;
    r41 = fmaf(r32, r41, r48);
    r41 = fmaf(r11, r41, r9);
    r48 = r17 * r18;
    r48 = fmaf(r37, r48, r46);
    r50 = r28 + r50;
    r50 = r50 + r14;
    r14 = r15 * r18;
    r14 = fmaf(r6, r14, r43);
    r35 = fmaf(r34, r35, r36);
    r24 = r28 + r24;
    r24 = r24 + r30;
    r41 = fmaf(r38, r48, r41);
    r41 = fmaf(r39, r50, r41);
    r41 = fmaf(r40, r14, r41);
    r41 = fmaf(r13, r35, r41);
    r41 = fmaf(r12, r24, r41);
    r24 = r41 * r41;
    r35 = fmaf(r49, r24, r49 * r44);
    r14 = fmaf(r1, r35, r28);
    r25 = 1.0 / r25;
    r50 = r14 * r25;
    r48 = r47 * r50;
    r30 = r41 * r50;
    r34 = r47 * r25;
    r36 = r0 * r35;
    r34 = r34 * r36;
    r43 = r41 * r25;
    r43 = r43 * r36;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r48, r30,
        r34, r43);
    r6 = fmaf(r4, r31, r2);
    r46 = r0 * r47;
    r6 = fmaf(r50, r46, r6);
    r6 = r31 * r6;
    r46 = fmaf(r5, r31, r3);
    r32 = r0 * r41;
    r46 = fmaf(r50, r32, r46);
    r32 = r31 * r46;
    r33 = r47 * r6;
    r42 = r31 * r41;
    r42 = r42 * r46;
    r42 = fmaf(r50, r42, r50 * r33);
    r50 = r25 * r36;
    r45 = r31 * r41;
    r45 = r45 * r46;
    r45 = r45 * r25;
    r45 = fmaf(r36, r45, r33 * r50);
    WriteSum4<float, float>((float *)inout_shared, r42, r45, r6, r32);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r32 = r14 * r14;
    r32 = r32 * r49;
    r32 = fmaf(r24, r32, r44 * r32);
    r35 = r0 * r35;
    r49 = r49 * r36;
    r35 = r35 * r49;
    r35 = fmaf(r44, r35, r24 * r35);
    WriteSum4<float, float>((float *)inout_shared, r32, r35, r28, r28);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r28 = r14 * r44;
    r35 = r14 * r24;
    r35 = fmaf(r49, r35, r49 * r28);
    WriteSum4<float, float>((float *)inout_shared, r35, r48, r30, r34);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r43, r34);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = -2.00000000000000000e+00;
    r43 = fmaf(r15, r20, r18 * r21);
    r30 = r16 * r19;
    r48 = -1.00000000000000000e+00;
    r43 = fmaf(r48, r30, r43);
    r43 = fmaf(r17, r22, r43);
    r30 = r43 * r43;
    r30 = r34 * r30;
    r35 = 1.00000000000000000e+00;
    r28 = r15 * r21;
    r28 = fmaf(r48, r28, r18 * r20);
    r28 = fmaf(r16, r22, r28);
    r28 = fmaf(r17, r19, r28);
    r49 = r28 * r28;
    r49 = fmaf(r34, r49, r35);
    r32 = r30 + r49;
    r8 = fmaf(r11, r32, r8);
    r6 = r43 * r34;
    r45 = fmaf(r16, r20, r15 * r19);
    r45 = fmaf(r17, r21, r45);
    r45 = fmaf(r48, r45, r18 * r22);
    r42 = 2.00000000000000000e+00;
    r22 = fmaf(r15, r22, r18 * r19);
    r50 = r17 * r20;
    r22 = fmaf(r48, r50, r22);
    r22 = fmaf(r16, r21, r22);
    r50 = r42 * r22;
    r33 = r28 * r50;
    r6 = fmaf(r45, r6, r33);
    r46 = r42 * r28;
    r51 = r43 * r50;
    r46 = fmaf(r45, r46, r51);
    r52 = r15 * r17;
    r52 = r52 * r42;
    r53 = r16 * r18;
    r54 = fmaf(r42, r53, r52);
    r55 = r15 * r16;
    r55 = r55 * r42;
    r56 = r17 * r18;
    r56 = fmaf(r34, r56, r55);
    r57 = r16 * r16;
    r57 = r57 * r34;
    r58 = r35 + r57;
    r59 = r17 * r17;
    r59 = r34 * r59;
    r58 = r58 + r59;
    r8 = fmaf(r12, r6, r8);
    r8 = fmaf(r13, r46, r8);
    r8 = fmaf(r40, r54, r8);
    r8 = fmaf(r39, r56, r8);
    r8 = fmaf(r38, r58, r8);
    r58 = r42 * r43;
    r58 = fmaf(r45, r58, r33);
    r33 = r42 * r58;
    r9 = fmaf(r11, r58, r9);
    r56 = r17 * r18;
    r56 = fmaf(r42, r56, r55);
    r59 = r35 + r59;
    r55 = r15 * r15;
    r55 = r34 * r55;
    r59 = r59 + r55;
    r54 = r16 * r17;
    r54 = r54 * r42;
    r60 = r15 * r18;
    r60 = fmaf(r34, r60, r54);
    r61 = r42 * r43;
    r61 = r61 * r28;
    r62 = r22 * r34;
    r62 = fmaf(r45, r62, r61);
    r30 = r35 + r30;
    r63 = r22 * r22;
    r63 = r63 * r34;
    r30 = r30 + r63;
    r9 = fmaf(r38, r56, r9);
    r9 = fmaf(r39, r59, r9);
    r9 = fmaf(r40, r60, r9);
    r9 = fmaf(r13, r62, r9);
    r9 = fmaf(r12, r30, r9);
    r60 = 9.99999999999999955e-07;
    r59 = r34 * r28;
    r59 = fmaf(r45, r59, r51);
    r11 = fmaf(r11, r59, r10);
    r53 = fmaf(r34, r53, r52);
    r57 = r35 + r57;
    r57 = r57 + r55;
    r55 = r15 * r18;
    r55 = fmaf(r42, r55, r54);
    r50 = fmaf(r45, r50, r61);
    r49 = r63 + r49;
    r11 = fmaf(r38, r53, r11);
    r11 = fmaf(r40, r57, r11);
    r11 = fmaf(r39, r55, r11);
    r11 = fmaf(r12, r50, r11);
    r11 = fmaf(r13, r49, r11);
    r13 = copysign(1.0, r11);
    r13 = fmaf(r60, r13, r11);
    r60 = r13 * r13;
    r11 = 1.0 / r60;
    r12 = r9 * r11;
    r55 = r42 * r32;
    r55 = r55 * r8;
    r55 = fmaf(r11, r55, r12 * r33);
    r60 = r13 * r60;
    r60 = 1.0 / r60;
    r60 = r34 * r60;
    r33 = r59 * r60;
    r39 = r8 * r8;
    r55 = fmaf(r39, r33, r55);
    r57 = r9 * r9;
    r57 = r57 * r60;
    r55 = fmaf(r59, r57, r55);
    r55 = r1 * r55;
    r13 = 1.0 / r13;
    r13 = r0 * r13;
    r55 = r55 * r13;
    r33 = r0 * r48;
    r40 = fmaf(r9, r12, r11 * r39);
    r40 = fmaf(r1, r40, r35);
    r33 = r33 * r59;
    r33 = r33 * r8;
    r33 = r33 * r40;
    r33 = fmaf(r11, r33, r8 * r55);
    r35 = r40 * r13;
    r33 = fmaf(r32, r35, r33);
    r53 = r0 * r48;
    r53 = r53 * r40;
    r53 = r53 * r12;
    r38 = fmaf(r58, r35, r59 * r53);
    r38 = fmaf(r9, r55, r38);
    r55 = r1 * r8;
    r63 = r42 * r6;
    r63 = r63 * r8;
    r63 = fmaf(r11, r63, r50 * r57);
    r45 = r42 * r30;
    r63 = fmaf(r12, r45, r63);
    r61 = r50 * r60;
    r63 = fmaf(r39, r61, r63);
    r55 = r55 * r63;
    r55 = fmaf(r13, r55, r6 * r35);
    r61 = r0 * r48;
    r61 = r61 * r50;
    r61 = r61 * r8;
    r61 = r61 * r40;
    r55 = fmaf(r11, r61, r55);
    r61 = fmaf(r50, r53, r30 * r35);
    r45 = r1 * r9;
    r45 = r45 * r63;
    r61 = fmaf(r13, r45, r61);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r33, r38,
        r55, r61);
    r45 = r0 * r48;
    r45 = r45 * r49;
    r45 = r45 * r8;
    r45 = r45 * r40;
    r45 = fmaf(r46, r35, r11 * r45);
    r40 = r1 * r8;
    r63 = r42 * r62;
    r57 = fmaf(r49, r57, r12 * r63);
    r63 = r49 * r60;
    r57 = fmaf(r39, r63, r57);
    r39 = r42 * r46;
    r39 = r39 * r8;
    r57 = fmaf(r11, r39, r57);
    r40 = r40 * r57;
    r45 = fmaf(r13, r40, r45);
    r40 = r1 * r9;
    r40 = r40 * r57;
    r40 = fmaf(r13, r40, r62 * r35);
    r40 = fmaf(r49, r53, r40);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r45, r40);
    r53 = r48 * r33;
    r4 = fmaf(r4, r48, r2);
    r4 = fmaf(r8, r35, r4);
    r2 = r48 * r38;
    r5 = fmaf(r5, r48, r3);
    r5 = fmaf(r9, r35, r5);
    r2 = fmaf(r5, r2, r4 * r53);
    r53 = r48 * r61;
    r35 = r48 * r55;
    r35 = fmaf(r4, r35, r5 * r53);
    r53 = r48 * r45;
    r3 = r48 * r40;
    r3 = fmaf(r5, r3, r4 * r53);
    WriteSum3<float, float>((float *)inout_shared, r2, r35, r3);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r38, r38, r33 * r33);
    r35 = fmaf(r61, r61, r55 * r55);
    r2 = fmaf(r45, r45, r40 * r40);
    WriteSum3<float, float>((float *)inout_shared, r3, r35, r2);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = fmaf(r38, r61, r33 * r55);
    r35 = fmaf(r38, r40, r33 * r45);
    r3 = fmaf(r61, r40, r55 * r45);
    WriteSum3<float, float>((float *)inout_shared, r2, r35, r3);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialFixedPoseResJacFirst(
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
      cudaFuncSetAttribute(SimpleRadialFixedPoseResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialFixedPoseResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialFixedPoseResJacFirstKernel<<<n_blocks, 1024, 32768>>>(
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
        std::string("SimpleRadialFixedPoseResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar