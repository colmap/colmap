#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialResJacFirstKernel(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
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
  constexpr unsigned int pose_indices_shared_offset = 16384;
  constexpr unsigned int calib_indices_shared_offset = 24576;
  constexpr unsigned int point_indices_shared_offset = 32768;

  SharedIndex *const pose_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_indices_shared_offset);
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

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
        r57 = 0, r58 = 0, r59 = 0, r60 = 0, r61 = 0, r62 = 0, r63 = 0, r64 = 0,
        r65 = 0, r66 = 0, r67 = 0, r68 = 0, r69 = 0, r70 = 0, r71 = 0, r72 = 0,
        r73 = 0, r74 = 0, r75 = 0, r76 = 0, r77 = 0, r78 = 0, r79 = 0, r80 = 0,
        r81 = 0, r82 = 0, r83 = 0, r84 = 0, r85 = 0, r86 = 0, r87 = 0, r88 = 0,
        r89 = 0, r90 = 0, r91 = 0, r92 = 0, r93 = 0, r94 = 0, r95 = 0, r96 = 0,
        r97 = 0, r98 = 0, r99 = 0, r100 = 0, r101 = 0;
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
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r15, r16, r17,
                       r18);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r19, r20, r21, r22);
    r23 = fmaf(r16, r19, r17 * r22);
    r24 = r15 * r20;
    r23 = fmaf(r6, r24, r23);
    r23 = fmaf(r18, r21, r23);
    r24 = r23 * r23;
    r24 = r14 * r24;
    r25 = 1.00000000000000000e+00;
    r26 = r17 * r19;
    r26 = fmaf(r6, r26, r16 * r22);
    r26 = fmaf(r18, r20, r26);
    r26 = fmaf(r15, r21, r26);
    r27 = r26 * r26;
    r27 = fmaf(r14, r27, r25);
    r28 = r24 + r27;
    r28 = fmaf(r11, r28, r8);
    r29 = 2.00000000000000000e+00;
    r30 = fmaf(r18, r19, r15 * r22);
    r31 = r16 * r21;
    r30 = fmaf(r6, r31, r30);
    r30 = fmaf(r17, r20, r30);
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
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r38, r39, r40);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r41 = r19 * r21;
    r41 = r41 * r29;
    r42 = r20 * r22;
    r43 = fmaf(r29, r42, r41);
    r44 = r21 * r22;
    r45 = r19 * r20;
    r45 = r45 * r29;
    r44 = fmaf(r14, r44, r45);
    r46 = r20 * r20;
    r46 = r46 * r14;
    r47 = r25 + r46;
    r48 = r21 * r21;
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
    r41 = r19 * r19;
    r41 = r14 * r41;
    r46 = r46 + r41;
    r44 = r20 * r21;
    r44 = r44 * r29;
    r43 = r19 * r22;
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
    r32 = r21 * r22;
    r32 = fmaf(r29, r32, r45);
    r48 = r25 + r48;
    r48 = r48 + r41;
    r41 = r19 * r22;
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
    r6 = fmaf(r16, r19, r17 * r22);
    r7 = r15 * r20;
    r24 = -1.00000000000000000e+00;
    r6 = fmaf(r24, r7, r6);
    r6 = fmaf(r18, r21, r6);
    r7 = r6 * r6;
    r31 = -2.00000000000000000e+00;
    r7 = r7 * r31;
    r28 = 1.00000000000000000e+00;
    r27 = r18 * r20;
    r25 = fmaf(r16, r22, r27);
    r47 = r15 * r21;
    r37 = r17 * r19;
    r25 = r25 + r47;
    r25 = fmaf(r24, r37, r25);
    r34 = r31 * r25;
    r34 = fmaf(r25, r34, r28);
    r41 = r7 + r34;
    r41 = fmaf(r11, r41, r8);
    r48 = 2.00000000000000000e+00;
    r32 = fmaf(r18, r19, r15 * r22);
    r35 = r16 * r21;
    r32 = fmaf(r24, r35, r32);
    r32 = fmaf(r17, r20, r32);
    r35 = r48 * r32;
    r35 = r35 * r25;
    r30 = r6 * r31;
    r36 = fmaf(r16, r20, r15 * r19);
    r36 = fmaf(r17, r21, r36);
    r36 = fmaf(r24, r36, r18 * r22);
    r30 = fmaf(r36, r30, r35);
    r44 = r48 * r6;
    r44 = r44 * r32;
    r14 = r48 * r36;
    r45 = fmaf(r25, r14, r44);
    r33 = r19 * r21;
    r33 = r33 * r48;
    r43 = r20 * r22;
    r43 = fmaf(r48, r43, r33);
    r46 = r21 * r22;
    r42 = r19 * r20;
    r42 = r42 * r48;
    r46 = fmaf(r31, r46, r42);
    r49 = r20 * r20;
    r49 = r49 * r31;
    r50 = r28 + r49;
    r51 = r21 * r21;
    r51 = r51 * r31;
    r50 = r50 + r51;
    r41 = fmaf(r12, r30, r41);
    r41 = fmaf(r13, r45, r41);
    r41 = fmaf(r40, r43, r41);
    r41 = fmaf(r39, r46, r41);
    r41 = fmaf(r38, r50, r41);
    r45 = r32 * r31;
    r30 = r15 * r22;
    r52 = -5.00000000000000000e-01;
    r53 = r18 * r19;
    r53 = fmaf(r52, r53, r52 * r30);
    r30 = r17 * r20;
    r53 = fmaf(r52, r30, r53);
    r54 = r16 * r21;
    r55 = 5.00000000000000000e-01;
    r53 = fmaf(r55, r54, r53);
    r54 = r31 * r36;
    r30 = r15 * r19;
    r56 = r17 * r21;
    r56 = fmaf(r52, r56, r52 * r30);
    r30 = r22 * r55;
    r57 = r16 * r52;
    r56 = fmaf(r18, r30, r56);
    r56 = fmaf(r20, r57, r56);
    r54 = r54 * r56;
    r45 = fmaf(r53, r45, r54);
    r58 = r48 * r25;
    r59 = fmaf(r55, r37, r22 * r57);
    r59 = fmaf(r52, r27, r59);
    r59 = fmaf(r52, r47, r59);
    r58 = r58 * r59;
    r60 = r48 * r6;
    r61 = r16 * r19;
    r62 = r15 * r20;
    r62 = fmaf(r52, r62, r55 * r61);
    r61 = r18 * r21;
    r62 = fmaf(r55, r61, r62);
    r62 = fmaf(r17, r30, r62);
    r60 = fmaf(r62, r60, r58);
    r45 = r45 + r60;
    r61 = -4.00000000000000000e+00;
    r63 = r32 * r61;
    r64 = r56 * r63;
    r65 = r6 * r59;
    r66 = r61 * r65;
    r67 = r64 + r66;
    r67 = fmaf(r12, r67, r13 * r45);
    r45 = r48 * r32;
    r45 = r45 * r62;
    r68 = fmaf(r59, r14, r45);
    r69 = r48 * r25;
    r69 = r69 * r56;
    r70 = r48 * r6;
    r70 = fmaf(r53, r70, r69);
    r68 = r68 + r70;
    r67 = fmaf(r11, r68, r67);
    r68 = r48 * r67;
    r35 = fmaf(r6, r14, r35);
    r35 = fmaf(r11, r35, r9);
    r71 = r21 * r22;
    r71 = fmaf(r48, r71, r42);
    r51 = r28 + r51;
    r42 = r19 * r19;
    r42 = r42 * r31;
    r51 = r51 + r42;
    r72 = r20 * r21;
    r72 = r72 * r48;
    r73 = r19 * r22;
    r73 = fmaf(r31, r73, r72);
    r74 = r48 * r6;
    r74 = r74 * r25;
    r75 = r32 * r31;
    r75 = fmaf(r36, r75, r74);
    r7 = r28 + r7;
    r76 = r32 * r32;
    r76 = r76 * r31;
    r7 = r7 + r76;
    r35 = fmaf(r38, r71, r35);
    r35 = fmaf(r39, r51, r35);
    r35 = fmaf(r40, r73, r35);
    r35 = fmaf(r13, r75, r35);
    r35 = fmaf(r12, r7, r35);
    r7 = 9.99999999999999955e-07;
    r75 = r31 * r25;
    r75 = fmaf(r36, r75, r44);
    r75 = fmaf(r11, r75, r10);
    r44 = r20 * r22;
    r44 = fmaf(r31, r44, r33);
    r49 = r28 + r49;
    r49 = r49 + r42;
    r42 = r19 * r22;
    r42 = fmaf(r48, r42, r72);
    r74 = fmaf(r32, r14, r74);
    r34 = r76 + r34;
    r75 = fmaf(r38, r44, r75);
    r75 = fmaf(r40, r49, r75);
    r75 = fmaf(r39, r42, r75);
    r75 = fmaf(r12, r74, r75);
    r75 = fmaf(r13, r34, r75);
    r34 = copysign(1.0, r75);
    r34 = fmaf(r7, r34, r75);
    r7 = r34 * r34;
    r75 = 1.0 / r7;
    r74 = r35 * r75;
    r76 = r48 * r41;
    r72 = r25 * r53;
    r33 = fmaf(r62, r14, r48 * r72);
    r77 = r48 * r32;
    r78 = r48 * r6;
    r78 = r78 * r56;
    r77 = fmaf(r59, r77, r78);
    r33 = r33 + r77;
    r45 = r69 + r45;
    r69 = r6 * r31;
    r45 = fmaf(r53, r69, r45);
    r79 = r31 * r36;
    r45 = fmaf(r59, r79, r45);
    r45 = fmaf(r12, r45, r13 * r33);
    r33 = r25 * r62;
    r33 = r33 * r61;
    r66 = r33 + r66;
    r45 = fmaf(r11, r66, r45);
    r76 = r76 * r45;
    r76 = fmaf(r75, r76, r74 * r68);
    r68 = r48 * r32;
    r68 = r68 * r53;
    r66 = r56 * r14;
    r79 = r68 + r66;
    r60 = r60 + r79;
    r69 = r31 * r36;
    r69 = fmaf(r31, r72, r62 * r69);
    r69 = r69 + r77;
    r69 = fmaf(r11, r69, r12 * r60);
    r64 = r33 + r64;
    r69 = fmaf(r13, r64, r69);
    r64 = r35 * r35;
    r7 = r34 * r7;
    r7 = 1.0 / r7;
    r7 = r31 * r7;
    r64 = r64 * r7;
    r33 = r69 * r7;
    r60 = r41 * r41;
    r76 = fmaf(r60, r33, r76);
    r76 = fmaf(r69, r64, r76);
    r76 = r1 * r76;
    r34 = 1.0 / r34;
    r34 = r0 * r34;
    r76 = r76 * r34;
    r33 = r0 * r24;
    r62 = fmaf(r35, r74, r75 * r60);
    r62 = fmaf(r1, r62, r28);
    r33 = r33 * r41;
    r33 = r33 * r69;
    r33 = r33 * r62;
    r33 = fmaf(r75, r33, r41 * r76);
    r28 = r62 * r34;
    r33 = fmaf(r45, r28, r33);
    r45 = r0 * r24;
    r45 = r45 * r62;
    r45 = r45 * r74;
    r80 = fmaf(r69, r45, r67 * r28);
    r80 = fmaf(r35, r76, r80);
    r76 = r1 * r41;
    r81 = r48 * r41;
    r66 = r58 + r66;
    r58 = r48 * r6;
    r82 = r17 * r22;
    r83 = r15 * r20;
    r83 = fmaf(r55, r83, r52 * r82);
    r82 = r18 * r21;
    r83 = fmaf(r52, r82, r83);
    r83 = fmaf(r19, r57, r83);
    r58 = r58 * r83;
    r82 = r48 * r32;
    r84 = r18 * r19;
    r85 = r17 * r20;
    r85 = fmaf(r55, r85, r55 * r84);
    r85 = fmaf(r15, r30, r85);
    r85 = fmaf(r21, r57, r85);
    r82 = fmaf(r85, r82, r58);
    r66 = r66 + r82;
    r57 = r25 * r56;
    r57 = r57 * r61;
    r84 = r6 * r61;
    r84 = r84 * r85;
    r86 = r57 + r84;
    r86 = fmaf(r11, r86, r13 * r66);
    r66 = r31 * r36;
    r66 = fmaf(r31, r65, r85 * r66);
    r87 = r48 * r32;
    r87 = r87 * r56;
    r88 = r48 * r25;
    r88 = fmaf(r83, r88, r87);
    r66 = r66 + r88;
    r86 = fmaf(r12, r66, r86);
    r81 = r81 * r86;
    r66 = r31 * r25;
    r66 = fmaf(r59, r66, r54);
    r66 = r66 + r82;
    r82 = r48 * r25;
    r82 = r82 * r85;
    r89 = fmaf(r83, r14, r82);
    r89 = r89 + r77;
    r89 = fmaf(r12, r89, r11 * r66);
    r66 = r83 * r63;
    r57 = r57 + r66;
    r89 = fmaf(r13, r57, r89);
    r57 = r89 * r7;
    r57 = fmaf(r60, r57, r75 * r81);
    r82 = r78 + r82;
    r78 = r32 * r31;
    r82 = fmaf(r59, r78, r82);
    r59 = r31 * r36;
    r82 = fmaf(r83, r59, r82);
    r85 = fmaf(r85, r14, r48 * r65);
    r85 = r85 + r88;
    r85 = fmaf(r11, r85, r13 * r82);
    r66 = r84 + r66;
    r85 = fmaf(r12, r66, r85);
    r66 = r48 * r85;
    r57 = fmaf(r74, r66, r57);
    r57 = fmaf(r89, r64, r57);
    r76 = r76 * r57;
    r66 = r0 * r24;
    r66 = r66 * r41;
    r66 = r66 * r62;
    r66 = r66 * r89;
    r66 = fmaf(r75, r66, r34 * r76);
    r66 = fmaf(r86, r28, r66);
    r86 = r1 * r35;
    r86 = r86 * r57;
    r86 = fmaf(r34, r86, r85 * r28);
    r86 = fmaf(r89, r45, r86);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r33, r80,
        r66, r86);
    r57 = r0 * r24;
    r37 = fmaf(r52, r37, r16 * r30);
    r37 = fmaf(r55, r27, r37);
    r37 = fmaf(r55, r47, r37);
    r63 = r37 * r63;
    r72 = r61 * r72;
    r47 = r63 + r72;
    r55 = r48 * r6;
    r55 = r55 * r37;
    r87 = r87 + r55;
    r27 = r31 * r25;
    r87 = fmaf(r83, r27, r87);
    r52 = r31 * r36;
    r87 = fmaf(r53, r52, r87);
    r87 = fmaf(r11, r87, r13 * r47);
    r47 = r48 * r32;
    r47 = fmaf(r37, r14, r83 * r47);
    r47 = r47 + r70;
    r87 = fmaf(r12, r47, r87);
    r57 = r57 * r41;
    r57 = r57 * r62;
    r57 = r57 * r87;
    r47 = r1 * r41;
    r52 = r87 * r7;
    r27 = r48 * r41;
    r68 = r54 + r68;
    r54 = r48 * r25;
    r54 = r54 * r37;
    r30 = r6 * r31;
    r68 = fmaf(r83, r30, r68);
    r68 = r68 + r54;
    r56 = r6 * r56;
    r56 = r56 * r61;
    r72 = r56 + r72;
    r72 = fmaf(r11, r72, r12 * r68);
    r14 = fmaf(r53, r14, r55);
    r14 = r14 + r88;
    r72 = fmaf(r13, r14, r72);
    r27 = r27 * r72;
    r27 = fmaf(r75, r27, r60 * r52);
    r54 = r58 + r54;
    r54 = r54 + r79;
    r79 = r32 * r31;
    r58 = r31 * r36;
    r58 = fmaf(r37, r58, r83 * r79);
    r58 = r58 + r70;
    r58 = fmaf(r13, r58, r11 * r54);
    r63 = r56 + r63;
    r58 = fmaf(r12, r63, r58);
    r63 = r48 * r58;
    r27 = fmaf(r74, r63, r27);
    r27 = fmaf(r87, r64, r27);
    r47 = r47 * r27;
    r47 = fmaf(r34, r47, r75 * r57);
    r47 = fmaf(r72, r28, r47);
    r72 = fmaf(r58, r28, r87 * r45);
    r57 = r1 * r35;
    r57 = r57 * r27;
    r72 = fmaf(r34, r57, r72);
    r57 = r1 * r41;
    r27 = r48 * r71;
    r27 = fmaf(r74, r27, r44 * r64);
    r63 = r44 * r7;
    r27 = fmaf(r60, r63, r27);
    r56 = r48 * r50;
    r56 = r56 * r41;
    r27 = fmaf(r75, r56, r27);
    r57 = r57 * r27;
    r56 = r0 * r24;
    r56 = r56 * r44;
    r56 = r56 * r41;
    r56 = r56 * r62;
    r56 = fmaf(r75, r56, r34 * r57);
    r56 = fmaf(r50, r28, r56);
    r57 = r1 * r35;
    r57 = r57 * r27;
    r57 = fmaf(r71, r28, r34 * r57);
    r57 = fmaf(r44, r45, r57);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r47, r72,
        r56, r57);
    r27 = r1 * r41;
    r63 = r48 * r51;
    r63 = fmaf(r74, r63, r42 * r64);
    r54 = r42 * r7;
    r63 = fmaf(r60, r54, r63);
    r70 = r48 * r46;
    r70 = r70 * r41;
    r63 = fmaf(r75, r70, r63);
    r27 = r27 * r63;
    r27 = fmaf(r34, r27, r46 * r28);
    r70 = r0 * r24;
    r70 = r70 * r42;
    r70 = r70 * r41;
    r70 = r70 * r62;
    r27 = fmaf(r75, r70, r27);
    r70 = fmaf(r51, r28, r42 * r45);
    r54 = r1 * r35;
    r54 = r54 * r63;
    r70 = fmaf(r34, r54, r70);
    r54 = r0 * r24;
    r54 = r54 * r49;
    r54 = r54 * r41;
    r54 = r54 * r62;
    r54 = fmaf(r75, r54, r43 * r28);
    r62 = r1 * r41;
    r63 = r48 * r73;
    r64 = fmaf(r49, r64, r74 * r63);
    r63 = r48 * r43;
    r63 = r63 * r41;
    r64 = fmaf(r75, r63, r64);
    r75 = r49 * r7;
    r64 = fmaf(r60, r75, r64);
    r62 = r62 * r64;
    r54 = fmaf(r34, r62, r54);
    r45 = fmaf(r49, r45, r73 * r28);
    r62 = r1 * r35;
    r62 = r62 * r64;
    r45 = fmaf(r34, r62, r45);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r27, r70,
        r54, r45);
    r62 = r24 * r33;
    r34 = fmaf(r4, r24, r2);
    r34 = fmaf(r41, r28, r34);
    r64 = r24 * r80;
    r75 = fmaf(r5, r24, r3);
    r75 = fmaf(r35, r28, r75);
    r64 = fmaf(r75, r64, r34 * r62);
    r62 = r24 * r86;
    r28 = r24 * r66;
    r28 = fmaf(r34, r28, r75 * r62);
    r62 = r24 * r72;
    r63 = r24 * r47;
    r63 = fmaf(r34, r63, r75 * r62);
    r62 = r24 * r56;
    r60 = r24 * r57;
    r60 = fmaf(r75, r60, r34 * r62);
    WriteSum4<float, float>((float *)inout_shared, r64, r28, r63, r60);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = r24 * r27;
    r63 = r24 * r70;
    r63 = fmaf(r75, r63, r34 * r60);
    r60 = r24 * r45;
    r28 = r24 * r54;
    r28 = fmaf(r34, r28, r75 * r60);
    WriteSum2<float, float>((float *)inout_shared, r63, r28);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r28 = fmaf(r33, r33, r80 * r80);
    r63 = fmaf(r66, r66, r86 * r86);
    r60 = fmaf(r72, r72, r47 * r47);
    r34 = fmaf(r57, r57, r56 * r56);
    WriteSum4<float, float>((float *)inout_shared, r28, r63, r60, r34);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = fmaf(r27, r27, r70 * r70);
    r60 = fmaf(r45, r45, r54 * r54);
    WriteSum2<float, float>((float *)inout_shared, r34, r60);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r33, r66, r80 * r86);
    r34 = fmaf(r33, r47, r80 * r72);
    r63 = fmaf(r33, r56, r80 * r57);
    r28 = fmaf(r33, r27, r80 * r70);
    WriteSum4<float, float>((float *)inout_shared, r60, r34, r63, r28);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r28 = fmaf(r33, r54, r80 * r45);
    r63 = fmaf(r66, r47, r86 * r72);
    r34 = fmaf(r66, r56, r86 * r57);
    r60 = fmaf(r66, r27, r86 * r70);
    WriteSum4<float, float>((float *)inout_shared, r28, r63, r34, r60);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r66, r54, r86 * r45);
    r34 = fmaf(r72, r57, r47 * r56);
    r63 = fmaf(r72, r70, r47 * r27);
    r28 = fmaf(r47, r54, r72 * r45);
    WriteSum4<float, float>((float *)inout_shared, r60, r34, r63, r28);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r28 = fmaf(r56, r27, r57 * r70);
    r63 = fmaf(r57, r45, r56 * r54);
    r34 = fmaf(r27, r54, r70 * r45);
    WriteSum3<float, float>((float *)inout_shared, r28, r63, r34);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r34 = -2.00000000000000000e+00;
    r63 = fmaf(r16, r19, r17 * r22);
    r28 = r15 * r20;
    r60 = -1.00000000000000000e+00;
    r63 = fmaf(r60, r28, r63);
    r63 = fmaf(r18, r21, r63);
    r28 = r63 * r63;
    r28 = r34 * r28;
    r75 = 1.00000000000000000e+00;
    r64 = r17 * r19;
    r64 = fmaf(r60, r64, r16 * r22);
    r64 = fmaf(r18, r20, r64);
    r64 = fmaf(r15, r21, r64);
    r62 = r64 * r64;
    r62 = fmaf(r34, r62, r75);
    r74 = r28 + r62;
    r74 = fmaf(r11, r74, r8);
    r79 = 2.00000000000000000e+00;
    r37 = fmaf(r18, r19, r15 * r22);
    r83 = r16 * r21;
    r37 = fmaf(r60, r83, r37);
    r37 = fmaf(r17, r20, r37);
    r83 = r79 * r37;
    r52 = r64 * r83;
    r14 = fmaf(r16, r20, r15 * r19);
    r14 = fmaf(r17, r21, r14);
    r14 = fmaf(r60, r14, r18 * r22);
    r88 = r34 * r14;
    r53 = fmaf(r63, r88, r52);
    r55 = r79 * r64;
    r68 = r63 * r83;
    r55 = fmaf(r14, r55, r68);
    r61 = r19 * r21;
    r61 = r61 * r79;
    r30 = r20 * r22;
    r76 = fmaf(r79, r30, r61);
    r84 = r21 * r22;
    r82 = r19 * r20;
    r82 = r82 * r79;
    r84 = fmaf(r34, r84, r82);
    r65 = r20 * r20;
    r65 = r65 * r34;
    r59 = r75 + r65;
    r78 = r21 * r21;
    r78 = r34 * r78;
    r59 = r59 + r78;
    r74 = fmaf(r12, r53, r74);
    r74 = fmaf(r13, r55, r74);
    r74 = fmaf(r40, r76, r74);
    r74 = fmaf(r39, r84, r74);
    r74 = fmaf(r38, r59, r74);
    r59 = 9.99999999999999955e-07;
    r68 = fmaf(r64, r88, r68);
    r68 = fmaf(r11, r68, r10);
    r30 = fmaf(r34, r30, r61);
    r65 = r75 + r65;
    r61 = r19 * r19;
    r61 = r34 * r61;
    r65 = r65 + r61;
    r84 = r20 * r21;
    r84 = r84 * r79;
    r76 = r19 * r22;
    r76 = fmaf(r79, r76, r84);
    r55 = r79 * r63;
    r55 = r55 * r64;
    r83 = fmaf(r14, r83, r55);
    r53 = r37 * r37;
    r53 = r53 * r34;
    r62 = r53 + r62;
    r68 = fmaf(r38, r30, r68);
    r68 = fmaf(r40, r65, r68);
    r68 = fmaf(r39, r76, r68);
    r68 = fmaf(r12, r83, r68);
    r68 = fmaf(r13, r62, r68);
    r62 = copysign(1.0, r68);
    r62 = fmaf(r59, r62, r68);
    r59 = r62 * r62;
    r59 = 1.0 / r59;
    r68 = r74 * r74;
    r83 = r79 * r63;
    r83 = fmaf(r14, r83, r52);
    r83 = fmaf(r11, r83, r9);
    r52 = r21 * r22;
    r52 = fmaf(r79, r52, r82);
    r78 = r75 + r78;
    r78 = r78 + r61;
    r61 = r19 * r22;
    r61 = fmaf(r34, r61, r84);
    r88 = fmaf(r37, r88, r55);
    r28 = r75 + r28;
    r28 = r28 + r53;
    r83 = fmaf(r38, r52, r83);
    r83 = fmaf(r39, r78, r83);
    r83 = fmaf(r40, r61, r83);
    r83 = fmaf(r13, r88, r83);
    r83 = fmaf(r12, r28, r83);
    r28 = r83 * r83;
    r88 = fmaf(r59, r28, r59 * r68);
    r61 = fmaf(r1, r88, r75);
    r62 = 1.0 / r62;
    r78 = r61 * r62;
    r52 = r74 * r78;
    r53 = r83 * r78;
    r37 = r74 * r62;
    r55 = r0 * r88;
    r37 = r37 * r55;
    r84 = r83 * r62;
    r84 = r84 * r55;
    WriteIdx4<1024, float, float, float4>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r52, r53,
        r37, r84);
    r34 = fmaf(r4, r60, r2);
    r82 = r0 * r74;
    r34 = fmaf(r78, r82, r34);
    r34 = r60 * r34;
    r82 = fmaf(r5, r60, r3);
    r14 = r0 * r83;
    r82 = fmaf(r78, r14, r82);
    r14 = r60 * r82;
    r76 = r74 * r34;
    r65 = r60 * r83;
    r65 = r65 * r82;
    r65 = fmaf(r78, r65, r78 * r76);
    r78 = r62 * r55;
    r30 = r60 * r83;
    r30 = r30 * r82;
    r30 = r30 * r62;
    r30 = fmaf(r55, r30, r76 * r78);
    WriteSum4<float, float>((float *)inout_shared, r65, r30, r34, r14);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r14 = r61 * r61;
    r14 = r14 * r59;
    r14 = fmaf(r28, r14, r68 * r14);
    r88 = r0 * r88;
    r59 = r59 * r55;
    r88 = r88 * r59;
    r88 = fmaf(r68, r88, r28 * r88);
    WriteSum4<float, float>((float *)inout_shared, r14, r88, r75, r75);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = r61 * r68;
    r88 = r61 * r28;
    r88 = fmaf(r59, r88, r59 * r75);
    WriteSum4<float, float>((float *)inout_shared, r88, r52, r53, r37);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = 0.00000000000000000e+00;
    WriteSum2<float, float>((float *)inout_shared, r84, r37);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r37 = -2.00000000000000000e+00;
    r84 = fmaf(r16, r19, r17 * r22);
    r53 = r15 * r20;
    r52 = -1.00000000000000000e+00;
    r84 = fmaf(r52, r53, r84);
    r84 = fmaf(r18, r21, r84);
    r53 = r84 * r84;
    r53 = r37 * r53;
    r88 = 1.00000000000000000e+00;
    r75 = r17 * r19;
    r75 = fmaf(r52, r75, r16 * r22);
    r75 = fmaf(r18, r20, r75);
    r75 = fmaf(r15, r21, r75);
    r59 = r75 * r75;
    r59 = fmaf(r37, r59, r88);
    r14 = r53 + r59;
    r8 = fmaf(r11, r14, r8);
    r34 = r84 * r37;
    r30 = fmaf(r16, r20, r15 * r19);
    r30 = fmaf(r17, r21, r30);
    r30 = fmaf(r52, r30, r18 * r22);
    r65 = 2.00000000000000000e+00;
    r78 = fmaf(r18, r19, r15 * r22);
    r76 = r16 * r21;
    r78 = fmaf(r52, r76, r78);
    r78 = fmaf(r17, r20, r78);
    r76 = r65 * r78;
    r82 = r75 * r76;
    r34 = fmaf(r30, r34, r82);
    r81 = r65 * r75;
    r77 = r84 * r76;
    r81 = fmaf(r30, r81, r77);
    r90 = r19 * r21;
    r90 = r90 * r65;
    r91 = r20 * r22;
    r92 = fmaf(r65, r91, r90);
    r93 = r19 * r20;
    r93 = r93 * r65;
    r94 = r21 * r22;
    r94 = fmaf(r37, r94, r93);
    r95 = r20 * r20;
    r95 = r95 * r37;
    r96 = r88 + r95;
    r97 = r21 * r21;
    r97 = r37 * r97;
    r96 = r96 + r97;
    r8 = fmaf(r12, r34, r8);
    r8 = fmaf(r13, r81, r8);
    r8 = fmaf(r40, r92, r8);
    r8 = fmaf(r39, r94, r8);
    r8 = fmaf(r38, r96, r8);
    r96 = r65 * r84;
    r96 = fmaf(r30, r96, r82);
    r82 = r65 * r96;
    r9 = fmaf(r11, r96, r9);
    r94 = r21 * r22;
    r94 = fmaf(r65, r94, r93);
    r97 = r88 + r97;
    r93 = r19 * r19;
    r93 = r37 * r93;
    r97 = r97 + r93;
    r92 = r20 * r21;
    r92 = r92 * r65;
    r98 = r19 * r22;
    r98 = fmaf(r37, r98, r92);
    r99 = r65 * r84;
    r99 = r99 * r75;
    r100 = r78 * r37;
    r100 = fmaf(r30, r100, r99);
    r53 = r88 + r53;
    r101 = r78 * r78;
    r101 = r101 * r37;
    r53 = r53 + r101;
    r9 = fmaf(r38, r94, r9);
    r9 = fmaf(r39, r97, r9);
    r9 = fmaf(r40, r98, r9);
    r9 = fmaf(r13, r100, r9);
    r9 = fmaf(r12, r53, r9);
    r98 = 9.99999999999999955e-07;
    r97 = r37 * r75;
    r97 = fmaf(r30, r97, r77);
    r11 = fmaf(r11, r97, r10);
    r91 = fmaf(r37, r91, r90);
    r95 = r88 + r95;
    r95 = r95 + r93;
    r93 = r19 * r22;
    r93 = fmaf(r65, r93, r92);
    r76 = fmaf(r30, r76, r99);
    r59 = r101 + r59;
    r11 = fmaf(r38, r91, r11);
    r11 = fmaf(r40, r95, r11);
    r11 = fmaf(r39, r93, r11);
    r11 = fmaf(r12, r76, r11);
    r11 = fmaf(r13, r59, r11);
    r13 = copysign(1.0, r11);
    r13 = fmaf(r98, r13, r11);
    r98 = r13 * r13;
    r11 = 1.0 / r98;
    r12 = r9 * r11;
    r93 = r65 * r14;
    r93 = r93 * r8;
    r93 = fmaf(r11, r93, r12 * r82);
    r98 = r13 * r98;
    r98 = 1.0 / r98;
    r98 = r37 * r98;
    r82 = r97 * r98;
    r39 = r8 * r8;
    r93 = fmaf(r39, r82, r93);
    r95 = r9 * r9;
    r95 = r95 * r98;
    r93 = fmaf(r97, r95, r93);
    r93 = r1 * r93;
    r13 = 1.0 / r13;
    r13 = r0 * r13;
    r93 = r93 * r13;
    r82 = r0 * r52;
    r40 = fmaf(r9, r12, r11 * r39);
    r40 = fmaf(r1, r40, r88);
    r82 = r82 * r97;
    r82 = r82 * r8;
    r82 = r82 * r40;
    r82 = fmaf(r11, r82, r8 * r93);
    r88 = r40 * r13;
    r82 = fmaf(r14, r88, r82);
    r91 = r0 * r52;
    r91 = r91 * r40;
    r91 = r91 * r12;
    r38 = fmaf(r96, r88, r97 * r91);
    r38 = fmaf(r9, r93, r38);
    r93 = r1 * r8;
    r101 = r65 * r34;
    r101 = r101 * r8;
    r101 = fmaf(r11, r101, r76 * r95);
    r30 = r65 * r53;
    r101 = fmaf(r12, r30, r101);
    r99 = r76 * r98;
    r101 = fmaf(r39, r99, r101);
    r93 = r93 * r101;
    r93 = fmaf(r13, r93, r34 * r88);
    r99 = r0 * r52;
    r99 = r99 * r76;
    r99 = r99 * r8;
    r99 = r99 * r40;
    r93 = fmaf(r11, r99, r93);
    r99 = fmaf(r76, r91, r53 * r88);
    r30 = r1 * r9;
    r30 = r30 * r101;
    r99 = fmaf(r13, r30, r99);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r82, r38,
        r93, r99);
    r30 = r0 * r52;
    r30 = r30 * r59;
    r30 = r30 * r8;
    r30 = r30 * r40;
    r30 = fmaf(r81, r88, r11 * r30);
    r40 = r1 * r8;
    r101 = r65 * r100;
    r95 = fmaf(r59, r95, r12 * r101);
    r101 = r59 * r98;
    r95 = fmaf(r39, r101, r95);
    r39 = r65 * r81;
    r39 = r39 * r8;
    r95 = fmaf(r11, r39, r95);
    r40 = r40 * r95;
    r30 = fmaf(r13, r40, r30);
    r40 = r1 * r9;
    r40 = r40 * r95;
    r40 = fmaf(r13, r40, r100 * r88);
    r40 = fmaf(r59, r91, r40);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r30, r40);
    r91 = r52 * r82;
    r4 = fmaf(r4, r52, r2);
    r4 = fmaf(r8, r88, r4);
    r2 = r52 * r38;
    r5 = fmaf(r5, r52, r3);
    r5 = fmaf(r9, r88, r5);
    r2 = fmaf(r5, r2, r4 * r91);
    r91 = r52 * r99;
    r88 = r52 * r93;
    r88 = fmaf(r4, r88, r5 * r91);
    r91 = r52 * r30;
    r3 = r52 * r40;
    r3 = fmaf(r5, r3, r4 * r91);
    WriteSum3<float, float>((float *)inout_shared, r2, r88, r3);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = fmaf(r38, r38, r82 * r82);
    r88 = fmaf(r99, r99, r93 * r93);
    r2 = fmaf(r30, r30, r40 * r40);
    WriteSum3<float, float>((float *)inout_shared, r3, r88, r2);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = fmaf(r38, r99, r82 * r93);
    r88 = fmaf(r38, r40, r82 * r30);
    r3 = fmaf(r99, r40, r93 * r30);
    WriteSum3<float, float>((float *)inout_shared, r2, r88, r3);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *point, unsigned int point_num_alloc, SharedIndex *point_indices,
    float *pixel, unsigned int pixel_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, float *out_calib_jac,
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
      cudaFuncSetAttribute(SimpleRadialResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialResJacFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialResJacFirstKernel<<<n_blocks, 1024, 40960>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, calib, calib_num_alloc, calib_indices, point,
      point_num_alloc, point_indices, pixel, pixel_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_calib_jac, out_calib_jac_num_alloc,
      out_calib_njtr, out_calib_njtr_num_alloc, out_calib_precond_diag,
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
        std::string("SimpleRadialResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar