#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeResJacFirstKernel(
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
        r89 = 0, r90 = 0, r91 = 0;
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
    r47 = r0 * r28;
    r44 = 9.99999999999999955e-07;
    r37 = fmaf(r26, r34, r37);
    r37 = fmaf(r11, r37, r10);
    r42 = fmaf(r14, r42, r41);
    r46 = r25 + r46;
    r41 = r19 * r19;
    r41 = r14 * r41;
    r46 = r46 + r41;
    r43 = r20 * r21;
    r43 = r43 * r29;
    r36 = r19 * r22;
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
    r32 = r21 * r22;
    r32 = fmaf(r29, r32, r45);
    r48 = r25 + r48;
    r48 = r48 + r41;
    r41 = r19 * r22;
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
    r6 = 2.00000000000000000e+00;
    r7 = r18 * r20;
    r24 = fmaf(r16, r22, r7);
    r27 = r15 * r21;
    r34 = -1.00000000000000000e+00;
    r41 = r17 * r19;
    r24 = r24 + r27;
    r24 = fmaf(r34, r41, r24);
    r48 = r6 * r24;
    r32 = -5.00000000000000000e-01;
    r49 = r16 * r32;
    r25 = 5.00000000000000000e-01;
    r30 = fmaf(r25, r41, r22 * r49);
    r30 = fmaf(r32, r7, r30);
    r30 = fmaf(r32, r27, r30);
    r48 = r48 * r30;
    r35 = fmaf(r16, r19, r17 * r22);
    r43 = r15 * r20;
    r35 = fmaf(r34, r43, r35);
    r35 = fmaf(r18, r21, r35);
    r43 = r6 * r35;
    r14 = r16 * r19;
    r45 = r15 * r20;
    r45 = fmaf(r32, r45, r25 * r14);
    r14 = r18 * r21;
    r45 = fmaf(r25, r14, r45);
    r33 = r22 * r25;
    r45 = fmaf(r17, r33, r45);
    r43 = fmaf(r45, r43, r48);
    r14 = fmaf(r18, r19, r15 * r22);
    r44 = r16 * r21;
    r14 = fmaf(r34, r44, r14);
    r14 = fmaf(r17, r20, r14);
    r44 = r6 * r14;
    r37 = r15 * r22;
    r31 = r18 * r19;
    r31 = fmaf(r32, r31, r32 * r37);
    r37 = r17 * r20;
    r31 = fmaf(r32, r37, r31);
    r36 = r16 * r21;
    r31 = fmaf(r25, r36, r31);
    r44 = r44 * r31;
    r36 = r15 * r19;
    r37 = r17 * r21;
    r37 = fmaf(r32, r37, r32 * r36);
    r37 = fmaf(r18, r33, r37);
    r37 = fmaf(r20, r49, r37);
    r36 = fmaf(r16, r20, r15 * r19);
    r36 = fmaf(r17, r21, r36);
    r36 = fmaf(r34, r36, r18 * r22);
    r46 = r6 * r36;
    r42 = r37 * r46;
    r50 = r44 + r42;
    r51 = r43 + r50;
    r52 = -2.00000000000000000e+00;
    r53 = r52 * r36;
    r54 = r52 * r24;
    r53 = fmaf(r31, r54, r45 * r53);
    r55 = r6 * r14;
    r56 = r6 * r35;
    r56 = r56 * r37;
    r55 = fmaf(r30, r55, r56);
    r53 = r53 + r55;
    r53 = fmaf(r11, r53, r12 * r51);
    r51 = r24 * r45;
    r57 = -4.00000000000000000e+00;
    r51 = r51 * r57;
    r58 = r14 * r57;
    r59 = r37 * r58;
    r60 = r51 + r59;
    r53 = fmaf(r13, r60, r53);
    r60 = 9.99999999999999955e-07;
    r61 = r6 * r35;
    r61 = r61 * r14;
    r62 = fmaf(r36, r54, r61);
    r62 = fmaf(r11, r62, r10);
    r63 = r19 * r21;
    r63 = r63 * r6;
    r64 = r20 * r22;
    r64 = fmaf(r52, r64, r63);
    r65 = r19 * r19;
    r65 = r65 * r52;
    r66 = 1.00000000000000000e+00;
    r67 = r20 * r20;
    r67 = fmaf(r52, r67, r66);
    r68 = r65 + r67;
    r69 = r20 * r21;
    r69 = r69 * r6;
    r70 = r19 * r22;
    r70 = fmaf(r6, r70, r69);
    r71 = r6 * r35;
    r71 = r71 * r24;
    r72 = fmaf(r14, r46, r71);
    r73 = r24 * r54;
    r74 = r66 + r73;
    r75 = r14 * r14;
    r75 = r75 * r52;
    r74 = r74 + r75;
    r62 = fmaf(r38, r64, r62);
    r62 = fmaf(r40, r68, r62);
    r62 = fmaf(r39, r70, r62);
    r62 = fmaf(r12, r72, r62);
    r62 = fmaf(r13, r74, r62);
    r74 = copysign(1.0, r62);
    r74 = fmaf(r60, r74, r62);
    r60 = r74 * r74;
    r60 = 1.0 / r60;
    r60 = r34 * r60;
    r62 = r53 * r60;
    r73 = r66 + r73;
    r72 = r35 * r35;
    r72 = r72 * r52;
    r73 = r73 + r72;
    r73 = fmaf(r11, r73, r8);
    r76 = r6 * r14;
    r76 = r76 * r24;
    r77 = r35 * r52;
    r77 = fmaf(r36, r77, r76);
    r61 = fmaf(r24, r46, r61);
    r78 = r20 * r22;
    r78 = fmaf(r6, r78, r63);
    r63 = r21 * r22;
    r79 = r19 * r20;
    r79 = r79 * r6;
    r63 = fmaf(r52, r63, r79);
    r80 = r21 * r21;
    r80 = r80 * r52;
    r67 = r80 + r67;
    r73 = fmaf(r12, r77, r73);
    r73 = fmaf(r13, r61, r73);
    r73 = fmaf(r40, r78, r73);
    r73 = fmaf(r39, r63, r73);
    r73 = fmaf(r38, r67, r73);
    r73 = r0 * r73;
    r61 = r6 * r24;
    r61 = fmaf(r45, r46, r31 * r61);
    r61 = r61 + r55;
    r77 = r6 * r24;
    r77 = r77 * r37;
    r81 = r6 * r14;
    r81 = r81 * r45;
    r45 = r77 + r81;
    r82 = r35 * r52;
    r45 = fmaf(r31, r82, r45);
    r83 = r52 * r36;
    r45 = fmaf(r30, r83, r45);
    r45 = fmaf(r12, r45, r13 * r61);
    r61 = r35 * r30;
    r83 = r57 * r61;
    r51 = r51 + r83;
    r45 = fmaf(r11, r51, r45);
    r51 = r0 * r45;
    r74 = 1.0 / r74;
    r51 = fmaf(r74, r51, r73 * r62);
    r62 = r14 * r52;
    r82 = r52 * r36;
    r82 = r82 * r37;
    r62 = fmaf(r31, r62, r82);
    r62 = r62 + r43;
    r83 = r59 + r83;
    r83 = fmaf(r12, r83, r13 * r62);
    r81 = fmaf(r30, r46, r81);
    r62 = r6 * r35;
    r62 = fmaf(r31, r62, r77);
    r81 = r81 + r62;
    r83 = fmaf(r11, r81, r83);
    r81 = r1 * r74;
    r76 = fmaf(r35, r46, r76);
    r76 = fmaf(r11, r76, r9);
    r77 = r21 * r22;
    r77 = fmaf(r6, r77, r79);
    r80 = r66 + r80;
    r80 = r80 + r65;
    r65 = r19 * r22;
    r65 = fmaf(r52, r65, r69);
    r69 = r14 * r52;
    r69 = fmaf(r36, r69, r71);
    r72 = r66 + r72;
    r72 = r72 + r75;
    r76 = fmaf(r38, r77, r76);
    r76 = fmaf(r39, r80, r76);
    r76 = fmaf(r40, r65, r76);
    r76 = fmaf(r13, r69, r76);
    r76 = fmaf(r12, r72, r76);
    r72 = r1 * r76;
    r72 = r72 * r60;
    r83 = fmaf(r53, r72, r83 * r81);
    r42 = r48 + r42;
    r48 = r6 * r35;
    r69 = r17 * r22;
    r75 = r15 * r20;
    r75 = fmaf(r25, r75, r32 * r69);
    r69 = r18 * r21;
    r75 = fmaf(r32, r69, r75);
    r75 = fmaf(r19, r49, r75);
    r48 = r48 * r75;
    r69 = r6 * r14;
    r66 = r18 * r19;
    r71 = r17 * r20;
    r71 = fmaf(r25, r71, r25 * r66);
    r71 = fmaf(r15, r33, r71);
    r71 = fmaf(r21, r49, r71);
    r69 = fmaf(r71, r69, r48);
    r42 = r42 + r69;
    r49 = r24 * r37;
    r49 = r49 * r57;
    r66 = r35 * r57;
    r66 = r66 * r71;
    r79 = r49 + r66;
    r79 = fmaf(r11, r79, r13 * r42);
    r42 = r52 * r36;
    r42 = fmaf(r52, r61, r71 * r42);
    r59 = r6 * r14;
    r59 = r59 * r37;
    r43 = r6 * r24;
    r43 = fmaf(r75, r43, r59);
    r42 = r42 + r43;
    r79 = fmaf(r12, r42, r79);
    r42 = r0 * r79;
    r84 = fmaf(r30, r54, r82);
    r84 = r84 + r69;
    r69 = r6 * r24;
    r69 = r69 * r71;
    r85 = fmaf(r75, r46, r69);
    r85 = r85 + r55;
    r85 = fmaf(r12, r85, r11 * r84);
    r84 = r75 * r58;
    r49 = r49 + r84;
    r85 = fmaf(r13, r49, r85);
    r49 = r85 * r60;
    r49 = fmaf(r73, r49, r74 * r42);
    r69 = r56 + r69;
    r56 = r14 * r52;
    r69 = fmaf(r30, r56, r69);
    r30 = r52 * r36;
    r69 = fmaf(r75, r30, r69);
    r71 = fmaf(r71, r46, r6 * r61);
    r71 = r71 + r43;
    r71 = fmaf(r11, r71, r13 * r69);
    r84 = r66 + r84;
    r71 = fmaf(r12, r84, r71);
    r71 = fmaf(r71, r81, r85 * r72);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r51, r83,
        r49, r71);
    r84 = r24 * r31;
    r84 = r84 * r57;
    r41 = fmaf(r32, r41, r16 * r33);
    r41 = fmaf(r25, r7, r41);
    r41 = fmaf(r25, r27, r41);
    r58 = r41 * r58;
    r27 = r84 + r58;
    r25 = r6 * r35;
    r25 = r25 * r41;
    r59 = r59 + r25;
    r7 = r52 * r36;
    r59 = fmaf(r31, r7, r59);
    r59 = fmaf(r75, r54, r59);
    r59 = fmaf(r11, r59, r13 * r27);
    r27 = r6 * r14;
    r27 = fmaf(r41, r46, r75 * r27);
    r27 = r27 + r62;
    r59 = fmaf(r12, r27, r59);
    r27 = r59 * r60;
    r82 = r44 + r82;
    r44 = r6 * r24;
    r44 = r44 * r41;
    r54 = r35 * r52;
    r82 = fmaf(r75, r54, r82);
    r82 = r82 + r44;
    r37 = r35 * r37;
    r37 = r37 * r57;
    r84 = r84 + r37;
    r84 = fmaf(r11, r84, r12 * r82);
    r46 = fmaf(r31, r46, r25);
    r46 = r46 + r43;
    r84 = fmaf(r13, r46, r84);
    r46 = r0 * r84;
    r46 = fmaf(r74, r46, r73 * r27);
    r44 = r48 + r44;
    r44 = r44 + r50;
    r50 = r14 * r52;
    r48 = r52 * r36;
    r48 = fmaf(r41, r48, r75 * r50);
    r48 = r48 + r62;
    r48 = fmaf(r13, r48, r11 * r44);
    r58 = r37 + r58;
    r48 = fmaf(r12, r58, r48);
    r48 = fmaf(r48, r81, r59 * r72);
    r58 = r0 * r67;
    r37 = r64 * r60;
    r37 = fmaf(r73, r37, r74 * r58);
    r77 = fmaf(r64, r72, r77 * r81);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r46, r48,
        r37, r77);
    r58 = r0 * r63;
    r44 = r70 * r60;
    r44 = fmaf(r73, r44, r74 * r58);
    r80 = fmaf(r70, r72, r80 * r81);
    r58 = r0 * r78;
    r62 = r68 * r60;
    r62 = fmaf(r73, r62, r74 * r58);
    r65 = fmaf(r65, r81, r68 * r72);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r44, r80,
        r62, r65);
    r72 = r34 * r83;
    r58 = fmaf(r5, r34, r3);
    r58 = fmaf(r76, r81, r58);
    r81 = r34 * r51;
    r76 = fmaf(r4, r34, r2);
    r76 = fmaf(r74, r73, r76);
    r81 = fmaf(r76, r81, r58 * r72);
    r72 = r34 * r71;
    r73 = r34 * r49;
    r73 = fmaf(r76, r73, r58 * r72);
    r72 = r34 * r46;
    r74 = r34 * r48;
    r74 = fmaf(r58, r74, r76 * r72);
    r72 = r34 * r37;
    r50 = r34 * r77;
    r50 = fmaf(r58, r50, r76 * r72);
    WriteSum4<float, float>((float *)inout_shared, r81, r73, r74, r50);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = r34 * r80;
    r74 = r34 * r44;
    r74 = fmaf(r76, r74, r58 * r50);
    r50 = r34 * r62;
    r73 = r34 * r65;
    r73 = fmaf(r58, r73, r76 * r50);
    WriteSum2<float, float>((float *)inout_shared, r74, r73);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r73 = fmaf(r51, r51, r83 * r83);
    r74 = fmaf(r49, r49, r71 * r71);
    r50 = fmaf(r46, r46, r48 * r48);
    r58 = fmaf(r37, r37, r77 * r77);
    WriteSum4<float, float>((float *)inout_shared, r73, r74, r50, r58);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r44, r44, r80 * r80);
    r50 = fmaf(r65, r65, r62 * r62);
    WriteSum2<float, float>((float *)inout_shared, r58, r50);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = fmaf(r83, r71, r51 * r49);
    r58 = fmaf(r51, r46, r83 * r48);
    r74 = fmaf(r83, r77, r51 * r37);
    r73 = fmaf(r51, r44, r83 * r80);
    WriteSum4<float, float>((float *)inout_shared, r50, r58, r74, r73);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r73 = fmaf(r83, r65, r51 * r62);
    r74 = fmaf(r71, r48, r49 * r46);
    r58 = fmaf(r49, r37, r71 * r77);
    r50 = fmaf(r49, r44, r71 * r80);
    WriteSum4<float, float>((float *)inout_shared, r73, r74, r58, r50);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r50 = fmaf(r49, r62, r71 * r65);
    r58 = fmaf(r48, r77, r46 * r37);
    r74 = fmaf(r48, r80, r46 * r44);
    r73 = fmaf(r46, r62, r48 * r65);
    WriteSum4<float, float>((float *)inout_shared, r50, r58, r74, r73);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r73 = fmaf(r77, r80, r37 * r44);
    r74 = fmaf(r77, r65, r37 * r62);
    r58 = fmaf(r44, r62, r80 * r65);
    WriteSum3<float, float>((float *)inout_shared, r73, r74, r58);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = 9.99999999999999955e-07;
    r74 = fmaf(r16, r19, r17 * r22);
    r73 = r15 * r20;
    r50 = -1.00000000000000000e+00;
    r74 = fmaf(r50, r73, r74);
    r74 = fmaf(r18, r21, r74);
    r73 = 2.00000000000000000e+00;
    r76 = fmaf(r18, r19, r15 * r22);
    r81 = r16 * r21;
    r76 = fmaf(r50, r81, r76);
    r76 = fmaf(r17, r20, r76);
    r81 = r73 * r76;
    r72 = r74 * r81;
    r41 = r17 * r19;
    r41 = fmaf(r50, r41, r16 * r22);
    r41 = fmaf(r18, r20, r41);
    r41 = fmaf(r15, r21, r41);
    r75 = -2.00000000000000000e+00;
    r27 = fmaf(r16, r20, r15 * r19);
    r27 = fmaf(r17, r21, r27);
    r27 = fmaf(r50, r27, r18 * r22);
    r43 = r75 * r27;
    r31 = fmaf(r41, r43, r72);
    r31 = fmaf(r11, r31, r10);
    r25 = r19 * r21;
    r25 = r25 * r73;
    r82 = r20 * r22;
    r57 = fmaf(r75, r82, r25);
    r54 = 1.00000000000000000e+00;
    r7 = r20 * r20;
    r7 = r7 * r75;
    r32 = r54 + r7;
    r33 = r19 * r19;
    r33 = r75 * r33;
    r32 = r32 + r33;
    r66 = r20 * r21;
    r66 = r66 * r73;
    r69 = r19 * r22;
    r69 = fmaf(r73, r69, r66);
    r61 = r73 * r74;
    r61 = r61 * r41;
    r30 = fmaf(r27, r81, r61);
    r56 = r76 * r76;
    r56 = r56 * r75;
    r42 = r41 * r41;
    r42 = fmaf(r75, r42, r54);
    r55 = r56 + r42;
    r31 = fmaf(r38, r57, r31);
    r31 = fmaf(r40, r32, r31);
    r31 = fmaf(r39, r69, r31);
    r31 = fmaf(r12, r30, r31);
    r31 = fmaf(r13, r55, r31);
    r55 = copysign(1.0, r31);
    r55 = fmaf(r58, r55, r31);
    r58 = 1.0 / r55;
    r31 = r74 * r74;
    r31 = r75 * r31;
    r42 = r31 + r42;
    r42 = fmaf(r11, r42, r8);
    r81 = r41 * r81;
    r30 = fmaf(r74, r43, r81);
    r69 = r73 * r41;
    r69 = fmaf(r27, r69, r72);
    r82 = fmaf(r73, r82, r25);
    r25 = r21 * r22;
    r72 = r19 * r20;
    r72 = r72 * r73;
    r25 = fmaf(r75, r25, r72);
    r7 = r54 + r7;
    r32 = r21 * r21;
    r32 = r75 * r32;
    r7 = r7 + r32;
    r42 = fmaf(r12, r30, r42);
    r42 = fmaf(r13, r69, r42);
    r42 = fmaf(r40, r82, r42);
    r42 = fmaf(r39, r25, r42);
    r42 = fmaf(r38, r7, r42);
    r7 = r58 * r42;
    r25 = r73 * r74;
    r25 = fmaf(r27, r25, r81);
    r25 = fmaf(r11, r25, r9);
    r81 = r21 * r22;
    r81 = fmaf(r73, r81, r72);
    r32 = r54 + r32;
    r32 = r32 + r33;
    r33 = r19 * r22;
    r33 = fmaf(r75, r33, r66);
    r43 = fmaf(r76, r43, r61);
    r31 = r54 + r31;
    r31 = r31 + r56;
    r25 = fmaf(r38, r81, r25);
    r25 = fmaf(r39, r32, r25);
    r25 = fmaf(r40, r33, r25);
    r25 = fmaf(r13, r43, r25);
    r25 = fmaf(r12, r31, r25);
    r31 = r25 * r58;
    WriteIdx2<1024, float, float, float2>(
        out_calib_jac, 0 * out_calib_jac_num_alloc, global_thread_idx, r7, r31);
    r43 = fmaf(r4, r50, r2);
    r43 = fmaf(r0, r7, r43);
    r43 = r50 * r43;
    r33 = fmaf(r5, r50, r3);
    r32 = r1 * r25;
    r33 = fmaf(r58, r32, r33);
    r32 = r50 * r33;
    r81 = r7 * r43;
    r50 = r50 * r25;
    r50 = r50 * r33;
    r50 = r50 * r58;
    WriteSum4<float, float>((float *)inout_shared, r81, r50, r43, r32);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r42 = r42 * r42;
    r55 = r55 * r55;
    r55 = 1.0 / r55;
    r42 = r42 * r55;
    r32 = r25 * r25;
    r32 = r55 * r32;
    WriteSum4<float, float>((float *)inout_shared, r42, r32, r54, r54);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = 0.00000000000000000e+00;
    WriteSum4<float, float>((float *)inout_shared, r54, r7, r54, r54);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r31, r54);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = fmaf(r18, r19, r15 * r22);
    r31 = r16 * r21;
    r7 = -1.00000000000000000e+00;
    r54 = fmaf(r7, r31, r54);
    r54 = fmaf(r17, r20, r54);
    r31 = 2.00000000000000000e+00;
    r32 = fmaf(r16, r19, r17 * r22);
    r42 = r15 * r20;
    r32 = fmaf(r7, r42, r32);
    r32 = fmaf(r18, r21, r32);
    r42 = r31 * r32;
    r55 = r54 * r42;
    r43 = r17 * r19;
    r43 = fmaf(r7, r43, r16 * r22);
    r43 = fmaf(r18, r20, r43);
    r43 = fmaf(r15, r21, r43);
    r50 = -2.00000000000000000e+00;
    r81 = fmaf(r16, r20, r15 * r19);
    r81 = fmaf(r17, r21, r81);
    r81 = fmaf(r7, r81, r18 * r22);
    r58 = r50 * r81;
    r33 = fmaf(r43, r58, r55);
    r56 = 9.99999999999999955e-07;
    r10 = fmaf(r11, r33, r10);
    r76 = r19 * r21;
    r76 = r76 * r31;
    r61 = r20 * r22;
    r66 = fmaf(r50, r61, r76);
    r75 = r19 * r19;
    r75 = r50 * r75;
    r72 = 1.00000000000000000e+00;
    r27 = r20 * r20;
    r27 = fmaf(r50, r27, r72);
    r82 = r75 + r27;
    r69 = r20 * r21;
    r69 = r69 * r31;
    r30 = r19 * r22;
    r30 = fmaf(r31, r30, r69);
    r57 = r31 * r54;
    r86 = r43 * r42;
    r57 = fmaf(r81, r57, r86);
    r87 = r43 * r43;
    r87 = r50 * r87;
    r88 = r72 + r87;
    r89 = r54 * r54;
    r89 = r50 * r89;
    r88 = r88 + r89;
    r10 = fmaf(r38, r66, r10);
    r10 = fmaf(r40, r82, r10);
    r10 = fmaf(r39, r30, r10);
    r10 = fmaf(r12, r57, r10);
    r10 = fmaf(r13, r88, r10);
    r30 = copysign(1.0, r10);
    r30 = fmaf(r56, r30, r10);
    r56 = r30 * r30;
    r56 = 1.0 / r56;
    r56 = r7 * r56;
    r10 = r33 * r56;
    r87 = r72 + r87;
    r82 = r32 * r32;
    r82 = r82 * r50;
    r87 = r87 + r82;
    r8 = fmaf(r11, r87, r8);
    r66 = r31 * r54;
    r66 = r66 * r43;
    r32 = fmaf(r32, r58, r66);
    r90 = r31 * r43;
    r90 = fmaf(r81, r90, r55);
    r61 = fmaf(r31, r61, r76);
    r76 = r21 * r22;
    r55 = r19 * r20;
    r55 = r55 * r31;
    r76 = fmaf(r50, r76, r55);
    r91 = r21 * r21;
    r91 = r50 * r91;
    r27 = r91 + r27;
    r8 = fmaf(r12, r32, r8);
    r8 = fmaf(r13, r90, r8);
    r8 = fmaf(r40, r61, r8);
    r8 = fmaf(r39, r76, r8);
    r8 = fmaf(r38, r27, r8);
    r8 = r0 * r8;
    r27 = r0 * r87;
    r30 = 1.0 / r30;
    r27 = fmaf(r30, r27, r8 * r10);
    r10 = r1 * r30;
    r42 = fmaf(r81, r42, r66);
    r11 = fmaf(r11, r42, r9);
    r9 = r21 * r22;
    r9 = fmaf(r31, r9, r55);
    r91 = r72 + r91;
    r91 = r91 + r75;
    r75 = r19 * r22;
    r75 = fmaf(r50, r75, r69);
    r58 = fmaf(r54, r58, r86);
    r82 = r72 + r82;
    r82 = r82 + r89;
    r11 = fmaf(r38, r9, r11);
    r11 = fmaf(r39, r91, r11);
    r11 = fmaf(r40, r75, r11);
    r11 = fmaf(r13, r58, r11);
    r11 = fmaf(r12, r82, r11);
    r12 = r1 * r11;
    r12 = r12 * r56;
    r42 = fmaf(r33, r12, r42 * r10);
    r13 = r57 * r56;
    r75 = r0 * r32;
    r75 = fmaf(r30, r75, r8 * r13);
    r82 = fmaf(r57, r12, r82 * r10);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r27, r42,
        r75, r82);
    r13 = r0 * r90;
    r40 = r88 * r56;
    r40 = fmaf(r8, r40, r30 * r13);
    r12 = fmaf(r88, r12, r58 * r10);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r40, r12);
    r58 = r7 * r42;
    r5 = fmaf(r5, r7, r3);
    r5 = fmaf(r11, r10, r5);
    r10 = r7 * r27;
    r4 = fmaf(r4, r7, r2);
    r4 = fmaf(r30, r8, r4);
    r10 = fmaf(r4, r10, r5 * r58);
    r58 = r7 * r82;
    r8 = r7 * r75;
    r8 = fmaf(r4, r8, r5 * r58);
    r58 = r7 * r12;
    r30 = r7 * r40;
    r30 = fmaf(r4, r30, r5 * r58);
    WriteSum3<float, float>((float *)inout_shared, r10, r8, r30);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r30 = fmaf(r27, r27, r42 * r42);
    r8 = fmaf(r82, r82, r75 * r75);
    r10 = fmaf(r40, r40, r12 * r12);
    WriteSum3<float, float>((float *)inout_shared, r30, r8, r10);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r10 = fmaf(r27, r75, r42 * r82);
    r8 = fmaf(r42, r12, r27 * r40);
    r30 = fmaf(r82, r12, r75 * r40);
    WriteSum3<float, float>((float *)inout_shared, r10, r8, r30);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeResJacFirst(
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
      cudaFuncSetAttribute(PinholeResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeResJacFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholeResJacFirstKernel<<<n_blocks, 1024, 40960>>>(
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
        std::string("PinholeResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar