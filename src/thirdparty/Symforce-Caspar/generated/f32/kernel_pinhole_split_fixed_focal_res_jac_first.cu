#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_split_fixed_focal_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedFocalResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        SharedIndex *principal_point_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal,
        unsigned int focal_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc,
        float *out_principal_point_jac,
        unsigned int out_principal_point_jac_num_alloc,
        float *const out_principal_point_njtr,
        unsigned int out_principal_point_njtr_num_alloc,
        float *const out_principal_point_precond_diag,
        unsigned int out_principal_point_precond_diag_num_alloc,
        float *const out_principal_point_precond_tril,
        unsigned int out_principal_point_precond_tril_num_alloc,
        float *out_point_jac, unsigned int out_point_jac_num_alloc,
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
  constexpr unsigned int pose_indices_shared_offset = 16384;
  constexpr unsigned int principal_point_indices_shared_offset = 24576;
  constexpr unsigned int point_indices_shared_offset = 32768;

  SharedIndex *const pose_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_indices_shared_offset);
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  SharedIndex *const principal_point_indices_loc =
      reinterpret_cast<SharedIndex *>(inout_shared +
                                      principal_point_indices_shared_offset);
  principal_point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? principal_point_indices[global_thread_idx]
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
        r89 = 0, r90 = 0, r91 = 0, r92 = 0;
  LoadShared<2, float, float>(principal_point, 0 * principal_point_num_alloc,
                              principal_point_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       principal_point_indices_loc[threadIdx.x].target, r0, r1);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r5 = fmaf(r2, r4, r0);
    ReadIdx2<1024, float, float, float2>(focal, 0 * focal_num_alloc,
                                         global_thread_idx, r6, r7);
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
    r23 = fmaf(r4, r24, r23);
    r23 = fmaf(r18, r21, r23);
    r24 = r23 * r23;
    r24 = r14 * r24;
    r25 = 1.00000000000000000e+00;
    r26 = r17 * r19;
    r26 = fmaf(r4, r26, r16 * r22);
    r26 = fmaf(r18, r20, r26);
    r26 = fmaf(r15, r21, r26);
    r27 = r26 * r26;
    r27 = fmaf(r14, r27, r25);
    r28 = r24 + r27;
    r28 = fmaf(r11, r28, r8);
    r29 = 2.00000000000000000e+00;
    r30 = fmaf(r18, r19, r15 * r22);
    r31 = r16 * r21;
    r30 = fmaf(r4, r31, r30);
    r30 = fmaf(r17, r20, r30);
    r31 = r29 * r30;
    r32 = r26 * r31;
    r33 = fmaf(r16, r20, r15 * r19);
    r33 = fmaf(r17, r21, r33);
    r33 = fmaf(r4, r33, r18 * r22);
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
    r47 = r6 * r28;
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
    r5 = fmaf(r27, r47, r5);
    r4 = fmaf(r3, r4, r1);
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
    r24 = r7 * r47;
    r4 = fmaf(r27, r24, r4);
    WriteIdx2<1024, float, float, float2>(out_res, 0 * out_res_num_alloc,
                                          global_thread_idx, r5, r4);
    r5 = fmaf(r5, r5, r4 * r4);
  };
  SumStore<float>(out_rTr_local, (float *)inout_shared, 0,
                  global_thread_idx < problem_size, r5);
  if (global_thread_idx < problem_size) {
    r5 = 2.00000000000000000e+00;
    r4 = r17 * r19;
    r24 = -1.00000000000000000e+00;
    r4 = fmaf(r24, r4, r16 * r22);
    r4 = fmaf(r18, r20, r4);
    r4 = fmaf(r15, r21, r4);
    r27 = r18 * r19;
    r34 = -5.00000000000000000e-01;
    r41 = r16 * r21;
    r48 = 5.00000000000000000e-01;
    r41 = fmaf(r48, r41, r34 * r27);
    r27 = r15 * r22;
    r32 = r17 * r20;
    r41 = fmaf(r34, r27, r41);
    r41 = fmaf(r34, r32, r41);
    r49 = r4 * r41;
    r25 = fmaf(r16, r20, r15 * r19);
    r25 = fmaf(r17, r21, r25);
    r25 = fmaf(r24, r25, r18 * r22);
    r30 = r5 * r25;
    r35 = r17 * r22;
    r43 = r16 * r19;
    r43 = fmaf(r48, r43, r48 * r35);
    r35 = r15 * r20;
    r43 = fmaf(r34, r35, r43);
    r14 = r18 * r48;
    r43 = fmaf(r21, r14, r43);
    r35 = fmaf(r43, r30, r5 * r49);
    r45 = fmaf(r18, r19, r27);
    r33 = r16 * r21;
    r45 = fmaf(r24, r33, r45);
    r45 = r45 + r32;
    r33 = r5 * r45;
    r44 = r17 * r19;
    r37 = r18 * r20;
    r37 = fmaf(r34, r37, r48 * r44);
    r44 = r15 * r21;
    r37 = fmaf(r34, r44, r37);
    r31 = r16 * r34;
    r37 = fmaf(r22, r31, r37);
    r44 = fmaf(r16, r19, r17 * r22);
    r36 = r15 * r20;
    r44 = fmaf(r24, r36, r44);
    r44 = fmaf(r18, r21, r44);
    r36 = r5 * r44;
    r46 = r15 * r19;
    r42 = r17 * r21;
    r42 = fmaf(r34, r42, r34 * r46);
    r42 = fmaf(r22, r14, r42);
    r42 = fmaf(r20, r31, r42);
    r36 = r36 * r42;
    r33 = fmaf(r37, r33, r36);
    r35 = r35 + r33;
    r46 = r5 * r4;
    r46 = r46 * r42;
    r50 = r5 * r45;
    r50 = r50 * r43;
    r51 = r46 + r50;
    r52 = -2.00000000000000000e+00;
    r53 = r52 * r25;
    r51 = fmaf(r37, r53, r51);
    r54 = r44 * r52;
    r51 = fmaf(r41, r54, r51);
    r51 = fmaf(r12, r51, r13 * r35);
    r35 = r44 * r37;
    r53 = -4.00000000000000000e+00;
    r35 = r35 * r53;
    r55 = r4 * r43;
    r55 = r55 * r53;
    r56 = r35 + r55;
    r51 = fmaf(r11, r56, r51);
    r56 = 9.99999999999999955e-07;
    r57 = r5 * r44;
    r57 = r57 * r45;
    r58 = r52 * r4;
    r58 = fmaf(r25, r58, r57);
    r58 = fmaf(r11, r58, r10);
    r59 = r19 * r21;
    r59 = r59 * r5;
    r60 = r20 * r22;
    r60 = fmaf(r52, r60, r59);
    r61 = r20 * r20;
    r61 = r61 * r52;
    r62 = 1.00000000000000000e+00;
    r63 = r19 * r19;
    r63 = fmaf(r52, r63, r62);
    r64 = r61 + r63;
    r65 = r20 * r21;
    r65 = r65 * r5;
    r66 = r19 * r22;
    r66 = fmaf(r5, r66, r65);
    r67 = r5 * r44;
    r67 = r67 * r4;
    r68 = fmaf(r45, r30, r67);
    r69 = r52 * r4;
    r69 = r69 * r4;
    r70 = r62 + r69;
    r71 = r45 * r45;
    r71 = r71 * r52;
    r70 = r70 + r71;
    r58 = fmaf(r38, r60, r58);
    r58 = fmaf(r40, r64, r58);
    r58 = fmaf(r39, r66, r58);
    r58 = fmaf(r12, r68, r58);
    r58 = fmaf(r13, r70, r58);
    r70 = copysign(1.0, r58);
    r70 = fmaf(r56, r70, r58);
    r56 = 1.0 / r70;
    r58 = r6 * r56;
    r68 = r5 * r4;
    r68 = r68 * r37;
    r72 = r5 * r44;
    r72 = fmaf(r43, r72, r68);
    r73 = r5 * r45;
    r73 = r73 * r41;
    r74 = r42 * r30;
    r75 = r73 + r74;
    r76 = r72 + r75;
    r77 = r52 * r25;
    r77 = fmaf(r52, r49, r43 * r77);
    r77 = r77 + r33;
    r77 = fmaf(r11, r77, r12 * r76);
    r76 = r45 * r53;
    r43 = r42 * r76;
    r55 = r55 + r43;
    r77 = fmaf(r13, r55, r77);
    r69 = r62 + r69;
    r55 = r44 * r54;
    r69 = r69 + r55;
    r69 = fmaf(r11, r69, r8);
    r78 = r5 * r45;
    r78 = r78 * r4;
    r79 = fmaf(r25, r54, r78);
    r57 = fmaf(r4, r30, r57);
    r80 = r20 * r22;
    r80 = fmaf(r5, r80, r59);
    r59 = r21 * r22;
    r81 = r19 * r20;
    r81 = r81 * r5;
    r59 = fmaf(r52, r59, r81);
    r61 = r62 + r61;
    r82 = r21 * r21;
    r82 = r52 * r82;
    r61 = r61 + r82;
    r69 = fmaf(r12, r79, r69);
    r69 = fmaf(r13, r57, r69);
    r69 = fmaf(r40, r80, r69);
    r69 = fmaf(r39, r59, r69);
    r69 = fmaf(r38, r61, r69);
    r57 = r6 * r69;
    r70 = r70 * r70;
    r70 = 1.0 / r70;
    r70 = r24 * r70;
    r57 = r57 * r70;
    r51 = fmaf(r77, r57, r51 * r58);
    r79 = r77 * r70;
    r78 = fmaf(r44, r30, r78);
    r78 = fmaf(r11, r78, r9);
    r83 = r21 * r22;
    r83 = fmaf(r5, r83, r81);
    r63 = r82 + r63;
    r82 = r19 * r22;
    r82 = fmaf(r52, r82, r65);
    r65 = r45 * r52;
    r65 = fmaf(r25, r65, r67);
    r71 = r62 + r71;
    r71 = r71 + r55;
    r78 = fmaf(r38, r83, r78);
    r78 = fmaf(r39, r63, r78);
    r78 = fmaf(r40, r82, r78);
    r78 = fmaf(r13, r65, r78);
    r78 = fmaf(r12, r71, r78);
    r78 = r7 * r78;
    r71 = r45 * r52;
    r65 = r52 * r25;
    r65 = r65 * r42;
    r71 = fmaf(r41, r71, r65);
    r71 = r71 + r72;
    r43 = r35 + r43;
    r43 = fmaf(r12, r43, r13 * r71);
    r50 = fmaf(r37, r30, r50);
    r71 = r5 * r44;
    r71 = fmaf(r41, r71, r46);
    r50 = r50 + r71;
    r43 = fmaf(r11, r50, r43);
    r50 = r7 * r43;
    r50 = fmaf(r56, r50, r78 * r79);
    r79 = r52 * r4;
    r79 = fmaf(r37, r79, r65);
    r46 = r5 * r44;
    r35 = r17 * r22;
    r72 = r15 * r20;
    r72 = fmaf(r48, r72, r34 * r35);
    r35 = r18 * r21;
    r72 = fmaf(r34, r35, r72);
    r72 = fmaf(r19, r31, r72);
    r46 = r46 * r72;
    r35 = r5 * r45;
    r27 = fmaf(r19, r14, r48 * r27);
    r27 = fmaf(r48, r32, r27);
    r27 = fmaf(r21, r31, r27);
    r35 = fmaf(r27, r35, r46);
    r79 = r79 + r35;
    r31 = r5 * r4;
    r31 = r31 * r27;
    r32 = fmaf(r72, r30, r31);
    r32 = r32 + r33;
    r32 = fmaf(r12, r32, r11 * r79);
    r79 = r4 * r42;
    r79 = r79 * r53;
    r33 = r72 * r76;
    r55 = r79 + r33;
    r32 = fmaf(r13, r55, r32);
    r74 = r68 + r74;
    r74 = r74 + r35;
    r35 = r44 * r53;
    r35 = r35 * r27;
    r79 = r79 + r35;
    r79 = fmaf(r11, r79, r13 * r74);
    r74 = r52 * r25;
    r74 = fmaf(r37, r54, r27 * r74);
    r68 = r5 * r45;
    r68 = r68 * r42;
    r55 = r5 * r4;
    r55 = fmaf(r72, r55, r68);
    r74 = r74 + r55;
    r79 = fmaf(r12, r74, r79);
    r79 = fmaf(r79, r58, r32 * r57);
    r74 = r32 * r70;
    r31 = r36 + r31;
    r36 = r45 * r52;
    r31 = fmaf(r37, r36, r31);
    r62 = r52 * r25;
    r31 = fmaf(r72, r62, r31);
    r62 = r5 * r44;
    r27 = fmaf(r27, r30, r37 * r62);
    r27 = r27 + r55;
    r27 = fmaf(r11, r27, r13 * r31);
    r33 = r35 + r33;
    r27 = fmaf(r12, r33, r27);
    r33 = r7 * r27;
    r33 = fmaf(r56, r33, r78 * r74);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r51, r50,
        r79, r33);
    r74 = r16 * r22;
    r35 = r17 * r19;
    r35 = fmaf(r34, r35, r48 * r74);
    r74 = r15 * r21;
    r35 = fmaf(r48, r74, r35);
    r35 = fmaf(r20, r14, r35);
    r76 = r35 * r76;
    r49 = r53 * r49;
    r14 = r76 + r49;
    r74 = r5 * r44;
    r74 = r74 * r35;
    r68 = r68 + r74;
    r48 = r52 * r4;
    r68 = fmaf(r72, r48, r68);
    r34 = r52 * r25;
    r68 = fmaf(r41, r34, r68);
    r68 = fmaf(r11, r68, r13 * r14);
    r14 = r5 * r45;
    r14 = fmaf(r35, r30, r72 * r14);
    r14 = r14 + r71;
    r68 = fmaf(r12, r14, r68);
    r65 = r73 + r65;
    r73 = r5 * r4;
    r73 = r73 * r35;
    r65 = r65 + r73;
    r65 = fmaf(r72, r54, r65);
    r42 = r44 * r42;
    r42 = r42 * r53;
    r49 = r42 + r49;
    r49 = fmaf(r11, r49, r12 * r65);
    r30 = fmaf(r41, r30, r74);
    r30 = r30 + r55;
    r49 = fmaf(r13, r30, r49);
    r49 = fmaf(r49, r58, r68 * r57);
    r73 = r46 + r73;
    r73 = r73 + r75;
    r75 = r45 * r52;
    r46 = r52 * r25;
    r46 = fmaf(r35, r46, r72 * r75);
    r46 = r46 + r71;
    r46 = fmaf(r13, r46, r11 * r73);
    r76 = r42 + r76;
    r46 = fmaf(r12, r76, r46);
    r76 = r7 * r46;
    r42 = r68 * r70;
    r42 = fmaf(r78, r42, r56 * r76);
    r61 = fmaf(r60, r57, r61 * r58);
    r76 = r7 * r83;
    r73 = r60 * r70;
    r73 = fmaf(r78, r73, r56 * r76);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r49, r42,
        r61, r73);
    r59 = fmaf(r59, r58, r66 * r57);
    r76 = r66 * r70;
    r71 = r7 * r63;
    r71 = fmaf(r56, r71, r78 * r76);
    r57 = fmaf(r64, r57, r80 * r58);
    r80 = r7 * r82;
    r76 = r64 * r70;
    r76 = fmaf(r78, r76, r56 * r80);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r59, r71,
        r57, r76);
    r80 = r24 * r50;
    r75 = fmaf(r3, r24, r1);
    r75 = fmaf(r56, r78, r75);
    r78 = r24 * r51;
    r56 = fmaf(r2, r24, r0);
    r56 = fmaf(r69, r58, r56);
    r78 = fmaf(r56, r78, r75 * r80);
    r80 = r24 * r79;
    r58 = r24 * r33;
    r58 = fmaf(r75, r58, r56 * r80);
    r80 = r24 * r49;
    r69 = r24 * r42;
    r69 = fmaf(r75, r69, r56 * r80);
    r80 = r24 * r61;
    r35 = r24 * r73;
    r35 = fmaf(r75, r35, r56 * r80);
    WriteSum4<float, float>((float *)inout_shared, r78, r58, r69, r35);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r24 * r59;
    r69 = r24 * r71;
    r69 = fmaf(r75, r69, r56 * r35);
    r35 = r24 * r76;
    r58 = r24 * r57;
    r58 = fmaf(r56, r58, r75 * r35);
    WriteSum2<float, float>((float *)inout_shared, r69, r58);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r51, r51, r50 * r50);
    r69 = fmaf(r33, r33, r79 * r79);
    r35 = fmaf(r42, r42, r49 * r49);
    r56 = fmaf(r73, r73, r61 * r61);
    WriteSum4<float, float>((float *)inout_shared, r58, r69, r35, r56);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r56 = fmaf(r71, r71, r59 * r59);
    r35 = fmaf(r57, r57, r76 * r76);
    WriteSum2<float, float>((float *)inout_shared, r56, r35);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = fmaf(r51, r79, r50 * r33);
    r56 = fmaf(r51, r49, r50 * r42);
    r69 = fmaf(r50, r73, r51 * r61);
    r58 = fmaf(r51, r59, r50 * r71);
    WriteSum4<float, float>((float *)inout_shared, r35, r56, r69, r58);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r50, r76, r51 * r57);
    r69 = fmaf(r79, r49, r33 * r42);
    r56 = fmaf(r33, r73, r79 * r61);
    r35 = fmaf(r79, r59, r33 * r71);
    WriteSum4<float, float>((float *)inout_shared, r58, r69, r56, r35);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = fmaf(r33, r76, r79 * r57);
    r56 = fmaf(r49, r61, r42 * r73);
    r69 = fmaf(r42, r71, r49 * r59);
    r58 = fmaf(r49, r57, r42 * r76);
    WriteSum4<float, float>((float *)inout_shared, r35, r56, r69, r58);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r58 = fmaf(r61, r59, r73 * r71);
    r69 = fmaf(r61, r57, r73 * r76);
    r56 = fmaf(r71, r76, r59 * r57);
    WriteSum3<float, float>((float *)inout_shared, r58, r69, r56);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r56 = -1.00000000000000000e+00;
    r69 = fmaf(r2, r56, r0);
    r58 = -2.00000000000000000e+00;
    r35 = fmaf(r16, r19, r17 * r22);
    r75 = r15 * r20;
    r35 = fmaf(r56, r75, r35);
    r35 = fmaf(r18, r21, r35);
    r75 = r35 * r35;
    r75 = r58 * r75;
    r78 = 1.00000000000000000e+00;
    r80 = r17 * r19;
    r80 = fmaf(r56, r80, r16 * r22);
    r80 = fmaf(r18, r20, r80);
    r80 = fmaf(r15, r21, r80);
    r72 = r80 * r80;
    r72 = fmaf(r58, r72, r78);
    r30 = r75 + r72;
    r30 = fmaf(r11, r30, r8);
    r55 = 2.00000000000000000e+00;
    r41 = fmaf(r18, r19, r15 * r22);
    r74 = r16 * r21;
    r41 = fmaf(r56, r74, r41);
    r41 = fmaf(r17, r20, r41);
    r74 = r55 * r41;
    r65 = r80 * r74;
    r53 = fmaf(r16, r20, r15 * r19);
    r53 = fmaf(r17, r21, r53);
    r53 = fmaf(r56, r53, r18 * r22);
    r54 = r58 * r53;
    r14 = fmaf(r35, r54, r65);
    r34 = r55 * r80;
    r48 = r35 * r74;
    r34 = fmaf(r53, r34, r48);
    r31 = r19 * r21;
    r31 = r31 * r55;
    r62 = r20 * r22;
    r37 = fmaf(r55, r62, r31);
    r36 = r21 * r22;
    r67 = r19 * r20;
    r67 = r67 * r55;
    r36 = fmaf(r58, r36, r67);
    r81 = r20 * r20;
    r81 = r81 * r58;
    r84 = r78 + r81;
    r85 = r21 * r21;
    r85 = r58 * r85;
    r84 = r84 + r85;
    r30 = fmaf(r12, r14, r30);
    r30 = fmaf(r13, r34, r30);
    r30 = fmaf(r40, r37, r30);
    r30 = fmaf(r39, r36, r30);
    r30 = fmaf(r38, r84, r30);
    r84 = r6 * r30;
    r36 = 9.99999999999999955e-07;
    r48 = fmaf(r80, r54, r48);
    r48 = fmaf(r11, r48, r10);
    r62 = fmaf(r58, r62, r31);
    r81 = r78 + r81;
    r31 = r19 * r19;
    r31 = r58 * r31;
    r81 = r81 + r31;
    r37 = r20 * r21;
    r37 = r37 * r55;
    r34 = r19 * r22;
    r34 = fmaf(r55, r34, r37);
    r14 = r55 * r35;
    r14 = r14 * r80;
    r74 = fmaf(r53, r74, r14);
    r86 = r41 * r41;
    r86 = r86 * r58;
    r72 = r86 + r72;
    r48 = fmaf(r38, r62, r48);
    r48 = fmaf(r40, r81, r48);
    r48 = fmaf(r39, r34, r48);
    r48 = fmaf(r12, r74, r48);
    r48 = fmaf(r13, r72, r48);
    r72 = copysign(1.0, r48);
    r72 = fmaf(r36, r72, r48);
    r72 = 1.0 / r72;
    r69 = fmaf(r72, r84, r69);
    r69 = r56 * r69;
    r84 = fmaf(r3, r56, r1);
    r36 = r55 * r35;
    r36 = fmaf(r53, r36, r65);
    r36 = fmaf(r11, r36, r9);
    r65 = r21 * r22;
    r65 = fmaf(r55, r65, r67);
    r85 = r78 + r85;
    r85 = r85 + r31;
    r31 = r19 * r22;
    r31 = fmaf(r58, r31, r37);
    r54 = fmaf(r41, r54, r14);
    r75 = r78 + r75;
    r75 = r75 + r86;
    r36 = fmaf(r38, r65, r36);
    r36 = fmaf(r39, r85, r36);
    r36 = fmaf(r40, r31, r36);
    r36 = fmaf(r13, r54, r36);
    r36 = fmaf(r12, r75, r36);
    r75 = r7 * r36;
    r84 = fmaf(r72, r75, r84);
    r84 = r56 * r84;
    WriteSum2<float, float>((float *)inout_shared, r69, r84);
  };
  FlushSumShared<2, float>(out_principal_point_njtr,
                           0 * out_principal_point_njtr_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r78, r78);
  };
  FlushSumShared<2, float>(out_principal_point_precond_diag,
                           0 * out_principal_point_precond_diag_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r78 = fmaf(r18, r19, r15 * r22);
    r84 = r16 * r21;
    r69 = -1.00000000000000000e+00;
    r78 = fmaf(r69, r84, r78);
    r78 = fmaf(r17, r20, r78);
    r84 = 2.00000000000000000e+00;
    r56 = fmaf(r16, r19, r17 * r22);
    r75 = r15 * r20;
    r56 = fmaf(r69, r75, r56);
    r56 = fmaf(r18, r21, r56);
    r75 = r84 * r56;
    r72 = r78 * r75;
    r54 = r17 * r19;
    r54 = fmaf(r69, r54, r16 * r22);
    r54 = fmaf(r18, r20, r54);
    r54 = fmaf(r15, r21, r54);
    r31 = -2.00000000000000000e+00;
    r85 = fmaf(r16, r20, r15 * r19);
    r85 = fmaf(r17, r21, r85);
    r85 = fmaf(r69, r85, r18 * r22);
    r65 = r31 * r85;
    r86 = fmaf(r54, r65, r72);
    r41 = 9.99999999999999955e-07;
    r10 = fmaf(r11, r86, r10);
    r14 = r19 * r21;
    r14 = r14 * r84;
    r37 = r20 * r22;
    r58 = fmaf(r31, r37, r14);
    r67 = r19 * r19;
    r67 = r31 * r67;
    r53 = 1.00000000000000000e+00;
    r48 = r20 * r20;
    r48 = fmaf(r31, r48, r53);
    r74 = r67 + r48;
    r34 = r20 * r21;
    r34 = r34 * r84;
    r81 = r19 * r22;
    r81 = fmaf(r84, r81, r34);
    r62 = r84 * r78;
    r87 = r54 * r75;
    r62 = fmaf(r85, r62, r87);
    r88 = r54 * r54;
    r88 = r31 * r88;
    r89 = r53 + r88;
    r90 = r78 * r78;
    r90 = r31 * r90;
    r89 = r89 + r90;
    r10 = fmaf(r38, r58, r10);
    r10 = fmaf(r40, r74, r10);
    r10 = fmaf(r39, r81, r10);
    r10 = fmaf(r12, r62, r10);
    r10 = fmaf(r13, r89, r10);
    r81 = copysign(1.0, r10);
    r81 = fmaf(r41, r81, r10);
    r41 = r81 * r81;
    r41 = 1.0 / r41;
    r41 = r69 * r41;
    r10 = r86 * r41;
    r88 = r53 + r88;
    r74 = r56 * r56;
    r74 = r74 * r31;
    r88 = r88 + r74;
    r8 = fmaf(r11, r88, r8);
    r58 = r84 * r78;
    r58 = r58 * r54;
    r56 = fmaf(r56, r65, r58);
    r91 = r84 * r54;
    r91 = fmaf(r85, r91, r72);
    r37 = fmaf(r84, r37, r14);
    r14 = r21 * r22;
    r72 = r19 * r20;
    r72 = r72 * r84;
    r14 = fmaf(r31, r14, r72);
    r92 = r21 * r21;
    r92 = r31 * r92;
    r48 = r92 + r48;
    r8 = fmaf(r12, r56, r8);
    r8 = fmaf(r13, r91, r8);
    r8 = fmaf(r40, r37, r8);
    r8 = fmaf(r39, r14, r8);
    r8 = fmaf(r38, r48, r8);
    r8 = r6 * r8;
    r48 = r6 * r88;
    r81 = 1.0 / r81;
    r48 = fmaf(r81, r48, r8 * r10);
    r10 = r7 * r81;
    r75 = fmaf(r85, r75, r58);
    r11 = fmaf(r11, r75, r9);
    r9 = r21 * r22;
    r9 = fmaf(r84, r9, r72);
    r92 = r53 + r92;
    r92 = r92 + r67;
    r67 = r19 * r22;
    r67 = fmaf(r31, r67, r34);
    r65 = fmaf(r78, r65, r87);
    r74 = r53 + r74;
    r74 = r74 + r90;
    r11 = fmaf(r38, r9, r11);
    r11 = fmaf(r39, r92, r11);
    r11 = fmaf(r40, r67, r11);
    r11 = fmaf(r13, r65, r11);
    r11 = fmaf(r12, r74, r11);
    r12 = r7 * r11;
    r12 = r12 * r41;
    r75 = fmaf(r86, r12, r75 * r10);
    r13 = r62 * r41;
    r67 = r6 * r56;
    r67 = fmaf(r81, r67, r8 * r13);
    r74 = fmaf(r62, r12, r74 * r10);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r48, r75,
        r67, r74);
    r13 = r6 * r91;
    r40 = r89 * r41;
    r40 = fmaf(r8, r40, r81 * r13);
    r12 = fmaf(r89, r12, r65 * r10);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r40, r12);
    r65 = r69 * r48;
    r2 = fmaf(r2, r69, r0);
    r2 = fmaf(r81, r8, r2);
    r8 = r69 * r75;
    r3 = fmaf(r3, r69, r1);
    r3 = fmaf(r11, r10, r3);
    r8 = fmaf(r3, r8, r2 * r65);
    r65 = r69 * r74;
    r10 = r69 * r67;
    r10 = fmaf(r2, r10, r3 * r65);
    r65 = r69 * r12;
    r11 = r69 * r40;
    r11 = fmaf(r2, r11, r3 * r65);
    WriteSum3<float, float>((float *)inout_shared, r8, r10, r11);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r11 = fmaf(r75, r75, r48 * r48);
    r10 = fmaf(r74, r74, r67 * r67);
    r8 = fmaf(r12, r12, r40 * r40);
    WriteSum3<float, float>((float *)inout_shared, r11, r10, r8);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r8 = fmaf(r48, r67, r75 * r74);
    r10 = fmaf(r75, r12, r48 * r40);
    r11 = fmaf(r67, r40, r74 * r12);
    WriteSum3<float, float>((float *)inout_shared, r8, r10, r11);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeSplitFixedFocalResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    SharedIndex *principal_point_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal, unsigned int focal_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *out_pose_jac, unsigned int out_pose_jac_num_alloc,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc,
    float *out_principal_point_jac,
    unsigned int out_principal_point_jac_num_alloc,
    float *const out_principal_point_njtr,
    unsigned int out_principal_point_njtr_num_alloc,
    float *const out_principal_point_precond_diag,
    unsigned int out_principal_point_precond_diag_num_alloc,
    float *const out_principal_point_precond_tril,
    unsigned int out_principal_point_precond_tril_num_alloc,
    float *out_point_jac, unsigned int out_point_jac_num_alloc,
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
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeSplitFixedFocalResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedFocalResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedFocalResJacFirstKernel<<<n_blocks, 1024, 40960>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, principal_point, principal_point_num_alloc,
      principal_point_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, focal, focal_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_pose_jac, out_pose_jac_num_alloc, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, out_principal_point_jac,
      out_principal_point_jac_num_alloc, out_principal_point_njtr,
      out_principal_point_njtr_num_alloc, out_principal_point_precond_diag,
      out_principal_point_precond_diag_num_alloc,
      out_principal_point_precond_tril,
      out_principal_point_precond_tril_num_alloc, out_point_jac,
      out_point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
      out_point_precond_diag, out_point_precond_diag_num_alloc,
      out_point_precond_tril, out_point_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedFocalResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar