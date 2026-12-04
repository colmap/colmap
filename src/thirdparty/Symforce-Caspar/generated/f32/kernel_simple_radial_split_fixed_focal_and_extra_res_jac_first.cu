#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_focal_and_extra_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedFocalAndExtraResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        SharedIndex *principal_point_indices, float *point,
        unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
        unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *out_res,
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
  };
  LoadShared<4, float, float>(pose, 0 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared4<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r13, r14, r15,
                       r16);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx4<1024, float, float, float4>(sensor_from_rig,
                                         0 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r17, r18, r19, r20);
    r21 = fmaf(r14, r17, r15 * r20);
    r22 = r13 * r18;
    r21 = fmaf(r4, r22, r21);
    r21 = fmaf(r16, r19, r21);
    r22 = r21 * r21;
    r22 = r12 * r22;
    r23 = 1.00000000000000000e+00;
    r24 = r15 * r17;
    r24 = fmaf(r4, r24, r14 * r20);
    r24 = fmaf(r16, r18, r24);
    r24 = fmaf(r13, r19, r24);
    r25 = r24 * r24;
    r25 = fmaf(r12, r25, r23);
    r26 = r22 + r25;
    r26 = fmaf(r9, r26, r6);
    r27 = 2.00000000000000000e+00;
    r28 = fmaf(r16, r17, r13 * r20);
    r29 = r14 * r19;
    r28 = fmaf(r4, r29, r28);
    r28 = fmaf(r15, r18, r28);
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
  };
  LoadShared<3, float, float>(pose, 4 * pose_num_alloc, pose_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared3<float>((float *)inout_shared,
                       pose_indices_loc[threadIdx.x].target, r36, r37, r38);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r39 = r17 * r19;
    r39 = r39 * r27;
    r40 = r18 * r20;
    r41 = fmaf(r27, r40, r39);
    r42 = r19 * r20;
    r43 = r17 * r18;
    r43 = r43 * r27;
    r42 = fmaf(r12, r42, r43);
    r44 = r18 * r18;
    r44 = r44 * r12;
    r45 = r23 + r44;
    r46 = r19 * r19;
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
    r39 = r17 * r17;
    r39 = r12 * r39;
    r44 = r44 + r39;
    r34 = r18 * r19;
    r34 = r34 * r27;
    r33 = r17 * r20;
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
    r30 = r19 * r20;
    r30 = fmaf(r27, r30, r43);
    r46 = r23 + r46;
    r46 = r46 + r39;
    r39 = r17 * r20;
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
    r4 = 2.00000000000000000e+00;
    r5 = r15 * r17;
    r22 = -1.00000000000000000e+00;
    r5 = fmaf(r22, r5, r14 * r20);
    r5 = fmaf(r16, r18, r5);
    r5 = fmaf(r13, r19, r5);
    r29 = r13 * r20;
    r26 = -5.00000000000000000e-01;
    r25 = r16 * r17;
    r25 = fmaf(r26, r25, r26 * r29);
    r29 = r15 * r18;
    r25 = fmaf(r26, r29, r25);
    r23 = r14 * r19;
    r41 = 5.00000000000000000e-01;
    r25 = fmaf(r41, r23, r25);
    r23 = r5 * r25;
    r29 = fmaf(r14, r18, r13 * r17);
    r29 = fmaf(r15, r19, r29);
    r29 = fmaf(r22, r29, r16 * r20);
    r35 = r4 * r29;
    r32 = r14 * r17;
    r39 = r15 * r20;
    r32 = fmaf(r41, r39, r41 * r32);
    r46 = r13 * r18;
    r30 = r16 * r41;
    r32 = fmaf(r26, r46, r32);
    r32 = fmaf(r19, r30, r32);
    r48 = fmaf(r32, r35, r4 * r23);
    r28 = fmaf(r16, r17, r13 * r20);
    r47 = r14 * r19;
    r28 = fmaf(r22, r47, r28);
    r28 = fmaf(r15, r18, r28);
    r47 = r4 * r28;
    r34 = r15 * r17;
    r12 = r16 * r18;
    r12 = fmaf(r26, r12, r41 * r34);
    r34 = r13 * r19;
    r12 = fmaf(r26, r34, r12);
    r43 = r14 * r26;
    r12 = fmaf(r20, r43, r12);
    r34 = fmaf(r14, r17, r39);
    r34 = fmaf(r16, r19, r34);
    r34 = fmaf(r22, r46, r34);
    r31 = r4 * r34;
    r33 = r13 * r17;
    r44 = r15 * r19;
    r44 = fmaf(r26, r44, r26 * r33);
    r44 = fmaf(r20, r30, r44);
    r44 = fmaf(r18, r43, r44);
    r31 = r31 * r44;
    r47 = fmaf(r12, r47, r31);
    r48 = r48 + r47;
    r33 = r4 * r5;
    r33 = r33 * r44;
    r40 = r4 * r28;
    r40 = r40 * r32;
    r49 = r33 + r40;
    r50 = -2.00000000000000000e+00;
    r51 = r34 * r50;
    r49 = fmaf(r25, r51, r49);
    r52 = r50 * r29;
    r49 = fmaf(r12, r52, r49);
    r49 = fmaf(r10, r49, r11 * r48);
    r48 = r5 * r32;
    r52 = -4.00000000000000000e+00;
    r48 = r48 * r52;
    r51 = r34 * r12;
    r53 = r52 * r51;
    r54 = r48 + r53;
    r49 = fmaf(r9, r54, r49);
    r54 = 9.99999999999999955e-07;
    r55 = r4 * r34;
    r55 = r55 * r28;
    r56 = r50 * r5;
    r56 = fmaf(r29, r56, r55);
    r56 = fmaf(r9, r56, r8);
    r57 = r17 * r19;
    r57 = r57 * r4;
    r58 = r18 * r20;
    r58 = fmaf(r50, r58, r57);
    r59 = r18 * r18;
    r59 = r59 * r50;
    r60 = 1.00000000000000000e+00;
    r61 = r17 * r17;
    r61 = fmaf(r50, r61, r60);
    r62 = r59 + r61;
    r63 = r18 * r19;
    r63 = r63 * r4;
    r64 = r17 * r20;
    r64 = fmaf(r4, r64, r63);
    r65 = r4 * r34;
    r65 = r65 * r5;
    r66 = fmaf(r28, r35, r65);
    r67 = r50 * r5;
    r67 = r67 * r5;
    r68 = r60 + r67;
    r69 = r28 * r28;
    r69 = r69 * r50;
    r68 = r68 + r69;
    r56 = fmaf(r36, r58, r56);
    r56 = fmaf(r38, r62, r56);
    r56 = fmaf(r37, r64, r56);
    r56 = fmaf(r10, r66, r56);
    r56 = fmaf(r11, r68, r56);
    r68 = copysign(1.0, r56);
    r68 = fmaf(r54, r68, r56);
    r54 = 1.0 / r68;
    r67 = r60 + r67;
    r56 = r34 * r34;
    r56 = r56 * r50;
    r67 = r67 + r56;
    r67 = fmaf(r9, r67, r6);
    r66 = r4 * r28;
    r66 = r66 * r5;
    r70 = r34 * r50;
    r70 = fmaf(r29, r70, r66);
    r55 = fmaf(r5, r35, r55);
    r71 = r18 * r20;
    r71 = fmaf(r4, r71, r57);
    r57 = r19 * r20;
    r72 = r17 * r18;
    r72 = r72 * r4;
    r57 = fmaf(r50, r57, r72);
    r59 = r60 + r59;
    r73 = r19 * r19;
    r73 = r50 * r73;
    r59 = r59 + r73;
    r67 = fmaf(r10, r70, r67);
    r67 = fmaf(r11, r55, r67);
    r67 = fmaf(r38, r71, r67);
    r67 = fmaf(r37, r57, r67);
    r67 = fmaf(r36, r59, r67);
    r55 = r68 * r68;
    r70 = 1.0 / r55;
    r74 = r67 * r70;
    r66 = fmaf(r34, r35, r66);
    r66 = fmaf(r9, r66, r7);
    r75 = r19 * r20;
    r75 = fmaf(r4, r75, r72);
    r61 = r73 + r61;
    r73 = r17 * r20;
    r73 = fmaf(r50, r73, r63);
    r63 = r28 * r50;
    r63 = fmaf(r29, r63, r65);
    r69 = r60 + r69;
    r69 = r69 + r56;
    r66 = fmaf(r36, r75, r66);
    r66 = fmaf(r37, r61, r66);
    r66 = fmaf(r38, r73, r66);
    r66 = fmaf(r11, r63, r66);
    r66 = fmaf(r10, r69, r66);
    r69 = r66 * r66;
    r63 = fmaf(r70, r69, r67 * r74);
    r63 = fmaf(r42, r63, r60);
    r63 = r45 * r63;
    r60 = r54 * r63;
    r56 = r4 * r5;
    r56 = r56 * r12;
    r65 = r4 * r34;
    r65 = fmaf(r32, r65, r56);
    r72 = r4 * r28;
    r72 = r72 * r25;
    r76 = r44 * r35;
    r77 = r72 + r76;
    r78 = r65 + r77;
    r79 = r50 * r29;
    r79 = fmaf(r50, r23, r32 * r79);
    r79 = r79 + r47;
    r79 = fmaf(r9, r79, r10 * r78);
    r78 = r28 * r52;
    r32 = r44 * r78;
    r48 = r48 + r32;
    r79 = fmaf(r11, r48, r79);
    r48 = r22 * r63;
    r48 = r48 * r74;
    r80 = fmaf(r79, r48, r49 * r60);
    r81 = r45 * r42;
    r82 = r4 * r66;
    r83 = r28 * r50;
    r84 = r50 * r29;
    r84 = r84 * r44;
    r83 = fmaf(r25, r83, r84);
    r83 = r83 + r65;
    r32 = r53 + r32;
    r32 = fmaf(r10, r32, r11 * r83);
    r40 = fmaf(r12, r35, r40);
    r83 = r4 * r34;
    r83 = fmaf(r25, r83, r33);
    r40 = r40 + r83;
    r32 = fmaf(r9, r40, r32);
    r82 = r82 * r32;
    r40 = r4 * r49;
    r40 = fmaf(r74, r40, r70 * r82);
    r55 = r68 * r55;
    r55 = 1.0 / r55;
    r55 = r50 * r55;
    r68 = r79 * r55;
    r40 = fmaf(r69, r68, r40);
    r82 = r67 * r67;
    r82 = r82 * r55;
    r40 = fmaf(r79, r82, r40);
    r81 = r81 * r40;
    r81 = r81 * r54;
    r80 = fmaf(r67, r81, r80);
    r40 = r22 * r66;
    r40 = r40 * r79;
    r40 = r40 * r70;
    r40 = fmaf(r63, r40, r32 * r60);
    r40 = fmaf(r66, r81, r40);
    r81 = r50 * r5;
    r81 = fmaf(r12, r81, r84);
    r32 = r4 * r34;
    r68 = r16 * r19;
    r39 = fmaf(r26, r39, r26 * r68);
    r39 = fmaf(r17, r43, r39);
    r39 = fmaf(r41, r46, r39);
    r32 = r32 * r39;
    r46 = r4 * r28;
    r68 = r13 * r20;
    r33 = r15 * r18;
    r33 = fmaf(r41, r33, r41 * r68);
    r33 = fmaf(r17, r30, r33);
    r33 = fmaf(r19, r43, r33);
    r46 = fmaf(r33, r46, r32);
    r81 = r81 + r46;
    r43 = r4 * r5;
    r43 = r43 * r33;
    r68 = fmaf(r39, r35, r43);
    r68 = r68 + r47;
    r68 = fmaf(r10, r68, r9 * r81);
    r81 = r5 * r44;
    r81 = r81 * r52;
    r47 = r39 * r78;
    r53 = r81 + r47;
    r68 = fmaf(r11, r53, r68);
    r53 = r45 * r42;
    r76 = r56 + r76;
    r76 = r76 + r46;
    r46 = r34 * r52;
    r46 = r46 * r33;
    r81 = r81 + r46;
    r81 = fmaf(r9, r81, r11 * r76);
    r76 = r50 * r29;
    r76 = fmaf(r50, r51, r33 * r76);
    r56 = r4 * r28;
    r56 = r56 * r44;
    r65 = r4 * r5;
    r65 = fmaf(r39, r65, r56);
    r76 = r76 + r65;
    r81 = fmaf(r10, r76, r81);
    r76 = r4 * r81;
    r76 = fmaf(r68, r82, r74 * r76);
    r85 = r68 * r55;
    r76 = fmaf(r69, r85, r76);
    r86 = r4 * r66;
    r43 = r31 + r43;
    r31 = r28 * r50;
    r43 = fmaf(r12, r31, r43);
    r12 = r50 * r29;
    r43 = fmaf(r39, r12, r43);
    r33 = fmaf(r33, r35, r4 * r51);
    r33 = r33 + r65;
    r33 = fmaf(r9, r33, r11 * r43);
    r47 = r46 + r47;
    r33 = fmaf(r10, r47, r33);
    r86 = r86 * r33;
    r76 = fmaf(r70, r86, r76);
    r53 = r53 * r67;
    r53 = r53 * r76;
    r53 = fmaf(r54, r53, r68 * r48);
    r53 = fmaf(r81, r60, r53);
    r86 = r22 * r66;
    r86 = r86 * r68;
    r86 = r86 * r70;
    r33 = fmaf(r33, r60, r63 * r86);
    r86 = r45 * r42;
    r86 = r86 * r66;
    r86 = r86 * r76;
    r33 = fmaf(r54, r86, r33);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 0 * out_pose_jac_num_alloc, global_thread_idx, r80, r40,
        r53, r33);
    r86 = r45 * r42;
    r76 = r14 * r20;
    r85 = r15 * r17;
    r85 = fmaf(r26, r85, r41 * r76);
    r76 = r13 * r19;
    r85 = fmaf(r41, r76, r85);
    r85 = fmaf(r18, r30, r85);
    r78 = r85 * r78;
    r23 = r52 * r23;
    r30 = r78 + r23;
    r76 = r4 * r34;
    r76 = r76 * r85;
    r56 = r56 + r76;
    r41 = r50 * r5;
    r56 = fmaf(r39, r41, r56);
    r26 = r50 * r29;
    r56 = fmaf(r25, r26, r56);
    r56 = fmaf(r9, r56, r11 * r30);
    r30 = r4 * r28;
    r30 = fmaf(r85, r35, r39 * r30);
    r30 = r30 + r83;
    r56 = fmaf(r10, r30, r56);
    r84 = r72 + r84;
    r72 = r4 * r5;
    r72 = r72 * r85;
    r30 = r34 * r50;
    r84 = fmaf(r39, r30, r84);
    r84 = r84 + r72;
    r44 = r34 * r44;
    r44 = r44 * r52;
    r23 = r44 + r23;
    r23 = fmaf(r9, r23, r10 * r84);
    r35 = fmaf(r25, r35, r76);
    r35 = r35 + r65;
    r23 = fmaf(r11, r35, r23);
    r35 = r4 * r23;
    r35 = fmaf(r74, r35, r56 * r82);
    r65 = r56 * r55;
    r35 = fmaf(r69, r65, r35);
    r25 = r4 * r66;
    r72 = r32 + r72;
    r72 = r72 + r77;
    r77 = r28 * r50;
    r32 = r50 * r29;
    r32 = fmaf(r85, r32, r39 * r77);
    r32 = r32 + r83;
    r32 = fmaf(r11, r32, r9 * r72);
    r78 = r44 + r78;
    r32 = fmaf(r10, r78, r32);
    r25 = r25 * r32;
    r35 = fmaf(r70, r25, r35);
    r86 = r86 * r67;
    r86 = r86 * r35;
    r86 = fmaf(r56, r48, r54 * r86);
    r86 = fmaf(r23, r60, r86);
    r25 = r22 * r66;
    r25 = r25 * r56;
    r25 = r25 * r70;
    r25 = fmaf(r63, r25, r32 * r60);
    r32 = r45 * r42;
    r32 = r32 * r66;
    r32 = r32 * r35;
    r25 = fmaf(r54, r32, r25);
    r32 = fmaf(r58, r48, r59 * r60);
    r35 = r45 * r42;
    r65 = r58 * r55;
    r78 = r4 * r75;
    r78 = r78 * r66;
    r78 = fmaf(r70, r78, r69 * r65);
    r65 = r4 * r59;
    r78 = fmaf(r74, r65, r78);
    r78 = fmaf(r58, r82, r78);
    r35 = r35 * r67;
    r35 = r35 * r78;
    r32 = fmaf(r54, r35, r32);
    r35 = r45 * r42;
    r35 = r35 * r66;
    r35 = r35 * r78;
    r78 = r22 * r58;
    r78 = r78 * r66;
    r78 = r78 * r70;
    r78 = fmaf(r63, r78, r54 * r35);
    r78 = fmaf(r75, r60, r78);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 4 * out_pose_jac_num_alloc, global_thread_idx, r86, r25,
        r32, r78);
    r35 = r45 * r42;
    r65 = r64 * r55;
    r44 = r4 * r61;
    r44 = r44 * r66;
    r44 = fmaf(r70, r44, r69 * r65);
    r65 = r4 * r57;
    r44 = fmaf(r74, r65, r44);
    r44 = fmaf(r64, r82, r44);
    r35 = r35 * r67;
    r35 = r35 * r44;
    r35 = fmaf(r64, r48, r54 * r35);
    r35 = fmaf(r57, r60, r35);
    r65 = r45 * r42;
    r65 = r65 * r66;
    r65 = r65 * r44;
    r65 = fmaf(r61, r60, r54 * r65);
    r44 = r22 * r64;
    r44 = r44 * r66;
    r44 = r44 * r70;
    r65 = fmaf(r63, r44, r65);
    r44 = r45 * r42;
    r72 = r4 * r73;
    r72 = r72 * r66;
    r83 = r62 * r55;
    r83 = fmaf(r69, r83, r70 * r72);
    r72 = r4 * r71;
    r83 = fmaf(r74, r72, r83);
    r83 = fmaf(r62, r82, r83);
    r44 = r44 * r67;
    r44 = r44 * r83;
    r44 = fmaf(r54, r44, r62 * r48);
    r44 = fmaf(r71, r60, r44);
    r48 = r22 * r62;
    r48 = r48 * r66;
    r48 = r48 * r70;
    r48 = fmaf(r63, r48, r73 * r60);
    r63 = r45 * r42;
    r63 = r63 * r66;
    r63 = r63 * r83;
    r48 = fmaf(r54, r63, r48);
    WriteIdx4<1024, float, float, float4>(
        out_pose_jac, 8 * out_pose_jac_num_alloc, global_thread_idx, r35, r65,
        r44, r48);
    r63 = r22 * r40;
    r54 = fmaf(r3, r22, r1);
    r54 = fmaf(r66, r60, r54);
    r83 = r22 * r80;
    r70 = fmaf(r2, r22, r0);
    r70 = fmaf(r67, r60, r70);
    r83 = fmaf(r70, r83, r54 * r63);
    r63 = r22 * r33;
    r60 = r22 * r53;
    r60 = fmaf(r70, r60, r54 * r63);
    r63 = r22 * r86;
    r67 = r22 * r25;
    r67 = fmaf(r54, r67, r70 * r63);
    r63 = r22 * r32;
    r82 = r22 * r78;
    r82 = fmaf(r54, r82, r70 * r63);
    WriteSum4<float, float>((float *)inout_shared, r83, r60, r67, r82);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = r22 * r35;
    r67 = r22 * r65;
    r67 = fmaf(r54, r67, r70 * r82);
    r82 = r22 * r44;
    r60 = r22 * r48;
    r60 = fmaf(r54, r60, r70 * r82);
    WriteSum2<float, float>((float *)inout_shared, r67, r60);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r80, r80, r40 * r40);
    r67 = fmaf(r33, r33, r53 * r53);
    r82 = fmaf(r25, r25, r86 * r86);
    r54 = fmaf(r32, r32, r78 * r78);
    WriteSum4<float, float>((float *)inout_shared, r60, r67, r82, r54);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = fmaf(r65, r65, r35 * r35);
    r82 = fmaf(r48, r48, r44 * r44);
    WriteSum2<float, float>((float *)inout_shared, r54, r82);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r80, r53, r40 * r33);
    r54 = fmaf(r80, r86, r40 * r25);
    r67 = fmaf(r80, r32, r40 * r78);
    r60 = fmaf(r40, r65, r80 * r35);
    WriteSum4<float, float>((float *)inout_shared, r82, r54, r67, r60);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r40, r48, r80 * r44);
    r67 = fmaf(r53, r86, r33 * r25);
    r54 = fmaf(r53, r32, r33 * r78);
    r82 = fmaf(r33, r65, r53 * r35);
    WriteSum4<float, float>((float *)inout_shared, r60, r67, r54, r82);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r82 = fmaf(r53, r44, r33 * r48);
    r54 = fmaf(r25, r78, r86 * r32);
    r67 = fmaf(r25, r65, r86 * r35);
    r60 = fmaf(r25, r48, r86 * r44);
    WriteSum4<float, float>((float *)inout_shared, r82, r54, r67, r60);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r60 = fmaf(r32, r35, r78 * r65);
    r67 = fmaf(r32, r44, r78 * r48);
    r54 = fmaf(r65, r48, r35 * r44);
    WriteSum3<float, float>((float *)inout_shared, r60, r67, r54);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = -1.00000000000000000e+00;
    r67 = fmaf(r2, r54, r0);
    r60 = -2.00000000000000000e+00;
    r82 = fmaf(r14, r17, r15 * r20);
    r70 = r13 * r18;
    r82 = fmaf(r54, r70, r82);
    r82 = fmaf(r16, r19, r82);
    r70 = r82 * r82;
    r70 = r60 * r70;
    r83 = 1.00000000000000000e+00;
    r63 = r15 * r17;
    r63 = fmaf(r54, r63, r14 * r20);
    r63 = fmaf(r16, r18, r63);
    r63 = fmaf(r13, r19, r63);
    r72 = r63 * r63;
    r72 = fmaf(r60, r72, r83);
    r74 = r70 + r72;
    r74 = fmaf(r9, r74, r6);
    r69 = 2.00000000000000000e+00;
    r77 = fmaf(r16, r17, r13 * r20);
    r85 = r14 * r19;
    r77 = fmaf(r54, r85, r77);
    r77 = fmaf(r15, r18, r77);
    r85 = r69 * r77;
    r39 = r63 * r85;
    r76 = fmaf(r14, r18, r13 * r17);
    r76 = fmaf(r15, r19, r76);
    r76 = fmaf(r54, r76, r16 * r20);
    r84 = r60 * r76;
    r52 = fmaf(r82, r84, r39);
    r30 = r69 * r63;
    r26 = r82 * r85;
    r30 = fmaf(r76, r30, r26);
    r41 = r17 * r19;
    r41 = r41 * r69;
    r47 = r18 * r20;
    r46 = fmaf(r69, r47, r41);
    r43 = r19 * r20;
    r51 = r17 * r18;
    r51 = r51 * r69;
    r43 = fmaf(r60, r43, r51);
    r12 = r18 * r18;
    r12 = r12 * r60;
    r31 = r83 + r12;
    r87 = r19 * r19;
    r87 = r60 * r87;
    r31 = r31 + r87;
    r74 = fmaf(r10, r52, r74);
    r74 = fmaf(r11, r30, r74);
    r74 = fmaf(r38, r46, r74);
    r74 = fmaf(r37, r43, r74);
    r74 = fmaf(r36, r31, r74);
    r31 = 9.99999999999999955e-07;
    r26 = fmaf(r63, r84, r26);
    r26 = fmaf(r9, r26, r8);
    r47 = fmaf(r60, r47, r41);
    r12 = r83 + r12;
    r41 = r17 * r17;
    r41 = r60 * r41;
    r12 = r12 + r41;
    r43 = r18 * r19;
    r43 = r43 * r69;
    r46 = r17 * r20;
    r46 = fmaf(r69, r46, r43);
    r30 = r69 * r82;
    r30 = r30 * r63;
    r85 = fmaf(r76, r85, r30);
    r52 = r77 * r77;
    r52 = r52 * r60;
    r72 = r52 + r72;
    r26 = fmaf(r36, r47, r26);
    r26 = fmaf(r38, r12, r26);
    r26 = fmaf(r37, r46, r26);
    r26 = fmaf(r10, r85, r26);
    r26 = fmaf(r11, r72, r26);
    r72 = copysign(1.0, r26);
    r72 = fmaf(r31, r72, r26);
    r31 = r72 * r72;
    r31 = 1.0 / r31;
    r26 = r74 * r74;
    r85 = r69 * r82;
    r85 = fmaf(r76, r85, r39);
    r85 = fmaf(r9, r85, r7);
    r39 = r19 * r20;
    r39 = fmaf(r69, r39, r51);
    r87 = r83 + r87;
    r87 = r87 + r41;
    r41 = r17 * r20;
    r41 = fmaf(r60, r41, r43);
    r84 = fmaf(r77, r84, r30);
    r70 = r83 + r70;
    r70 = r70 + r52;
    r85 = fmaf(r36, r39, r85);
    r85 = fmaf(r37, r87, r85);
    r85 = fmaf(r38, r41, r85);
    r85 = fmaf(r11, r84, r85);
    r85 = fmaf(r10, r70, r85);
    r70 = r85 * r85;
    r70 = fmaf(r31, r70, r31 * r26);
    r70 = fmaf(r42, r70, r83);
    r70 = r45 * r70;
    r72 = 1.0 / r72;
    r70 = r70 * r72;
    r67 = fmaf(r74, r70, r67);
    r67 = r54 * r67;
    r74 = fmaf(r3, r54, r1);
    r74 = fmaf(r85, r70, r74);
    r74 = r54 * r74;
    WriteSum2<float, float>((float *)inout_shared, r67, r74);
  };
  FlushSumShared<2, float>(out_principal_point_njtr,
                           0 * out_principal_point_njtr_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<float, float>((float *)inout_shared, r83, r83);
  };
  FlushSumShared<2, float>(out_principal_point_precond_diag,
                           0 * out_principal_point_precond_diag_num_alloc,
                           principal_point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r83 = -2.00000000000000000e+00;
    r74 = fmaf(r14, r17, r15 * r20);
    r67 = r13 * r18;
    r54 = -1.00000000000000000e+00;
    r74 = fmaf(r54, r67, r74);
    r74 = fmaf(r16, r19, r74);
    r67 = r74 * r74;
    r67 = r83 * r67;
    r70 = 1.00000000000000000e+00;
    r85 = r15 * r17;
    r85 = fmaf(r54, r85, r14 * r20);
    r85 = fmaf(r16, r18, r85);
    r85 = fmaf(r13, r19, r85);
    r72 = r85 * r85;
    r72 = fmaf(r83, r72, r70);
    r31 = r67 + r72;
    r6 = fmaf(r9, r31, r6);
    r26 = r74 * r83;
    r84 = fmaf(r14, r18, r13 * r17);
    r84 = fmaf(r15, r19, r84);
    r84 = fmaf(r54, r84, r16 * r20);
    r41 = 2.00000000000000000e+00;
    r87 = fmaf(r16, r17, r13 * r20);
    r39 = r14 * r19;
    r87 = fmaf(r54, r39, r87);
    r87 = fmaf(r15, r18, r87);
    r39 = r41 * r87;
    r52 = r85 * r39;
    r26 = fmaf(r84, r26, r52);
    r77 = r41 * r85;
    r30 = r74 * r39;
    r77 = fmaf(r84, r77, r30);
    r43 = r17 * r19;
    r43 = r43 * r41;
    r60 = r18 * r20;
    r51 = fmaf(r41, r60, r43);
    r76 = r17 * r18;
    r76 = r76 * r41;
    r46 = r19 * r20;
    r46 = fmaf(r83, r46, r76);
    r12 = r18 * r18;
    r12 = r12 * r83;
    r47 = r70 + r12;
    r88 = r19 * r19;
    r88 = r83 * r88;
    r47 = r47 + r88;
    r6 = fmaf(r10, r26, r6);
    r6 = fmaf(r11, r77, r6);
    r6 = fmaf(r38, r51, r6);
    r6 = fmaf(r37, r46, r6);
    r6 = fmaf(r36, r47, r6);
    r47 = r41 * r74;
    r47 = fmaf(r84, r47, r52);
    r52 = r41 * r47;
    r7 = fmaf(r9, r47, r7);
    r46 = r19 * r20;
    r46 = fmaf(r41, r46, r76);
    r88 = r70 + r88;
    r76 = r17 * r17;
    r76 = r83 * r76;
    r88 = r88 + r76;
    r51 = r18 * r19;
    r51 = r51 * r41;
    r89 = r17 * r20;
    r89 = fmaf(r83, r89, r51);
    r90 = r41 * r74;
    r90 = r90 * r85;
    r91 = r87 * r83;
    r91 = fmaf(r84, r91, r90);
    r67 = r70 + r67;
    r92 = r87 * r87;
    r92 = r92 * r83;
    r67 = r67 + r92;
    r7 = fmaf(r36, r46, r7);
    r7 = fmaf(r37, r88, r7);
    r7 = fmaf(r38, r89, r7);
    r7 = fmaf(r11, r91, r7);
    r7 = fmaf(r10, r67, r7);
    r89 = 9.99999999999999955e-07;
    r88 = r83 * r85;
    r88 = fmaf(r84, r88, r30);
    r9 = fmaf(r9, r88, r8);
    r60 = fmaf(r83, r60, r43);
    r12 = r70 + r12;
    r12 = r12 + r76;
    r76 = r17 * r20;
    r76 = fmaf(r41, r76, r51);
    r39 = fmaf(r84, r39, r90);
    r72 = r92 + r72;
    r9 = fmaf(r36, r60, r9);
    r9 = fmaf(r38, r12, r9);
    r9 = fmaf(r37, r76, r9);
    r9 = fmaf(r10, r39, r9);
    r9 = fmaf(r11, r72, r9);
    r11 = copysign(1.0, r9);
    r11 = fmaf(r89, r11, r9);
    r89 = r11 * r11;
    r9 = 1.0 / r89;
    r10 = r7 * r9;
    r76 = r41 * r31;
    r76 = r76 * r6;
    r76 = fmaf(r9, r76, r10 * r52);
    r89 = r11 * r89;
    r89 = 1.0 / r89;
    r89 = r83 * r89;
    r52 = r88 * r89;
    r37 = r6 * r6;
    r76 = fmaf(r37, r52, r76);
    r12 = r7 * r7;
    r12 = r12 * r89;
    r76 = fmaf(r88, r12, r76);
    r76 = r42 * r76;
    r11 = 1.0 / r11;
    r11 = r45 * r11;
    r76 = r76 * r11;
    r52 = fmaf(r7, r10, r9 * r37);
    r52 = fmaf(r42, r52, r70);
    r70 = r52 * r11;
    r38 = fmaf(r31, r70, r6 * r76);
    r60 = r45 * r54;
    r60 = r60 * r88;
    r60 = r60 * r6;
    r60 = r60 * r52;
    r38 = fmaf(r9, r60, r38);
    r76 = fmaf(r7, r76, r47 * r70);
    r60 = r45 * r54;
    r60 = r60 * r52;
    r60 = r60 * r10;
    r76 = fmaf(r88, r60, r76);
    r36 = r45 * r54;
    r36 = r36 * r39;
    r36 = r36 * r6;
    r36 = r36 * r52;
    r36 = fmaf(r9, r36, r26 * r70);
    r92 = r42 * r6;
    r84 = r41 * r26;
    r84 = r84 * r6;
    r84 = fmaf(r9, r84, r39 * r12);
    r90 = r41 * r67;
    r84 = fmaf(r10, r90, r84);
    r51 = r39 * r89;
    r84 = fmaf(r37, r51, r84);
    r92 = r92 * r84;
    r36 = fmaf(r11, r92, r36);
    r92 = r42 * r7;
    r92 = r92 * r84;
    r92 = fmaf(r11, r92, r39 * r60);
    r92 = fmaf(r67, r70, r92);
    WriteIdx4<1024, float, float, float4>(
        out_point_jac, 0 * out_point_jac_num_alloc, global_thread_idx, r38, r76,
        r36, r92);
    r84 = r45 * r54;
    r84 = r84 * r72;
    r84 = r84 * r6;
    r84 = r84 * r52;
    r84 = fmaf(r77, r70, r9 * r84);
    r52 = r42 * r6;
    r51 = r41 * r91;
    r12 = fmaf(r72, r12, r10 * r51);
    r51 = r72 * r89;
    r12 = fmaf(r37, r51, r12);
    r37 = r41 * r77;
    r37 = r37 * r6;
    r12 = fmaf(r9, r37, r12);
    r52 = r52 * r12;
    r84 = fmaf(r11, r52, r84);
    r52 = r42 * r7;
    r52 = r52 * r12;
    r60 = fmaf(r72, r60, r11 * r52);
    r60 = fmaf(r91, r70, r60);
    WriteIdx2<1024, float, float, float2>(out_point_jac,
                                          4 * out_point_jac_num_alloc,
                                          global_thread_idx, r84, r60);
    r52 = r54 * r76;
    r3 = fmaf(r3, r54, r1);
    r3 = fmaf(r7, r70, r3);
    r1 = r54 * r38;
    r2 = fmaf(r2, r54, r0);
    r2 = fmaf(r6, r70, r2);
    r1 = fmaf(r2, r1, r3 * r52);
    r52 = r54 * r92;
    r70 = r54 * r36;
    r70 = fmaf(r2, r70, r3 * r52);
    r52 = r54 * r84;
    r0 = r54 * r60;
    r0 = fmaf(r3, r0, r2 * r52);
    WriteSum3<float, float>((float *)inout_shared, r1, r70, r0);
  };
  FlushSumShared<3, float>(out_point_njtr, 0 * out_point_njtr_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = fmaf(r38, r38, r76 * r76);
    r70 = fmaf(r92, r92, r36 * r36);
    r1 = fmaf(r84, r84, r60 * r60);
    WriteSum3<float, float>((float *)inout_shared, r0, r70, r1);
  };
  FlushSumShared<3, float>(out_point_precond_diag,
                           0 * out_point_precond_diag_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = fmaf(r76, r92, r38 * r36);
    r70 = fmaf(r38, r84, r76 * r60);
    r0 = fmaf(r36, r84, r92 * r60);
    WriteSum3<float, float>((float *)inout_shared, r1, r70, r0);
  };
  FlushSumShared<3, float>(out_point_precond_tril,
                           0 * out_point_precond_tril_num_alloc,
                           point_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedFocalAndExtraResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    SharedIndex *principal_point_indices, float *point,
    unsigned int point_num_alloc, SharedIndex *point_indices, float *pixel,
    unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr, float *out_pose_jac,
    unsigned int out_pose_jac_num_alloc, float *const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, float *const out_pose_precond_diag,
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
      cudaFuncSetAttribute(SimpleRadialSplitFixedFocalAndExtraResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedFocalAndExtraResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedFocalAndExtraResJacFirstKernel<<<n_blocks, 1024,
                                                         40960>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, principal_point, principal_point_num_alloc,
      principal_point_indices, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, focal_and_extra, focal_and_extra_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_pose_jac, out_pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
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
    throw std::runtime_error(std::string("SimpleRadialSplitFixedFocalAndExtraRe"
                                         "sJacFirstKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

} // namespace caspar