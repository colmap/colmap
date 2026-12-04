#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_focal_and_extra_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
        unsigned int focal_and_extra_num_alloc, float *principal_point,
        unsigned int principal_point_num_alloc, float *point,
        unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
        float *const out_pose_precond_diag,
        unsigned int out_pose_precond_diag_num_alloc,
        float *const out_pose_precond_tril,
        unsigned int out_pose_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int pose_indices_shared_offset = 16384;

  SharedIndex *const pose_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + pose_indices_shared_offset);
  pose_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? pose_indices[global_thread_idx]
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
        r73 = 0, r74 = 0, r75 = 0, r76 = 0, r77 = 0, r78 = 0, r79 = 0;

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
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r9, r10, r11);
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
    r4 = -1.00000000000000000e+00;
    r5 = fmaf(r16, r17, r13 * r20);
    r22 = r14 * r19;
    r5 = fmaf(r4, r22, r5);
    r5 = fmaf(r15, r18, r5);
    r22 = -2.00000000000000000e+00;
    r29 = r5 * r22;
    r26 = r13 * r20;
    r25 = -5.00000000000000000e-01;
    r23 = r16 * r17;
    r23 = fmaf(r25, r23, r25 * r26);
    r26 = r15 * r18;
    r23 = fmaf(r25, r26, r23);
    r41 = r14 * r19;
    r35 = 5.00000000000000000e-01;
    r23 = fmaf(r35, r41, r23);
    r41 = fmaf(r14, r18, r13 * r17);
    r41 = fmaf(r15, r19, r41);
    r41 = fmaf(r4, r41, r16 * r20);
    r26 = r22 * r41;
    r32 = r13 * r17;
    r39 = r15 * r19;
    r39 = fmaf(r25, r39, r25 * r32);
    r32 = r20 * r35;
    r46 = r14 * r25;
    r39 = fmaf(r16, r32, r39);
    r39 = fmaf(r18, r46, r39);
    r26 = r26 * r39;
    r29 = fmaf(r23, r29, r26);
    r30 = 2.00000000000000000e+00;
    r48 = fmaf(r16, r18, r14 * r20);
    r28 = r15 * r17;
    r48 = fmaf(r13, r19, r48);
    r48 = fmaf(r4, r28, r48);
    r47 = r30 * r48;
    r34 = r16 * r18;
    r12 = r13 * r19;
    r12 = fmaf(r25, r12, r25 * r34);
    r12 = fmaf(r20, r46, r12);
    r12 = fmaf(r35, r28, r12);
    r47 = r47 * r12;
    r34 = fmaf(r14, r17, r15 * r20);
    r43 = r16 * r19;
    r31 = r13 * r18;
    r34 = r34 + r43;
    r34 = fmaf(r4, r31, r34);
    r33 = r30 * r34;
    r44 = r14 * r17;
    r44 = fmaf(r15, r32, r35 * r44);
    r44 = fmaf(r25, r31, r44);
    r44 = fmaf(r35, r43, r44);
    r33 = fmaf(r44, r33, r47);
    r29 = r29 + r33;
    r40 = -4.00000000000000000e+00;
    r49 = r5 * r40;
    r50 = r39 * r49;
    r51 = r34 * r12;
    r52 = r40 * r51;
    r53 = r50 + r52;
    r53 = fmaf(r10, r53, r11 * r29);
    r29 = r30 * r5;
    r29 = r29 * r44;
    r54 = r30 * r41;
    r55 = fmaf(r12, r54, r29);
    r56 = r30 * r48;
    r56 = r56 * r39;
    r57 = r30 * r34;
    r57 = fmaf(r23, r57, r56);
    r55 = r55 + r57;
    r53 = fmaf(r9, r55, r53);
    r55 = 9.99999999999999955e-07;
    r58 = r30 * r34;
    r58 = r58 * r5;
    r59 = r22 * r48;
    r59 = fmaf(r41, r59, r58);
    r59 = fmaf(r9, r59, r8);
    r8 = r17 * r19;
    r8 = r8 * r30;
    r60 = r18 * r20;
    r60 = fmaf(r22, r60, r8);
    r61 = r18 * r18;
    r61 = r61 * r22;
    r62 = 1.00000000000000000e+00;
    r63 = r17 * r17;
    r63 = fmaf(r22, r63, r62);
    r64 = r61 + r63;
    r65 = r18 * r19;
    r65 = r65 * r30;
    r66 = r17 * r20;
    r66 = fmaf(r30, r66, r65);
    r67 = r30 * r34;
    r67 = r67 * r48;
    r68 = fmaf(r5, r54, r67);
    r69 = r22 * r48;
    r69 = r69 * r48;
    r70 = r62 + r69;
    r71 = r5 * r5;
    r71 = r71 * r22;
    r70 = r70 + r71;
    r59 = fmaf(r36, r60, r59);
    r59 = fmaf(r38, r64, r59);
    r59 = fmaf(r37, r66, r59);
    r59 = fmaf(r10, r68, r59);
    r59 = fmaf(r11, r70, r59);
    r70 = copysign(1.0, r59);
    r70 = fmaf(r55, r70, r59);
    r55 = 1.0 / r70;
    r69 = r62 + r69;
    r59 = r34 * r34;
    r59 = r59 * r22;
    r69 = r69 + r59;
    r69 = fmaf(r9, r69, r6);
    r6 = r30 * r5;
    r6 = r6 * r48;
    r68 = r34 * r22;
    r68 = fmaf(r41, r68, r6);
    r58 = fmaf(r48, r54, r58);
    r72 = r18 * r20;
    r72 = fmaf(r30, r72, r8);
    r8 = r19 * r20;
    r73 = r17 * r18;
    r73 = r73 * r30;
    r8 = fmaf(r22, r8, r73);
    r61 = r62 + r61;
    r74 = r19 * r19;
    r74 = r74 * r22;
    r61 = r61 + r74;
    r69 = fmaf(r10, r68, r69);
    r69 = fmaf(r11, r58, r69);
    r69 = fmaf(r38, r72, r69);
    r69 = fmaf(r37, r8, r69);
    r69 = fmaf(r36, r61, r69);
    r58 = r70 * r70;
    r68 = 1.0 / r58;
    r75 = r69 * r68;
    r6 = fmaf(r34, r54, r6);
    r6 = fmaf(r9, r6, r7);
    r7 = r19 * r20;
    r7 = fmaf(r30, r7, r73);
    r63 = r74 + r63;
    r74 = r17 * r20;
    r74 = fmaf(r22, r74, r65);
    r65 = r5 * r22;
    r65 = fmaf(r41, r65, r67);
    r71 = r62 + r71;
    r71 = r71 + r59;
    r6 = fmaf(r36, r7, r6);
    r6 = fmaf(r37, r63, r6);
    r6 = fmaf(r38, r74, r6);
    r6 = fmaf(r11, r65, r6);
    r6 = fmaf(r10, r71, r6);
    r71 = r6 * r6;
    r65 = fmaf(r68, r71, r69 * r75);
    r65 = fmaf(r42, r65, r62);
    r65 = r45 * r65;
    r62 = r55 * r65;
    r38 = r4 * r6;
    r37 = r30 * r5;
    r37 = r37 * r23;
    r36 = r39 * r54;
    r59 = r37 + r36;
    r33 = r33 + r59;
    r67 = r22 * r41;
    r73 = r48 * r23;
    r67 = fmaf(r22, r73, r44 * r67);
    r76 = r30 * r5;
    r77 = r30 * r34;
    r77 = r77 * r39;
    r76 = fmaf(r12, r76, r77);
    r67 = r67 + r76;
    r67 = fmaf(r9, r67, r10 * r33);
    r33 = r48 * r44;
    r33 = r33 * r40;
    r50 = r33 + r50;
    r67 = fmaf(r11, r50, r67);
    r38 = r38 * r67;
    r38 = r38 * r68;
    r38 = fmaf(r65, r38, r53 * r62);
    r50 = r45 * r42;
    r78 = r30 * r6;
    r78 = r78 * r53;
    r44 = fmaf(r44, r54, r30 * r73);
    r44 = r44 + r76;
    r29 = r56 + r29;
    r56 = r34 * r22;
    r29 = fmaf(r23, r56, r29);
    r53 = r22 * r41;
    r29 = fmaf(r12, r53, r29);
    r29 = fmaf(r10, r29, r11 * r44);
    r52 = r33 + r52;
    r29 = fmaf(r9, r52, r29);
    r52 = r30 * r29;
    r52 = fmaf(r75, r52, r68 * r78);
    r58 = r70 * r58;
    r58 = 1.0 / r58;
    r58 = r22 * r58;
    r70 = r67 * r58;
    r52 = fmaf(r71, r70, r52);
    r78 = r69 * r69;
    r78 = r78 * r58;
    r52 = fmaf(r67, r78, r52);
    r50 = r50 * r52;
    r50 = r50 * r55;
    r38 = fmaf(r6, r50, r38);
    r52 = r4 * r38;
    r3 = fmaf(r3, r4, r1);
    r3 = fmaf(r6, r62, r3);
    r2 = fmaf(r2, r4, r0);
    r2 = fmaf(r69, r62, r2);
    r0 = r4 * r2;
    r1 = r4 * r65;
    r1 = r1 * r75;
    r70 = fmaf(r67, r1, r29 * r62);
    r70 = fmaf(r69, r50, r70);
    r0 = fmaf(r70, r0, r3 * r52);
    r52 = r4 * r3;
    r50 = r4 * r6;
    r33 = r22 * r48;
    r33 = fmaf(r12, r33, r26);
    r44 = r30 * r34;
    r53 = r15 * r20;
    r53 = fmaf(r17, r46, r25 * r53);
    r53 = fmaf(r35, r31, r53);
    r53 = fmaf(r25, r43, r53);
    r44 = r44 * r53;
    r43 = r30 * r5;
    r31 = r16 * r17;
    r56 = r15 * r18;
    r56 = fmaf(r35, r56, r35 * r31);
    r56 = fmaf(r13, r32, r56);
    r56 = fmaf(r19, r46, r56);
    r43 = fmaf(r56, r43, r44);
    r33 = r33 + r43;
    r46 = r30 * r48;
    r46 = r46 * r56;
    r31 = fmaf(r53, r54, r46);
    r31 = r31 + r76;
    r31 = fmaf(r10, r31, r9 * r33);
    r33 = r48 * r39;
    r33 = r33 * r40;
    r76 = r53 * r49;
    r79 = r33 + r76;
    r31 = fmaf(r11, r79, r31);
    r50 = r50 * r31;
    r50 = r50 * r68;
    r46 = r77 + r46;
    r77 = r5 * r22;
    r46 = fmaf(r12, r77, r46);
    r12 = r22 * r41;
    r46 = fmaf(r53, r12, r46);
    r12 = fmaf(r56, r54, r30 * r51);
    r77 = r30 * r5;
    r77 = r77 * r39;
    r79 = r30 * r48;
    r79 = fmaf(r53, r79, r77);
    r12 = r12 + r79;
    r12 = fmaf(r9, r12, r11 * r46);
    r46 = r34 * r40;
    r46 = r46 * r56;
    r76 = r46 + r76;
    r12 = fmaf(r10, r76, r12);
    r50 = fmaf(r12, r62, r65 * r50);
    r76 = r45 * r42;
    r36 = r47 + r36;
    r36 = r36 + r43;
    r46 = r33 + r46;
    r46 = fmaf(r9, r46, r11 * r36);
    r36 = r22 * r41;
    r51 = fmaf(r22, r51, r56 * r36);
    r51 = r51 + r79;
    r46 = fmaf(r10, r51, r46);
    r51 = r30 * r46;
    r51 = fmaf(r31, r78, r75 * r51);
    r36 = r31 * r58;
    r51 = fmaf(r71, r36, r51);
    r56 = r30 * r6;
    r56 = r56 * r12;
    r51 = fmaf(r68, r56, r51);
    r76 = r76 * r6;
    r76 = r76 * r51;
    r50 = fmaf(r55, r76, r50);
    r76 = r4 * r2;
    r56 = r45 * r42;
    r56 = r56 * r69;
    r56 = r56 * r51;
    r56 = fmaf(r55, r56, r31 * r1);
    r56 = fmaf(r46, r62, r56);
    r76 = fmaf(r56, r76, r50 * r52);
    r52 = r4 * r2;
    r51 = r45 * r42;
    r36 = r16 * r18;
    r12 = r13 * r19;
    r12 = fmaf(r35, r12, r35 * r36);
    r12 = fmaf(r14, r32, r12);
    r12 = fmaf(r25, r28, r12);
    r49 = r12 * r49;
    r73 = r40 * r73;
    r28 = r49 + r73;
    r25 = r30 * r34;
    r25 = r25 * r12;
    r77 = r77 + r25;
    r32 = r22 * r48;
    r77 = fmaf(r53, r32, r77);
    r36 = r22 * r41;
    r77 = fmaf(r23, r36, r77);
    r77 = fmaf(r9, r77, r11 * r28);
    r28 = r30 * r5;
    r28 = fmaf(r12, r54, r53 * r28);
    r28 = r28 + r57;
    r77 = fmaf(r10, r28, r77);
    r37 = r26 + r37;
    r26 = r30 * r48;
    r26 = r26 * r12;
    r28 = r34 * r22;
    r37 = fmaf(r53, r28, r37);
    r37 = r37 + r26;
    r39 = r34 * r39;
    r39 = r39 * r40;
    r73 = r39 + r73;
    r73 = fmaf(r9, r73, r10 * r37);
    r54 = fmaf(r23, r54, r25);
    r54 = r54 + r79;
    r73 = fmaf(r11, r54, r73);
    r54 = r30 * r73;
    r54 = fmaf(r75, r54, r77 * r78);
    r79 = r77 * r58;
    r54 = fmaf(r71, r79, r54);
    r23 = r30 * r6;
    r26 = r44 + r26;
    r26 = r26 + r59;
    r59 = r5 * r22;
    r44 = r22 * r41;
    r44 = fmaf(r12, r44, r53 * r59);
    r44 = r44 + r57;
    r44 = fmaf(r11, r44, r9 * r26);
    r49 = r39 + r49;
    r44 = fmaf(r10, r49, r44);
    r23 = r23 * r44;
    r54 = fmaf(r68, r23, r54);
    r51 = r51 * r69;
    r51 = r51 * r54;
    r51 = fmaf(r77, r1, r55 * r51);
    r51 = fmaf(r73, r62, r51);
    r23 = r4 * r3;
    r79 = r4 * r6;
    r79 = r79 * r77;
    r79 = r79 * r68;
    r79 = fmaf(r65, r79, r44 * r62);
    r44 = r45 * r42;
    r44 = r44 * r6;
    r44 = r44 * r54;
    r79 = fmaf(r55, r44, r79);
    r23 = fmaf(r79, r23, r51 * r52);
    r52 = r4 * r2;
    r44 = fmaf(r60, r1, r61 * r62);
    r54 = r45 * r42;
    r49 = r60 * r58;
    r10 = r30 * r7;
    r10 = r10 * r6;
    r10 = fmaf(r68, r10, r71 * r49);
    r49 = r30 * r61;
    r10 = fmaf(r75, r49, r10);
    r10 = fmaf(r60, r78, r10);
    r54 = r54 * r69;
    r54 = r54 * r10;
    r44 = fmaf(r55, r54, r44);
    r54 = r4 * r3;
    r49 = r45 * r42;
    r49 = r49 * r6;
    r49 = r49 * r10;
    r10 = r4 * r60;
    r10 = r10 * r6;
    r10 = r10 * r68;
    r10 = fmaf(r65, r10, r55 * r49);
    r10 = fmaf(r7, r62, r10);
    r54 = fmaf(r10, r54, r44 * r52);
    WriteSum4<float, float>((float *)inout_shared, r0, r76, r23, r54);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = r4 * r2;
    r23 = r45 * r42;
    r76 = r66 * r58;
    r0 = r30 * r63;
    r0 = r0 * r6;
    r0 = fmaf(r68, r0, r71 * r76);
    r76 = r30 * r8;
    r0 = fmaf(r75, r76, r0);
    r0 = fmaf(r66, r78, r0);
    r23 = r23 * r69;
    r23 = r23 * r0;
    r23 = fmaf(r66, r1, r55 * r23);
    r23 = fmaf(r8, r62, r23);
    r76 = r4 * r3;
    r52 = r45 * r42;
    r52 = r52 * r6;
    r52 = r52 * r0;
    r52 = fmaf(r63, r62, r55 * r52);
    r0 = r4 * r66;
    r0 = r0 * r6;
    r0 = r0 * r68;
    r52 = fmaf(r65, r0, r52);
    r76 = fmaf(r52, r76, r23 * r54);
    r54 = r4 * r2;
    r0 = r45 * r42;
    r49 = r30 * r74;
    r49 = r49 * r6;
    r39 = r64 * r58;
    r39 = fmaf(r71, r39, r68 * r49);
    r49 = r30 * r72;
    r39 = fmaf(r75, r49, r39);
    r39 = fmaf(r64, r78, r39);
    r0 = r0 * r69;
    r0 = r0 * r39;
    r0 = fmaf(r55, r0, r64 * r1);
    r0 = fmaf(r72, r62, r0);
    r1 = r4 * r3;
    r69 = r4 * r64;
    r69 = r69 * r6;
    r69 = r69 * r68;
    r69 = fmaf(r65, r69, r74 * r62);
    r62 = r45 * r42;
    r62 = r62 * r6;
    r62 = r62 * r39;
    r69 = fmaf(r55, r62, r69);
    r1 = fmaf(r69, r1, r0 * r54);
    WriteSum2<float, float>((float *)inout_shared, r76, r1);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r1 = fmaf(r70, r70, r38 * r38);
    r76 = fmaf(r50, r50, r56 * r56);
    r54 = fmaf(r79, r79, r51 * r51);
    r62 = fmaf(r44, r44, r10 * r10);
    WriteSum4<float, float>((float *)inout_shared, r1, r76, r54, r62);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r62 = fmaf(r52, r52, r23 * r23);
    r54 = fmaf(r69, r69, r0 * r0);
    WriteSum2<float, float>((float *)inout_shared, r62, r54);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r54 = fmaf(r70, r56, r38 * r50);
    r62 = fmaf(r70, r51, r38 * r79);
    r76 = fmaf(r70, r44, r38 * r10);
    r1 = fmaf(r38, r52, r70 * r23);
    WriteSum4<float, float>((float *)inout_shared, r54, r62, r76, r1);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r70 = fmaf(r38, r69, r70 * r0);
    r1 = fmaf(r56, r51, r50 * r79);
    r76 = fmaf(r56, r44, r50 * r10);
    r62 = fmaf(r50, r52, r56 * r23);
    WriteSum4<float, float>((float *)inout_shared, r70, r1, r76, r62);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r56 = fmaf(r56, r0, r50 * r69);
    r50 = fmaf(r79, r10, r51 * r44);
    r62 = fmaf(r79, r52, r51 * r23);
    r79 = fmaf(r79, r69, r51 * r0);
    WriteSum4<float, float>((float *)inout_shared, r56, r50, r62, r79);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r79 = fmaf(r44, r23, r10 * r52);
    r44 = fmaf(r44, r0, r10 * r69);
    r69 = fmaf(r52, r69, r23 * r0);
    WriteSum3<float, float>((float *)inout_shared, r79, r44, r69);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *pixel, unsigned int pixel_num_alloc, float *focal_and_extra,
    unsigned int focal_and_extra_num_alloc, float *principal_point,
    unsigned int principal_point_num_alloc, float *point,
    unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_pose_njtr, unsigned int out_pose_njtr_num_alloc,
    float *const out_pose_precond_diag,
    unsigned int out_pose_precond_diag_num_alloc,
    float *const out_pose_precond_tril,
    unsigned int out_pose_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixe"
                    "dPointResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024, 24576>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, pixel, pixel_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, principal_point, principal_point_num_alloc,
      point, point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_pose_njtr, out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedFocalAndExtraFixedPrincipalPointFixe"
                    "dPointResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar