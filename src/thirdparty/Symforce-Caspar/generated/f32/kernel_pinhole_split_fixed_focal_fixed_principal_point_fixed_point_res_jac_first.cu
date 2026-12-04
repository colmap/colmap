#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_split_fixed_focal_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedFocalFixedPrincipalPointFixedPointResJacFirstKernel(
        float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *pixel, unsigned int pixel_num_alloc, float *focal,
        unsigned int focal_num_alloc, float *principal_point,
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
        r73 = 0, r74 = 0, r75 = 0, r76 = 0, r77 = 0, r78 = 0, r79 = 0, r80 = 0,
        r81 = 0, r82 = 0, r83 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, float, float, float2>(principal_point,
                                         0 * principal_point_num_alloc,
                                         global_thread_idx, r0, r1);
    ReadIdx2<1024, float, float, float2>(pixel, 0 * pixel_num_alloc,
                                         global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r5 = fmaf(r2, r4, r0);
    ReadIdx2<1024, float, float, float2>(focal, 0 * focal_num_alloc,
                                         global_thread_idx, r6, r7);
    ReadIdx3<1024, float, float, float4>(sensor_from_rig,
                                         4 * sensor_from_rig_num_alloc,
                                         global_thread_idx, r8, r9, r10);
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r11, r12, r13);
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
    r5 = -1.00000000000000000e+00;
    r3 = fmaf(r3, r5, r1);
    r1 = 9.99999999999999955e-07;
    r4 = 2.00000000000000000e+00;
    r24 = fmaf(r16, r19, r17 * r22);
    r27 = r15 * r20;
    r24 = fmaf(r5, r27, r24);
    r24 = fmaf(r18, r21, r24);
    r27 = r4 * r24;
    r34 = r18 * r19;
    r41 = fmaf(r15, r22, r34);
    r48 = r17 * r20;
    r32 = r16 * r21;
    r41 = fmaf(r5, r32, r41);
    r41 = r41 + r48;
    r27 = r27 * r41;
    r32 = -2.00000000000000000e+00;
    r49 = r17 * r19;
    r49 = fmaf(r5, r49, r16 * r22);
    r25 = r15 * r21;
    r49 = fmaf(r18, r20, r49);
    r49 = r49 + r25;
    r30 = r32 * r49;
    r35 = fmaf(r16, r20, r15 * r19);
    r35 = fmaf(r17, r21, r35);
    r35 = fmaf(r5, r35, r18 * r22);
    r30 = fmaf(r35, r30, r27);
    r30 = fmaf(r11, r30, r10);
    r10 = r19 * r21;
    r10 = r10 * r4;
    r43 = r20 * r22;
    r43 = fmaf(r32, r43, r10);
    r14 = r20 * r20;
    r14 = r14 * r32;
    r45 = 1.00000000000000000e+00;
    r33 = r19 * r19;
    r33 = fmaf(r32, r33, r45);
    r44 = r14 + r33;
    r37 = r20 * r21;
    r37 = r37 * r4;
    r31 = r19 * r22;
    r31 = fmaf(r4, r31, r37);
    r36 = r4 * r24;
    r36 = r36 * r49;
    r46 = r4 * r35;
    r42 = fmaf(r41, r46, r36);
    r50 = r41 * r32;
    r51 = r41 * r50;
    r52 = r45 + r51;
    r53 = r32 * r49;
    r53 = r53 * r49;
    r52 = r52 + r53;
    r30 = fmaf(r38, r43, r30);
    r30 = fmaf(r40, r44, r30);
    r30 = fmaf(r39, r31, r30);
    r30 = fmaf(r12, r42, r30);
    r30 = fmaf(r13, r52, r30);
    r52 = copysign(1.0, r30);
    r52 = fmaf(r1, r52, r30);
    r1 = 1.0 / r52;
    r30 = r4 * r41;
    r30 = r30 * r49;
    r42 = fmaf(r24, r46, r30);
    r42 = fmaf(r11, r42, r9);
    r9 = r21 * r22;
    r54 = r19 * r20;
    r54 = r54 * r4;
    r9 = fmaf(r4, r9, r54);
    r55 = r21 * r21;
    r55 = r55 * r32;
    r33 = r55 + r33;
    r56 = r19 * r22;
    r56 = fmaf(r32, r56, r37);
    r36 = fmaf(r35, r50, r36);
    r51 = r45 + r51;
    r37 = r24 * r24;
    r37 = r37 * r32;
    r51 = r51 + r37;
    r42 = fmaf(r38, r9, r42);
    r42 = fmaf(r39, r33, r42);
    r42 = fmaf(r40, r56, r42);
    r42 = fmaf(r13, r36, r42);
    r42 = fmaf(r12, r51, r42);
    r42 = r7 * r42;
    r3 = fmaf(r1, r42, r3);
    r51 = r5 * r3;
    r36 = r4 * r49;
    r57 = r17 * r19;
    r58 = 5.00000000000000000e-01;
    r59 = r18 * r20;
    r60 = -5.00000000000000000e-01;
    r59 = fmaf(r60, r59, r58 * r57);
    r57 = r16 * r60;
    r59 = fmaf(r22, r57, r59);
    r59 = fmaf(r60, r25, r59);
    r36 = r36 * r59;
    r61 = r4 * r24;
    r62 = r16 * r19;
    r63 = r15 * r20;
    r63 = fmaf(r60, r63, r58 * r62);
    r62 = r18 * r21;
    r63 = fmaf(r58, r62, r63);
    r64 = r22 * r58;
    r63 = fmaf(r17, r64, r63);
    r61 = fmaf(r63, r61, r36);
    r62 = r4 * r41;
    r65 = r15 * r22;
    r66 = r16 * r21;
    r66 = fmaf(r58, r66, r60 * r65);
    r66 = fmaf(r60, r34, r66);
    r66 = fmaf(r60, r48, r66);
    r62 = r62 * r66;
    r65 = r15 * r19;
    r67 = r17 * r21;
    r67 = fmaf(r60, r67, r60 * r65);
    r67 = fmaf(r18, r64, r67);
    r67 = fmaf(r20, r57, r67);
    r65 = r67 * r46;
    r68 = r62 + r65;
    r69 = r61 + r68;
    r70 = r32 * r35;
    r71 = r49 * r66;
    r70 = fmaf(r32, r71, r63 * r70);
    r72 = r4 * r41;
    r73 = r4 * r24;
    r73 = r73 * r67;
    r72 = fmaf(r59, r72, r73);
    r70 = r70 + r72;
    r70 = fmaf(r11, r70, r12 * r69);
    r69 = r49 * r63;
    r74 = -4.00000000000000000e+00;
    r69 = r69 * r74;
    r75 = r67 * r74;
    r76 = r41 * r75;
    r77 = r69 + r76;
    r70 = fmaf(r13, r77, r70);
    r52 = r52 * r52;
    r52 = 1.0 / r52;
    r52 = r5 * r52;
    r77 = r70 * r52;
    r78 = r32 * r35;
    r78 = r78 * r67;
    r79 = fmaf(r66, r50, r78);
    r79 = r79 + r61;
    r61 = r24 * r59;
    r80 = r74 * r61;
    r76 = r76 + r80;
    r76 = fmaf(r12, r76, r13 * r79);
    r79 = r4 * r41;
    r79 = r79 * r63;
    r81 = fmaf(r59, r46, r79);
    r82 = r4 * r49;
    r82 = r82 * r67;
    r83 = r4 * r24;
    r83 = fmaf(r66, r83, r82);
    r81 = r81 + r83;
    r76 = fmaf(r11, r81, r76);
    r81 = r7 * r76;
    r81 = fmaf(r1, r81, r42 * r77);
    r63 = fmaf(r63, r46, r4 * r71);
    r63 = r63 + r72;
    r79 = r82 + r79;
    r82 = r24 * r32;
    r79 = fmaf(r66, r82, r79);
    r77 = r32 * r35;
    r79 = fmaf(r59, r77, r79);
    r79 = fmaf(r12, r79, r13 * r63);
    r80 = r69 + r80;
    r79 = fmaf(r11, r80, r79);
    r80 = r6 * r1;
    r37 = r45 + r37;
    r37 = r37 + r53;
    r37 = fmaf(r11, r37, r8);
    r8 = r24 * r32;
    r8 = fmaf(r35, r8, r30);
    r27 = fmaf(r49, r46, r27);
    r30 = r20 * r22;
    r30 = fmaf(r4, r30, r10);
    r10 = r21 * r22;
    r10 = fmaf(r32, r10, r54);
    r55 = r45 + r55;
    r55 = r55 + r14;
    r37 = fmaf(r12, r8, r37);
    r37 = fmaf(r13, r27, r37);
    r37 = fmaf(r40, r30, r37);
    r37 = fmaf(r39, r10, r37);
    r37 = fmaf(r38, r55, r37);
    r38 = r6 * r37;
    r38 = r38 * r52;
    r79 = fmaf(r70, r38, r79 * r80);
    r39 = r5 * r79;
    r2 = fmaf(r2, r5, r0);
    r2 = fmaf(r37, r80, r2);
    r39 = fmaf(r2, r39, r81 * r51);
    r51 = r5 * r2;
    r37 = r32 * r49;
    r37 = fmaf(r59, r37, r78);
    r0 = r4 * r24;
    r40 = r17 * r22;
    r27 = r15 * r20;
    r27 = fmaf(r58, r27, r60 * r40);
    r40 = r18 * r21;
    r27 = fmaf(r60, r40, r27);
    r27 = fmaf(r19, r57, r27);
    r0 = r0 * r27;
    r40 = r4 * r41;
    r34 = fmaf(r58, r34, r15 * r64);
    r34 = fmaf(r58, r48, r34);
    r34 = fmaf(r21, r57, r34);
    r40 = fmaf(r34, r40, r0);
    r37 = r37 + r40;
    r57 = r4 * r49;
    r57 = r57 * r34;
    r48 = fmaf(r27, r46, r57);
    r48 = r48 + r72;
    r48 = fmaf(r12, r48, r11 * r37);
    r37 = r41 * r74;
    r37 = r37 * r27;
    r72 = r49 * r75;
    r8 = r37 + r72;
    r48 = fmaf(r13, r8, r48);
    r65 = r36 + r65;
    r65 = r65 + r40;
    r40 = r24 * r74;
    r40 = r40 * r34;
    r72 = r40 + r72;
    r72 = fmaf(r11, r72, r13 * r65);
    r65 = r32 * r35;
    r65 = fmaf(r32, r61, r34 * r65);
    r36 = r4 * r41;
    r36 = r36 * r67;
    r67 = r4 * r49;
    r67 = fmaf(r27, r67, r36);
    r65 = r65 + r67;
    r72 = fmaf(r12, r65, r72);
    r72 = fmaf(r72, r80, r48 * r38);
    r65 = r5 * r3;
    r8 = r48 * r52;
    r57 = r73 + r57;
    r73 = r32 * r35;
    r57 = fmaf(r27, r73, r57);
    r57 = fmaf(r59, r50, r57);
    r34 = fmaf(r34, r46, r4 * r61);
    r34 = r34 + r67;
    r34 = fmaf(r11, r34, r13 * r57);
    r40 = r37 + r40;
    r34 = fmaf(r12, r40, r34);
    r40 = r7 * r34;
    r40 = fmaf(r1, r40, r42 * r8);
    r65 = fmaf(r40, r65, r72 * r51);
    r51 = r5 * r2;
    r8 = r41 * r74;
    r37 = r17 * r19;
    r57 = r18 * r20;
    r57 = fmaf(r58, r57, r60 * r37);
    r57 = fmaf(r16, r64, r57);
    r57 = fmaf(r58, r25, r57);
    r8 = r8 * r57;
    r71 = r74 * r71;
    r74 = r8 + r71;
    r25 = r4 * r24;
    r25 = r25 * r57;
    r36 = r36 + r25;
    r58 = r32 * r49;
    r36 = fmaf(r27, r58, r36);
    r64 = r32 * r35;
    r36 = fmaf(r66, r64, r36);
    r36 = fmaf(r11, r36, r13 * r74);
    r74 = r4 * r41;
    r74 = fmaf(r57, r46, r27 * r74);
    r74 = r74 + r83;
    r36 = fmaf(r12, r74, r36);
    r78 = r62 + r78;
    r62 = r4 * r49;
    r62 = r62 * r57;
    r74 = r24 * r32;
    r78 = fmaf(r27, r74, r78);
    r78 = r78 + r62;
    r75 = r24 * r75;
    r71 = r71 + r75;
    r71 = fmaf(r11, r71, r12 * r78);
    r46 = fmaf(r66, r46, r25);
    r46 = r46 + r67;
    r71 = fmaf(r13, r46, r71);
    r71 = fmaf(r71, r80, r36 * r38);
    r46 = r5 * r3;
    r62 = r0 + r62;
    r62 = r62 + r68;
    r68 = r32 * r35;
    r50 = fmaf(r27, r50, r57 * r68);
    r50 = r50 + r83;
    r50 = fmaf(r13, r50, r11 * r62);
    r75 = r8 + r75;
    r50 = fmaf(r12, r75, r50);
    r75 = r7 * r50;
    r12 = r36 * r52;
    r12 = fmaf(r42, r12, r1 * r75);
    r46 = fmaf(r12, r46, r71 * r51);
    r51 = r5 * r2;
    r55 = fmaf(r43, r38, r55 * r80);
    r75 = r5 * r3;
    r8 = r7 * r9;
    r13 = r43 * r52;
    r13 = fmaf(r42, r13, r1 * r8);
    r75 = fmaf(r13, r75, r55 * r51);
    WriteSum4<float, float>((float *)inout_shared, r39, r65, r46, r75);
  };
  FlushSumShared<4, float>(out_pose_njtr, 0 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = r5 * r2;
    r10 = fmaf(r10, r80, r31 * r38);
    r46 = r5 * r3;
    r65 = r31 * r52;
    r39 = r7 * r33;
    r39 = fmaf(r1, r39, r42 * r65);
    r46 = fmaf(r39, r46, r10 * r75);
    r75 = r5 * r3;
    r65 = r7 * r56;
    r51 = r44 * r52;
    r51 = fmaf(r42, r51, r1 * r65);
    r65 = r5 * r2;
    r38 = fmaf(r44, r38, r30 * r80);
    r65 = fmaf(r38, r65, r51 * r75);
    WriteSum2<float, float>((float *)inout_shared, r46, r65);
  };
  FlushSumShared<2, float>(out_pose_njtr, 4 * out_pose_njtr_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r65 = fmaf(r79, r79, r81 * r81);
    r46 = fmaf(r40, r40, r72 * r72);
    r75 = fmaf(r12, r12, r71 * r71);
    r80 = fmaf(r13, r13, r55 * r55);
    WriteSum4<float, float>((float *)inout_shared, r65, r46, r75, r80);
  };
  FlushSumShared<4, float>(out_pose_precond_diag,
                           0 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r80 = fmaf(r39, r39, r10 * r10);
    r75 = fmaf(r38, r38, r51 * r51);
    WriteSum2<float, float>((float *)inout_shared, r80, r75);
  };
  FlushSumShared<2, float>(out_pose_precond_diag,
                           4 * out_pose_precond_diag_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r75 = fmaf(r79, r72, r81 * r40);
    r80 = fmaf(r79, r71, r81 * r12);
    r46 = fmaf(r81, r13, r79 * r55);
    r65 = fmaf(r79, r10, r81 * r39);
    WriteSum4<float, float>((float *)inout_shared, r75, r80, r46, r65);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           0 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r81 = fmaf(r81, r51, r79 * r38);
    r65 = fmaf(r72, r71, r40 * r12);
    r46 = fmaf(r40, r13, r72 * r55);
    r80 = fmaf(r72, r10, r40 * r39);
    WriteSum4<float, float>((float *)inout_shared, r81, r65, r46, r80);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           4 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r40 = fmaf(r40, r51, r72 * r38);
    r72 = fmaf(r71, r55, r12 * r13);
    r80 = fmaf(r12, r39, r71 * r10);
    r71 = fmaf(r71, r38, r12 * r51);
    WriteSum4<float, float>((float *)inout_shared, r40, r72, r80, r71);
  };
  FlushSumShared<4, float>(out_pose_precond_tril,
                           8 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r71 = fmaf(r55, r10, r13 * r39);
    r55 = fmaf(r55, r38, r13 * r51);
    r51 = fmaf(r39, r51, r10 * r38);
    WriteSum3<float, float>((float *)inout_shared, r71, r55, r51);
  };
  FlushSumShared<3, float>(out_pose_precond_tril,
                           12 * out_pose_precond_tril_num_alloc,
                           pose_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeSplitFixedFocalFixedPrincipalPointFixedPointResJacFirst(
    float *pose, unsigned int pose_num_alloc, SharedIndex *pose_indices,
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *pixel, unsigned int pixel_num_alloc, float *focal,
    unsigned int focal_num_alloc, float *principal_point,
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
      PinholeSplitFixedFocalFixedPrincipalPointFixedPointResJacFirstKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeSplitFixedFocalFixedPrincipalP"
                                         "ointFixedPointResJacFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedFocalFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024, 24576>>>(
      pose, pose_num_alloc, pose_indices, sensor_from_rig,
      sensor_from_rig_num_alloc, pixel, pixel_num_alloc, focal, focal_num_alloc,
      principal_point, principal_point_num_alloc, point, point_num_alloc,
      out_res, out_res_num_alloc, out_rTr, out_pose_njtr,
      out_pose_njtr_num_alloc, out_pose_precond_diag,
      out_pose_precond_diag_num_alloc, out_pose_precond_tril,
      out_pose_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedFocalFixedPrincipalPointFixedPointResJacF"
                    "irstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar