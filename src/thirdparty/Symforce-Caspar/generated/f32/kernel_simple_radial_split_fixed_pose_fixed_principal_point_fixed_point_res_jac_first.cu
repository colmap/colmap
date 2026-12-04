#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
        SharedIndex *focal_and_extra_indices, float *pixel,
        unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
        float *principal_point, unsigned int principal_point_num_alloc,
        float *point, unsigned int point_num_alloc, float *out_res,
        unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc,
        float *const out_focal_and_extra_precond_diag,
        unsigned int out_focal_and_extra_precond_diag_num_alloc,
        float *const out_focal_and_extra_precond_tril,
        unsigned int out_focal_and_extra_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int focal_and_extra_indices_shared_offset = 8192;

  SharedIndex *const focal_and_extra_indices_loc =
      reinterpret_cast<SharedIndex *>(inout_shared +
                                      focal_and_extra_indices_shared_offset);
  focal_and_extra_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? focal_and_extra_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
        r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
        r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0,
        r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0, r32 = 0,
        r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
        r41 = 0, r42 = 0, r43 = 0, r44 = 0, r45 = 0, r46 = 0, r47 = 0, r48 = 0,
        r49 = 0;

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
  };
  LoadShared<2, float, float>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                              focal_and_extra_indices_loc,
                              (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<float>((float *)inout_shared,
                       focal_and_extra_indices_loc[threadIdx.x].target, r45,
                       r42);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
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
    r4 = 1.00000000000000000e+00;
    r5 = 9.99999999999999955e-07;
    r22 = fmaf(r13, r18, r16 * r19);
    r29 = r14 * r17;
    r26 = -1.00000000000000000e+00;
    r22 = fmaf(r26, r29, r22);
    r22 = fmaf(r15, r20, r22);
    r29 = 2.00000000000000000e+00;
    r25 = fmaf(r13, r20, r16 * r17);
    r23 = r15 * r18;
    r25 = fmaf(r26, r23, r25);
    r25 = fmaf(r14, r19, r25);
    r23 = r29 * r25;
    r41 = r22 * r23;
    r35 = r13 * r19;
    r35 = fmaf(r26, r35, r16 * r18);
    r35 = fmaf(r14, r20, r35);
    r35 = fmaf(r15, r17, r35);
    r32 = -2.00000000000000000e+00;
    r39 = fmaf(r14, r18, r13 * r17);
    r39 = fmaf(r15, r19, r39);
    r39 = fmaf(r26, r39, r16 * r20);
    r20 = r32 * r39;
    r46 = fmaf(r35, r20, r41);
    r46 = fmaf(r9, r46, r8);
    r8 = r13 * r15;
    r8 = r8 * r29;
    r30 = r14 * r16;
    r48 = fmaf(r32, r30, r8);
    r28 = r13 * r13;
    r28 = r32 * r28;
    r47 = r14 * r14;
    r47 = fmaf(r32, r47, r4);
    r34 = r28 + r47;
    r12 = r14 * r15;
    r12 = r12 * r29;
    r43 = r13 * r16;
    r43 = fmaf(r29, r43, r12);
    r31 = r29 * r22;
    r31 = r31 * r35;
    r33 = fmaf(r39, r23, r31);
    r44 = r35 * r35;
    r44 = r32 * r44;
    r40 = r4 + r44;
    r49 = r25 * r25;
    r49 = r49 * r32;
    r40 = r40 + r49;
    r46 = fmaf(r36, r48, r46);
    r46 = fmaf(r38, r34, r46);
    r46 = fmaf(r37, r43, r46);
    r46 = fmaf(r10, r33, r46);
    r46 = fmaf(r11, r40, r46);
    r40 = copysign(1.0, r46);
    r40 = fmaf(r5, r40, r46);
    r5 = r40 * r40;
    r5 = 1.0 / r5;
    r44 = r4 + r44;
    r46 = r22 * r22;
    r46 = r32 * r46;
    r44 = r44 + r46;
    r44 = fmaf(r9, r44, r6);
    r23 = r35 * r23;
    r6 = fmaf(r22, r20, r23);
    r33 = r29 * r35;
    r33 = fmaf(r39, r33, r41);
    r30 = fmaf(r29, r30, r8);
    r8 = r15 * r16;
    r41 = r13 * r14;
    r41 = r41 * r29;
    r8 = fmaf(r32, r8, r41);
    r43 = r15 * r15;
    r43 = r32 * r43;
    r47 = r43 + r47;
    r44 = fmaf(r10, r6, r44);
    r44 = fmaf(r11, r33, r44);
    r44 = fmaf(r38, r30, r44);
    r44 = fmaf(r37, r8, r44);
    r44 = fmaf(r36, r47, r44);
    r47 = r44 * r44;
    r8 = r29 * r22;
    r8 = fmaf(r39, r8, r23);
    r8 = fmaf(r9, r8, r7);
    r9 = r15 * r16;
    r9 = fmaf(r29, r9, r41);
    r43 = r4 + r43;
    r43 = r43 + r28;
    r28 = r13 * r16;
    r28 = fmaf(r32, r28, r12);
    r20 = fmaf(r25, r20, r31);
    r46 = r4 + r46;
    r46 = r46 + r49;
    r8 = fmaf(r36, r9, r8);
    r8 = fmaf(r37, r43, r8);
    r8 = fmaf(r38, r28, r8);
    r8 = fmaf(r11, r20, r8);
    r8 = fmaf(r10, r46, r8);
    r46 = r8 * r8;
    r10 = fmaf(r5, r46, r5 * r47);
    r42 = fmaf(r42, r10, r4);
    r40 = 1.0 / r40;
    r4 = r42 * r40;
    r20 = r26 * r44;
    r2 = fmaf(r2, r26, r0);
    r0 = r45 * r44;
    r2 = fmaf(r4, r0, r2);
    r20 = r20 * r2;
    r3 = fmaf(r3, r26, r1);
    r1 = r8 * r4;
    r3 = fmaf(r45, r1, r3);
    r2 = r26 * r3;
    r2 = fmaf(r1, r2, r4 * r20);
    r4 = r45 * r10;
    r1 = r40 * r4;
    r0 = r26 * r8;
    r0 = r0 * r3;
    r0 = r0 * r40;
    r0 = fmaf(r4, r0, r20 * r1);
    WriteSum2<float, float>((float *)inout_shared, r2, r0);
  };
  FlushSumShared<2, float>(out_focal_and_extra_njtr,
                           0 * out_focal_and_extra_njtr_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r0 = r42 * r42;
    r0 = r0 * r5;
    r2 = r42 * r42;
    r2 = r2 * r5;
    r2 = fmaf(r46, r2, r47 * r0);
    r10 = r45 * r10;
    r5 = r5 * r4;
    r10 = r10 * r5;
    r10 = fmaf(r47, r10, r46 * r10);
    WriteSum2<float, float>((float *)inout_shared, r2, r10);
  };
  FlushSumShared<2, float>(out_focal_and_extra_precond_diag,
                           0 * out_focal_and_extra_precond_diag_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r10 = r42 * r47;
    r2 = r42 * r46;
    r2 = fmaf(r5, r2, r5 * r10);
    WriteSum1<float, float>((float *)inout_shared, r2);
  };
  FlushSumShared<1, float>(out_focal_and_extra_precond_tril,
                           0 * out_focal_and_extra_precond_tril_num_alloc,
                           focal_and_extra_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *focal_and_extra, unsigned int focal_and_extra_num_alloc,
    SharedIndex *focal_and_extra_indices, float *pixel,
    unsigned int pixel_num_alloc, float *pose, unsigned int pose_num_alloc,
    float *principal_point, unsigned int principal_point_num_alloc,
    float *point, unsigned int point_num_alloc, float *out_res,
    unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc,
    float *const out_focal_and_extra_precond_diag,
    unsigned int out_focal_and_extra_precond_diag_num_alloc,
    float *const out_focal_and_extra_precond_tril,
    unsigned int out_focal_and_extra_precond_tril_num_alloc,
    size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 16384);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointRes"
                    "JacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointResJacFirstKernel<<<
      n_blocks, 1024, 16384>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, focal_and_extra,
      focal_and_extra_num_alloc, focal_and_extra_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, principal_point,
      principal_point_num_alloc, point, point_num_alloc, out_res,
      out_res_num_alloc, out_rTr, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, out_focal_and_extra_precond_diag,
      out_focal_and_extra_precond_diag_num_alloc,
      out_focal_and_extra_precond_tril,
      out_focal_and_extra_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointRes"
                    "JacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar