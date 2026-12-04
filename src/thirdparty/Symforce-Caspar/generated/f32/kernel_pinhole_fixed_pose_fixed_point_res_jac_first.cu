#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_pinhole_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeFixedPoseFixedPointResJacFirstKernel(
        float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
        float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
        float *pixel, unsigned int pixel_num_alloc, float *pose,
        unsigned int pose_num_alloc, float *point, unsigned int point_num_alloc,
        float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
        float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
        float *const out_calib_precond_diag,
        unsigned int out_calib_precond_diag_num_alloc,
        float *const out_calib_precond_tril,
        unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int calib_indices_shared_offset = 16384;

  SharedIndex *const calib_indices_loc = reinterpret_cast<SharedIndex *>(
      inout_shared + calib_indices_shared_offset);
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size
           ? calib_indices[global_thread_idx]
           : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ float out_rTr_local[1];

  float r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
        r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0,
        r17 = 0, r18 = 0, r19 = 0, r20 = 0, r21 = 0, r22 = 0, r23 = 0, r24 = 0,
        r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0, r31 = 0, r32 = 0,
        r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
        r41 = 0, r42 = 0, r43 = 0, r44 = 0, r45 = 0, r46 = 0, r47 = 0, r48 = 0,
        r49 = 0, r50 = 0;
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
    ReadIdx3<1024, float, float, float4>(point, 0 * point_num_alloc,
                                         global_thread_idx, r11, r12, r13);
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
    r6 = -1.00000000000000000e+00;
    r4 = fmaf(r4, r6, r2);
    r2 = 9.99999999999999955e-07;
    r7 = fmaf(r15, r20, r18 * r21);
    r24 = r16 * r19;
    r7 = fmaf(r6, r24, r7);
    r7 = fmaf(r17, r22, r7);
    r24 = 2.00000000000000000e+00;
    r27 = fmaf(r15, r22, r18 * r19);
    r34 = r17 * r20;
    r27 = fmaf(r6, r34, r27);
    r27 = fmaf(r16, r21, r27);
    r34 = r24 * r27;
    r41 = r7 * r34;
    r48 = r15 * r21;
    r48 = fmaf(r6, r48, r18 * r20);
    r48 = fmaf(r16, r22, r48);
    r48 = fmaf(r17, r19, r48);
    r32 = -2.00000000000000000e+00;
    r49 = fmaf(r16, r20, r15 * r19);
    r49 = fmaf(r17, r21, r49);
    r49 = fmaf(r6, r49, r18 * r22);
    r22 = r32 * r49;
    r25 = fmaf(r48, r22, r41);
    r25 = fmaf(r11, r25, r10);
    r10 = r15 * r17;
    r10 = r10 * r24;
    r30 = r16 * r18;
    r35 = fmaf(r32, r30, r10);
    r43 = 1.00000000000000000e+00;
    r14 = r16 * r16;
    r14 = r14 * r32;
    r45 = r43 + r14;
    r33 = r15 * r15;
    r33 = r32 * r33;
    r45 = r45 + r33;
    r44 = r16 * r17;
    r44 = r44 * r24;
    r37 = r15 * r18;
    r37 = fmaf(r24, r37, r44);
    r31 = r24 * r7;
    r31 = r31 * r48;
    r36 = fmaf(r49, r34, r31);
    r46 = r27 * r27;
    r46 = r46 * r32;
    r42 = r48 * r48;
    r42 = fmaf(r32, r42, r43);
    r50 = r46 + r42;
    r25 = fmaf(r38, r35, r25);
    r25 = fmaf(r40, r45, r25);
    r25 = fmaf(r39, r37, r25);
    r25 = fmaf(r12, r36, r25);
    r25 = fmaf(r13, r50, r25);
    r50 = copysign(1.0, r25);
    r50 = fmaf(r2, r50, r25);
    r2 = 1.0 / r50;
    r25 = r7 * r7;
    r25 = r32 * r25;
    r42 = r25 + r42;
    r42 = fmaf(r11, r42, r8);
    r34 = r48 * r34;
    r8 = fmaf(r7, r22, r34);
    r36 = r24 * r48;
    r36 = fmaf(r49, r36, r41);
    r30 = fmaf(r24, r30, r10);
    r10 = r17 * r18;
    r41 = r15 * r16;
    r41 = r41 * r24;
    r10 = fmaf(r32, r10, r41);
    r14 = r43 + r14;
    r37 = r17 * r17;
    r37 = r32 * r37;
    r14 = r14 + r37;
    r42 = fmaf(r12, r8, r42);
    r42 = fmaf(r13, r36, r42);
    r42 = fmaf(r40, r30, r42);
    r42 = fmaf(r39, r10, r42);
    r42 = fmaf(r38, r14, r42);
    r14 = r2 * r42;
    r4 = fmaf(r0, r14, r4);
    r4 = r6 * r4;
    r5 = fmaf(r5, r6, r3);
    r3 = r24 * r7;
    r3 = fmaf(r49, r3, r34);
    r3 = fmaf(r11, r3, r9);
    r11 = r17 * r18;
    r11 = fmaf(r24, r11, r41);
    r37 = r43 + r37;
    r37 = r37 + r33;
    r33 = r15 * r18;
    r33 = fmaf(r32, r33, r44);
    r22 = fmaf(r27, r22, r31);
    r25 = r43 + r25;
    r25 = r25 + r46;
    r3 = fmaf(r38, r11, r3);
    r3 = fmaf(r39, r37, r3);
    r3 = fmaf(r40, r33, r3);
    r3 = fmaf(r13, r22, r3);
    r3 = fmaf(r12, r25, r3);
    r25 = r1 * r3;
    r5 = fmaf(r2, r25, r5);
    r25 = r6 * r5;
    r12 = r14 * r4;
    r6 = r6 * r3;
    r6 = r6 * r5;
    r6 = r6 * r2;
    WriteSum4<float, float>((float *)inout_shared, r12, r6, r4, r25);
  };
  FlushSumShared<4, float>(out_calib_njtr, 0 * out_calib_njtr_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r42 = r42 * r42;
    r50 = r50 * r50;
    r50 = 1.0 / r50;
    r42 = r42 * r50;
    r25 = r3 * r3;
    r25 = r50 * r25;
    WriteSum4<float, float>((float *)inout_shared, r42, r25, r43, r43);
  };
  FlushSumShared<4, float>(out_calib_precond_diag,
                           0 * out_calib_precond_diag_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r43 = 0.00000000000000000e+00;
    WriteSum4<float, float>((float *)inout_shared, r43, r14, r43, r43);
  };
  FlushSumShared<4, float>(out_calib_precond_tril,
                           0 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = r3 * r2;
    WriteSum2<float, float>((float *)inout_shared, r2, r43);
  };
  FlushSumShared<2, float>(out_calib_precond_tril,
                           4 * out_calib_precond_tril_num_alloc,
                           calib_indices_loc, (float *)inout_shared);
  SumFlushFinal<float>(out_rTr_local, out_rTr, 1);
}

void PinholeFixedPoseFixedPointResJacFirst(
    float *sensor_from_rig, unsigned int sensor_from_rig_num_alloc,
    float *calib, unsigned int calib_num_alloc, SharedIndex *calib_indices,
    float *pixel, unsigned int pixel_num_alloc, float *pose,
    unsigned int pose_num_alloc, float *point, unsigned int point_num_alloc,
    float *out_res, unsigned int out_res_num_alloc, float *const out_rTr,
    float *const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    float *const out_calib_precond_diag,
    unsigned int out_calib_precond_diag_num_alloc,
    float *const out_calib_precond_tril,
    unsigned int out_calib_precond_tril_num_alloc, size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeFixedPoseFixedPointResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeFixedPoseFixedPointResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024, 24576>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, calib, calib_num_alloc,
      calib_indices, pixel, pixel_num_alloc, pose, pose_num_alloc, point,
      point_num_alloc, out_res, out_res_num_alloc, out_rTr, out_calib_njtr,
      out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril,
      out_calib_precond_tril_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "PinholeFixedPoseFixedPointResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar