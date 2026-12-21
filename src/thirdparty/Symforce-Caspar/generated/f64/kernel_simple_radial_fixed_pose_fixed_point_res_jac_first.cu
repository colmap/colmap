#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_fixed_pose_fixed_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialFixedPoseFixedPointResJacFirstKernel(
    double* sensor_from_rig, unsigned int sensor_from_rig_num_alloc, double* calib,
    unsigned int calib_num_alloc, SharedIndex* calib_indices, double* pixel,
    unsigned int pixel_num_alloc, double* pose, unsigned int pose_num_alloc, double* point,
    unsigned int point_num_alloc, double* out_res, unsigned int out_res_num_alloc,
    double* const out_rTr, double* const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    double* const out_calib_precond_diag, unsigned int out_calib_precond_diag_num_alloc,
    double* const out_calib_precond_tril, unsigned int out_calib_precond_tril_num_alloc,
    size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int calib_indices_shared_offset = 16384;

  SharedIndex* const calib_indices_loc =
      reinterpret_cast<SharedIndex*>(inout_shared + calib_indices_shared_offset);
  calib_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size ? calib_indices[global_thread_idx]
                                        : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ double out_rTr_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0, r17 = 0, r18 = 0, r19 = 0, r20 = 0,
         r21 = 0, r22 = 0, r23 = 0, r24 = 0, r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0,
         r31 = 0, r32 = 0, r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
         r41 = 0, r42 = 0, r43 = 0, r44 = 0;
  LoadShared<2, double, double>(calib, 2 * calib_num_alloc, calib_indices_loc,
                                (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double*)inout_shared, calib_indices_loc[threadIdx.x].target, r0, r1);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(pixel, 0 * pixel_num_alloc, global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fma(r2, r4, r0);
  };
  LoadShared<2, double, double>(calib, 0 * calib_num_alloc, calib_indices_loc,
                                (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double*)inout_shared, calib_indices_loc[threadIdx.x].target, r0, r5);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r6, r7);
    ReadIdx2<1024, double, double, double2>(point, 0 * point_num_alloc, global_thread_idx, r8, r9);
    r10 = -2.00000000000000000e+00;
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 2 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r11, r12);
    ReadIdx2<1024, double, double, double2>(pose, 2 * pose_num_alloc, global_thread_idx, r13, r14);
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r15, r16);
    ReadIdx2<1024, double, double, double2>(pose, 0 * pose_num_alloc, global_thread_idx, r17, r18);
    r19 = fma(r15, r18, r12 * r13);
    r20 = r16 * r17;
    r19 = fma(r4, r20, r19);
    r19 = fma(r11, r14, r19);
    r20 = r19 * r19;
    r20 = r10 * r20;
    r21 = 1.00000000000000000e+00;
    r22 = r15 * r13;
    r22 = fma(r4, r22, r12 * r18);
    r22 = fma(r16, r14, r22);
    r22 = fma(r11, r17, r22);
    r23 = r22 * r22;
    r23 = fma(r10, r23, r21);
    r24 = r20 + r23;
    r24 = fma(r8, r24, r6);
    r6 = 2.00000000000000000e+00;
    r25 = fma(r15, r14, r12 * r17);
    r26 = r11 * r18;
    r25 = fma(r4, r26, r25);
    r25 = fma(r16, r13, r25);
    r26 = r6 * r25;
    r27 = r22 * r26;
    r28 = fma(r16, r18, r15 * r17);
    r28 = fma(r11, r13, r28);
    r28 = fma(r4, r28, r12 * r14);
    r14 = r10 * r28;
    r29 = fma(r19, r14, r27);
    ReadIdx1<1024, double, double, double>(point, 2 * point_num_alloc, global_thread_idx, r30);
    r31 = r6 * r22;
    r32 = r19 * r26;
    r31 = fma(r28, r31, r32);
    ReadIdx1<1024, double, double, double>(pose, 6 * pose_num_alloc, global_thread_idx, r33);
    r34 = r15 * r11;
    r34 = r34 * r6;
    r35 = r16 * r12;
    r36 = fma(r6, r35, r34);
    ReadIdx2<1024, double, double, double2>(pose, 4 * pose_num_alloc, global_thread_idx, r37, r38);
    r39 = r11 * r12;
    r40 = r15 * r16;
    r40 = r40 * r6;
    r39 = fma(r10, r39, r40);
    r41 = r16 * r16;
    r41 = r41 * r10;
    r42 = r21 + r41;
    r43 = r11 * r11;
    r43 = r10 * r43;
    r42 = r42 + r43;
    r24 = fma(r9, r29, r24);
    r24 = fma(r30, r31, r24);
    r24 = fma(r33, r36, r24);
    r24 = fma(r38, r39, r24);
    r24 = fma(r37, r42, r24);
    r42 = r0 * r24;
    r39 = 1.00000000000000008e-15;
    ReadIdx1<1024, double, double, double>(sensor_from_rig, 6 * sensor_from_rig_num_alloc,
                                           global_thread_idx, r36);
    r32 = fma(r22, r14, r32);
    r32 = fma(r8, r32, r36);
    r35 = fma(r10, r35, r34);
    r41 = r21 + r41;
    r34 = r15 * r15;
    r34 = r10 * r34;
    r41 = r41 + r34;
    r36 = r16 * r11;
    r36 = r36 * r6;
    r31 = r15 * r12;
    r31 = fma(r6, r31, r36);
    r29 = r6 * r19;
    r29 = r29 * r22;
    r26 = fma(r28, r26, r29);
    r44 = r25 * r25;
    r44 = r44 * r10;
    r23 = r44 + r23;
    r32 = fma(r37, r35, r32);
    r32 = fma(r33, r41, r32);
    r32 = fma(r38, r31, r32);
    r32 = fma(r9, r26, r32);
    r32 = fma(r30, r23, r32);
    r23 = copysign(1.0, r32);
    r23 = fma(r39, r23, r32);
    r39 = r23 * r23;
    r39 = 1.0 / r39;
    r32 = r24 * r24;
    r26 = r6 * r19;
    r26 = fma(r28, r26, r27);
    r26 = fma(r8, r26, r7);
    r8 = r11 * r12;
    r8 = fma(r6, r8, r40);
    r43 = r21 + r43;
    r43 = r43 + r34;
    r34 = r15 * r12;
    r34 = fma(r10, r34, r36);
    r14 = fma(r25, r14, r29);
    r20 = r21 + r20;
    r20 = r20 + r44;
    r26 = fma(r37, r8, r26);
    r26 = fma(r38, r43, r26);
    r26 = fma(r33, r34, r26);
    r26 = fma(r30, r14, r26);
    r26 = fma(r9, r20, r26);
    r20 = r26 * r26;
    r9 = fma(r39, r20, r39 * r32);
    r5 = fma(r5, r9, r21);
    r23 = 1.0 / r23;
    r14 = r5 * r23;
    r2 = fma(r14, r42, r2);
    r3 = fma(r3, r4, r1);
    r1 = r0 * r26;
    r3 = fma(r14, r1, r3);
    WriteIdx2<1024, double, double, double2>(out_res, 0 * out_res_num_alloc, global_thread_idx, r2,
                                             r3);
    r1 = fma(r2, r2, r3 * r3);
  };
  SumStore<double>(out_rTr_local, (double*)inout_shared, 0, global_thread_idx < problem_size, r1);
  if (global_thread_idx < problem_size) {
    r3 = r4 * r3;
    r1 = r26 * r3;
    r42 = r4 * r24;
    r42 = r42 * r2;
    r42 = fma(r14, r42, r14 * r1);
    r30 = r4 * r24;
    r34 = r0 * r9;
    r30 = r30 * r2;
    r30 = r30 * r23;
    r33 = r23 * r34;
    r33 = fma(r1, r33, r34 * r30);
    WriteSum2<double, double>((double*)inout_shared, r42, r33);
  };
  FlushSumShared<2, double>(out_calib_njtr, 0 * out_calib_njtr_num_alloc, calib_indices_loc,
                            (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r2 = r4 * r2;
    WriteSum2<double, double>((double*)inout_shared, r2, r3);
  };
  FlushSumShared<2, double>(out_calib_njtr, 2 * out_calib_njtr_num_alloc, calib_indices_loc,
                            (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r3 = r5 * r5;
    r3 = r3 * r39;
    r3 = fma(r20, r3, r32 * r3);
    r9 = r0 * r9;
    r39 = r39 * r34;
    r9 = r9 * r39;
    r9 = fma(r32, r9, r20 * r9);
    WriteSum2<double, double>((double*)inout_shared, r3, r9);
  };
  FlushSumShared<2, double>(out_calib_precond_diag, 0 * out_calib_precond_diag_num_alloc,
                            calib_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    WriteSum2<double, double>((double*)inout_shared, r21, r21);
  };
  FlushSumShared<2, double>(out_calib_precond_diag, 2 * out_calib_precond_diag_num_alloc,
                            calib_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r21 = r24 * r14;
    r9 = r5 * r32;
    r3 = r5 * r20;
    r3 = fma(r39, r3, r39 * r9);
    WriteSum2<double, double>((double*)inout_shared, r3, r21);
  };
  FlushSumShared<2, double>(out_calib_precond_tril, 0 * out_calib_precond_tril_num_alloc,
                            calib_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r14 = r26 * r14;
    r21 = r24 * r23;
    r21 = r21 * r34;
    WriteSum2<double, double>((double*)inout_shared, r14, r21);
  };
  FlushSumShared<2, double>(out_calib_precond_tril, 2 * out_calib_precond_tril_num_alloc,
                            calib_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r21 = 0.00000000000000000e+00;
    r14 = r26 * r23;
    r14 = r14 * r34;
    WriteSum2<double, double>((double*)inout_shared, r14, r21);
  };
  FlushSumShared<2, double>(out_calib_precond_tril, 4 * out_calib_precond_tril_num_alloc,
                            calib_indices_loc, (double*)inout_shared);
  SumFlushFinal<double>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialFixedPoseFixedPointResJacFirst(
    double* sensor_from_rig, unsigned int sensor_from_rig_num_alloc, double* calib,
    unsigned int calib_num_alloc, SharedIndex* calib_indices, double* pixel,
    unsigned int pixel_num_alloc, double* pose, unsigned int pose_num_alloc, double* point,
    unsigned int point_num_alloc, double* out_res, unsigned int out_res_num_alloc,
    double* const out_rTr, double* const out_calib_njtr, unsigned int out_calib_njtr_num_alloc,
    double* const out_calib_precond_diag, unsigned int out_calib_precond_diag_num_alloc,
    double* const out_calib_precond_tril, unsigned int out_calib_precond_tril_num_alloc,
    size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(SimpleRadialFixedPoseFixedPointResJacFirstKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialFixedPoseFixedPointResJacFirstKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialFixedPoseFixedPointResJacFirstKernel<<<n_blocks, 1024, 24576>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, calib, calib_num_alloc, calib_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, point, point_num_alloc, out_res, out_res_num_alloc,
      out_rTr, out_calib_njtr, out_calib_njtr_num_alloc, out_calib_precond_diag,
      out_calib_precond_diag_num_alloc, out_calib_precond_tril, out_calib_precond_tril_num_alloc,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialFixedPoseFixedPointResJacFirstKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
