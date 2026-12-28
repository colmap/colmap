#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_res_jac_first.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel(
        double* sensor_from_rig, unsigned int sensor_from_rig_num_alloc, double* point,
        unsigned int point_num_alloc, SharedIndex* point_indices, double* pixel,
        unsigned int pixel_num_alloc, double* pose, unsigned int pose_num_alloc,
        double* focal_and_extra, unsigned int focal_and_extra_num_alloc, double* principal_point,
        unsigned int principal_point_num_alloc, double* out_res, unsigned int out_res_num_alloc,
        double* const out_rTr, double* const out_point_njtr, unsigned int out_point_njtr_num_alloc,
        double* const out_point_precond_diag, unsigned int out_point_precond_diag_num_alloc,
        double* const out_point_precond_tril, unsigned int out_point_precond_tril_num_alloc,
        size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];
  constexpr unsigned int point_indices_shared_offset = 16384;

  SharedIndex* const point_indices_loc =
      reinterpret_cast<SharedIndex*>(inout_shared + point_indices_shared_offset);
  point_indices_loc[threadIdx.x] =
      (global_thread_idx < problem_size ? point_indices[global_thread_idx]
                                        : SharedIndex{0xffffffff, 0xffff, 0xffff});

  __shared__ double out_rTr_local[1];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0, r17 = 0, r18 = 0, r19 = 0, r20 = 0,
         r21 = 0, r22 = 0, r23 = 0, r24 = 0, r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0,
         r31 = 0, r32 = 0, r33 = 0, r34 = 0, r35 = 0, r36 = 0, r37 = 0, r38 = 0, r39 = 0, r40 = 0,
         r41 = 0, r42 = 0, r43 = 0, r44 = 0, r45 = 0, r46 = 0, r47 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(principal_point, 0 * principal_point_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(pixel, 0 * pixel_num_alloc, global_thread_idx, r2, r3);
    r4 = -1.00000000000000000e+00;
    r2 = fma(r2, r4, r0);
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 4 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r0, r5);
  };
  LoadShared<2, double, double>(point, 0 * point_num_alloc, point_indices_loc,
                                (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared2<double>((double*)inout_shared, point_indices_loc[threadIdx.x].target, r6, r7);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r8 = -2.00000000000000000e+00;
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 2 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r9, r10);
    ReadIdx2<1024, double, double, double2>(pose, 2 * pose_num_alloc, global_thread_idx, r11, r12);
    ReadIdx2<1024, double, double, double2>(sensor_from_rig, 0 * sensor_from_rig_num_alloc,
                                            global_thread_idx, r13, r14);
    ReadIdx2<1024, double, double, double2>(pose, 0 * pose_num_alloc, global_thread_idx, r15, r16);
    r17 = fma(r13, r16, r10 * r11);
    r18 = r14 * r15;
    r17 = fma(r4, r18, r17);
    r17 = fma(r9, r12, r17);
    r18 = r17 * r17;
    r18 = r8 * r18;
    r19 = 1.00000000000000000e+00;
    r20 = r13 * r11;
    r20 = fma(r4, r20, r10 * r16);
    r20 = fma(r14, r12, r20);
    r20 = fma(r9, r15, r20);
    r21 = r20 * r20;
    r21 = fma(r8, r21, r19);
    r22 = r18 + r21;
    r0 = fma(r6, r22, r0);
    r23 = r17 * r8;
    r24 = fma(r14, r16, r13 * r15);
    r24 = fma(r9, r11, r24);
    r24 = fma(r4, r24, r10 * r12);
    r25 = 2.00000000000000000e+00;
    r12 = fma(r13, r12, r10 * r15);
    r26 = r9 * r16;
    r12 = fma(r4, r26, r12);
    r12 = fma(r14, r11, r12);
    r26 = r25 * r12;
    r27 = r20 * r26;
    r23 = fma(r24, r23, r27);
  };
  LoadShared<1, double, double>(point, 2 * point_num_alloc, point_indices_loc,
                                (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double*)inout_shared, point_indices_loc[threadIdx.x].target, r28);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r29 = r25 * r20;
    r30 = r17 * r26;
    r29 = fma(r24, r29, r30);
    ReadIdx1<1024, double, double, double>(pose, 6 * pose_num_alloc, global_thread_idx, r31);
    r32 = r13 * r9;
    r32 = r32 * r25;
    r33 = r14 * r10;
    r34 = fma(r25, r33, r32);
    ReadIdx2<1024, double, double, double2>(pose, 4 * pose_num_alloc, global_thread_idx, r35, r36);
    r37 = r9 * r10;
    r38 = r13 * r14;
    r38 = r38 * r25;
    r37 = fma(r8, r37, r38);
    r39 = r14 * r14;
    r39 = r39 * r8;
    r40 = r19 + r39;
    r41 = r9 * r9;
    r41 = r8 * r41;
    r40 = r40 + r41;
    r0 = fma(r7, r23, r0);
    r0 = fma(r28, r29, r0);
    r0 = fma(r31, r34, r0);
    r0 = fma(r36, r37, r0);
    r0 = fma(r35, r40, r0);
    r40 = 1.00000000000000008e-15;
    ReadIdx1<1024, double, double, double>(sensor_from_rig, 6 * sensor_from_rig_num_alloc,
                                           global_thread_idx, r37);
    r34 = r8 * r20;
    r34 = fma(r24, r34, r30);
    r37 = fma(r6, r34, r37);
    r33 = fma(r8, r33, r32);
    r39 = r19 + r39;
    r32 = r13 * r13;
    r32 = r8 * r32;
    r39 = r39 + r32;
    r30 = r14 * r9;
    r30 = r30 * r25;
    r42 = r13 * r10;
    r42 = fma(r25, r42, r30);
    r43 = r25 * r17;
    r43 = r43 * r20;
    r26 = fma(r24, r26, r43);
    r44 = r12 * r12;
    r44 = r44 * r8;
    r21 = r44 + r21;
    r37 = fma(r35, r33, r37);
    r37 = fma(r31, r39, r37);
    r37 = fma(r36, r42, r37);
    r37 = fma(r7, r26, r37);
    r37 = fma(r28, r21, r37);
    r42 = copysign(1.0, r37);
    r42 = fma(r40, r42, r37);
    r40 = 1.0 / r42;
    ReadIdx2<1024, double, double, double2>(focal_and_extra, 0 * focal_and_extra_num_alloc,
                                            global_thread_idx, r37, r39);
    r33 = r42 * r42;
    r45 = 1.0 / r33;
    r46 = r0 * r45;
    r47 = r25 * r17;
    r47 = fma(r24, r47, r27);
    r6 = fma(r6, r47, r5);
    r5 = r9 * r10;
    r5 = fma(r25, r5, r38);
    r41 = r19 + r41;
    r41 = r41 + r32;
    r32 = r13 * r10;
    r32 = fma(r8, r32, r30);
    r30 = r12 * r8;
    r30 = fma(r24, r30, r43);
    r18 = r19 + r18;
    r18 = r18 + r44;
    r6 = fma(r35, r5, r6);
    r6 = fma(r36, r41, r6);
    r6 = fma(r31, r32, r6);
    r6 = fma(r28, r30, r6);
    r6 = fma(r7, r18, r6);
    r7 = r6 * r6;
    r28 = fma(r45, r7, r0 * r46);
    r28 = fma(r39, r28, r19);
    r28 = r37 * r28;
    r19 = r40 * r28;
    r2 = fma(r0, r19, r2);
    r3 = fma(r3, r4, r1);
    r3 = fma(r6, r19, r3);
    WriteIdx2<1024, double, double, double2>(out_res, 0 * out_res_num_alloc, global_thread_idx, r2,
                                             r3);
    r1 = fma(r3, r3, r2 * r2);
  };
  SumStore<double>(out_rTr_local, (double*)inout_shared, 0, global_thread_idx < problem_size, r1);
  if (global_thread_idx < problem_size) {
    r1 = r4 * r2;
    r32 = r4 * r28;
    r32 = r32 * r46;
    r31 = fma(r22, r19, r34 * r32);
    r41 = r37 * r39;
    r36 = r25 * r22;
    r33 = r42 * r33;
    r33 = 1.0 / r33;
    r33 = r8 * r33;
    r42 = r34 * r33;
    r42 = fma(r7, r42, r46 * r36);
    r36 = r0 * r0;
    r36 = r36 * r33;
    r5 = r25 * r47;
    r5 = r5 * r6;
    r42 = fma(r45, r5, r42);
    r42 = fma(r34, r36, r42);
    r41 = r41 * r42;
    r41 = r41 * r40;
    r31 = fma(r0, r41, r31);
    r42 = r4 * r3;
    r5 = r4 * r34;
    r5 = r5 * r6;
    r5 = r5 * r45;
    r5 = fma(r47, r19, r28 * r5);
    r5 = fma(r6, r41, r5);
    r42 = fma(r5, r42, r31 * r1);
    r1 = r4 * r3;
    r41 = r4 * r26;
    r41 = r41 * r6;
    r41 = r41 * r45;
    r41 = fma(r28, r41, r18 * r19);
    r35 = r37 * r39;
    r44 = r25 * r23;
    r44 = fma(r46, r44, r26 * r36);
    r43 = r25 * r18;
    r43 = r43 * r6;
    r44 = fma(r45, r43, r44);
    r24 = r26 * r33;
    r44 = fma(r7, r24, r44);
    r35 = r35 * r6;
    r35 = r35 * r44;
    r41 = fma(r40, r35, r41);
    r35 = r4 * r2;
    r24 = fma(r23, r19, r26 * r32);
    r43 = r37 * r39;
    r43 = r43 * r0;
    r43 = r43 * r44;
    r24 = fma(r40, r43, r24);
    r35 = fma(r24, r35, r41 * r1);
    WriteSum2<double, double>((double*)inout_shared, r42, r35);
  };
  FlushSumShared<2, double>(out_point_njtr, 0 * out_point_njtr_num_alloc, point_indices_loc,
                            (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = r4 * r3;
    r42 = r37 * r39;
    r1 = r25 * r29;
    r43 = r21 * r33;
    r43 = fma(r7, r43, r46 * r1);
    r1 = r25 * r30;
    r1 = r1 * r6;
    r43 = fma(r45, r1, r43);
    r43 = fma(r21, r36, r43);
    r42 = r42 * r6;
    r42 = r42 * r43;
    r1 = r4 * r21;
    r1 = r1 * r6;
    r1 = r1 * r45;
    r1 = fma(r28, r1, r40 * r42);
    r1 = fma(r30, r19, r1);
    r42 = r4 * r2;
    r28 = r37 * r39;
    r28 = r28 * r0;
    r28 = r28 * r43;
    r28 = fma(r40, r28, r21 * r32);
    r28 = fma(r29, r19, r28);
    r42 = fma(r28, r42, r1 * r35);
    WriteSum1<double, double>((double*)inout_shared, r42);
  };
  FlushSumShared<1, double>(out_point_njtr, 2 * out_point_njtr_num_alloc, point_indices_loc,
                            (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r42 = fma(r5, r5, r31 * r31);
    r35 = fma(r41, r41, r24 * r24);
    WriteSum2<double, double>((double*)inout_shared, r42, r35);
  };
  FlushSumShared<2, double>(out_point_precond_diag, 0 * out_point_precond_diag_num_alloc,
                            point_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = fma(r1, r1, r28 * r28);
    WriteSum1<double, double>((double*)inout_shared, r35);
  };
  FlushSumShared<1, double>(out_point_precond_diag, 2 * out_point_precond_diag_num_alloc,
                            point_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r35 = fma(r5, r41, r31 * r24);
    r31 = fma(r31, r28, r5 * r1);
    WriteSum2<double, double>((double*)inout_shared, r35, r31);
  };
  FlushSumShared<2, double>(out_point_precond_tril, 0 * out_point_precond_tril_num_alloc,
                            point_indices_loc, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    r28 = fma(r24, r28, r41 * r1);
    WriteSum1<double, double>((double*)inout_shared, r28);
  };
  FlushSumShared<1, double>(out_point_precond_tril, 2 * out_point_precond_tril_num_alloc,
                            point_indices_loc, (double*)inout_shared);
  SumFlushFinal<double>(out_rTr_local, out_rTr, 1);
}

void SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirst(
    double* sensor_from_rig, unsigned int sensor_from_rig_num_alloc, double* point,
    unsigned int point_num_alloc, SharedIndex* point_indices, double* pixel,
    unsigned int pixel_num_alloc, double* pose, unsigned int pose_num_alloc,
    double* focal_and_extra, unsigned int focal_and_extra_num_alloc, double* principal_point,
    unsigned int principal_point_num_alloc, double* out_res, unsigned int out_res_num_alloc,
    double* const out_rTr, double* const out_point_njtr, unsigned int out_point_njtr_num_alloc,
    double* const out_point_precond_diag, unsigned int out_point_precond_diag_num_alloc,
    double* const out_point_precond_tril, unsigned int out_point_precond_tril_num_alloc,
    size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointResJacFirstKernel<<<n_blocks, 1024,
                                                                                     24576>>>(
      sensor_from_rig, sensor_from_rig_num_alloc, point, point_num_alloc, point_indices, pixel,
      pixel_num_alloc, pose, pose_num_alloc, focal_and_extra, focal_and_extra_num_alloc,
      principal_point, principal_point_num_alloc, out_res, out_res_num_alloc, out_rTr,
      out_point_njtr, out_point_njtr_num_alloc, out_point_precond_diag,
      out_point_precond_diag_num_alloc, out_point_precond_tril, out_point_precond_tril_num_alloc,
      problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipa"
                                         "lPointResJacFirstKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
