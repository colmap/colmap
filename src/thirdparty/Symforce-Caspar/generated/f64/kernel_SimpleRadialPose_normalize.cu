#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialPose_normalize.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialPoseNormalizeKernel(double* precond_diag, unsigned int precond_diag_num_alloc,
                                    double* precond_tril, unsigned int precond_tril_num_alloc,
                                    double* njtr, unsigned int njtr_num_alloc,
                                    const double* const diag, double* out_normalized,
                                    unsigned int out_normalized_num_alloc, size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0, r13 = 0, r14 = 0, r15 = 0, r16 = 0, r17 = 0, r18 = 0, r19 = 0, r20 = 0,
         r21 = 0, r22 = 0, r23 = 0, r24 = 0, r25 = 0, r26 = 0, r27 = 0, r28 = 0, r29 = 0, r30 = 0,
         r31 = 0, r32 = 0, r33 = 0, r34 = 0, r35 = 0, r36 = 0;

  if (global_thread_idx < problem_size) {
    r0 = -1.00000000000000000e+00;
    ReadIdx2<1024, double, double, double2>(precond_tril, 6 * precond_tril_num_alloc,
                                            global_thread_idx, r1, r2);
    ReadIdx2<1024, double, double, double2>(precond_tril, 2 * precond_tril_num_alloc,
                                            global_thread_idx, r3, r4);
    ReadIdx2<1024, double, double, double2>(precond_tril, 0 * precond_tril_num_alloc,
                                            global_thread_idx, r5, r6);
    ReadIdx2<1024, double, double, double2>(precond_diag, 0 * precond_diag_num_alloc,
                                            global_thread_idx, r7, r8);
  };
  LoadUnique<1, double, double>(diag, 0, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double*)inout_shared, 0, r9);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r10 = 1.00000000000000000e+00;
    r10 = r9 + r10;
    r11 = 1.00000000000000008e-15;
    r11 = r9 * r11;
    r7 = fma(r7, r10, r11);
    r7 = 1.0 / r7;
    r9 = r0 * r7;
    r12 = r5 * r9;
    r2 = fma(r4, r12, r2);
    r13 = r0 * r2;
    ReadIdx1<1024, double, double, double>(precond_tril, 14 * precond_tril_num_alloc,
                                           global_thread_idx, r14);
    ReadIdx2<1024, double, double, double2>(precond_tril, 4 * precond_tril_num_alloc,
                                            global_thread_idx, r15, r16);
    r17 = r4 * r15;
    ReadIdx2<1024, double, double, double2>(precond_tril, 12 * precond_tril_num_alloc,
                                            global_thread_idx, r18, r19);
    ReadIdx2<1024, double, double, double2>(precond_tril, 10 * precond_tril_num_alloc,
                                            global_thread_idx, r20, r21);
    r22 = r6 * r15;
    r16 = fma(r6, r12, r16);
    ReadIdx2<1024, double, double, double2>(precond_tril, 8 * precond_tril_num_alloc,
                                            global_thread_idx, r23, r24);
    r23 = fma(r15, r12, r23);
    r25 = r16 * r23;
    r8 = fma(r8, r10, r11);
    r8 = fma(r5, r12, r8);
    r8 = 1.0 / r8;
    r25 = fma(r8, r25, r7 * r22);
    r25 = fma(r0, r25, r21);
    r21 = r6 * r3;
    r1 = fma(r3, r12, r1);
    r22 = r1 * r8;
    r21 = fma(r16, r22, r7 * r21);
    r21 = fma(r0, r21, r24);
    r24 = r6 * r6;
    r5 = r16 * r16;
    r5 = fma(r8, r5, r7 * r24);
    r5 = fma(r0, r5, r11);
    ReadIdx2<1024, double, double, double2>(precond_diag, 2 * precond_diag_num_alloc,
                                            global_thread_idx, r24, r26);
    r5 = fma(r24, r10, r5);
    r5 = 1.0 / r5;
    r24 = r21 * r5;
    r27 = r3 * r15;
    r27 = fma(r7, r27, r25 * r24);
    r27 = fma(r23, r22, r27);
    r27 = fma(r0, r27, r19);
    r19 = r3 * r4;
    r19 = fma(r2, r22, r7 * r19);
    r28 = r6 * r4;
    r29 = r16 * r2;
    r29 = fma(r8, r29, r7 * r28);
    r29 = fma(r0, r29, r20);
    r19 = fma(r29, r24, r19);
    r19 = fma(r0, r19, r18);
    r26 = fma(r26, r10, r11);
    r18 = r3 * r3;
    r21 = fma(r21, r24, r7 * r18);
    r21 = fma(r1, r22, r21);
    r26 = fma(r0, r21, r26);
    r26 = 1.0 / r26;
    r21 = r19 * r26;
    r17 = fma(r27, r21, r7 * r17);
    r1 = r2 * r23;
    r17 = fma(r8, r1, r17);
    r18 = r29 * r25;
    r17 = fma(r5, r18, r17);
    r17 = fma(r0, r17, r14);
    ReadIdx2<1024, double, double, double2>(precond_diag, 4 * precond_diag_num_alloc,
                                            global_thread_idx, r14, r18);
    r14 = fma(r14, r10, r11);
    r1 = r4 * r4;
    r1 = fma(r7, r1, r19 * r21);
    r19 = r29 * r29;
    r20 = r2 * r2;
    r1 = fma(r5, r19, r1);
    r1 = fma(r8, r20, r1);
    r14 = fma(r0, r1, r14);
    r14 = 1.0 / r14;
    r1 = r17 * r14;
    ReadIdx2<1024, double, double, double2>(njtr, 4 * njtr_num_alloc, global_thread_idx, r20, r19);
    r28 = r0 * r2;
    ReadIdx2<1024, double, double, double2>(njtr, 0 * njtr_num_alloc, global_thread_idx, r30, r31);
    r31 = fma(r30, r12, r31);
    r28 = r28 * r31;
    r28 = fma(r8, r28, r20);
    ReadIdx2<1024, double, double, double2>(njtr, 2 * njtr_num_alloc, global_thread_idx, r20, r32);
    r33 = r0 * r31;
    r33 = fma(r22, r33, r32);
    r32 = r0 * r16;
    r32 = r32 * r31;
    r32 = fma(r8, r32, r20);
    r20 = r6 * r30;
    r32 = fma(r9, r20, r32);
    r20 = r0 * r32;
    r33 = fma(r24, r20, r33);
    r34 = r3 * r30;
    r33 = fma(r9, r34, r33);
    r34 = r0 * r33;
    r28 = fma(r21, r34, r28);
    r20 = r4 * r30;
    r28 = fma(r9, r20, r28);
    r35 = r0 * r29;
    r35 = r35 * r32;
    r28 = fma(r5, r35, r28);
    r35 = r0 * r28;
    r35 = fma(r1, r35, r19);
    r19 = r0 * r23;
    r19 = r19 * r31;
    r35 = fma(r8, r19, r35);
    r20 = r0 * r27;
    r20 = r20 * r33;
    r35 = fma(r26, r20, r35);
    r34 = r15 * r30;
    r35 = fma(r9, r34, r35);
    r36 = r0 * r25;
    r36 = r36 * r32;
    r35 = fma(r5, r36, r35);
    r36 = r15 * r15;
    r36 = fma(r7, r36, r17 * r1);
    r17 = r23 * r23;
    r34 = r27 * r27;
    r20 = r25 * r25;
    r36 = fma(r8, r17, r36);
    r36 = fma(r26, r34, r36);
    r36 = fma(r5, r20, r36);
    r36 = fma(r0, r36, r11);
    r36 = fma(r18, r10, r36);
    r36 = 1.0 / r36;
    r36 = r35 * r36;
    r35 = r0 * r36;
    r14 = fma(r28, r14, r35 * r1);
    r13 = r13 * r14;
    r1 = r27 * r26;
    r10 = r0 * r14;
    r10 = fma(r21, r10, r35 * r1);
    r10 = fma(r33, r26, r10);
    r1 = r0 * r10;
    r1 = fma(r22, r1, r8 * r13);
    r13 = r0 * r16;
    r22 = r25 * r5;
    r22 = fma(r35, r22, r32 * r5);
    r21 = r0 * r10;
    r22 = fma(r24, r21, r22);
    r24 = r0 * r29;
    r24 = r24 * r14;
    r22 = fma(r5, r24, r22);
    r13 = r13 * r22;
    r1 = fma(r8, r13, r1);
    r24 = r23 * r8;
    r1 = fma(r35, r24, r1);
    r1 = fma(r31, r8, r1);
    r24 = r15 * r9;
    r12 = fma(r1, r12, r36 * r24);
    r24 = r6 * r22;
    r12 = fma(r9, r24, r12);
    r13 = r4 * r14;
    r12 = fma(r9, r13, r12);
    r35 = r3 * r10;
    r12 = fma(r9, r35, r12);
    r12 = fma(r30, r7, r12);
    WriteIdx2<1024, double, double, double2>(out_normalized, 0 * out_normalized_num_alloc,
                                             global_thread_idx, r12, r1);
    WriteIdx2<1024, double, double, double2>(out_normalized, 2 * out_normalized_num_alloc,
                                             global_thread_idx, r22, r10);
    WriteIdx2<1024, double, double, double2>(out_normalized, 4 * out_normalized_num_alloc,
                                             global_thread_idx, r14, r36);
  };
}

void SimpleRadialPoseNormalize(double* precond_diag, unsigned int precond_diag_num_alloc,
                               double* precond_tril, unsigned int precond_tril_num_alloc,
                               double* njtr, unsigned int njtr_num_alloc, const double* const diag,
                               double* out_normalized, unsigned int out_normalized_num_alloc,
                               size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialPoseNormalizeKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPoseNormalizeKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialPoseNormalizeKernel<<<n_blocks, 1024, 8192>>>(
      precond_diag, precond_diag_num_alloc, precond_tril, precond_tril_num_alloc, njtr,
      njtr_num_alloc, diag, out_normalized, out_normalized_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialPoseNormalizeKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
