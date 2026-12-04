#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernel_PinholeCalib_normalize.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) PinholeCalibNormalizeKernel(
    double *precond_diag, unsigned int precond_diag_num_alloc,
    double *precond_tril, unsigned int precond_tril_num_alloc, double *njtr,
    unsigned int njtr_num_alloc, const double *const diag,
    double *out_normalized, unsigned int out_normalized_num_alloc,
    size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so
  // that it may exceed the 48 KB static shared memory limit (see the launch
  // below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0,
         r9 = 0, r10 = 0, r11 = 0, r12 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(njtr, 0 * njtr_num_alloc,
                                            global_thread_idx, r0, r1);
    ReadIdx2<1024, double, double, double2>(
        precond_diag, 0 * precond_diag_num_alloc, global_thread_idx, r2, r3);
  };
  LoadUnique<1, double, double>(diag, 0, (double *)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double *)inout_shared, 0, r4);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r5 = 1.00000000000000000e+00;
    r5 = r4 + r5;
    r6 = 1.00000000000000008e-15;
    r6 = r4 * r6;
    r2 = fma(r2, r5, r6);
    r2 = 1.0 / r2;
    ReadIdx2<1024, double, double, double2>(
        precond_tril, 0 * precond_tril_num_alloc, global_thread_idx, r4, r7);
    r4 = -1.00000000000000000e+00;
    r8 = r7 * r4;
    r8 = r8 * r2;
    ReadIdx2<1024, double, double, double2>(njtr, 2 * njtr_num_alloc,
                                            global_thread_idx, r9, r10);
    r9 = fma(r0, r8, r9);
    ReadIdx2<1024, double, double, double2>(
        precond_diag, 2 * precond_diag_num_alloc, global_thread_idx, r11, r12);
    r11 = fma(r11, r5, r6);
    r11 = fma(r7, r8, r11);
    r11 = 1.0 / r11;
    r11 = r9 * r11;
    r8 = fma(r8, r11, r0 * r2);
    ReadIdx2<1024, double, double, double2>(
        precond_tril, 4 * precond_tril_num_alloc, global_thread_idx, r2, r0);
    r4 = r2 * r4;
    r3 = fma(r3, r5, r6);
    r3 = 1.0 / r3;
    r4 = r4 * r3;
    r10 = fma(r1, r4, r10);
    r5 = fma(r12, r5, r6);
    r5 = fma(r2, r4, r5);
    r5 = 1.0 / r5;
    r5 = r10 * r5;
    r3 = fma(r1, r3, r4 * r5);
    WriteIdx2<1024, double, double, double2>(out_normalized,
                                             0 * out_normalized_num_alloc,
                                             global_thread_idx, r8, r3);
    WriteIdx2<1024, double, double, double2>(out_normalized,
                                             2 * out_normalized_num_alloc,
                                             global_thread_idx, r11, r5);
  };
}

void PinholeCalibNormalize(double *precond_diag,
                           unsigned int precond_diag_num_alloc,
                           double *precond_tril,
                           unsigned int precond_tril_num_alloc, double *njtr,
                           unsigned int njtr_num_alloc,
                           const double *const diag, double *out_normalized,
                           unsigned int out_normalized_num_alloc,
                           size_t problem_size) {

  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeCalibNormalizeKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeCalibNormalizeKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  PinholeCalibNormalizeKernel<<<n_blocks, 1024, 8192>>>(
      precond_diag, precond_diag_num_alloc, precond_tril,
      precond_tril_num_alloc, njtr, njtr_num_alloc, diag, out_normalized,
      out_normalized_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits)
  // otherwise leaves its outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeCalibNormalizeKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

} // namespace caspar