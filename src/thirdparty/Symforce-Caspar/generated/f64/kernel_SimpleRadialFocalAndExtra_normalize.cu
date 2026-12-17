#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_SimpleRadialFocalAndExtra_normalize.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1) SimpleRadialFocalAndExtraNormalizeKernel(
    double* precond_diag, unsigned int precond_diag_num_alloc, double* precond_tril,
    unsigned int precond_tril_num_alloc, double* njtr, unsigned int njtr_num_alloc,
    const double* const diag, double* out_normalized, unsigned int out_normalized_num_alloc,
    size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  // Scratch data, then the shared indices of each shared accessor; dynamic, so that it may exceed
  // the 48 KB static shared memory limit (see the launch below).
  extern __shared__ __align__(16) uint8_t inout_shared[];

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(njtr, 0 * njtr_num_alloc, global_thread_idx, r0, r1);
    ReadIdx1<1024, double, double, double>(precond_tril, 0 * precond_tril_num_alloc,
                                           global_thread_idx, r2);
    r3 = -1.00000000000000000e+00;
    r3 = r2 * r3;
    ReadIdx2<1024, double, double, double2>(precond_diag, 0 * precond_diag_num_alloc,
                                            global_thread_idx, r4, r5);
  };
  LoadUnique<1, double, double>(diag, 0, (double*)inout_shared);
  if (global_thread_idx < problem_size) {
    ReadShared1<double>((double*)inout_shared, 0, r6);
  };
  __syncthreads();
  if (global_thread_idx < problem_size) {
    r7 = 1.00000000000000000e+00;
    r7 = r6 + r7;
    r8 = 1.00000000000000008e-15;
    r8 = r6 * r8;
    r4 = fma(r4, r7, r8);
    r4 = 1.0 / r4;
    r3 = r3 * r4;
    r1 = fma(r0, r3, r1);
    r7 = fma(r5, r7, r8);
    r7 = fma(r2, r3, r7);
    r7 = 1.0 / r7;
    r7 = r1 * r7;
    r4 = fma(r0, r4, r3 * r7);
    WriteIdx2<1024, double, double, double2>(out_normalized, 0 * out_normalized_num_alloc,
                                             global_thread_idx, r4, r7);
  };
}

void SimpleRadialFocalAndExtraNormalize(double* precond_diag, unsigned int precond_diag_num_alloc,
                                        double* precond_tril, unsigned int precond_tril_num_alloc,
                                        double* njtr, unsigned int njtr_num_alloc,
                                        const double* const diag, double* out_normalized,
                                        unsigned int out_normalized_num_alloc,
                                        size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialFocalAndExtraNormalizeKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialFocalAndExtraNormalizeKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialFocalAndExtraNormalizeKernel<<<n_blocks, 1024, 8192>>>(
      precond_diag, precond_diag_num_alloc, precond_tril, precond_tril_num_alloc, njtr,
      njtr_num_alloc, diag, out_normalized, out_normalized_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialFocalAndExtraNormalizeKernel launch failed: ") +
        cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
